# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import (
    deco_attention as deco_attention_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.deco_attention import (
    DECO_MIN_SEQ_LEN,
    deco_attention,
    deco_attention_ineligible_reason,
)
from tensorrt_llm.visual_gen.args import DeCoQuantAttentionConfig

_CERTIFIED_CAPABILITIES = {
    Arch.SM_100: (10, 0),
    Arch.SM_103: (10, 3),
    Arch.SM_107: (10, 7),
    Arch.SM_120: (12, 0),
}


def _relative_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    return float((out.float() - ref.float()).norm() / ref.float().norm())


@pytest.mark.parametrize(
    "spec",
    [pytest.param(cell.spec, id=cell.why) for cell in deco_attention.CELLS]
    + [
        pytest.param(
            dict(v_dtype="fp8", tokens=8448, padding=(256, 0), untagged_rate=1 / 256),
            id="untagged-per-sample-padding-1over256",
        )
    ],
)
def test_deco_attention(spec, require_deco_kernels):
    cell_archs = spec.get("archs", deco_attention.ARCHS)
    certified = {_CERTIFIED_CAPABILITIES[arch] for arch in cell_archs}
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in certified:
        arch_names = ", ".join(sorted(arch.value for arch in cell_archs))
        pytest.skip(f"DeCo-Attention cell is certified on {arch_names}")
    v_dtype, tokens, padding = spec["v_dtype"], spec["tokens"], spec["padding"]
    untagged_rate = spec.get("untagged_rate")
    require_deco_kernels(v_dtype)
    paddings = padding if isinstance(padding, tuple) else (padding,)
    shape = (len(paddings), tokens, 2, 128)
    generator = torch.Generator(device="cuda").manual_seed(7)
    # Scores with standard deviation 4 let a few keys dominate each row.
    q = (torch.randn(shape, device="cuda", generator=generator) * 4).bfloat16()
    k = torch.randn(shape, device="cuda", generator=generator).bfloat16()
    v = torch.randn(shape, device="cuda", generator=generator)
    v = (v + torch.randn((1, 1, 2, 128), device="cuda", generator=generator)).bfloat16()
    valid = torch.tensor([tokens - p for p in paddings], device="cuda")
    tokens_mask = torch.arange(tokens, device="cuda")[None] < valid[:, None]
    sampling = {}
    if untagged_rate is not None:
        sampling = dict(
            q_sample_rate=untagged_rate, k_sample_rate=untagged_rate, min_sample_rows=64
        )
    kwargs = dict(recipe=DeCoQuantAttentionConfig(v_dtype=v_dtype, **sampling))
    if any(paddings):
        kwargs["key_padding_mask"] = tokens_mask
        k[~tokens_mask] = float("nan")
        v[~tokens_mask] = float("nan")
        if untagged_rate is None:
            tags = torch.zeros(tokens, dtype=torch.long, device="cuda")
            tags[:64], tags[64:96], tags[int(valid.max()) :] = 1, 2, -1
            kwargs["token_tags"] = tags
    deco_attention.is_valid(q, k, v, **kwargs)
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention as provider

    with patch.object(provider, "prepare", wraps=provider.prepare) as prepare:
        actual = deco_attention(q, k, v, **kwargs)
    quantized = tokens >= DECO_MIN_SEQ_LEN
    assert prepare.call_count == int(quantized)
    if any(paddings) and quantized:
        assert prepare.call_args.kwargs["valid_seq_lens"].tolist() == valid.tolist()
        if "token_tags" in kwargs:
            assert prepare.call_args.kwargs["rows"] is None
            assert prepare.call_args.kwargs["grams"] is not None
        else:
            rows = provider.sample_rows(
                tokens, q.device, tokens=tokens_mask, rate=untagged_rate, min_rows=64
            )
            torch.testing.assert_close(prepare.call_args.kwargs["rows"], rows)
            # Compare the op's non-default sampling recipe to the explicit shared kernel.
            args, options = prepare.call_args
            operands = provider.prepare(*args, **(options | {"bases": "shared"}))
            assert torch.equal(actual, provider.attention(operands, torch.empty_like(actual)))
    assert torch.equal(actual[~tokens_mask], torch.zeros_like(actual[~tokens_mask]))
    expected = deco_attention.reference(q, k, v, **kwargs)
    out, ref = actual[tokens_mask], expected[tokens_mask]
    assert torch.isfinite(out).all()
    if not quantized:
        torch.testing.assert_close(out.float(), ref.float(), rtol=0.02, atol=0.02)
        return
    # Uniform weights ignore Q and K; the quantized scores must follow them more closely.
    uniform = v[tokens_mask].float().mean(dim=0, keepdim=True).expand_as(ref)
    assert _relative_error(out, ref) < max(0.5 * _relative_error(uniform, ref), 0.02)
    if any(paddings) and untagged_rate is None:
        recipe = kwargs["recipe"]
        numeric_mask = tokens_mask.to(torch.int32) * 2
        with patch.object(provider, "prepare", wraps=provider.prepare) as numeric_prepare:
            numeric_out = provider.run_self_attention(
                q,
                k,
                v,
                pv=v_dtype,
                q_sample_rate=recipe.q_sample_rate,
                k_sample_rate=recipe.k_sample_rate,
                min_sample_rows=recipe.min_sample_rows,
                key_padding_mask=numeric_mask,
                token_tags=kwargs.get("token_tags"),
            )
        assert numeric_prepare.call_count == 1
        assert numeric_prepare.call_args.kwargs["valid_seq_lens"].tolist() == valid.tolist()
        assert torch.equal(numeric_out, actual)


def test_deco_attention_keeps_its_caller_compiled(require_deco_kernels):
    """A torch.compile'd caller stays compiled around the op; the kernel launch is its one graph
    break."""
    import torch._dynamo

    device = require_deco_kernels()
    tokens = DECO_MIN_SEQ_LEN
    generator = torch.Generator(device=device).manual_seed(7)
    x = torch.randn((1, tokens, 2, 128), device=device, generator=generator).bfloat16()
    key_padding_mask = torch.arange(tokens, device=device)[None] < tokens - 256
    token_tags = torch.zeros(tokens, dtype=torch.long, device=device)
    token_tags[:64], token_tags[tokens - 256 :] = 1, -1
    recipe = DeCoQuantAttentionConfig(v_dtype="fp8")

    def caller(x, key_padding_mask, token_tags):
        out = deco_attention(
            x * 0.5,
            x * 0.25,
            x + 1.0,
            recipe=recipe,
            key_padding_mask=key_padding_mask,
            token_tags=token_tags,
        )
        return out * 2.0

    expected = caller(x, key_padding_mask, token_tags)
    torch._dynamo.reset()
    try:
        explanation = torch._dynamo.explain(caller)(x, key_padding_mask, token_tags)
        assert (explanation.graph_count, explanation.graph_break_count) == (2, 1), (
            explanation.break_reasons
        )
        compiled = torch.compile(caller, backend="eager")
        assert torch.equal(compiled(x, key_padding_mask, token_tags), expected)
    finally:
        torch._dynamo.reset()


@pytest.mark.cpu_only
def test_deco_v1_and_v2_share_host_threshold_and_validation() -> None:
    from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import deco as deco_backend
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention as kernels

    assert (
        DECO_MIN_SEQ_LEN == deco_backend.MIN_SEQ_LEN == kernels.SELF_ATTENTION_MIN_SEQ_LEN == 8192
    )
    assert kernels.HEAD_DIM == kernels.api.HEAD_DIM == 128

    # Constant threshold reason avoids sequence-length log/compile specialization.
    q_short = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    assert (
        kernels.ineligible_reason(q_short, q_short, q_short)
        == "inputs that are not on a CUDA device"
    )
    assert kernels.ineligible_reason(q_short[:, :, 0], q_short[:, :, 0], q_short[:, :, 0]) == (
        "3-D inputs, while DeCo-Attention takes 4-D [B, S, H, 128]"
    )
    cuda_8 = cast(
        torch.Tensor,
        SimpleNamespace(
            ndim=4, shape=(1, 8, 2, 128), is_cuda=True, numel=lambda: 2048, dtype=torch.bfloat16
        ),
    )
    cuda_16 = cast(
        torch.Tensor,
        SimpleNamespace(
            ndim=4, shape=(1, 16, 2, 128), is_cuda=True, numel=lambda: 4096, dtype=torch.bfloat16
        ),
    )
    assert (
        kernels.ineligible_reason(cuda_8, cuda_8, cuda_8)
        == kernels.ineligible_reason(cuda_16, cuda_16, cuda_16)
        == "a sequence under the 8192-row quantization threshold"
    )

    # Non-bool numeric masks with values > 1 convert cleanly to bool prefix counts.
    k_short = torch.randn_like(q_short)
    v_short = torch.randn_like(q_short)
    numeric_mask = torch.tensor([[2, 2, 2, 2, 2, 0, 0, 0]], dtype=torch.int32)
    recipe = DeCoQuantAttentionConfig(v_dtype="fp8")
    deco_attention.is_valid(q_short, k_short, v_short, recipe=recipe, key_padding_mask=numeric_mask)
    out = deco_attention(q_short, k_short, v_short, recipe=recipe, key_padding_mask=numeric_mask)
    ref = deco_attention.reference(
        q_short, k_short, v_short, recipe=recipe, key_padding_mask=numeric_mask.bool()
    )
    torch.testing.assert_close(out.float(), ref.float(), rtol=0.02, atol=0.02)
    assert torch.equal(out[:, 5:], torch.zeros_like(out[:, 5:]))

    # Shared host helper validates mask shape and tag length before kernel prep.
    with pytest.raises(ValueError, match="key_padding_mask must have shape"):
        kernels.run_self_attention(
            q_short, k_short, v_short, pv="fp8", key_padding_mask=torch.ones(1, 7)
        )
    with pytest.raises(ValueError, match="token tags"):
        kernels.run_self_attention(
            q_short, k_short, v_short, pv="fp8", token_tags=torch.zeros(7, dtype=torch.int32)
        )


@pytest.mark.cpu_only
def test_deco_eligibility_without_kernels_and_is_valid_fails_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_import_error() -> ModuleType:
        raise ImportError("cutlass unavailable")

    monkeypatch.setattr(deco_attention_module, "_kernels", _raise_import_error)
    recipe = DeCoQuantAttentionConfig(v_dtype="fp8")

    cpu_q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    cpu_k = torch.randn_like(cpu_q)
    cpu_v = torch.randn_like(cpu_q)
    assert (
        deco_attention_ineligible_reason(cpu_q, cpu_k, cpu_v)
        == "inputs that are not on a CUDA device"
    )
    deco_attention.is_valid(cpu_q, cpu_k, cpu_v, recipe=recipe)
    out = deco_attention(cpu_q, cpu_k, cpu_v, recipe=recipe)
    assert out.shape == cpu_q.shape

    eligible = cast(
        torch.Tensor,
        SimpleNamespace(
            ndim=4,
            shape=(1, DECO_MIN_SEQ_LEN, 2, 128),
            is_cuda=True,
            numel=lambda: DECO_MIN_SEQ_LEN * 256,
            dtype=torch.bfloat16,
        ),
    )
    assert deco_attention_ineligible_reason(eligible, eligible, eligible) is None
    with pytest.raises(AssertionError):
        deco_attention.is_valid(eligible, eligible, eligible, recipe=recipe)


@pytest.mark.cpu_only
@pytest.mark.parametrize("mask_dtype", [torch.int32, torch.int64])
def test_deco_run_self_attention_preserves_key_padding_mask_identity(
    monkeypatch: pytest.MonkeyPatch, mask_dtype: torch.dtype
) -> None:
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention as kernels

    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    mask = torch.tensor([[2, 2, 2, 2, 2, 0, 0, 0]], dtype=mask_dtype)
    captured: dict[str, object] = {}

    def _fake_basis_inputs(
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        resolved_rank: tuple[int, int],
        tokens: torch.Tensor | None,
        valid_seq_lens: torch.Tensor | None,
        token_tags: torch.Tensor | None,
        **kwargs: object,
    ) -> tuple[None, None]:
        del q_in, k_in, resolved_rank, token_tags, kwargs
        captured["tokens"] = tokens
        captured["valid_seq_lens"] = valid_seq_lens
        return None, None

    monkeypatch.setattr(kernels, "rank_pair", lambda rank: (32, 32))
    monkeypatch.setattr(kernels, "basis_inputs", _fake_basis_inputs)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(kernels, "workspace_size", lambda *args: 16)
    monkeypatch.setattr(kernels, "prepare", lambda *args, **kwargs: "operands")
    monkeypatch.setattr(kernels, "attention", lambda operands, out: out)

    out = kernels.run_self_attention(q, k, v, pv="fp8", key_padding_mask=mask)
    assert out.shape == q.shape
    assert captured["tokens"] is mask
    valid_lens = captured["valid_seq_lens"]
    assert isinstance(valid_lens, torch.Tensor)
    assert valid_lens.dtype == torch.int32
    assert valid_lens.tolist() == [5]
