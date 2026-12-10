# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.deco_attention import (
    DECO_MIN_SEQ_LEN,
    deco_attention,
)
from tensorrt_llm.visual_gen.args import DeCoQuantAttentionConfig


def _relative_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    return float((out.float() - ref.float()).norm() / ref.float().norm())


@pytest.mark.parametrize(
    "spec",
    [pytest.param(cell.spec, id=cell.why) for cell in deco_attention.CELLS]
    + [
        pytest.param(
            dict(v_dtype="fp8", tokens=8448, padding=(256, 0), untagged_rate=1 / 256),
            id="untagged-per-sample-padding-1over256",
        ),
        pytest.param(
            dict(qk_dtype="mxfp8", v_dtype="fp8", tokens=8448, padding=(256, 0)),
            id="mxfp8-qk-per-sample-padding",
        ),
        pytest.param(
            dict(
                qk_dtype="nvfp4",
                v_dtype="fp8",
                tokens=8448,
                padding=(256, 0),
                basis="separate",
                qk_smoothing=True,
            ),
            id="separate-basis-qk-smoothing-tagged",
        ),
    ],
)
def test_deco_attention(spec, require_deco_kernels):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("DeCo-Attention cells are certified on SM100")
    qk_dtype = spec.get("qk_dtype", "nvfp4")
    basis = spec.get("basis", "shared")
    qk_smoothing = spec.get("qk_smoothing", False)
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
    kwargs = dict(
        recipe=DeCoQuantAttentionConfig(
            qk_dtype=qk_dtype,
            v_dtype=v_dtype,
            basis=basis,
            qk_smoothing=qk_smoothing,
            **sampling,
        )
    )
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
    if quantized:
        assert prepare.call_args.kwargs["qk"] == qk_dtype
        assert prepare.call_args.kwargs["bases"] == basis
        assert prepare.call_args.kwargs["qk_smoothing"] is qk_smoothing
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
