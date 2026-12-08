# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.deco_attention import (
    DECO_MIN_SEQ_LEN,
    deco_attention,
)

_CERTIFIED_CAPABILITIES = {
    Arch.SM_100: (10, 0),
    Arch.SM_103: (10, 3),
    Arch.SM_107: (10, 7),
    Arch.SM_120: (12, 0),
}


def _relative_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    return float((out.float() - ref.float()).norm() / ref.float().norm())


@pytest.mark.parametrize("cell", deco_attention.CELLS, ids=lambda cell: cell.why)
def test_deco_attention(cell, require_deco_kernels):
    certified = {_CERTIFIED_CAPABILITIES[arch] for arch in deco_attention.ARCHS}
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in certified:
        pytest.skip("DeCo-Attention cells are certified on SM100, SM103 and SM120")
    v_dtype, tokens, padding = cell.spec["v_dtype"], cell.spec["tokens"], cell.spec["padding"]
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
    kwargs = dict(v_dtype=v_dtype)
    if any(paddings):
        kwargs["key_padding_mask"] = tokens_mask
        tags = torch.zeros(tokens, dtype=torch.long, device="cuda")
        tags[:64], tags[64:96], tags[int(valid.max()) :] = 1, 2, -1
        kwargs["token_tags"] = tags
        k[~tokens_mask] = float("nan")
        v[~tokens_mask] = float("nan")
    deco_attention.is_valid(q, k, v, **kwargs)
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention as provider

    with patch.object(provider, "prepare", wraps=provider.prepare) as prepare:
        actual = deco_attention(q, k, v, **kwargs)
    quantized = tokens >= DECO_MIN_SEQ_LEN
    assert prepare.call_count == int(quantized)
    if any(paddings) and quantized:
        assert prepare.call_args.kwargs["valid_seq_lens"].tolist() == valid.tolist()
        assert prepare.call_args.kwargs["rows"] is not None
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

    def caller(x, key_padding_mask, token_tags):
        out = deco_attention(
            x * 0.5,
            x * 0.25,
            x + 1.0,
            v_dtype="fp8",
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
def test_deco_v1_and_v2_share_host_threshold_and_validation(monkeypatch):
    from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import deco as deco_backend
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention as kernels

    assert (
        DECO_MIN_SEQ_LEN == deco_backend.MIN_SEQ_LEN == kernels.SELF_ATTENTION_MIN_SEQ_LEN == 8192
    )

    # Non-bool masks convert cleanly on the unquantized path.
    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    int_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.int32)
    out = deco_attention(q, k, v, v_dtype="fp8", key_padding_mask=int_mask)
    ref = deco_attention.reference(q, k, v, v_dtype="fp8", key_padding_mask=int_mask.bool())
    torch.testing.assert_close(out.float(), ref.float(), rtol=0.02, atol=0.02)

    # Shared host helper validates mask shape and tag length before kernel prep.
    with pytest.raises(ValueError, match="key_padding_mask must have shape"):
        kernels.run_self_attention(q, k, v, pv="fp8", key_padding_mask=torch.ones(1, 7))
    with pytest.raises(ValueError, match="token tags"):
        kernels.run_self_attention(q, k, v, pv="fp8", token_tags=torch.zeros(7, dtype=torch.int32))
