# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import flash_attention_4 as fa4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FA4 needs CUDA")
@pytest.mark.parametrize("cell", fa4.flash_attention_4.CELLS, ids=lambda cell: cell.why)
def test_flash_attention_4(cell):
    s = cell.spec
    generator = torch.Generator(device="cuda").manual_seed(37)

    def tensor(seq, heads):
        return torch.randn(
            2, seq, heads, s["dim"], dtype=s["dtype"], device="cuda", generator=generator
        )

    q, k, v = tensor(s["sq"], s["hq"]), tensor(s["sk"], s["hk"]), tensor(s["sk"], s["hk"])
    lengths = (
        None
        if s["lengths"] is None
        else torch.tensor(s["lengths"], dtype=torch.int32, device="cuda")
    )
    kwargs = dict(softmax_scale=0.09375, causal=s["causal"], seqused_k=lengths)
    op = fa4.flash_attention_4
    op.is_valid(q, k, v, **kwargs)
    out, lse = op(q, k, v, **kwargs)
    reference, reference_lse = op.reference(q, k, v, **kwargs)
    torch.testing.assert_close(out, reference, rtol=1e-2, atol=5e-3)
    torch.testing.assert_close(lse, reference_lse, rtol=1e-3, atol=1e-3)


@pytest.mark.cpu_only
def test_missing_fa4_preserves_import_error(monkeypatch):
    cause = ImportError("missing FA4 dependency")
    monkeypatch.setattr(fa4, "_flash_attn_fwd", None)
    monkeypatch.setattr(fa4, "_flash_attn_fwd_import_error", cause)
    q = torch.zeros(1, 4, 1, 64, dtype=torch.bfloat16)
    with pytest.raises(ImportError, match="FlashAttention 4 is not available") as error:
        fa4.flash_attention_4(q, q, q, softmax_scale=0.125)
    assert error.value.__cause__ is cause


@pytest.mark.cpu_only
def test_valid_key_length_fits_kv():
    q = torch.zeros(1, 4, 1, 64, dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="valid key lengths"):
        fa4.flash_attention_4.is_valid(
            q, q, q, softmax_scale=0.125, seqused_k=torch.tensor([5], dtype=torch.int32)
        )


@pytest.mark.cpu_only
def test_importing_flash_attention_4_has_no_env_or_loader_side_effects(monkeypatch):
    import importlib
    import os

    from tensorrt_llm._torch import cute_dsl_utils

    calls: list[int] = []
    orig_loader = cute_dsl_utils.load_flash_attn_cute_forward
    orig_fwd = fa4._flash_attn_fwd
    orig_err = fa4._flash_attn_fwd_import_error
    orig_init = fa4._flash_attn_initialized
    monkeypatch.delenv("FA_DISABLE_2CTA", raising=False)
    monkeypatch.setattr(
        cute_dsl_utils,
        "load_flash_attn_cute_forward",
        lambda: (calls.append(1), None)[1],
    )
    try:
        reloaded = importlib.reload(fa4)
        assert "FA_DISABLE_2CTA" not in os.environ
        assert reloaded._flash_attn_initialized is False
        assert calls == []

        reloaded._ensure_flash_attn_fwd()
        assert os.environ.get("FA_DISABLE_2CTA") == "1"
        assert reloaded._flash_attn_initialized is True
        assert calls == [1]
    finally:
        monkeypatch.setattr(cute_dsl_utils, "load_flash_attn_cute_forward", orig_loader)
        fa4.load_flash_attn_cute_forward = orig_loader
        fa4._flash_attn_fwd = orig_fwd
        fa4._flash_attn_fwd_import_error = orig_err
        fa4._flash_attn_initialized = orig_init
    assert cute_dsl_utils.load_flash_attn_cute_forward is orig_loader
    assert fa4.load_flash_attn_cute_forward is orig_loader


@pytest.mark.cpu_only
def test_flash_attention_4_caches_lazy_loader_failure(monkeypatch):
    calls: list[int] = []
    boom = OSError("missing fa4 runtime")

    def failing_loader():
        calls.append(1)
        raise boom

    monkeypatch.setattr(fa4, "load_flash_attn_cute_forward", failing_loader)
    monkeypatch.setattr(fa4, "_flash_attn_fwd", None)
    monkeypatch.setattr(fa4, "_flash_attn_fwd_import_error", None)
    monkeypatch.setattr(fa4, "_flash_attn_initialized", False)

    q = torch.zeros(1, 4, 1, 64, dtype=torch.bfloat16)
    for _ in range(2):
        with pytest.raises(ImportError, match="missing fa4 runtime") as exc_info:
            fa4._run_fa4(q, q, q, 0.125, False, None)
        assert exc_info.value.__cause__ is boom
    assert calls == [1]
