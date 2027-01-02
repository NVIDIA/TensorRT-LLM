# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regress packed-QKV context FMHA independently of KV-cache quantization."""

import pytest
import torch
from _torch.attention.backend_case import BackendCase, generate_inputs, run_backend

from tensorrt_llm._torch.attention.backends.fmha.native import NativeFmha
from tensorrt_llm._torch.attention.backends.fmha.phased import FmhaParams

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("num_kv_heads", [4, 2], ids=["mha", "gqa"])
@pytest.mark.parametrize("prompt_lens", [[31, 7], [63, 31]], ids=["short", "page_boundary"])
@torch.inference_mode()
def test_packed_qkv_fmha_context_lengths(
    dtype: str, num_kv_heads: int, prompt_lens: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unequal prompt lengths reach native packed FMHA with full-precision KV."""
    # Exercise the affected FMHA v2 runner where available. SM100-family
    # devices use TRTLLM-Gen for head dimension 128.
    monkeypatch.setenv("TLLM_FMHA_LIBS", "fmha_v2,trtllm_gen")
    context_params = NativeFmha.context_params
    launches = []

    def checked_context(fmha: NativeFmha, *args, **kwargs) -> FmhaParams:
        """Ensure this regression cannot silently select a different FMHA path."""
        params = context_params(fmha, *args, **kwargs)
        assert params.qkv_input is not None
        assert params.key_input is None and params.value_input is None
        assert params.meta.num_contexts == 2
        assert not params.meta.use_paged_context_fmha
        assert not params.attn.quant_config.layer_quant_mode.has_kv_cache_quant()
        launches.append(params.meta.num_contexts)
        return params

    monkeypatch.setattr(NativeFmha, "context_params", checked_context)
    case = BackendCase(
        num_heads=4,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        seq_lens=prompt_lens,
        num_cached_tokens=[0, 0],
        num_contexts=2,
        dtype=dtype,
        page_size=64,
    )
    inputs = generate_inputs(case, seed=47)
    expected = run_backend(case, "VANILLA", inputs, kv_dtype=case.compute_dtype, kv_layout="NHD")
    actual = run_backend(case, "TRTLLM", inputs, kv_dtype=case.compute_dtype, kv_layout="HND")
    assert launches
    atol, rtol = (0.04, 0.01) if dtype == "bfloat16" else (0.015, 0.005)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
