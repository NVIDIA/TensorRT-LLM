# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paged-context refusals of the native attention op.

``TrtllmAttentionMetadata.__post_init__`` enables ``use_paged_context_fmha``
whenever chunked prefill, KV block reuse or speculative draft tokens are
configured. Without a fused context FMHA kernel for the configuration, the
context phase would reach the unfused library, whose context path builds K/V
from the current chunk only: the cached prefix would be dropped from attention
and then overwritten by the chunk's write-back. ``unfused_is_supported``
refuses that call with an error instead. The trtllm-gen library serves paged
KV at every page size: the cubin table carries 32-token pages, and NVRTC
generates the kernels of the others.
"""

from copy import copy
from unittest import mock

import pytest
import torch
from fmha_test_utils import native_batch, native_forward_args

from tensorrt_llm._torch.attention.backends.fmha.fallback import FallbackFmha
from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha
from tensorrt_llm._torch.attention.backends.fmha.unfused import UnfusedFmha
from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_NEEDS_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

# FP32 attention has no fused context kernel, so its context phase runs unfused.
_UNFUSED_DTYPE = torch.float32


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm_version", [80, 86, 89, 90, 100, 103, 120, 121])
@pytest.mark.parametrize("scratch", [False, True])
def test_swa_scratch_architecture_gate(sm_version, scratch):
    manager = object.__new__(KVCacheManagerV2)
    manager.enable_swa_scratch_reuse = scratch
    with (
        mock.patch(
            "tensorrt_llm._torch.attention.backends.trtllm.get_sm_version",
            return_value=sm_version,
        ),
        mock.patch.object(TrtllmAttentionMetadata, "_post_init_with_buffers") as allocate,
    ):
        # SM120/121 run the fmha_v2 kernels that dereference stale per-layer pages.
        if scratch and sm_version not in (90, 100, 103):
            with pytest.raises(ValueError, match="only on SM90 and SM100-family"):
                TrtllmAttentionMetadata(
                    max_num_requests=1, max_num_tokens=32, kv_cache_manager=manager
                )
            allocate.assert_not_called()
        else:
            TrtllmAttentionMetadata(max_num_requests=1, max_num_tokens=32, kv_cache_manager=manager)
            allocate.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm_version", [80, 86, 89, 90, 100, 103, 120, 121])
@pytest.mark.parametrize("scratch", [False, True])
def test_csa2_swa_scratch_architecture_gate(sm_version: int, scratch: bool) -> None:
    manager = object.__new__(CSA2CacheManager)
    manager.enable_swa_scratch_reuse = scratch
    with (
        mock.patch(
            "tensorrt_llm._torch.attention.backends.trtllm.get_sm_version",
            return_value=sm_version,
        ),
        mock.patch(
            "tensorrt_llm._torch.attention.backends.sparse.csa2.metadata.get_sm_version",
            return_value=sm_version,
        ),
        mock.patch.object(TrtllmAttentionMetadata, "_post_init_with_buffers") as allocate,
    ):
        if scratch and sm_version not in (90, 100, 103, 120, 121):
            with pytest.raises(
                ValueError, match=f"CSA2 attention is unsupported on SM{sm_version}"
            ):
                CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=32, kv_cache_manager=manager)
            allocate.assert_not_called()
        else:
            metadata = CSA2TrtllmMetadata(
                max_num_requests=1, max_num_tokens=32, kv_cache_manager=manager
            )
            allocate.assert_called_once_with(None)
            allocate.reset_mock()

            clone = copy(metadata)
            clone.is_cuda_graph = True
            clone.__post_init__()
            allocate.assert_called_once_with(None)
            assert clone.kv_cache_manager is manager


def _is_supported(fmha_cls, batch, **overrides) -> bool:
    attn, metadata, qkv = batch
    forward_args = native_forward_args(attn, metadata, qkv, **overrides)
    return fmha_cls(attn).is_supported(qkv, None, None, metadata, forward_args)


@pytest.mark.post_merge
@_NEEDS_GPU
def test_paged_context_without_fused_kernel_is_declined():
    with native_batch(
        _UNFUSED_DTYPE, num_contexts=1, num_generations=0, chunked_prefill=True
    ) as batch:
        assert not _is_supported(FallbackFmha, batch)
        assert not _is_supported(UnfusedFmha, batch)
        attn, metadata, qkv = batch
        with pytest.raises(
            RuntimeError,
            match="chunked_prefill requires a fused paged-context FMHA kernel",
        ):
            attn.forward(qkv, None, None, metadata)


@pytest.mark.post_merge
@_NEEDS_GPU
def test_no_library_error_when_trtllm_gen_is_enabled_but_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TLLM_FMHA_LIBS", "trtllm_gen")
    monkeypatch.setattr(TrtllmGenFmha, "is_available", lambda attn: False)
    with native_batch(
        torch.bfloat16, num_contexts=1, num_generations=0, chunked_prefill=True
    ) as batch:
        attn, metadata, qkv = batch
        with pytest.raises(
            RuntimeError,
            match="chunked_prefill requires a fused paged-context FMHA kernel",
        ) as exc:
            attn.forward(qkv, None, None, metadata)
        assert "TLLM_FMHA_LIBS" not in str(exc.value)
    with native_batch(torch.bfloat16, num_contexts=0, num_generations=2) as batch:
        attn, metadata, qkv = batch
        with pytest.raises(
            RuntimeError,
            match="No TRT-LLM attention FMHA library supports this request",
        ) as exc:
            attn.forward(qkv, None, None, metadata)
        assert "TLLM_FMHA_LIBS" not in str(exc.value)


@pytest.mark.post_merge
@_NEEDS_GPU
def test_unfused_context_without_paged_context_is_admitted():
    with native_batch(_UNFUSED_DTYPE, num_contexts=1, num_generations=0) as batch:
        assert _is_supported(UnfusedFmha, batch)


@pytest.mark.post_merge
@_NEEDS_GPU
def test_generation_only_batch_skips_the_paged_context_refusal():
    with native_batch(
        _UNFUSED_DTYPE, num_contexts=0, num_generations=2, chunked_prefill=True
    ) as batch:
        assert _is_supported(FallbackFmha, batch)


@pytest.mark.post_merge
@pytest.mark.skipif(
    not torch.cuda.is_available() or not 100 <= get_sm_version() < 110,
    reason="trtllm-gen kernels need an SM100-family GPU",
)
@pytest.mark.parametrize("tokens_per_block", [16, 64, 128])
@pytest.mark.parametrize(
    "num_contexts,num_generations", [(1, 0), (0, 2)], ids=["paged_prefill", "generation"]
)
def test_trtllm_gen_serves_page_sizes_outside_the_cubin_table(
    tokens_per_block, num_contexts, num_generations
):
    with native_batch(
        torch.bfloat16,
        num_contexts=num_contexts,
        num_generations=num_generations,
        chunked_prefill=True,
        tokens_per_block=tokens_per_block,
    ) as batch:
        assert _is_supported(TrtllmGenFmha, batch)


@pytest.mark.post_merge
@pytest.mark.skipif(
    not torch.cuda.is_available() or not 100 <= get_sm_version() < 110,
    reason="trtllm-gen NVFP4-KV kernels need an SM100-family GPU",
)
@pytest.mark.parametrize("tokens_per_block", [16, 32, 64])
@pytest.mark.parametrize(
    "num_contexts,num_generations", [(1, 0), (0, 2)], ids=["paged_prefill", "generation"]
)
def test_trtllm_gen_serves_nvfp4_kv_across_page_sizes(
    tokens_per_block: int, num_contexts: int, num_generations: int
) -> None:
    quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, kv_cache_quant_algo=QuantAlgo.NVFP4)
    with native_batch(
        torch.bfloat16,
        num_contexts=num_contexts,
        num_generations=num_generations,
        chunked_prefill=True,
        tokens_per_block=tokens_per_block,
        head_dim=128,
        quant_config=quant_config,
    ) as batch:
        attn, _, qkv = batch
        scales = torch.ones(3, dtype=torch.float32, device=qkv.device)
        output = torch.empty(
            (qkv.shape[0], attn.num_heads * attn.head_dim),
            dtype=torch.float8_e4m3fn,
            device=qkv.device,
        )
        assert _is_supported(
            TrtllmGenFmha,
            batch,
            output=output,
            out_scale=torch.ones(1, dtype=torch.float32, device=qkv.device),
            kv_scale_orig_quant=scales,
            kv_scale_quant_orig=scales,
        )


@pytest.mark.post_merge
@_NEEDS_GPU
def test_unfused_declines_fp8_output():
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 output needs SM89 or newer")
    with native_batch(torch.bfloat16, num_contexts=1, num_generations=0) as batch:
        attn, _, qkv = batch
        output = torch.empty(
            (qkv.shape[0], attn.num_heads * attn.head_dim),
            dtype=torch.float8_e4m3fn,
            device=qkv.device,
        )
        assert not _is_supported(UnfusedFmha, batch, output=output)
