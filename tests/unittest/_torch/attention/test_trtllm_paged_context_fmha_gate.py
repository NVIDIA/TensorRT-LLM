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

Also covers unquantized BF16/FP16 KV caches with NVFP4 or FP8 output so
context FMHA keeps BF16/FP16 Q/K/V math and backends preserve output scales.
"""

import contextlib
from collections.abc import Iterator
from copy import copy
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from fmha_test_utils import native_batch, native_forward_args

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.fmha.fallback import FallbackFmha
from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha
from tensorrt_llm._torch.attention.backends.fmha.unfused import UnfusedFmha
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionRuntimeFeatures,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import Nvfp4Gemm
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm._utils import get_sm_version, torch_dtype_to_binding
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig
from tensorrt_llm.quantization.mode import QuantMode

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
    return fmha_cls(attn.attn_layer_config).is_supported(qkv, None, None, metadata, forward_args)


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


def _sdpa_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, is_causal: bool
) -> torch.Tensor:
    hq, hkv = q.shape[1], k.shape[1]
    q_t = q.transpose(0, 1).unsqueeze(0).float()
    k_t = k.transpose(0, 1).unsqueeze(0).float()
    v_t = v.transpose(0, 1).unsqueeze(0).float()
    if hq != hkv:
        k_t = k_t.repeat_interleave(hq // hkv, dim=1)
        v_t = v_t.repeat_interleave(hq // hkv, dim=1)
    if is_causal and q.shape[0] != k.shape[0]:
        past = k.shape[0] - q.shape[0]
        q_idx = torch.arange(q.shape[0], device=q.device).unsqueeze(1) + past
        k_idx = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
        out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=k_idx <= q_idx)
    else:
        out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=is_causal)
    return out.squeeze(0).transpose(0, 1).reshape(q.shape[0], -1)


@contextlib.contextmanager
def _unquantized_paged_kv_layer(
    dtype: torch.dtype,
    *,
    total_tokens: int,
    num_heads: int = 16,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    quant_config: QuantConfig | None = None,
) -> Iterator[tuple[KVCacheManager, TrtllmAttention]]:
    manager = KVCacheManager(
        KvCacheConfig(max_tokens=1024, enable_block_reuse=False),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tokens_per_block=32,
        max_seq_len=1024,
        max_batch_size=4,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=torch_dtype_to_binding(dtype),
    )
    try:
        attn = TrtllmAttention(
            layer_idx=0,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            quant_config=quant_config,
        )
        manager.add_dummy_requests([0], [total_tokens])
        yield manager, attn
    finally:
        manager.shutdown()


def _make_paged_meta(
    manager: KVCacheManager, *, is_gen: bool, seq_len: int, prompt_len: int, cached: int
) -> TrtllmAttentionMetadata:
    meta = TrtllmAttentionMetadata(
        max_num_requests=4,
        max_num_tokens=1024,
        kv_cache_manager=manager,
        runtime_features=AttentionRuntimeFeatures(chunked_prefill=True),
        num_contexts=0 if is_gen else 1,
        seq_lens=torch.tensor([seq_len], dtype=torch.int),
        request_ids=[0],
        prompt_lens=[prompt_len],
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[cached]),
    )
    meta.prepare()
    return meta


def _assert_attention_close(
    got: torch.Tensor, ref: torch.Tensor, *, min_cos: float, label: str
) -> None:
    assert torch.isfinite(got).all()
    cos = F.cosine_similarity(got.reshape(-1), ref.reshape(-1), dim=0).item()
    assert cos > min_cos, f"{label} cosine too low: {cos:.5f}"
    ratio = (got.abs().mean() / ref.abs().mean()).item()
    assert 0.9 <= ratio <= 1.1, f"{label} scale mismatch: {ratio:.4f}"


@pytest.mark.skipif(
    not torch.cuda.is_available() or not 100 <= get_sm_version() < 110,
    reason="trtllm-gen NVFP4-output kernels need an SM100-family GPU",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_paged_context_nvfp4_output_with_unquantized_kv_cache(dtype: torch.dtype) -> None:
    """Paged context and decode with NVFP4 output keep BF16/FP16 math over unquantized KV."""
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_dim = 16, 8, 128
    chunk1_len, chunk2_len = 24, 16
    total_ctx_len = chunk1_len + chunk2_len
    out_scale_val = 2.0

    with _unquantized_paged_kv_layer(
        dtype,
        total_tokens=total_ctx_len + 1,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
    ) as (manager, attn):
        out_scale = torch.tensor([out_scale_val], dtype=torch.float32, device="cuda")
        q_ctx = torch.randn(total_ctx_len, num_heads, head_dim, dtype=dtype, device="cuda") * 0.5
        k_ctx = torch.randn(total_ctx_len, num_kv_heads, head_dim, dtype=dtype, device="cuda") * 0.5
        v_ctx = torch.randn(total_ctx_len, num_kv_heads, head_dim, dtype=dtype, device="cuda") * 0.5

        for start, length in ((0, chunk1_len), (chunk1_len, chunk2_len)):
            qkv_chunk = (
                torch.cat(
                    [
                        q_ctx[start : start + length],
                        k_ctx[start : start + length],
                        v_ctx[start : start + length],
                    ],
                    dim=1,
                )
                .reshape(length, -1)
                .contiguous()
            )
            meta_ctx = _make_paged_meta(
                manager, is_gen=False, seq_len=length, prompt_len=length, cached=start
            )
            assert attn.use_nvfp4_output(meta_ctx, PredefinedAttentionMask.CAUSAL)
            outs = attn.create_output(
                qkv_chunk,
                is_quantize_output=True,
                metadata=meta_ctx,
                attention_mask=PredefinedAttentionMask.CAUSAL,
                is_gen_only=False,
            )
            assert len(outs) == 2
            attn.forward(
                qkv_chunk,
                None,
                None,
                meta_ctx,
                forward_args=AttentionForwardArgs(
                    output=outs[0], output_sf=outs[1], out_scale=out_scale
                ),
            )
            got = Nvfp4Gemm._dequantize(outs[0], outs[1]) / out_scale_val
            ref = _sdpa_reference(
                q_ctx[start : start + length],
                k_ctx[: start + length],
                v_ctx[: start + length],
                is_causal=True,
            )
            _assert_attention_close(got, ref, min_cos=0.98, label="paged context NVFP4 output")

        q_gen = torch.randn(1, num_heads, head_dim, dtype=dtype, device="cuda") * 0.5
        k_gen = torch.randn(1, num_kv_heads, head_dim, dtype=dtype, device="cuda") * 0.5
        v_gen = torch.randn(1, num_kv_heads, head_dim, dtype=dtype, device="cuda") * 0.5
        qkv_gen = torch.cat([q_gen, k_gen, v_gen], dim=1).reshape(1, -1).contiguous()
        meta_gen = _make_paged_meta(
            manager, is_gen=True, seq_len=1, prompt_len=total_ctx_len, cached=total_ctx_len
        )
        outs_gen = attn.create_output(
            qkv_gen,
            is_quantize_output=True,
            metadata=meta_gen,
            attention_mask=PredefinedAttentionMask.CAUSAL,
            is_gen_only=True,
        )
        assert len(outs_gen) == 2
        attn.forward(
            qkv_gen,
            None,
            None,
            meta_gen,
            forward_args=AttentionForwardArgs(
                output=outs_gen[0], output_sf=outs_gen[1], out_scale=out_scale
            ),
        )
        got_gen = Nvfp4Gemm._dequantize(outs_gen[0], outs_gen[1]) / out_scale_val
        ref_gen = _sdpa_reference(
            q_gen,
            torch.cat([k_ctx, k_gen], dim=0),
            torch.cat([v_ctx, v_gen], dim=0),
            is_causal=False,
        )
        _assert_attention_close(got_gen, ref_gen, min_cos=0.98, label="generation NVFP4 output")


@pytest.mark.skipif(
    not torch.cuda.is_available() or not 100 <= get_sm_version() < 110,
    reason="trtllm-gen FP8-output kernels need an SM100-family GPU",
)
def test_paged_context_fp8_output_with_unquantized_kv_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Paged context and decode with FP8 output read BF16 KV cache as BF16 and apply out_scale."""
    monkeypatch.setenv("TLLM_FMHA_LIBS", "trtllm_gen")
    torch.manual_seed(1)
    num_heads, num_kv_heads, head_dim = 16, 8, 128
    ctx_len = 32
    out_scale_val = 2.0

    with _unquantized_paged_kv_layer(torch.bfloat16, total_tokens=ctx_len + 1) as (manager, attn):
        out_scale = torch.tensor([out_scale_val], dtype=torch.float32, device="cuda")
        q_ctx = torch.randn(ctx_len, num_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        k_ctx = (
            torch.randn(ctx_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        )
        v_ctx = (
            torch.randn(ctx_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        )
        qkv_ctx = torch.cat([q_ctx, k_ctx, v_ctx], dim=1).reshape(ctx_len, -1).contiguous()
        meta_ctx = _make_paged_meta(
            manager, is_gen=False, seq_len=ctx_len, prompt_len=ctx_len, cached=0
        )
        out_ctx = torch.empty(
            (ctx_len, num_heads * head_dim), dtype=torch.float8_e4m3fn, device="cuda"
        )
        attn.forward(
            qkv_ctx,
            None,
            None,
            meta_ctx,
            forward_args=AttentionForwardArgs(output=out_ctx, out_scale=out_scale),
        )
        got_ctx = out_ctx.float() / out_scale_val
        ref_ctx = _sdpa_reference(q_ctx, k_ctx, v_ctx, is_causal=True)
        _assert_attention_close(got_ctx, ref_ctx, min_cos=0.99, label="paged context FP8 output")

        q_gen = torch.randn(1, num_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        k_gen = torch.randn(1, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        v_gen = torch.randn(1, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        qkv_gen = torch.cat([q_gen, k_gen, v_gen], dim=1).reshape(1, -1).contiguous()
        meta_gen = _make_paged_meta(
            manager, is_gen=True, seq_len=1, prompt_len=ctx_len, cached=ctx_len
        )
        out_gen = torch.empty((1, num_heads * head_dim), dtype=torch.float8_e4m3fn, device="cuda")
        attn.forward(
            qkv_gen,
            None,
            None,
            meta_gen,
            forward_args=AttentionForwardArgs(output=out_gen, out_scale=out_scale),
        )
        got_gen = out_gen.float() / out_scale_val
        ref_gen = _sdpa_reference(
            q_gen,
            torch.cat([k_ctx, k_gen], dim=0),
            torch.cat([v_ctx, v_gen], dim=0),
            is_causal=False,
        )
        _assert_attention_close(got_gen, ref_gen, min_cos=0.99, label="generation FP8 output")


@_NEEDS_GPU
def test_mmha_generation_fp8_output_with_unquantized_paged_kv_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MMHA generation quantizes FP8 output with out_scale even when paged context is BF16."""
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 output needs SM89 or newer")
    torch.manual_seed(2)
    num_heads, num_kv_heads, head_dim = 16, 8, 128
    ctx_len = 16
    out_scale_val = 2.0

    with _unquantized_paged_kv_layer(torch.bfloat16, total_tokens=ctx_len + 1) as (manager, attn):
        q_ctx = torch.randn(ctx_len, num_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        k_ctx = (
            torch.randn(ctx_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        )
        v_ctx = (
            torch.randn(ctx_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        )
        qkv_ctx = torch.cat([q_ctx, k_ctx, v_ctx], dim=1).reshape(ctx_len, -1).contiguous()
        meta_ctx = _make_paged_meta(
            manager, is_gen=False, seq_len=ctx_len, prompt_len=ctx_len, cached=0
        )
        attn.forward(qkv_ctx, None, None, meta_ctx)

        monkeypatch.setenv("TLLM_FMHA_LIBS", "mmha")
        attn_mmha = TrtllmAttention(
            layer_idx=0, num_heads=num_heads, head_dim=head_dim, num_kv_heads=num_kv_heads
        )
        q_gen = torch.randn(1, num_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        k_gen = torch.randn(1, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        v_gen = torch.randn(1, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        qkv_gen = torch.cat([q_gen, k_gen, v_gen], dim=1).reshape(1, -1).contiguous()
        meta_gen = _make_paged_meta(
            manager, is_gen=True, seq_len=1, prompt_len=ctx_len, cached=ctx_len
        )

        out_scale = torch.tensor([out_scale_val], dtype=torch.float32, device="cuda")
        # Second row guards against full-width BF16 stores overwriting past the FP8 buffer.
        guarded = torch.full((2, num_heads * head_dim), 0x5A, dtype=torch.uint8, device="cuda")
        out_gen = guarded[0:1].view(torch.float8_e4m3fn)
        attn_mmha.forward(
            qkv_gen,
            None,
            None,
            meta_gen,
            forward_args=AttentionForwardArgs(output=out_gen, out_scale=out_scale),
        )
        assert torch.equal(guarded[1], torch.full_like(guarded[1], 0x5A))
        got_gen = out_gen.float() / out_scale_val
        ref_gen = _sdpa_reference(
            q_gen,
            torch.cat([k_ctx, k_gen], dim=0),
            torch.cat([v_ctx, v_gen], dim=0),
            is_causal=False,
        )
        _assert_attention_close(got_gen, ref_gen, min_cos=0.99, label="MMHA FP8 output")


@_NEEDS_GPU
def test_mmha_generation_bf16_output_with_fp8_paged_kv_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MMHA generation with FP8 paged KV cache and BF16 output needs no output quant scale."""
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 KV cache needs SM89 or newer")
    torch.manual_seed(3)
    num_heads, num_kv_heads, head_dim = 16, 8, 128
    ctx_len = 16
    fp8_kv_quant = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8)
    manager = KVCacheManager(
        KvCacheConfig(max_tokens=1024, enable_block_reuse=False),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tokens_per_block=32,
        max_seq_len=1024,
        max_batch_size=4,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=tensorrt_llm.bindings.DataType.FP8,
    )
    try:
        attn = TrtllmAttention(
            layer_idx=0,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            quant_config=fp8_kv_quant,
        )
        manager.add_dummy_requests([0], [ctx_len + 1])
        q_ctx = torch.randn(ctx_len, num_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        k_ctx = (
            torch.randn(ctx_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        )
        v_ctx = (
            torch.randn(ctx_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        )
        qkv_ctx = torch.cat([q_ctx, k_ctx, v_ctx], dim=1).reshape(ctx_len, -1).contiguous()
        meta_ctx = _make_paged_meta(
            manager, is_gen=False, seq_len=ctx_len, prompt_len=ctx_len, cached=0
        )
        attn.forward(qkv_ctx, None, None, meta_ctx)

        monkeypatch.setenv("TLLM_FMHA_LIBS", "mmha")
        attn_mmha = TrtllmAttention(
            layer_idx=0,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            quant_config=fp8_kv_quant,
        )
        q_gen = torch.randn(1, num_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        k_gen = torch.randn(1, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        v_gen = torch.randn(1, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        qkv_gen = torch.cat([q_gen, k_gen, v_gen], dim=1).reshape(1, -1).contiguous()
        meta_gen = _make_paged_meta(
            manager, is_gen=True, seq_len=1, prompt_len=ctx_len, cached=ctx_len
        )
        out_gen = attn_mmha.forward(qkv_gen, None, None, meta_gen)
        assert isinstance(out_gen, torch.Tensor)
        ref_gen = _sdpa_reference(
            q_gen,
            torch.cat([k_ctx, k_gen], dim=0),
            torch.cat([v_ctx, v_gen], dim=0),
            is_causal=False,
        )
        _assert_attention_close(
            out_gen.float(), ref_gen, min_cos=0.98, label="MMHA FP8-KV BF16 output"
        )
    finally:
        manager.shutdown()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not 100 <= get_sm_version() < 110,
    reason="trtllm-gen FP8-output cross-attention kernels need an SM100-family GPU",
)
def test_cross_attention_fp8_output_with_unquantized_kv_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-attention with BF16 KV cache and FP8 output keeps BF16 math even without paged_context_fmha."""
    monkeypatch.setenv("TLLM_FMHA_LIBS", "trtllm_gen")
    torch.manual_seed(4)
    num_heads, num_kv_heads, head_dim = 16, 8, 128
    q_len, kv_len = 8, 24
    out_scale_val = 2.0
    manager = KVCacheManager(
        KvCacheConfig(max_tokens=1024, enable_block_reuse=False),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.CROSS,
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tokens_per_block=32,
        max_seq_len=1024,
        max_batch_size=4,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=torch_dtype_to_binding(torch.bfloat16),
    )
    try:
        attn = TrtllmAttention(
            layer_idx=0, num_heads=num_heads, head_dim=head_dim, num_kv_heads=num_kv_heads
        )
        manager.add_dummy_requests([0], [kv_len])
        q = torch.randn(q_len, num_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        k = torch.randn(kv_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        v = torch.randn(kv_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.5
        meta = TrtllmAttentionMetadata(
            max_num_requests=4,
            max_num_tokens=1024,
            kv_cache_manager=manager,
            runtime_features=AttentionRuntimeFeatures(chunked_prefill=False, cache_reuse=False),
            num_contexts=1,
            seq_lens=torch.tensor([q_len], dtype=torch.int),
            seq_lens_kv=torch.tensor([kv_len], dtype=torch.int),
            request_ids=[0],
            prompt_lens=[q_len],
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
        )
        meta.prepare()
        assert meta.is_cross and not meta.use_paged_context_fmha
        out_scale = torch.tensor([out_scale_val], dtype=torch.float32, device="cuda")
        out = torch.empty((q_len, num_heads * head_dim), dtype=torch.float8_e4m3fn, device="cuda")
        attn.forward(
            q.reshape(q_len, -1).contiguous(),
            k.reshape(kv_len, -1).contiguous(),
            v.reshape(kv_len, -1).contiguous(),
            meta,
            forward_args=AttentionForwardArgs(
                output=out,
                out_scale=out_scale,
                attention_mask=PredefinedAttentionMask.FULL,
            ),
        )
        got = out.float() / out_scale_val
        ref = _sdpa_reference(q, k, v, is_causal=False)
        _assert_attention_close(got, ref, min_cos=0.99, label="cross-attention FP8 output")
    finally:
        manager.shutdown()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not 100 <= get_sm_version() < 110,
    reason="trtllm-gen NVFP4-output probe needs an SM100-family GPU",
)
def test_packed_context_nvfp4_output_probe_requires_quantized_kv_cache() -> None:
    """Packed-QKV NVFP4 output does not silently enable unscaled FP8 QKV for BF16/FP16 KV."""
    fp8_kv_mode = int(QuantMode.from_quant_algo(kv_cache_quant_algo=QuantAlgo.FP8))
    assert not torch.ops.trtllm.attention_supports_nvfp4_output(
        16, 8, 128, 32, 1, 0, False, False, True, True, True
    )
    assert torch.ops.trtllm.attention_supports_nvfp4_output(
        16, 8, 128, 32, 1, 0, True, False, True, True, True
    )
    assert torch.ops.trtllm.attention_supports_nvfp4_output(
        16, 8, 128, 32, 1, fp8_kv_mode, False, False, True, True, True
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not 100 <= get_sm_version() < 110,
    reason="trtllm-gen NVFP4-output probe needs an SM100-family GPU",
)
def test_nvfp4_output_probe_declines_without_kv_cache_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Layers without a KV cache manager run PACKED_QKV and must not probe paged-KV NVFP4."""
    monkeypatch.setenv("TRTLLM_ENABLE_ATTENTION_NVFP4_OUTPUT", "1")
    monkeypatch.setenv("TLLM_FMHA_LIBS", "trtllm_gen")
    with _unquantized_paged_kv_layer(
        torch.bfloat16,
        total_tokens=16,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
    ) as (manager, attn):
        meta_paged = TrtllmAttentionMetadata(
            max_num_requests=4,
            max_num_tokens=1024,
            kv_cache_manager=manager,
            runtime_features=AttentionRuntimeFeatures(cache_reuse=True),
            num_contexts=1,
            seq_lens=torch.tensor([16], dtype=torch.int),
            request_ids=[0],
            prompt_lens=[16],
        )
        assert attn.use_nvfp4_output(meta_paged, PredefinedAttentionMask.FULL)

        meta_no_mgr = TrtllmAttentionMetadata(
            max_num_requests=4,
            max_num_tokens=1024,
            max_seq_len=1024,
            kv_cache_manager=None,
            runtime_features=AttentionRuntimeFeatures(cache_reuse=True),
            num_contexts=1,
            seq_lens=torch.tensor([16], dtype=torch.int),
            request_ids=[0],
            prompt_lens=[16],
        )
        assert not attn.use_nvfp4_output(meta_no_mgr, PredefinedAttentionMask.FULL)
