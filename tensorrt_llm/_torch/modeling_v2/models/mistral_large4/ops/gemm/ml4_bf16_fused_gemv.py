# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SM103 BF16 Tensor-Core split-K GEMV + cache-update ops for Mistral Large 4 (M <= 16).

Provides:
* ``ml4_wkv_a_rmsnorm_rope_append``: single-launch 63L ``wkv_a`` + ``RMSNorm`` + ``ds_mla_rope_append``.
* ``ml4_ix_wk_wp_cache_update``: single-launch 44L ``ix_wk_wp`` + ``indexer_k_cache_update`` -> ``kw_w``.
"""

from __future__ import annotations

import threading
from typing import Optional

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

__all__ = [
    "BF16_FUSED_MAX_TOKENS",
    "BF16_FUSED_WIDE_MAX_TOKENS",
    "Ml4IxWkWpCacheUpdate",
    "Ml4WkvARmsnormRopeAppend",
    "ml4_ix_wk_wp_cache_update",
    "ml4_wkv_a_rmsnorm_rope_append",
    "precompile_ix_wk_wp",
    "precompile_wkv_a_append",
]

# Legacy M <= 8 cap preserved for sm_103__tp callers; M in (8, 16] uses the dedicated
# max_tokens=16 kernel specialization without changing sm_103__tp's M <= 8 kernel or contracts.
BF16_FUSED_MAX_TOKENS = 8
BF16_FUSED_WIDE_MAX_TOKENS = 16
_SUPPORTED_MAX_TOKENS = (BF16_FUSED_MAX_TOKENS, BF16_FUSED_WIDE_MAX_TOKENS)
_VALID_SPLIT_K = (1, 2, 3, 4, 8)
_BAR_WORDS = 32  # 128-byte cache-line padded barrier counter
_INITIAL_STREAM_SLOTS = 4

_LOCK = threading.Lock()
_WKV_A_COMPILED: dict[tuple, object] = {}
_IX_KW_COMPILED: dict[tuple, object] = {}
_POOLS: dict[int, "_StreamWorkspacePool"] = {}


def _resolve_max_tokens(m: int) -> int:
    return BF16_FUSED_MAX_TOKENS if m <= BF16_FUSED_MAX_TOKENS else BF16_FUSED_WIDE_MAX_TOKENS


def _default_wkv_split_k(k_in: int) -> int:
    for sk in (2, 1):
        if k_in % (sk * 256) == 0:
            return sk
    return 1


def _default_ix_split_k(k_in: int, include_wp: bool = True) -> int:
    candidates = (8, 4, 2, 1) if include_wp else (2, 1)
    for sk in candidates:
        if k_in % (sk * 256) == 0:
            return sk
    return 1


class _StreamWorkspacePool:
    """Per-stream L2-resident reduction workspace + barrier pool (CUDA-graph & side-stream safe)."""

    def __init__(self, device: torch.device):
        self._device = device
        self._lock = threading.Lock()
        self._stream_to_slot: dict[int, int] = {}
        self._next_free = 0
        self._wkv_slots = [self._alloc_wkv() for _ in range(_INITIAL_STREAM_SLOTS)]
        self._ix_slots = [self._alloc_ix() for _ in range(_INITIAL_STREAM_SLOTS)]

    def _alloc_wkv(self) -> tuple[torch.Tensor, torch.Tensor]:
        red = torch.empty(
            BF16_FUSED_WIDE_MAX_TOKENS * 512,
            dtype=torch.bfloat16,
            device=self._device,
        )
        bar = torch.zeros(_BAR_WORDS, dtype=torch.int32, device=self._device)
        return red, bar

    def _alloc_ix(self) -> tuple[torch.Tensor, torch.Tensor]:
        red = torch.empty(
            BF16_FUSED_WIDE_MAX_TOKENS * 128,
            dtype=torch.bfloat16,
            device=self._device,
        )
        bar = torch.zeros(_BAR_WORDS, dtype=torch.int32, device=self._device)
        return red, bar

    def _slot_index(self) -> int:
        sid = int(torch.cuda.current_stream(self._device).cuda_stream)
        with self._lock:
            idx = self._stream_to_slot.get(sid)
            if idx is not None:
                return idx
            if self._next_free < len(self._wkv_slots):
                idx = self._next_free
                self._next_free += 1
                self._stream_to_slot[sid] = idx
                return idx
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "ml4_bf16_fused_gemv: exhausted preallocated stream workspace slots during "
                    "CUDA graph capture"
                )
            idx = len(self._wkv_slots)
            self._wkv_slots.append(self._alloc_wkv())
            self._ix_slots.append(self._alloc_ix())
            self._next_free = idx + 1
            self._stream_to_slot[sid] = idx
            return idx

    def wkv_slot(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._wkv_slots[self._slot_index()]

    def ix_slot(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._ix_slots[self._slot_index()]


def _pool_for(device: torch.device) -> _StreamWorkspacePool:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    pool = _POOLS.get(dev_idx)
    if pool is None:
        with _LOCK:
            pool = _POOLS.get(dev_idx)
            if pool is None:
                pool = _POOLS[dev_idx] = _StreamWorkspacePool(device)
    return pool


def _compile_wkv_a(
    device: torch.device,
    k_in: int,
    split_k: int,
    is_rope: bool,
    tpb: int,
    pos_i64: bool,
    use_pdl: bool,
    max_tokens: int = BF16_FUSED_MAX_TOKENS,
):
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    from ...kernels import _ml4_bf16_fused_gemv_dsl as dsl

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, k_in, split_k, is_rope, tpb, pos_i64, use_pdl, max_tokens)
    fn = _WKV_A_COMPILED.get(key)
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"ml4_wkv_a_rmsnorm_rope_append must be precompiled before CUDA graph capture ({key})"
        )
    with _LOCK:
        fn = _WKV_A_COMPILED.get(key)
        if fn is None:
            with torch.cuda.device(dev_idx):
                stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
                kernel_obj = dsl.Ml4WkvARmsnormRopeAppendKernel(
                    k_in=k_in,
                    split_k=split_k,
                    is_rope=is_rope,
                    tpb=tpb,
                    pos_i64=pos_i64,
                    use_pdl=use_pdl,
                    max_tokens=max_tokens,
                )
                fn = _WKV_A_COMPILED[key] = cute.compile(
                    kernel_obj,
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int32(1),
                    cutlass.Int64(0),
                    cutlass.Float32(1e-6),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int32(0),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int64(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    stream,
                )
    return fn


def _compile_ix_kw(
    device: torch.device,
    k_in: int,
    split_k: int,
    cache_contiguous: bool,
    pos_i64: bool,
    use_pdl: bool,
    include_wp: bool = True,
    max_tokens: int = BF16_FUSED_MAX_TOKENS,
):
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    from ...kernels import _ml4_bf16_fused_gemv_dsl as dsl

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, k_in, split_k, cache_contiguous, pos_i64, use_pdl, include_wp, max_tokens)
    fn = _IX_KW_COMPILED.get(key)
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"ml4_ix_wk_wp_cache_update must be precompiled before CUDA graph capture ({key})"
        )
    with _LOCK:
        fn = _IX_KW_COMPILED.get(key)
        if fn is None:
            with torch.cuda.device(dev_idx):
                stream = cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
                kernel_obj = dsl.Ml4IxWkWpCacheUpdateKernel(
                    k_in=k_in,
                    split_k=split_k,
                    cache_contiguous=cache_contiguous,
                    pos_i64=pos_i64,
                    use_pdl=use_pdl,
                    include_wp=include_wp,
                    max_tokens=max_tokens,
                )
                fn = _IX_KW_COMPILED[key] = cute.compile(
                    kernel_obj,
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int32(1),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int32(0),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    cutlass.Int32(1),
                    cutlass.Int32(1),
                    cutlass.Int32(1),
                    cutlass.Int64(1),
                    cutlass.Int64(1),
                    cutlass.Int64(1),
                    cutlass.Int64(1),
                    cutlass.Int64(0),
                    cutlass.Int64(0),
                    stream,
                )
    return fn


def precompile_wkv_a_append(
    k_in: int,
    device: torch.device,
    *,
    tpb: int = 32,
    pos_dtype: torch.dtype = torch.int32,
    split_k: Optional[int] = None,
    use_pdl: Optional[bool] = None,
    max_tokens: int = BF16_FUSED_MAX_TOKENS,
) -> None:
    """Precompile RoPE & NoPE ``Ml4WkvARmsnormRopeAppendKernel`` variants and workspace pool."""
    if max_tokens not in _SUPPORTED_MAX_TOKENS:
        raise ValueError(
            f"precompile_wkv_a_append: max_tokens must be in {_SUPPORTED_MAX_TOKENS}, got {max_tokens}"
        )
    if use_pdl is None:
        use_pdl = get_env_enable_pdl()
    _pool_for(device)
    pos_i64 = pos_dtype == torch.int64
    resolved_sk = int(split_k) if split_k is not None else _default_wkv_split_k(k_in)
    for is_rope in (True, False):
        _compile_wkv_a(
            device, k_in, resolved_sk, is_rope, tpb, pos_i64, bool(use_pdl), int(max_tokens)
        )


def precompile_ix_wk_wp(
    k_in: int,
    device: torch.device,
    *,
    pos_dtype: torch.dtype = torch.int32,
    split_k: Optional[int] = None,
    use_pdl: Optional[bool] = None,
    include_wp: bool = True,
    max_tokens: int = BF16_FUSED_MAX_TOKENS,
) -> None:
    """Precompile contiguous & strided ``Ml4IxWkWpCacheUpdateKernel`` variants and workspace pool."""
    if max_tokens not in _SUPPORTED_MAX_TOKENS:
        raise ValueError(
            f"precompile_ix_wk_wp: max_tokens must be in {_SUPPORTED_MAX_TOKENS}, got {max_tokens}"
        )
    if use_pdl is None:
        use_pdl = get_env_enable_pdl()
    _pool_for(device)
    pos_i64 = pos_dtype == torch.int64
    resolved_sk = (
        int(split_k) if split_k is not None else _default_ix_split_k(k_in, include_wp=include_wp)
    )
    for cache_contiguous in (True, False):
        _compile_ix_kw(
            device,
            k_in,
            resolved_sk,
            cache_contiguous,
            pos_i64,
            bool(use_pdl),
            bool(include_wp),
            int(max_tokens),
        )


class Ml4WkvARmsnormRopeAppend(OpWrapper):
    """Single-launch ``wkv_a`` BF16 Tensor-Core GEMV + ``RMSNorm`` + ``ds_mla_rope_append``."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="ML4 SM103 RoPE owner wkv_a+RMSNorm+append M=4", spec=dict(m=4, rope=True)),
        Cell(why="ML4 SM103 RoPE owner wkv_a+RMSNorm+append M=8", spec=dict(m=8, rope=True)),
        Cell(why="ML4 SM103 RoPE owner wkv_a+RMSNorm+append M=16", spec=dict(m=16, rope=True)),
        Cell(why="ML4 SM103 NoPE owner wkv_a+RMSNorm+append M=4", spec=dict(m=4, rope=False)),
        Cell(why="ML4 SM103 NoPE owner wkv_a+RMSNorm+append M=8", spec=dict(m=8, rope=False)),
        Cell(why="ML4 SM103 NoPE owner wkv_a+RMSNorm+append M=16", spec=dict(m=16, rope=False)),
    )

    def is_valid(
        self,
        x: torch.Tensor,
        wkv_a_t: torch.Tensor,
        kv_norm: torch.Tensor,
        eps: float,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        req_idx: torch.Tensor,
        block_table: torch.Tensor,
        latent_pool: torch.Tensor,
        pool_row: int,
        is_rope: bool,
        *,
        split_k: Optional[int] = None,
        use_pdl: Optional[bool] = None,
    ) -> None:
        del eps, pool_row, use_pdl
        m, k = x.shape
        w_rowmajor = wkv_a_t.t()
        expected_n = 576 if is_rope else 512
        resolved_sk = int(split_k) if split_k is not None else _default_wkv_split_k(k)
        if (
            m <= 0
            or m > BF16_FUSED_WIDE_MAX_TOKENS
            or resolved_sk not in _VALID_SPLIT_K
            or k % (resolved_sk * 256) != 0
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.data_ptr() % 16 != 0
            or w_rowmajor.dtype != torch.bfloat16
            or not w_rowmajor.is_contiguous()
            or w_rowmajor.data_ptr() % 16 != 0
            or tuple(w_rowmajor.shape) != (expected_n, k)
            or kv_norm.dtype != torch.bfloat16
            or not kv_norm.is_contiguous()
            or tuple(kv_norm.shape) != (512,)
            or positions.dtype not in (torch.int32, torch.int64)
            or not positions.is_contiguous()
            or rope_table.dtype != torch.float32
            or not rope_table.is_contiguous()
            or req_idx.dtype != torch.int32
            or not req_idx.is_contiguous()
            or block_table.dtype != torch.int32
            or block_table.stride(1) != 1
            or latent_pool.dtype != torch.uint8
            or not latent_pool.is_contiguous()
            or latent_pool.dim() != 4
            or latent_pool.shape[3] != 656
        ):
            raise ValueError(
                f"ml4_wkv_a_rmsnorm_rope_append: invalid operands "
                f"(x={tuple(x.shape)}, w={tuple(w_rowmajor.shape)}, is_rope={is_rope}, split_k={resolved_sk})"
            )

    def __call__(
        self,
        x: torch.Tensor,
        wkv_a_t: torch.Tensor,
        kv_norm: torch.Tensor,
        eps: float,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        req_idx: torch.Tensor,
        block_table: torch.Tensor,
        latent_pool: torch.Tensor,
        pool_row: int,
        is_rope: bool,
        *,
        split_k: Optional[int] = None,
        use_pdl: Optional[bool] = None,
    ) -> torch.Tensor:
        import cuda.bindings.driver as cuda_driver

        self.is_valid(
            x,
            wkv_a_t,
            kv_norm,
            eps,
            positions,
            rope_table,
            req_idx,
            block_table,
            latent_pool,
            pool_row,
            is_rope,
            split_k=split_k,
            use_pdl=use_pdl,
        )
        m, k = x.shape
        w_rowmajor = wkv_a_t.t()
        resolved_sk = int(split_k) if split_k is not None else _default_wkv_split_k(k)
        num_blocks, owners, tpb, _ = latent_pool.shape
        pos_i64 = positions.dtype == torch.int64
        if use_pdl is None:
            use_pdl = get_env_enable_pdl()
        max_tokens = _resolve_max_tokens(m)

        fn = _compile_wkv_a(
            x.device, k, resolved_sk, bool(is_rope), int(tpb), pos_i64, bool(use_pdl), max_tokens
        )
        red, bar = _pool_for(x.device).wkv_slot()
        stream = cuda_driver.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        fn(
            int(x.data_ptr()),
            int(w_rowmajor.data_ptr()),
            int(m),
            int(kv_norm.data_ptr()),
            float(eps),
            int(positions.data_ptr()),
            int(rope_table.data_ptr()),
            int(rope_table.shape[0] - 1),
            int(req_idx.data_ptr()),
            int(block_table.data_ptr()),
            int(block_table.stride(0)),
            int(block_table.shape[0]),
            int(block_table.shape[1]),
            int(latent_pool.data_ptr()),
            int(num_blocks),
            int(owners),
            int(pool_row),
            int(red.data_ptr()),
            int(bar.data_ptr()),
            stream,
        )
        return latent_pool

    def reference(
        self,
        x: torch.Tensor,
        wkv_a_t: torch.Tensor,
        kv_norm: torch.Tensor,
        eps: float,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        req_idx: torch.Tensor,
        block_table: torch.Tensor,
        latent_pool: torch.Tensor,
        pool_row: int,
        is_rope: bool,
        **kwargs,
    ) -> torch.Tensor:
        del kwargs
        from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import (
            flashinfer_rmsnorm,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ds_mla_rope_append import (  # noqa: E501
            ds_mla_rope_append,
        )

        ref_pool = latent_pool.clone()
        kv = torch.matmul(x.float(), wkv_a_t.float()).to(torch.bfloat16)
        if is_rope:
            c_kv = kv[:, :512].contiguous()
            flashinfer_rmsnorm(c_kv, kv_norm, eps, out=c_kv)
            lat = torch.cat([c_kv, kv[:, 512:]], dim=-1)
        else:
            lat = torch.zeros((x.shape[0], 576), dtype=torch.bfloat16, device=x.device)
            flashinfer_rmsnorm(kv, kv_norm, eps, out=lat[:, :512])
        ds_mla_rope_append(
            lat, None, positions, rope_table, req_idx, block_table, ref_pool, pool_row, is_rope
        )
        return ref_pool


class Ml4IxWkWpCacheUpdate(OpWrapper):
    """Single-launch ``ix_wk_wp`` BF16 Tensor-Core GEMV + ``indexer_k_cache_update`` -> ``kw_w``."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="ML4 SM103 ix_wk_wp+cache_update contiguous M=4", spec=dict(m=4, contiguous=True)),
        Cell(why="ML4 SM103 ix_wk_wp+cache_update contiguous M=8", spec=dict(m=8, contiguous=True)),
        Cell(
            why="ML4 SM103 ix_wk_wp+cache_update contiguous M=16", spec=dict(m=16, contiguous=True)
        ),
        Cell(why="ML4 SM103 ix_wk_wp+cache_update strided M=4", spec=dict(m=4, contiguous=False)),
        Cell(why="ML4 SM103 ix_wk_wp+cache_update strided M=16", spec=dict(m=16, contiguous=False)),
    )

    def is_valid(
        self,
        x: torch.Tensor,
        wk_wp_t: torch.Tensor,
        k_norm_w: torch.Tensor,
        k_norm_b: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        k_pool: torch.Tensor,
        slot_mapping_fp8: torch.Tensor,
        slot_mapping_scale: torch.Tensor,
        *,
        out_kw_w: Optional[torch.Tensor] = None,
        split_k: Optional[int] = None,
        use_pdl: Optional[bool] = None,
        include_wp: bool = True,
    ) -> None:
        del out_kw_w, use_pdl
        m, k = x.shape
        w_rowmajor = wk_wp_t.t()
        resolved_sk = (
            int(split_k) if split_k is not None else _default_ix_split_k(k, include_wp=include_wp)
        )
        valid_w_shape = (
            tuple(w_rowmajor.shape) == (160, k)
            if include_wp
            else tuple(w_rowmajor.shape) in ((128, k), (160, k))
        )
        if (
            m <= 0
            or m > BF16_FUSED_WIDE_MAX_TOKENS
            or resolved_sk not in _VALID_SPLIT_K
            or k % (resolved_sk * 256) != 0
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.data_ptr() % 16 != 0
            or w_rowmajor.dtype != torch.bfloat16
            or not w_rowmajor.is_contiguous()
            or w_rowmajor.data_ptr() % 16 != 0
            or not valid_w_shape
            or k_norm_w.dtype != torch.float32
            or not k_norm_w.is_contiguous()
            or tuple(k_norm_w.shape) != (128,)
            or k_norm_b.dtype != torch.float32
            or not k_norm_b.is_contiguous()
            or tuple(k_norm_b.shape) != (128,)
            or positions.dtype not in (torch.int32, torch.int64)
            or not positions.is_contiguous()
            or rope_table.dtype != torch.float32
            or not rope_table.is_contiguous()
            or slot_mapping_fp8.dtype != torch.int64
            or not slot_mapping_fp8.is_contiguous()
            or slot_mapping_scale.dtype != torch.int64
            or not slot_mapping_scale.is_contiguous()
            or k_pool.dtype != torch.uint8
            or k_pool.dim() != 4
        ):
            raise ValueError(
                f"ml4_ix_wk_wp_cache_update: invalid operands "
                f"(x={tuple(x.shape)}, w={tuple(w_rowmajor.shape)}, "
                f"k_pool={tuple(k_pool.shape)}, split_k={resolved_sk}, include_wp={include_wp})"
            )

    def __call__(
        self,
        x: torch.Tensor,
        wk_wp_t: torch.Tensor,
        k_norm_w: torch.Tensor,
        k_norm_b: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        k_pool: torch.Tensor,
        slot_mapping_fp8: torch.Tensor,
        slot_mapping_scale: torch.Tensor,
        *,
        out_kw_w: Optional[torch.Tensor] = None,
        split_k: Optional[int] = None,
        use_pdl: Optional[bool] = None,
        include_wp: bool = True,
    ) -> Optional[torch.Tensor]:
        import cuda.bindings.driver as cuda_driver

        self.is_valid(
            x,
            wk_wp_t,
            k_norm_w,
            k_norm_b,
            positions,
            rope_table,
            k_pool,
            slot_mapping_fp8,
            slot_mapping_scale,
            out_kw_w=out_kw_w,
            split_k=split_k,
            use_pdl=use_pdl,
            include_wp=include_wp,
        )
        m, k = x.shape
        w_rowmajor = wk_wp_t.t()
        resolved_sk = (
            int(split_k) if split_k is not None else _default_ix_split_k(k, include_wp=include_wp)
        )
        if include_wp:
            if out_kw_w is None:
                out_kw_w = torch.empty((m, 32), dtype=torch.bfloat16, device=x.device)
            kw_w_ptr = int(out_kw_w.data_ptr())
        else:
            out_kw_w = None
            kw_w_ptr = 0
        cache_contiguous = bool(k_pool.is_contiguous())
        pos_i64 = positions.dtype == torch.int64
        if use_pdl is None:
            use_pdl = get_env_enable_pdl()
        max_tokens = _resolve_max_tokens(m)

        fn = _compile_ix_kw(
            x.device,
            k,
            resolved_sk,
            cache_contiguous,
            pos_i64,
            bool(use_pdl),
            bool(include_wp),
            max_tokens,
        )
        red, bar = _pool_for(x.device).ix_slot()
        stream = cuda_driver.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        fn(
            int(x.data_ptr()),
            int(w_rowmajor.data_ptr()),
            int(m),
            int(k_norm_w.data_ptr()),
            int(k_norm_b.data_ptr()),
            int(positions.data_ptr()),
            int(rope_table.data_ptr()),
            int(rope_table.shape[0] - 1),
            int(k_pool.data_ptr()),
            int(slot_mapping_fp8.data_ptr()),
            int(slot_mapping_scale.data_ptr()),
            kw_w_ptr,
            int(k_pool.shape[1]),
            int(k_pool.shape[2]),
            int(k_pool.shape[3]),
            int(k_pool.stride(0)),
            int(k_pool.stride(1)),
            int(k_pool.stride(2)),
            int(k_pool.stride(3)),
            int(red.data_ptr()),
            int(bar.data_ptr()),
            stream,
        )
        return out_kw_w

    def reference(
        self,
        x: torch.Tensor,
        wk_wp_t: torch.Tensor,
        k_norm_w: torch.Tensor,
        k_norm_b: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        k_pool: torch.Tensor,
        slot_mapping_fp8: torch.Tensor,
        slot_mapping_scale: torch.Tensor,
        *,
        include_wp: bool = True,
        **kwargs,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        del kwargs
        from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_indexer_k_cache_update import (  # noqa: E501
            build as build_ix_k_cache,
        )
        from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_indexer_k_cache_update import (  # noqa: E501
            cute_dsl_indexer_k_cache_update,
        )

        ref_pool = k_pool.clone()
        kw = torch.matmul(x.float(), wk_wp_t.float()).to(torch.bfloat16)
        dev = x.device.index if x.device.index is not None else torch.cuda.current_device()
        compiled = build_ix_k_cache(
            dev, is_neox=False, cache_contiguous=bool(ref_pool.is_contiguous())
        )
        cute_dsl_indexer_k_cache_update(
            kw[:, :128],
            k_norm_w,
            k_norm_b,
            positions,
            rope_table.view(-1, 2, 32),
            ref_pool,
            slot_mapping_fp8,
            slot_mapping_scale,
            x.shape[0],
            is_neox=False,
            compiled=compiled,
            validate=False,
        )
        return (kw[:, 128:].contiguous() if include_wp else None), ref_pool


ml4_wkv_a_rmsnorm_rope_append = Ml4WkvARmsnormRopeAppend()
ml4_ix_wk_wp_cache_update = Ml4IxWkWpCacheUpdate()
