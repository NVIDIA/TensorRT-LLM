# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Copy-Engine DMA + SM100 CuTe-DSL tail overlap for N=4 MiniMax-H3 Ulysses output P2P scatter.

Overlaps the Ulysses output head-to-sequence all-to-all scatter with a 2-chunk head-group
FMHA execution using zero-copy split QKV buffers ``[3, B, S_total, H_0, 128]`` and
``[3, B, S_total, H_1, 128]`` produced directly by ``qkv_qk_rope_p2p_split_cute`` or
``h3_ulysses_p2p_qkv_split``.

Jointly supports:
  - Asymmetric tail head splits (e.g., ``12+2``, ``13+1``, ``11+3``, ``10+4``, ``7+7``)
    configured via ``H3_ULYSSES_OUT_OVERLAP`` (alias ``TRTLLM_H3_ULYSSES_OUT_OVERLAP``).
  - Heterogeneous per-rank Ulysses-4 head partitions (``H3HeteroFmhaSchedule``) via dynamic
    ``head_offset`` / ``full_heads`` and per-rank split ``H_0 = local_heads - tail_heads``,
    ``H_1 = tail_heads``.
  - Heterogeneous per-rank sequence shards (``H3HeteroTokenBalance``) via CUDA-graph-safe
    host ``(r0, r1, r2, r3, r4)`` offsets for Copy-Engine 2D DMA and device ``rank_offsets``
    for SM100 ``_PersistentV8P2POutCuteUneven`` tail scatter.

Env-selectable via ``H3_ULYSSES_OUT_OVERLAP``:
  * unset / ``"12_2"`` / ``"12_2_ce4_tailv8"`` / ``"tail2"`` / ``"1"`` / ``"on"`` -> ``(tail=2, "ce4_tailv8")``
  * ``"13_1"`` / ``"13_1_ce4_tailv8"`` / ``"tail1"`` -> ``(tail=1, "ce4_tailv8")``
  * ``"13_1_ce4"`` -> ``(tail=1, "ce4")``
  * ``"12_2_ce4"`` -> ``(tail=2, "ce4")``
  * ``"11_3"`` / ``"11_3_ce4_tailv8"`` / ``"tail3"`` -> ``(tail=3, "ce4_tailv8")``
  * ``"11_3_ce4"`` -> ``(tail=3, "ce4")``
  * ``"10_4"`` / ``"10_4_ce4_tailv8"`` / ``"tail4"`` -> ``(tail=4, "ce4_tailv8")``
  * ``"10_4_ce4"`` -> ``(tail=4, "ce4")``
  * ``"7_7"`` / ``"7_7_ce4"`` -> ``(tail=7, "ce4")``
  * ``"7_7_ce4_tailv8"`` -> ``(tail=7, "ce4_tailv8")``
  * ``"0"`` / ``"off"`` / ``"false"`` / ``"none"`` -> disabled (baseline path)
"""

from __future__ import annotations

import ctypes
import inspect
import math
import os
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from .dit_attn_cute import (
    can_use_dit_attn_cute,
    can_use_dit_attn_direct_p2p_scatter,
    can_use_dit_attn_runtime_direct_p2p_scatter,
    certify_dit_attn_split_chunks,
    certify_dit_attn_split_chunks_from_producer,
    is_layer_force_flashinfer,
    needs_runtime_poly_cert,
    producer_norm_cert_env_enabled,
    run_dit_attn_cute,
    run_dit_attn_cute_runtime_p2p_scatter,
    run_dit_attn_cute_static_p2p_scatter,
)
from .sdpa_flashinfer_cute import (
    FLASHINFER_CUTE_HEAD_DIM,
    FLASHINFER_CUTE_MIN_SEQ_LEN,
    _get_fi_wrapper,
    flashinfer_cute_dsl_sdpa_available,
    run_flashinfer_cute_dsl_sdpa_qkv,
)
from .ulysses_p2p_scatter import (
    _DEFAULT_TIMEOUT_MS,
    PRODUCER_NORM_MAX_HEADS,
    PRODUCER_NORM_MAX_M_TILES,
    _fallback_out,
    _get_workspace,
    _UlyssesP2PWorkspace,
    frac_qkv_slot_layout,
    get_runtime_token_shard,
    get_runtime_valid_seq_len,
    h3_ulysses_p2p_out,
    pop_pending_split_qkv_slot,
    record_phase_a_start,
    record_phase_b_end,
    unpack_frac_qkv_slot,
    unpack_split_qkv,
)

_CUTE_DSL_AVAILABLE = False
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        import tvm_ffi  # noqa: F401
        from cutlass import Int32, Int64, Uint32
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.runtime import (
            make_fake_compact_tensor,
            make_fake_stream,
            make_fake_tensor,
        )
        from cutlass.cutlass_dsl import T, dsl_user_op

        _CUTE_DSL_AVAILABLE = True
    except ImportError:  # pragma: no cover - CPU/login environments without CuTe-DSL
        _CUTE_DSL_AVAILABLE = False

OVERLAP_WORLD_SIZE = 4
OVERLAP_H_LOCAL = 14
OVERLAP_H_FULL = OVERLAP_WORLD_SIZE * OVERLAP_H_LOCAL  # 56
OVERLAP_HEAD_DIM = 128
OVERLAP_MIN_LOCAL_ROWS = 256  # S_padded >= 1024 so FMHA(H1) easily hides CE4 DMA

_ENV_VAR = "H3_ULYSSES_OUT_OVERLAP"
_ENV_VAR_ALIAS = "TRTLLM_H3_ULYSSES_OUT_OVERLAP"
_ENV_TAIL_HEADS = "TRTLLM_H3_CE_TAIL_HEADS"
_ENV_TAIL_MODE = "TRTLLM_H3_CE_TAIL_MODE"
_ENV_LOCAL_COPY_MODE = "TRTLLM_H3_LOCAL_OUT_COPY_MODE"
# Round-3 #1 verified shipping default on 4xGB200 (parity_r3_p2p_balance.json):
# 12+2 split + async 4th-peer CE local-out copy (12_2_ce_async = -103.8 us/call, -1.159% lat,
# -0.923% energy, +0.932% TF/W vs comb-v12 12_2_v8_stream7; beats 13_1_ce_async_pv8 by 30.8 us).
# Overridable via TRTLLM_H3_CE_TAIL_HEADS=1 or H3_ULYSSES_OUT_OVERLAP=13_1.
DEFAULT_OUT_OVERLAP_TAIL_HEADS = 2
DEFAULT_OUT_OVERLAP_SPLIT_H0 = OVERLAP_H_LOCAL - DEFAULT_OUT_OVERLAP_TAIL_HEADS  # 12
DEFAULT_OUT_OVERLAP_MODE = "ce4_tailv8"
_DEFAULT_TAIL_HEADS = DEFAULT_OUT_OVERLAP_TAIL_HEADS
_DEFAULT_SPLIT_H0 = DEFAULT_OUT_OVERLAP_SPLIT_H0
_DEFAULT_MODE = DEFAULT_OUT_OVERLAP_MODE

# Maps env string -> (tail_heads, mode). Using tail_heads makes splits uniform across
# heterogeneous per-rank head counts (e.g., tail_heads=1 -> 12+1 / 13+1 / 14+1;
# tail_heads=2 -> 11+2 / 12+2 / 13+2) while preserving exact 13+1 / 12+2 / 7+7 on H_loc=14.
_CONFIG_MAP: dict[str, tuple[int, str]] = {
    "": (DEFAULT_OUT_OVERLAP_TAIL_HEADS, DEFAULT_OUT_OVERLAP_MODE),
    "1": (DEFAULT_OUT_OVERLAP_TAIL_HEADS, DEFAULT_OUT_OVERLAP_MODE),
    "on": (DEFAULT_OUT_OVERLAP_TAIL_HEADS, DEFAULT_OUT_OVERLAP_MODE),
    "true": (DEFAULT_OUT_OVERLAP_TAIL_HEADS, DEFAULT_OUT_OVERLAP_MODE),
    "13_1": (1, "ce4_tailv8"),
    "13_1_ce4_tailv8": (1, "ce4_tailv8"),
    "13_1_ce4": (1, "ce4"),
    "tail1": (1, "ce4_tailv8"),
    "tail1_ce4": (1, "ce4"),
    "12_2": (2, "ce4_tailv8"),
    "12_2_ce4_tailv8": (2, "ce4_tailv8"),
    "12_2_ce4": (2, "ce4"),
    "tail2": (2, "ce4_tailv8"),
    "tail2_ce4": (2, "ce4"),
    "11_3": (3, "ce4_tailv8"),
    "11_3_ce4_tailv8": (3, "ce4_tailv8"),
    "11_3_ce4": (3, "ce4"),
    "tail3": (3, "ce4_tailv8"),
    "tail3_ce4": (3, "ce4"),
    "10_4": (4, "ce4_tailv8"),
    "10_4_ce4_tailv8": (4, "ce4_tailv8"),
    "10_4_ce4": (4, "ce4"),
    "tail4": (4, "ce4_tailv8"),
    "tail4_ce4": (4, "ce4"),
    "7_7": (7, "ce4"),
    "7_7_ce4": (7, "ce4"),
    "7_7_ce4_tailv8": (7, "ce4_tailv8"),
    "0": (0, "off"),
    "off": (0, "off"),
    "false": (0, "off"),
    "none": (0, "off"),
}
_WARNED_INVALID_ENV = False


def resolve_local_out_copy_mode() -> str:
    """Resolve Chunk-0 local output copy path from ``TRTLLM_H3_LOCAL_OUT_COPY_MODE``.

    Returns:
      - ``"ce_async"`` (default): dispatch local self-peer 2D DMA on the 4th async CE stream
        concurrently with Chunk-1 FMHA (eliminating serialized Stream-7 ``LocalOutCopyV8``).
      - ``"v8_stream7"``: comb-v12 Pillar-1 path (3-peer remote CE + Stream-7 ``LocalOutCopyV8``).
    """
    raw = os.environ.get(_ENV_LOCAL_COPY_MODE, "").strip().lower()
    if raw in ("v8", "v8_stream7", "local_v8", "stream7", "comb_v12"):
        return "v8_stream7"
    if raw in ("", "ce", "ce_async", "async", "async_ce", "dma"):
        return "ce_async"
    return "ce_async"


def resolve_out_overlap_tail_config(
    *,
    world_size: int = OVERLAP_WORLD_SIZE,
    min_peer_heads: int = OVERLAP_H_LOCAL,
    heads_first: bool = False,
) -> tuple[bool, int, str]:
    """Return ``(enabled, tail_heads, mode)`` from Round-3 and legacy overlap env vars.

    Precedence:
      1. ``H3_ULYSSES_OUT_OVERLAP`` / ``TRTLLM_H3_ULYSSES_OUT_OVERLAP`` (``off`` disables).
      2. ``TRTLLM_H3_CE_TAIL_HEADS`` overrides ``tail_heads`` (default ``1`` for ``13+1``;
         ``0`` disables).
      3. ``TRTLLM_H3_CE_TAIL_MODE`` overrides tail scatter implementation
         (``ce4``/``ce`` for CE-DMA tail vs ``persistent_v8``/``ce4_tailv8`` for SM100 v8).

    Validates ``0 < tail_heads < min_peer_heads`` so every rank in a homogeneous or
    heterogeneous Ulysses-4 head partition has ``>= 1`` Chunk-0 head and ``tail_heads``
    Chunk-1 heads, guaranteeing identical collective eligibility on all 4 ranks.
    """
    global _WARNED_INVALID_ENV
    if world_size != OVERLAP_WORLD_SIZE or heads_first or min_peer_heads <= 1:
        return False, 0, "off"
    raw_val = os.environ.get(_ENV_VAR)
    if raw_val is None:
        raw_val = os.environ.get(_ENV_VAR_ALIAS, "")
    raw = raw_val.strip().lower()
    cfg = _CONFIG_MAP.get(raw)
    if cfg is None:
        if not _WARNED_INVALID_ENV:
            _WARNED_INVALID_ENV = True
            logger.warning(
                f"Invalid {_ENV_VAR}={raw!r}; expected one of "
                "13_1_ce4_tailv8 (default), 13_1_ce4, 12_2_ce4_tailv8, 12_2_ce4, "
                "11_3_ce4_tailv8, 10_4_ce4_tailv8, 7_7_ce4, 7_7_ce4_tailv8, off. "
                "Falling back to 13_1_ce4_tailv8."
            )
        tail_heads, mode = DEFAULT_OUT_OVERLAP_TAIL_HEADS, DEFAULT_OUT_OVERLAP_MODE
    else:
        tail_heads, mode = cfg
    if mode == "off":
        return False, 0, "off"

    raw_tail = os.environ.get(_ENV_TAIL_HEADS)
    if raw_tail is not None and raw_tail.strip():
        try:
            tail_override = int(raw_tail.strip())
        except ValueError:
            logger.warning(
                f"Invalid {_ENV_TAIL_HEADS}={raw_tail!r}; keeping tail_heads={tail_heads}."
            )
            tail_override = tail_heads
        if tail_override <= 0:
            return False, 0, "off"
        tail_heads = tail_override

    raw_tmode = os.environ.get(_ENV_TAIL_MODE, "").strip().lower()
    if raw_tmode in ("ce", "ce4", "dma", "ce_tail"):
        mode = "ce4"
    elif raw_tmode in ("v8", "persistent_v8", "ce4_tailv8", "tailv8"):
        mode = "ce4_tailv8"

    if not (0 < tail_heads < min_peer_heads):
        return False, 0, "off"
    return True, tail_heads, mode


def resolve_out_overlap_config(
    *,
    world_size: int = OVERLAP_WORLD_SIZE,
    local_heads: int = OVERLAP_H_LOCAL,
    heads_first: bool = False,
    min_peer_heads: int | None = None,
) -> tuple[bool, int, str]:
    """Return ``(enabled, split_h0, mode)`` from ``H3_ULYSSES_OUT_OVERLAP``."""
    eff_min = local_heads if min_peer_heads is None else min(int(local_heads), int(min_peer_heads))
    enabled, tail_heads, mode = resolve_out_overlap_tail_config(
        world_size=world_size,
        min_peer_heads=eff_min,
        heads_first=heads_first,
    )
    if not enabled:
        return False, 0, "off"
    split_h0 = int(local_heads) - tail_heads
    if not (0 < split_h0 < local_heads):
        return False, 0, "off"
    return True, split_h0, mode


# =============================================================================
# 1. Zero-SM Copy-Engine 2D DMA Engine (ctypes libcudart / cuda.bindings)
# =============================================================================

_CUDA_MEMCPY_D2D = 3  # cudaMemcpyDeviceToDevice


class _CudaRuntime2D:
    """Lightweight binding to ``cudaMemcpy2DAsync`` and ``cudaMemset2DAsync``."""

    def __init__(self) -> None:
        self.backend_name: str = "unavailable"
        self._lib: Any = None
        self._fn_cpy: Any = None
        self._fn_set: Any = None
        self._rt: Any = None
        self._drv: Any = None
        self._d2d_kind: Any = None
        self._ok_code: Any = None
        self._init_backend()

    def _init_backend(self) -> None:
        for cand in ("libcudart.so.13", "libcudart.so.12", "libcudart.so", None):
            try:
                lib = ctypes.CDLL(cand)
                fn_cpy = lib.cudaMemcpy2DAsync
                fn_cpy.argtypes = [
                    ctypes.c_void_p,  # dst
                    ctypes.c_size_t,  # dpitch
                    ctypes.c_void_p,  # src
                    ctypes.c_size_t,  # spitch
                    ctypes.c_size_t,  # width (bytes)
                    ctypes.c_size_t,  # height (rows)
                    ctypes.c_int,  # kind
                    ctypes.c_void_p,  # stream
                ]
                fn_cpy.restype = ctypes.c_int
                fn_set = lib.cudaMemset2DAsync
                fn_set.argtypes = [
                    ctypes.c_void_p,  # devPtr
                    ctypes.c_size_t,  # pitch
                    ctypes.c_int,  # value
                    ctypes.c_size_t,  # width (bytes)
                    ctypes.c_size_t,  # height (rows)
                    ctypes.c_void_p,  # stream
                ]
                fn_set.restype = ctypes.c_int
                self._lib = lib
                self._fn_cpy = fn_cpy
                self._fn_set = fn_set
                self.backend_name = f"ctypes:{cand or 'self'}"
                return
            except (OSError, AttributeError):
                continue

        try:
            import cuda.bindings.runtime as cuda_rt

            self._rt = cuda_rt
            self._d2d_kind = cuda_rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
            self._ok_code = cuda_rt.cudaError_t.cudaSuccess
            self.backend_name = "cuda.bindings.runtime"
            return
        except Exception:  # noqa: BLE001
            pass

        try:
            import cuda.bindings.driver as cuda_drv

            self._drv = cuda_drv
            self.backend_name = "cuda.bindings.driver"
            return
        except Exception:  # noqa: BLE001
            pass

    @property
    def available(self) -> bool:
        return self.backend_name != "unavailable"

    def memcpy_2d_async(
        self,
        dst_ptr: int,
        dst_pitch: int,
        src_ptr: int,
        src_pitch: int,
        width_bytes: int,
        height: int,
        stream_handle: int,
    ) -> None:
        if self._lib is not None:
            err = self._fn_cpy(
                dst_ptr,
                dst_pitch,
                src_ptr,
                src_pitch,
                width_bytes,
                height,
                _CUDA_MEMCPY_D2D,
                stream_handle,
            )
            if err != 0:
                raise RuntimeError(f"cudaMemcpy2DAsync failed with error {err}")
            return
        if self._rt is not None:
            res = self._rt.cudaMemcpy2DAsync(
                dst_ptr,
                dst_pitch,
                src_ptr,
                src_pitch,
                width_bytes,
                height,
                self._d2d_kind,
                stream_handle,
            )
            err = res[0] if isinstance(res, tuple) else res
            if err != self._ok_code:
                raise RuntimeError(f"cuda.bindings.runtime.cudaMemcpy2DAsync failed: {err}")
            return
        if self._drv is not None:
            p = self._drv.CUDA_MEMCPY2D()
            p.srcMemoryType = self._drv.CUmemorytype.CU_MEMORYTYPE_DEVICE
            p.dstMemoryType = self._drv.CUmemorytype.CU_MEMORYTYPE_DEVICE
            p.srcDevice = src_ptr
            p.dstDevice = dst_ptr
            p.srcPitch = src_pitch
            p.dstPitch = dst_pitch
            p.WidthInBytes = width_bytes
            p.Height = height
            p.srcXInBytes = 0
            p.srcY = 0
            p.dstXInBytes = 0
            p.dstY = 0
            res = self._drv.cuMemcpy2DAsync(p, stream_handle)
            err = res[0] if isinstance(res, tuple) else res
            if err != self._drv.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuMemcpy2DAsync failed: {err}")
            return
        raise RuntimeError("No CUDA 2D memcpy backend available.")

    def memset_2d_async(
        self,
        dst_ptr: int,
        dst_pitch: int,
        value: int,
        width_bytes: int,
        height: int,
        stream_handle: int,
    ) -> None:
        if self._lib is not None:
            err = self._fn_set(dst_ptr, dst_pitch, value, width_bytes, height, stream_handle)
            if err != 0:
                raise RuntimeError(f"cudaMemset2DAsync failed with error {err}")
            return
        if self._rt is not None:
            res = self._rt.cudaMemset2DAsync(
                dst_ptr, dst_pitch, value, width_bytes, height, stream_handle
            )
            err = res[0] if isinstance(res, tuple) else res
            if err != self._ok_code:
                raise RuntimeError(f"cuda.bindings.runtime.cudaMemset2DAsync failed: {err}")
            return
        if self._drv is not None:
            res = self._drv.cuMemsetD2D8Async(
                dst_ptr, dst_pitch, value, width_bytes, height, stream_handle
            )
            err = res[0] if isinstance(res, tuple) else res
            if err != self._drv.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuMemsetD2D8Async failed: {err}")
            return
        raise RuntimeError("No CUDA 2D memset backend available.")


_CUDA_RT_2D: _CudaRuntime2D | None = None


def _get_cuda_rt_2d() -> _CudaRuntime2D:
    global _CUDA_RT_2D
    if _CUDA_RT_2D is None:
        _CUDA_RT_2D = _CudaRuntime2D()
    return _CUDA_RT_2D


class _CopyEngineP2POutScatter:
    """Persistent 4-peer-stream Copy-Engine DMA scatter with direct compute-stream fanout/join.

    Supports arbitrary absolute destination head offset ``dst_head_offset`` (for both uniform
    and heterogeneous per-rank head partitions) and optional static host ``rank_offsets_host``
    (for uneven ``H3HeteroTokenBalance`` shards with zero D2H syncs during CUDA graph capture).
    """

    def __init__(
        self,
        device: torch.device,
        world_size: int = OVERLAP_WORLD_SIZE,
        h_full: int = OVERLAP_H_FULL,
    ) -> None:
        self.device = device
        self.world_size = int(world_size)
        self.h_full = int(h_full)
        self.dst_row_bytes = self.h_full * OVERLAP_HEAD_DIM * 2
        self.rt = _get_cuda_rt_2d()
        with torch.cuda.device(device):
            self._streams = [torch.cuda.Stream(device=device) for _ in range(self.world_size)]
            # Dual event sets (chunk 0 and chunk 1) so consecutive CE launches never overwrite
            # an unwaited event handle.
            self._ev_start = (
                torch.cuda.Event(enable_timing=False),
                torch.cuda.Event(enable_timing=False),
            )
            self._ev_done = (
                [torch.cuda.Event(enable_timing=False) for _ in range(self.world_size)],
                [torch.cuda.Event(enable_timing=False) for _ in range(self.world_size)],
            )

    @property
    def available(self) -> bool:
        return self.rt.available

    def launch_async(
        self,
        out: torch.Tensor,
        peer_ptrs_host: list[int],
        me_rank: int,
        local_rows: int,
        dst_head_offset: int,
        compute_stream: torch.cuda.Stream,
        *,
        chunk_idx: int = 0,
        rank_offsets_host: Sequence[int] | None = None,
        skip_self: bool = False,
        skip_pad_memset: bool = False,
        shared_out: Optional[torch.Tensor] = None,
        shared_dst_head: int = -1,
        shared_q_row_start: int = 0,
        shared_q_row_end: int = 0,
    ) -> None:
        """Issue non-blocking peer 2D DMA from ``out`` starting after ``compute_stream``.

        Supports:
          - ``skip_self=False`` (Round-3 ``ce_async`` default): all 4 peers (3 remote + local
            self) launch asynchronously on ``self._streams[0..3]`` concurrently with Chunk-1
            FMHA, eliminating serialized Stream-7 ``LocalOutCopyV8``.
          - ``skip_self=True`` (``v8_stream7`` / comb-v12 mode): only the ``world_size - 1``
            remote peers launch on CE; caller copies local rows via ``_LocalOutCopyV8Cute``.
          - ``skip_pad_memset=True``: omits per-layer ``cudaMemset2DAsync`` because trailing
            padding rows are zeroed race-free on the owning rank after Barrier 2.
          - Optional ``shared_out`` (shape ``[B, s_in, 1, 128]``, strided view allowed when
            ``stride(3)==1, stride(2)==128``): enqueues a disjoint 2D DMA of global rows
            ``[shared_q_row_start, shared_q_row_end)`` into ``shared_dst_head`` on the SAME
            already-forked CE stream for every overlapping Phase-A peer with zero extra events.
        """
        if out.stride(3) != 1 or out.stride(2) != OVERLAP_HEAD_DIM:
            out = out.contiguous()
        batch, s_in, h_chunk, _ = out.shape
        width_bytes = h_chunk * OVERLAP_HEAD_DIM * 2
        src_pitch = out.stride(1) * 2
        src_b_stride = out.stride(0) * 2
        dst_pitch = self.dst_row_bytes
        dst_head_off = int(dst_head_offset) * OVERLAP_HEAD_DIM * 2
        src_base0 = out.data_ptr()

        has_shared = (
            shared_out is not None
            and shared_dst_head >= 0
            and int(shared_q_row_end) > int(shared_q_row_start)
        )
        sh_src_base0 = 0
        sh_src_pitch = 0
        sh_src_b_stride = 0
        sh_width_bytes = 0
        sh_dst_head_off = 0
        sh_qs = int(shared_q_row_start)
        sh_qe = int(shared_q_row_end)
        if has_shared:
            assert shared_out is not None
            if shared_out.stride(3) != 1 or shared_out.stride(2) != OVERLAP_HEAD_DIM:
                shared_out = shared_out.contiguous()
            sh_src_base0 = shared_out.data_ptr()
            sh_src_pitch = shared_out.stride(1) * 2
            sh_src_b_stride = shared_out.stride(0) * 2
            sh_width_bytes = shared_out.shape[2] * OVERLAP_HEAD_DIM * 2
            sh_dst_head_off = int(shared_dst_head) * OVERLAP_HEAD_DIM * 2

        ev_start = self._ev_start[chunk_idx]
        ev_done = self._ev_done[chunk_idx]
        ev_start.record(compute_stream)

        num_peers = (self.world_size - 1) if skip_self else self.world_size
        for peer_idx in range(num_peers):
            peer = (me_rank + 1 + peer_idx) % self.world_size
            s = self._streams[peer_idx]
            s.wait_event(ev_start)
            out.record_stream(s)
            if has_shared and shared_out is not None:
                shared_out.record_stream(s)
            sh = s.cuda_stream
            if rank_offsets_host is not None:
                tok_start = int(rank_offsets_host[peer])
                peer_rows = int(rank_offsets_host[peer + 1]) - tok_start
            else:
                tok_start = peer * local_rows
                peer_rows = local_rows
            dst_b_stride = peer_rows * dst_pitch
            valid_rows = max(0, min(peer_rows, s_in - tok_start))
            pad_rows = peer_rows - valid_rows
            peer_base = peer_ptrs_host[peer]
            sh_ov0 = max(sh_qs, tok_start) if has_shared else 0
            sh_ov1 = min(sh_qe, tok_start + valid_rows) if has_shared else 0
            sh_ov_rows = max(0, sh_ov1 - sh_ov0)
            for b in range(batch):
                dst_p = peer_base + b * dst_b_stride + dst_head_off
                if valid_rows > 0:
                    self.rt.memcpy_2d_async(
                        dst_p,
                        dst_pitch,
                        src_base0 + b * src_b_stride + tok_start * src_pitch,
                        src_pitch,
                        width_bytes,
                        valid_rows,
                        sh,
                    )
                if sh_ov_rows > 0:
                    sh_dst_p = (
                        peer_base
                        + b * dst_b_stride
                        + (sh_ov0 - tok_start) * dst_pitch
                        + sh_dst_head_off
                    )
                    sh_src_p = sh_src_base0 + b * sh_src_b_stride + sh_ov0 * sh_src_pitch
                    self.rt.memcpy_2d_async(
                        sh_dst_p,
                        dst_pitch,
                        sh_src_p,
                        sh_src_pitch,
                        sh_width_bytes,
                        sh_ov_rows,
                        sh,
                    )
                if pad_rows > 0 and not skip_pad_memset:
                    self.rt.memset_2d_async(
                        dst_p + valid_rows * dst_pitch,
                        dst_pitch,
                        0,
                        width_bytes,
                        pad_rows,
                        sh,
                    )
            ev_done[peer_idx].record(s)

    def join_stream(
        self,
        compute_stream: torch.cuda.Stream,
        *,
        chunk_idx: int = 0,
        skip_self: bool = False,
    ) -> None:
        """Make ``compute_stream`` wait until launched peer DMA streams finish ``chunk_idx``."""
        num_peers = (self.world_size - 1) if skip_self else self.world_size
        for peer_idx in range(num_peers):
            compute_stream.wait_event(self._ev_done[chunk_idx][peer_idx])

    def synchronize(self) -> None:
        for s in self._streams:
            s.synchronize()


# =============================================================================
# 2. SM100 Persistent CuTe-DSL 256-bit v8 Tail Scatter (Uniform & Uneven Rows)
# =============================================================================


def _choose_v8_geometry(h_chunk: int) -> tuple[int, int, int]:
    """Return ``(threads, rows_per_step, items)`` with 0 wasted lanes for ``h_chunk``."""
    row_v8 = h_chunk * 8
    g = math.gcd(row_v8, 32)
    base_threads = (row_v8 * 32) // g
    threads = base_threads
    while threads < 160 and (threads + base_threads) <= 256:
        threads += base_threads
    rows_per_step = threads // row_v8
    items = 4 if (h_chunk >= 10 and rows_per_step <= 2) else 2
    return threads, rows_per_step, items


def _peer_rot_shift(num_ctas: int, world_size: int) -> int:
    """Power-of-2 shift so ``(idx + tile_bm // shift) % world_size`` balances all peers per CTA."""
    if num_ctas % world_size != 0:
        return 1
    q = num_ctas // world_size
    shift = q & -q
    return max(1, shift)


if _CUTE_DSL_AVAILABLE:

    def _asm(ret, args, s, cons, side=False, loc=None, ip=None):
        return llvm.inline_asm(
            ret,
            args,
            s,
            cons,
            has_side_effects=side,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _ext(res, ty, n, cls, loc=None, ip=None):
        return [cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n)]

    @dsl_user_op
    def _ld_global_v8_ef(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32 "
            "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def _st_global_v8_l2ef(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.L1::no_allocate.L2::evict_first.v8.u32 "
            "[$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
            "l,r,r,r,r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_global_v8_wb(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.wb.v8.u32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
            "l,r,r,r,r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    class _PersistentV8P2POutCute:
        """SM100 persistent CuTe-DSL 256-bit v8 NHD P2P out-scatter for arbitrary head chunks."""

        def __init__(
            self,
            *,
            world_size: int = OVERLAP_WORLD_SIZE,
            h_full: int = OVERLAP_H_FULL,
            h_chunk: int = 2,
            num_ctas: int = 152,
        ) -> None:
            self.world_size = int(world_size)
            self.h_full = int(h_full)
            self.h_chunk = int(h_chunk)
            self.num_ctas = int(num_ctas)
            self.row_v8 = self.h_chunk * 8
            self.threads, self.rows_per_step, self.items = _choose_v8_geometry(self.h_chunk)
            self.block_m = self.rows_per_step * self.items
            self.dst_row_bytes = self.h_full * OVERLAP_HEAD_DIM * 2
            self.head_bytes = OVERLAP_HEAD_DIM * 2
            self.rot_shift = _peer_rot_shift(self.num_ctas, self.world_size)

        @cute.jit
        def __call__(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            me_rank: Int32,
            local_rows: Int32,
            dst_head_offset: Int32,
            stream: cuda.CUstream,
        ):
            batch = mOut.shape[0]
            s_in = mOut.shape[1]
            stride_ob_bytes = Int64(mOut.stride[0]) * Int64(2)
            stride_os_bytes = Int64(mOut.stride[1]) * Int64(2)
            num_m_tiles = (local_rows + self.block_m - 1) // self.block_m
            tiles_per_peer = batch * num_m_tiles
            total_tasks = self.world_size * tiles_per_peer
            grid_x = cutlass.min(Int32(self.num_ctas), total_tasks)
            self._kernel(
                mOut,
                mPeerPtrs,
                stride_ob_bytes,
                stride_os_bytes,
                me_rank,
                local_rows,
                dst_head_offset,
                num_m_tiles,
                total_tasks,
                grid_x,
                s_in,
            ).launch(
                grid=[grid_x, 1, 1],
                block=[self.threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            stride_ob_bytes: Int64,
            stride_os_bytes: Int64,
            me_rank: Int32,
            local_rows: Int32,
            dst_head_offset: Int32,
            num_m_tiles: Int32,
            total_tasks: Int32,
            grid_x: Int32,
            s_in: Int32,
        ):
            bid, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()

            out_base = mOut.iterator.toint()
            s_in_i64 = Int64(s_in)
            local_rows_i64 = Int64(local_rows)
            dst_row_i64 = Int64(self.dst_row_bytes)

            r_sub = tidx // self.row_v8
            col32 = tidx - r_sub * self.row_v8
            col_off_i64 = Int64(col32 * 32)
            dst_head_off_i64 = Int64(dst_head_offset) * Int64(self.head_bytes)
            z = Uint32(0)

            for idx in cutlass.range(bid, total_tasks, grid_x, unroll=1):
                tile_bm = idx // self.world_size
                peer_idx = (idx + (tile_bm // self.rot_shift)) % self.world_size
                peer = (me_rank + 1 + peer_idx) % self.world_size
                dst_peer_base = Int64(mPeerPtrs[peer])

                b = tile_bm // num_m_tiles
                m_tile = tile_bm - b * num_m_tiles
                m_start = m_tile * self.block_m
                tok_base = Int64(peer) * local_rows_i64 + Int64(m_start)

                src_base = out_base + Int64(b) * stride_ob_bytes + col_off_i64
                dst_base = (
                    dst_peer_base
                    + Int64(b) * local_rows_i64 * dst_row_i64
                    + dst_head_off_i64
                    + col_off_i64
                )

                if (
                    m_start + self.block_m <= local_rows
                    and tok_base + Int64(self.block_m) <= s_in_i64
                ):
                    if cutlass.const_expr(self.items == 4):
                        r0 = r_sub
                        r1 = r_sub + self.rows_per_step
                        r2 = r_sub + 2 * self.rows_per_step
                        r3 = r_sub + 3 * self.rows_per_step
                        v0 = _ld_global_v8_ef(src_base + (tok_base + Int64(r0)) * stride_os_bytes)
                        v1 = _ld_global_v8_ef(src_base + (tok_base + Int64(r1)) * stride_os_bytes)
                        v2 = _ld_global_v8_ef(src_base + (tok_base + Int64(r2)) * stride_os_bytes)
                        v3 = _ld_global_v8_ef(src_base + (tok_base + Int64(r3)) * stride_os_bytes)
                        d0 = dst_base + Int64(m_start + r0) * dst_row_i64
                        d1 = dst_base + Int64(m_start + r1) * dst_row_i64
                        d2 = dst_base + Int64(m_start + r2) * dst_row_i64
                        d3 = dst_base + Int64(m_start + r3) * dst_row_i64
                        if peer == me_rank:
                            _st_global_v8_wb(d0, v0)
                            _st_global_v8_wb(d1, v1)
                            _st_global_v8_wb(d2, v2)
                            _st_global_v8_wb(d3, v3)
                        else:
                            _st_global_v8_l2ef(d0, v0)
                            _st_global_v8_l2ef(d1, v1)
                            _st_global_v8_l2ef(d2, v2)
                            _st_global_v8_l2ef(d3, v3)
                    else:
                        r0 = r_sub
                        r1 = r_sub + self.rows_per_step
                        v0 = _ld_global_v8_ef(src_base + (tok_base + Int64(r0)) * stride_os_bytes)
                        v1 = _ld_global_v8_ef(src_base + (tok_base + Int64(r1)) * stride_os_bytes)
                        d0 = dst_base + Int64(m_start + r0) * dst_row_i64
                        d1 = dst_base + Int64(m_start + r1) * dst_row_i64
                        if peer == me_rank:
                            _st_global_v8_wb(d0, v0)
                            _st_global_v8_wb(d1, v1)
                        else:
                            _st_global_v8_l2ef(d0, v0)
                            _st_global_v8_l2ef(d1, v1)
                else:
                    for it in cutlass.range_constexpr(self.items):
                        r_cur = r_sub + it * self.rows_per_step
                        m_cur = m_start + r_cur
                        if m_cur < local_rows:
                            tok_cur = tok_base + Int64(r_cur)
                            dst_cur = dst_base + Int64(m_cur) * dst_row_i64
                            if tok_cur < s_in_i64:
                                v = _ld_global_v8_ef(src_base + tok_cur * stride_os_bytes)
                                if peer == me_rank:
                                    _st_global_v8_wb(dst_cur, v)
                                else:
                                    _st_global_v8_l2ef(dst_cur, v)
                            else:
                                if peer == me_rank:
                                    _st_global_v8_wb(dst_cur, [z, z, z, z, z, z, z, z])
                                else:
                                    _st_global_v8_l2ef(dst_cur, [z, z, z, z, z, z, z, z])

    class _PersistentV8P2POutCuteUneven:
        """SM100 persistent CuTe-DSL 256-bit v8 NHD P2P out-scatter with uneven ``rank_offsets``."""

        def __init__(
            self,
            *,
            world_size: int = OVERLAP_WORLD_SIZE,
            h_full: int = OVERLAP_H_FULL,
            h_chunk: int = 2,
            num_ctas: int = 152,
        ) -> None:
            self.world_size = int(world_size)
            self.h_full = int(h_full)
            self.h_chunk = int(h_chunk)
            self.num_ctas = int(num_ctas)
            self.row_v8 = self.h_chunk * 8
            self.threads, self.rows_per_step, self.items = _choose_v8_geometry(self.h_chunk)
            self.block_m = self.rows_per_step * self.items
            self.dst_row_bytes = self.h_full * OVERLAP_HEAD_DIM * 2
            self.head_bytes = OVERLAP_HEAD_DIM * 2
            self.rot_shift = _peer_rot_shift(self.num_ctas, self.world_size)

        @cute.jit
        def __call__(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            mRankOffsets: cute.Tensor,
            me_rank: Int32,
            max_rows: Int32,
            dst_head_offset: Int32,
            stream: cuda.CUstream,
        ):
            batch = mOut.shape[0]
            s_in = mOut.shape[1]
            stride_ob_bytes = Int64(mOut.stride[0]) * Int64(2)
            stride_os_bytes = Int64(mOut.stride[1]) * Int64(2)
            num_m_tiles = (max_rows + self.block_m - 1) // self.block_m
            tiles_per_peer = batch * num_m_tiles
            total_tasks = self.world_size * tiles_per_peer
            grid_x = cutlass.min(Int32(self.num_ctas), total_tasks)
            self._kernel(
                mOut,
                mPeerPtrs,
                mRankOffsets,
                stride_ob_bytes,
                stride_os_bytes,
                me_rank,
                dst_head_offset,
                num_m_tiles,
                total_tasks,
                grid_x,
                s_in,
            ).launch(
                grid=[grid_x, 1, 1],
                block=[self.threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mOut: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            mRankOffsets: cute.Tensor,
            stride_ob_bytes: Int64,
            stride_os_bytes: Int64,
            me_rank: Int32,
            dst_head_offset: Int32,
            num_m_tiles: Int32,
            total_tasks: Int32,
            grid_x: Int32,
            s_in: Int32,
        ):
            bid, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()

            out_base = mOut.iterator.toint()
            s_in_i64 = Int64(s_in)
            dst_row_i64 = Int64(self.dst_row_bytes)

            r_sub = tidx // self.row_v8
            col32 = tidx - r_sub * self.row_v8
            col_off_i64 = Int64(col32 * 32)
            dst_head_off_i64 = Int64(dst_head_offset) * Int64(self.head_bytes)
            z = Uint32(0)

            for idx in cutlass.range(bid, total_tasks, grid_x, unroll=1):
                tile_bm = idx // self.world_size
                peer_idx = (idx + (tile_bm // self.rot_shift)) % self.world_size
                peer = (me_rank + 1 + peer_idx) % self.world_size
                peer_start = Int32(mRankOffsets[peer])
                peer_rows = Int32(mRankOffsets[peer + 1]) - peer_start

                b = tile_bm // num_m_tiles
                m_tile = tile_bm - b * num_m_tiles
                m_start = m_tile * self.block_m

                if m_start < peer_rows:
                    dst_peer_base = Int64(mPeerPtrs[peer])
                    tok_base = Int64(peer_start) + Int64(m_start)
                    src_base = out_base + Int64(b) * stride_ob_bytes + col_off_i64
                    dst_base = (
                        dst_peer_base
                        + Int64(b) * Int64(peer_rows) * dst_row_i64
                        + dst_head_off_i64
                        + col_off_i64
                    )

                    if (
                        m_start + self.block_m <= peer_rows
                        and tok_base + Int64(self.block_m) <= s_in_i64
                    ):
                        if cutlass.const_expr(self.items == 4):
                            r0 = r_sub
                            r1 = r_sub + self.rows_per_step
                            r2 = r_sub + 2 * self.rows_per_step
                            r3 = r_sub + 3 * self.rows_per_step
                            v0 = _ld_global_v8_ef(
                                src_base + (tok_base + Int64(r0)) * stride_os_bytes
                            )
                            v1 = _ld_global_v8_ef(
                                src_base + (tok_base + Int64(r1)) * stride_os_bytes
                            )
                            v2 = _ld_global_v8_ef(
                                src_base + (tok_base + Int64(r2)) * stride_os_bytes
                            )
                            v3 = _ld_global_v8_ef(
                                src_base + (tok_base + Int64(r3)) * stride_os_bytes
                            )
                            d0 = dst_base + Int64(m_start + r0) * dst_row_i64
                            d1 = dst_base + Int64(m_start + r1) * dst_row_i64
                            d2 = dst_base + Int64(m_start + r2) * dst_row_i64
                            d3 = dst_base + Int64(m_start + r3) * dst_row_i64
                            if peer == me_rank:
                                _st_global_v8_wb(d0, v0)
                                _st_global_v8_wb(d1, v1)
                                _st_global_v8_wb(d2, v2)
                                _st_global_v8_wb(d3, v3)
                            else:
                                _st_global_v8_l2ef(d0, v0)
                                _st_global_v8_l2ef(d1, v1)
                                _st_global_v8_l2ef(d2, v2)
                                _st_global_v8_l2ef(d3, v3)
                        else:
                            r0 = r_sub
                            r1 = r_sub + self.rows_per_step
                            v0 = _ld_global_v8_ef(
                                src_base + (tok_base + Int64(r0)) * stride_os_bytes
                            )
                            v1 = _ld_global_v8_ef(
                                src_base + (tok_base + Int64(r1)) * stride_os_bytes
                            )
                            d0 = dst_base + Int64(m_start + r0) * dst_row_i64
                            d1 = dst_base + Int64(m_start + r1) * dst_row_i64
                            if peer == me_rank:
                                _st_global_v8_wb(d0, v0)
                                _st_global_v8_wb(d1, v1)
                            else:
                                _st_global_v8_l2ef(d0, v0)
                                _st_global_v8_l2ef(d1, v1)
                    else:
                        for it in cutlass.range_constexpr(self.items):
                            r_cur = r_sub + it * self.rows_per_step
                            m_cur = m_start + r_cur
                            if m_cur < peer_rows:
                                tok_cur = tok_base + Int64(r_cur)
                                dst_cur = dst_base + Int64(m_cur) * dst_row_i64
                                if tok_cur < s_in_i64:
                                    v = _ld_global_v8_ef(src_base + tok_cur * stride_os_bytes)
                                    if peer == me_rank:
                                        _st_global_v8_wb(dst_cur, v)
                                    else:
                                        _st_global_v8_l2ef(dst_cur, v)
                                else:
                                    if peer == me_rank:
                                        _st_global_v8_wb(dst_cur, [z, z, z, z, z, z, z, z])
                                    else:
                                        _st_global_v8_l2ef(dst_cur, [z, z, z, z, z, z, z, z])


if _CUTE_DSL_AVAILABLE:

    class _LocalOutCopyV8Cute:
        """SM100 256-bit local D2D copy for owned FMHA output + optional inline all-head pad zero.

        Replaces Copy-Engine 2D self-copy (~576 us/layer at ~45 GB/s) and per-layer
        ``cudaMemset2DAsync`` calls (~2,548 calls/req) with a single coalesced 256-bit
        ``ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32`` / ``st.global.wb.v8.u32`` kernel
        running at >4 TB/s local HBM bandwidth (<8 us/layer).
        """

        def __init__(
            self,
            *,
            h_full: int = OVERLAP_H_FULL,
            h_chunk: int = 12,
            num_ctas: int = 152,
        ) -> None:
            self.h_full = int(h_full)
            self.h_chunk = int(h_chunk)
            self.num_ctas = int(num_ctas)
            self.threads = 256
            self.row_v8_chunk = self.h_chunk * 8
            self.row_v8_full = self.h_full * 8
            self.dst_row_bytes = self.h_full * OVERLAP_HEAD_DIM * 2

        @cute.jit
        def __call__(
            self,
            mOut: cute.Tensor,
            mDst: cute.Tensor,
            tok_start: Int32,
            dst_head_offset: Int32,
            zero_all_pad_heads: Int32,
            stream: cuda.CUstream,
        ) -> None:
            self._kernel(mOut, mDst, tok_start, dst_head_offset, zero_all_pad_heads).launch(
                grid=[self.num_ctas, 1, 1],
                block=[self.threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mOut: cute.Tensor,
            mDst: cute.Tensor,
            tok_start: Int32,
            dst_head_offset: Int32,
            zero_all_pad_heads: Int32,
        ) -> None:
            tid, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()

            batch = Int32(mOut.shape[0])
            s_in = Int32(mOut.shape[1])
            local_rows = Int32(mDst.shape[1])

            out_base = mOut.iterator.toint()
            dst_base = mDst.iterator.toint()
            stride_ob_bytes = Int64(mOut.stride[0]) * Int64(2)
            stride_os_bytes = Int64(mOut.stride[1]) * Int64(2)
            dst_row_i64 = Int64(self.dst_row_bytes)
            dst_head_off_i64 = Int64(dst_head_offset) * Int64(OVERLAP_HEAD_DIM * 2)

            rem = s_in - tok_start
            valid_local_rows = Int32(0)
            if rem > Int32(0):
                valid_local_rows = rem
            if valid_local_rows > local_rows:
                valid_local_rows = local_rows

            total_threads = grid_x * self.threads
            global_tid = bid * self.threads + tid

            # Phase A: Coalesced 256-bit local copy of owned chunk rows.
            if cutlass.const_expr(self.row_v8_chunk > 0):
                if valid_local_rows > Int32(0):
                    total_v8 = batch * valid_local_rows * self.row_v8_chunk
                    for idx in cutlass.range(global_tid, total_v8, total_threads, unroll=1):
                        rm = idx // self.row_v8_chunk
                        vec = idx - rm * self.row_v8_chunk
                        b = rm // valid_local_rows
                        r = rm - b * valid_local_rows
                        vec_off = Int64(vec) * Int64(32)
                        src_ptr = (
                            out_base
                            + Int64(b) * stride_ob_bytes
                            + Int64(tok_start + r) * stride_os_bytes
                            + vec_off
                        )
                        dst_ptr = (
                            dst_base
                            + (Int64(b) * Int64(local_rows) + Int64(r)) * dst_row_i64
                            + dst_head_off_i64
                            + vec_off
                        )
                        v = _ld_global_v8_ef(src_ptr)
                        _st_global_v8_wb(dst_ptr, v)

            # Phase B: Inline all-56-head local padding zeroing (only active on tail rank when S_valid < S_pad).
            if zero_all_pad_heads != Int32(0):
                pad_local_rows = local_rows - valid_local_rows
                if pad_local_rows > Int32(0):
                    z = Uint32(0)
                    total_pad_v8 = batch * pad_local_rows * self.row_v8_full
                    for idx in cutlass.range(global_tid, total_pad_v8, total_threads, unroll=1):
                        rm = idx // self.row_v8_full
                        vec = idx - rm * self.row_v8_full
                        b = rm // pad_local_rows
                        pr = rm - b * pad_local_rows
                        r_dst = valid_local_rows + pr
                        dst_ptr = (
                            dst_base
                            + (Int64(b) * Int64(local_rows) + Int64(r_dst)) * dst_row_i64
                            + Int64(vec) * Int64(32)
                        )
                        _st_global_v8_wb(dst_ptr, [z, z, z, z, z, z, z, z])

    class _SharedOutScatterV8Cute:
        """SM100 256-bit scatter of shared-Q FMHA output ``[1, q_len, h_shared, 128]`` to Phase-A owners.

        Maps each global query row ``g_row = q_start + r`` to its Phase-A sequence owner via
        scalar cutoffs ``(r1, r2, r3)``. Under Option A (``q_offsets == rank_offsets``), 100% of
        stores hit local HBM via ``st.global.wb.v8`` (~3 us). Under Option B, only the small
        cross-boundary slice crosses NVLink5 via ``st.global.L1::no_allocate.L2::evict_first.v8``
        (~5 us total). Never writes padding rows (``q_start + q_len <= s_valid``).
        """

        def __init__(
            self,
            *,
            world_size: int = OVERLAP_WORLD_SIZE,
            h_full: int = OVERLAP_H_FULL,
            h_shared: int = 4,
            num_ctas: int = 152,
        ) -> None:
            self.world_size = int(world_size)
            self.h_full = int(h_full)
            self.h_shared = int(h_shared)
            self.num_ctas = int(num_ctas)
            self.threads = 256
            self.row_v8 = self.h_shared * 8
            self.dst_row_bytes = self.h_full * OVERLAP_HEAD_DIM * 2

        @cute.jit
        def __call__(
            self,
            mOutSh: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            r1: Int32,
            r2: Int32,
            r3: Int32,
            q_start: Int32,
            me_rank: Int32,
            dst_head_offset: Int32,
            stream: cuda.CUstream,
        ) -> None:
            self._kernel(mOutSh, mPeerPtrs, r1, r2, r3, q_start, me_rank, dst_head_offset).launch(
                grid=[self.num_ctas, 1, 1],
                block=[self.threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def _kernel(
            self,
            mOutSh: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            r1: Int32,
            r2: Int32,
            r3: Int32,
            q_start: Int32,
            me_rank: Int32,
            dst_head_offset: Int32,
        ) -> None:
            tid, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()

            q_len = Int32(mOutSh.shape[1])
            if q_len > Int32(0):
                out_base = mOutSh.iterator.toint()
                stride_os_bytes = Int64(mOutSh.stride[1]) * Int64(2)
                dst_row_i64 = Int64(self.dst_row_bytes)
                dst_head_off_i64 = Int64(dst_head_offset) * Int64(OVERLAP_HEAD_DIM * 2)

                p0 = Int64(mPeerPtrs[0])
                p1 = Int64(mPeerPtrs[1])
                p2 = Int64(mPeerPtrs[2])
                p3 = Int64(mPeerPtrs[3])

                total_threads = grid_x * self.threads
                global_tid = bid * self.threads + tid
                total_v8 = q_len * self.row_v8

                for idx in cutlass.range(global_tid, total_v8, total_threads, unroll=1):
                    r = idx // self.row_v8
                    vec = idx - r * self.row_v8
                    g_row = q_start + r

                    dst_peer = Int32(0)
                    dst_base = p0
                    peer_start = Int32(0)
                    if g_row >= r1:
                        dst_peer = Int32(1)
                        dst_base = p1
                        peer_start = r1
                    if g_row >= r2:
                        dst_peer = Int32(2)
                        dst_base = p2
                        peer_start = r2
                    if g_row >= r3:
                        dst_peer = Int32(3)
                        dst_base = p3
                        peer_start = r3

                    dst_r = g_row - peer_start
                    vec_off = Int64(vec) * Int64(32)
                    src_ptr = out_base + Int64(r) * stride_os_bytes + vec_off
                    dst_ptr = dst_base + Int64(dst_r) * dst_row_i64 + dst_head_off_i64 + vec_off
                    v = _ld_global_v8_ef(src_ptr)
                    if dst_peer == me_rank:
                        _st_global_v8_wb(dst_ptr, v)
                    else:
                        _st_global_v8_l2ef(dst_ptr, v)


# =============================================================================
# 3. Per-Device Caches, Helpers & Clean Teardown
# =============================================================================

_CE_CACHE: dict[tuple[int, int, int], _CopyEngineP2POutScatter] = {}
_PERSISTENT_V8_CACHE: dict[tuple[int, int, int, int, int, bool], Any] = {}
_LOCAL_COPY_V8_CACHE: dict[tuple[int, int, int, int], Any] = {}
_SHARED_SCATTER_V8_CACHE: dict[tuple[int, int, int, int, int], Any] = {}
_PENDING_OVERLAP: dict[str, tuple[Any, ...]] = {}
_persistent_v8_failed = False
_local_copy_v8_failed = False
_shared_scatter_v8_failed = False


def _p1_fix_enabled() -> bool:
    """Pillar-1 P2P-out fix toggle: skip self CE D2D + zero memset + SM100 LocalOutCopyV8."""
    raw = os.environ.get("H3_ULYSSES_OUT_P1_FIX", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def cleanup_ulysses_out_overlap_caches() -> None:
    """Release cached CE streams/events and compiled scatter kernels."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        for ce in list(_CE_CACHE.values()):
            ce.synchronize()
    _CE_CACHE.clear()
    _PERSISTENT_V8_CACHE.clear()
    _LOCAL_COPY_V8_CACHE.clear()
    _SHARED_SCATTER_V8_CACHE.clear()
    _PENDING_OVERLAP.clear()


def _get_ce_scatter(
    device: torch.device,
    world_size: int = OVERLAP_WORLD_SIZE,
    h_full: int = OVERLAP_H_FULL,
) -> _CopyEngineP2POutScatter:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, int(world_size), int(h_full))
    ce = _CE_CACHE.get(key)
    if ce is None:
        ce = _CopyEngineP2POutScatter(device=device, world_size=world_size, h_full=h_full)
        _CE_CACHE[key] = ce
    return ce


def _get_compiled_persistent_v8(
    device: torch.device,
    *,
    h_chunk: int,
    world_size: int = OVERLAP_WORLD_SIZE,
    h_full: int = OVERLAP_H_FULL,
    num_ctas: int | None = None,
    uneven: bool = False,
) -> Any:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if num_ctas is None:
        num_ctas = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
    key = (dev_idx, int(world_size), int(h_full), int(h_chunk), int(num_ctas), bool(uneven))
    fn = _PERSISTENT_V8_CACHE.get(key)
    if fn is None:
        with torch.cuda.device(device):
            cls = _PersistentV8P2POutCuteUneven if uneven else _PersistentV8P2POutCute
            op = cls(
                world_size=world_size,
                h_full=h_full,
                h_chunk=h_chunk,
                num_ctas=num_ctas,
            )
            b_sym = cute.sym_int()
            s_sym = cute.sym_int()
            sb_sym = cute.sym_int(divisibility=16)
            ss_sym = cute.sym_int(divisibility=16)
            out_f = make_fake_tensor(
                cutlass.BFloat16,
                (b_sym, s_sym, h_chunk, OVERLAP_HEAD_DIM),
                stride=(sb_sym, ss_sym, OVERLAP_HEAD_DIM, 1),
                assumed_align=32,
            )
            ptrs_f = make_fake_compact_tensor(Int64, (world_size,), assumed_align=16)
            stream_f = make_fake_stream(use_tvm_ffi_env_stream=True)
            if uneven:
                rank_offsets_f = make_fake_compact_tensor(
                    Int32, (world_size + 1,), stride_order=(0,), assumed_align=4
                )
                fn = cute.compile(
                    op,
                    out_f,
                    ptrs_f,
                    rank_offsets_f,
                    Int32(0),
                    Int32(0),
                    Int32(0),
                    stream_f,
                    options="--enable-tvm-ffi",
                )
            else:
                fn = cute.compile(
                    op,
                    out_f,
                    ptrs_f,
                    Int32(0),
                    Int32(0),
                    Int32(0),
                    stream_f,
                    options="--enable-tvm-ffi",
                )
            _PERSISTENT_V8_CACHE[key] = fn
            logger.info(
                f"H3UlyssesP2POutOverlap[dev={dev_idx}]: compiled PersistentV8 tail scatter "
                f"(world={world_size}, h_chunk={h_chunk}, num_ctas={num_ctas}, "
                f"threads={op.threads}, block_m={op.block_m}, uneven={uneven}, "
                "policy=l2ef_local_wb)."
            )
    return fn


def _get_compiled_local_copy_v8(
    device: torch.device,
    *,
    h_chunk: int,
    h_full: int = OVERLAP_H_FULL,
    num_ctas: int | None = None,
) -> Any:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if num_ctas is None:
        num_ctas = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
    key = (dev_idx, int(h_full), int(h_chunk), int(num_ctas))
    fn = _LOCAL_COPY_V8_CACHE.get(key)
    if fn is None:
        with torch.cuda.device(device):
            op = _LocalOutCopyV8Cute(
                h_full=h_full,
                h_chunk=h_chunk,
                num_ctas=num_ctas,
            )
            b_sym = cute.sym_int()
            s_sym = cute.sym_int()
            m_sym = cute.sym_int()
            sb_sym = cute.sym_int(divisibility=16)
            ss_sym = cute.sym_int(divisibility=16)
            db_sym = cute.sym_int(divisibility=16)
            ds_sym = cute.sym_int(divisibility=16)
            out_f = make_fake_tensor(
                cutlass.BFloat16,
                (b_sym, s_sym, max(1, int(h_chunk)), OVERLAP_HEAD_DIM),
                stride=(sb_sym, ss_sym, OVERLAP_HEAD_DIM, 1),
                assumed_align=32,
            )
            dst_f = make_fake_tensor(
                cutlass.BFloat16,
                (b_sym, m_sym, h_full, OVERLAP_HEAD_DIM),
                stride=(db_sym, ds_sym, OVERLAP_HEAD_DIM, 1),
                assumed_align=32,
            )
            stream_f = make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                op,
                out_f,
                dst_f,
                Int32(0),
                Int32(0),
                Int32(0),
                stream_f,
                options="--enable-tvm-ffi",
            )
            _LOCAL_COPY_V8_CACHE[key] = fn
            logger.info(
                f"H3UlyssesP2POutOverlap[dev={dev_idx}]: compiled LocalOutCopyV8 "
                f"(h_full={h_full}, h_chunk={h_chunk}, num_ctas={num_ctas})."
            )
    return fn


def _get_compiled_shared_scatter_v8(
    device: torch.device,
    *,
    h_shared: int,
    world_size: int = OVERLAP_WORLD_SIZE,
    h_full: int = OVERLAP_H_FULL,
    num_ctas: int | None = None,
) -> Any:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if num_ctas is None:
        num_ctas = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
    key = (dev_idx, int(world_size), int(h_full), int(h_shared), int(num_ctas))
    fn = _SHARED_SCATTER_V8_CACHE.get(key)
    if fn is None:
        with torch.cuda.device(device):
            op = _SharedOutScatterV8Cute(
                world_size=world_size,
                h_full=h_full,
                h_shared=h_shared,
                num_ctas=num_ctas,
            )
            q_sym = cute.sym_int()
            sb_sym = cute.sym_int(divisibility=16)
            ss_sym = cute.sym_int(divisibility=16)
            out_sh_f = make_fake_tensor(
                cutlass.BFloat16,
                (1, q_sym, h_shared, OVERLAP_HEAD_DIM),
                stride=(sb_sym, ss_sym, OVERLAP_HEAD_DIM, 1),
                assumed_align=32,
            )
            ptrs_f = make_fake_compact_tensor(Int64, (world_size,), assumed_align=16)
            stream_f = make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                op,
                out_sh_f,
                ptrs_f,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                stream_f,
                options="--enable-tvm-ffi",
            )
            _SHARED_SCATTER_V8_CACHE[key] = fn
            logger.info(
                f"H3UlyssesP2POutOverlap[dev={dev_idx}]: compiled SharedOutScatterV8 "
                f"(world={world_size}, h_full={h_full}, h_shared={h_shared}, num_ctas={num_ctas})."
            )
    return fn


def get_compiled_cute_kernel_counts() -> dict[str, int]:
    """Return number of compiled CuTe-DSL output-overlap kernels per cache (for stall-free checks)."""
    return {
        "persistent_v8": len(_PERSISTENT_V8_CACHE),
        "local_copy_v8": len(_LOCAL_COPY_V8_CACHE),
        "shared_scatter_v8": len(_SHARED_SCATTER_V8_CACHE),
    }


def prewarm_p2p_output_overlap_kernels(
    device: torch.device,
    *,
    world_size: int = OVERLAP_WORLD_SIZE,
    h_full: int = OVERLAP_H_FULL,
    local_copy_h_chunks: Sequence[int] = (1, 2, 10, 11, 12, 13, 14, 15),
    tail_heads: int = DEFAULT_OUT_OVERLAP_TAIL_HEADS,
    include_frac: bool = False,
    shared_heads: Sequence[int] = (1, 4, 6),
) -> dict[str, int]:
    """Eagerly compile all SM100 CuTe-DSL output-overlap kernels outside request timing.

    Prevents mid-request CuTe-DSL JIT compilation stalls when:
      - ``H3ClosedLoopController`` shifts per-rank heads across ``[12, 16]`` under either
        ``13+1`` or ``12+2`` tail splits (``h_chunk in {1, 2, 10..15}``),
      - ``TRTLLM_H3_PAIRED_Q_BALANCE=1`` dispatches ``1``-head shared scatter fallback, or
      - ``H3HeteroTokenBalance`` transitions from uniform (``uneven=False``) to uneven
        (``uneven=True``) sequence sharding.
    """
    if (
        not _CUTE_DSL_AVAILABLE
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or get_sm_version() < 100
    ):
        return get_compiled_cute_kernel_counts()

    with torch.cuda.device(device):
        for h_c in sorted({int(h) for h in local_copy_h_chunks if int(h) > 0}):
            _get_compiled_local_copy_v8(device, h_chunk=h_c, h_full=int(h_full))
        if int(world_size) == OVERLAP_WORLD_SIZE:
            tail_set = {1, 2}
            if int(tail_heads) > 0:
                tail_set.add(int(tail_heads))
            for th in sorted(tail_set):
                for uneven_flag in (False, True):
                    _get_compiled_persistent_v8(
                        device,
                        h_chunk=th,
                        world_size=int(world_size),
                        h_full=int(h_full),
                        uneven=uneven_flag,
                    )
        if include_frac and int(world_size) == OVERLAP_WORLD_SIZE:
            for hs in sorted({int(h) for h in shared_heads if int(h) > 0}):
                _get_compiled_shared_scatter_v8(
                    device,
                    h_shared=hs,
                    world_size=int(world_size),
                    h_full=int(h_full),
                )
    return get_compiled_cute_kernel_counts()


def _launch_local_copy_v8_or_fallback(
    out: torch.Tensor,
    dst_local: torch.Tensor,
    tok_start: int,
    dst_head_offset: int,
    *,
    zero_all_pad_heads: bool = False,
) -> None:
    """Copy local rank's valid rows from ``out`` into ``dst_local`` via SM100 256-bit v8 stores."""
    global _local_copy_v8_failed
    batch, s_in, h_chunk, head_dim = out.shape
    local_rows = dst_local.shape[1]
    h_full = dst_local.shape[2]
    if batch == 0 or local_rows == 0:
        return
    if (
        not _local_copy_v8_failed
        and _CUTE_DSL_AVAILABLE
        and h_chunk > 0
        and head_dim == OVERLAP_HEAD_DIM
        and out.is_cuda
        and dst_local.is_cuda
        and out.dtype == torch.bfloat16
        and dst_local.dtype == torch.bfloat16
        and get_sm_version() >= 100
    ):
        if (
            out.data_ptr() % 32 != 0
            or out.stride(3) != 1
            or out.stride(2) != OVERLAP_HEAD_DIM
            or (out.stride(0) % 16 != 0)
            or (out.stride(1) % 16 != 0)
        ):
            out = out.contiguous()
        if (
            dst_local.data_ptr() % 32 == 0
            and dst_local.stride(3) == 1
            and dst_local.stride(2) == OVERLAP_HEAD_DIM
            and (dst_local.stride(0) % 16 == 0)
            and (dst_local.stride(1) % 16 == 0)
        ):
            try:
                fn = _get_compiled_local_copy_v8(out.device, h_chunk=h_chunk, h_full=h_full)
                with torch.cuda.device(out.device):
                    fn(
                        out,
                        dst_local,
                        int(tok_start),
                        int(dst_head_offset),
                        1 if zero_all_pad_heads else 0,
                    )
                return
            except Exception as exc:  # noqa: BLE001
                _local_copy_v8_failed = True
                logger.warning(
                    f"H3UlyssesP2POutOverlap LocalOutCopyV8 failed; using PyTorch copy fallback: {exc}"
                )

    valid_local_rows = max(0, min(local_rows, s_in - tok_start))
    if valid_local_rows > 0 and h_chunk > 0:
        dst_local[:, :valid_local_rows, dst_head_offset : dst_head_offset + h_chunk, :].copy_(
            out[:, tok_start : tok_start + valid_local_rows, :, :]
        )
    if zero_all_pad_heads and valid_local_rows < local_rows:
        dst_local[:, valid_local_rows:local_rows, :, :].zero_()


def _launch_shared_out_scatter_v8_or_fallback(
    out_sh: torch.Tensor,
    ws: _UlyssesP2PWorkspace,
    slot: int,
    ptrs_gpu: torch.Tensor,
    rank_offsets_host: Sequence[int] | None,
    local_rows: int,
    q_start: int,
    dst_head_offset: int,
    h_full: int,
) -> None:
    """Scatter shared-Q FMHA output ``[B, q_len, h_shared, 128]`` to Phase-A sequence owners."""
    global _shared_scatter_v8_failed
    batch, q_len, h_shared, head_dim = out_sh.shape
    if batch == 0 or q_len == 0 or h_shared == 0:
        return
    if rank_offsets_host is not None and len(rank_offsets_host) == OVERLAP_WORLD_SIZE + 1:
        r0, r1, r2, r3, r4 = (int(x) for x in rank_offsets_host)
    else:
        r0, r1, r2, r3, r4 = (
            0,
            local_rows,
            2 * local_rows,
            3 * local_rows,
            4 * local_rows,
        )

    if (
        batch == 1
        and not _shared_scatter_v8_failed
        and _CUTE_DSL_AVAILABLE
        and ws.world_size == OVERLAP_WORLD_SIZE
        and head_dim == OVERLAP_HEAD_DIM
        and out_sh.is_cuda
        and out_sh.dtype == torch.bfloat16
        and get_sm_version() >= 100
    ):
        if (
            out_sh.data_ptr() % 32 != 0
            or out_sh.stride(3) != 1
            or out_sh.stride(2) != OVERLAP_HEAD_DIM
            or (out_sh.stride(0) % 16 != 0)
            or (out_sh.stride(1) % 16 != 0)
        ):
            out_sh = out_sh.contiguous()
        try:
            fn = _get_compiled_shared_scatter_v8(
                out_sh.device,
                h_shared=h_shared,
                world_size=ws.world_size,
                h_full=h_full,
            )
            with torch.cuda.device(out_sh.device):
                fn(
                    out_sh,
                    ptrs_gpu,
                    r1,
                    r2,
                    r3,
                    int(q_start),
                    int(ws.rank),
                    int(dst_head_offset),
                )
            return
        except Exception as exc:  # noqa: BLE001
            _shared_scatter_v8_failed = True
            logger.warning(
                f"H3UlyssesP2POutOverlap SharedOutScatterV8 failed; using PyTorch fallback: {exc}"
            )

    # Pure-PyTorch symmetric-memory fallback preserving exact global-row -> Phase-A owner routing.
    offs = (r0, r1, r2, r3, r4)
    out_base_elems = ws._out_slot_elem_offsets[slot]
    h_dst0 = int(dst_head_offset)
    h_dst1 = h_dst0 + h_shared
    q_end = int(q_start) + q_len
    for peer in range(ws.world_size):
        p_start = offs[peer]
        p_end = offs[peer + 1]
        ov_start = max(int(q_start), p_start)
        ov_end = min(q_end, p_end)
        if ov_end <= ov_start:
            continue
        peer_rows = p_end - p_start
        peer_n_elems = batch * peer_rows * h_full * head_dim
        dst = (
            ws.out_peer_bufs[peer]
            .view(torch.bfloat16)[out_base_elems : out_base_elems + peer_n_elems]
            .view(batch, peer_rows, h_full, head_dim)
        )
        dst[:, ov_start - p_start : ov_end - p_start, h_dst0:h_dst1, :].copy_(
            out_sh[:, ov_start - int(q_start) : ov_end - int(q_start), :, :]
        )


def _resolve_rank_offsets_state(
    *,
    device: torch.device,
    world_size: int,
    local_rows: int,
    rank_offsets: Optional[torch.Tensor],
    max_rows: int,
    r0: int,
    r1: int,
    r2: int,
    r3: int,
    r4: int,
) -> tuple[Optional[torch.Tensor], tuple[int, ...] | None, int]:
    """Normalize device ``rank_offsets``, host ``rank_offsets_host``, and rank-invariant ``eff_max_rows``."""
    rank_offsets_host: tuple[int, ...] | None = None
    if world_size == 4 and r4 > 0:
        rank_offsets_host = (int(r0), int(r1), int(r2), int(r3), int(r4))
    rank_offsets_i32: Optional[torch.Tensor] = None
    if rank_offsets is not None:
        if rank_offsets.ndim != 1 or rank_offsets.numel() != world_size + 1:
            raise ValueError(
                f"Expected rank_offsets shape ({world_size + 1},), got {tuple(rank_offsets.shape)}."
            )
        rank_offsets_i32 = rank_offsets.to(device=device, dtype=torch.int32).contiguous()
    elif rank_offsets_host is not None:
        rank_offsets_i32 = torch.tensor(
            rank_offsets_host, dtype=torch.int32, device=device
        ).contiguous()

    if max_rows > 0:
        eff_max_rows = int(max_rows)
    elif rank_offsets_host is not None:
        eff_max_rows = max(
            rank_offsets_host[p + 1] - rank_offsets_host[p] for p in range(world_size)
        )
    elif rank_offsets_i32 is not None:
        eff_max_rows = int((rank_offsets_i32[1:] - rank_offsets_i32[:-1]).max().item())
    else:
        eff_max_rows = int(local_rows)
    return rank_offsets_i32, rank_offsets_host, eff_max_rows


def _scatter_chunk_torch_fallback(
    out: torch.Tensor,
    ws: _UlyssesP2PWorkspace,
    slot: int,
    local_rows: int,
    dst_head_offset: int,
    h_full: int,
    *,
    rank_offsets_host: Sequence[int] | None = None,
    rank_offsets: Optional[torch.Tensor] = None,
) -> None:
    """Pure-PyTorch symmetric-memory scatter fallback preserving exact slot & barrier contract."""
    batch, s_in, h_chunk, head_dim = out.shape
    out_base_elems = ws._out_slot_elem_offsets[slot]
    h_dst0 = int(dst_head_offset)
    h_dst1 = h_dst0 + h_chunk
    host_offs = rank_offsets_host
    if host_offs is None and rank_offsets is not None:
        host_offs = [int(v) for v in rank_offsets.tolist()]
    for peer_idx in range(ws.world_size):
        peer = (ws.rank + 1 + peer_idx) % ws.world_size
        if host_offs is not None:
            tok_start = int(host_offs[peer])
            peer_rows = int(host_offs[peer + 1]) - tok_start
        else:
            tok_start = peer * local_rows
            peer_rows = local_rows
        peer_n_elems = batch * peer_rows * h_full * head_dim
        dst = (
            ws.out_peer_bufs[peer]
            .view(torch.bfloat16)[out_base_elems : out_base_elems + peer_n_elems]
            .view(batch, peer_rows, h_full, head_dim)
        )
        valid_rows = max(0, min(peer_rows, s_in - tok_start))
        if valid_rows > 0:
            dst[:, :valid_rows, h_dst0:h_dst1, :].copy_(
                out[:, tok_start : tok_start + valid_rows, :, :]
            )
        if valid_rows < peer_rows:
            dst[:, valid_rows:peer_rows, h_dst0:h_dst1, :].zero_()


def _launch_tail_v8_or_fallback(
    out: torch.Tensor,
    ws: _UlyssesP2PWorkspace,
    slot: int,
    ptrs_gpu: torch.Tensor,
    ptrs_host: list[int],
    local_rows: int,
    dst_head_offset: int,
    h_full: int,
    compute_stream: torch.cuda.Stream,
    *,
    rank_offsets: Optional[torch.Tensor] = None,
    rank_offsets_host: Sequence[int] | None = None,
    max_rows: int = 0,
) -> None:
    """Scatter chunk ``out`` on ``compute_stream`` via PersistentV8 (with CE/PyTorch fallback)."""
    global _persistent_v8_failed
    batch, s_in, h_chunk, head_dim = out.shape
    eff_max_rows = int(max_rows) if max_rows > 0 else int(local_rows)
    if batch == 0 or (local_rows == 0 and eff_max_rows == 0):
        return
    if (
        s_in > 0
        and not _persistent_v8_failed
        and _CUTE_DSL_AVAILABLE
        and ws.world_size == OVERLAP_WORLD_SIZE
        and head_dim == OVERLAP_HEAD_DIM
        and out.is_cuda
        and out.dtype == torch.bfloat16
        and get_sm_version() >= 100
    ):
        if (
            out.data_ptr() % 32 != 0
            or out.stride(3) != 1
            or out.stride(2) != OVERLAP_HEAD_DIM
            or (out.stride(0) % 16 != 0)
            or (out.stride(1) % 16 != 0)
        ):
            out = out.contiguous()
        try:
            if rank_offsets is None:
                fn = _get_compiled_persistent_v8(
                    out.device,
                    h_chunk=h_chunk,
                    world_size=ws.world_size,
                    h_full=h_full,
                    uneven=False,
                )
                with torch.cuda.device(out.device):
                    fn(out, ptrs_gpu, int(ws.rank), int(local_rows), int(dst_head_offset))
            else:
                fn = _get_compiled_persistent_v8(
                    out.device,
                    h_chunk=h_chunk,
                    world_size=ws.world_size,
                    h_full=h_full,
                    uneven=True,
                )
                with torch.cuda.device(out.device):
                    fn(
                        out,
                        ptrs_gpu,
                        rank_offsets,
                        int(ws.rank),
                        eff_max_rows,
                        int(dst_head_offset),
                    )
            return
        except Exception as exc:  # noqa: BLE001
            _persistent_v8_failed = True
            logger.warning(
                f"H3UlyssesP2POutOverlap PersistentV8 failed; falling back to CE/PyTorch: {exc}"
            )

    ce = _get_ce_scatter(out.device, world_size=ws.world_size, h_full=h_full)
    can_ce = ce.available and (rank_offsets is None or rank_offsets_host is not None)
    if can_ce:
        ce.launch_async(
            out,
            ptrs_host,
            ws.rank,
            local_rows,
            dst_head_offset,
            compute_stream,
            chunk_idx=1,
            rank_offsets_host=rank_offsets_host,
        )
        ce.join_stream(compute_stream, chunk_idx=1)
        return
    _scatter_chunk_torch_fallback(
        out,
        ws,
        slot,
        local_rows,
        dst_head_offset,
        h_full,
        rank_offsets_host=rank_offsets_host,
        rank_offsets=rank_offsets,
    )


_DIT_ATTN_Q_BOUNDS_SUPPORTED: bool | None = None


def _dit_attn_supports_last_head_q_bounds() -> bool:
    """Return True if ``run_dit_attn_cute`` exposes ``last_head_q_tile_start/end`` runtime bounds."""
    global _DIT_ATTN_Q_BOUNDS_SUPPORTED
    if _DIT_ATTN_Q_BOUNDS_SUPPORTED is None:
        try:
            params = inspect.signature(run_dit_attn_cute).parameters
            _DIT_ATTN_Q_BOUNDS_SUPPORTED = (
                "last_head_q_tile_start" in params and "last_head_q_tile_end" in params
            )
        except (TypeError, ValueError):
            _DIT_ATTN_Q_BOUNDS_SUPPORTED = False
    return _DIT_ATTN_Q_BOUNDS_SUPPORTED


_OVERLAP_R4_STATS: dict[str, int] = {}


def _bump_r4_stat(name: str, delta: int = 1) -> None:
    _OVERLAP_R4_STATS[name] = _OVERLAP_R4_STATS.get(name, 0) + int(delta)


def get_overlap_r4_stats() -> dict[str, int]:
    """Return R4 direct-P2P epilogue scatter and split-cert dispatch counts for audits."""
    return dict(_OVERLAP_R4_STATS)


def reset_overlap_r4_stats() -> None:
    """Reset R4 overlap dispatch counters."""
    _OVERLAP_R4_STATS.clear()


def _resolve_four_peer_boundaries(
    rank_offsets_host: Optional[tuple[int, ...]],
    local_rows: int,
) -> tuple[int, int, int, int]:
    """Return runtime ``(r1, r2, r3, r4)`` global-row boundaries for 4-rank P2P scatter."""
    if rank_offsets_host is not None and len(rank_offsets_host) == 5:
        return (
            int(rank_offsets_host[1]),
            int(rank_offsets_host[2]),
            int(rank_offsets_host[3]),
            int(rank_offsets_host[4]),
        )
    lr = int(local_rows)
    return (lr, 2 * lr, 3 * lr, 4 * lr)


_SPLITKV_MAX_SLOTS = 512
_SPLITKV_KERNELS_CACHE: tuple[Any, Any] | None = None
_SPLITKV_DUAL_KERNELS_CACHE: tuple[Any, Any] | None = None
_SPLITKV_SCRATCH_CACHE: dict[int, tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_SPLITKV_SM_COUNT_CACHE: dict[int, int] = {}


def _splitkv_tail_attn_enabled() -> bool:
    return os.environ.get("TRTLLM_H3_SPLITKV_TAIL_ATTN", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _splitkv_tail_dual_enabled() -> bool:
    return os.environ.get("TRTLLM_H3_SPLITKV_TAIL_DUAL", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _get_splitkv_sm_count(device: torch.device) -> int:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _SPLITKV_SM_COUNT_CACHE.get(dev_idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        _SPLITKV_SM_COUNT_CACHE[dev_idx] = sm
    return sm


def _get_split_kv_tail_kernels():
    global _SPLITKV_KERNELS_CACHE
    if _SPLITKV_KERNELS_CACHE is not None:
        return _SPLITKV_KERNELS_CACHE
    import triton  # noqa: PLC0415
    import triton.language as tl  # noqa: PLC0415

    @triton.jit
    def _split_kv_tail_stage1_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        part_acc_ptr,
        part_m_ptr,
        part_l_ptr,
        stride_qs,
        stride_qh,
        stride_ks,
        stride_kh,
        stride_vs,
        stride_vh,
        s_q_tail,
        s_kv,
        num_splits,
        scale_log2,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM_C: tl.constexpr,
    ):
        head_idx = tl.program_id(0)
        split_idx = tl.program_id(1)

        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM_C)
        m_mask = offs_m < s_q_tail

        q_ptrs = q_ptr + offs_m[:, None] * stride_qs + head_idx * stride_qh + offs_d[None, :]
        q_tile = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

        kv_per_split = tl.cdiv(s_kv, num_splits)
        kv_start = split_idx * kv_per_split
        kv_end = tl.minimum(kv_start + kv_per_split, s_kv)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM_C), dtype=tl.float32)

        for n_start in range(kv_start, kv_end, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            n_mask = offs_n < kv_end
            k_ptrs = k_ptr + offs_n[:, None] * stride_ks + head_idx * stride_kh + offs_d[None, :]
            v_ptrs = v_ptr + offs_n[:, None] * stride_vs + head_idx * stride_vh + offs_d[None, :]
            k_tile = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
            v_tile = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

            qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * scale_log2
            qk = tl.where(n_mask[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p_ij = tl.math.exp2(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p_ij, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_ij.to(tl.bfloat16), v_tile, out_dtype=tl.float32)
            m_i = m_ij

        slot_idx = head_idx * num_splits + split_idx
        acc_base = part_acc_ptr + slot_idx * (BLOCK_M * HEAD_DIM_C)
        tl.store(
            acc_base + offs_m[:, None] * HEAD_DIM_C + offs_d[None, :],
            acc,
            mask=m_mask[:, None],
        )
        ml_base = slot_idx * BLOCK_M + offs_m
        tl.store(part_m_ptr + ml_base, m_i, mask=m_mask)
        tl.store(part_l_ptr + ml_base, l_i, mask=m_mask)

    @triton.jit
    def _split_kv_tail_reduce_p2p_kernel(
        part_acc_ptr,
        part_m_ptr,
        part_l_ptr,
        peer_ptrs_ptr,
        s_q_main,
        s_q_tail,
        r1,
        r2,
        r3,
        r4,
        dst_head_offset,
        full_heads,
        num_splits,
        BLOCK_M: tl.constexpr,
        HEAD_DIM_C: tl.constexpr,
    ):
        head_idx = tl.program_id(0)
        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM_C)
        m_mask = offs_m < s_q_tail

        m_global = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        for split_idx in range(0, num_splits):
            slot_idx = head_idx * num_splits + split_idx
            m_s = tl.load(
                part_m_ptr + slot_idx * BLOCK_M + offs_m, mask=m_mask, other=-float("inf")
            )
            m_global = tl.maximum(m_global, m_s)

        l_global = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_global = tl.zeros((BLOCK_M, HEAD_DIM_C), dtype=tl.float32)
        for split_idx in range(0, num_splits):
            slot_idx = head_idx * num_splits + split_idx
            m_s = tl.load(
                part_m_ptr + slot_idx * BLOCK_M + offs_m, mask=m_mask, other=-float("inf")
            )
            l_s = tl.load(part_l_ptr + slot_idx * BLOCK_M + offs_m, mask=m_mask, other=0.0)
            acc_s = tl.load(
                part_acc_ptr
                + slot_idx * (BLOCK_M * HEAD_DIM_C)
                + offs_m[:, None] * HEAD_DIM_C
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            w_s = tl.where(l_s > 0.0, tl.math.exp2(m_s - m_global), 0.0)
            l_global += l_s * w_s
            acc_global += acc_s * w_s[:, None]

        out_bf16 = (acc_global / tl.maximum(l_global[:, None], 1e-30)).to(tl.bfloat16)

        total_tail = r4 - s_q_main
        p3 = tl.load(peer_ptrs_ptr + 3).to(tl.pointer_type(tl.bfloat16))
        dst_h = dst_head_offset + head_idx
        row_stride = full_heads * HEAD_DIM_C
        h_off = dst_h * HEAD_DIM_C

        if s_q_main >= r3:
            row_mask = offs_m < total_tail
            vals = tl.where(
                m_mask[:, None], out_bf16, tl.zeros((BLOCK_M, HEAD_DIM_C), dtype=tl.bfloat16)
            )
            dst_r = (s_q_main - r3) + offs_m
            dst_ptrs = p3 + dst_r[:, None] * row_stride + h_off + offs_d[None, :]
            tl.store(dst_ptrs, vals, mask=row_mask[:, None])

    _SPLITKV_KERNELS_CACHE = (_split_kv_tail_stage1_kernel, _split_kv_tail_reduce_p2p_kernel)
    return _SPLITKV_KERNELS_CACHE


def _get_split_kv_tail_scratch(
    device: torch.device,
    needed_slots: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = max(_SPLITKV_MAX_SLOTS, int(needed_slots))
    cached = _SPLITKV_SCRATCH_CACHE.get(dev_idx)
    if cached is not None and cached[0] >= cap:
        return cached[1], cached[2], cached[3]
    part_acc = torch.empty((cap, 32, 128), dtype=torch.float32, device=device)
    part_m = torch.empty((cap, 32), dtype=torch.float32, device=device)
    part_l = torch.empty((cap, 32), dtype=torch.float32, device=device)
    _SPLITKV_SCRATCH_CACHE[dev_idx] = (cap, part_acc, part_m, part_l)
    return part_acc, part_m, part_l


def _launch_split_kv_tail_p2p(
    q_tail_3d: torch.Tensor,
    k_3d: torch.Tensor,
    v_3d: torch.Tensor,
    *,
    num_heads: int,
    ptrs_gpu: torch.Tensor,
    s_main: int,
    r1: int,
    r2: int,
    r3: int,
    r4: int,
    dst_head_offset: int,
    full_heads: int,
    scale: float,
) -> None:
    stage1_kernel, reduce_p2p_kernel = _get_split_kv_tail_kernels()
    s_q_tail = int(q_tail_3d.shape[0])
    s_kv = int(k_3d.shape[0])
    h_loc = int(num_heads)
    max_splits = max(1, _SPLITKV_MAX_SLOTS // max(1, h_loc))
    num_splits = min(max_splits, max(1, 148 // max(1, h_loc)))
    part_acc, part_m, part_l = _get_split_kv_tail_scratch(q_tail_3d.device, h_loc * num_splits)
    scale_log2 = float(scale) * 1.4426950408889634
    stage1_kernel[(h_loc, num_splits)](
        q_tail_3d,
        k_3d,
        v_3d,
        part_acc,
        part_m,
        part_l,
        q_tail_3d.stride(0),
        q_tail_3d.stride(1),
        k_3d.stride(0),
        k_3d.stride(1),
        v_3d.stride(0),
        v_3d.stride(1),
        s_q_tail,
        s_kv,
        num_splits,
        scale_log2,
        BLOCK_M=32,
        BLOCK_N=128,
        HEAD_DIM_C=128,
        num_warps=4,
        num_stages=3,
    )
    reduce_p2p_kernel[(h_loc,)](
        part_acc,
        part_m,
        part_l,
        ptrs_gpu,
        s_main,
        s_q_tail,
        r1,
        r2,
        r3,
        r4,
        dst_head_offset,
        full_heads,
        num_splits,
        BLOCK_M=32,
        HEAD_DIM_C=128,
        num_warps=4,
    )


def _get_split_kv_tail_dual_kernels():
    global _SPLITKV_DUAL_KERNELS_CACHE
    if _SPLITKV_DUAL_KERNELS_CACHE is not None:
        return _SPLITKV_DUAL_KERNELS_CACHE
    import triton  # noqa: PLC0415
    import triton.language as tl  # noqa: PLC0415

    @triton.jit
    def _split_kv_tail_dual_stage1_kernel(
        q0_ptr,
        k0_ptr,
        v0_ptr,
        q1_ptr,
        k1_ptr,
        v1_ptr,
        part_acc_ptr,
        part_m_ptr,
        part_l_ptr,
        stride_q0s,
        stride_q0h,
        stride_k0s,
        stride_k0h,
        stride_v0s,
        stride_v0h,
        stride_q1s,
        stride_q1h,
        stride_k1s,
        stride_k1h,
        stride_v1s,
        stride_v1h,
        h0,
        s_q_tail,
        s_kv,
        num_splits,
        scale_log2,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM_C: tl.constexpr,
    ):
        head_idx = tl.program_id(0)
        split_idx = tl.program_id(1)

        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, HEAD_DIM_C), 8), HEAD_DIM_C)
        m_mask = offs_m < s_q_tail

        is_c0 = head_idx < h0
        loc_h = tl.where(is_c0, head_idx, head_idx - h0)
        sq_s = tl.multiple_of(tl.where(is_c0, stride_q0s, stride_q1s), 128)
        sq_h = tl.multiple_of(tl.where(is_c0, stride_q0h, stride_q1h), 128)
        sk_s = tl.multiple_of(tl.where(is_c0, stride_k0s, stride_k1s), 128)
        sk_h = tl.multiple_of(tl.where(is_c0, stride_k0h, stride_k1h), 128)
        sv_s = tl.multiple_of(tl.where(is_c0, stride_v0s, stride_v1s), 128)
        sv_h = tl.multiple_of(tl.where(is_c0, stride_v0h, stride_v1h), 128)

        q_base = tl.where(is_c0, q0_ptr, q1_ptr)
        k_base = tl.where(is_c0, k0_ptr, k1_ptr)
        v_base = tl.where(is_c0, v0_ptr, v1_ptr)

        q_ptrs = q_base + offs_m[:, None] * sq_s + loc_h * sq_h + offs_d[None, :]
        q_tile = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

        kv_blocks = tl.cdiv(s_kv, BLOCK_N)
        base_blk = kv_blocks // num_splits
        rem_blk = kv_blocks - base_blk * num_splits
        blk_start = split_idx * base_blk + tl.minimum(split_idx, rem_blk)
        blk_count = base_blk + tl.where(split_idx < rem_blk, 1, 0)
        kv_start = blk_start * BLOCK_N
        kv_end = tl.minimum((blk_start + blk_count) * BLOCK_N, s_kv)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM_C), dtype=tl.float32)

        for n_start in range(kv_start, kv_end, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            n_mask = offs_n < kv_end
            k_ptrs = k_base + offs_n[:, None] * sk_s + loc_h * sk_h + offs_d[None, :]
            v_ptrs = v_base + offs_n[:, None] * sv_s + loc_h * sv_h + offs_d[None, :]
            k_tile = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
            v_tile = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

            qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * scale_log2
            qk = tl.where(n_mask[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p_ij = tl.math.exp2(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p_ij, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_ij.to(tl.bfloat16), v_tile, out_dtype=tl.float32)
            m_i = m_ij

        slot_idx = head_idx * num_splits + split_idx
        acc_base = part_acc_ptr + slot_idx * (BLOCK_M * HEAD_DIM_C)
        tl.store(
            acc_base + offs_m[:, None] * HEAD_DIM_C + offs_d[None, :],
            acc,
            mask=m_mask[:, None],
        )
        ml_base = slot_idx * BLOCK_M + offs_m
        tl.store(part_m_ptr + ml_base, m_i, mask=m_mask)
        tl.store(part_l_ptr + ml_base, l_i, mask=m_mask)

    @triton.jit
    def _split_kv_tail_reduce_p2p_v2_kernel(
        part_acc_ptr,
        part_m_ptr,
        part_l_ptr,
        peer_ptrs_ptr,
        s_q_main,
        s_q_tail,
        r1,
        r2,
        r3,
        r4,
        dst_head_offset,
        full_heads,
        num_splits,
        BLOCK_M: tl.constexpr,
        HEAD_DIM_C: tl.constexpr,
        D_TILE: tl.constexpr,
    ):
        head_idx = tl.program_id(0)
        d_tile = tl.program_id(1)
        offs_m = tl.arange(0, BLOCK_M)
        offs_d = d_tile * D_TILE + tl.arange(0, D_TILE)
        m_mask = offs_m < s_q_tail

        m_global = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_global = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_global = tl.zeros((BLOCK_M, D_TILE), dtype=tl.float32)

        for split_idx in range(0, num_splits):
            slot_idx = head_idx * num_splits + split_idx
            m_s = tl.load(
                part_m_ptr + slot_idx * BLOCK_M + offs_m, mask=m_mask, other=-float("inf")
            )
            l_s = tl.load(part_l_ptr + slot_idx * BLOCK_M + offs_m, mask=m_mask, other=0.0)
            acc_s = tl.load(
                part_acc_ptr
                + slot_idx * (BLOCK_M * HEAD_DIM_C)
                + offs_m[:, None] * HEAD_DIM_C
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            m_new = tl.maximum(m_global, m_s)
            has_old = l_global > 0.0
            has_new = l_s > 0.0
            w_old = tl.where(has_old, tl.math.exp2(tl.where(has_old, m_global - m_new, 0.0)), 0.0)
            w_new = tl.where(has_new, tl.math.exp2(tl.where(has_new, m_s - m_new, 0.0)), 0.0)
            l_global = l_global * w_old + l_s * w_new
            acc_global = acc_global * w_old[:, None] + acc_s * w_new[:, None]
            m_global = m_new

        out_bf16 = (acc_global / tl.maximum(l_global[:, None], 1e-30)).to(tl.bfloat16)

        total_tail = r4 - s_q_main
        p3 = tl.load(peer_ptrs_ptr + 3).to(tl.pointer_type(tl.bfloat16))
        dst_h = dst_head_offset + head_idx
        row_stride = full_heads * HEAD_DIM_C
        h_off = dst_h * HEAD_DIM_C

        if s_q_main >= r3:
            row_mask = offs_m < total_tail
            vals = tl.where(
                m_mask[:, None], out_bf16, tl.zeros((BLOCK_M, D_TILE), dtype=tl.bfloat16)
            )
            dst_r = (s_q_main - r3) + offs_m
            dst_ptrs = p3 + dst_r[:, None] * row_stride + h_off + offs_d[None, :]
            tl.store(dst_ptrs, vals, mask=row_mask[:, None])

    _SPLITKV_DUAL_KERNELS_CACHE = (
        _split_kv_tail_dual_stage1_kernel,
        _split_kv_tail_reduce_p2p_v2_kernel,
    )
    return _SPLITKV_DUAL_KERNELS_CACHE


def _launch_split_kv_tail_dual_p2p(
    q0_tail_3d: torch.Tensor,
    k0_3d: torch.Tensor,
    v0_3d: torch.Tensor,
    q1_tail_3d: torch.Tensor,
    k1_3d: torch.Tensor,
    v1_3d: torch.Tensor,
    *,
    h0: int,
    h1: int,
    ptrs_gpu: torch.Tensor,
    s_main: int,
    r1: int,
    r2: int,
    r3: int,
    r4: int,
    dst_head_offset: int,
    full_heads: int,
    scale: float,
) -> None:
    dual_stage1, dual_reduce = _get_split_kv_tail_dual_kernels()
    s_q_tail = int(q0_tail_3d.shape[0])
    s_kv = int(k0_3d.shape[0])
    h_tot = int(h0) + int(h1)
    sm_count = _get_splitkv_sm_count(q0_tail_3d.device)
    target_ctas = max(1, 2 * sm_count)
    kv_blocks = (s_kv + 127) // 128
    max_splits = min(kv_blocks, max(1, _SPLITKV_MAX_SLOTS // max(1, h_tot)))
    num_splits = max(1, min(max_splits, target_ctas // max(1, h_tot)))
    part_acc, part_m, part_l = _get_split_kv_tail_scratch(q0_tail_3d.device, h_tot * num_splits)
    scale_log2 = float(scale) * 1.4426950408889634
    dual_stage1[(h_tot, num_splits)](
        q0_tail_3d,
        k0_3d,
        v0_3d,
        q1_tail_3d,
        k1_3d,
        v1_3d,
        part_acc,
        part_m,
        part_l,
        q0_tail_3d.stride(0),
        q0_tail_3d.stride(1),
        k0_3d.stride(0),
        k0_3d.stride(1),
        v0_3d.stride(0),
        v0_3d.stride(1),
        q1_tail_3d.stride(0),
        q1_tail_3d.stride(1),
        k1_3d.stride(0),
        k1_3d.stride(1),
        v1_3d.stride(0),
        v1_3d.stride(1),
        int(h0),
        s_q_tail,
        s_kv,
        num_splits,
        scale_log2,
        BLOCK_M=32,
        BLOCK_N=128,
        HEAD_DIM_C=128,
        num_warps=4,
        num_stages=3,
    )
    dual_reduce[(h_tot, 8)](
        part_acc,
        part_m,
        part_l,
        ptrs_gpu,
        s_main,
        s_q_tail,
        r1,
        r2,
        r3,
        r4,
        dst_head_offset,
        full_heads,
        num_splits,
        BLOCK_M=32,
        HEAD_DIM_C=128,
        D_TILE=16,
        num_warps=2,
    )


def _are_contiguous_head_views(t0: torch.Tensor, t1: torch.Tensor, h0: int) -> bool:
    return (
        t0.stride(1) == t1.stride(1)
        and t0.stride(2) == t1.stride(2)
        and t1.data_ptr() == t0.data_ptr() + int(h0) * t0.stride(2) * t0.element_size()
    )


def _run_flashinfer_chunk(
    qkv: torch.Tensor,
    s_run: int,
    scale: float,
    layer_idx: int = -1,
    *,
    head_offset: int = 0,
    pre_certified: Optional[torch.Tensor] = None,
    pre_flags: Optional[torch.Tensor] = None,
    last_head_q_tile_start: int = -1,
    last_head_q_tile_end: int = -1,
    last_head_row_start: int = -1,
    last_head_row_end: int = -1,
) -> torch.Tensor:
    """Run SM100 CuTe-DSL 2-CTA / FlashInfer NHD FMHA (or PyTorch SDPA) on ``[3, B, S_pad, H, D]``.

    When ``last_head_q_tile_start >= 0`` and ``last_head_q_tile_end > last_head_q_tile_start``:
      - If ``run_dit_attn_cute`` supports runtime ``(last_head_q_tile_start, last_head_q_tile_end)``
        bounds and the layer is CuTe-eligible, executes ALL ``H`` heads (``H-1`` full heads +
        the last head restricted to ``[last_head_q_tile_start, last_head_q_tile_end)``) inside
        ONE single launch with zero extra compile key and zero extra wave!
      - Otherwise (e.g. FlashInfer layers ``L45..L49`` or before the sibling ``dit_attn_cute``
        extension merges), computes the ``H-1`` full heads and the last head's owned valid row
        range ``[last_head_row_start, last_head_row_end)`` cleanly into one output tensor so
        disjoint-row paired output scattering remains 100% bit-accurate across all backends.
    """
    _, batch, s_pad, num_heads, head_dim = qkv.shape
    if s_run == 0:
        return qkv.new_empty((batch, 0, num_heads, head_dim))
    q = qkv[0, :, :s_run, :, :] if s_run < s_pad else qkv[0]
    k = qkv[1, :, :s_run, :, :] if s_run < s_pad else qkv[1]
    v = qkv[2, :, :s_run, :, :] if s_run < s_pad else qkv[2]

    has_q_bounds = last_head_q_tile_start >= 0 and last_head_q_tile_end > last_head_q_tile_start
    if has_q_bounds:
        if (
            _dit_attn_supports_last_head_q_bounds()
            and not is_layer_force_flashinfer(layer_idx)
            and can_use_dit_attn_cute(q, k, v, scale)
        ):
            try:
                return run_dit_attn_cute(
                    q,
                    k,
                    v,
                    scale,
                    layer_idx=layer_idx,
                    head_offset=int(head_offset),
                    last_head_q_tile_start=int(last_head_q_tile_start),
                    last_head_q_tile_end=int(last_head_q_tile_end),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "H3UlyssesP2POutOverlap CuTe-DSL 2-CTA paired-Q chunk failed; "
                    f"falling back to split-head Q-slice path: {exc}"
                )
        # Fallback when dit_attn_cute lacks last_head_q_tile bounds or on L45..L49 FlashInfer layers:
        # compute H-1 full heads + owned row slice [row_s, row_e) of head H-1 into one NHD buffer.
        out_buf = q.new_empty((batch, s_run, num_heads, head_dim))
        if num_heads > 1:
            qkv_full = qkv[:, :, :s_run, :-1, :].contiguous()
            out_buf[:, :, :-1, :].copy_(
                _run_flashinfer_chunk(
                    qkv_full, s_run, scale, layer_idx=layer_idx, head_offset=int(head_offset)
                )
            )
        rs = max(0, int(last_head_row_start)) if last_head_row_start >= 0 else 0
        re = min(s_run, int(last_head_row_end)) if last_head_row_end >= 0 else s_run
        if re > rs:
            q_sl = q[:, rs:re, -1:, :].contiguous()
            k_sl = k[:, :, -1:, :].contiguous()
            v_sl = v[:, :, -1:, :].contiguous()
            out_sl = run_flashinfer_cute_dsl_sdpa_qkv(q_sl, k_sl, v_sl, scale)
            out_buf[:, rs:re, -1:, :].copy_(out_sl)
        return out_buf

    if not is_layer_force_flashinfer(layer_idx) and can_use_dit_attn_cute(q, k, v, scale):
        try:
            return run_dit_attn_cute(
                q,
                k,
                v,
                scale,
                layer_idx=layer_idx,
                head_offset=int(head_offset),
                pre_certified=pre_certified,
                pre_flags=pre_flags,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"H3UlyssesP2POutOverlap CuTe-DSL 2-CTA attn chunk failed; falling back to FlashInfer: {exc}"
            )
    if (
        flashinfer_cute_dsl_sdpa_available()
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and head_dim == FLASHINFER_CUTE_HEAD_DIM
        and s_run >= FLASHINFER_CUTE_MIN_SEQ_LEN
    ):
        try:
            wrapper, _, _ = _get_fi_wrapper(
                q.device, batch, s_run, num_heads, head_dim, q.dtype, scale
            )
            q_rag = (
                q.view(batch * s_run, num_heads, head_dim)
                if q.is_contiguous()
                else q.contiguous().view(batch * s_run, num_heads, head_dim)
            )
            k_rag = (
                k.view(batch * s_run, num_heads, head_dim)
                if k.is_contiguous()
                else k.contiguous().view(batch * s_run, num_heads, head_dim)
            )
            v_rag = (
                v.view(batch * s_run, num_heads, head_dim)
                if v.is_contiguous()
                else v.contiguous().view(batch * s_run, num_heads, head_dim)
            )
            return wrapper.run(q_rag, k_rag, v_rag).view(batch, s_run, num_heads, head_dim)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"H3UlyssesP2POutOverlap FlashInfer chunk failed; falling back to PyTorch SDPA: {exc}"
            )

    out_bhsd = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
    )
    return out_bhsd.transpose(1, 2).contiguous()


# =============================================================================
# 4. Atomic 0-Graph-Break Custom Op (Unquantized FlashInfer CuTe-DSL Fast Path)
# =============================================================================


def _run_ulysses_fmha_p2p_out_overlap_impl(
    qkv0: torch.Tensor,
    qkv1: torch.Tensor,
    group_name: str,
    local_rows: int,
    world_size: int,
    valid_seq_len: int,
    scale: float,
    mode: str,
    head_offset: int = -1,
    full_heads: int = 0,
    rank_offsets: Optional[torch.Tensor] = None,
    max_rows: int = 0,
    r0: int = 0,
    r1: int = 0,
    r2: int = 0,
    r3: int = 0,
    r4: int = 0,
    layer_idx: int = -1,
    producer_norm_meta: Optional[tuple[int, int, int]] = None,
) -> torch.Tensor:
    """Shared implementation for 2-chunk FMHA + overlapped Copy-Engine DMA / PersistentV8 P2P scatter."""
    _, batch, s_pad, h0, head_dim = qkv0.shape
    h1 = qkv1.shape[3]
    h_local = h0 + h1
    eff_full_heads = int(full_heads) if full_heads > 0 else h_local * world_size
    if batch == 0 or local_rows == 0:
        return qkv0.new_empty((batch, local_rows, eff_full_heads, head_dim))

    rank_offsets_i32, rank_offsets_host, eff_max_rows = _resolve_rank_offsets_state(
        device=qkv0.device,
        world_size=world_size,
        local_rows=local_rows,
        rank_offsets=rank_offsets,
        max_rows=max_rows,
        r0=r0,
        r1=r1,
        r2=r2,
        r3=r3,
        r4=r4,
    )

    s_run = s_pad if valid_seq_len < 0 else min(int(valid_seq_len), s_pad)
    n_elems = batch * local_rows * eff_full_heads * head_dim
    # Use rank-invariant eff_max_rows so all 4 ranks always agree on symm_mem vs fallback.
    req_out_bytes = batch * max(int(local_rows), eff_max_rows) * eff_full_heads * head_dim * 2
    req_qkv_bytes = max(
        req_out_bytes * 3,
        3
        * batch
        * (eff_full_heads // world_size + 3)
        * max(s_pad, eff_max_rows * world_size)
        * head_dim
        * 2,
    )

    ws = _get_workspace(
        group_name, qkv0.device, req_qkv_bytes=req_qkv_bytes, req_out_bytes=req_out_bytes
    )
    if ws is None or ws.world_size != world_size or req_out_bytes > ws.out_slot_bytes:
        out0 = _run_flashinfer_chunk(qkv0, s_run, scale, layer_idx=layer_idx)
        out1 = _run_flashinfer_chunk(qkv1, s_run, scale, layer_idx=layer_idx)
        out_full = torch.cat((out0, out1), dim=2)
        return _fallback_out(
            out_full,
            group_name,
            False,
            local_rows,
            world_size,
            head_offset=head_offset,
            full_heads=eff_full_heads,
            rank_offsets=rank_offsets_i32,
        )

    eff_head_offset = int(head_offset) if head_offset >= 0 else (ws.rank * h_local)
    compute_stream = torch.cuda.current_stream(qkv0.device)
    slot, ptrs_gpu, elem_offset = ws.next_out_slot()
    ptrs_host = ws.out_peer_ptrs_host[slot]
    dst_local = ws.out_local_bf16[elem_offset : elem_offset + n_elems].view(
        batch, local_rows, eff_full_heads, head_dim
    )
    local_tok_start = (
        int(rank_offsets_host[ws.rank]) if rank_offsets_host is not None else (ws.rank * local_rows)
    )
    ce = _get_ce_scatter(qkv0.device, world_size=world_size, h_full=eff_full_heads)
    can_ce = ce.available and (rank_offsets_i32 is None or rank_offsets_host is not None)
    use_p1_fix = _p1_fix_enabled()
    local_copy_mode = resolve_local_out_copy_mode()
    # Round-3 Opt 1: when local_copy_mode == "ce_async" (default), ALL 4 peers (3 remote + local
    # self) launch asynchronously on CE streams concurrently with Chunk-1 FMHA, eliminating the
    # serialized Stream-7 LocalOutCopyV8 kernel. Set TRTLLM_H3_LOCAL_OUT_COPY_MODE=v8_stream7 to
    # revert to the comb-v12 Pillar-1 Stream-7 LocalOutCopyV8 path for clean ABBA comparison.
    use_async_local_ce = can_ce and (local_copy_mode == "ce_async")
    skip_self_ce = (not use_async_local_ce) and use_p1_fix
    skip_pad_memset_ce = use_p1_fix or use_async_local_ce

    dst_head_off1 = eff_head_offset + h0
    q0_sl = qkv0[0, :, :s_run, :, :] if s_run < s_pad else qkv0[0]
    k0_sl = qkv0[1, :, :s_run, :, :] if s_run < s_pad else qkv0[1]
    v0_sl = qkv0[2, :, :s_run, :, :] if s_run < s_pad else qkv0[2]
    q1_sl = qkv1[0, :, :s_run, :, :] if s_run < s_pad else qkv1[0]
    k1_sl = qkv1[1, :, :s_run, :, :] if s_run < s_pad else qkv1[1]
    v1_sl = qkv1[2, :, :s_run, :, :] if s_run < s_pad else qkv1[2]

    # Target B1: combined (h0 + h1)-head runtime norm certification for runtime-checked layers.
    # Replaces 2 separate (norm_partials + certify_heads) chains with ONE full-occupancy (14h) pass.
    pre_flags0: Optional[torch.Tensor] = None
    pre_cert0: Optional[torch.Tensor] = None
    pre_flags1: Optional[torch.Tensor] = None
    pre_cert1: Optional[torch.Tensor] = None
    if (
        batch == 1
        and s_run > 0
        and needs_runtime_poly_cert(
            layer_idx,
            s_run,
            head_offset=eff_head_offset,
            local_heads=h_local,
            device=qkv0.device,
        )
        and can_use_dit_attn_cute(q0_sl, k0_sl, v0_sl, scale)
        and can_use_dit_attn_cute(q1_sl, k1_sl, v1_sl, scale)
    ):
        used_prod_cert = False
        if (
            producer_norm_cert_env_enabled()
            and producer_norm_meta is not None
            and ws is not None
            and world_size == 4
            and h_local <= PRODUCER_NORM_MAX_HEADS
        ):
            prod_slot, prod_norm_off, prod_s_valid = producer_norm_meta
            if prod_slot in (0, 1) and prod_norm_off >= 0 and prod_s_valid == s_run:
                if rank_offsets_host is not None and len(rank_offsets_host) == 5:
                    rank_m_tiles = (
                        (rank_offsets_host[1] - rank_offsets_host[0] + 127) // 128,
                        (rank_offsets_host[2] - rank_offsets_host[1] + 127) // 128,
                        (rank_offsets_host[3] - rank_offsets_host[2] + 127) // 128,
                        (rank_offsets_host[4] - rank_offsets_host[3] + 127) // 128,
                    )
                else:
                    mt_u = (int(local_rows) + 127) // 128
                    rank_m_tiles = (mt_u, mt_u, mt_u, mt_u)
                if all(0 <= mt <= PRODUCER_NORM_MAX_M_TILES for mt in rank_m_tiles):
                    try:
                        prod_partials = ws.producer_norm_tensor(
                            prod_slot,
                            h_local,
                            norm_byte_offset=prod_norm_off,
                        )
                        pre_flags0, pre_cert0, pre_flags1, pre_cert1 = (
                            certify_dit_attn_split_chunks_from_producer(
                                prod_partials,
                                s_run,
                                s_run,
                                h0,
                                h1,
                                rank_m_tiles,
                                s_k=s_run,
                            )
                        )
                        used_prod_cert = True
                        _bump_r4_stat("split_cert_14h_producer")
                    except Exception as exc:  # noqa: BLE001
                        pre_flags0 = pre_cert0 = pre_flags1 = pre_cert1 = None
                        used_prod_cert = False
                        logger.warning(
                            "H3UlyssesP2POutOverlap producer split-cert failed; "
                            f"falling back to norm_partials split-cert: {exc}"
                        )
        if not used_prod_cert:
            try:
                pre_flags0, pre_cert0, pre_flags1, pre_cert1 = certify_dit_attn_split_chunks(
                    q0_sl, k0_sl, q1_sl, k1_sl
                )
                _bump_r4_stat("split_cert_14h")
            except Exception as exc:  # noqa: BLE001
                pre_flags0 = pre_cert0 = pre_flags1 = pre_cert1 = None
                logger.warning(
                    f"H3UlyssesP2POutOverlap split-cert 14h failed; falling back to per-chunk cert: {exc}"
                )

    # V10 B3_t2 Split-KV tail path: eliminates the 149th partial Q-tile wave across all local heads
    # when 1 <= s_run % 256 <= 32 (S in {37893, 37898, 37912}; S=37886 has remainder 254 -> passthrough).
    s_main = (int(s_run) // 256) * 256
    if (
        _splitkv_tail_attn_enabled()
        and mode != "ce4"
        and can_ce
        and not skip_self_ce
        and batch == 1
        and world_size == 4
        and head_dim == 128
        and qkv0.dtype == torch.bfloat16
        and qkv1.dtype == torch.bfloat16
        and pre_flags0 is None
        and pre_flags1 is None
        and not is_layer_force_flashinfer(layer_idx)
        and s_main > 0
        and 1 <= (s_run - s_main) <= 32
    ):
        r1_eff, r2_eff, r3_eff, r4_eff = _resolve_four_peer_boundaries(
            rank_offsets_host, local_rows
        )
        if (
            r3_eff <= s_main < s_run <= r4_eff
            and 1 <= (r4_eff - s_main) <= 32
            and q0_sl.stride(-1) == 1
            and k0_sl.stride(-1) == 1
            and v0_sl.stride(-1) == 1
            and q1_sl.stride(-1) == 1
            and k1_sl.stride(-1) == 1
            and v1_sl.stride(-1) == 1
        ):
            q0_main = q0_sl[:, :s_main]
            q1_main = q1_sl[:, :s_main]
            if can_use_dit_attn_cute(
                q0_main, k0_sl, v0_sl, scale
            ) and can_use_dit_attn_direct_p2p_scatter(
                q1_main,
                k1_sl,
                v1_sl,
                scale,
                layer_idx=layer_idx,
                head_offset=dst_head_off1,
                world_size=world_size,
            ):
                try:
                    out0_main = run_dit_attn_cute(
                        q0_main,
                        k0_sl,
                        v0_sl,
                        scale,
                        layer_idx=layer_idx,
                        head_offset=eff_head_offset,
                    )
                    ce.launch_async(
                        out0_main,
                        ptrs_host,
                        ws.rank,
                        local_rows,
                        eff_head_offset,
                        compute_stream,
                        chunk_idx=0,
                        rank_offsets_host=rank_offsets_host,
                        skip_self=False,
                        skip_pad_memset=True,
                    )
                    run_dit_attn_cute_static_p2p_scatter(
                        q1_main,
                        k1_sl,
                        v1_sl,
                        ptrs_gpu,
                        r1_eff,
                        r2_eff,
                        r3_eff,
                        s_main,
                        ws.rank,
                        dst_head_off1,
                        eff_full_heads,
                        scale,
                        layer_idx=layer_idx,
                    )
                    q0_tail_3d = q0_sl[0, s_main:s_run]
                    k0_3d = k0_sl[0]
                    v0_3d = v0_sl[0]
                    q1_tail_3d = q1_sl[0, s_main:s_run]
                    k1_3d = k1_sl[0]
                    v1_3d = v1_sl[0]
                    if (
                        _splitkv_tail_dual_enabled()
                        and dst_head_off1 == eff_head_offset + h0
                        and h0 > 0
                        and h1 > 0
                        and (q0_tail_3d.stride(0) % 128 == 0)
                        and (q0_tail_3d.stride(1) % 128 == 0)
                        and (k0_3d.stride(0) % 128 == 0)
                        and (k0_3d.stride(1) % 128 == 0)
                        and (v0_3d.stride(0) % 128 == 0)
                        and (v0_3d.stride(1) % 128 == 0)
                        and (q1_tail_3d.stride(0) % 128 == 0)
                        and (q1_tail_3d.stride(1) % 128 == 0)
                        and (k1_3d.stride(0) % 128 == 0)
                        and (k1_3d.stride(1) % 128 == 0)
                        and (v1_3d.stride(0) % 128 == 0)
                        and (v1_3d.stride(1) % 128 == 0)
                    ):
                        _launch_split_kv_tail_dual_p2p(
                            q0_tail_3d,
                            k0_3d,
                            v0_3d,
                            q1_tail_3d,
                            k1_3d,
                            v1_3d,
                            h0=h0,
                            h1=h1,
                            ptrs_gpu=ptrs_gpu,
                            s_main=s_main,
                            r1=r1_eff,
                            r2=r2_eff,
                            r3=r3_eff,
                            r4=r4_eff,
                            dst_head_offset=eff_head_offset,
                            full_heads=eff_full_heads,
                            scale=scale,
                        )
                        _bump_r4_stat("splitkv_tail_dual_b3t2")
                    elif (
                        dst_head_off1 == eff_head_offset + h0
                        and _are_contiguous_head_views(q0_sl, q1_sl, h0)
                        and _are_contiguous_head_views(k0_sl, k1_sl, h0)
                        and _are_contiguous_head_views(v0_sl, v1_sl, h0)
                    ):
                        _launch_split_kv_tail_p2p(
                            q0_tail_3d,
                            k0_3d,
                            v0_3d,
                            num_heads=h0 + h1,
                            ptrs_gpu=ptrs_gpu,
                            s_main=s_main,
                            r1=r1_eff,
                            r2=r2_eff,
                            r3=r3_eff,
                            r4=r4_eff,
                            dst_head_offset=eff_head_offset,
                            full_heads=eff_full_heads,
                            scale=scale,
                        )
                    else:
                        _launch_split_kv_tail_p2p(
                            q0_tail_3d,
                            k0_3d,
                            v0_3d,
                            num_heads=h0,
                            ptrs_gpu=ptrs_gpu,
                            s_main=s_main,
                            r1=r1_eff,
                            r2=r2_eff,
                            r3=r3_eff,
                            r4=r4_eff,
                            dst_head_offset=eff_head_offset,
                            full_heads=eff_full_heads,
                            scale=scale,
                        )
                        _launch_split_kv_tail_p2p(
                            q1_tail_3d,
                            k1_3d,
                            v1_3d,
                            num_heads=h1,
                            ptrs_gpu=ptrs_gpu,
                            s_main=s_main,
                            r1=r1_eff,
                            r2=r2_eff,
                            r3=r3_eff,
                            r4=r4_eff,
                            dst_head_offset=dst_head_off1,
                            full_heads=eff_full_heads,
                            scale=scale,
                        )
                    ce.join_stream(compute_stream, chunk_idx=0, skip_self=False)
                    if layer_idx >= 0:
                        record_phase_b_end(group_name, layer_idx)
                    ws.handle.barrier(channel=2 + slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
                    if layer_idx >= 0:
                        record_phase_a_start(group_name, layer_idx)
                    _bump_r4_stat("splitkv_tail_b3t2")
                    return dst_local
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        f"H3UlyssesP2POutOverlap Split-KV tail path failed ({exc}); falling back to standard overlap."
                    )

    # Chunk 0 FMHA on compute_stream.
    out0 = _run_flashinfer_chunk(
        qkv0,
        s_run,
        scale,
        layer_idx=layer_idx,
        head_offset=eff_head_offset,
        pre_certified=pre_cert0,
        pre_flags=pre_flags0,
    )

    # Launch Chunk 0 P2P via zero-SM Copy-Engine DMA (overlapped with Chunk 1 FMHA).
    used_ce_c0 = False
    if can_ce:
        ce.launch_async(
            out0,
            ptrs_host,
            ws.rank,
            local_rows,
            eff_head_offset,
            compute_stream,
            chunk_idx=0,
            rank_offsets_host=rank_offsets_host,
            skip_self=skip_self_ce,
            skip_pad_memset=skip_pad_memset_ce,
        )
        used_ce_c0 = True
    else:
        _launch_tail_v8_or_fallback(
            out0,
            ws,
            slot,
            ptrs_gpu,
            ptrs_host,
            local_rows,
            eff_head_offset,
            eff_full_heads,
            compute_stream,
            rank_offsets=rank_offsets_i32,
            rank_offsets_host=rank_offsets_host,
            max_rows=eff_max_rows,
        )

    # Target A: Direct destination-aware P2P epilogue scatter for static-certified Chunk 1.
    # Eliminates intermediate out1 HBM write/read and standalone PersistentV8 launch while
    # executing concurrently with Chunk 0's async CE DMA onto disjoint destination head ranges.
    used_direct_p2p_c1 = False
    out1: Optional[torch.Tensor] = None
    if (
        mode != "ce4"
        and batch == 1
        and world_size == 4
        and s_run > 0
        and pre_flags1 is None
        and can_use_dit_attn_direct_p2p_scatter(
            q1_sl,
            k1_sl,
            v1_sl,
            scale,
            layer_idx=layer_idx,
            head_offset=dst_head_off1,
            world_size=world_size,
        )
    ):
        r1_eff, r2_eff, r3_eff, r4_eff = _resolve_four_peer_boundaries(
            rank_offsets_host, local_rows
        )
        try:
            run_dit_attn_cute_static_p2p_scatter(
                q1_sl,
                k1_sl,
                v1_sl,
                ptrs_gpu,
                r1_eff,
                r2_eff,
                r3_eff,
                r4_eff,
                ws.rank,
                dst_head_off1,
                eff_full_heads,
                scale,
                layer_idx=layer_idx,
            )
            used_direct_p2p_c1 = True
            _bump_r4_stat("direct_p2p_c1")
        except Exception as exc:  # noqa: BLE001
            used_direct_p2p_c1 = False
            logger.warning(
                "H3UlyssesP2POutOverlap direct P2P epilogue scatter failed; "
                f"falling back to Chunk-1 + PersistentV8: {exc}"
            )

    if (
        not used_direct_p2p_c1
        and mode != "ce4"
        and batch == 1
        and world_size == 4
        and s_run > 0
        and can_use_dit_attn_runtime_direct_p2p_scatter(
            q1_sl,
            k1_sl,
            v1_sl,
            scale,
            layer_idx=layer_idx,
            head_offset=dst_head_off1,
            world_size=world_size,
        )
    ):
        r1_eff, r2_eff, r3_eff, r4_eff = _resolve_four_peer_boundaries(
            rank_offsets_host, local_rows
        )
        covered_rows = ((s_run + 511) // 512) * 512
        if r4_eff <= covered_rows:
            try:
                run_dit_attn_cute_runtime_p2p_scatter(
                    q1_sl,
                    k1_sl,
                    v1_sl,
                    ptrs_gpu,
                    r1_eff,
                    r2_eff,
                    r3_eff,
                    r4_eff,
                    ws.rank,
                    dst_head_off1,
                    eff_full_heads,
                    scale,
                    layer_idx=layer_idx,
                    head_offset=dst_head_off1,
                    pre_certified=pre_cert1,
                    pre_flags=pre_flags1,
                )
                used_direct_p2p_c1 = True
                _bump_r4_stat("runtime_direct_p2p_c1")
            except Exception as exc:  # noqa: BLE001
                used_direct_p2p_c1 = False
                logger.warning(
                    "H3UlyssesP2POutOverlap runtime direct P2P epilogue scatter failed; "
                    f"falling back to Chunk-1 + PersistentV8: {exc}"
                )

    if not used_direct_p2p_c1:
        # Chunk 1 FMHA on compute_stream (runs concurrently with CE DMA of Chunk 0!).
        out1 = _run_flashinfer_chunk(
            qkv1,
            s_run,
            scale,
            layer_idx=layer_idx,
            head_offset=dst_head_off1,
            pre_certified=pre_cert1,
            pre_flags=pre_flags1,
        )

    # Stream-7 SM100 local copy for Chunk 0 ONLY when skip_self_ce=True (v8_stream7 fallback).
    if used_ce_c0 and skip_self_ce:
        _launch_local_copy_v8_or_fallback(
            out0,
            dst_local,
            local_tok_start,
            eff_head_offset,
            zero_all_pad_heads=False,
        )

    # Chunk 1 P2P tail: skipped when direct P2P epilogue scatter already populated all 4 peers.
    used_ce_c1 = False
    did_inline_pad_zero = False
    if not used_direct_p2p_c1:
        assert out1 is not None
        if mode == "ce4" and can_ce:
            ce.launch_async(
                out1,
                ptrs_host,
                ws.rank,
                local_rows,
                dst_head_off1,
                compute_stream,
                chunk_idx=1,
                rank_offsets_host=rank_offsets_host,
                skip_self=skip_self_ce,
                skip_pad_memset=skip_pad_memset_ce,
            )
            used_ce_c1 = True
            _bump_r4_stat("ce4_c1")
            if skip_self_ce:
                _launch_local_copy_v8_or_fallback(
                    out1,
                    dst_local,
                    local_tok_start,
                    dst_head_off1,
                    zero_all_pad_heads=True,
                )
                did_inline_pad_zero = True
        else:
            _launch_tail_v8_or_fallback(
                out1,
                ws,
                slot,
                ptrs_gpu,
                ptrs_host,
                local_rows,
                dst_head_off1,
                eff_full_heads,
                compute_stream,
                rank_offsets=rank_offsets_i32,
                rank_offsets_host=rank_offsets_host,
                max_rows=eff_max_rows,
            )
            _bump_r4_stat("tail_v8_c1")

    # Join all async CE streams onto compute_stream before the collective symm_mem barrier.
    if used_ce_c0:
        ce.join_stream(compute_stream, chunk_idx=0, skip_self=skip_self_ce)
    if used_ce_c1:
        ce.join_stream(compute_stream, chunk_idx=1, skip_self=skip_self_ce)

    if layer_idx >= 0:
        record_phase_b_end(group_name, layer_idx)
    ws.handle.barrier(channel=2 + slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    if layer_idx >= 0:
        record_phase_a_start(group_name, layer_idx)

    # Race-free post-Barrier-2 local pad zeroing: after Barrier 2 all remote peers have completed
    # writes into dst_local; only the tail rank when S_valid < S_pad zeroes its trailing pad slice
    # across all 56 heads (<0.5 us) whenever per-layer CE memset was skipped.
    if (
        skip_pad_memset_ce
        and (used_ce_c0 or used_ce_c1 or used_direct_p2p_c1)
        and not did_inline_pad_zero
    ):
        valid_local_rows = max(0, min(local_rows, s_run - local_tok_start))
        if valid_local_rows < local_rows:
            dst_local[:, valid_local_rows:local_rows, :, :].zero_()

    return dst_local


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_fmha_p2p_out_overlap_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_ulysses_fmha_p2p_out_overlap(
    qkv0: torch.Tensor,
    qkv1: torch.Tensor,
    group_name: str,
    local_rows: int,
    world_size: int,
    valid_seq_len: int,
    scale: float,
    mode: str,
    head_offset: int = -1,
    full_heads: int = 0,
    rank_offsets: Optional[torch.Tensor] = None,
    max_rows: int = 0,
    r0: int = 0,
    r1: int = 0,
    r2: int = 0,
    r3: int = 0,
    r4: int = 0,
) -> torch.Tensor:
    """Atomic 2-chunk FMHA + overlapped Copy-Engine DMA / PersistentV8 tail P2P scatter.

    Supports both uniform and heterogeneous Ulysses-4 per-layer head partitions
    (``head_offset``, ``full_heads``) and uneven per-rank token shards
    (``rank_offsets``, ``max_rows``, host ``r0..r4``).

    Inputs:
        ``qkv0``: ``[3, B, S_total, H_0, 128]`` BF16 contiguous NHD
        ``qkv1``: ``[3, B, S_total, H_1, 128]`` BF16 contiguous NHD
    Returns:
        ``[B, local_rows, eff_full_heads, 128]`` BF16 contiguous NHD.
    """
    return _run_ulysses_fmha_p2p_out_overlap_impl(
        qkv0,
        qkv1,
        group_name,
        local_rows,
        world_size,
        valid_seq_len,
        scale,
        mode,
        head_offset,
        full_heads,
        rank_offsets,
        max_rows,
        r0,
        r1,
        r2,
        r3,
        r4,
    )


@h3_ulysses_fmha_p2p_out_overlap.register_fake
def _(
    qkv0: torch.Tensor,
    qkv1: torch.Tensor,
    group_name: str,
    local_rows: int,
    world_size: int,
    valid_seq_len: int,
    scale: float,
    mode: str,
    head_offset: int = -1,
    full_heads: int = 0,
    rank_offsets: Optional[torch.Tensor] = None,
    max_rows: int = 0,
    r0: int = 0,
    r1: int = 0,
    r2: int = 0,
    r3: int = 0,
    r4: int = 0,
) -> torch.Tensor:
    del group_name, valid_seq_len, scale, mode, head_offset, rank_offsets, max_rows
    del r0, r1, r2, r3, r4
    _, batch, _, h0, head_dim = qkv0.shape
    eff_full_heads = full_heads if full_heads > 0 else (h0 + qkv1.shape[3]) * world_size
    return qkv0.new_empty((batch, local_rows, eff_full_heads, head_dim))


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_fmha_p2p_out_overlap_slot_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_ulysses_fmha_p2p_out_overlap_slot(
    qkv_token: torch.Tensor,
    hidden_states: torch.Tensor,
    group_name: str,
    world_size: int,
    scale: float,
    mode: str,
    head_offset: int = -1,
    full_heads: int = 0,
    valid_seq_len: int = -1,
    layer_idx: int = -1,
) -> torch.Tensor:
    """Zero-guard slot-handoff FMHA + overlapped Copy-Engine DMA / SM100 v8 P2P scatter.

    Transparently consumes EITHER a 2-chunk split-QKV slot entry OR a hybrid fractional-Q
    slot entry produced by ``qkv_qk_rope_p2p_split_slot_cute`` so ``torch.compile`` never
    recompiles when the closed-loop controller updates per-layer head/Q partitions at runtime.
    """
    del qkv_token
    batch, local_rows = hidden_states.shape[:2]
    eff_full_heads = int(full_heads) if full_heads > 0 else OVERLAP_H_FULL
    entry = pop_pending_split_qkv_slot(group_name)
    if entry is None:
        raise RuntimeError(
            f"Missing pending split/frac-QKV P2P slot for group={group_name!r}; "
            "qkv_qk_rope_p2p_split_slot_cute must run immediately before "
            "h3_ulysses_fmha_p2p_out_overlap_slot."
        )
    if isinstance(entry[0], str) and entry[0] == "frac":
        return _run_ulysses_fmha_p2p_out_overlap_frac_entry(
            entry=entry,
            hidden_states=hidden_states,
            group_name=group_name,
            world_size=world_size,
            scale=scale,
            layer_idx=layer_idx,
            full_heads=eff_full_heads,
            valid_seq_len=valid_seq_len,
        )
    if isinstance(entry[0], str) and entry[0] == "paired":
        return _run_ulysses_fmha_p2p_out_overlap_paired_entry(
            entry=entry,
            hidden_states=hidden_states,
            group_name=group_name,
            world_size=world_size,
            scale=scale,
            mode=mode,
            layer_idx=layer_idx,
            full_heads=eff_full_heads,
            valid_seq_len=valid_seq_len,
        )

    producer_norm_meta: Optional[tuple[int, int, int]] = None
    if len(entry) >= 7:
        _, elem_offset, eff_s_total, eff_local_heads, tail_heads, packed, head_off_override = entry[
            :7
        ]
        if len(entry) >= 8:
            producer_norm_meta = entry[7]
    else:
        _, elem_offset, eff_s_total, eff_local_heads, tail_heads, packed = entry
        head_off_override = -1
    eff_head_offset = int(head_off_override) if int(head_off_override) >= 0 else int(head_offset)

    if batch == 0 or local_rows == 0:
        return hidden_states.new_empty((batch, local_rows, eff_full_heads, OVERLAP_HEAD_DIM))
    if packed is None:
        ws = _get_workspace(group_name, hidden_states.device)
        if ws is None:
            raise RuntimeError(f"Missing P2P workspace for group={group_name!r}.")
        n_elems = 3 * batch * eff_s_total * eff_local_heads * OVERLAP_HEAD_DIM
        packed = ws.local_bf16[elem_offset : elem_offset + n_elems]

    h0 = eff_local_heads - tail_heads
    qkv0, qkv1 = unpack_split_qkv(packed, batch, eff_s_total, h0, eff_local_heads, OVERLAP_HEAD_DIM)
    token_shard = get_runtime_token_shard(
        group_name, local_rows=local_rows, batch=batch, world_size=world_size
    )
    if token_shard is not None and len(token_shard.rank_offsets) == 5:
        rank_offsets_dev = token_shard.rank_offsets_dev
        max_rows = int(token_shard.max_rows)
        r0, r1, r2, r3, r4 = token_shard.rank_offsets
        min_rank_rows = min(token_shard.rank_rows)
    else:
        rank_offsets_dev = None
        max_rows = 0
        r0 = r1 = r2 = r3 = r4 = 0
        min_rank_rows = local_rows

    eff_valid_seq = (
        int(valid_seq_len) if valid_seq_len >= 0 else get_runtime_valid_seq_len(group_name)
    )
    if eff_valid_seq >= 0 and not (0 <= eff_valid_seq <= eff_s_total):
        raise ValueError(f"valid_seq_len={eff_valid_seq} out of range [0, {eff_s_total}].")

    if min_rank_rows < OVERLAP_MIN_LOCAL_ROWS:
        s_run = eff_s_total if eff_valid_seq < 0 else min(eff_valid_seq, eff_s_total)
        qkv_full = torch.cat((qkv0, qkv1), dim=3)
        out_full = _run_flashinfer_chunk(qkv_full, s_run, scale, layer_idx=layer_idx)
        return h3_ulysses_p2p_out(
            out_full,
            group_name,
            False,
            local_rows,
            world_size,
            eff_head_offset,
            eff_full_heads,
            rank_offsets_dev,
            max_rows,
        )

    return _run_ulysses_fmha_p2p_out_overlap_impl(
        qkv0,
        qkv1,
        group_name,
        local_rows,
        world_size,
        eff_valid_seq,
        scale,
        mode,
        eff_head_offset,
        eff_full_heads,
        rank_offsets_dev,
        max_rows,
        r0,
        r1,
        r2,
        r3,
        r4,
        layer_idx=layer_idx,
        producer_norm_meta=producer_norm_meta,
    )


@h3_ulysses_fmha_p2p_out_overlap_slot.register_fake
def _(
    qkv_token: torch.Tensor,
    hidden_states: torch.Tensor,
    group_name: str,
    world_size: int,
    scale: float,
    mode: str,
    head_offset: int = -1,
    full_heads: int = 0,
    valid_seq_len: int = -1,
    layer_idx: int = -1,
) -> torch.Tensor:
    del qkv_token, group_name, world_size, scale, mode, head_offset, valid_seq_len, layer_idx
    batch, local_rows = hidden_states.shape[:2]
    eff_full_heads = full_heads if full_heads > 0 else OVERLAP_H_FULL
    return hidden_states.new_empty((batch, local_rows, eff_full_heads, OVERLAP_HEAD_DIM))


def _fallback_frac_out_gather(
    out_own: Optional[torch.Tensor],
    out_sh: Optional[torch.Tensor],
    *,
    group_name: str,
    world_size: int,
    batch: int,
    local_rows: int,
    s_run: int,
    eff_full_heads: int,
    own_head_offset: int,
    h_own: int,
    o4: int,
    h_shared: int,
    q_offsets: Sequence[int],
    rank_offsets_host: Sequence[int] | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Exact pure-PyTorch/NCCL fallback for fractional-Q output gathering."""
    import torch.distributed as dist

    from .ulysses_p2p_scatter import _resolve_process_group

    pg = _resolve_process_group(group_name)
    rank = dist.get_rank(pg)
    if rank_offsets_host is not None and len(rank_offsets_host) == world_size + 1:
        r_offs = tuple(int(v) for v in rank_offsets_host)
    else:
        r_offs = tuple(p * local_rows for p in range(world_size + 1))

    out_local = torch.zeros(
        (batch, local_rows, eff_full_heads, OVERLAP_HEAD_DIM), device=device, dtype=dtype
    )
    my_r0 = r_offs[rank]
    my_valid = max(0, min(local_rows, s_run - my_r0))

    # Exchange per-rank (own_head_offset, h_own) so fallback does not rely on plan lookup.
    peer_meta: list[tuple[int, int]] = [(0, 0)] * world_size
    dist.all_gather_object(peer_meta, (int(own_head_offset), int(h_own)), group=pg)

    # 1. Gather owned-head slices for every peer's head range into local rows.
    for src_r in range(world_size):
        h0, h_cnt = peer_meta[src_r]
        h1 = h0 + h_cnt
        if h_cnt <= 0:
            continue
        buf = (
            out_own.contiguous()
            if (src_r == rank and out_own is not None)
            else torch.empty((batch, s_run, h_cnt, OVERLAP_HEAD_DIM), device=device, dtype=dtype)
        )
        dist.broadcast(buf, src=dist.get_global_rank(pg, src_r), group=pg)
        if my_valid > 0:
            out_local[:, :my_valid, h0:h1, :].copy_(buf[:, my_r0 : my_r0 + my_valid, :, :])

    # 2. Gather shared-Q head slices into matching local rows.
    if h_shared > 0:
        h_sh0 = int(o4)
        h_sh1 = h_sh0 + h_shared
        for src_r in range(world_size):
            qs = int(q_offsets[src_r])
            qe = int(q_offsets[src_r + 1])
            ql = qe - qs
            if ql <= 0:
                continue
            buf = (
                out_sh.contiguous()
                if (src_r == rank and out_sh is not None)
                else torch.empty(
                    (batch, ql, h_shared, OVERLAP_HEAD_DIM), device=device, dtype=dtype
                )
            )
            dist.broadcast(buf, src=dist.get_global_rank(pg, src_r), group=pg)
            ov0 = max(qs, my_r0)
            ov1 = min(qe, my_r0 + my_valid)
            if ov1 > ov0:
                out_local[:, ov0 - my_r0 : ov1 - my_r0, h_sh0:h_sh1, :].copy_(
                    buf[:, ov0 - qs : ov1 - qs, :, :]
                )
    return out_local


def _run_ulysses_fmha_p2p_out_overlap_frac_entry(
    *,
    entry: tuple[Any, ...],
    hidden_states: torch.Tensor,
    group_name: str,
    world_size: int,
    scale: float,
    layer_idx: int,
    full_heads: int = 0,
    valid_seq_len: int = -1,
) -> torch.Tensor:
    """Execute hybrid Fractional-Q FMHA + overlapped 3-peer remote CE DMA + SM100 v8 scatter.

    Consumes the 11-tuple ``("frac", slot, elem_offset, eff_s_total, h_int_local, h_int_max,
    h_shared, o4, q_offsets, local_head_offset, fallback_qkv)`` pushed by
    ``_run_qkv_qk_rope_p2p_frac_impl``.
    """
    (
        tag,
        _qkv_slot,
        elem_offset,
        eff_s_total,
        h_int_local,
        h_int_max,
        h_shared,
        o4,
        q_offsets_raw,
        own_head_offset,
        fallback_qkv,
    ) = entry
    if tag != "frac":
        raise RuntimeError(f"Expected frac slot entry tag='frac', got {tag!r}.")

    batch, local_rows = hidden_states.shape[:2]
    eff_full_heads = int(full_heads) if full_heads > 0 else OVERLAP_H_FULL
    if batch == 0 or local_rows == 0:
        return hidden_states.new_empty((batch, local_rows, eff_full_heads, OVERLAP_HEAD_DIM))

    q_offsets = tuple(int(v) for v in q_offsets_raw)
    eff_s_total = int(eff_s_total)
    h_own = int(h_int_local)
    h_int_max = int(h_int_max)
    h_shared = int(h_shared)
    shared_head_offset = int(o4)
    own_head_offset = int(own_head_offset)

    token_shard = get_runtime_token_shard(
        group_name, local_rows=local_rows, batch=batch, world_size=world_size
    )
    if token_shard is not None and len(token_shard.rank_offsets) == world_size + 1:
        rank_offsets_dev = token_shard.rank_offsets_dev
        rank_offsets_host: tuple[int, ...] | None = tuple(int(v) for v in token_shard.rank_offsets)
        eff_max_rows = int(token_shard.max_rows)
    else:
        rank_offsets_dev = None
        rank_offsets_host = None
        eff_max_rows = local_rows

    eff_valid_seq = (
        int(valid_seq_len) if valid_seq_len >= 0 else get_runtime_valid_seq_len(group_name)
    )
    s_run = eff_s_total if eff_valid_seq < 0 else min(eff_valid_seq, eff_s_total)

    req_out_bytes = (
        batch * max(int(local_rows), eff_max_rows) * eff_full_heads * OVERLAP_HEAD_DIM * 2
    )
    ws = _get_workspace(group_name, hidden_states.device, req_out_bytes=req_out_bytes)
    if ws is not None:
        me_rank = ws.rank
    else:
        import torch.distributed as dist

        from .ulysses_p2p_scatter import _resolve_process_group

        me_rank = dist.get_rank(_resolve_process_group(group_name))

    q_start = q_offsets[me_rank]
    q_end = q_offsets[me_rank + 1]
    q_len = max(0, q_end - q_start)

    if fallback_qkv is not None:
        qkv_own, q_sh, k_sh, v_sh = fallback_qkv
    else:
        if ws is None:
            raise RuntimeError(f"Missing P2P workspace for group={group_name!r}.")
        _, _, _, _, total_local_elems, _ = frac_qkv_slot_layout(
            s_total=eff_s_total,
            h_int_local=h_own,
            h_int_max=h_int_max,
            h_shared=h_shared,
            q_len_local=q_len,
            q_max=q_len,
            head_dim=OVERLAP_HEAD_DIM,
        )
        packed = ws.local_bf16[elem_offset : elem_offset + total_local_elems]
        qkv_own, q_sh, k_sh, v_sh = unpack_frac_qkv_slot(
            packed,
            s_total=eff_s_total,
            h_int_local=h_own,
            h_int_max=h_int_max,
            h_shared=h_shared,
            q_len_local=q_len,
            head_dim=OVERLAP_HEAD_DIM,
        )

    if ws is None or ws.world_size != world_size or req_out_bytes > ws.out_slot_bytes:
        out_own = (
            _run_flashinfer_chunk(qkv_own, s_run, scale, layer_idx=layer_idx) if h_own > 0 else None
        )
        out_sh = None
        if h_shared > 0 and q_len > 0:
            k_sh_run = k_sh[:, :s_run, :, :] if s_run < eff_s_total else k_sh
            v_sh_run = v_sh[:, :s_run, :, :] if s_run < eff_s_total else v_sh
            out_sh = run_flashinfer_cute_dsl_sdpa_qkv(q_sh, k_sh_run, v_sh_run, scale)
        return _fallback_frac_out_gather(
            out_own,
            out_sh,
            group_name=group_name,
            world_size=world_size,
            batch=batch,
            local_rows=local_rows,
            s_run=s_run,
            eff_full_heads=eff_full_heads,
            own_head_offset=own_head_offset,
            h_own=h_own,
            o4=shared_head_offset,
            h_shared=h_shared,
            q_offsets=q_offsets,
            rank_offsets_host=rank_offsets_host,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

    compute_stream = torch.cuda.current_stream(hidden_states.device)
    slot_out, ptrs_gpu, out_elem_offset = ws.next_out_slot()
    ptrs_host = ws.out_peer_ptrs_host[slot_out]
    n_out_elems = batch * local_rows * eff_full_heads * OVERLAP_HEAD_DIM
    dst_local = ws.out_local_bf16[out_elem_offset : out_elem_offset + n_out_elems].view(
        batch, local_rows, eff_full_heads, OVERLAP_HEAD_DIM
    )
    local_tok_start = (
        int(rank_offsets_host[me_rank]) if rank_offsets_host is not None else (me_rank * local_rows)
    )
    ce = _get_ce_scatter(hidden_states.device, world_size=world_size, h_full=eff_full_heads)
    can_ce = ce.available and (rank_offsets_dev is None or rank_offsets_host is not None)

    # 1. FMHA_own on compute_stream (full S_valid x S_valid on h_own heads).
    out_own: Optional[torch.Tensor] = None
    if h_own > 0:
        out_own = _run_flashinfer_chunk(qkv_own, s_run, scale, layer_idx=layer_idx)

    # 2. Async 3-peer remote CE DMA of out_own (skip_self=True, skip_pad_memset=True).
    used_ce_own = False
    if out_own is not None:
        if can_ce:
            ce.launch_async(
                out_own,
                ptrs_host,
                me_rank,
                local_rows,
                own_head_offset,
                compute_stream,
                chunk_idx=0,
                rank_offsets_host=rank_offsets_host,
                skip_self=True,
                skip_pad_memset=True,
            )
            used_ce_own = True
        else:
            _launch_tail_v8_or_fallback(
                out_own,
                ws,
                slot_out,
                ptrs_gpu,
                ptrs_host,
                local_rows,
                own_head_offset,
                eff_full_heads,
                compute_stream,
                rank_offsets=rank_offsets_dev,
                rank_offsets_host=rank_offsets_host,
                max_rows=eff_max_rows,
            )

    # 3. FMHA_shared_Q on compute_stream (runs CONCURRENTLY with 3-peer remote CE DMA!).
    out_sh: Optional[torch.Tensor] = None
    if h_shared > 0 and q_len > 0:
        k_sh_run = k_sh[:, :s_run, :, :] if s_run < eff_s_total else k_sh
        v_sh_run = v_sh[:, :s_run, :, :] if s_run < eff_s_total else v_sh
        out_sh = run_flashinfer_cute_dsl_sdpa_qkv(q_sh, k_sh_run, v_sh_run, scale)

    # 4. SM100 256-bit local copy of out_own + inline all-56-head local padding zeroing (<8 us).
    if out_own is not None and used_ce_own:
        _launch_local_copy_v8_or_fallback(
            out_own,
            dst_local,
            local_tok_start,
            own_head_offset,
            zero_all_pad_heads=True,
        )
    else:
        valid_local_rows = max(0, min(local_rows, s_run - local_tok_start))
        if valid_local_rows < local_rows:
            dst_local[:, valid_local_rows:local_rows, :, :].zero_()

    # 5. SM100 256-bit scatter of out_sh to Phase-A sequence owners (~3-5 us).
    if out_sh is not None:
        _launch_shared_out_scatter_v8_or_fallback(
            out_sh,
            ws,
            slot_out,
            ptrs_gpu,
            rank_offsets_host,
            local_rows,
            q_start,
            shared_head_offset,
            eff_full_heads,
        )

    # 6. Join 3 remote CE streams + Barrier-2 timing + collective symm_mem barrier.
    if used_ce_own:
        ce.join_stream(compute_stream, chunk_idx=0, skip_self=True)

    if layer_idx >= 0:
        record_phase_b_end(group_name, layer_idx)
    ws.handle.barrier(channel=2 + slot_out, timeout_ms=_DEFAULT_TIMEOUT_MS)
    if layer_idx >= 0:
        record_phase_a_start(group_name, layer_idx)
    return dst_local


def _fallback_paired_out(
    out0_excl: Optional[torch.Tensor],
    out1: Optional[torch.Tensor],
    out0_sh: Optional[torch.Tensor],
    *,
    group_name: str,
    world_size: int,
    batch: int,
    local_rows: int,
    s_run: int,
    eff_full_heads: int,
    own_head_offset: int,
    h_excl: int,
    shared_global_head: int,
    q_row_start: int,
    q_row_end: int,
    rank_offsets_host: Sequence[int] | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Exact pure-PyTorch/NCCL fallback for Paired-Rank Single-Shared-Head Q-Tile output gather."""
    import torch.distributed as dist

    from .ulysses_p2p_scatter import _resolve_process_group

    pg = _resolve_process_group(group_name)
    rank = dist.get_rank(pg)
    if rank_offsets_host is not None and len(rank_offsets_host) == world_size + 1:
        r_offs = tuple(int(v) for v in rank_offsets_host)
    else:
        r_offs = tuple(p * local_rows for p in range(world_size + 1))

    out_local = torch.zeros(
        (batch, local_rows, eff_full_heads, OVERLAP_HEAD_DIM), device=device, dtype=dtype
    )
    my_r0 = r_offs[rank]
    my_valid = max(0, min(local_rows, s_run - my_r0))

    if out0_excl is not None and out1 is not None:
        out_own = torch.cat((out0_excl, out1), dim=2).contiguous()
    elif out0_excl is not None:
        out_own = out0_excl.contiguous()
    elif out1 is not None:
        out_own = out1.contiguous()
    else:
        out_own = None

    peer_meta: list[tuple[int, int, int, int, int]] = [(0, 0, -1, 0, 0)] * world_size
    dist.all_gather_object(
        peer_meta,
        (
            int(own_head_offset),
            int(h_excl),
            int(shared_global_head),
            int(q_row_start),
            int(q_row_end),
        ),
        group=pg,
    )

    for src_r in range(world_size):
        h0, h_cnt, sh_h, qs, qe = peer_meta[src_r]
        if h_cnt > 0:
            buf = (
                out_own
                if (src_r == rank and out_own is not None)
                else torch.empty(
                    (batch, s_run, h_cnt, OVERLAP_HEAD_DIM), device=device, dtype=dtype
                )
            )
            dist.broadcast(buf, src=dist.get_global_rank(pg, src_r), group=pg)
            if my_valid > 0:
                out_local[:, :my_valid, h0 : h0 + h_cnt, :].copy_(
                    buf[:, my_r0 : my_r0 + my_valid, :, :]
                )
        q_len = max(0, min(s_run, qe) - max(0, qs))
        if sh_h >= 0 and q_len > 0:
            qs_c = max(0, qs)
            qe_c = min(s_run, qe)
            sh_buf = (
                out0_sh[:, qs_c:qe_c, :, :].contiguous()
                if (src_r == rank and out0_sh is not None)
                else torch.empty((batch, q_len, 1, OVERLAP_HEAD_DIM), device=device, dtype=dtype)
            )
            dist.broadcast(sh_buf, src=dist.get_global_rank(pg, src_r), group=pg)
            ov0 = max(qs_c, my_r0)
            ov1 = min(qe_c, my_r0 + my_valid)
            if ov1 > ov0:
                out_local[:, ov0 - my_r0 : ov1 - my_r0, sh_h : sh_h + 1, :].copy_(
                    sh_buf[:, ov0 - qs_c : ov1 - qs_c, :, :]
                )
    return out_local


def _run_ulysses_fmha_p2p_out_overlap_paired_entry(
    *,
    entry: tuple,
    hidden_states: torch.Tensor,
    group_name: str,
    world_size: int,
    scale: float,
    mode: str,
    layer_idx: int,
    full_heads: int,
    valid_seq_len: int,
) -> torch.Tensor:
    """Execute Round-3 Opt 3: Paired-Rank Single-Shared-Head Q-Tile FMHA + Overlapped Output Scatter.

    Replaces the 4-way 6-head fractional-Q extra FMHA launch with a 2-pair 1-shared-head design:
      - Pair A (ranks 0, 1) shares 1 head ``h_A`` split into disjoint 256-row Q-tile ranges
        ``[0, q_split_A)`` on rank 0 and ``[q_split_A, n_q_tiles)`` on rank 1.
      - Pair B (ranks 2, 3) shares 1 head ``h_B`` split into ``[0, q_split_B)`` on rank 2 and
        ``[q_split_B, n_q_tiles)`` on rank 3.
      - Each rank's Chunk 0 packs ``(h0_excl)`` exclusive heads + ``1`` shared head as the LAST
        head and launches ONE FMHA kernel with runtime ``(last_head_q_tile_start, end)`` bounds.
      - Chunk 0's async CE DMA transfers BOTH the exclusive heads AND the disjoint owned rows of
        the shared head on the same CE streams concurrently with Chunk 1 (1 tail exclusive head)!
      - Zero extra FMHA launches, zero extra barriers, zero dynamic shapes, zero extra compile keys.
    """
    (
        _tag,
        elem_offset,
        eff_s_total,
        h_excl,
        tail_heads,
        own_head_offset,
        shared_global_head,
        q_tile_start,
        q_tile_end,
        q_row_start,
        q_row_end,
        packed,
        qkv_fallback,
    ) = entry[:13]

    batch, local_rows = hidden_states.shape[:2]
    eff_full_heads = int(full_heads) if full_heads > 0 else OVERLAP_H_FULL
    if batch == 0 or local_rows == 0 or eff_s_total == 0:
        return hidden_states.new_empty((batch, local_rows, eff_full_heads, OVERLAP_HEAD_DIM))

    s_run = valid_seq_len if (0 < valid_seq_len < eff_s_total) else eff_s_total
    h_excl_i = int(h_excl)
    tail_i = min(int(tail_heads), h_excl_i) if h_excl_i > 0 else 0
    h0_excl = h_excl_i - tail_i
    sh_head_i = int(shared_global_head)
    slot_has_shared = sh_head_i >= 0
    qr0 = max(0, min(s_run, int(q_row_start))) if slot_has_shared else 0
    qr1 = max(qr0, min(s_run, int(q_row_end))) if slot_has_shared else 0
    has_shared = slot_has_shared and qr1 > qr0
    h0_total = h0_excl + (1 if slot_has_shared else 0)

    rank_offsets_dev = packed[0] if packed is not None else None
    rank_offsets_host = packed[1] if packed is not None else None
    eff_max_rows = int(packed[2]) if packed is not None else local_rows
    if eff_max_rows <= 0:
        eff_max_rows = local_rows

    req_out_bytes = batch * max(local_rows, eff_max_rows) * eff_full_heads * OVERLAP_HEAD_DIM * 2
    req_qkv_bytes = 3 * batch * eff_s_total * max(h0_total + tail_i, 1) * OVERLAP_HEAD_DIM * 2
    ws = _get_workspace(
        group_name,
        hidden_states.device,
        req_qkv_bytes=req_qkv_bytes,
        req_out_bytes=req_out_bytes,
    )

    if qkv_fallback is not None:
        qkv_c0, qkv_c1 = qkv_fallback
    else:
        if ws is None or ws.world_size != world_size:
            raise RuntimeError(
                f"SymmetricMemory workspace missing for paired-Q QKV slot on group={group_name!r}"
            )
        n_c0 = 3 * batch * eff_s_total * h0_total * OVERLAP_HEAD_DIM
        n_c1 = 3 * batch * eff_s_total * tail_i * OVERLAP_HEAD_DIM
        base = int(elem_offset)
        qkv_c0 = (
            ws.qkv_local_bf16[base : base + n_c0].view(
                3, batch, eff_s_total, h0_total, OVERLAP_HEAD_DIM
            )
            if h0_total > 0
            else None
        )
        qkv_c1 = (
            ws.qkv_local_bf16[base + n_c0 : base + n_c0 + n_c1].view(
                3, batch, eff_s_total, tail_i, OVERLAP_HEAD_DIM
            )
            if tail_i > 0
            else None
        )

    # Pure NCCL fallback when symm_mem workspace is unavailable.
    if ws is None or ws.world_size != world_size or req_out_bytes > ws.out_slot_bytes:
        out0 = (
            _run_flashinfer_chunk(
                qkv_c0,
                s_run,
                scale,
                layer_idx=layer_idx,
                head_offset=-1 if has_shared else int(own_head_offset),
                last_head_q_tile_start=int(q_tile_start) if has_shared else -1,
                last_head_q_tile_end=int(q_tile_end) if has_shared else -1,
                last_head_row_start=qr0 if has_shared else -1,
                last_head_row_end=qr1 if has_shared else -1,
            )
            if qkv_c0 is not None
            else None
        )
        out1 = (
            _run_flashinfer_chunk(
                qkv_c1,
                s_run,
                scale,
                layer_idx=layer_idx,
                head_offset=int(own_head_offset) + h0_excl,
            )
            if qkv_c1 is not None
            else None
        )
        out0_excl = out0[:, :, :h0_excl, :] if (out0 is not None and h0_excl > 0) else None
        out0_sh = (
            out0[:, :, h0_excl : h0_excl + 1, :] if (out0 is not None and has_shared) else None
        )
        return _fallback_paired_out(
            out0_excl,
            out1,
            out0_sh,
            group_name=group_name,
            world_size=world_size,
            batch=batch,
            local_rows=local_rows,
            s_run=s_run,
            eff_full_heads=eff_full_heads,
            own_head_offset=int(own_head_offset),
            h_excl=h_excl_i,
            shared_global_head=sh_head_i,
            q_row_start=qr0,
            q_row_end=qr1,
            rank_offsets_host=rank_offsets_host,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

    compute_stream = torch.cuda.current_stream(hidden_states.device)
    slot_out, ptrs_gpu, out_elem_offset = ws.next_out_slot()
    ptrs_host = ws.out_peer_ptrs_host[slot_out]
    n_out_elems = batch * local_rows * eff_full_heads * OVERLAP_HEAD_DIM
    dst_local = ws.out_local_bf16[out_elem_offset : out_elem_offset + n_out_elems].view(
        batch, local_rows, eff_full_heads, OVERLAP_HEAD_DIM
    )
    local_tok_start = (
        int(rank_offsets_host[ws.rank]) if rank_offsets_host is not None else (ws.rank * local_rows)
    )
    ce = _get_ce_scatter(hidden_states.device, world_size=world_size, h_full=eff_full_heads)
    can_ce = ce.available and (rank_offsets_dev is None or rank_offsets_host is not None)
    use_p1_fix = _p1_fix_enabled()
    local_copy_mode = resolve_local_out_copy_mode()
    use_async_local_ce = can_ce and (local_copy_mode == "ce_async")
    skip_self_ce = (not use_async_local_ce) and use_p1_fix
    skip_pad_memset_ce = use_p1_fix or use_async_local_ce

    # 1. Chunk 0 FMHA on compute_stream (h0_excl full heads + 1 paired shared head with Q bounds).
    out0: Optional[torch.Tensor] = None
    out0_excl: Optional[torch.Tensor] = None
    out0_sh: Optional[torch.Tensor] = None
    if qkv_c0 is not None:
        out0 = _run_flashinfer_chunk(
            qkv_c0,
            s_run,
            scale,
            layer_idx=layer_idx,
            head_offset=-1 if has_shared else int(own_head_offset),
            last_head_q_tile_start=int(q_tile_start) if has_shared else -1,
            last_head_q_tile_end=int(q_tile_end) if has_shared else -1,
            last_head_row_start=qr0 if has_shared else -1,
            last_head_row_end=qr1 if has_shared else -1,
        )
        if h0_excl > 0:
            out0_excl = out0[:, :, :h0_excl, :]
        if has_shared:
            out0_sh = out0[:, :, h0_excl : h0_excl + 1, :]

    # 2. Async CE DMA of Chunk 0 (exclusive heads + disjoint shared-head rows on same CE streams!).
    used_ce_c0 = False
    if out0_excl is not None:
        if can_ce:
            ce.launch_async(
                out0_excl,
                ptrs_host,
                ws.rank,
                local_rows,
                int(own_head_offset),
                compute_stream,
                chunk_idx=0,
                rank_offsets_host=rank_offsets_host,
                skip_self=skip_self_ce,
                skip_pad_memset=skip_pad_memset_ce,
                shared_out=out0_sh,
                shared_dst_head=sh_head_i,
                shared_q_row_start=qr0,
                shared_q_row_end=qr1,
            )
            used_ce_c0 = True
        else:
            _launch_tail_v8_or_fallback(
                out0_excl.contiguous(),
                ws,
                slot_out,
                ptrs_gpu,
                ptrs_host,
                local_rows,
                int(own_head_offset),
                eff_full_heads,
                compute_stream,
                rank_offsets=rank_offsets_dev,
                rank_offsets_host=rank_offsets_host,
                max_rows=eff_max_rows,
            )
            if out0_sh is not None:
                _launch_shared_out_scatter_v8_or_fallback(
                    out0_sh[:, qr0:qr1, :, :].contiguous(),
                    ws,
                    slot_out,
                    ptrs_gpu,
                    rank_offsets_host,
                    local_rows,
                    qr0,
                    sh_head_i,
                    eff_full_heads,
                )
    elif out0_sh is not None:
        _launch_shared_out_scatter_v8_or_fallback(
            out0_sh[:, qr0:qr1, :, :].contiguous(),
            ws,
            slot_out,
            ptrs_gpu,
            rank_offsets_host,
            local_rows,
            qr0,
            sh_head_i,
            eff_full_heads,
        )

    # 3. Chunk 1 FMHA (tail exclusive head(s), default 1 head) concurrently with Chunk-0 CE DMA!
    # Target A: use direct destination-aware P2P epilogue scatter when static-certified & mode != "ce4".
    dst_head_off1 = int(own_head_offset) + h0_excl
    out1: Optional[torch.Tensor] = None
    used_direct_p2p_c1 = False
    if qkv_c1 is not None:
        s_pad_c1 = int(qkv_c1.shape[2])
        q1_sl = qkv_c1[0, :, :s_run, :, :] if s_run < s_pad_c1 else qkv_c1[0]
        k1_sl = qkv_c1[1, :, :s_run, :, :] if s_run < s_pad_c1 else qkv_c1[1]
        v1_sl = qkv_c1[2, :, :s_run, :, :] if s_run < s_pad_c1 else qkv_c1[2]
        if (
            mode != "ce4"
            and batch == 1
            and world_size == 4
            and s_run > 0
            and can_use_dit_attn_direct_p2p_scatter(
                q1_sl,
                k1_sl,
                v1_sl,
                scale,
                layer_idx=layer_idx,
                head_offset=dst_head_off1,
                world_size=world_size,
            )
        ):
            r1_eff, r2_eff, r3_eff, r4_eff = _resolve_four_peer_boundaries(
                rank_offsets_host, local_rows
            )
            try:
                run_dit_attn_cute_static_p2p_scatter(
                    q1_sl,
                    k1_sl,
                    v1_sl,
                    ptrs_gpu,
                    r1_eff,
                    r2_eff,
                    r3_eff,
                    r4_eff,
                    ws.rank,
                    dst_head_off1,
                    eff_full_heads,
                    scale,
                    layer_idx=layer_idx,
                )
                used_direct_p2p_c1 = True
                _bump_r4_stat("direct_p2p_c1_paired")
            except Exception as exc:  # noqa: BLE001
                used_direct_p2p_c1 = False
                logger.warning(
                    "H3UlyssesP2POutOverlap paired direct P2P epilogue scatter failed; "
                    f"falling back to Chunk-1 + PersistentV8: {exc}"
                )
        if (
            not used_direct_p2p_c1
            and mode != "ce4"
            and batch == 1
            and world_size == 4
            and s_run > 0
            and can_use_dit_attn_runtime_direct_p2p_scatter(
                q1_sl,
                k1_sl,
                v1_sl,
                scale,
                layer_idx=layer_idx,
                head_offset=dst_head_off1,
                world_size=world_size,
            )
        ):
            r1_eff, r2_eff, r3_eff, r4_eff = _resolve_four_peer_boundaries(
                rank_offsets_host, local_rows
            )
            covered_rows = ((s_run + 511) // 512) * 512
            if r4_eff <= covered_rows:
                try:
                    run_dit_attn_cute_runtime_p2p_scatter(
                        q1_sl,
                        k1_sl,
                        v1_sl,
                        ptrs_gpu,
                        r1_eff,
                        r2_eff,
                        r3_eff,
                        r4_eff,
                        ws.rank,
                        dst_head_off1,
                        eff_full_heads,
                        scale,
                        layer_idx=layer_idx,
                        head_offset=dst_head_off1,
                    )
                    used_direct_p2p_c1 = True
                    _bump_r4_stat("runtime_direct_p2p_c1_paired")
                except Exception as exc:  # noqa: BLE001
                    used_direct_p2p_c1 = False
                    logger.warning(
                        "H3UlyssesP2POutOverlap paired runtime direct P2P epilogue scatter failed; "
                        f"falling back to Chunk-1 + PersistentV8: {exc}"
                    )
        if not used_direct_p2p_c1:
            out1 = _run_flashinfer_chunk(
                qkv_c1,
                s_run,
                scale,
                layer_idx=layer_idx,
                head_offset=dst_head_off1,
            )

    # 4. Stream-7 SM100 local copy for Chunk 0 ONLY when skip_self_ce=True (v8_stream7 fallback).
    if used_ce_c0 and skip_self_ce:
        if out0_excl is not None:
            _launch_local_copy_v8_or_fallback(
                out0_excl,
                dst_local,
                local_tok_start,
                int(own_head_offset),
                zero_all_pad_heads=False,
            )
        if out0_sh is not None:
            valid_local_rows = max(0, min(local_rows, s_run - local_tok_start))
            ov0 = max(qr0, local_tok_start)
            ov1 = min(qr1, local_tok_start + valid_local_rows)
            if ov1 > ov0:
                dst_local[
                    :,
                    ov0 - local_tok_start : ov1 - local_tok_start,
                    sh_head_i : sh_head_i + 1,
                    :,
                ].copy_(out0_sh[:, ov0:ov1, :, :])

    # 5. Chunk 1 P2P tail: skipped when direct P2P epilogue scatter already populated all 4 peers.
    used_ce_c1 = False
    did_inline_pad_zero = False
    if out1 is not None and not used_direct_p2p_c1:
        if mode == "ce4" and can_ce:
            ce.launch_async(
                out1,
                ptrs_host,
                ws.rank,
                local_rows,
                dst_head_off1,
                compute_stream,
                chunk_idx=1,
                rank_offsets_host=rank_offsets_host,
                skip_self=skip_self_ce,
                skip_pad_memset=skip_pad_memset_ce,
            )
            used_ce_c1 = True
            _bump_r4_stat("ce4_c1_paired")
            if skip_self_ce:
                _launch_local_copy_v8_or_fallback(
                    out1,
                    dst_local,
                    local_tok_start,
                    dst_head_off1,
                    zero_all_pad_heads=True,
                )
                did_inline_pad_zero = True
        else:
            _launch_tail_v8_or_fallback(
                out1,
                ws,
                slot_out,
                ptrs_gpu,
                ptrs_host,
                local_rows,
                dst_head_off1,
                eff_full_heads,
                compute_stream,
                rank_offsets=rank_offsets_dev,
                rank_offsets_host=rank_offsets_host,
                max_rows=eff_max_rows,
            )
            _bump_r4_stat("tail_v8_c1_paired")

    # 6. Join all async CE streams onto compute_stream before Barrier 2.
    if used_ce_c0:
        ce.join_stream(compute_stream, chunk_idx=0, skip_self=skip_self_ce)
    if used_ce_c1:
        ce.join_stream(compute_stream, chunk_idx=1, skip_self=skip_self_ce)

    if layer_idx >= 0:
        record_phase_b_end(group_name, layer_idx)
    ws.handle.barrier(channel=2 + slot_out, timeout_ms=_DEFAULT_TIMEOUT_MS)
    if layer_idx >= 0:
        record_phase_a_start(group_name, layer_idx)

    # 7. Race-free post-Barrier-2 trailing pad zeroing on tail rank.
    if (
        skip_pad_memset_ce
        and (used_ce_c0 or used_ce_c1 or used_direct_p2p_c1)
        and not did_inline_pad_zero
    ):
        valid_local_rows = max(0, min(local_rows, s_run - local_tok_start))
        if valid_local_rows < local_rows:
            dst_local[:, valid_local_rows:local_rows, :, :].zero_()

    return dst_local


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_fmha_p2p_out_overlap_frac_slot_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_ulysses_fmha_p2p_out_overlap_frac_slot(
    qkv_token: torch.Tensor,
    hidden_states: torch.Tensor,
    group_name: str,
    world_size: int,
    scale: float,
    layer_idx: int = -1,
    full_heads: int = 0,
    valid_seq_len: int = -1,
) -> torch.Tensor:
    """Explicit Fractional-Q FMHA + overlapped 3-peer remote CE DMA + SM100 v8 scatter custom op."""
    del qkv_token
    entry = pop_pending_split_qkv_slot(group_name)
    if entry is None:
        raise RuntimeError(
            f"Missing pending frac-QKV P2P slot for group={group_name!r}; "
            "qkv_qk_rope_p2p_frac_slot_cute must run immediately before "
            "h3_ulysses_fmha_p2p_out_overlap_frac_slot."
        )
    return _run_ulysses_fmha_p2p_out_overlap_frac_entry(
        entry=entry,
        hidden_states=hidden_states,
        group_name=group_name,
        world_size=world_size,
        scale=scale,
        layer_idx=layer_idx,
        full_heads=full_heads,
        valid_seq_len=valid_seq_len,
    )


@h3_ulysses_fmha_p2p_out_overlap_frac_slot.register_fake
def _(
    qkv_token: torch.Tensor,
    hidden_states: torch.Tensor,
    group_name: str,
    world_size: int,
    scale: float,
    layer_idx: int = -1,
    full_heads: int = 0,
    valid_seq_len: int = -1,
) -> torch.Tensor:
    del qkv_token, group_name, world_size, scale, layer_idx, valid_seq_len
    batch, local_rows = hidden_states.shape[:2]
    eff_full_heads = full_heads if full_heads > 0 else OVERLAP_H_FULL
    return hidden_states.new_empty((batch, local_rows, eff_full_heads, OVERLAP_HEAD_DIM))


# =============================================================================
# 5. Generic Backend-Agnostic Paired Custom Ops (FA4 / CUTEDSL NHD Backends)
# =============================================================================


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_p2p_out_overlap_begin_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_ulysses_p2p_out_overlap_begin(
    out0: torch.Tensor,
    group_name: str,
    local_rows: int,
    world_size: int,
    h_full: int,
    dst_head_offset: int,
    rank_offsets: Optional[torch.Tensor] = None,
    max_rows: int = 0,
    r0: int = 0,
    r1: int = 0,
    r2: int = 0,
    r3: int = 0,
    r4: int = 0,
) -> torch.Tensor:
    """Begin async 4-peer CE DMA scatter of Chunk 0 while Chunk 1 attention runs.

    ``dst_head_offset`` is the absolute destination head index in ``[0, h_full)`` when ``>= 0``
    (or ``-1`` to default to ``ws.rank * (h_full // world_size)``).
    """
    batch, s_in, _, head_dim = out0.shape
    if batch == 0 or local_rows == 0:
        _PENDING_OVERLAP[group_name] = ("empty",)
        return out0.new_empty((1,), dtype=torch.uint8)

    rank_offsets_i32, rank_offsets_host, eff_max_rows = _resolve_rank_offsets_state(
        device=out0.device,
        world_size=world_size,
        local_rows=local_rows,
        rank_offsets=rank_offsets,
        max_rows=max_rows,
        r0=r0,
        r1=r1,
        r2=r2,
        r3=r3,
        r4=r4,
    )

    req_out_bytes = batch * max(int(local_rows), eff_max_rows) * h_full * head_dim * 2
    req_qkv_bytes = max(
        req_out_bytes * 3,
        3
        * batch
        * (h_full // world_size + 3)
        * max(s_in, eff_max_rows * world_size)
        * head_dim
        * 2,
    )
    ws = _get_workspace(
        group_name, out0.device, req_qkv_bytes=req_qkv_bytes, req_out_bytes=req_out_bytes
    )
    if ws is None or ws.world_size != world_size or req_out_bytes > ws.out_slot_bytes:
        _PENDING_OVERLAP[group_name] = (
            "fallback_nccl",
            out0,
            dst_head_offset,
            rank_offsets_i32,
        )
        return out0.new_empty((1,), dtype=torch.uint8)

    eff_dst_head_off = (
        int(dst_head_offset) if dst_head_offset >= 0 else (ws.rank * (h_full // world_size))
    )
    compute_stream = torch.cuda.current_stream(out0.device)
    slot, ptrs_gpu, elem_offset = ws.next_out_slot()
    ptrs_host = ws.out_peer_ptrs_host[slot]
    ce = _get_ce_scatter(out0.device, world_size=world_size, h_full=h_full)
    can_ce = ce.available and (rank_offsets_i32 is None or rank_offsets_host is not None)
    if can_ce:
        ce.launch_async(
            out0,
            ptrs_host,
            ws.rank,
            local_rows,
            eff_dst_head_off,
            compute_stream,
            chunk_idx=0,
            rank_offsets_host=rank_offsets_host,
        )
        _PENDING_OVERLAP[group_name] = (
            "ce4",
            slot,
            elem_offset,
            ptrs_gpu,
            ptrs_host,
            ce,
            eff_dst_head_off,
            rank_offsets_i32,
            rank_offsets_host,
            eff_max_rows,
        )
    else:
        _launch_tail_v8_or_fallback(
            out0,
            ws,
            slot,
            ptrs_gpu,
            ptrs_host,
            local_rows,
            eff_dst_head_off,
            h_full,
            compute_stream,
            rank_offsets=rank_offsets_i32,
            rank_offsets_host=rank_offsets_host,
            max_rows=eff_max_rows,
        )
        _PENDING_OVERLAP[group_name] = (
            "sync",
            slot,
            elem_offset,
            ptrs_gpu,
            ptrs_host,
            ce,
            eff_dst_head_off,
            rank_offsets_i32,
            rank_offsets_host,
            eff_max_rows,
        )
    return out0.new_empty((1,), dtype=torch.uint8)


@h3_ulysses_p2p_out_overlap_begin.register_fake
def _(
    out0: torch.Tensor,
    group_name: str,
    local_rows: int,
    world_size: int,
    h_full: int,
    dst_head_offset: int,
    rank_offsets: Optional[torch.Tensor] = None,
    max_rows: int = 0,
    r0: int = 0,
    r1: int = 0,
    r2: int = 0,
    r3: int = 0,
    r4: int = 0,
) -> torch.Tensor:
    del group_name, local_rows, world_size, h_full, dst_head_offset
    del rank_offsets, max_rows, r0, r1, r2, r3, r4
    return out0.new_empty((1,), dtype=torch.uint8)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_p2p_out_overlap_finish_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_ulysses_p2p_out_overlap_finish(
    out1: torch.Tensor,
    token: torch.Tensor,
    group_name: str,
    local_rows: int,
    world_size: int,
    h_full: int,
    chunk1_rel_offset: int,
    mode: str,
) -> torch.Tensor:
    """Scatter Chunk 1 tail, join Chunk 0 CE DMA streams, execute barrier, and return receive view.

    ``chunk1_rel_offset`` is Chunk 1's head offset relative to Chunk 0's start (i.e., ``h0``).
    """
    del token  # Explicit FX/Inductor data dependency edge from begin -> finish.
    batch, _, _, head_dim = out1.shape
    pending = _PENDING_OVERLAP.pop(group_name, None)
    if pending is None:
        raise RuntimeError(
            f"h3_ulysses_p2p_out_overlap_finish called without matching begin for {group_name!r}."
        )
    tag = pending[0]
    if tag == "empty" or batch == 0 or local_rows == 0:
        return out1.new_empty((batch, local_rows, h_full, head_dim))
    if tag == "fallback_nccl":
        _, out0, head_offset0, rank_offsets_i32 = pending
        out_full = torch.cat((out0, out1), dim=2)
        return _fallback_out(
            out_full,
            group_name,
            False,
            local_rows,
            world_size,
            head_offset=head_offset0,
            full_heads=h_full,
            rank_offsets=rank_offsets_i32,
        )

    (
        _,
        slot,
        elem_offset,
        ptrs_gpu,
        ptrs_host,
        ce,
        eff_dst_head_off0,
        rank_offsets_i32,
        rank_offsets_host,
        eff_max_rows,
    ) = pending
    ws = _get_workspace(group_name, out1.device)
    assert ws is not None
    compute_stream = torch.cuda.current_stream(out1.device)
    dst_head_off1 = eff_dst_head_off0 + int(chunk1_rel_offset)
    can_ce = ce.available and (rank_offsets_i32 is None or rank_offsets_host is not None)

    used_ce_c1 = False
    if mode == "ce4" and can_ce:
        ce.launch_async(
            out1,
            ptrs_host,
            ws.rank,
            local_rows,
            dst_head_off1,
            compute_stream,
            chunk_idx=1,
            rank_offsets_host=rank_offsets_host,
        )
        used_ce_c1 = True
    else:
        _launch_tail_v8_or_fallback(
            out1,
            ws,
            slot,
            ptrs_gpu,
            ptrs_host,
            local_rows,
            dst_head_off1,
            h_full,
            compute_stream,
            rank_offsets=rank_offsets_i32,
            rank_offsets_host=rank_offsets_host,
            max_rows=eff_max_rows,
        )

    if tag == "ce4":
        ce.join_stream(compute_stream, chunk_idx=0)
    if used_ce_c1:
        ce.join_stream(compute_stream, chunk_idx=1)

    ws.handle.barrier(channel=2 + slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    n_elems = batch * local_rows * h_full * head_dim
    return ws.out_local_bf16[elem_offset : elem_offset + n_elems].view(
        batch, local_rows, h_full, head_dim
    )


@h3_ulysses_p2p_out_overlap_finish.register_fake
def _(
    out1: torch.Tensor,
    token: torch.Tensor,
    group_name: str,
    local_rows: int,
    world_size: int,
    h_full: int,
    chunk1_rel_offset: int,
    mode: str,
) -> torch.Tensor:
    del token, group_name, world_size, chunk1_rel_offset, mode
    batch, _, _, head_dim = out1.shape
    return out1.new_empty((batch, local_rows, h_full, head_dim))


try:  # Enforce strict Inductor ordering for paired custom ops on PyTorch 2.6+.
    from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

    _register_effectful_op(
        torch.ops.trtllm.minimax_h3_v2_ulysses_p2p_out_overlap_begin_u4.default,
        _EffectType.ORDERED,
    )
    _register_effectful_op(
        torch.ops.trtllm.minimax_h3_v2_ulysses_p2p_out_overlap_finish_u4.default,
        _EffectType.ORDERED,
    )
    _register_effectful_op(
        torch.ops.trtllm.minimax_h3_v2_ulysses_fmha_p2p_out_overlap_slot_u4.default,
        _EffectType.ORDERED,
    )
    _register_effectful_op(
        torch.ops.trtllm.minimax_h3_v2_ulysses_fmha_p2p_out_overlap_frac_slot_u4.default,
        _EffectType.ORDERED,
    )
except Exception:  # noqa: BLE001
    pass
