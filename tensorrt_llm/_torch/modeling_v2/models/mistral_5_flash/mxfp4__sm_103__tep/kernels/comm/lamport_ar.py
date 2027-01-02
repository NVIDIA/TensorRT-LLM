# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted in part from FlashInfer (Apache-2.0): dense_bf16_gemm_sm100_splitk.py
"""SM103 TEP MNNVL Lamport AllReduce helpers and Push-GEMM for Mistral 5 Flash (SM103).

Self-contained implementation for ``mxfp4__sm_103__tep`` with zero cross-family imports:

1. **Shared MNNVL Lamport Workspace (:class:`Ml5LamportWorkspace`)**:
   Wraps the engine's shared MNNVL workspace returned by
   ``tensorrt_llm._torch.distributed.ops.get_or_scale_allreduce_mnnvl_workspace(mapping,
   torch.bfloat16, buffer_size_bytes=...)`` using the exact 3-buffer rotation state
   (``uint32[9]`` flags: ``[cur, dirty, bytes_per_buffer, dirty_stages, c0, c1, c2, c3,
   arrivals]``) and ``0x80000000`` sentinel protocol so fused push/finish kernels and
   standard ``MNNVLAllReduce`` calls alternate safely on one workspace.
2. **Low-M Push GEMM (:class:`Ml5Bf16ArPushGemm`)**:
   CuTe-DSL swap-AB ``tcgen05`` split-K BF16 GEMM (``1 <= T <= 96``) tuned for Mistral
   Large 5 TEP2/TEP4/TEP8 row-parallel boundaries (``N = 5632``, ``K in {320, 640, 896, 1024,
   1088, 1280, 1792, 2048, 2176, 2816, 3584, 4096, 4352, 5632, 11264}``) with:
   - ``-0.0 -> +0.0`` BF16 sanitization (``sanitize_bf16x2``) required by the Lamport
     ``0x80000000`` sentinel protocol;
   - one-shot multicast (``multimem.st.relaxed.sys.global.v4.f32``) and two-shot unicast
     (``st.global.v4.b32`` to owner ``tok % world``) transport;
   - optional ``col_offset`` and ``row_stride`` (e.g. ``col_offset=0, row_stride=7168``)
     so mixer projections push columns ``[0..5632)`` directly into a 7168-wide shortcut-MoE
     Lamport row while :class:`Ml5LamportTailPushKernel` / MoE finalize pushes columns
     ``[5632..7168)`` into the same row;
   - strict PDL ``griddepcontrol`` ordering: epilogue reads rotation state AFTER its own
     ``griddepcontrol.wait``; token-producer warp fires ``griddepcontrol.launch_dependents``
     right after its ``griddepcontrol.wait`` so consumer CTAs become resident and start
     polling immediately.
3. **7168-Wide MoE-Finalize Tail Push (:class:`Ml5LamportTailPushKernel` &
   :func:`run_lamport_tail_push`)**:
   Prepared Lamport-push hook for columns ``[5632..7168)`` of the 7168-wide shortcut-MoE row
   with explicit dual-producer PDL ordering (Producer 1 ``Ml5Bf16ArPushGemm(use_pdl=False)`` ->
   Producer 2 ``run_lamport_tail_push(use_pdl=True)`` -> Consumer
   ``ml5_lamport_wide_res_finish(wide_7168=True, use_pdl=True)``).
4. **Standalone Finish (:class:`Ml5LamportFinishKernel`) & Fallback Wrapper (:func:`ml5_lamport_push_mm`)**:
   Provides standalone Lamport finish + clean env-gated wrapper
   ``sm103_tep_lamport`` (default ``1``) falling back safely to
   ``cublas_mm`` + ``MNNVLAllReduce`` / ``allreduce`` when ``T > 96``, non-MNNVL, CPU, or
   disabled.

CuTe-DSL 4.8.0 compliance: NO ``@cute.struct`` is declared inside plain ``__init__`` under
``from __future__ import annotations`` (this module uses no ``@cute.struct`` at all; all
SMEM allocations use explicit ``cute_ext.allocate``).
"""

import dataclasses
import functools
import os
from typing import Any, Callable, Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm

try:
    import cuda.bindings.driver as _cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as _cutlass_utils
    import cutlass.utils.blackwell_helpers as _sm100_utils
    from cutlass import Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cute import experimental as cute_ext
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.cute.runtime import from_dlpack
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass.experimental import primitives as _prims

    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    _cuda = None
    cutlass = None
    cute = None
    _cutlass_utils = None
    _sm100_utils = None
    Float32 = None
    Int32 = None
    Int64 = None
    llvm = None
    cute_ext = None
    cpasync = None
    tcgen05 = None
    from_dlpack = None
    T = None
    _prims = None

    def dsl_user_op(fn):  # type: ignore[misc]
        return fn

    _HAS_CUTEDSL = False


# ---------------------------------------------------------------------------
# Constants & environment toggles
# ---------------------------------------------------------------------------

#: Mistral 5 Flash model geometry constants.
ML5_HIDDEN_SIZE = 5632
ML5_LATENT_SIZE = 1536
ML5_PACKED_WIDTH = ML5_HIDDEN_SIZE + ML5_LATENT_SIZE  # 7168

#: Largest decode / verify token count served by the fused Lamport Push-GEMM path.
MAX_M = 96

#: Number of Lamport buffers in the shared MNNVL workspace rotation ring.
NUM_BUFFERS = 3

#: Word index of the CTA arrival counter in the workspace's ``uint32[9]`` flags tensor:
#: ``[cur, dirty, bytes_per_buffer, dirty_stages, clear0, clear1, clear2, clear3, arrivals]``.
FLAG_ARRIVALS = 8

#: Sentinel 32-bit pattern used by MNNVL Lamport buffers (two BF16 values: ``(+0.0, -0.0)``).
LAMPORT_SENTINEL_U32 = 0x80000000

#: Threads per CTA in the standalone Lamport finish kernel (1 thread = 1 16-byte vector = 8 BF16).
FINISH_THREADS = 128

#: Default one-shot threshold matching ``tensorrt_llm._torch.distributed.ops`` (1 MiB).
DEFAULT_ONE_SHOT_MAX_BYTES = int(
    os.environ.get("TLLM_MNNVL_ONESHOT_THRESHOLD_BYTES", 64 * 1024 * 8 * 2)
)

#: Forced one-shot row cap by world size for fused push+finish chains (avoids the extra
#: NVLink hop of two-shot at very small decode batches while matching two-shot bit semantics).
FUSED_ONE_SHOT_MAX_ROWS: dict[int, int] = {2: 32, 4: 32, 8: 15, 16: 8}

#: Split-K GEMM tile & SMEM layout constants (SM100 / SM103 Blackwell).
_SMEM_CAPACITY_BYTES = (
    int(_cutlass_utils.get_smem_capacity_in_bytes("sm_100")) if _HAS_CUTEDSL else 227 * 1024
)
_CTA_K = 128
_FP32_BYTES = 4
_MAILBOX_ALIGN_BYTES = 128
_MBARRIER_BYTES = 8
_TMEM_POINTER_BYTES = 4
_TRANSPOSE_ALIGN_BYTES = 128
_AB_ELEMENT_BYTES = 2
_AB_BUFFER_ALIGN_BYTES = 1024
_MAX_AB_STAGES = 12
_EVICT_FIRST = 0x12F0000000000000
_CARVEOUT_132K_MIN_BYTES = 100 * 1024
_CARVEOUT_132K_PAD_BYTES = 120 * 1024
OWNER_RANK = 0
_EPILOG_BARRIER_ID = 3
_MBAR_WAIT_LABEL_ID = [0]

#: Maximum supported ``bytes_per_buffer`` (signed ``Int32`` stage offset arithmetic limit: 2 GiB).
_MAX_BYTES_PER_BUFFER = (1 << 31) - 1

#: Cached ``Ml5LamportWorkspace`` views keyed by
#: ``(id(workspace), uc_ptr, flags_ptr, buf_bytes, world, rank)``. Each entry stores a strong
#: reference to the underlying ``workspace`` dict (and its ``McastGPUBuffer`` handle) so CUDA VMM
#: cannot free and recycle the VA range behind a live cached view.
_WORKSPACE_VIEWS: dict[
    tuple[int, int, int, int, int, int], tuple["Ml5LamportWorkspace", dict[str, Any]]
] = {}

#: Per-device dummy ``(2, 16)`` contiguous BF16 buffers (64 bytes, 32B-aligned) passed to
#: ``_launch_push_gemm`` as the unused ``out`` argument in push mode (zero per-call GPU alloc;
#: using 2 rows avoids any size-1 broadcast-stride ambiguity in CuTe-DSL ``mark_compact_shape_dynamic``).
_DUMMY_TILING_BUFFERS: dict[tuple[int, torch.dtype], torch.Tensor] = {}


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def lamport_fused_enabled() -> bool:
    """Return True (MNNVL Lamport Push-GEMM + Wide-Res Finish is enabled on SM103 TEP)."""
    return True


def push_gemm_splitk_enabled() -> bool:
    """Return True (Split-K Lamport Push-GEMM is enabled on SM103 TEP)."""
    return True


def tep_arpush_uneven_splitk_enabled() -> bool:
    """Return True (uneven Split-K Lamport Push-GEMM is enabled on SM103 TEP)."""
    return True


def arpush_splitk_k_slice(total_k_tiles: int, split_k: int, split_rank: int) -> tuple[int, int]:
    """Deterministic front-heavy ``(k_tile_start, k_tile_count)`` slice for ``Ml5Bf16ArPushGemm``.

    Matches the device-side partition in :meth:`Ml5Bf16ArPushGemm.kernel`:
      - ``base = total_k_tiles // split_k``
      - ``rem = total_k_tiles - base * split_k``
      - Ranks ``[0, rem)`` receive ``base + 1`` K-tiles; ranks ``[rem, split_k)`` receive ``base``.
    """
    if total_k_tiles < 1 or split_k < 1 or not (0 <= split_rank < split_k):
        raise ValueError(
            f"Invalid split-K slice args: total_k_tiles={total_k_tiles}, "
            f"split_k={split_k}, split_rank={split_rank}"
        )
    base = total_k_tiles // split_k
    rem = total_k_tiles - base * split_k
    k_start = split_rank * base + min(split_rank, rem)
    k_count = base + (1 if split_rank < rem else 0)
    return k_start, k_count


def lamport_finish_opt_enabled() -> bool:
    """Return True (optimized Lamport Wide-Res Finish is enabled on SM103 TEP)."""
    return True


def tep_decode_fusions_enabled() -> bool:
    """Return True (TEP decode elementwise fusions are enabled on SM103)."""
    return True


def fused_one_shot_max_rows(world: int) -> int:
    """Largest row count that uses forced one-shot transport in fused push+finish chains."""
    return FUSED_ONE_SHOT_MAX_ROWS.get(int(world), 0)


def _default_pdl() -> bool:
    try:
        from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

        return bool(get_env_enable_pdl())
    except Exception:
        return True


def _engine_one_shot_threshold_bytes() -> int:
    try:
        from tensorrt_llm._torch.distributed import ops as _dist_ops

        return int(
            getattr(_dist_ops, "_MNNVL_ONE_SHOT_THRESHOLD_BYTES", DEFAULT_ONE_SHOT_MAX_BYTES)
        )
    except Exception:
        return DEFAULT_ONE_SHOT_MAX_BYTES


# ---------------------------------------------------------------------------
# Pure-Python / CPU reference math & workspace sizing helpers
# ---------------------------------------------------------------------------


def one_shot_for(
    num_tokens: int,
    width: int,
    world: int,
    threshold_bytes: Optional[int] = None,
) -> bool:
    """Return ``True`` when the MNNVL transport selects one-shot multicast for ``(num_tokens, width)``.

    Mirrors ``kOneShotSizeThreshold`` in ``cpp/tensorrt_llm/thop/allreduceOp.cpp``:
    ``num_tokens * width * world * 2 <= threshold_bytes``.
    """
    thresh = _engine_one_shot_threshold_bytes() if threshold_bytes is None else int(threshold_bytes)
    return int(num_tokens) * int(width) * int(world) * 2 <= thresh


def required_bytes(num_tokens: int, width: int, world: int, one_shot: bool) -> int:
    """Return bytes required in ONE of the 3 Lamport buffers (matching ``MNNVLAllReduce``).

    - One-shot: 1 stage holding ``num_tokens * world`` BF16 rows of ``width`` elements.
    - Two-shot: 2 equal stages (scatter + broadcast), each sized for
      ``ceil(num_tokens / world) * world`` BF16 rows of ``width`` elements.
    """
    if num_tokens < 0 or width < 0 or world < 1:
        raise ValueError(
            f"Invalid Lamport shape: num_tokens={num_tokens}, width={width}, world={world}"
        )
    row_bytes = int(width) * 2
    if one_shot:
        return int(num_tokens) * int(world) * row_bytes
    return 2 * _ceil_div(int(num_tokens), int(world)) * int(world) * row_bytes


def reduce_chunk(world: int, cpp_one_shot: bool) -> int:
    """Ranks per FP32 partial sum matching the engine C++ MNNVL reduction order.

    - C++ one-shot: single chunk for ``world <= 8``, chunks of 8 ranks above 8.
    - C++ two-shot: chunks of up to 16 ranks.
    """
    w = int(world)
    return (w if w <= 8 else 8) if cpp_one_shot else min(w, 16)


def lamport_next_flags(
    cur: int,
    bytes_per_buffer: int,
    num_tokens: int,
    width: int,
    world: int,
    one_shot: bool,
    extra_rows: int = 0,
) -> tuple[int, int, int, int, int, int, int, int, int]:
    """Pure-Python reference for the 9-word ``uint32`` state transition written by ``arrive_rotate``.

    Returns ``(next_cur, next_dirty, bytes_per_buffer, next_dirty_stages, c0, c1, c2, c3, 0)``.
    Matches ``LamportFlags::waitAndUpdate`` in ``cpp/tensorrt_llm/common/lamportUtils.cuh``.
    """
    row_bytes = int(width) * 2
    next_cur = (int(cur) + 1) % NUM_BUFFERS
    next_dirty = int(cur)
    if one_shot:
        return (
            next_cur,
            next_dirty,
            int(bytes_per_buffer),
            1,
            int(num_tokens) * (int(world) + int(extra_rows)) * row_bytes,
            0,
            0,
            0,
            0,
        )
    return (
        next_cur,
        next_dirty,
        int(bytes_per_buffer),
        2,
        _ceil_div(int(num_tokens), int(world)) * int(world) * row_bytes,
        int(num_tokens) * row_bytes,
        0,
        0,
        0,
    )


def lamport_stage_offset_bytes(
    index: int,
    stage: int,
    num_stages: int,
    bytes_per_buffer: int,
) -> int:
    """Byte offset of ``(index, stage)`` matching ``LamportBufferLayout::getStagePtr``."""
    stage_bytes = int(bytes_per_buffer) // int(num_stages)
    return (int(index) * int(num_stages) + int(stage)) * stage_bytes


def lamport_push_slot_offset_bytes(
    cur: int,
    bytes_per_buffer: int,
    tok: int,
    rank: int,
    col: int,
    world: int,
    row_stride: int,
    one_shot: bool,
) -> tuple[int, int]:
    """Pure-Python reference for ``(target_rank_or_neg1_mc, byte_offset)`` of a push store.

    Returns ``(-1, offset)`` for one-shot multicast (relative to ``mc_base``) and
    ``(tok % world, offset)`` for two-shot unicast (relative to ``peer_ptrs[tok % world]``).
    Supports non-zero ``col`` and arbitrary ``row_stride`` (e.g. ``row_stride = 7168`` with
    ``col in [0, 5632)`` for mixer partial and ``col in [5632, 7168)`` for MoE routed partial).
    """
    row_bytes = int(row_stride) * 2
    if one_shot:
        base_off = lamport_stage_offset_bytes(cur, 0, 1, bytes_per_buffer)
        return -1, base_off + (int(tok) * int(world) + int(rank)) * row_bytes + int(col) * 2
    owner = int(tok) % int(world)
    base_off = lamport_stage_offset_bytes(cur, 0, 2, bytes_per_buffer)
    return owner, base_off + ((int(tok) // int(world)) * int(world) + int(rank)) * row_bytes + int(
        col
    ) * 2


def sanitize_bf16_u16_scalar(bits: int) -> int:
    """Replace BF16 ``-0.0`` (``0x8000``) with ``+0.0`` (``0x0000``); leave all other bits intact."""
    u16 = int(bits) & 0xFFFF
    return 0x0000 if u16 == 0x8000 else u16


def sanitize_bf16_u32_word(word: int) -> int:
    """Replace each ``-0.0`` BF16 half inside a packed 32-bit ``bf16x2`` word with ``+0.0``."""
    lo = int(word) & 0xFFFF
    hi = int(word) & 0xFFFF0000
    if lo == 0x8000:
        lo = 0
    if hi == 0x80000000:
        hi = 0
    return (lo | hi) & 0xFFFFFFFF


def sanitize_bf16_tensor_cpu(x: torch.Tensor) -> torch.Tensor:
    """Return a BF16 tensor identical to ``x`` except every ``-0.0`` lane is replaced by ``+0.0``.

    Guarantees no aligned 32-bit pair of BF16 lanes can ever equal the ``0x80000000`` Lamport
    sentinel word (which corresponds to ``lo = +0.0, hi = -0.0``).
    """
    if x.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 tensor, got {x.dtype}")
    raw = x.contiguous().view(torch.int16).clone()
    raw[raw == -32768] = 0
    return raw.view(torch.bfloat16)


def lamport_reduce_slots_ref(
    rank_partials: list[torch.Tensor],
    *,
    cpp_one_shot: bool = True,
) -> torch.Tensor:
    """Exact FP32 chunked rank-order reduction matching ``poll_reduce_v4`` / C++ MNNVL kernels."""
    world = len(rank_partials)
    if world == 0:
        raise ValueError("rank_partials must be non-empty")
    chunk = reduce_chunk(world, cpp_one_shot)
    acc = torch.zeros_like(rank_partials[0], dtype=torch.float32)
    for c0 in range(0, world, chunk):
        part = torch.zeros_like(acc)
        for r in range(c0, min(c0 + chunk, world)):
            part = part + sanitize_bf16_tensor_cpu(rank_partials[r]).float()
        acc = acc + part
    return acc


def two_shot_token_order(m: int, rank: int, world: int) -> list[int]:
    """Pure-Python reference for :func:`two_shot_token` (owned tokens first, then remote tokens)."""
    n_own = (m + (world - 1) - rank) // world
    order: list[int] = []
    for v in range(m):
        if v < n_own:
            t = rank + v * world
        else:
            j = v - n_own
            q = j // (world - 1)
            rem = j - q * (world - 1)
            t = q * world + rem
            if rem >= rank:
                t += 1
        order.append(t)
    return order


# ---------------------------------------------------------------------------
# Host-side Lamport workspace handle
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Ml5LamportWorkspace:
    """Device addresses of the shared engine MNNVL Lamport workspace.

    Obtained via :func:`get_ml5_lamport_workspace` from
    ``_dist_ops.get_or_scale_allreduce_mnnvl_workspace(mapping, torch.bfloat16,
    buffer_size_bytes=...)``, sharing the exact 3-buffer rotation flags with
    ``MNNVLAllReduce`` so fused and standard MNNVL all-reduce calls alternate safely.
    """

    world: int
    rank: int
    uc_local: int
    mc_base: int
    peer_ptrs: torch.Tensor
    flags: torch.Tensor
    bytes_per_buffer: int
    _workspace_handle: Any = dataclasses.field(default=None, repr=False, compare=False)

    @staticmethod
    def from_mnnvl(workspace: dict[str, Any], world: int, rank: int) -> "Ml5LamportWorkspace":
        handle = workspace["handle"]
        peers = [handle.get_uc_buffer(r, (1,), torch.uint8, 0).data_ptr() for r in range(world)]
        local = workspace["uc_buffer"].data_ptr()
        if peers[rank] != local:
            raise RuntimeError(
                "MNNVL workspace: rank's unicast mapping does not match local buffer"
            )
        return Ml5LamportWorkspace(
            world=int(world),
            rank=int(rank),
            uc_local=int(local),
            mc_base=int(handle.get_mc_buffer((1,), torch.uint8, 0).data_ptr()),
            peer_ptrs=torch.tensor(peers, dtype=torch.int64, device=workspace["uc_buffer"].device),
            flags=workspace["buffer_flags"],
            bytes_per_buffer=int(workspace["buffer_size_bytes"]),
            _workspace_handle=handle,
        )


def max_prescale_bytes(
    world: int,
    *,
    max_rows: int = MAX_M,
    max_width: int = ML5_PACKED_WIDTH,
    threshold_bytes: Optional[int] = None,
) -> int:
    """Largest per-buffer byte count needed across ``T in [1, max_rows]`` for fused Lamport chains.

    Accounts for both standard two-shot rows up to ``max_rows`` AND forced one-shot rows up to
    ``fused_one_shot_max_rows(world)`` (which intentionally exceed the 1 MiB C++ one-shot
    threshold; e.g., at ``T=32, W=4, width=7168`` forced one-shot needs ``1.75 MiB`` =
    ``1,835,008 B`` vs ``1 MiB`` C++ threshold, and at ``T=32, W=8, width=7168`` or
    ``T=64, W=4, width=7168`` one-shot would need ``3.5 MiB``, while two-shot at ``T=96``
    needs ``2.625 MiB`` = ``2,752,512 B``). Call :func:`prescale_ml5_lamport_workspace`
    outside CUDA-graph capture so ``MNNVLAllReduce`` never attempts mid-capture workspace growth.
    """
    if world < 1 or max_rows < 1 or max_width < 0:
        raise ValueError(
            f"Invalid prescale parameters: world={world}, max_rows={max_rows}, max_width={max_width}"
        )
    thresh = _engine_one_shot_threshold_bytes() if threshold_bytes is None else int(threshold_bytes)
    fused_cap = fused_one_shot_max_rows(world)
    best = 0
    for rows in range(1, int(max_rows) + 1):
        cpp_os = one_shot_for(rows, max_width, world, thresh)
        fused_os = cpp_os or rows <= fused_cap
        need = max(
            required_bytes(rows, max_width, world, cpp_os),
            required_bytes(rows, max_width, world, fused_os),
        )
        if need > best:
            best = need
    return best


def _get_dummy_tiling_buffer(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return a cached 32B-aligned ``(2, 16)`` contiguous buffer for unused push-mode ``out``."""
    dev_idx = 0 if device.index is None else int(device.index)
    key = (dev_idx, dtype)
    buf = _DUMMY_TILING_BUFFERS.get(key)
    if buf is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            # Avoid persisting a capture-pool allocation in the module-global cache.
            return torch.empty((2, 16), dtype=dtype, device=device)
        buf = torch.empty((2, 16), dtype=dtype, device=device)
        _DUMMY_TILING_BUFFERS[key] = buf
    return buf


def _get_or_cache_workspace_view(
    workspace: dict[str, Any], world: int, rank: int
) -> Ml5LamportWorkspace:
    uc_ptr = int(workspace["uc_buffer"].data_ptr())
    flags_ptr = int(workspace["buffer_flags"].data_ptr())
    buf_bytes = int(workspace["buffer_size_bytes"])
    key = (id(workspace), uc_ptr, flags_ptr, buf_bytes, world, rank)
    cached = _WORKSPACE_VIEWS.get(key)
    if cached is not None:
        view, held_workspace = cached
        if held_workspace is workspace:
            return view
    view = Ml5LamportWorkspace.from_mnnvl(workspace, world, rank)
    _WORKSPACE_VIEWS[key] = (view, workspace)
    return view


def prescale_ml5_lamport_workspace(
    mapping: Any,
    *,
    max_rows: int = MAX_M,
    max_width: int = ML5_PACKED_WIDTH,
    dtype: torch.dtype = torch.bfloat16,
) -> Ml5LamportWorkspace:
    """Pre-scale and eagerly cache the shared MNNVL Lamport workspace outside CUDA-graph capture.

    Must be invoked outside CUDA-graph capture (e.g., during decoder ``post_load_weights`` /
    warmup) so that:
      1. ``MNNVLAllReduce`` allocates at least :func:`max_prescale_bytes` per Lamport buffer
         (covering forced one-shot above the 1 MiB C++ threshold as well as two-shot up to
         ``max_rows x max_width``); and
      2. ``Ml5LamportWorkspace`` (including its ``peer_ptrs`` device tensor) and the cached dummy
         tiling buffer are materialized before graph capture begins.
    """
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "prescale_ml5_lamport_workspace must be called outside CUDA-graph capture"
        )
    from tensorrt_llm._torch.distributed import ops as _dist_ops

    world = int(mapping.tp_size)
    rank = int(mapping.tp_rank)
    need = max_prescale_bytes(world, max_rows=max_rows, max_width=max_width)
    workspace = _dist_ops.get_or_scale_allreduce_mnnvl_workspace(
        mapping, dtype, buffer_size_bytes=need
    )
    view = _get_or_cache_workspace_view(workspace, world, rank)
    _get_dummy_tiling_buffer(view.flags.device, dtype)
    return view


def get_ml5_lamport_workspace(
    mapping: Any,
    rows: int,
    width: int,
    one_shot: bool,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> Ml5LamportWorkspace:
    """Fetch (and outside graph capture, pre-scale if needed) the shared engine MNNVL workspace."""
    from tensorrt_llm._torch.distributed import ops as _dist_ops

    world = int(mapping.tp_size)
    rank = int(mapping.tp_rank)
    need = required_bytes(rows, width, world, one_shot)
    workspace = _dist_ops.get_or_scale_allreduce_mnnvl_workspace(
        mapping, dtype, buffer_size_bytes=need
    )
    return _get_or_cache_workspace_view(workspace, world, rank)


def _check_workspace_bounds(
    ws: Ml5LamportWorkspace, num_tokens: int, row_stride: int, one_shot: bool
) -> None:
    if row_stride % 8 != 0:
        raise ValueError(f"row_stride={row_stride} must be a multiple of 8")
    if ws.bytes_per_buffer <= 0 or ws.bytes_per_buffer > _MAX_BYTES_PER_BUFFER:
        raise ValueError(
            f"Lamport bytes_per_buffer={ws.bytes_per_buffer} must satisfy "
            f"0 < bytes_per_buffer <= {_MAX_BYTES_PER_BUFFER} (signed Int32 stage offset limit)"
        )
    need = required_bytes(num_tokens, row_stride, ws.world, one_shot)
    if need > ws.bytes_per_buffer:
        raise ValueError(
            f"Lamport buffer of {ws.bytes_per_buffer} B is too small for "
            f"{num_tokens} x {row_stride} (world={ws.world}, one_shot={one_shot}, need={need} B)"
        )


# ---------------------------------------------------------------------------
# Split-K Push-GEMM tactic table for Mistral 5 Flash TEP2 / TEP4 / TEP8
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Ml5SplitKTactic:
    """Swap-AB tcgen05 split-K tactic; ``mma_m`` tiles output ``N`` and ``mma_n`` tiles tokens ``M``."""

    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int
    prefetch_last: bool = False


def _smem_bytes(tactic: Ml5SplitKTactic, ab_stages: int) -> int:
    """Mirror the device allocator's shared-memory layout for :class:`Ml5Bf16ArPushGemm`."""
    cursor = (
        _align_up(
            tactic.mma_m * _CTA_K * _AB_ELEMENT_BYTES * ab_stages,
            _AB_BUFFER_ALIGN_BYTES,
        )
        + tactic.mma_n * _CTA_K * _AB_ELEMENT_BYTES * ab_stages
    )
    cursor = _align_up(cursor, _MBARRIER_BYTES)
    cursor += 2 * ab_stages * _MBARRIER_BYTES
    cursor += 3 * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES)
    cursor += _TMEM_POINTER_BYTES
    cursor = (
        _align_up(cursor, _TRANSPOSE_ALIGN_BYTES) + tactic.mma_m * tactic.mma_n * _AB_ELEMENT_BYTES
    )
    if tactic.split_k == 1:
        return cursor
    return (
        _align_up(
            _align_up(cursor, _MAILBOX_ALIGN_BYTES)
            + (tactic.split_k - 1) * tactic.mma_m * tactic.mma_n * _FP32_BYTES,
            _MBARRIER_BYTES,
        )
        + _MBARRIER_BYTES
    )


def _max_ab_stages_for(tactic: Ml5SplitKTactic, smem_capacity: int = _SMEM_CAPACITY_BYTES) -> int:
    return next(
        (
            stages
            for stages in range(_MAX_AB_STAGES, -1, -1)
            if _smem_bytes(tactic, stages) <= smem_capacity
        ),
        0,
    )


#: ML5 TEP row-parallel shapes ``(N = 5632, K)``:
#:   - ``K = 2176`` (TP4) / ``1088`` (TP8) / ``4352`` (TP2): SM103 ``moe_down_concat`` (39 sites)
#:   - ``K = 1792`` (TP4) / ``896``  (TP8) / ``3584`` (TP2): standalone ``shared_down`` fallback
#:     when ``sm103_tep_lamport`` (39 sites)
#:   - ``K = 640``  (TP4) / ``320``  (TP8) / ``1280`` (TP2): ``gdp_out`` (40 sites)
#:   - ``K = 5632`` (TP4) / ``2816`` (TP8) / ``11264``(TP2): dense ``mlp_down`` (4 sites)
#:   - ``K = 2048`` (TP4) / ``1024`` (TP8) / ``4096`` (TP2): ``attn_o`` (12 target + 3 MTP sites)
#: Note: ``N = 5632 = 88 * 64 = 44 * 128`` (exact multiples of both ``mma_m = 64`` and ``128``!).
#: For ``K = 320`` (2.5 -> 3 K-tiles), ``split_k = 1`` is always used so every split rank has
#: ``>= 2`` K-tiles. For odd K-tile shapes ``K in {640, 896, 1088, 2176}`` (including ``K = 1088``
#: where TMA hardware zero-fills past ``K`` on the final tile of rank 1), SM103 uneven
#: ``split_k = 2`` (``sm103_tep_lamport``) partitions ``total_k_tiles``
#: front-heavily as ``ceil(T/2) + floor(T/2)`` (``3+2``, ``4+3``, ``5+4``, ``9+8``).
_ML5_STANDARD_SINGLE_SPLIT = (
    (8, Ml5SplitKTactic(64, 8, 1, 7)),
    (16, Ml5SplitKTactic(64, 16, 1, 7)),
    (24, Ml5SplitKTactic(64, 24, 1, 7)),
    (32, Ml5SplitKTactic(64, 32, 1, 7)),
    (48, Ml5SplitKTactic(64, 48, 1, 6)),
    (64, Ml5SplitKTactic(64, 64, 1, 6)),
    (72, Ml5SplitKTactic(64, 72, 1, 5)),
    (80, Ml5SplitKTactic(64, 80, 1, 5)),
    (96, Ml5SplitKTactic(128, 64, 1, 3)),
)

_ML5_SHORT_K_SINGLE_SPLIT = (
    (8, Ml5SplitKTactic(64, 8, 1, 5)),
    (16, Ml5SplitKTactic(64, 16, 1, 5)),
    (24, Ml5SplitKTactic(64, 24, 1, 5)),
    (32, Ml5SplitKTactic(64, 32, 1, 5)),
    (48, Ml5SplitKTactic(64, 48, 1, 5)),
    (64, Ml5SplitKTactic(64, 64, 1, 5)),
    (72, Ml5SplitKTactic(64, 72, 1, 5)),
    (80, Ml5SplitKTactic(64, 80, 1, 5)),
    (96, Ml5SplitKTactic(128, 64, 1, 3)),
)

_TACTICS: dict[tuple[int, int], tuple[tuple[int, Ml5SplitKTactic], ...]] = {
    # Short K: gdp_out TP8 (320: 2.5 tiles), TP4 (640: 5 tiles), TP2 (1280: 10 tiles)
    (ML5_HIDDEN_SIZE, 320): _ML5_SHORT_K_SINGLE_SPLIT,
    (ML5_HIDDEN_SIZE, 640): _ML5_SHORT_K_SINGLE_SPLIT,
    (ML5_HIDDEN_SIZE, 1280): _ML5_STANDARD_SINGLE_SPLIT,
    # Standalone shared_down fallback (SHARDED_FC2_CONCAT=0):
    # TP8 (896: 7 tiles), TP4 (1792: 14 tiles), TP2 (3584: 28 tiles)
    (ML5_HIDDEN_SIZE, 896): _ML5_STANDARD_SINGLE_SPLIT,
    (ML5_HIDDEN_SIZE, 1792): _ML5_STANDARD_SINGLE_SPLIT,
    (ML5_HIDDEN_SIZE, 3584): _ML5_STANDARD_SINGLE_SPLIT,
    # attn_o: TP8 (1024: 8 tiles), TP4 (2048: 16 tiles), TP2 (4096: 32 tiles)
    (ML5_HIDDEN_SIZE, 1024): _ML5_STANDARD_SINGLE_SPLIT,
    (ML5_HIDDEN_SIZE, 2048): _ML5_STANDARD_SINGLE_SPLIT,
    (ML5_HIDDEN_SIZE, 4096): _ML5_STANDARD_SINGLE_SPLIT,
    # SM103 moe_down_concat: TP8 (1088: 8.5 tiles), TP4 (2176: 17 tiles), TP2 (4352: 34 tiles)
    (ML5_HIDDEN_SIZE, 1088): _ML5_STANDARD_SINGLE_SPLIT,
    (ML5_HIDDEN_SIZE, 2176): _ML5_STANDARD_SINGLE_SPLIT,
    (ML5_HIDDEN_SIZE, 4352): _ML5_STANDARD_SINGLE_SPLIT,
    # Dense mlp_down: TP8 (2816: 22 tiles), TP4 (5632: 44 tiles), TP2 (11264: 88 tiles)
    # Also covers K-sharded mtp_eh: TP8 (1408: 11 tiles), TP4 (2816: 22 tiles), TP2 (5632: 44 tiles)
    (ML5_HIDDEN_SIZE, 1408): _ML5_STANDARD_SINGLE_SPLIT,
    (ML5_HIDDEN_SIZE, 2816): _ML5_STANDARD_SINGLE_SPLIT,
    (ML5_HIDDEN_SIZE, 5632): _ML5_STANDARD_SINGLE_SPLIT,
    (ML5_HIDDEN_SIZE, 11264): _ML5_STANDARD_SINGLE_SPLIT,
}

#: Split-K (``split_k = 2``) low-M tactics for exact even-K-tile ML5 shapes
#: (44 clusters x 2 CTAs = 88 CTAs <= 152 SMs on GB300, fitting in 1 wave).
_SPLITK_2_ROWS: tuple[tuple[int, Ml5SplitKTactic], ...] = (
    (8, Ml5SplitKTactic(128, 8, 2, 5)),
    (16, Ml5SplitKTactic(128, 16, 2, 4)),
    (32, Ml5SplitKTactic(128, 32, 2, 3)),
    (48, Ml5SplitKTactic(64, 48, 1, 6)),
    (64, Ml5SplitKTactic(64, 64, 1, 6)),
    (72, Ml5SplitKTactic(64, 72, 1, 5)),
    (80, Ml5SplitKTactic(64, 80, 1, 5)),
    (96, Ml5SplitKTactic(128, 64, 1, 3)),
)

_SPLITK_TACTICS: dict[tuple[int, int], tuple[tuple[int, Ml5SplitKTactic], ...]] = {
    (ML5_HIDDEN_SIZE, k): _SPLITK_2_ROWS
    for k in (1024, 1280, 1792, 2048, 2816, 3584, 4096, 4352, 5632, 11264)
}

#: SM103 uneven ``split_k = 2`` low-M tactics for odd K-tile ML5 TEP row-parallel shapes
#: gated strictly to live-certified ``K >= 1088`` (Run ``859f24dd`` on GB300):
#:   - ``K = 2176`` (17 tiles -> 9+8, ab_stages=5): 39 TP4 ``moe_down_concat`` calls/step
#:     (``-1.44..-1.88 us/call``, ``-56.2..-73.4 us/step``!)
#:   - ``K = 1408`` (11 tiles -> 6+5, ab_stages=5): 3 TP8 K-sharded ``mtp_eh`` calls/step
#:     (``-0.22..-0.57 us/call``)
#:   - ``K = 1088`` (9 tiles [8.5, TMA hardware zero-fill on tail] -> 5+4, ab_stages=4):
#:     39 TP8 ``moe_down_concat`` calls/step (flat M=1..2, ``-4.4..-5.5 us/step`` @ M=4..8)
#: Guarded by ``sm103_tep_lamport`` (default ``"1"``).
#: Live GB300 (Run ``859f24dd``) proved ``K = 640`` (``+0.33..+0.51 us/call``) and ``K = 896``
#: (``+0.04..+0.21 us/call``) regress due to shallow ``ab_stages=2/3`` clamping + cluster reduction
#: overhead, so ``K in {320, 640, 896}`` stay strictly on ``split_k = 1``.
_UNEVEN_SPLITK_TACTICS: dict[tuple[int, int], tuple[tuple[int, Ml5SplitKTactic], ...]] = {
    (ML5_HIDDEN_SIZE, k): _SPLITK_2_ROWS for k in (1088, 1408, 2176)
}


def tactic_for(
    m: int,
    n: int,
    k: int,
    *,
    allow_splitk: Optional[bool] = None,
    allow_uneven_splitk: Optional[bool] = None,
) -> Optional[Ml5SplitKTactic]:
    """Select the tuned :class:`Ml5SplitKTactic` for ``(m, n, k)`` or ``None`` for fallback."""
    use_splitk = push_gemm_splitk_enabled() if allow_splitk is None else bool(allow_splitk)
    use_uneven = (
        tep_arpush_uneven_splitk_enabled()
        if allow_uneven_splitk is None
        else bool(allow_uneven_splitk)
    )
    rows = None
    if use_splitk:
        rows = _SPLITK_TACTICS.get((n, k))
        if rows is None and use_uneven:
            rows = _UNEVEN_SPLITK_TACTICS.get((n, k))
    if rows is None:
        rows = _TACTICS.get((n, k))
    if rows is None or not 1 <= m <= min(MAX_M, rows[-1][0]):
        return None
    tactic = next(t for bound, t in rows if m <= bound)
    if k % 8 != 0 or n % 8 != 0:
        return None
    k_tiles = _ceil_div(k, _CTA_K)
    if tactic.split_k > 1:
        if not use_uneven:
            # Legacy even-split-K contract: exact multiple of _CTA_K divided evenly across split_k.
            if k % _CTA_K != 0 or k_tiles % tactic.split_k != 0:
                return None
        else:
            # Uneven split-K supports odd and non-128-multiple K (TMA hardware zero-fills past K
            # on the final tile of rank split_k-1, and every non-final tile starts on an exact
            # 128-element = 256-byte boundary). Require every rank to execute at least 1 K-tile.
            if k_tiles < tactic.split_k:
                return None
    # Clamp pipeline depth to min_k_tiles_per_rank = k_tiles // split_k so _drain_producer
    # always sees stages <= k_tile_count on EVERY split rank (including the shorter tail rank!).
    min_k_tiles_per_rank = k_tiles // tactic.split_k
    stages = min(
        tactic.ab_stages,
        min_k_tiles_per_rank,
        _max_ab_stages_for(tactic, _SMEM_CAPACITY_BYTES),
    )
    if stages < 1:
        return None
    return dataclasses.replace(tactic, ab_stages=stages)


# ---------------------------------------------------------------------------
# CuTe-DSL PTX primitives & Lamport building blocks (imported by wide_res_lamport)
# ---------------------------------------------------------------------------

if _HAS_CUTEDSL:

    def _asm(res, operands, text, constraints, *, loc=None, ip=None):
        return llvm.inline_asm(
            res,
            operands,
            text,
            constraints,
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _iv(value, *, loc=None, ip=None):
        return Int32(value).ir_value(loc=loc, ip=ip)

    def _lv(value, *, loc=None, ip=None):
        return Int64(value).ir_value(loc=loc, ip=ip)

    def _fv(value, *, loc=None, ip=None):
        return Float32(value).ir_value(loc=loc, ip=ip)

    def _unpack(res, ty, cls, n, *, loc=None, ip=None):
        return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))

    @dsl_user_op
    def mbarrier_test_wait_acquire_cluster(mbar, parity, *, loc=None, ip=None):
        return Int32(
            _asm(
                T.i32(),
                [_iv(mbar, loc=loc, ip=ip), _iv(parity, loc=loc, ip=ip)],
                "{\n.reg .pred p;\n"
                "mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], $2;\n"
                "selp.u32 $0, 1, 0, p;\n}",
                "=r,r,r,~{memory}",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_volatile_v4(addr, *, loc=None, ip=None):
        """16-byte volatile global load (bypasses L1 for Lamport polling & flags)."""
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
        return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)

    @dsl_user_op
    def poll_slot_v4_asm(addr, *, loc=None, ip=None):
        """Tight single-block PTX poll of one 16-byte Lamport slot until no word == 0x80000000.

        Uses ``ld.volatile.global.v4.b32`` + fused 4-word predicate test in one inline PTX loop
        with ``~{memory}`` compiler barrier so each rank slot is polled strictly until ready
        without re-loading already-arrived peers or allowing memory ops to reorder across it.
        """
        _MBAR_WAIT_LABEL_ID[0] += 1
        lab = f"ML5_LAM_POLL_{_MBAR_WAIT_LABEL_ID[0]}"
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [_lv(addr, loc=loc, ip=ip)],
            "{\n.reg .pred p;\n"
            f"{lab}:\n"
            "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];\n"
            "setp.ne.b32 p, $0, 0x80000000;\n"
            "setp.ne.and.b32 p, $1, 0x80000000, p;\n"
            "setp.ne.and.b32 p, $2, 0x80000000, p;\n"
            "setp.ne.and.b32 p, $3, 0x80000000, p;\n"
            f"@!p bra {lab};\n}}",
            "=&r,=&r,=&r,=&r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
        return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)

    @dsl_user_op
    def ld_nc_u64(addr, *, loc=None, ip=None):
        """64-bit read-only load (peer unicast pointer table)."""
        return Int64(
            _asm(
                T.i64(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.global.nc.u64 $0, [$1];",
                "=l,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_v4(addr, *, loc=None, ip=None):
        """16-byte global load."""
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)

    @dsl_user_op
    def st_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        """16-byte global store (local memory or peer unicast NVLink mapping)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip)] + [_iv(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
            "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def multimem_st_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        """16-byte relaxed system-scope multicast store (MNNVL one-shot / two-shot broadcast)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip)] + [_iv(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
            "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_sentinel_v4(addr, *, loc=None, ip=None):
        """Write 16 bytes of the ``0x80000000`` Lamport sentinel pattern."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip)],
            "{\n.reg .b32 t;\nmov.b32 t, 0x80000000;\nst.global.v4.b32 [$0], {t, t, t, t};\n}",
            "l,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def clean4(w0, w1, w2, w3, *, loc=None, ip=None):
        """Return 1 iff none of the four 32-bit words equals ``0x80000000``."""
        return Int32(
            _asm(
                T.i32(),
                [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
                "{\n.reg .pred p;\n"
                "setp.ne.b32 p, $1, 0x80000000;\n"
                "setp.ne.and.b32 p, $2, 0x80000000, p;\n"
                "setp.ne.and.b32 p, $3, 0x80000000, p;\n"
                "setp.ne.and.b32 p, $4, 0x80000000, p;\n"
                "selp.u32 $0, 1, 0, p;\n}",
                "=r,r,r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def sanitize_bf16x2(word, *, loc=None, ip=None):
        """Replace each ``-0.0`` (``0x8000``) half of a packed BF16 pair with ``+0.0``."""
        return Int32(
            _asm(
                T.i32(),
                [_iv(word, loc=loc, ip=ip)],
                "{\n.reg .pred p, q;\n.reg .b32 l, h;\n"
                "and.b32 l, $1, 0xffff;\nsetp.eq.b32 p, l, 0x8000;\nselp.b32 l, 0, l, p;\n"
                "and.b32 h, $1, 0xffff0000;\nsetp.eq.b32 q, h, 0x80000000;\nselp.b32 h, 0, h, q;\n"
                "or.b32 $0, l, h;\n}",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def acc_bf16x2(word, acc_lo, acc_hi, *, loc=None, ip=None):
        """Accumulate unpacked BF16 pair ``word`` into FP32 ``(acc_lo, acc_hi)`` (RN)."""
        res = _asm(
            llvm.StructType.get_literal([T.f32()] * 2),
            [_iv(word, loc=loc, ip=ip), _fv(acc_lo, loc=loc, ip=ip), _fv(acc_hi, loc=loc, ip=ip)],
            "{\n.reg .b32 l, h;\n.reg .f32 fl, fh;\n"
            "shl.b32 l, $2, 16;\nand.b32 h, $2, 0xffff0000;\n"
            "mov.b32 fl, l;\nmov.b32 fh, h;\n"
            "add.rn.f32 $0, $3, fl;\nadd.rn.f32 $1, $4, fh;\n}",
            "=&f,=f,r,f,f",
            loc=loc,
            ip=ip,
        )
        return _unpack(res, T.f32(), Float32, 2, loc=loc, ip=ip)

    @dsl_user_op
    def add_f32(a, b, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
                "add.rn.f32 $0, $1, $2;",
                "=f,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def pack_bf16x2(lo, hi, *, loc=None, ip=None):
        """Round two FP32 values to packed BF16x2 (nearest even, ``lo`` in low half)."""
        return Int32(
            _asm(
                T.i32(),
                [_fv(lo, loc=loc, ip=ip), _fv(hi, loc=loc, ip=ip)],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def red_release_add(addr, value, *, loc=None, ip=None):
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
            "red.release.gpu.global.add.u32 [$0], $1;",
            "l,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def atom_add_acq_rel_u32(addr, value, *, loc=None, ip=None):
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
                "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
                "=r,l,r,~{memory}",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def atom_add_relaxed_u32(addr, value, *, loc=None, ip=None):
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
                "atom.relaxed.gpu.global.add.u32 $0, [$1], $2;",
                "=r,l,r,~{memory}",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_acquire_u32(addr, *, loc=None, ip=None):
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.acquire.gpu.global.u32 $0, [$1];",
                "=r,l,~{memory}",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_u32(addr, value, *, loc=None, ip=None):
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
            "st.global.u32 [$0], $1;",
            "l,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def griddepcontrol_wait(*, loc=None, ip=None):
        cute.arch.griddepcontrol_wait(loc=loc, ip=ip)

    @dsl_user_op
    def griddepcontrol_launch_dependents(*, loc=None, ip=None):
        cute.arch.griddepcontrol_launch_dependents(loc=loc, ip=ip)

    @dsl_user_op
    def _map_shared_rank(
        smem_ptr: "cute.Pointer",
        peer_cta_rank_in_cluster: "Int32",
        *,
        loc=None,
        ip=None,
    ) -> "Int32":
        return Int32(
            llvm.inline_asm(
                T.i32(),
                [
                    smem_ptr.toint(loc=loc, ip=ip).ir_value(),
                    peer_cta_rank_in_cluster.ir_value(),
                ],
                "mapa.shared::cluster.u32 $0, $1, $2;",
                "=r,r,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )

    @dsl_user_op
    def _store_shared_remote_v4(
        value0,
        value1,
        value2,
        value3,
        smem_ptr: "cute.Pointer",
        mbar_ptr: "cute.Pointer",
        peer_cta_rank_in_cluster: "Int32",
        *,
        loc=None,
        ip=None,
    ) -> None:
        llvm.inline_asm(
            None,
            [
                _map_shared_rank(smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip).ir_value(),
                value0.bitcast(Int32).ir_value(loc=loc, ip=ip),
                value1.bitcast(Int32).ir_value(loc=loc, ip=ip),
                value2.bitcast(Int32).ir_value(loc=loc, ip=ip),
                value3.bitcast(Int32).ir_value(loc=loc, ip=ip),
                _map_shared_rank(mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip).ir_value(),
            ],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
            "[$0], {$1, $2, $3, $4}, [$5];",
            "r,r,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    @dsl_user_op
    def _mbarrier_test_wait_cta(mbar_ptr: "cute.Pointer", phase, *, loc=None, ip=None) -> None:
        _MBAR_WAIT_LABEL_ID[0] += 1
        label = f"ML5_PUSH_GEMM_WAIT_{_MBAR_WAIT_LABEL_ID[0]}"
        llvm.inline_asm(
            None,
            [
                mbar_ptr.toint(loc=loc, ip=ip).ir_value(),
                Int32(phase).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .pred p;\n\t"
            f"{label}:\n\t"
            "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [$0], $1;\n\t"
            f"@!p bra {label};\n\t}}",
            "r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _load_shared_u32x4(smem_ptr: "cute.Pointer", *, loc=None, ip=None):
        from cutlass._mlir import ir
        from cutlass._mlir.dialects import vector

        out = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [smem_ptr.toint(loc=loc, ip=ip).ir_value()],
            "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
        packed = vector.from_elements(
            ir.VectorType.get([4], T.i32()),
            [llvm.extractvalue(T.i32(), out, [i]) for i in range(4)],
        )
        return cute.TensorSSA(packed, 4, cutlass.Uint32)

    @dsl_user_op
    def _load_shared_f32x4(smem_ptr: "cute.Pointer", *, loc=None, ip=None):
        out = llvm.inline_asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [smem_ptr.toint(loc=loc, ip=ip).ir_value()],
            "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
        return [Float32(llvm.extractvalue(T.f32(), out, [i])) for i in range(4)]

    @cute.jit
    def lamport_state(flags_addr: Int64):
        """Read ``(cur, dirty, bytes_per_buffer, dirty_stages, c0, c1, c2, c3)`` past L1."""
        f = ld_volatile_v4(flags_addr)
        c = ld_volatile_v4(flags_addr + Int64(16))
        return f[0], f[1], f[2], f[3], c[0], c[1], c[2], c[3]

    @cute.jit
    def stage_addr(
        base: Int64, index: Int32, stage: Int32, num_stages: int, bytes_per_buffer: Int32
    ):
        """Address of ``stage`` of Lamport buffer ``index`` (``LamportBufferLayout::getStagePtr``)."""
        stage_bytes = Int64(bytes_per_buffer // num_stages)
        return base + Int64(index * num_stages + stage) * stage_bytes

    @cute.jit
    def poll_v4(addr: Int64):
        """Poll a 16-byte Lamport vector until no word holds ``0x80000000``."""
        return poll_slot_v4_asm(addr)

    @cute.jit
    def clear_stage(addr: Int64, nbytes: Int32, gtid: Int32, nthreads: Int32):
        """Re-arm ``nbytes`` (rounded up to 16) at ``addr`` with ``0x80000000``, grid-strided."""
        nvec = (nbytes + 15) >> 4
        i = gtid
        while i < nvec:
            st_sentinel_v4(addr + Int64(i) * 16)
            i = i + nthreads

    @cute.jit
    def push_slot(
        peer_ptrs: Int64,
        mc_base: Int64,
        cur: Int32,
        nbytes: Int32,
        tok: Int32,
        rank: Int32,
        elem: Int32,
        world: int,
        row_stride: int,
        one_shot: bool,
    ):
        """Destination address where ``rank`` pushes ``[elem, elem + 8)`` of token ``tok``.

        ``row_stride`` is the total Lamport row width in BF16 elements (``5632`` for standard
        boundaries or ``7168`` for fused shortcut-MoE boundaries where mixer writes ``[0..5632)``
        and MoE finalize writes ``[5632..7168)``).
        """
        row_bytes = row_stride * 2
        addr = Int64(0)
        if cutlass.const_expr(one_shot):
            addr = (
                stage_addr(mc_base, cur, Int32(0), 1, nbytes)
                + Int64(tok * world + rank) * row_bytes
            )
        else:
            owner = ld_nc_u64(peer_ptrs + Int64(tok % world) * 8)
            addr = (
                stage_addr(owner, cur, Int32(0), 2, nbytes)
                + Int64((tok // world) * world + rank) * row_bytes
            )
        return addr + Int64(elem) * 2

    @cute.jit
    def push_v4(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, one_shot: bool):
        """Sanitize ``-0.0 -> +0.0`` and store one 16-byte vector into a Lamport slot."""
        s = [sanitize_bf16x2(w) for w in (w0, w1, w2, w3)]
        if cutlass.const_expr(one_shot):
            multimem_st_v4(addr, *s)
        else:
            st_v4(addr, *s)

    @cute.jit
    def poll_reduce_v4(base: Int64, slot_bytes: int, world: int, chunk: int):
        """Poll ``world`` 16-byte Lamport slots at ``base + r * slot_bytes`` and sum in FP32.

        Polls each rank slot via :func:`poll_slot_v4_asm` (so already-arrived peer slots are
        NEVER re-read over memory/L2 while waiting on a straggling rank) and accumulates in exact
        rank-chunked FP32 order matching :func:`lamport_reduce_slots_ref` and C++ MNNVL kernels.
        """
        acc = [Float32(0.0)] * 8
        for c0 in cutlass.range_constexpr(0, world, chunk):
            part = [Float32(0.0)] * 8
            for r in cutlass.range_constexpr(c0, min(c0 + chunk, world)):
                w0, w1, w2, w3 = poll_slot_v4_asm(base + Int64(r * slot_bytes))
                part[0], part[1] = acc_bf16x2(w0, part[0], part[1])
                part[2], part[3] = acc_bf16x2(w1, part[2], part[3])
                part[4], part[5] = acc_bf16x2(w2, part[4], part[5])
                part[6], part[7] = acc_bf16x2(w3, part[6], part[7])
            for i in cutlass.range_constexpr(8):
                acc[i] = add_f32(acc[i], part[i])
        return acc

    @cute.jit
    def clear_dirty_stages(
        uc_local: Int64,
        dirty: Int32,
        nbytes: Int32,
        dstages: Int32,
        c0: Int32,
        c1: Int32,
        c2: Int32,
        c3: Int32,
        gtid: Int32,
        nthreads: Int32,
    ):
        """Re-arm every stage of ``dirty`` buffer back to ``0x80000000``, grid-strided.

        Fast-paths ``dstages == 1`` (all one-shot collectives) and ``dstages == 2`` (all two-shot
        collectives) using exact bit-shift division (zero hardware integer ``div.s32`` on the hot
        path), falling back cleanly to general ``dstages in {3, 4}``.
        """
        if dstages == Int32(1):
            clear_stage(uc_local + Int64(dirty) * Int64(nbytes), c0, gtid, nthreads)
        elif dstages == Int32(2):
            half = nbytes >> 1
            base = uc_local + Int64(dirty) * Int64(nbytes)
            clear_stage(base, c0, gtid, nthreads)
            clear_stage(base + Int64(half), c1, gtid, nthreads)
        else:
            clears = (c0, c1, c2, c3)
            for s in cutlass.range_constexpr(4):
                if s < dstages:
                    clear_stage(
                        uc_local + Int64(dirty * dstages + s) * Int64(nbytes // dstages),
                        clears[s],
                        gtid,
                        nthreads,
                    )

    def arrivals_addr(flags):
        """Device address of the CTA arrival counter word (``flags[8]``)."""
        return flags + Int64(FLAG_ARRIVALS * 4)

    @cute.jit
    def arrive_count(flags: Int64):
        """Acquire-release arrival counter increment for one CTA."""
        return atom_add_acq_rel_u32(flags + Int64(FLAG_ARRIVALS * 4), Int32(1))

    @cute.jit
    def arrive_rotate(
        flags: Int64,
        old: Int32,
        total: Int32,
        cur: Int32,
        nbytes: Int32,
        m: Int32,
        world: int,
        row_width: int,
        one_shot: bool,
        extra_rows: int = 0,
    ):
        """Advance workspace rotation state on the last arriving CTA and reset ``arrivals`` to 0."""
        if old == total - 1:
            row_bytes = row_width * 2
            if cutlass.const_expr(one_shot):
                st_v4(flags, (cur + 1) % NUM_BUFFERS, cur, nbytes, Int32(1))
                st_v4(
                    flags + Int64(16),
                    m * ((world + extra_rows) * row_bytes),
                    Int32(0),
                    Int32(0),
                    Int32(0),
                )
            else:
                st_v4(flags, (cur + 1) % NUM_BUFFERS, cur, nbytes, Int32(2))
                st_v4(
                    flags + Int64(16),
                    ((m + (world - 1)) // world) * (world * row_bytes),
                    m * row_bytes,
                    Int32(0),
                    Int32(0),
                )
            st_u32(arrivals_addr(flags), Int32(0))

    @cute.jit
    def arrive_finish(
        flags: Int64,
        total: Int32,
        cur: Int32,
        nbytes: Int32,
        m: Int32,
        world: int,
        row_width: int,
        one_shot: bool,
        extra_rows: int = 0,
    ):
        """Acq-rel arrival count + state rotation on the final CTA of ``total``."""
        arrivals = flags + Int64(FLAG_ARRIVALS * 4)
        old = atom_add_acq_rel_u32(arrivals, Int32(1))
        arrive_rotate(flags, old, total, cur, nbytes, m, world, row_width, one_shot, extra_rows)

    @cute.jit
    def finish_two_shot_v4(
        uc_local: Int64,
        mc_base: Int64,
        cur: Int32,
        nbytes: Int32,
        tok: Int32,
        byte_off: Int32,
        rank: Int32,
        store: Int32,
        world: int,
        chunk: int,
        row_width: int,
    ):
        """Finish 16 bytes at ``byte_off`` of row ``tok`` under two-shot transport."""
        w0 = Int32(0)
        w1 = Int32(0)
        w2 = Int32(0)
        w3 = Int32(0)
        if tok % world == rank:
            scatter = stage_addr(uc_local, cur, Int32(0), 2, nbytes)
            acc = poll_reduce_v4(
                scatter + Int64((tok // world) * world * row_width) * 2 + Int64(byte_off),
                row_width * 2,
                world,
                chunk,
            )
            w0 = sanitize_bf16x2(pack_bf16x2(acc[0], acc[1]))
            w1 = sanitize_bf16x2(pack_bf16x2(acc[2], acc[3]))
            w2 = sanitize_bf16x2(pack_bf16x2(acc[4], acc[5]))
            w3 = sanitize_bf16x2(pack_bf16x2(acc[6], acc[7]))
            if store != 0:
                bcast_mc = stage_addr(mc_base, cur, Int32(1), 2, nbytes)
                multimem_st_v4(
                    bcast_mc + Int64(tok * row_width) * 2 + Int64(byte_off), w0, w1, w2, w3
                )
        else:
            src = stage_addr(uc_local, cur, Int32(1), 2, nbytes) + Int64(tok * row_width) * 2
            w0, w1, w2, w3 = poll_slot_v4_asm(src + Int64(byte_off))
        return w0, w1, w2, w3

    @cute.jit
    def two_shot_token(v: Int32, m: Int32, rank: Int32, world: int):
        """Map CTA group index ``v`` to token index (owned tokens first, then remote tokens)."""
        n_own = (m + (world - 1) - rank) // world
        t = rank + v * world
        if v >= n_own:
            j = v - n_own
            q = j // (world - 1)
            rem = j - q * (world - 1)
            t = q * world + rem
            if rem >= rank:
                t = t + 1
        return t

    @cute.jit
    def poll_result_v4(uc_local: Int64, flags: Int64, tok: Int32, byte_off: Int32, row_width: int):
        """Poll 16 bytes of the broadcast stage of the last completed two-shot all-reduce."""
        f = ld_volatile_v4(flags)
        row = stage_addr(uc_local, f[1], Int32(1), 2, f[2]) + Int64(tok * row_width) * 2
        w = ld_volatile_v4(row + Int64(byte_off))
        while clean4(*w) == 0:
            w = ld_volatile_v4(row + Int64(byte_off))
        return w

    # -----------------------------------------------------------------------
    # Standalone Lamport Finish Kernel
    # -----------------------------------------------------------------------

    class Ml5LamportFinishKernel:
        """Standalone MNNVL Lamport finish kernel for ``[m, width]`` BF16 rows."""

        def __init__(
            self,
            world: int,
            width: int,
            one_shot: bool,
            use_pdl: bool,
            cpp_one_shot: Optional[bool] = None,
            gather: bool = True,
        ):
            if width % 8 != 0:
                raise ValueError(f"width={width} must be a multiple of 8")
            if cpp_one_shot is None:
                cpp_one_shot = one_shot
            if not gather and one_shot:
                raise ValueError("in-place finish (gather=False) requires two-shot transport")
            self.W = int(world)
            self.H = int(width)
            self.one_shot = bool(one_shot)
            self.use_pdl = bool(use_pdl)
            self.gather = bool(gather)
            self.vecs = self.H // 8
            self.cols = _ceil_div(self.vecs, FINISH_THREADS)
            self.chunk = reduce_chunk(self.W, bool(cpp_one_shot))
            self.sanitize_out = not bool(cpp_one_shot)

        @cute.jit
        def __call__(
            self,
            uc_local: Int64,
            mc_base: Int64,
            flags: Int64,
            out: Int64,
            m: Int32,
            rank: Int32,
            stream: _cuda.CUstream,
        ):
            self.kernel(uc_local, mc_base, flags, out, m, rank).launch(
                grid=(m * self.cols + 1, 1, 1),
                block=(FINISH_THREADS, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            uc_local: Int64,
            mc_base: Int64,
            flags: Int64,
            out: Int64,
            m: Int32,
            rank: Int32,
        ):
            W, H = self.W, self.H
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            workers = m * self.cols
            arrivals = flags + Int64(FLAG_ARRIVALS * 4)
            if bidx == workers:
                if cutlass.const_expr(self.use_pdl):
                    griddepcontrol_launch_dependents()
                    griddepcontrol_wait()
                if tidx == 0:
                    cur, _, nbytes, _, _, _, _, _ = lamport_state(flags)
                    arrived = ld_acquire_u32(arrivals)
                    while arrived < workers:
                        arrived = ld_acquire_u32(arrivals)
                    row_bytes = H * 2
                    clear0 = m * (W * row_bytes)
                    clear1 = Int32(0)
                    if cutlass.const_expr(not self.one_shot):
                        clear0 = ((m + (W - 1)) // W) * (W * row_bytes)
                        clear1 = m * row_bytes
                    st_v4(
                        flags,
                        (cur + 1) % NUM_BUFFERS,
                        cur,
                        nbytes,
                        Int32(1 if self.one_shot else 2),
                    )
                    st_v4(flags + Int64(16), clear0, clear1, Int32(0), Int32(0))
                    st_u32(arrivals, Int32(0))
            else:
                tok_group = bidx // self.cols
                by = bidx - tok_group * self.cols
                tok = tok_group
                if cutlass.const_expr(not self.one_shot):
                    tok = two_shot_token(tok_group, m, rank, W)
                v = by * FINISH_THREADS + tidx
                cur, dirty, nbytes, dstages, c0, c1, c2, c3 = lamport_state(flags)
                if cutlass.const_expr(self.use_pdl):
                    griddepcontrol_launch_dependents()
                cute.arch.barrier()
                if tidx == 0:
                    red_release_add(arrivals, Int32(1))
                row_bytes = H * 2
                out_v = out + Int64(tok * H + v * 8) * 2
                if cutlass.const_expr(self.one_shot):
                    buf = stage_addr(uc_local, cur, Int32(0), 1, nbytes)
                    if v < self.vecs:
                        acc = poll_reduce_v4(
                            buf + Int64(tok * W * H + v * 8) * 2, row_bytes, W, self.chunk
                        )
                        o = [pack_bf16x2(acc[2 * q], acc[2 * q + 1]) for q in range(4)]
                        if cutlass.const_expr(self.sanitize_out):
                            o = [sanitize_bf16x2(w) for w in o]
                        st_v4(out_v, *o)
                else:
                    if v < self.vecs:
                        if tok % W == rank:
                            scatter = stage_addr(uc_local, cur, Int32(0), 2, nbytes)
                            acc = poll_reduce_v4(
                                scatter + Int64((tok // W) * W * H + v * 8) * 2,
                                row_bytes,
                                W,
                                self.chunk,
                            )
                            o = [
                                sanitize_bf16x2(pack_bf16x2(acc[2 * q], acc[2 * q + 1]))
                                for q in range(4)
                            ]
                            bcast_mc = stage_addr(mc_base, cur, Int32(1), 2, nbytes)
                            multimem_st_v4(bcast_mc + Int64(tok * H + v * 8) * 2, *o)
                gtid = bidx * FINISH_THREADS + tidx
                nthreads = workers * FINISH_THREADS
                clear_dirty_stages(uc_local, dirty, nbytes, dstages, c0, c1, c2, c3, gtid, nthreads)
                if cutlass.const_expr(not self.one_shot and self.gather):
                    if v < self.vecs:
                        src = (
                            stage_addr(uc_local, cur, Int32(1), 2, nbytes)
                            + Int64(tok * H + v * 8) * 2
                        )
                        w = poll_slot_v4_asm(src)
                        st_v4(out_v, *w)

    Ml5LamportFinishKernel.kernel.set_name_prefix(
        Ml5LamportFinishKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )

    # -----------------------------------------------------------------------
    # 7168-Wide Shortcut-MoE Tail Push Kernel (MoE Finalize -> Lamport [5632..7168))
    # -----------------------------------------------------------------------

    class Ml5LamportTailPushKernel:
        """Push a sanitized ``[m, width]`` BF16 tensor (default ``1536``) into columns
        ``[col_offset .. col_offset + width)`` of a wider MNNVL Lamport row (default
        ``col_offset = 5632, row_stride = 7168``).

        Dual-producer PDL contract for 7168-wide shortcut-MoE mixer boundaries:
          1. Producer 1 (``Ml5Bf16ArPushGemm`` pushing mixer columns ``[0..5632)`` with
             ``col_offset=0, row_stride=7168``) launches with ``use_pdl=False`` (so it does NOT
             prematurely release the downstream consumer before Producer 2 has executed its
             ``griddepcontrol.wait``).
          2. Producer 2 (this kernel, or a future fused ``MoeFinalizeFp32`` Lamport-push variant,
             pushing routed columns ``[5632..7168)`` with ``col_offset=5632, row_stride=7168``)
             launches with ``use_pdl=True``: it executes ``griddepcontrol.wait`` (guaranteeing
             Producer 1 and all prior collectives have retired), fires
             ``griddepcontrol.launch_dependents`` so the consumer becomes resident and starts
             polling immediately, reads ``flags``, and pushes sanitized 16-byte vectors via
             :func:`push_slot` + :func:`push_v4`.
          3. Consumer (``Ml5LamportWideResFinishKernel(wide_7168=True, use_pdl=True)``) polls
             both ``[0..5632)`` and ``[5632..7168)`` concurrently in registers, executes
             ``griddepcontrol.wait`` before mutating ``streams`` / writing ``routed_shard`` /
             rotating ``flags``, and eliminates ``pack_fused_ar_buffer`` + the routed half of
             ``fused_shared_act_and_routed_norm_shard``.
        """

        def __init__(
            self,
            *,
            world: int,
            width: int = ML5_LATENT_SIZE,
            col_offset: int = ML5_HIDDEN_SIZE,
            row_stride: int = ML5_PACKED_WIDTH,
            one_shot: bool = True,
            use_pdl: bool = True,
        ) -> None:
            if width <= 0 or width % 8 != 0 or col_offset % 8 != 0 or row_stride % 8 != 0:
                raise ValueError(
                    f"width={width}, col_offset={col_offset}, row_stride={row_stride} "
                    "must be positive/non-negative multiples of 8"
                )
            if col_offset < 0 or col_offset + width > row_stride:
                raise ValueError(
                    f"col_offset={col_offset} + width={width} exceeds row_stride={row_stride}"
                )
            if world < 2:
                raise ValueError(f"world must be >= 2, got {world}")
            self.world = int(world)
            self.width = int(width)
            self.col_offset = int(col_offset)
            self.row_stride = int(row_stride)
            self.one_shot = bool(one_shot)
            self.use_pdl = bool(use_pdl)
            self.vecs = self.width // 8
            # Exact thread count for L=1536 (192 threads = 6 warps, 1 CTA/token); capped at 256.
            self.threads = min(256, _align_up(self.vecs, 32))

        @cute.jit
        def __call__(
            self,
            src_addr: Int64,
            src_row_stride: Int64,
            peer_ptrs: Int64,
            mc_base: Int64,
            flags: Int64,
            m: Int32,
            rank: Int32,
            stream: _cuda.CUstream,
        ):
            self.kernel(src_addr, src_row_stride, peer_ptrs, mc_base, flags, m, rank).launch(
                grid=(m, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            src_addr: Int64,
            src_row_stride: Int64,
            peer_ptrs: Int64,
            mc_base: Int64,
            flags: Int64,
            m: Int32,
            rank: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            tok, _, _ = cute.arch.block_idx()
            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_wait()
                griddepcontrol_launch_dependents()
            cur, _d, nbytes, _s = ld_volatile_v4(flags)
            row_base = src_addr + Int64(tok) * src_row_stride * 2
            for v in cutlass.range(tidx, self.vecs, self.threads, unroll=1):
                w0, w1, w2, w3 = ld_v4(row_base + Int64(v) * 16)
                dst = push_slot(
                    peer_ptrs,
                    mc_base,
                    cur,
                    nbytes,
                    tok,
                    rank,
                    Int32(self.col_offset) + v * Int32(8),
                    self.world,
                    self.row_stride,
                    self.one_shot,
                )
                push_v4(dst, w0, w1, w2, w3, self.one_shot)

    Ml5LamportTailPushKernel.kernel.set_name_prefix(
        Ml5LamportTailPushKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )

    # -----------------------------------------------------------------------
    # Swap-AB tcgen05 Split-K BF16 Push-GEMM Kernel
    # -----------------------------------------------------------------------

    class Ml5Bf16ArPushGemm:
        """Swap-AB tcgen05 split-K BF16 GEMM pushing sanitized BF16 tiles into MNNVL Lamport slots.

        Supports:
          - Standard ``N = 5632`` rows (``col_offset = 0, row_stride = 5632``);
          - Shortcut-MoE 7168-wide rows (``col_offset = 0, row_stride = 7168``), where mixer
            writes columns ``[0..5632)`` and MoE finalize pushes columns ``[5632..7168)``;
          - ``local_output=True`` mode for rank-local unit-test numerical verification.
        """

        def __init__(
            self,
            *,
            tactic: Ml5SplitKTactic,
            use_pdl: bool,
            hidden_dim: int,
            world: int,
            one_shot: bool,
            col_offset: int = 0,
            row_stride: Optional[int] = None,
            local_output: bool = False,
        ) -> None:
            stride = hidden_dim if row_stride is None else int(row_stride)
            if hidden_dim % 8 != 0 or col_offset % 8 != 0 or stride % 8 != 0:
                raise ValueError(
                    f"hidden_dim={hidden_dim}, col_offset={col_offset}, row_stride={stride} "
                    "must all be multiples of 8"
                )
            if col_offset < 0 or col_offset + hidden_dim > stride:
                raise ValueError(
                    f"col_offset={col_offset} + hidden_dim={hidden_dim} exceeds row_stride={stride}"
                )
            self.hidden_dim = int(hidden_dim)
            self.col_offset = int(col_offset)
            self.row_stride = stride
            self.world = int(world)
            self.one_shot = bool(one_shot)
            self.local_output = bool(local_output)

            smem_bytes = min(
                _align_up(_smem_bytes(tactic, tactic.ab_stages), 1024) + 1024,
                _SMEM_CAPACITY_BYTES,
            )
            if _CARVEOUT_132K_MIN_BYTES < smem_bytes < _CARVEOUT_132K_PAD_BYTES:
                smem_bytes = _CARVEOUT_132K_PAD_BYTES
            self.smem_bytes = smem_bytes
            self.acc_dtype = Float32
            self.cta_m = tactic.mma_m
            self.cta_n = tactic.mma_n
            self.cta_k = _CTA_K
            self.num_tmem_cols = max(32, 1 << (tactic.mma_n - 1).bit_length())
            self.num_ab_stage = tactic.ab_stages
            self.prefetch_last = tactic.prefetch_last
            self.split_k = tactic.split_k
            self.use_pdl = bool(use_pdl)

            self.threads_per_cta = 256
            self.epilog_threads = 128
            self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
            self.cta_group = tcgen05.CtaGroup.ONE
            self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
            self.cluster_shape = (1, tactic.split_k, 1)

            values_per_thread = (tactic.mma_m * tactic.mma_n) // self.epilog_threads
            if values_per_thread % 4 != 0:
                raise ValueError(
                    f"CTA tile ({tactic.mma_m}, {tactic.mma_n}) gives {values_per_thread} "
                    "values per epilogue thread; remote stores require a multiple of 4"
                )
            self.mailbox_elements = (tactic.split_k - 1) * self.epilog_threads * values_per_thread
            self.expected_transaction_bytes = self.mailbox_elements * _FP32_BYTES

        @cute.experimental.jit
        def __call__(
            self,
            a: cute.Tensor,
            b: cute.Tensor,
            c: cute.Tensor,
            peer_ptrs: Int64,
            mc_base: Int64,
            flags: Int64,
            rank: Int32,
            stream: _cuda.CUstream,
        ):
            ab_dtype = a.element_type
            tiled_mma = _sm100_utils.make_trivial_tiled_mma(
                ab_dtype,
                ab_dtype,
                _cutlass_utils.LayoutEnum.from_tensor(a).mma_major_mode(),
                _cutlass_utils.LayoutEnum.from_tensor(b).mma_major_mode(),
                self.acc_dtype,
                self.cta_group,
                self.mma_tiler_mn,
            )
            mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
            a_smem_layout_staged = _sm100_utils.make_smem_layout_a(
                tiled_mma, mnk_tiler, ab_dtype, self.num_ab_stage
            )
            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(),
                a,
                a_smem_layout,
                mnk_tiler,
                tiled_mma,
                (1, 1, 1, 1),
            )
            self.kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                b,
                c,
                a_smem_layout_staged,
                peer_ptrs,
                mc_base,
                flags,
                rank,
            ).launch(
                grid=(
                    cute.ceil_div(c.layout.shape[0], self.cta_m),
                    cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                    c.layout.shape[2],
                ),
                block=(self.threads_per_cta, 1, 1),
                cluster=self.cluster_shape,
                smem=cute.Int64(self.smem_bytes),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.experimental.kernel
        def kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            mB: cute.Tensor,
            mC: cute.Tensor,
            a_smem_layout_staged: cute.ComposedLayout,
            peer_ptrs: Int64,
            mc_base: Int64,
            flags: Int64,
            rank: Int32,
        ):
            stages = self.num_ab_stage
            ab_dtype = mB.element_type
            mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
            block_idx = cute.arch.block_idx()
            bidx = block_idx[0]
            split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            n_idx = block_idx[1] // self.split_k
            l_idx = block_idx[2]
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

            sA = cute_ext.allocate(
                ab_dtype,
                cute.AddressSpace.smem,
                a_smem_layout_staged,
                alignment=_AB_BUFFER_ALIGN_BYTES,
            )
            sB = cute_ext.allocate(
                ab_dtype,
                cute.AddressSpace.smem,
                _sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
                alignment=_AB_BUFFER_ALIGN_BYTES,
            )
            acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
            c_tiler_mn = (self.cta_m, self.cta_n)

            bar_full = cute_ext.allocate(
                Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=_MBARRIER_BYTES
            ).iterator
            bar_empty = cute_ext.allocate(
                Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=_MBARRIER_BYTES
            ).iterator
            bar_tma_epilog = cute_ext.allocate(
                Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES
            ).iterator
            bar_mma_epilog = cute_ext.allocate(
                Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES
            ).iterator
            bar_tmem_alloc = cute_ext.allocate(
                Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES
            ).iterator
            tmem_base_ptr = cute_ext.allocate(
                Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=_TMEM_POINTER_BYTES
            ).iterator
            staging = cute_ext.allocate(
                mC.element_type,
                cute.AddressSpace.smem,
                cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
                alignment=_TRANSPOSE_ALIGN_BYTES,
            )

            if cutlass.const_expr(self.split_k > 1):
                mailbox = cute_ext.allocate(
                    Float32,
                    cute.AddressSpace.smem,
                    cute.make_layout(self.mailbox_elements),
                    alignment=_MAILBOX_ALIGN_BYTES,
                )
                bar_reduce = cute_ext.allocate(
                    Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES
                ).iterator
            else:
                mailbox = sA
                bar_reduce = bar_mma_epilog

            if warp_idx == 0:
                with cute.arch.elect_one():
                    for i in range(stages):
                        cute.arch.mbarrier_init(bar_full + i, 2)
                        cute.arch.mbarrier_init(bar_empty + i, 1)
                    cute.arch.mbarrier_init(bar_tma_epilog, 32)
                    cute.arch.mbarrier_init(bar_mma_epilog, 1)
                    cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                    if cutlass.const_expr(self.split_k > 1):
                        cute.arch.mbarrier_init(bar_reduce, 1)

            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(self.split_k > 1):
                cute.arch.cluster_arrive_relaxed()
            else:
                cute.arch.barrier()

            # Front-heavy K-tile partition supporting both even and uneven split-K:
            # ranks [0, extra) receive base + 1 K-tiles, ranks [extra, split_k) receive base.
            # For split_k == 2: rank 0 gets (total_k_tiles + 1) // 2 starting at 0;
            # rank 1 gets total_k_tiles // 2 starting at (total_k_tiles + 1) // 2
            # (e.g., K=2176 -> 9+8, K=1088 -> 5+4, K=896 -> 4+3, K=640 -> 3+2).
            total_k_tiles = cute.ceil_div(cute.size(mB, mode=[1]), self.cta_k)
            if cutlass.const_expr(self.split_k > 1):
                base_k_tiles = total_k_tiles // self.split_k
                extra_k_tiles = total_k_tiles - base_k_tiles * self.split_k
                k_tile_count = base_k_tiles
                k_tile_start = split_rank * base_k_tiles + extra_k_tiles
                if split_rank < extra_k_tiles:
                    k_tile_count = base_k_tiles + Int32(1)
                    k_tile_start = split_rank * base_k_tiles + split_rank
            else:
                k_tile_count = total_k_tiles
                k_tile_start = Int32(0)

            if cutlass.const_expr(self.split_k > 1):
                cute.arch.cluster_wait()

            gA = cute.local_tile(
                mA,
                cute.slice_(mnk_tiler, (None, 0, None)),
                (None, None, None),
            )
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            if warp_idx == 0:
                cpasync.prefetch_descriptor(tma_atom_a)
                self.dma_warp_a(
                    bar_full,
                    bar_empty,
                    tma_atom_a,
                    tAgA[(None, bidx, None, l_idx)],
                    tAsA,
                    cute.size_in_bytes(
                        ab_dtype,
                        cute.slice_(a_smem_layout_staged, (None, None, None, 0)),
                    ),
                    k_tile_start,
                    k_tile_count,
                )
            elif warp_idx == 1:
                self.dma_warp(
                    bar_full,
                    bar_empty,
                    bar_tma_epilog,
                    cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                    sB,
                    cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                    k_tile_start,
                    k_tile_count,
                    False,
                )
            elif warp_idx == 2:
                self.mma_warp(
                    bar_full,
                    bar_empty,
                    bar_mma_epilog,
                    bar_tmem_alloc,
                    tiled_mma,
                    sA,
                    sB,
                    tmem_base_ptr,
                    acc_layout,
                    self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                    k_tile_count,
                )
            elif warp_idx == 3:
                if cutlass.const_expr(self.prefetch_last):
                    last = k_tile_start + k_tile_count - Int32(1)
                    with cute.arch.elect_one():
                        cute.prefetch(tma_atom_a, tAgA[(None, bidx, last, l_idx)])
            elif warp_idx >= 4:
                self.epilog_warp(
                    bar_tma_epilog,
                    bar_mma_epilog,
                    bar_tmem_alloc,
                    tmem_base_ptr,
                    acc_layout,
                    cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                    mC.iterator.toint(),
                    cute.arch.thread_idx()[0] - 128,
                    mC.element_type,
                    _cutlass_utils.LayoutEnum.from_tensor(mC),
                    mailbox,
                    bar_reduce,
                    split_rank,
                    staging,
                    cute.size(mC, mode=[1]),
                    n_idx,
                    bidx,
                    peer_ptrs,
                    mc_base,
                    flags,
                    rank,
                )

        @cute.experimental.jit
        def dma_warp_a(
            self,
            bar_full,
            bar_empty,
            tma_atom_a: cute.CopyAtom,
            tAgA_slice: cute.Tensor,
            tAsA: cute.Tensor,
            tx_bytes: cutlass.Constexpr,
            k_tile_start: Int32,
            k_tile_count: Int32,
        ):
            stages = self.num_ab_stage
            empty_phase = Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % stages
                _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, tx_bytes)
                cute.copy(
                    tma_atom_a,
                    tAgA_slice[(None, k_tile_start + k_tile)],
                    tAsA[(None, stage)],
                    tma_bar_ptr=bar_full + stage,
                    cache_policy=Int64(_EVICT_FIRST),
                )
                if stage == stages - 1:
                    empty_phase = empty_phase ^ 1
            self._drain_producer(bar_empty, empty_phase, k_tile_count)

        @cute.experimental.jit
        def dma_warp(
            self,
            bar_full,
            bar_empty,
            bar_tma_epilog,
            g_tile: cute.Tensor,
            s_tile: cute.Tensor,
            cta_v_map: cute.Layout,
            k_tile_start: Int32,
            k_tile_count: Int32,
            is_a: cutlass.Constexpr,
        ):
            stages = self.num_ab_stage
            if cutlass.const_expr(not is_a and self.use_pdl):
                cute.arch.griddepcontrol_wait()
                # Release consumer CTAs right after our wait so they become resident and begin
                # polling Lamport slots while this grid executes MMA + push epilogue.
                cute.arch.griddepcontrol_launch_dependents()
            empty_phase = Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % stages
                _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_full + stage,
                        cute.size_in_bytes(
                            s_tile.element_type,
                            cute.slice_(s_tile.layout, (None, None, None, 0)),
                        ),
                    )
                cute_ext.tma_load(
                    g_tile[None, None, k_tile_start + k_tile],
                    s_tile[None, None, None, stage],
                    (bar_full + stage).value,
                    cta_v_map=cta_v_map,
                    tma_operation_type=self.tma_op,
                    update_expect_tx=False,
                )
                if stage == stages - 1:
                    empty_phase = empty_phase ^ 1
            self._drain_producer(bar_empty, empty_phase, k_tile_count)

        @cute.experimental.jit
        def _drain_producer(self, bar_empty, empty_phase: Int32, k_tile_count: Int32):
            stages = self.num_ab_stage
            for tail in cutlass.range(stages, unroll=1):
                stage = (tail + k_tile_count) % stages
                _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
                if stage == stages - 1:
                    empty_phase = empty_phase ^ 1

        @cute.experimental.jit
        def mma_warp(
            self,
            bar_full,
            bar_empty,
            bar_mma_epilog,
            bar_tmem_alloc,
            tiled_mma: cute.TiledMma,
            sA: cute.Tensor,
            sB: cute.Tensor,
            tmem_base_ptr,
            acc_layout: cutlass.Constexpr,
            mma_inst_tile_k: cutlass.Constexpr,
            k_tile_count: Int32,
        ):
            num_tmem_cols = self.num_tmem_cols
            cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
            _prims.tcgen05_fence(_prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

            tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
            accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
            mma_atom = cute.make_mma_atom(tiled_mma.op)
            full_phase = Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.num_ab_stage
                _mbarrier_test_wait_cta(bar_full + stage, full_phase)
                _prims.tcgen05_fence(_prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                for k_block in range(mma_inst_tile_k):
                    mma_atom.set(tcgen05.Field.ACCUMULATE, (k_tile != 0) if k_block == 0 else True)
                    cute_ext.dot(
                        mma_atom,
                        cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                        cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                        accumulator,
                    )
                with cute.arch.elect_one():
                    tcgen05.commit(bar_empty + stage, None, self.cta_group)
                if stage == self.num_ab_stage - 1:
                    full_phase = full_phase ^ 1

            with cute.arch.elect_one():
                tcgen05.commit(bar_mma_epilog, None, self.cta_group)
            _mbarrier_test_wait_cta(bar_tmem_alloc, 0)
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            _mbarrier_test_wait_cta(bar_tmem_alloc, 1)
            _prims.tcgen05_fence(_prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

        @cute.experimental.jit
        def epilog_warp(
            self,
            bar_tma_epilog,
            bar_mma_epilog,
            bar_tmem_alloc,
            tmem_base_ptr,
            acc_layout: cutlass.Constexpr,
            gD_tile: cute.Tensor,
            c_base_addr: Int64,
            epi_tid: Int32,
            c_dtype: cutlass.Constexpr,
            d_layout: cutlass.Constexpr,
            mailbox,
            bar_reduce,
            split_rank: Int32,
            staging: cute.Tensor,
            rows: Int32,
            n_idx: Int32,
            m_idx: Int32,
            peer_ptrs: Int64,
            mc_base: Int64,
            flags: Int64,
            rank: Int32,
        ):
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            _mbarrier_test_wait_cta(bar_tmem_alloc, 0)
            _prims.tcgen05_fence(_prims.Tcgen05Fence.AFTER_THREAD_SYNC)

            acc_view = cute.make_tensor(
                cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
                acc_layout,
            )[((None, None), 0, 0, 0)]

            epi_tile = (self.cta_m, self.cta_n)
            tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
                _sm100_utils.get_tmem_load_op(
                    (self.cta_m, self.cta_n, self.cta_k),
                    d_layout,
                    c_dtype,
                    self.acc_dtype,
                    epi_tile,
                    False,
                ),
                acc_view,
            )
            gD_epi = cute.flat_divide(gD_tile, epi_tile)
            rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
            rAcc = cute_ext.allocate(
                self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32
            )
            rD = cute_ext.allocate(c_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
            thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

            # Hoist PDL wait, rotation state load, and slot address computation ahead of MMA wait.
            chunks_per_token = self.cta_m // 8
            total_chunks = self.cta_n * chunks_per_token
            n_push_iters = (total_chunks + self.epilog_threads - 1) // self.epilog_threads
            dst_addrs = cute.make_rmem_tensor((n_push_iters,), Int64)
            if split_rank == OWNER_RANK:
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                cur, nbytes = Int32(0), Int32(0)
                if cutlass.const_expr(not self.local_output):
                    cur, _d, nbytes, _s = ld_volatile_v4(flags)
                for i in cutlass.range_constexpr(n_push_iters):
                    chunk = epi_tid + Int32(i * self.epilog_threads)
                    token = chunk // Int32(chunks_per_token)
                    column = (chunk - token * Int32(chunks_per_token)) * Int32(8)
                    tok = n_idx * Int32(self.cta_n) + token
                    if chunk < Int32(total_chunks) and tok < rows:
                        if cutlass.const_expr(self.local_output):
                            dst_addrs[i] = (
                                c_base_addr
                                + Int64(
                                    tok * Int32(self.row_stride)
                                    + Int32(self.col_offset)
                                    + m_idx * Int32(self.cta_m)
                                    + column
                                )
                                * 2
                            )
                        else:
                            dst_addrs[i] = push_slot(
                                peer_ptrs,
                                mc_base,
                                cur,
                                nbytes,
                                tok,
                                rank,
                                Int32(self.col_offset) + m_idx * Int32(self.cta_m) + column,
                                self.world,
                                self.row_stride,
                                self.one_shot,
                            )

            _mbarrier_test_wait_cta(bar_mma_epilog, 0)
            _prims.tcgen05_fence(_prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
            cute.arch.fence_view_async_tmem_load()
            _prims.tcgen05_fence(_prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
            cute.arch.mbarrier_arrive(bar_tmem_alloc)

            if cutlass.const_expr(self.split_k > 1):
                assert cute.size(rmem_layout) == self.mailbox_elements // (
                    (self.split_k - 1) * self.epilog_threads
                )
                values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
                values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
                group_stride = cutlass.const_expr(self.epilog_threads * 4)
                if split_rank != OWNER_RANK:
                    for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                        _store_shared_remote_v4(
                            rAcc[value_idx],
                            rAcc[value_idx + 1],
                            rAcc[value_idx + 2],
                            rAcc[value_idx + 3],
                            mailbox.iterator
                            + (split_rank - Int32(1)) * values_per_peer
                            + (value_idx // 4) * group_stride
                            + epi_tid * 4,
                            bar_reduce,
                            Int32(OWNER_RANK),
                        )
                else:
                    if epi_tid == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_reduce, self.expected_transaction_bytes
                        )
                    while mbarrier_test_wait_acquire_cluster(bar_reduce.toint(), Int32(0)) == 0:
                        pass
                    for peer in cutlass.range_constexpr(self.split_k - 1):
                        for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                            partials = _load_shared_f32x4(
                                mailbox.iterator
                                + peer * values_per_peer
                                + (value_idx // 4) * group_stride
                                + epi_tid * 4
                            )
                            for lane_value in cutlass.range_constexpr(4):
                                rAcc[value_idx + lane_value] = (
                                    rAcc[value_idx + lane_value] + partials[lane_value]
                                )

            if split_rank == OWNER_RANK:
                rD.store(rAcc.load().to(c_dtype))
                cute_ext.partition_and_copy(thr_t2r, rD, staging)
                cute.arch.barrier(
                    barrier_id=_EPILOG_BARRIER_ID, number_of_threads=self.epilog_threads
                )
                for i in cutlass.range_constexpr(n_push_iters):
                    chunk = epi_tid + Int32(i * self.epilog_threads)
                    token = chunk // Int32(chunks_per_token)
                    column = (chunk - token * Int32(chunks_per_token)) * Int32(8)
                    tok = n_idx * Int32(self.cta_n) + token
                    if chunk < Int32(total_chunks) and tok < rows:
                        packed = _load_shared_u32x4(
                            staging.iterator + token * Int32(self.cta_m) + column
                        )
                        if cutlass.const_expr(self.local_output):
                            st_v4(
                                dst_addrs[i],
                                sanitize_bf16x2(packed[0]),
                                sanitize_bf16x2(packed[1]),
                                sanitize_bf16x2(packed[2]),
                                sanitize_bf16x2(packed[3]),
                            )
                        else:
                            push_v4(
                                dst_addrs[i],
                                packed[0],
                                packed[1],
                                packed[2],
                                packed[3],
                                self.one_shot,
                            )

    Ml5Bf16ArPushGemm.kernel.set_name_prefix(
        Ml5Bf16ArPushGemm.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )

    @cute.experimental.jit
    def _launch_push_gemm(
        gemm_op: cutlass.Constexpr,
        weight: cute.Tensor,
        tokens: cute.Tensor,
        out: cute.Tensor,
        rows: Int32,
        peer_ptrs: Int64,
        mc_base: Int64,
        flags: Int64,
        rank: Int32,
        hidden_dim: cutlass.Constexpr,
        tokens_row_stride: cutlass.Constexpr,
        stream: _cuda.CUstream,
    ):
        k = cute.size(weight, mode=[1])
        m_a = cute.make_tensor(
            weight.iterator, cute.make_layout((hidden_dim, k, 1), stride=(k, 1, 0))
        )
        m_b = cute.make_tensor(
            tokens.iterator, cute.make_layout((rows, k, 1), stride=(tokens_row_stride, 1, 0))
        )
        m_c = cute.make_tensor(
            out.iterator, cute.make_layout((hidden_dim, rows, 1), stride=(1, hidden_dim, 0))
        )
        gemm_op(m_a, m_b, m_c, peer_ptrs, mc_base, flags, rank, stream)

    def _current_stream(device: Optional[torch.device] = None) -> "_cuda.CUstream":
        if device is None:
            return _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return _cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)

    @functools.cache
    def _compiled_finish(
        world: int,
        width: int,
        one_shot: bool,
        use_pdl: bool,
        device_index: int,
        cpp_one_shot: Optional[bool] = None,
        gather: bool = True,
    ):
        device = torch.device("cuda", device_index)
        kernel = Ml5LamportFinishKernel(world, width, one_shot, use_pdl, cpp_one_shot, gather)
        a = Int64(1 << 20)
        return cute.compile(kernel, a, a, a, a, Int32(1), Int32(0), _current_stream(device))

    @functools.cache
    def _compiled_tail_push(
        world: int,
        width: int,
        col_offset: int,
        row_stride: int,
        one_shot: bool,
        use_pdl: bool,
        device_index: int,
    ):
        device = torch.device("cuda", device_index)
        kernel = Ml5LamportTailPushKernel(
            world=world,
            width=width,
            col_offset=col_offset,
            row_stride=row_stride,
            one_shot=one_shot,
            use_pdl=use_pdl,
        )
        a = Int64(1 << 20)
        return cute.compile(
            kernel, a, Int64(width), a, a, a, Int32(1), Int32(0), _current_stream(device)
        )

    @functools.cache
    def _compiled_push_gemm(
        tactic: Ml5SplitKTactic,
        n: int,
        k: int,
        tokens_row_stride: int,
        world: int,
        one_shot: bool,
        use_pdl: bool,
        device_index: int,
        col_offset: int = 0,
        row_stride: int = ML5_HIDDEN_SIZE,
        local_output: bool = False,
    ):
        device = torch.device("cuda", device_index)
        kernel = Ml5Bf16ArPushGemm(
            tactic=tactic,
            use_pdl=use_pdl,
            hidden_dim=n,
            world=world,
            one_shot=one_shot,
            col_offset=col_offset,
            row_stride=row_stride,
            local_output=local_output,
        )
        weight = torch.empty((n, k), dtype=torch.bfloat16, device=device)
        if tokens_row_stride == k:
            tokens = torch.empty((MAX_M, k), dtype=torch.bfloat16, device=device)
            tokens_arg = from_dlpack(tokens, assumed_align=32).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1)
            )
        else:
            tokens = torch.empty((MAX_M, tokens_row_stride), dtype=torch.bfloat16, device=device)[
                :, :k
            ]
            tokens_arg = from_dlpack(tokens, assumed_align=32).mark_layout_dynamic(leading_dim=1)
        out = (
            torch.empty((MAX_M, row_stride), dtype=torch.bfloat16, device=device)
            if local_output
            else _get_dummy_tiling_buffer(device, torch.bfloat16)
        )
        out_arg = from_dlpack(out, assumed_align=32).mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1)
        )
        return cute_ext.compile(
            _launch_push_gemm,
            kernel,
            from_dlpack(weight, assumed_align=32),
            tokens_arg,
            out_arg,
            Int32(MAX_M),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            n,
            tokens_row_stride,
            _current_stream(device),
        )


# ---------------------------------------------------------------------------
# Runtime launch & fallback wrapper API
# ---------------------------------------------------------------------------


def _tokens_aligned(x: torch.Tensor) -> bool:
    """Whether ``x [M, K]`` is contiguous or a 32-byte-aligned K-major row-strided slice."""
    if x.is_contiguous():
        return True
    return (
        x.stride(1) == 1
        and (x.shape[0] <= 1 or (x.stride(0) >= x.shape[1] and (x.stride(0) * 2) % 32 == 0))
        and x.data_ptr() % 32 == 0
    )


def can_push(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether :func:`run_bf16_gemm_ar_push` serves ``x [M, K] @ weight [N, K]^T``."""
    if not _HAS_CUTEDSL:
        return False
    if not (x.is_cuda and weight.is_cuda):
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if x.dim() != 2 or weight.dim() != 2 or x.shape[1] != weight.shape[1]:
        return False
    if not (_tokens_aligned(x) and weight.is_contiguous()):
        return False
    if x.data_ptr() % 32 != 0 or weight.data_ptr() % 32 != 0:
        return False
    if torch.cuda.get_device_capability(x.device) not in ((10, 0), (10, 3)):
        return False
    return tactic_for(int(x.shape[0]), int(weight.shape[0]), int(weight.shape[1])) is not None


def _run_bf16_projection(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor],
    workspace: Optional[Ml5LamportWorkspace],
    one_shot: bool,
    use_pdl: bool,
    *,
    col_offset: int = 0,
    row_stride: Optional[int] = None,
) -> None:
    if not _HAS_CUTEDSL:
        raise RuntimeError("Ml5Bf16ArPushGemm requires cutlass CuTe-DSL runtime")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    stride = n if row_stride is None else int(row_stride)
    if col_offset < 0 or col_offset % 8 != 0 or stride % 8 != 0 or col_offset + n > stride:
        raise ValueError(
            f"Invalid push slice: col_offset={col_offset}, N={n}, row_stride={stride} "
            "(must be 8-aligned with 0 <= col_offset and col_offset + N <= row_stride)"
        )
    tactic = tactic_for(m, n, k)
    if tactic is None or not 1 <= m <= MAX_M:
        raise ValueError(f"No Ml5Bf16ArPushGemm tactic for M={m}, N={n}, K={k}")
    if workspace is not None:
        _check_workspace_bounds(workspace, m, stride, one_shot)
    elif out is None:
        raise ValueError("out tensor is required when workspace is None (local_output=True)")
    if x.is_contiguous() and x.stride(0) != k:
        x = torch.as_strided(x, (m, k), (k, 1))
    tokens_row_stride = k if x.is_contiguous() else int(x.stride(0))
    dev_idx = 0 if x.device.index is None else int(x.device.index)
    local_output = workspace is None
    compiled = _compiled_push_gemm(
        tactic,
        n,
        k,
        tokens_row_stride,
        1 if local_output else workspace.world,
        bool(one_shot),
        bool(use_pdl),
        dev_idx,
        int(col_offset),
        stride,
        local_output=local_output,
    )
    tokens_arg = (
        from_dlpack(x, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
        if tokens_row_stride == k
        else from_dlpack(x, assumed_align=32).mark_layout_dynamic(leading_dim=1)
    )
    if local_output:
        assert out is not None
        out_tensor = out
    else:
        # Push mode never writes `out` (and `_launch_push_gemm` builds `m_c` directly from
        # `(hidden_dim, rows)`); reuse the cached 64-byte `(2, 16)` dummy buffer (zero per-call alloc).
        out_tensor = _get_dummy_tiling_buffer(x.device, x.dtype)
    out_arg = from_dlpack(out_tensor, assumed_align=32).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1)
    )
    compiled(
        from_dlpack(weight.detach(), assumed_align=32),
        tokens_arg,
        out_arg,
        Int32(m),
        Int64(0 if workspace is None else workspace.peer_ptrs.data_ptr()),
        Int64(0 if workspace is None else workspace.mc_base),
        Int64(0 if workspace is None else workspace.flags.data_ptr()),
        Int32(0 if workspace is None else workspace.rank),
        _current_stream(x.device),
    )


def run_bf16_gemm_ar_push(
    x: torch.Tensor,
    weight: torch.Tensor,
    workspace: Ml5LamportWorkspace,
    one_shot: bool,
    out_shape_ref: Optional[torch.Tensor] = None,
    *,
    use_pdl: Optional[bool] = None,
    col_offset: int = 0,
    row_stride: Optional[int] = None,
) -> None:
    """Push ``x @ weight^T`` directly into MNNVL Lamport slots on ``workspace``.

    ``out_shape_ref`` is optional and never written (push mode reuses a cached 64-byte
    ``(2, 16)`` contiguous dummy buffer with zero per-call GPU allocation).
    For 7168-wide shortcut-MoE boundaries, pass ``col_offset=0, row_stride=7168``.
    """
    pdl = _default_pdl() if use_pdl is None else bool(use_pdl)
    _run_bf16_projection(
        x,
        weight,
        out_shape_ref,
        workspace,
        one_shot,
        pdl,
        col_offset=col_offset,
        row_stride=row_stride,
    )


def run_lamport_tail_push(
    src: torch.Tensor,
    workspace: Ml5LamportWorkspace,
    one_shot: bool,
    *,
    col_offset: int = ML5_HIDDEN_SIZE,
    row_stride: int = ML5_PACKED_WIDTH,
    use_pdl: Optional[bool] = None,
) -> None:
    """Push a ``[T, width]`` BF16 MoE-routed partial into columns ``[col_offset..col_offset+width)``
    of ``workspace`` (default ``[5632..7168)`` inside a 7168-wide row).

    Prepared hook for Phase 2 7168-wide shortcut-MoE integration. Launch Producer 1
    (``run_bf16_gemm_ar_push(..., col_offset=0, row_stride=7168, use_pdl=False)``) followed by
    Producer 2 (``run_lamport_tail_push(routed_partial, ws, one_shot, use_pdl=True)``) and
    Consumer (``ml5_lamport_wide_res_finish(ws, ..., fc2_norm_w=..., use_pdl=True)``) so the
    consumer never starts before both producers pass their PDL wait.
    """
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_lamport_tail_push requires cutlass CuTe-DSL runtime")
    if src.dim() != 2 or not src.is_cuda or src.dtype != torch.bfloat16:
        raise ValueError(
            f"Expected 2D CUDA bfloat16 src [T, width], got {tuple(src.shape)} {src.dtype}"
        )
    if (
        src.stride(1) != 1
        or (src.data_ptr() % 16) != 0
        or (src.shape[0] > 1 and (src.stride(0) * 2) % 16 != 0)
    ):
        raise ValueError(
            "src must have unit inner stride and 16B-aligned base pointer and row stride"
        )
    rows, width = int(src.shape[0]), int(src.shape[1])
    if rows == 0:
        return
    if rows > MAX_M:
        raise ValueError(f"run_lamport_tail_push supports T <= {MAX_M}, got T={rows}")
    if col_offset < 0 or col_offset % 8 != 0 or width % 8 != 0 or col_offset + width > row_stride:
        raise ValueError(
            f"Invalid tail push slice: col_offset={col_offset}, width={width}, row_stride={row_stride}"
        )
    _check_workspace_bounds(workspace, rows, row_stride, one_shot)
    pdl = _default_pdl() if use_pdl is None else bool(use_pdl)
    dev_idx = 0 if src.device.index is None else int(src.device.index)
    _compiled_tail_push(
        workspace.world,
        width,
        int(col_offset),
        int(row_stride),
        bool(one_shot),
        pdl,
        dev_idx,
    )(
        Int64(src.data_ptr()),
        Int64(src.stride(0)),
        Int64(workspace.peer_ptrs.data_ptr()),
        Int64(workspace.mc_base),
        Int64(workspace.flags.data_ptr()),
        Int32(rows),
        Int32(workspace.rank),
        _current_stream(src.device),
    )


def build_lamport_tail_push_spec(
    workspace: Ml5LamportWorkspace,
    one_shot: bool,
    *,
    col_offset: int = ML5_HIDDEN_SIZE,
    row_stride: int = ML5_PACKED_WIDTH,
    use_pdl: Optional[bool] = None,
) -> dict[str, Any]:
    """Build validated descriptor for SM103 fused ``MoeFinalizeFp32 + LamportTailPush``."""
    pdl = _default_pdl() if use_pdl is None else bool(use_pdl)
    return {
        "workspace": workspace,
        "one_shot": bool(one_shot),
        "col_offset": int(col_offset),
        "row_stride": int(row_stride),
        "use_pdl": pdl,
    }


def run_bf16_gemm_local(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    col_offset: int = 0,
    row_stride: Optional[int] = None,
) -> None:
    """Run :class:`Ml5Bf16ArPushGemm` writing sanitized BF16 output to rank-local ``out``."""
    stride = int(weight.shape[0]) if row_stride is None else int(row_stride)
    if (
        not can_push(x, weight)
        or weight.device != x.device
        or out.device != x.device
        or out.dtype != x.dtype
        or out.shape[0] != x.shape[0]
        or out.shape[1] != stride
        or not out.is_contiguous()
        or (x.data_ptr() | weight.data_ptr() | out.data_ptr()) % 32 != 0
    ):
        raise ValueError("Expected supported BF16 projection and 32B-aligned contiguous local out")
    _run_bf16_projection(
        x,
        weight,
        out,
        None,
        False,
        False,
        col_offset=col_offset,
        row_stride=stride,
    )


def run_lamport_finish(
    ws: Ml5LamportWorkspace,
    out: torch.Tensor,
    one_shot: bool,
    *,
    use_pdl: Optional[bool] = None,
    cpp_one_shot: Optional[bool] = None,
) -> torch.Tensor:
    """Finish a pushed MNNVL all-reduce into contiguous BF16 ``out [m, width]``."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_lamport_finish requires cutlass CuTe-DSL runtime")
    m, width = int(out.shape[0]), int(out.shape[1])
    _check_workspace_bounds(ws, m, width, one_shot)
    pdl = _default_pdl() if use_pdl is None else bool(use_pdl)
    dev_idx = 0 if out.device.index is None else int(out.device.index)
    _compiled_finish(ws.world, width, bool(one_shot), pdl, dev_idx, cpp_one_shot, True)(
        Int64(ws.uc_local),
        Int64(ws.mc_base),
        Int64(ws.flags.data_ptr()),
        Int64(out.data_ptr()),
        Int32(m),
        Int32(ws.rank),
        _current_stream(out.device),
    )
    return out


def run_lamport_finish_in_place(
    ws: Ml5LamportWorkspace,
    num_tokens: int,
    width: int,
    *,
    use_pdl: Optional[bool] = None,
    cpp_one_shot: bool = False,
) -> None:
    """Two-shot finish without gather: leaves broadcast rows in ``ws`` for :func:`poll_result_v4`."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_lamport_finish_in_place requires cutlass CuTe-DSL runtime")
    _check_workspace_bounds(ws, num_tokens, width, False)
    pdl = _default_pdl() if use_pdl is None else bool(use_pdl)
    dev_idx = 0 if ws.flags.device.index is None else int(ws.flags.device.index)
    _compiled_finish(ws.world, width, False, pdl, dev_idx, bool(cpp_one_shot), False)(
        Int64(ws.uc_local),
        Int64(ws.mc_base),
        Int64(ws.flags.data_ptr()),
        Int64(0),
        Int32(num_tokens),
        Int32(ws.rank),
        _current_stream(ws.flags.device),
    )


def _fallback_linear(
    x: torch.Tensor, weight: torch.Tensor, weight_t: Optional[torch.Tensor] = None
) -> torch.Tensor:
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[0]), dtype=x.dtype)
    if (
        x.is_cuda
        and weight.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        return cublas_mm(x, weight.t() if weight_t is None else weight_t)
    return torch.nn.functional.linear(x, weight)


def ml5_lamport_push_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    mapping: Any = None,
    mnnvl_allreduce: Any = None,
    tp_reduce_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    weight_t: Optional[torch.Tensor] = None,
    use_pdl: Optional[bool] = None,
    col_offset: int = 0,
    row_stride: Optional[int] = None,
    finish: bool = True,
    force_one_shot: Optional[bool] = None,
) -> tuple[Optional[torch.Tensor], Optional[Ml5LamportWorkspace], bool]:
    """Run row-parallel BF16 GEMM + MNNVL Lamport push (and optional finish) with safe fallback.

    Env toggle: ``sm103_tep_lamport`` (default ON; set ``0`` to force fallback).

    All argument invariants (``finish`` / ``col_offset`` / ``row_stride`` bounds and alignment)
    are validated BEFORE launching any push kernel so an invalid call can never poison the shared
    MNNVL workspace.

    Returns ``(result_or_None, workspace_or_None, used_one_shot)``:
      - When ``finish=False`` and the Lamport push path is active: pushes ``x @ weight.T`` into
        the shared MNNVL workspace with zero temporary output allocation and returns
        ``(None, workspace, one_shot)`` so the caller can immediately launch
        :func:`ml5_lamport_wide_res_finish` as the PDL consumer.
      - When ``finish=True`` and the Lamport push path is active: runs push + standalone finish
        and returns ``(reduced_tensor, workspace, one_shot)``.
      - When fallback is taken (``T > 96``, ``T == 0``, non-MNNVL, CPU, ``tp_size <= 1``,
        unsupported shape, or ``sm103_tep_lamport``): runs ``cublas_mm`` (or CPU
        ``F.linear``) + ``mnnvl_allreduce`` / ``tp_reduce_fn`` (when ``finish=True``) and returns
        ``(tensor, None, False)``.
    """
    rows = int(x.shape[0])
    out_features = int(weight.shape[0])
    stride = out_features if row_stride is None else int(row_stride)

    # Validate finish / col_offset / row_stride strictly BEFORE launching any GPU kernel or
    # touching the shared MNNVL Lamport workspace (prevents poisoning `cur` without rotating flags).
    if col_offset < 0 or stride < out_features or col_offset + out_features > stride:
        raise ValueError(
            f"Invalid slice: col_offset={col_offset} + N={out_features} exceeds row_stride={stride}"
        )
    if col_offset % 8 != 0 or stride % 8 != 0:
        raise ValueError(
            f"col_offset={col_offset} and row_stride={stride} must both be multiples of 8"
        )
    if finish and (col_offset != 0 or stride != out_features):
        raise ValueError(
            "finish=True with col_offset != 0 or row_stride != N requires a fused 7168-wide consumer"
        )

    if rows == 0:
        return x.new_empty((0, out_features), dtype=x.dtype), None, False

    tp_size = int(getattr(mapping, "tp_size", 1)) if mapping is not None else 1
    can_use_lamport = (
        lamport_fused_enabled()
        and mnnvl_allreduce is not None
        and mapping is not None
        and tp_size > 1
        and rows <= MAX_M
        and can_push(x, weight)
    )

    if can_use_lamport:
        thresh = _engine_one_shot_threshold_bytes()
        cpp_one_shot = one_shot_for(rows, stride, tp_size, thresh)
        if force_one_shot is not None:
            use_one_shot = bool(force_one_shot)
        else:
            use_one_shot = cpp_one_shot or (not finish and rows <= fused_one_shot_max_rows(tp_size))
        ws = get_ml5_lamport_workspace(mapping, rows, stride, use_one_shot, dtype=x.dtype)
        out_buf = (
            torch.empty((rows, out_features), dtype=x.dtype, device=x.device) if finish else None
        )
        run_bf16_gemm_ar_push(
            x,
            weight,
            ws,
            use_one_shot,
            out_buf,
            use_pdl=use_pdl,
            col_offset=col_offset,
            row_stride=stride,
        )
        if not finish:
            return None, ws, use_one_shot
        assert out_buf is not None
        reduced = run_lamport_finish(
            ws, out_buf, use_one_shot, use_pdl=use_pdl, cpp_one_shot=cpp_one_shot
        )
        return reduced, ws, use_one_shot

    # Clean fallback path: cublas_mm + MNNVLAllReduce / tp_reduce_fn.
    partial = _fallback_linear(x, weight, weight_t=weight_t)
    if not finish or tp_size <= 1:
        return partial, None, False
    if mnnvl_allreduce is not None:
        from tensorrt_llm._torch.distributed.ops import AllReduceParams
        from tensorrt_llm.functional import AllReduceFusionOp

        reduced = mnnvl_allreduce(
            partial.contiguous(),
            AllReduceParams(
                fusion_op=AllReduceFusionOp.NONE,
                trigger_completion_at_end=False,
            ),
        )
        if reduced is not None:
            return reduced, None, False
    if tp_reduce_fn is not None:
        return tp_reduce_fn(partial), None, False
    return partial, None, False


__all__ = [
    "DEFAULT_ONE_SHOT_MAX_BYTES",
    "FINISH_THREADS",
    "FLAG_ARRIVALS",
    "FUSED_ONE_SHOT_MAX_ROWS",
    "LAMPORT_SENTINEL_U32",
    "MAX_M",
    "ML5_HIDDEN_SIZE",
    "ML5_LATENT_SIZE",
    "ML5_PACKED_WIDTH",
    "NUM_BUFFERS",
    "OWNER_RANK",
    "Ml5LamportWorkspace",
    "Ml5SplitKTactic",
    "build_lamport_tail_push_spec",
    "can_push",
    "fused_one_shot_max_rows",
    "get_ml5_lamport_workspace",
    "lamport_finish_opt_enabled",
    "lamport_fused_enabled",
    "lamport_next_flags",
    "lamport_push_slot_offset_bytes",
    "lamport_reduce_slots_ref",
    "lamport_stage_offset_bytes",
    "max_prescale_bytes",
    "ml5_lamport_push_mm",
    "one_shot_for",
    "prescale_ml5_lamport_workspace",
    "reduce_chunk",
    "required_bytes",
    "run_bf16_gemm_ar_push",
    "run_bf16_gemm_local",
    "run_lamport_finish",
    "run_lamport_finish_in_place",
    "run_lamport_tail_push",
    "sanitize_bf16_tensor_cpu",
    "sanitize_bf16_u16_scalar",
    "sanitize_bf16_u32_word",
    "tactic_for",
    "arpush_splitk_k_slice",
    "tep_arpush_uneven_splitk_enabled",
    "tep_decode_fusions_enabled",
    "two_shot_token_order",
]
if _HAS_CUTEDSL:
    __all__.extend(
        [
            "Ml5Bf16ArPushGemm",
            "Ml5LamportFinishKernel",
            "Ml5LamportTailPushKernel",
            "acc_bf16x2",
            "add_f32",
            "arrive_count",
            "arrive_finish",
            "arrive_rotate",
            "arrivals_addr",
            "clean4",
            "clear_dirty_stages",
            "clear_stage",
            "finish_two_shot_v4",
            "griddepcontrol_launch_dependents",
            "griddepcontrol_wait",
            "lamport_state",
            "ld_acquire_u32",
            "ld_nc_u64",
            "ld_v4",
            "ld_volatile_v4",
            "multimem_st_v4",
            "pack_bf16x2",
            "poll_reduce_v4",
            "poll_result_v4",
            "poll_slot_v4_asm",
            "poll_v4",
            "push_slot",
            "push_v4",
            "red_release_add",
            "sanitize_bf16x2",
            "st_sentinel_v4",
            "st_u32",
            "st_v4",
            "stage_addr",
            "two_shot_token",
        ]
    )


# ---------------------------------------------------------------------------
# SM103: Re-export W8A16 MXFP8 Lamport Push-GEMM & 1-Launch Wide-Res Fusion
