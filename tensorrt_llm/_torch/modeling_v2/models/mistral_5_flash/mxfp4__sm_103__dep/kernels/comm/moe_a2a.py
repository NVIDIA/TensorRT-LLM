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
"""SM103 DEP one-sided NVLink/MNNVL MXFP8 MoE all-to-all workspace & PTX helpers (SM103 + SM103).

Self-contained inside ``mxfp4__sm_103__dep/`` (zero cross-family imports). Serves pure expert
parallelism over the attention-DP TP group (``2 <= W <= 16``, ``512 % W == 0``, i.e. DEP2 / DEP4
/ DEP8 / DEP16) on SM100 / SM103 with MNNVL peer mappings:

Mistral 5 Flash geometry:
  - Latent hidden size: ``L = 1536`` (``96 x 16B`` MXFP8 E4M3 vectors; ``HJ = ceil(96 / 32) = 3``)
  - Scale row bytes: ``SF_BYTES = 48`` (``1536 // 32``, ``3 x 16B`` UE8M0 vectors)
  - Routed experts: ``NUM_EXPERTS = 512`` (exact power-of-two ``EPR = 512 // W`` -> bit-shift!)
  - Top-K: ``TOP_K_ACTUAL = 10``, padded to ``TOP_K_PAD = 12`` (``48 B = 3 x 16B`` int32 vectors)
  - **ZERO dispatch weight bytes**: ``Ml5EpCombineReduceKernel`` executes on the token's owner
    rank and reads local FP32 ``topk_weights_pad [T_rank, 12]`` directly, saving 48 B/row of HBM
    and NVLink metadata traffic (``SV + IV = 6 <= 32`` warp lanes).
  - Combine slot buffer:
    * **BF16 mode** (``combine_mxfp8=False``): ``[tmax, 10, 1536]`` BF16 = ``30,720 B/tok``
      (``3,072 B/slot``).
    * **MXFP8 mode** (SM103, ``combine_mxfp8=True``, default ON): each slot stores
      ``1,536 B`` E4M3 data + ``48 B`` UE8M0 scales = ``1,584 B/slot`` (``15,840 B/tok`` —
      **1.94x less** Combine NVLink unicast traffic & owner HBM bandwidth, 16-byte aligned!) in
      split ``slots_fp8 [tmax, 10, 1536]`` + ``slots_sf [tmax, 10, 48]`` regions inside
      ``offsets[3]`` (with ``slots_sf_off = round_up(tmax * 10 * 1536, 65536)`` relative to
      ``slot_off``).

Per-rank symmetric HBM footprint (flags 256 KiB + 64 KiB aligned receive/slot regions):
  - BF16 slots:  DEP4 ``tmax=512`` ~18.4 MiB | DEP4 ``tmax=1024`` ~36.6 MiB | DEP8 ``tmax=512`` ~21.6 MiB | DEP16
  ``tmax=512`` ~28.0 MiB
  - MXFP8 slots: DEP4 ``tmax=512`` ~11.1 MiB | DEP4 ``tmax=1024`` ~22.1 MiB | DEP8 ``tmax=512`` ~14.4 MiB | DEP16
  ``tmax=512`` ~20.8 MiB
"""

from __future__ import annotations

from typing import Any

import torch

from tensorrt_llm._torch.distributed import ops as _dist_ops
from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import register_moe_comm_timeout_proxy
from tensorrt_llm.mapping import Mapping

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    Float32 = None  # type: ignore[assignment]
    Int32 = None  # type: ignore[assignment]
    Int64 = None  # type: ignore[assignment]
    llvm = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]

    def dsl_user_op(fn: Any) -> Any:  # type: ignore[misc]
        return fn

    _HAS_CUTEDSL = False


# ---------------------------------------------------------------------------
# Mistral 5 Flash A2A Geometry & Control Flag Layout
# ---------------------------------------------------------------------------

#: Mistral 5 Flash routed-expert geometry.
ML5_NUM_EXPERTS = 512
ML5_LATENT_HIDDEN = 1536
ML5_MX_BLOCK_SIZE = 32
ML5_SF_BYTES = ML5_LATENT_HIDDEN // ML5_MX_BLOCK_SIZE  # 48 B (3 x 16B)
ML5_TOP_K_ACTUAL = 10
ML5_TOP_K_PAD = 12
ML5_IDS_BYTES = ML5_TOP_K_PAD * 4  # 48 B (3 x 16B)
#: Zero dispatch weight bytes — FP32 routing weights stay local on the owner rank.
ML5_WEIGHT_BYTES = 0
#: Combine slot row bytes per token in BF16 mode (10 real slots * 1536 BF16 * 2 B = 30,720 B/tok).
ML5_SLOT_BYTES_PER_TOKEN = ML5_TOP_K_ACTUAL * ML5_LATENT_HIDDEN * 2
#: Combine slot bytes per expert slot in SM103 MXFP8 mode (1536 E4M3 + 48 UE8M0 = 1,584 B/slot).
ML5_MXFP8_SLOT_ROW_BYTES = ML5_LATENT_HIDDEN + ML5_SF_BYTES  # 1,584 B (16B-aligned)
#: Combine slot bytes per token in SM103 MXFP8 mode (10 real slots * 1,584 B = 15,840 B/tok; 1.94x reduction).
ML5_MXFP8_SLOT_BYTES_PER_TOKEN = ML5_TOP_K_ACTUAL * ML5_MXFP8_SLOT_ROW_BYTES  # 15,840 B/tok

DEFAULT_DEP_EP_A2A_V2_MAX_EP = 8


def dep_combine_mxfp8_enabled() -> bool:
    """Return False (BF16 FC2-Push Combine A2A is the certified lossless SM103 DEP path)."""
    return False


def dep_ep_a2a_v2_max_ep() -> int:
    """Return max ``ep_size`` eligible for v2 high-SOL DEP MNNVL EP dispatch (``8``)."""
    return DEFAULT_DEP_EP_A2A_V2_MAX_EP


def dep_ep_a2a_v2_enabled(
    ep_size: int | None = None,
    *,
    default: bool = True,
) -> bool:
    """Return True for ``ep_size <= DEFAULT_DEP_EP_A2A_V2_MAX_EP`` (DEP2/DEP4/DEP8)."""
    if not default:
        return False
    if ep_size is not None and int(ep_size) > DEFAULT_DEP_EP_A2A_V2_MAX_EP:
        return False
    return True


#: Largest EP group size served by the ML5 one-sided push A2A kernels (DEP2 / DEP4 / DEP8 / DEP16).
MAX_WORLD = 16
#: Bytes reserved at the start of the symmetric workspace for flags and counters (256 KiB).
FLAGS_BYTES = 256 * 1024

#: Cache-line-isolated control words (uint32 word offsets, spaced >= 32 words = 128 B apart):
#: - DEPOCH: dispatch monotonically increasing epoch counter
#: - DCOUNT: dispatch CTA arrival counter
#: - DFLAGS[0..15]: per-sender dispatch completion epoch flags
#: - CALL_WORD: fused FC2-push monotonically increasing epoch counter
#: - CTA_COUNT_WORD: fused FC2-push CTA arrival counter
#: - _TIMEOUT_WORD: aligned int64 timeout budget in nanoseconds (registered with timeout guard)
#: - DONE_FLAGS[r * FLAG_STRIDE]: per-sender FC2-push completion epoch flags (128B-spaced per rank)
DEPOCH = 0
DCOUNT = 32
DFLAGS = 64
CALL_WORD = 128
CTA_COUNT_WORD = 160
_TIMEOUT_WORD = 192
DONE_FLAGS = 256
FLAG_STRIDE = 32

assert DFLAGS + MAX_WORLD <= CALL_WORD
assert _TIMEOUT_WORD % 2 == 0 and _TIMEOUT_WORD + 2 <= DONE_FLAGS
assert (DONE_FLAGS + MAX_WORLD * FLAG_STRIDE) * 4 <= FLAGS_BYTES


def round_up(x: int, align: int) -> int:
    """Round ``x`` up to a multiple of ``align``."""
    return ((x + align - 1) // align) * align


def compute_mxfp8_slot_offsets(
    max_tokens_per_rank: int,
    *,
    hidden_bytes: int = ML5_LATENT_HIDDEN,
    sf_bytes: int = ML5_SF_BYTES,
    top_k_actual: int = ML5_TOP_K_ACTUAL,
) -> tuple[int, int]:
    """Compute ``(sf_rel_off, total_slot_bytes)`` for SM103 MXFP8 combine slots.

    Inside ``offsets[3]`` (64 KiB aligned), stores:
      - ``slots_fp8 [tmax, top_k_actual, hidden]`` E4M3 starting at ``+0``
      - ``slots_sf  [tmax, top_k_actual, sf_bytes]`` uint8 UE8M0 starting at ``+sf_rel_off``
        (64 KiB aligned so every row's 48 B scale vector starts 16-byte aligned).
    """
    if max_tokens_per_rank <= 0:
        raise ValueError(f"max_tokens_per_rank must be positive, got {max_tokens_per_rank}")
    if hidden_bytes <= 0 or hidden_bytes % 32 != 0:
        raise ValueError(f"hidden_bytes={hidden_bytes} must be a positive multiple of 32")
    if sf_bytes <= 0 or sf_bytes % 16 != 0:
        raise ValueError(f"sf_bytes={sf_bytes} must be a positive multiple of 16")
    if top_k_actual <= 0:
        raise ValueError(f"top_k_actual={top_k_actual} must be positive")
    align = 1 << 16
    fp8_bytes = max_tokens_per_rank * top_k_actual * hidden_bytes
    sf_rel_off = round_up(fp8_bytes, align)
    sf_total = max_tokens_per_rank * top_k_actual * sf_bytes
    total_slot_bytes = sf_rel_off + round_up(sf_total, align)
    return sf_rel_off, total_slot_bytes


def compute_workspace_layout(
    world: int,
    max_tokens_per_rank: int,
    *,
    hidden_bytes: int = ML5_LATENT_HIDDEN,
    sf_bytes: int = ML5_SF_BYTES,
    top_k_pad: int = ML5_TOP_K_PAD,
    top_k_actual: int = ML5_TOP_K_ACTUAL,
    slot_elem_bytes: int = 2,
    combine_mxfp8: bool = False,
) -> tuple[tuple[int, int, int, int], int]:
    """Compute 64 KiB-aligned workspace region offsets and total byte size per rank.

    Regions (0-indexed in ``offsets``):
      - ``offsets[0]``: ``recv_xq  [W * tmax, hidden_bytes]`` (MXFP8 E4M3 activations)
      - ``offsets[1]``: ``recv_xsf [W * tmax, sf_bytes]`` (UE8M0 scales)
      - ``offsets[2]``: ``recv_ids [W * tmax, top_k_pad]`` int32 (padded expert ids)
      - ``offsets[3]``: combine push slots:
        * When ``combine_mxfp8=False`` (BF16 default for backward-compatible sizing API):
          ``slots [tmax, top_k_actual, hidden]`` BF16 = ``tmax * top_k_actual * hidden * 2`` B.
        * When ``combine_mxfp8=True`` (SM103 MXFP8 slots):
          ``slots_fp8 [tmax, top_k_actual, hidden]`` E4M3 + 64 KiB-aligned
          ``slots_sf [tmax, top_k_actual, sf_bytes]`` UE8M0 (~1.94x smaller slot footprint!).

    Notice: NO ``recv_wts`` buffer is allocated (0 bytes), and the combine slot buffer holds
    ONLY ``tmax * top_k_actual`` slots (NOT ``W * tmax`` and NOT ``top_k_pad``!).
    """
    if not (2 <= world <= MAX_WORLD):
        raise ValueError(f"world={world} outside supported range [2, {MAX_WORLD}]")
    if max_tokens_per_rank <= 0:
        raise ValueError(f"max_tokens_per_rank must be positive, got {max_tokens_per_rank}")
    ids_bytes = top_k_pad * 4
    for name, b in (
        ("hidden_bytes", hidden_bytes),
        ("sf_bytes", sf_bytes),
        ("ids_bytes", ids_bytes),
    ):
        if b <= 0 or b % 16 != 0:
            raise ValueError(f"{name}={b} must be a positive multiple of 16")
    if top_k_actual <= 0 or top_k_actual > top_k_pad:
        raise ValueError(f"top_k_actual={top_k_actual} must be in [1, {top_k_pad}]")
    if (hidden_bytes * slot_elem_bytes) % 16 != 0:
        raise ValueError("combine slot row byte width must be 16-byte aligned")

    rows = world * max_tokens_per_rank
    align = 1 << 16  # 64 KiB region alignment
    off_xq = FLAGS_BYTES
    off_xsf = off_xq + round_up(rows * hidden_bytes, align)
    off_ids = off_xsf + round_up(rows * sf_bytes, align)
    off_slots = off_ids + round_up(rows * ids_bytes, align)
    if combine_mxfp8:
        _, slot_region_bytes = compute_mxfp8_slot_offsets(
            max_tokens_per_rank,
            hidden_bytes=hidden_bytes,
            sf_bytes=sf_bytes,
            top_k_actual=top_k_actual,
        )
        total_bytes = off_slots + slot_region_bytes
    else:
        slot_bytes = max_tokens_per_rank * top_k_actual * hidden_bytes * slot_elem_bytes
        total_bytes = off_slots + round_up(slot_bytes, align)
    return (off_xq, off_xsf, off_ids, off_slots), total_bytes


# ---------------------------------------------------------------------------
# Self-Contained Inline PTX Helpers (CuTe-DSL, SM100 / SM103)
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

    def _lv(v, *, loc=None, ip=None):
        return Int64(v).ir_value(loc=loc, ip=ip)

    def _iv(v, *, loc=None, ip=None):
        return Int32(v).ir_value(loc=loc, ip=ip)

    def _v4(text, addr, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [_lv(addr, loc=loc, ip=ip)],
            text,
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def ld_v4(addr, *, loc=None, ip=None):
        """16-byte global load from local memory with no concurrent peer writer."""
        return _v4("ld.global.v4.b32 {$0, $1, $2, $3}, [$4];", addr, loc=loc, ip=ip)

    @dsl_user_op
    def ld_cs_v4(addr, *, loc=None, ip=None):
        """16-byte streaming evict-first global load (``LDG.E.EF.128``) for zero-pollution A2A."""
        return _v4("ld.global.cs.v4.b32 {$0, $1, $2, $3}, [$4];", addr, loc=loc, ip=ip)

    @dsl_user_op
    def ld_nc_v4(addr, *, loc=None, ip=None):
        """16-byte read-only global load (local routing metadata / FP32 weights)."""
        return _v4("ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];", addr, loc=loc, ip=ip)

    @dsl_user_op
    def ld_cg_v4(addr, *, loc=None, ip=None):
        """16-byte global load bypassing L1 (data written by peers via unicast NVLink stores)."""
        return _v4("ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", addr, loc=loc, ip=ip)

    @dsl_user_op
    def ld_cg_v2(addr, *, loc=None, ip=None):
        """8-byte global load bypassing L1 (8 E4M3 bytes written by peers via NVLink stores)."""
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 2),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.global.cg.v2.b32 {$0, $1}, [$2];",
            "=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return (
            Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def ld_cg_u8(addr, *, loc=None, ip=None):
        """1-byte global load bypassing L1 (peer-written UE8M0 scale byte)."""
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.global.cg.u8 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_v4(addr, w0, w1, w2, w3, *, loc=None, ip=None):
        """16-byte global store (local or unicast peer mapping)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip)] + [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_cs_v4(addr, w0, w1, w2, w3, *, loc=None, ip=None):
        """16-byte streaming evict-first global store (``STG.E.EF.128``) for NVLink5 peer push."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip)] + [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "st.global.cs.v4.b32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_release_sys_u32(addr, value, *, loc=None, ip=None):
        """System-scope release 32-bit global store (``STG.E.STRONG.SYS``) for epoch flags."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
            "st.release.sys.global.u32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_relaxed_gpu_u32(addr, value, *, loc=None, ip=None):
        """GPU-scope relaxed 32-bit global store for rank-local counters/epochs (0 sys fence!)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
            "st.relaxed.gpu.global.u32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def shfl_down_b32(val, delta, *, loc=None, ip=None):
        """Warp shuffle-down of 32-bit word for 128-bit E4M3 store coalescing."""
        return Int32(
            _asm(
                T.i32(),
                [_iv(val, loc=loc, ip=ip), _iv(delta, loc=loc, ip=ip)],
                "shfl.sync.down.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def nanosleep_u32(ns, *, loc=None, ip=None):
        """Short PTX nanosleep backoff to avoid NVLink5 spin-wait saturation."""
        _asm(None, [_iv(ns, loc=loc, ip=ip)], "nanosleep.u32 $0;", "r", loc=loc, ip=ip)

    @dsl_user_op
    def warp_or_i32(val, *, loc=None, ip=None):
        """Full-warp butterfly bitwise OR of 32-bit integer mask."""
        return Int32(
            _asm(
                T.i32(),
                [_iv(val, loc=loc, ip=ip)],
                "{\n.reg .b32 x, p;\nmov.b32 x, $1;\n"
                "shfl.sync.bfly.b32 p, x, 16, 0x1f, 0xffffffff;\nor.b32 x, x, p;\n"
                "shfl.sync.bfly.b32 p, x, 8, 0x1f, 0xffffffff;\nor.b32 x, x, p;\n"
                "shfl.sync.bfly.b32 p, x, 4, 0x1f, 0xffffffff;\nor.b32 x, x, p;\n"
                "shfl.sync.bfly.b32 p, x, 2, 0x1f, 0xffffffff;\nor.b32 x, x, p;\n"
                "shfl.sync.bfly.b32 p, x, 1, 0x1f, 0xffffffff;\nor.b32 x, x, p;\n"
                "mov.b32 $0, x;\n}",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def warp_any_nonzero(val, *, loc=None, ip=None):
        """Return 1 if any lane in warp has ``val != 0``, else 0."""
        return Int32(
            _asm(
                T.i32(),
                [_iv(val, loc=loc, ip=ip)],
                "{\n.reg .pred p, q;\nsetp.ne.u32 p, $1, 0;\n"
                "vote.sync.any.pred q, p, 0xffffffff;\nselp.u32 $0, 1, 0, q;\n}",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_v2(addr, w0, w1, *, loc=None, ip=None):
        """8-byte global store (8 E4M3 bytes)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(w0, loc=loc, ip=ip), _iv(w1, loc=loc, ip=ip)],
            "st.global.v2.b32 [$0], {$1, $2};",
            "l,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_u32(addr, w0, *, loc=None, ip=None):
        """4-byte global store (4 packed UE8M0 scale bytes in 128x4 layout)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(w0, loc=loc, ip=ip)],
            "st.global.u32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_u8(addr, v, *, loc=None, ip=None):
        """1-byte global store (peer unicast UE8M0 scale byte)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(v, loc=loc, ip=ip)],
            "st.global.u8 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_b32(addr, *, loc=None, ip=None):
        """4-byte global load (device real_rows word)."""
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.global.b32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_nc_u64(addr, *, loc=None, ip=None):
        """Read-only 64-bit global load (peer base pointer table / timeout budget)."""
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
    def ld_relaxed_u32(addr, *, loc=None, ip=None):
        """GPU-scope relaxed 32-bit global load (local epoch counter)."""
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.relaxed.gpu.global.u32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_acquire_sys_u32(addr, *, loc=None, ip=None):
        """System-scope acquire 32-bit global load (polling peer completion flags)."""
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.acquire.sys.global.u32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_relaxed_u32(addr, value, *, loc=None, ip=None):
        """System-scope relaxed 32-bit global store (publishing epoch flags)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
            "st.relaxed.sys.global.u32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def atom_add_acq_rel_gpu(addr, value, *, loc=None, ip=None):
        """GPU-scope acq_rel atomic add for CTA grid arrival synchronization."""
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
                "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
                "=r,l,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def fence_acq_rel_sys(*, loc=None, ip=None):
        """System-scope acquire-release fence ordering peer stores before flag publication."""
        _asm(None, [], "fence.acq_rel.sys;", "", loc=loc, ip=ip)

    @dsl_user_op
    def pack_bf16x2(lo, hi, *, loc=None, ip=None):
        """Round two FP32 values to BF16 (nearest even), ``lo`` in the low half."""
        return Int32(
            _asm(
                T.i32(),
                [
                    Float32(lo).ir_value(loc=loc, ip=ip),
                    Float32(hi).ir_value(loc=loc, ip=ip),
                ],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def round_bf16_f32(a, *, loc=None, ip=None):
        """``float(bf16_rn(a))`` matching PyTorch ``.to(torch.bfloat16).float()``."""
        return Float32(
            _asm(
                T.f32(),
                [Float32(a).ir_value(loc=loc, ip=ip)],
                "{\n.reg .b16 t;\ncvt.rn.bf16.f32 t, $1;\ncvt.f32.bf16 $0, t;\n}",
                "=f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def abs_f32(a, *, loc=None, ip=None):
        """``abs.f32``."""
        return Float32(
            _asm(
                T.f32(),
                [Float32(a).ir_value(loc=loc, ip=ip)],
                "abs.f32 $0, $1;",
                "=f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ue8m0_to_f32(eb, *, loc=None, ip=None):
        """Decode UE8M0 byte ``eb in [0, 254]`` to exact FP32 ``2^(eb - 127)`` (``0 -> 2^-127``)."""
        return Float32(
            _asm(
                T.f32(),
                [_iv(eb, loc=loc, ip=ip)],
                "{\n.reg .b32 bits;\n.reg .pred pz;\n"
                "setp.eq.u32 pz, $1, 0;\n"
                "shl.b32 bits, $1, 23;\n"
                "selp.b32 bits, 0x00400000, bits, pz;\n"
                "mov.b32 $0, bits;\n}",
                "=f,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def unpack_e4m3x4_to_f32(word, *, loc=None, ip=None):
        """Unpack 4 packed ``float8_e4m3fn`` bytes (little-endian) to 4 FP32 values via SM100+ PTX."""
        res = _asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [_iv(word, loc=loc, ip=ip)],
            "{\n.reg .b16 lo16, hi16, f0, f1, f2, f3;\n"
            ".reg .b32 lo_h2, hi_h2;\n"
            "mov.b32 {lo16, hi16}, $4;\n"
            "cvt.rn.f16x2.e4m3x2 lo_h2, lo16;\n"
            "cvt.rn.f16x2.e4m3x2 hi_h2, hi16;\n"
            "mov.b32 {f0, f1}, lo_h2;\n"
            "mov.b32 {f2, f3}, hi_h2;\n"
            "cvt.f32.f16 $0, f0;\n"
            "cvt.f32.f16 $1, f1;\n"
            "cvt.f32.f16 $2, f2;\n"
            "cvt.f32.f16 $3, f3;\n}",
            "=f,=f,=f,=f,r",
            loc=loc,
            ip=ip,
        )
        return tuple(
            Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)
        )

    @dsl_user_op
    def rsqrt_rms_f32(sum_sq, inv_h, eps, *, loc=None, ip=None):
        """Compute ``rsqrt(sum_sq * inv_h + eps)`` in FP32 (0 FP64 ops)."""
        return Float32(
            _asm(
                T.f32(),
                [
                    Float32(sum_sq).ir_value(loc=loc, ip=ip),
                    Float32(inv_h).ir_value(loc=loc, ip=ip),
                    Float32(eps).ir_value(loc=loc, ip=ip),
                ],
                "{\n.reg .f32 t;\nfma.rn.f32 t, $1, $2, $3;\nrsqrt.approx.ftz.f32 $0, t;\n}",
                "=f,f,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def warp_sum_f32(val, *, loc=None, ip=None):
        """Full-warp butterfly sum of FP32 across all 32 lanes."""
        return Float32(
            _asm(
                T.f32(),
                [Float32(val).ir_value(loc=loc, ip=ip)],
                "{\n.reg .f32 x, p;\nmov.f32 x, $1;\n"
                "shfl.sync.bfly.b32 p, x, 16, 0x1f, 0xffffffff;\nadd.rn.f32 x, x, p;\n"
                "shfl.sync.bfly.b32 p, x, 8, 0x1f, 0xffffffff;\nadd.rn.f32 x, x, p;\n"
                "shfl.sync.bfly.b32 p, x, 4, 0x1f, 0xffffffff;\nadd.rn.f32 x, x, p;\n"
                "shfl.sync.bfly.b32 p, x, 2, 0x1f, 0xffffffff;\nadd.rn.f32 x, x, p;\n"
                "shfl.sync.bfly.b32 p, x, 1, 0x1f, 0xffffffff;\nadd.rn.f32 x, x, p;\n"
                "mov.f32 $0, x;\n}",
                "=f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def mxfp8_block32_quant_v8(
        y0,
        y1,
        y2,
        y3,
        y4,
        y5,
        y6,
        y7,
        *,
        loc=None,
        ip=None,
    ):
        """Quantize 8 BF16-rounded FP32 values (1/4 of a 32-element block) into MXFP8.

        Four consecutive warp lanes (``(lane & ~3) + {0, 1, 2, 3}``) cooperate via
        ``shfl.sync.bfly.b32`` (masks 1 and 2) to reduce the exact 32-element ``amax``.
        Uses pure FP32 + integer bit math (``bits <= 0x00400000``, ZERO FP64 ops) matching
        ``mxfp8_layout.quantize_mxfp8_reference`` and ``trtllm::mxfp8_quantize`` bit-for-bit.

        Returns ``(q_w0, q_w1, sf_u32)`` where ``(q_w0, q_w1)`` hold this lane's 8 packed
        ``float8_e4m3fn`` bytes and ``sf_u32`` (valid on half-warp leaders ``(lane & 15) == 0``)
        holds 4 packed consecutive UE8M0 scale bytes ready for one aligned 32-bit store into
        the ``128x4`` swizzled scale tile.
        """
        res = _asm(
            llvm.StructType.get_literal([T.i32(), T.i32(), T.i32()]),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in (y0, y1, y2, y3, y4, y5, y6, y7)],
            "{\n"
            ".reg .f32 t0, t1, t2, t3, am, peer, sr, rcp;\n"
            ".reg .f32 s0, s1, s2, s3, s4, s5, s6, s7;\n"
            ".reg .b16 h0, h1, h2, h3;\n"
            ".reg .b32 bits, e_hi, mant, exp, rbits, e1, e01, e23;\n"
            ".reg .pred p_mant, p_sub, p_254, p_zero;\n"
            "abs.f32 t0, $3; abs.f32 t1, $4; max.f32 t0, t0, t1;\n"
            "abs.f32 t2, $5; abs.f32 t3, $6; max.f32 t2, t2, t3;\n"
            "max.f32 t0, t0, t2;\n"
            "abs.f32 t1, $7; abs.f32 t2, $8; max.f32 t1, t1, t2;\n"
            "abs.f32 t3, $9; abs.f32 am, $10; max.f32 t3, t3, am;\n"
            "max.f32 t1, t1, t3;\n"
            "max.f32 am, t0, t1;\n"
            "shfl.sync.bfly.b32 peer, am, 1, 0x1f, 0xffffffff;\n"
            "max.f32 am, am, peer;\n"
            "shfl.sync.bfly.b32 peer, am, 2, 0x1f, 0xffffffff;\n"
            "max.f32 am, am, peer;\n"
            "mul.rn.f32 sr, am, 0f3b124925;\n"
            "mov.b32 bits, sr;\n"
            "shr.u32 e_hi, bits, 23;\n"
            "and.b32 e_hi, e_hi, 0xff;\n"
            "and.b32 mant, bits, 0x007fffff;\n"
            "setp.ne.u32 p_mant, mant, 0;\n"
            "selp.u32 exp, 1, 0, p_mant;\n"
            "add.u32 exp, e_hi, exp;\n"
            "min.u32 exp, exp, 254;\n"
            "setp.le.u32 p_sub, bits, 0x00400000;\n"
            "selp.u32 exp, 0, exp, p_sub;\n"
            "sub.u32 rbits, 254, exp;\n"
            "shl.b32 rbits, rbits, 23;\n"
            "setp.eq.u32 p_254, exp, 254;\n"
            "selp.u32 rbits, 0x00400000, rbits, p_254;\n"
            "mov.b32 rcp, rbits;\n"
            "setp.eq.f32 p_zero, am, 0f00000000;\n"
            "selp.f32 rcp, 0f00000000, rcp, p_zero;\n"
            "mul.rn.f32 s0, $3, rcp; mul.rn.f32 s1, $4, rcp;\n"
            "mul.rn.f32 s2, $5, rcp; mul.rn.f32 s3, $6, rcp;\n"
            "mul.rn.f32 s4, $7, rcp; mul.rn.f32 s5, $8, rcp;\n"
            "mul.rn.f32 s6, $9, rcp; mul.rn.f32 s7, $10, rcp;\n"
            "cvt.rn.satfinite.e4m3x2.f32 h0, s1, s0;\n"
            "cvt.rn.satfinite.e4m3x2.f32 h1, s3, s2;\n"
            "cvt.rn.satfinite.e4m3x2.f32 h2, s5, s4;\n"
            "cvt.rn.satfinite.e4m3x2.f32 h3, s7, s6;\n"
            "mov.b32 $0, {h0, h1};\n"
            "mov.b32 $1, {h2, h3};\n"
            "shfl.sync.down.b32 e1, exp, 4, 0x1f, 0xffffffff;\n"
            "shl.b32 e1, e1, 8;\n"
            "or.b32 e01, exp, e1;\n"
            "shfl.sync.down.b32 e23, e01, 8, 0x1f, 0xffffffff;\n"
            "shl.b32 e23, e23, 16;\n"
            "or.b32 $2, e01, e23;\n"
            "}",
            "=&r,=&r,=&r,f,f,f,f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return (
            Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def r128c4_sf_word_byte_off(row, kb4, tile_row_stride, *, loc=None, ip=None):
        """Exact byte offset of 4-byte aligned ``(row, kb4)`` in ``128x4`` swizzled scale layout.

        For ``L = 1536`` (``K_BLOCKS = 48 = 12 * 4``, ``tile_row_stride = 128 * 48 = 6144``):
          ``(row // 128) * tile_row_stride + (kb4 << 9) + (row % 32) * 16 + ((row % 128) // 32) * 4``.
        """
        return Int64(
            _asm(
                T.i64(),
                [
                    _iv(row, loc=loc, ip=ip),
                    _iv(kb4, loc=loc, ip=ip),
                    _iv(tile_row_stride, loc=loc, ip=ip),
                ],
                "{\n.reg .b32 r_tile, r_mod128, r_lo32, r_hi32, off32;\n"
                "shr.u32 r_tile, $1, 7;\n"
                "and.b32 r_mod128, $1, 127;\n"
                "and.b32 r_lo32, $1, 31;\n"
                "shr.u32 r_hi32, r_mod128, 5;\n"
                "shl.b32 off32, $2, 9;\n"
                "mad.lo.u32 off32, r_lo32, 16, off32;\n"
                "mad.lo.u32 off32, r_hi32, 4, off32;\n"
                "mad.lo.u32 off32, r_tile, $3, off32;\n"
                "cvt.u64.u32 $0, off32;\n}",
                "=l,r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _globaltimer_ns(*, loc=None, ip=None):
        return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc=loc, ip=ip))

    @dsl_user_op
    def _timeout_trap(*, loc=None, ip=None):
        _asm(None, [], "trap;", "", loc=loc, ip=ip)

    @cute.jit
    def wait_for_peer_epoch(base: Int64, flag: Int64, epoch: Int32):
        """Spin-wait with system-scope acquire until ``*flag == epoch`` or timeout budget expires."""
        if ld_acquire_sys_u32(flag) != epoch:
            budget = ld_nc_u64(base + Int64(_TIMEOUT_WORD * 4))
            start = _globaltimer_ns()
            polls = Int32(0)
            while ld_acquire_sys_u32(flag) != epoch:
                polls += 1
                if (polls & 255) == 0:
                    if _globaltimer_ns() - start >= budget:
                        if ld_acquire_sys_u32(flag) != epoch:
                            _timeout_trap()

    @cute.jit
    def wait_for_peer_epoch_v2(base: Int64, flag: Int64, epoch: Int32):
        """Low-contention system-scope acquire spin-wait with gentle PTX ``nanosleep.u32`` backoff."""
        if ld_acquire_sys_u32(flag) != epoch:
            budget = ld_nc_u64(base + Int64(_TIMEOUT_WORD * 4))
            start = _globaltimer_ns()
            polls = Int32(0)
            while ld_acquire_sys_u32(flag) != epoch:
                polls += 1
                if (polls & 31) == 0:
                    nanosleep_u32(Int32(64))
                if (polls & 255) == 0:
                    if _globaltimer_ns() - start >= budget:
                        if ld_acquire_sys_u32(flag) != epoch:
                            _timeout_trap()

    @cute.jit
    def arrive_and_publish_v2(
        base: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int32,
        nblk: Int32,
        tid: Int32,
        sitem: cute.Tensor,
        count_word: cutlass.Constexpr,
        flag_word: cutlass.Constexpr,
        world: cutlass.Constexpr,
    ):
        """SM103 v2 CTA arrival + sys-release flag publish (1 ``MEMBAR.SYS``, ``st.release.sys``).

        Eliminates the redundant second ``fence.acq_rel.sys`` inside the last-CTA branch and
        replaces ``st.relaxed.sys`` on the rank-local reset counter with ``st.relaxed.gpu`` while
        publishing peer flags via proper ``st.release.sys.global.u32``!
        """
        fence_acq_rel_sys()
        cute.arch.barrier()
        if tid == 0:
            sitem[0] = atom_add_acq_rel_gpu(base + Int64(count_word * 4), Int32(1))
        cute.arch.barrier()
        ticket = sitem[0]
        if ticket == nblk - 1:
            if tid < world:
                apeer = ld_nc_u64(peers + Int64(tid) * 8)
                st_release_sys_u32(apeer + Int64(flag_word * 4) + Int64(rank) * 4, epoch)
            if tid == 0:
                st_relaxed_gpu_u32(base + Int64(count_word * 4), Int32(0))
        return ticket

    @cute.jit
    def wait_peer_flags_v2(
        base: Int64,
        epoch: Int32,
        tid: Int32,
        flag_word: cutlass.Constexpr,
        world: cutlass.Constexpr,
    ):
        """Threads ``0..world-1`` wait with ``nanosleep`` backoff until every peer reaches ``epoch``."""
        if tid < world:
            wflag = base + Int64(flag_word * 4) + Int64(tid) * 4
            wait_for_peer_epoch_v2(base, wflag, epoch)
        cute.arch.barrier()

    @cute.jit
    def rank_mask_pow2_warp_coop(
        row: Int64,
        lane: Int32,
        vecs: cutlass.Constexpr,
        num_experts: cutlass.Constexpr,
        epr_log2: cutlass.Constexpr,
    ):
        """Warp-cooperative rank-destination bitmask (3x fewer ``LDG.128`` loads than scalar loop!).

        Only lanes ``0 .. vecs-1`` (lanes 0, 1, 2 for ``TOP_K_PAD = 12``) each execute ONE
        ``ld.global.nc.v4.b32`` (total 3 warp-coalesced loads instead of 32 lanes x 3 = 96!),
        compute their 4-element partial rank bitmask, and reduce across the warp via 5-step
        ``shfl.sync.bfly`` OR (``warp_or_i32``). Also returns ``(mask, id_w0, id_w1, id_w2, id_w3)``
        so lanes ``0..vecs-1`` reuse the ALREADY-LOADED IDs directly without reloading!
        """
        m_loc = Int32(0)
        w0 = Int32(-1)
        w1 = Int32(-1)
        w2 = Int32(-1)
        w3 = Int32(-1)
        if lane < vecs:
            w = ld_nc_v4(row + Int64(lane) * 16)
            w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
            for k in cutlass.range_constexpr(4):
                s = w[k]
                if s >= 0:
                    if s < num_experts:
                        m_loc = m_loc | (Int32(1) << (s >> epr_log2))
        mask = warp_or_i32(m_loc)
        return mask, w0, w1, w2, w3

    @cute.jit
    def rank_mask_pow2(
        row: Int64,
        vecs: cutlass.Constexpr,
        num_experts: cutlass.Constexpr,
        epr_log2: cutlass.Constexpr,
    ):
        """Bit ``d`` set when any valid expert id in ``row`` (``vecs`` 16B vectors) owns rank ``d``.

        Uses bit-shift ``s >> epr_log2`` (ML5 has ``E = 512``, ``W in {2, 4, 8, 16}`` -> exact
        power-of-two ``EPR = 512 // W``). Sentinel ``-1`` (in slots 10..11) is skipped.
        """
        mask = Int32(0)
        for q in cutlass.range_constexpr(vecs):
            w = ld_v4(row + Int64(q * 16))
            for k in cutlass.range_constexpr(4):
                s = w[k]
                if s >= 0:
                    if s < num_experts:
                        mask = mask | (Int32(1) << (s >> epr_log2))
        return mask

    @cute.jit
    def arrive_and_publish(
        base: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int32,
        nblk: Int32,
        tid: Int32,
        sitem: cute.Tensor,
        count_word: cutlass.Constexpr,
        flag_word: cutlass.Constexpr,
        world: cutlass.Constexpr,
    ):
        """Count this CTA as done; every CTA fences peer stores at system scope before GPU arrival,
        and the grid's last CTA sets ``flag_word + rank = epoch`` on every peer and resets
        ``count_word`` to 0."""
        fence_acq_rel_sys()
        cute.arch.barrier()
        if tid == 0:
            sitem[0] = atom_add_acq_rel_gpu(base + Int64(count_word * 4), Int32(1))
        cute.arch.barrier()
        ticket = sitem[0]
        if ticket == nblk - 1:
            if tid < world:
                fence_acq_rel_sys()
                apeer = ld_nc_u64(peers + Int64(tid) * 8)
                st_relaxed_u32(apeer + Int64(flag_word * 4) + Int64(rank) * 4, epoch)
            if tid == 0:
                st_relaxed_u32(base + Int64(count_word * 4), Int32(0))
        return ticket

    @cute.jit
    def wait_peer_flags(
        base: Int64,
        epoch: Int32,
        tid: Int32,
        flag_word: cutlass.Constexpr,
        world: cutlass.Constexpr,
    ):
        """Threads ``0..world-1`` wait until every peer's dispatch flag reaches ``epoch``."""
        if tid < world:
            wflag = base + Int64(flag_word * 4) + Int64(tid) * 4
            wait_for_peer_epoch(base, wflag, epoch)
        cute.arch.barrier()


# ---------------------------------------------------------------------------
# Symmetric MNNVL Workspace for ML5 One-Sided Push A2A
# ---------------------------------------------------------------------------


def push_a2a_geometry_serves(
    mapping: Mapping | None,
    *,
    num_experts: int = ML5_NUM_EXPERTS,
    top_k_actual: int = ML5_TOP_K_ACTUAL,
    top_k_pad: int = ML5_TOP_K_PAD,
    hidden: int = ML5_LATENT_HIDDEN,
) -> bool:
    """Pure topology/geometry guard (CPU-testable) for ML5 one-sided MXFP8 A2A."""
    if mapping is None:
        return False
    world = int(getattr(mapping, "moe_ep_size", 1))
    tp_size = int(getattr(mapping, "tp_size", 1))
    moe_tp = int(getattr(mapping, "moe_tp_size", 1))
    tp_rank = int(getattr(mapping, "tp_rank", 0))
    ep_rank = int(getattr(mapping, "moe_ep_rank", 0))
    if not bool(getattr(mapping, "enable_attention_dp", False)):
        return False
    if getattr(mapping, "has_pp", lambda: False)():
        return False
    if int(getattr(mapping, "cp_size", 1)) != 1:
        return False
    if moe_tp != 1 or tp_size != world or ep_rank != tp_rank:
        return False
    if not (2 <= world <= MAX_WORLD):
        return False
    if num_experts <= 0 or num_experts % world != 0:
        return False
    epr = num_experts // world
    # Require power-of-two EPR for branchless bit-shift rank lookup (s >> epr_log2).
    if epr & (epr - 1) != 0:
        return False
    if not (1 <= top_k_actual <= top_k_pad) or top_k_pad % 4 != 0:
        return False
    if hidden <= 0 or hidden % 128 != 0 or (hidden // ML5_MX_BLOCK_SIZE) % 16 != 0:
        return False
    return True


def push_a2a_serves(
    mapping: Mapping | None,
    *,
    num_experts: int = ML5_NUM_EXPERTS,
    top_k_actual: int = ML5_TOP_K_ACTUAL,
    top_k_pad: int = ML5_TOP_K_PAD,
    hidden: int = ML5_LATENT_HIDDEN,
    check_mnnvl: bool = True,
) -> bool:
    """Whether every rank in ``mapping`` supports ML5 one-sided MNNVL MXFP8 A2A on SM100 / SM103.

    Guards:
      - ``enable_attention_dp=True``, ``moe_tp_size == 1``, ``tp_size == moe_ep_size == W``
      - ``2 <= W <= 16`` and ``512 % W == 0`` (exact power-of-two ``EPR = 512 // W``)
      - CuTe-DSL runtime available on SM100 / SM103 CUDA
      - ``MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16, explicitly_requested=True)`` holds on
        every rank in the EP group (collective allgather via ``MnnvlMemory.get_comm`` so all
        ranks agree identically before allocating or falling back to NCCL).
    """
    if not push_a2a_geometry_serves(
        mapping,
        num_experts=num_experts,
        top_k_actual=top_k_actual,
        top_k_pad=top_k_pad,
        hidden=hidden,
    ):
        return False
    if not check_mnnvl:
        return True
    if not _HAS_CUTEDSL or not torch.cuda.is_available():
        return False
    try:
        cap = torch.cuda.get_device_capability()
        local_ok = cap in ((10, 0), (10, 3)) and bool(
            MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16, explicitly_requested=True)
        )
    except Exception:
        local_ok = False
    try:
        return all(MnnvlMemory.get_comm(mapping).allgather(local_ok))
    except Exception:
        return False


class Ml5MoeA2AWorkspace:
    """Symmetric MNNVL workspace for one ML5 DEP EP group (``2 <= W <= 16``).

    Layout (per rank, all data regions 64 KiB aligned):
      - ``[0, FLAGS_BYTES)``: control counters, epoch flags, timeout budget (256 KiB, zeroed)
      - ``offsets[0]``: ``recv_xq  [W * tmax, 1536]`` FP8 E4M3
      - ``offsets[1]``: ``recv_xsf [W * tmax, 48]`` uint8 UE8M0
      - ``offsets[2]``: ``recv_ids [W * tmax, 12]`` int32
      - ``offsets[3]``: combine push slots:
        * When ``combine_mxfp8=True`` (SM103 default):
          ``slots_fp8 [tmax, 10, 1536]`` E4M3 at ``slot_off`` + 64 KiB-aligned
          ``slots_sf [tmax, 10, 48]`` UE8M0 at ``slot_sf_off`` (~1.94x smaller combine region).
        * When ``combine_mxfp8=False`` (BF16 toggle / ablation):
          ``slots [tmax, 10, 1536]`` BF16 at ``slot_off`` (``slot_sf_off`` still set safely for
          layout queries).
    """

    name = "Mistral 5 Flash SM103 DEP fused EP"

    def __init__(
        self,
        mapping: Mapping,
        max_tokens_per_rank: int,
        *,
        hidden: int = ML5_LATENT_HIDDEN,
        top_k_actual: int = ML5_TOP_K_ACTUAL,
        top_k_pad: int = ML5_TOP_K_PAD,
        combine_mxfp8: bool | None = None,
    ) -> None:
        if not push_a2a_geometry_serves(
            mapping,
            num_experts=ML5_NUM_EXPERTS,
            top_k_actual=top_k_actual,
            top_k_pad=top_k_pad,
            hidden=hidden,
        ):
            raise ValueError(
                f"Ml5MoeA2AWorkspace requires pure EP over attention-DP TP group (2 <= W <= {MAX_WORLD}, "
                f"512 % W == 0); got world={getattr(mapping, 'moe_ep_size', None)}, "
                f"tp={getattr(mapping, 'tp_size', None)}, moe_tp={getattr(mapping, 'moe_tp_size', None)}"
            )
        if max_tokens_per_rank <= 0:
            raise ValueError(f"max_tokens_per_rank must be positive, got {max_tokens_per_rank}")

        world = int(mapping.moe_ep_size)
        self.mapping = mapping
        self.world = world
        self.rank = int(mapping.tp_rank)
        self.max_tokens = int(max_tokens_per_rank)
        self.hidden = int(hidden)
        self.sf_bytes = self.hidden // ML5_MX_BLOCK_SIZE
        self.top_k_actual = int(top_k_actual)
        self.top_k_pad = int(top_k_pad)
        self.ids_bytes = self.top_k_pad * 4
        self.combine_mxfp8 = (
            dep_combine_mxfp8_enabled() if combine_mxfp8 is None else bool(combine_mxfp8)
        )

        self.offsets, self.total_bytes = compute_workspace_layout(
            world,
            self.max_tokens,
            hidden_bytes=self.hidden,
            sf_bytes=self.sf_bytes,
            top_k_pad=self.top_k_pad,
            top_k_actual=self.top_k_actual,
            combine_mxfp8=self.combine_mxfp8,
        )
        self.slot_off = self.offsets[3]
        sf_rel_off, _ = compute_mxfp8_slot_offsets(
            self.max_tokens,
            hidden_bytes=self.hidden,
            sf_bytes=self.sf_bytes,
            top_k_actual=self.top_k_actual,
        )
        self.slot_sf_off = self.slot_off + sf_rel_off

        comm = _dist_ops._get_mnnvl_workspace_comm(mapping)
        use_fabric = _dist_ops.use_mnnvl_fabric_handle(mapping)
        local_error: Exception | None = None
        handle = None
        local_buf = None
        peers_t = None
        offs_t = None
        device = None
        try:
            handle = _dist_ops._make_mnnvl_mcast_buffer(comm, self.total_bytes, mapping, use_fabric)
            device = torch.device("cuda", _dist_ops._mnnvl_device_index(mapping))
            local_buf = handle.get_uc_buffer(self.rank, (self.total_bytes,), torch.uint8, 0)
            peers = [
                int(handle.get_uc_buffer(r, (1,), torch.uint8, 0).data_ptr()) for r in range(world)
            ]
            peers_t = torch.tensor(peers, dtype=torch.int64, device=device)
            offs_t = torch.tensor(self.offsets, dtype=torch.int64, device=device)
            local_buf[:FLAGS_BYTES].zero_()
            torch.cuda.synchronize()
        except Exception as exc:
            local_error = exc
        all_ok = _dist_ops._mnnvl_workspace_all_succeeded(comm, local_error is None)
        if local_error is not None:
            raise RuntimeError(
                f"Ml5MoeA2AWorkspace setup failed on rank {self.rank}: {local_error}"
            ) from local_error
        if not all_ok:
            raise RuntimeError("Ml5MoeA2AWorkspace setup failed on at least one rank")
        assert (
            handle is not None
            and local_buf is not None
            and peers_t is not None
            and offs_t is not None
            and device is not None
        )
        self.handle = handle
        self.device = device
        self.local = local_buf
        self.base = int(local_buf.data_ptr())
        self.peers = peers_t
        self.offs = offs_t
        self._timeout_ns = self.local[_TIMEOUT_WORD * 4 : _TIMEOUT_WORD * 4 + 8].view(torch.int64)
        register_moe_comm_timeout_proxy(self)
        self._comm = comm
        self.num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)

    @torch.inference_mode()
    def set_timeout_seconds(self, seconds: int | None) -> None:
        """Set peer flag spin-wait timeout budget (default 300s matching TRT-LLM MoE A2A)."""
        self._timeout_ns.fill_((300 if seconds is None else int(seconds)) * 1_000_000_000)

    def recv_xq(self, tmax: int) -> torch.Tensor:
        """Receive buffer ``[W * tmax, hidden]`` float8_e4m3fn."""
        rows = self.world * tmax
        start = self.offsets[0]
        nbytes = rows * self.hidden
        return self.local[start : start + nbytes].view(torch.float8_e4m3fn).view(rows, self.hidden)

    def recv_xsf(self, tmax: int) -> torch.Tensor:
        """Receive buffer ``[W * tmax, hidden // 32]`` uint8 (linear UE8M0 scales)."""
        rows = self.world * tmax
        start = self.offsets[1]
        nbytes = rows * self.sf_bytes
        return self.local[start : start + nbytes].view(torch.uint8).view(rows, self.sf_bytes)

    def recv_ids(self, tmax: int) -> torch.Tensor:
        """Receive buffer ``[W * tmax, top_k_pad]`` int32."""
        rows = self.world * tmax
        start = self.offsets[2]
        nbytes = rows * self.ids_bytes
        return self.local[start : start + nbytes].view(torch.int32).view(rows, self.top_k_pad)

    def slot_view(self, tmax: int) -> torch.Tensor:
        """Combine slot buffer ``[tmax, top_k_actual, hidden]`` bfloat16 (BF16 combine mode)."""
        if self.combine_mxfp8:
            raise RuntimeError(
                "slot_view() is only valid on BF16-slot workspaces; use slot_fp8_view()/slot_sf_view()."
            )
        start = self.offsets[3]
        nbytes = tmax * self.top_k_actual * self.hidden * 2
        return (
            self.local[start : start + nbytes]
            .view(torch.bfloat16)
            .view(tmax, self.top_k_actual, self.hidden)
        )

    def slot_fp8_view(self, tmax: int) -> torch.Tensor:
        """MXFP8 combine data slot buffer ``[tmax, top_k_actual, hidden]`` float8_e4m3fn."""
        start = self.slot_off
        nbytes = tmax * self.top_k_actual * self.hidden
        return (
            self.local[start : start + nbytes]
            .view(torch.float8_e4m3fn)
            .view(tmax, self.top_k_actual, self.hidden)
        )

    def slot_sf_view(self, tmax: int) -> torch.Tensor:
        """MXFP8 combine scale slot buffer ``[tmax, top_k_actual, hidden // 32]`` uint8 UE8M0."""
        start = self.slot_sf_off
        nbytes = tmax * self.top_k_actual * self.sf_bytes
        return (
            self.local[start : start + nbytes]
            .view(torch.uint8)
            .view(tmax, self.top_k_actual, self.sf_bytes)
        )


_WORKSPACES: dict[tuple[tuple[int, ...], int, int, int, int, bool], Ml5MoeA2AWorkspace] = {}
# Retain superseded workspaces so captured CUDA graphs holding raw Int64(base) pointers
# cannot dangle if get_workspace() ever reallocates a larger capacity.
_RETIRED_WORKSPACES: list[Ml5MoeA2AWorkspace] = []


def _workspace_key(
    mapping: Mapping,
    hidden: int = ML5_LATENT_HIDDEN,
    top_k_actual: int = ML5_TOP_K_ACTUAL,
    top_k_pad: int = ML5_TOP_K_PAD,
    combine_mxfp8: bool | None = None,
) -> tuple[tuple[int, ...], int, int, int, int, bool]:
    use_mxfp8 = dep_combine_mxfp8_enabled() if combine_mxfp8 is None else bool(combine_mxfp8)
    return (
        tuple(int(r) for r in mapping.tp_group),
        int(mapping.tp_rank),
        int(hidden),
        int(top_k_actual),
        int(top_k_pad),
        use_mxfp8,
    )


def get_workspace(
    mapping: Mapping,
    max_tokens_per_rank: int,
    *,
    hidden: int = ML5_LATENT_HIDDEN,
    top_k_actual: int = ML5_TOP_K_ACTUAL,
    top_k_pad: int = ML5_TOP_K_PAD,
    combine_mxfp8: bool | None = None,
) -> Ml5MoeA2AWorkspace:
    """Return (or collectively allocate outside capture) the EP group's ``Ml5MoeA2AWorkspace``."""
    use_mxfp8 = dep_combine_mxfp8_enabled() if combine_mxfp8 is None else bool(combine_mxfp8)
    key = _workspace_key(
        mapping,
        hidden=hidden,
        top_k_actual=top_k_actual,
        top_k_pad=top_k_pad,
        combine_mxfp8=use_mxfp8,
    )
    ws = _WORKSPACES.get(key)
    if ws is None or ws.max_tokens < max_tokens_per_rank:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Ml5MoeA2AWorkspace cannot be allocated or resized during CUDA graph capture"
            )
        prev_ws = ws
        ws = Ml5MoeA2AWorkspace(
            mapping,
            max_tokens_per_rank,
            hidden=hidden,
            top_k_actual=top_k_actual,
            top_k_pad=top_k_pad,
            combine_mxfp8=use_mxfp8,
        )
        if prev_ws is not None:
            _RETIRED_WORKSPACES.append(prev_ws)
        _WORKSPACES[key] = ws
    return ws


def peek_workspace(
    mapping: Mapping | None,
    *,
    hidden: int = ML5_LATENT_HIDDEN,
    top_k_actual: int = ML5_TOP_K_ACTUAL,
    top_k_pad: int = ML5_TOP_K_PAD,
    combine_mxfp8: bool | None = None,
) -> Ml5MoeA2AWorkspace | None:
    """Return an existing cached workspace without triggering allocation, or ``None``."""
    if mapping is None:
        return None
    return _WORKSPACES.get(
        _workspace_key(
            mapping,
            hidden=hidden,
            top_k_actual=top_k_actual,
            top_k_pad=top_k_pad,
            combine_mxfp8=combine_mxfp8,
        )
    )


def publish_real_rows(
    num_tokens: int,
    num_generations: int,
    num_ctx_tokens: int,
    request_ids: Any,
    dummy_id_floor: int,
    real_rows: torch.Tensor,
) -> int:
    """Publish this step's real (non-padding) token row count into a static int32 device word.

    CUDA-graph padding requests carry request IDs ``>= dummy_id_floor`` appended at the tail of the
    generation requests, each contributing ``(num_tokens - num_ctx_tokens) // num_generations``
    rows. Skipping those tail rows inside ``Ml5EpDispatchKernel`` and ``Ml5EpCombineReduceKernel``
    avoids pushing dummy tokens over NVLink and zeroes their combine outputs cleanly.

    Returns the computed ``real_rows`` integer count (also written to ``real_rows[0]`` outside
    CUDA-graph capture).
    """
    pad = 0
    for request_id in reversed(request_ids or ()):
        if int(request_id) < int(dummy_id_floor):
            break
        pad += 1
    rows = int(num_tokens)
    if pad > 0 and num_generations > 0:
        rows_per_gen = (int(num_tokens) - int(num_ctx_tokens)) // int(num_generations)
        rows = max(0, int(num_tokens) - pad * rows_per_gen)
    if not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        real_rows[0].fill_(rows)
    return rows


__all__ = [
    "CALL_WORD",
    "CTA_COUNT_WORD",
    "DCOUNT",
    "DEFAULT_DEP_EP_A2A_V2_MAX_EP",
    "DEPOCH",
    "DFLAGS",
    "DONE_FLAGS",
    "FLAGS_BYTES",
    "FLAG_STRIDE",
    "MAX_WORLD",
    "ML5_IDS_BYTES",
    "ML5_LATENT_HIDDEN",
    "ML5_MX_BLOCK_SIZE",
    "ML5_MXFP8_SLOT_BYTES_PER_TOKEN",
    "ML5_MXFP8_SLOT_ROW_BYTES",
    "ML5_NUM_EXPERTS",
    "ML5_SF_BYTES",
    "ML5_SLOT_BYTES_PER_TOKEN",
    "ML5_TOP_K_ACTUAL",
    "ML5_TOP_K_PAD",
    "ML5_WEIGHT_BYTES",
    "Ml5MoeA2AWorkspace",
    "compute_mxfp8_slot_offsets",
    "compute_workspace_layout",
    "dep_combine_mxfp8_enabled",
    "dep_ep_a2a_v2_enabled",
    "dep_ep_a2a_v2_max_ep",
    "get_workspace",
    "peek_workspace",
    "publish_real_rows",
    "push_a2a_geometry_serves",
    "push_a2a_serves",
    "round_up",
]
