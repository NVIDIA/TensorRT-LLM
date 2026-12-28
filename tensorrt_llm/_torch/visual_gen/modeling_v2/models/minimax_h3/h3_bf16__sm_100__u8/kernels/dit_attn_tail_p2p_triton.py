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
# Target-local kernel: specialized for 8-GPU (Ulysses=8) SM100 BF16 ragged-delegation / direct-P2P path.

"""Round-5 Symbolic Split-KV Direct-MNNVL P2P Tail-Row Attention Kernel (Triton, SM100/SM103).

Eliminates wasted 512-row 2-CTA clusters when ``0 < (eff_q % 512) <= max_tail_rows`` (e.g.
``bike_repair`` S=37894 -> 6 tail rows, ``V00`` S=37912 -> 24 tail rows, ``V03`` S=37893 -> 5 tail
rows, ``V19`` S=37898 -> 10 tail rows) while cleanly skipping prompts with near-full last clusters
(e.g. ``V11`` S=37886 -> 510 tail rows > 64).

Architecture:
  - Main 2-CTA CuTe-DSL P2P kernel computes rows ``[0, S_main)`` with ``pad_end = S_main``
    (zero writes to ``[S_main, pad_end)``) using the EXACT same symbolic CuTe binary (0 recompiles).
  - Stage 1 Triton kernel (``_dit_attn_tail_split_kv_stage1_kernel``) splits full ``[0, eff_k)``
    across ``num_splits`` CTAs per tail task (e.g. 21 splits x 7 heads = 147 CTAs = 1 single wave
    on 152-SM GB200) and computes exact FP32 online-softmax partial accumulators ``(part_o, part_m,
    part_l)``.
  - Stage 2 Triton kernel (``_dit_attn_tail_reduce_p2p_stage2_kernel``) reduces across splits in
    FP32 and writes BF16 rows ``[S_main, eff_q)`` PLUS trailing zero-pad rows ``[eff_q, pad_end)``
    DIRECTLY into MNNVL peer symmetric-memory buffers ``peer_ptrs[p][local_r, global_head, :]``.
  - ONE single unified Triton kernel pair handles BOTH uniform ``forward_p2p`` (NHD) AND delegated
    ``forward_ragged_p2p`` (HND) with ZERO recompiles across all 5 locked sequence lengths,
    ZERO local HBM output buffer, and ZERO extra inter-GPU barriers.

Env gates:
  H3_R5_TAIL_SPLIT=0|1            Enable symbolic tail-row splitting inside forward_p2p /
                                  forward_ragged_p2p (default 0 until GPU ABBA certifies).
  H3_R5_TAIL_SPLIT_MAX_ROWS=64    Maximum tail rows ``eff_q % 512`` to split (default 64).
  H3_R5_TAIL_KV_SPLITS=auto|<int> Number of KV splits per tail head/task (default auto =
                                  ``min(32, max(1, num_sms // max(1, num_tasks)))``).
"""

from __future__ import annotations

import inspect
import math
import os
import threading
import time
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


CLUSTER_M = 512
HEAD_DIM = 128
SCALE = 1.0 / math.sqrt(HEAD_DIM)
SCALE_LOG2 = SCALE * math.log2(math.e)
MAX_TAIL_SPLITS = 32
DEFAULT_MAX_TAIL_ROWS = 64
P2P_WORLD_SIZE = 8
MIN_KV_FOR_TAIL_SPLIT = 512

_BLOCK_M = 32
_BLOCK_N = 64

_prewarmed_devices: set[int] = set()
_compile_events: list[dict[str, Any]] = []
_compile_lock = threading.Lock()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def r5_tail_split_mode() -> str:
    """Return tail-split mode: ``"0"``, ``"1"``, or ``"auto"`` (default)."""
    raw = os.environ.get("H3_R5_TAIL_SPLIT", "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return "0"
    if raw in ("1", "true", "yes", "on", "force"):
        return "1"
    return "auto"


def r5_tail_split_enabled() -> bool:
    """Return True when ``H3_R5_TAIL_SPLIT`` is explicitly forced on."""
    return r5_tail_split_mode() == "1"


def r5_tail_split_max_rows() -> int:
    raw = os.environ.get("H3_R5_TAIL_SPLIT_MAX_ROWS", "").strip()
    if not raw:
        return DEFAULT_MAX_TAIL_ROWS
    try:
        return max(1, min(256, int(raw)))
    except ValueError:
        return DEFAULT_MAX_TAIL_ROWS


def r5_tail_kv_splits(num_tasks: int, kv_len: int, *, num_sms: int = 152) -> int:
    """Choose split-KV count targeting 1 full SM wave on GB200 (<= MAX_TAIL_SPLITS)."""
    raw = os.environ.get("H3_R5_TAIL_KV_SPLITS", "").strip().lower()
    if raw and raw != "auto":
        try:
            n = max(1, min(MAX_TAIL_SPLITS, int(raw)))
            max_useful = max(1, (int(kv_len) + _BLOCK_N - 1) // _BLOCK_N)
            return min(n, max_useful)
        except ValueError:
            pass
    tasks = max(1, int(num_tasks))
    sms = max(1, int(num_sms))
    # Target 2 CTAs/SM for the 4-warp Stage-1 kernel, capped at MAX_TAIL_SPLITS (32).
    target = max(1, min(MAX_TAIL_SPLITS, (2 * sms) // tasks))
    max_useful = max(1, (int(kv_len) + _BLOCK_N - 1) // _BLOCK_N)
    return min(target, max_useful)


def r5_tail_split_main_rows(
    eff_q: int,
    eff_k: int,
    *,
    enabled: bool | None = None,
    max_tail_rows: int | None = None,
    heads: int = 7,
    num_sms: int | None = None,
) -> int:
    """Return ``S_main = floor(eff_q / 512) * 512`` when tail splitting saves a 2-CTA wave, else ``0``."""
    mode = r5_tail_split_mode() if enabled is None else ("1" if enabled else "0")
    if mode == "0":
        return 0
    cap = r5_tail_split_max_rows() if max_tail_rows is None else max(1, int(max_tail_rows))
    q_i = int(eff_q)
    k_i = int(eff_k)
    if q_i <= CLUSTER_M or k_i < MIN_KV_FOR_TAIL_SPLIT:
        return 0
    tail = q_i % CLUSTER_M
    if tail == 0 or tail > cap:
        return 0
    main = q_i - tail
    if mode == "1":
        return main
    sms = (
        int(num_sms)
        if num_sms is not None
        else (
            int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
            if torch.cuda.is_available()
            else 0
        )
    )
    if sms <= 0:
        return 0
    num_clusters = max(1, sms // 2)
    h = max(1, int(heads))
    if 2 * h > num_clusters:
        return 0
    main_clusters = h * (main // CLUSTER_M)
    rounds_main = -(-main_clusters // num_clusters)
    rounds_single = -(-(main_clusters + h) // num_clusters)
    return main if rounds_main < rounds_single else 0


def tail_p2p_triton_available() -> bool:
    return _HAS_TRITON and torch.cuda.is_available()


def _triton_jit_cache_size(kernel: Any) -> int:
    """Count total compiled cubins across all devices inside a Triton JITFunction cache."""
    if kernel is None:
        return 0
    cache = getattr(kernel, "cache", None)
    if not isinstance(cache, dict):
        return 0
    total = 0
    for v in cache.values():
        if isinstance(v, dict):
            total += len(v)
        else:
            total += 1
    return total


def get_tail_compile_stats() -> dict[str, Any]:
    s1 = _triton_jit_cache_size(
        globals().get("_dit_attn_tail_split_kv_stage1_kernel") if _HAS_TRITON else None
    )
    s2 = _triton_jit_cache_size(
        globals().get("_dit_attn_tail_reduce_p2p_stage2_kernel") if _HAS_TRITON else None
    )
    with _compile_lock:
        return {
            "prewarmed_devices": sorted(_prewarmed_devices),
            "compile_count": (s1 + s2) if _HAS_TRITON else len(_compile_events),
            "triton_stage1_cache_entries": s1,
            "triton_stage2_cache_entries": s2,
            "prewarm_events": len(_compile_events),
            "events": list(_compile_events),
        }


def reset_tail_compile_stats() -> None:
    with _compile_lock:
        _compile_events.clear()


if _HAS_TRITON:

    def _triton_jit_symbolic(no_spec_names: tuple[str, ...]):
        """Version-safe ``@triton.jit(do_not_specialize=...)`` ensuring 0 recompiles across lengths."""
        try:
            sig = inspect.signature(triton.jit)
            if "do_not_specialize" in sig.parameters:
                return triton.jit(do_not_specialize=no_spec_names)
        except Exception:  # pragma: no cover
            pass
        return triton.jit

    @_triton_jit_symbolic(
        (
            "stride_qm",
            "stride_qh",
            "stride_kn",
            "stride_kh",
            "stride_vn",
            "stride_vh",
            "stride_po_t",
            "stride_po_s",
            "stride_po_m",
            "stride_pm_t",
            "stride_pm_s",
            "q_tok_bias",
            "tail_rows",
            "eff_k",
            "num_splits",
        )
    )
    def _dit_attn_tail_split_kv_stage1_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        tail_meta_ptr,
        part_o_ptr,
        part_m_ptr,
        part_l_ptr,
        stride_qm: tl.int64,
        stride_qh: tl.int64,
        stride_kn: tl.int64,
        stride_kh: tl.int64,
        stride_vn: tl.int64,
        stride_vh: tl.int64,
        stride_po_t: tl.int64,
        stride_po_s: tl.int64,
        stride_po_m: tl.int64,
        stride_pm_t: tl.int64,
        stride_pm_s: tl.int64,
        q_tok_bias: tl.int64,
        tail_rows: tl.int32,
        eff_k: tl.int32,
        num_splits: tl.int32,
        scale_log2: tl.float32,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM_C: tl.constexpr,
    ):
        """Stage 1: Split-KV online-softmax FlashAttention for tail Q rows (uniform or ragged).

        Grid: ``(num_splits, num_tasks, cdiv(tail_rows, BLOCK_M))``.
        ``tail_meta`` holds 4 int32s per task: ``(q_tok_off, q_head_idx, kv_head_idx, dst_g_head)``.
        """
        split_id = tl.program_id(0)
        task_id = tl.program_id(1)
        m_blk = tl.program_id(2)

        q_tok_off = tl.load(tail_meta_ptr + task_id * 4 + 0).to(tl.int64) + q_tok_bias
        q_h = tl.load(tail_meta_ptr + task_id * 4 + 1).to(tl.int64)
        kv_h = tl.load(tail_meta_ptr + task_id * 4 + 2).to(tl.int64)

        m_offs = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < tail_rows
        d_offs = tl.arange(0, HEAD_DIM_C)

        # Partition KV [0, eff_k) evenly across num_splits in BLOCK_N chunks.
        total_n_tiles = (eff_k + BLOCK_N - 1) // BLOCK_N
        tiles_per_split = (total_n_tiles + num_splits - 1) // num_splits
        n_start = split_id * tiles_per_split * BLOCK_N
        n_end = tl.minimum(eff_k, (split_id + 1) * tiles_per_split * BLOCK_N)

        q_ptrs = (
            q_ptr
            + (q_tok_off + m_offs[:, None].to(tl.int64)) * stride_qm
            + q_h * stride_qh
            + d_offs[None, :].to(tl.int64)
        )
        q_blk = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM_C], dtype=tl.float32)

        k_base = k_ptr + kv_h * stride_kh
        v_base = v_ptr + kv_h * stride_vh
        n_rel = tl.arange(0, BLOCK_N)

        if n_start < n_end:
            for n_pos in range(n_start, n_end, BLOCK_N):
                n_idx = n_pos + n_rel
                n_mask = n_idx < n_end
                k_ptrs = (
                    k_base + n_idx[:, None].to(tl.int64) * stride_kn + d_offs[None, :].to(tl.int64)
                )
                v_ptrs = (
                    v_base + n_idx[:, None].to(tl.int64) * stride_vn + d_offs[None, :].to(tl.int64)
                )
                k_blk = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
                v_blk = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

                s = tl.dot(q_blk, tl.trans(k_blk), out_dtype=tl.float32) * scale_log2
                s = tl.where(n_mask[None, :], s, -float("inf"))

                m_ij = tl.max(s, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                has_new = m_new > -float("inf")
                valid_prev = (m_i > -float("inf")) & has_new
                alpha_diff = tl.where(valid_prev, m_i - m_new, -1e9)
                alpha = tl.where(valid_prev, tl.math.exp2(alpha_diff), 0.0)
                valid_p = n_mask[None, :] & has_new[:, None]
                s_diff = tl.where(valid_p, s - m_new[:, None], -1e9)
                p = tl.where(valid_p, tl.math.exp2(s_diff), 0.0)

                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(tl.bfloat16), v_blk, acc, out_dtype=tl.float32)
                m_i = m_new

        po_ptrs = (
            part_o_ptr
            + task_id * stride_po_t
            + split_id * stride_po_s
            + m_offs[:, None] * stride_po_m
            + d_offs[None, :]
        )
        pm_ptrs = part_m_ptr + task_id * stride_pm_t + split_id * stride_pm_s + m_offs
        pl_ptrs = part_l_ptr + task_id * stride_pm_t + split_id * stride_pm_s + m_offs
        tl.store(po_ptrs, acc, mask=m_mask[:, None])
        tl.store(pm_ptrs, m_i, mask=m_mask)
        tl.store(pl_ptrs, l_i, mask=m_mask)

    @_triton_jit_symbolic(
        (
            "stride_po_t",
            "stride_po_s",
            "stride_po_m",
            "stride_pm_t",
            "stride_pm_s",
            "out_row_stride",
            "g_head_bias",
            "s_main",
            "eff_q",
            "pad_end",
            "tail_rows",
            "num_splits",
        )
    )
    def _dit_attn_tail_reduce_p2p_stage2_kernel(
        part_o_ptr,
        part_m_ptr,
        part_l_ptr,
        tail_meta_ptr,
        peer_ptrs_ptr,
        peer_offsets_ptr,
        stride_po_t: tl.int64,
        stride_po_s: tl.int64,
        stride_po_m: tl.int64,
        stride_pm_t: tl.int64,
        stride_pm_s: tl.int64,
        out_row_stride: tl.int64,
        g_head_bias: tl.int64,
        s_main: tl.int32,
        eff_q: tl.int32,
        pad_end: tl.int32,
        tail_rows: tl.int32,
        num_splits: tl.int32,
        MAX_SPLITS_C: tl.constexpr,
        HEAD_DIM_C: tl.constexpr,
    ):
        """Stage 2: Reduce split-KV partials in FP32 and scatter directly to MNNVL peer buffers.

        Grid: ``(num_tasks, tail_rows + 1)``.
          - ``row_idx < tail_rows``: vectorized FP32 split reduction across ``MAX_SPLITS_C=32``
            writing BF16 [128] directly to ``peer_ptrs[p][local_r, dst_g_head, :]``.
          - ``row_idx == tail_rows``: zeroes trailing pad rows ``[eff_q, pad_end)`` directly into
            ``peer_ptrs[p][local_r, dst_g_head, :]``.
        """
        task_id = tl.program_id(0)
        row_idx = tl.program_id(1)
        dst_g_head = tl.load(tail_meta_ptr + task_id * 4 + 3).to(tl.int64) + g_head_bias
        d_offs = tl.arange(0, HEAD_DIM_C)

        if row_idx < tail_rows:
            s_offs = tl.arange(0, MAX_SPLITS_C)
            s_mask = s_offs < num_splits
            pm_base = part_m_ptr + task_id * stride_pm_t + row_idx
            pl_base = part_l_ptr + task_id * stride_pm_t + row_idx
            po_base = part_o_ptr + task_id * stride_po_t + row_idx * stride_po_m

            ms = tl.load(pm_base + s_offs * stride_pm_s, mask=s_mask, other=-float("inf"))
            ls = tl.load(pl_base + s_offs * stride_pm_s, mask=s_mask, other=0.0)
            m_global = tl.max(ms, axis=0)
            has_global = m_global > -float("inf")
            valid_s = s_mask & has_global & (ms > -float("inf"))
            w_diff = tl.where(valid_s, ms - m_global, -1e9)
            w_vec = tl.where(valid_s, tl.math.exp2(w_diff), 0.0)
            l_sum = tl.sum(w_vec * ls, axis=0)

            o_ptrs = (
                po_base + s_offs[:, None].to(tl.int64) * stride_po_s + d_offs[None, :].to(tl.int64)
            )
            o_mat = tl.load(o_ptrs, mask=s_mask[:, None], other=0.0)
            o_sum = tl.sum(w_vec[:, None] * o_mat, axis=0)

            inv_l = tl.where(l_sum > 0.0, 1.0 / l_sum, 0.0)
            out_bf16 = (o_sum * inv_l).to(tl.bfloat16)

            g_row = s_main + row_idx
            p_off = tl.load(peer_offsets_ptr + 0)
            p_base = tl.load(peer_ptrs_ptr + 0)
            for k in tl.static_range(1, 8):
                ok = tl.load(peer_offsets_ptr + k)
                cond = g_row >= ok
                p_off = tl.where(cond, ok, p_off)
                p_base = tl.where(cond, tl.load(peer_ptrs_ptr + k), p_base)
            local_r = (g_row - p_off).to(tl.int64)
            dst_base = tl.cast(p_base, tl.pointer_type(tl.bfloat16))
            dst_ptrs = dst_base + local_r * out_row_stride + dst_g_head * HEAD_DIM_C + d_offs
            tl.store(dst_ptrs, out_bf16)
        else:
            # Zero trailing padding rows [eff_q, pad_end) directly into peer buffers.
            if pad_end > eff_q:
                zeros = tl.zeros([HEAD_DIM_C], dtype=tl.bfloat16)
                for g_row in range(eff_q, pad_end):
                    p_off = tl.load(peer_offsets_ptr + 0)
                    p_base = tl.load(peer_ptrs_ptr + 0)
                    for k in tl.static_range(1, 8):
                        ok = tl.load(peer_offsets_ptr + k)
                        cond = g_row >= ok
                        p_off = tl.where(cond, ok, p_off)
                        p_base = tl.where(cond, tl.load(peer_ptrs_ptr + k), p_base)
                    local_r = (g_row - p_off).to(tl.int64)
                    dst_base = tl.cast(p_base, tl.pointer_type(tl.bfloat16))
                    dst_ptrs = (
                        dst_base + local_r * out_row_stride + dst_g_head * HEAD_DIM_C + d_offs
                    )
                    tl.store(dst_ptrs, zeros)


class TailP2PWorkspace:
    """Reusable per-device scratch space for split-KV P2P tail attention (CUDA-graph-capture safe).

    Pre-allocates both the split-KV partial buffers and the constant identity uniform-head
    descriptor ``[[0, h, h, h] for h in range(16)]`` during initialization so runtime calls
    across arbitrary ``(s_main, global_head_offset, heads <= 16)`` perform ZERO device mallocs
    and ZERO H2D copies (100% safe inside CUDA graph capture).
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._part_o: torch.Tensor | None = None
        self._part_m: torch.Tensor | None = None
        self._part_l: torch.Tensor | None = None
        self._identity_meta = torch.tensor(
            [[0, h, h, h] for h in range(16)], dtype=torch.int32, device=device
        )
        self.ensure(12, MAX_TAIL_SPLITS, DEFAULT_MAX_TAIL_ROWS)

    @property
    def identity_meta(self) -> torch.Tensor:
        return self._identity_meta

    def ensure(
        self, max_tasks: int, max_splits: int, max_tail_rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = max(12, int(max_tasks))
        s = max(MAX_TAIL_SPLITS, int(max_splits))
        m = max(DEFAULT_MAX_TAIL_ROWS, int(max_tail_rows))
        if (
            self._part_o is None
            or self._part_o.shape[0] < t
            or self._part_o.shape[1] < s
            or self._part_o.shape[2] < m
        ):
            self._part_o = torch.empty((t, s, m, HEAD_DIM), dtype=torch.float32, device=self.device)
            self._part_m = torch.empty((t, s, m), dtype=torch.float32, device=self.device)
            self._part_l = torch.empty((t, s, m), dtype=torch.float32, device=self.device)
        assert self._part_o is not None and self._part_m is not None and self._part_l is not None
        return self._part_o, self._part_m, self._part_l


_TAIL_WORKSPACES: dict[int, TailP2PWorkspace] = {}


def get_tail_p2p_workspace(device: torch.device) -> TailP2PWorkspace:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _TAIL_WORKSPACES.get(idx)
    if ws is None:
        ws = TailP2PWorkspace(device)
        _TAIL_WORKSPACES[idx] = ws
    return ws


def launch_dit_attn_tail_p2p(
    q_base: torch.Tensor,
    k_base: torch.Tensor,
    v_base: torch.Tensor,
    *,
    tail_meta_dev: torch.Tensor,
    num_tasks: int,
    stride_qm: int,
    stride_qh: int,
    stride_kn: int,
    stride_kh: int,
    stride_vn: int,
    stride_vh: int,
    s_main: int,
    eff_q: int,
    eff_k: int,
    pad_end: int,
    peer_ptrs: torch.Tensor,
    peer_offsets: torch.Tensor,
    total_heads: int = 56,
    q_tok_bias: int = 0,
    g_head_bias: int = 0,
    num_splits: int | None = None,
    workspace: TailP2PWorkspace | None = None,
) -> None:
    """Launch unified Stage-1 + Stage-2 symbolic Split-KV Direct-MNNVL P2P tail attention."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for dit_attn_tail_p2p_triton.")
    tail_rows = int(eff_q) - int(s_main)
    if num_tasks <= 0 or tail_rows <= 0:
        return
    ws = workspace if workspace is not None else get_tail_p2p_workspace(q_base.device)
    if num_splits is None:
        num_sms = int(torch.cuda.get_device_properties(q_base.device).multi_processor_count)
        n_splits = r5_tail_kv_splits(num_tasks, eff_k, num_sms=num_sms)
    else:
        n_splits = max(1, min(MAX_TAIL_SPLITS, int(num_splits)))

    part_o, part_m, part_l = ws.ensure(num_tasks, n_splits, tail_rows)
    m_blocks = (tail_rows + _BLOCK_M - 1) // _BLOCK_M

    _dit_attn_tail_split_kv_stage1_kernel[(n_splits, int(num_tasks), m_blocks)](
        q_base,
        k_base,
        v_base,
        tail_meta_dev,
        part_o,
        part_m,
        part_l,
        int(stride_qm),
        int(stride_qh),
        int(stride_kn),
        int(stride_kh),
        int(stride_vn),
        int(stride_vh),
        int(part_o.stride(0)),
        int(part_o.stride(1)),
        int(part_o.stride(2)),
        int(part_m.stride(0)),
        int(part_m.stride(1)),
        int(q_tok_bias),
        int(tail_rows),
        int(eff_k),
        int(n_splits),
        float(SCALE_LOG2),
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        HEAD_DIM_C=HEAD_DIM,
        num_warps=4,
        num_stages=2,
    )
    _dit_attn_tail_reduce_p2p_stage2_kernel[(int(num_tasks), tail_rows + 1)](
        part_o,
        part_m,
        part_l,
        tail_meta_dev,
        peer_ptrs,
        peer_offsets,
        int(part_o.stride(0)),
        int(part_o.stride(1)),
        int(part_o.stride(2)),
        int(part_m.stride(0)),
        int(part_m.stride(1)),
        int(total_heads) * HEAD_DIM,
        int(g_head_bias),
        int(s_main),
        int(eff_q),
        int(pad_end),
        int(tail_rows),
        int(n_splits),
        MAX_SPLITS_C=MAX_TAIL_SPLITS,
        HEAD_DIM_C=HEAD_DIM,
        num_warps=4,
    )


def launch_dit_attn_tail_p2p_uniform(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    s_main: int,
    eff_q: int,
    eff_k: int,
    pad_end: int,
    peer_ptrs: torch.Tensor,
    peer_offsets: torch.Tensor,
    global_head_offset: int,
    total_heads: int = 56,
    num_splits: int | None = None,
    workspace: TailP2PWorkspace | None = None,
) -> None:
    """Uniform ``[1, S, H, 128]`` NHD wrapper around unified Split-KV P2P tail attention."""
    heads = int(q.shape[2])
    if heads > 16:
        raise ValueError(f"Uniform tail P2P supports heads <= 16, got {heads}.")
    ws = workspace if workspace is not None else get_tail_p2p_workspace(q.device)
    launch_dit_attn_tail_p2p(
        q,
        k,
        v,
        tail_meta_dev=ws.identity_meta,
        num_tasks=heads,
        stride_qm=int(q.stride(1)),
        stride_qh=int(q.stride(2)),
        stride_kn=int(k.stride(1)),
        stride_kh=int(k.stride(2)),
        stride_vn=int(v.stride(1)),
        stride_vh=int(v.stride(2)),
        s_main=s_main,
        eff_q=eff_q,
        eff_k=eff_k,
        pad_end=pad_end,
        peer_ptrs=peer_ptrs,
        peer_offsets=peer_offsets,
        total_heads=total_heads,
        q_tok_bias=int(s_main),
        g_head_bias=int(global_head_offset),
        num_splits=num_splits,
        workspace=ws,
    )


def prewarm_tail_p2p(device: torch.device, *, heads: int = 7) -> bool:
    """Compile the single symbolic Stage-1 + Stage-2 Triton pair once per device."""
    if not tail_p2p_triton_available():
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    with _compile_lock:
        if idx in _prewarmed_devices:
            return False
    t0 = time.perf_counter()
    with torch.cuda.device(device):
        # Minimal dummy buffers using non-16-multiple tail_rows/eff_k/pad_end/num_splits so
        # even Triton builds without do_not_specialize hit the exact runtime specialization.
        s_dummy = 517
        pad_dummy = 523
        q_d = torch.zeros((1, s_dummy, heads, HEAD_DIM), dtype=torch.bfloat16, device=device)
        k_d = torch.zeros((1, s_dummy, heads, HEAD_DIM), dtype=torch.bfloat16, device=device)
        v_d = torch.zeros((1, s_dummy, heads, HEAD_DIM), dtype=torch.bfloat16, device=device)
        out_peer = torch.zeros((pad_dummy, 56, HEAD_DIM), dtype=torch.bfloat16, device=device)
        peer_ptrs = torch.full(
            (P2P_WORLD_SIZE,), int(out_peer.data_ptr()), dtype=torch.int64, device=device
        )
        peer_offsets = torch.tensor(
            [0, pad_dummy, pad_dummy, pad_dummy, pad_dummy, pad_dummy, pad_dummy, pad_dummy],
            dtype=torch.int32,
            device=device,
        )
        launch_dit_attn_tail_p2p_uniform(
            q_d,
            k_d,
            v_d,
            s_main=512,
            eff_q=s_dummy,
            eff_k=s_dummy,
            pad_end=pad_dummy,
            peer_ptrs=peer_ptrs,
            peer_offsets=peer_offsets,
            global_head_offset=0,
            total_heads=56,
            num_splits=7,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    with _compile_lock:
        _prewarmed_devices.add(idx)
        _compile_events.append(
            {
                "kernel": "dit_attn_tail_p2p_triton",
                "device": idx,
                "compile_ms": round(elapsed_ms, 3),
            }
        )
    return True


def dit_attn_tail_p2p_cpu_ref(
    q_tasks: list[torch.Tensor],
    k_tasks: list[torch.Tensor],
    v_tasks: list[torch.Tensor],
    dst_global_heads: list[int],
    peer_out_buffers: list[torch.Tensor],
    peer_offsets: list[int],
    *,
    s_main: int,
    eff_q: int,
    pad_end: int,
    num_splits: int = 8,
) -> None:
    """Pure-CPU exact algorithmic mirror of the 2-stage Split-KV P2P tail kernel.

    Used by ``test_cpu_v9.py`` to verify exact split-KV online softmax reduction, peer offset
    routing across arbitrary asymmetric shard boundaries, and exact ``[eff_q, pad_end)`` zero-pad.
    """
    tail_rows = int(eff_q) - int(s_main)
    if tail_rows <= 0:
        return
    assert len(peer_out_buffers) == len(peer_offsets)
    world_size = len(peer_offsets)

    def _route_row(g_row: int) -> tuple[int, int]:
        p_idx = 0
        p_off = peer_offsets[0]
        for k in range(1, world_size):
            if g_row >= peer_offsets[k]:
                p_idx = k
                p_off = peer_offsets[k]
        return p_idx, g_row - p_off

    for q_t, k_t, v_t, g_head in zip(q_tasks, k_tasks, v_tasks, dst_global_heads):
        # q_t: [tail_rows, D], k_t/v_t: [eff_k, D]
        eff_k = int(k_t.shape[0])
        total_n_tiles = (eff_k + _BLOCK_N - 1) // _BLOCK_N
        tiles_per_split = (total_n_tiles + num_splits - 1) // num_splits

        part_m = torch.full((num_splits, tail_rows), float("-inf"), dtype=torch.float32)
        part_l = torch.zeros((num_splits, tail_rows), dtype=torch.float32)
        part_o = torch.zeros((num_splits, tail_rows, HEAD_DIM), dtype=torch.float32)

        q_f32 = q_t.to(torch.float32)
        for s_id in range(num_splits):
            n_start = s_id * tiles_per_split * _BLOCK_N
            n_end = min(eff_k, (s_id + 1) * tiles_per_split * _BLOCK_N)
            if n_start >= n_end:
                continue
            m_i = torch.full((tail_rows,), float("-inf"), dtype=torch.float32)
            l_i = torch.zeros((tail_rows,), dtype=torch.float32)
            acc = torch.zeros((tail_rows, HEAD_DIM), dtype=torch.float32)
            for n_pos in range(n_start, n_end, _BLOCK_N):
                n_hi = min(n_end, n_pos + _BLOCK_N)
                k_blk = k_t[n_pos:n_hi].to(torch.float32)
                v_blk = v_t[n_pos:n_hi].to(torch.float32)
                scores = (q_f32 @ k_blk.transpose(0, 1)) * SCALE_LOG2
                m_ij = scores.max(dim=1).values
                m_new = torch.maximum(m_i, m_ij)
                alpha = torch.where(
                    m_i > float("-inf"), torch.exp2(m_i - m_new), torch.zeros_like(m_i)
                )
                p = torch.exp2(scores - m_new.unsqueeze(1))
                l_i = l_i * alpha + p.sum(dim=1)
                acc = acc * alpha.unsqueeze(1) + (p.to(torch.bfloat16).to(torch.float32) @ v_blk)
                m_i = m_new
            part_m[s_id] = m_i
            part_l[s_id] = l_i
            part_o[s_id] = acc

        # Stage 2: exact FP32 split reduction + P2P scatter
        m_global = part_m.max(dim=0).values
        w = torch.where(
            part_m > float("-inf"),
            torch.exp2(part_m - m_global.unsqueeze(0)),
            torch.zeros_like(part_m),
        )
        l_sum = (w * part_l).sum(dim=0)
        o_sum = (w.unsqueeze(2) * part_o).sum(dim=0)
        inv_l = torch.where(l_sum > 0.0, 1.0 / l_sum, torch.zeros_like(l_sum))
        out_bf16 = (o_sum * inv_l.unsqueeze(1)).to(torch.bfloat16)

        for row_idx in range(tail_rows):
            p_idx, local_r = _route_row(int(s_main) + row_idx)
            peer_out_buffers[p_idx][local_r, g_head, :] = out_bf16[row_idx]

        for g_row in range(int(eff_q), int(pad_end)):
            p_idx, local_r = _route_row(g_row)
            peer_out_buffers[p_idx][local_r, g_head, :].zero_()


__all__ = [
    "CLUSTER_M",
    "DEFAULT_MAX_TAIL_ROWS",
    "HEAD_DIM",
    "MAX_TAIL_SPLITS",
    "SCALE",
    "SCALE_LOG2",
    "TailP2PWorkspace",
    "dit_attn_tail_p2p_cpu_ref",
    "get_tail_compile_stats",
    "get_tail_p2p_workspace",
    "launch_dit_attn_tail_p2p",
    "launch_dit_attn_tail_p2p_uniform",
    "prewarm_tail_p2p",
    "r5_tail_kv_splits",
    "r5_tail_split_enabled",
    "r5_tail_split_mode",
    "r5_tail_split_main_rows",
    "r5_tail_split_max_rows",
    "reset_tail_compile_stats",
    "tail_p2p_triton_available",
]
