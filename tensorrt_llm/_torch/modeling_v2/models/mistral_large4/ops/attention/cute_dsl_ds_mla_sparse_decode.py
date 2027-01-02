# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sparse MQA of one query row per sequence over an fp8_ds_mla pool, 4, 8 or 16 query heads
unpadded: CuTe DSL kernels computing FlashMLA's sm100f sparse fp8 decode, plus a separate
fused combine+V-up op (`cute_dsl_ds_mla_sparse_decode_vup`) for SM107 low-row decode."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _ds_mla_sparse_decode_kernel as _kernel,
)

ROW_BYTES = _kernel.ROW_BYTES
D_NOPE = _kernel.D_NOPE
D_QK = _kernel.D_QK
TOPK = _kernel.TOPK
TILE = 128
#: The real head counts the kernel runs.
HEADS = _kernel.SUPPORTED_HEADS
#: The split-K counts (CTAs per row) a batch can select.
SPLITS = _kernel.SUPPORTED_SPLITS
#: Low/mid-row split-K counts supported on SM103/SM107 (`GLOBAL_SPLITS[0]` is 2-launch global16).
GLOBAL_SPLITS = (16, 32, 8, 4)
#: The most rows the non-direct 2-launch global16 variant runs. A CTA holds a whole SM, so a call
#: also needs its rows x splits CTAs to fit in one wave; past it the cluster split is faster.
GLOBAL_MAX_ROWS = 8
#: The most rows direct split-K + fused/coop combine+V-up runs (1..4: ns=32, 5..9: ns=16, 10..19: ns=8,
#: 20..38: ns=4).
GLOBAL_DIRECT_MAX_ROWS = 38
#: Optimal V-block parallelism for fused combine+V-up on SM103/SM107.
VUP_BLOCKS = _kernel.VUP_BLOCKS
VUP_BLOCKS_SUPPORTED = (2, 4, 8)
_VUP_CTAS_PER_SM = 3
#: Maximum rows using 32-way direct split-K before 16-way split-K runs.
_DIRECT_NS32_MAX_ROWS = 4
#: Default number of pre-allocated per-stream FP32 partial workspace slots.
_WS_SLOTS = 8
_BAR_SLOT_BY_NS = {8: 0, 16: 1, 32: 2}

#: The tp4 / tep4 (16 heads) and tp8 / tep8 (8 heads) targets at their 1M config (max_seq_len
#: 1048576, chunked prefill, 16 sequences): top-2048 selections over keys up to 1048576 in the
#: fp8_ds_mla pool's 32-token pages of 63 KV-owner rows per block.
_1M = dict(topk=2048, kv_len=1048576, page_size=32, owners=63)
#: The 1M pools by block count: the delivered 1M tp4 boot's 74183 (above the 72757 a 1M tep4
#: rank's boot measured), the far end 107917 (the far cells of the 1M attention entries), and
#: the 147456-block bound (a 1M tep8 rank held 114326). Every one puts slots past 2**31 bytes.
_BOOT_BLOCKS, _FAR_BLOCKS, _BOUND_BLOCKS = 74183, 107917, 147456


class _WorkspacePool:
    """Pre-allocated FP32 partial workspace + per-split monotonic barrier slots keyed by CUDA stream.

    Avoids tensor allocation during CUDA-graph capture while keeping concurrent streams isolated.
    """

    def __init__(
        self,
        device_index: int,
        *,
        max_rows: int,
        num_heads: int,
        num_slots: int = _WS_SLOTS,
        max_row_splits: int | None = None,
    ) -> None:
        self._device = torch.device("cuda", device_index)
        self._max_rows = max_rows
        row_splits = max_row_splits if max_row_splits is not None else max_rows * max(GLOBAL_SPLITS)
        self._partials_len = row_splits * num_heads * 516
        self._lock = threading.Lock()
        self._slots: list[torch.Tensor] = [self._alloc_slot() for _ in range(num_slots)]
        self._bar_slots: list[torch.Tensor] = [self._alloc_bar() for _ in range(num_slots)]
        self._stream_to_slot: dict[int, int] = {}
        self._next_free = 0

    def _alloc_slot(self) -> torch.Tensor:
        return torch.empty(self._partials_len, dtype=torch.float32, device=self._device)

    def _alloc_bar(self) -> torch.Tensor:
        return torch.zeros(
            (3, self._max_rows * _kernel.COOP_BAR_ROW_STRIDE),
            dtype=torch.int32,
            device=self._device,
        )

    def _slot_index(self) -> int | None:
        sid = int(torch.cuda.current_stream(self._device).cuda_stream)
        with self._lock:
            idx = self._stream_to_slot.get(sid)
            if idx is not None:
                return idx
            if self._next_free < len(self._slots):
                idx = self._next_free
                self._next_free += 1
                self._stream_to_slot[sid] = idx
                return idx
            if torch.cuda.is_current_stream_capturing():
                return None
            idx = len(self._slots)
            self._slots.append(self._alloc_slot())
            self._bar_slots.append(self._alloc_bar())
            self._next_free = idx + 1
            self._stream_to_slot[sid] = idx
            return idx

    def for_current_stream(self) -> torch.Tensor | None:
        idx = self._slot_index()
        return None if idx is None else self._slots[idx]

    def bar_for_current_stream(self, num_splits: int) -> torch.Tensor | None:
        idx = self._slot_index()
        if idx is None or num_splits not in _BAR_SLOT_BY_NS:
            return None
        return self._bar_slots[idx][_BAR_SLOT_BY_NS[num_splits]]


@dataclass(frozen=True)
class CompiledDsMlaSparseDecode:
    """Every split variant a batch can select, for one head count on one device, and the SM
    count the selection reads."""

    device_index: int
    num_heads: int
    num_sms: int
    fns: Mapping[int, Callable]
    global_fns: tuple[Callable, Callable] | None = None
    global_direct_fns: Mapping[int, tuple[Callable, Callable]] | None = None
    combine_vup_fns: Mapping[tuple[int, int], Callable] | None = None
    coop_direct_vup_fns: Mapping[tuple[int, bool], Callable] | None = None
    direct_fns: Mapping[int, Callable] | None = None
    workspaces: _WorkspacePool | None = None
    is_sm103: bool = True


def pick_vup_blocks(rows: int, num_heads: int, num_sms: int, *, is_sm103: bool = True) -> int:
    """Choose the largest supported V-block split fitting one combine+V-up wave."""
    if not is_sm103 and num_heads == 16 and rows <= GLOBAL_MAX_ROWS:
        return VUP_BLOCKS
    budget = num_sms * _VUP_CTAS_PER_SM
    for vb in reversed(VUP_BLOCKS_SUPPORTED):
        if rows * num_heads * vb <= budget:
            return vb
    return VUP_BLOCKS_SUPPORTED[0]


#: Maximum ``rows * num_heads`` where fused combine+V-up fits one 3-CTA/SM wave (224 * 2 <= 456)
#: and beats 2-launch global direct + bmm_out on GB300.
_FUSED_VUP_MAX_ROW_HEADS = 224


def _use_evict_first_kv(num_heads: int, num_splits: int) -> bool:
    """Whether TMA KV gathers use L2::evict_first for this (heads, splits) cell."""
    del num_splits
    return num_heads <= 8


def _coop_direct_vup_modes(num_heads: int) -> tuple[tuple[int, bool], ...]:
    """Compiled (num_splits, evict_first_kv) cooperative combine+V-up variants per head count.

    All head counts intentionally stay restricted to ``num_splits == 32`` (``num_kt == 1``,
    dedicated ``sVb`` with 155–203 KiB SMEM); ``num_splits == 16`` (``num_kt == 2``, 226.15 KiB
    SMEM aliasing ``sVb`` onto ``sKV[0]``) triggered a TP16-only multi-GPU SM103 CUDA 719 launch
    failure localized in commit ``0e86da0001`` that could not be reproduced on 1-GPU sanitizers, so
    ``(H=4, ns=16)`` remains disabled until 4N/16G silicon root-cause verification proves it safe.
    """
    if num_heads == 4:
        return ((32, False),)
    if num_heads == 8:
        return ((32, True), (32, False))
    return ((32, True),)


def _coop_direct_vup_key(
    num_heads: int, rows: int, num_splits: int, *, is_sm103: bool = True
) -> tuple[int, bool] | None:
    """Select single-launch cooperative combine+V-up variant for winning low-row (H, M, ns) cells."""
    if num_splits != 32:
        return None
    if num_heads == 4:
        return (32, False)
    if num_heads == 8:
        return (32, rows == 1)
    if num_heads == 16:
        return (32, True) if is_sm103 else None
    return None


def _select_low_row_direct_splits(
    rows: int,
    num_sms: int,
    available_splits: Mapping[int, object] | tuple[int, ...],
    *,
    allow_ns8: bool,
    num_heads: int = 16,
) -> int | None:
    del num_heads
    max_rows = GLOBAL_DIRECT_MAX_ROWS if allow_ns8 else GLOBAL_MAX_ROWS
    if not (1 <= rows <= max_rows):
        return None
    splits = (32, 16, 8, 4) if allow_ns8 else (32, 16)
    for ns in splits:
        if ns == 32 and rows > _DIRECT_NS32_MAX_ROWS:
            continue
        if ns in available_splits and rows * ns <= num_sms:
            return ns
    return None


def build(
    device_id: int, *, num_heads: int, use_pdl: bool | None = None
) -> CompiledDsMlaSparseDecode:
    """Compile the cluster variants, direct req-index variants, and SM103/SM107 low-row
    direct/combine+V-up and single-launch cooperative combine+V-up variants.

    The compiled object owns code and pre-allocated FP32 partial workspace slots; caller outputs
    belong to PyTorch's allocator and CUDA graph pools. When ``use_pdl`` is omitted, PDL follows
    ``TRTLLM_ENABLE_PDL`` at build time.
    """
    pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
    with torch.cuda.device(device_id):
        fns = {ns: _kernel.compile_variant(num_heads, ns, device_id, use_pdl=pdl) for ns in SPLITS}
        direct_fns = {
            ns: _kernel.compile_direct_variant(num_heads, ns, device_id, use_pdl=pdl)
            for ns in SPLITS
        }
        num_sms = torch.cuda.get_device_properties(device_id).multi_processor_count
        global_fns = None
        global_direct_fns: dict[int, tuple[Callable, Callable]] | None = None
        combine_vup_fns: dict[tuple[int, int], Callable] | None = None
        coop_direct_vup_fns: dict[tuple[int, bool], Callable] | None = None
        workspaces: _WorkspacePool | None = None
        cap = torch.cuda.get_device_capability(device_id)
        is_sm103 = cap == (10, 3)
        if cap in ((10, 3), (10, 7)):
            global_fns = _kernel._compile_global_variant(
                num_heads, GLOBAL_SPLITS[0], device_id, use_pdl=pdl
            )
            global_direct_fns = {
                ns: _kernel.compile_global_direct_variant(
                    num_heads,
                    ns,
                    device_id,
                    evict_first_kv=_use_evict_first_kv(num_heads, ns),
                    use_pdl=pdl,
                )
                for ns in GLOBAL_SPLITS
            }
            coop_direct_vup_fns = {
                (ns, ev): _kernel.compile_coop_direct_vup_variant(
                    num_heads, ns, device_id, evict_first_kv=ev, use_pdl=pdl
                )
                for ns, ev in _coop_direct_vup_modes(num_heads)
            }
            vup_keys: set[tuple[int, int]] = set()
            for r in range(1, GLOBAL_DIRECT_MAX_ROWS + 1):
                if r * num_heads > _FUSED_VUP_MAX_ROW_HEADS:
                    continue
                ns = _select_low_row_direct_splits(
                    r, num_sms, global_direct_fns, allow_ns8=True, num_heads=num_heads
                )
                if ns is not None:
                    vup_keys.add((ns, pick_vup_blocks(r, num_heads, num_sms, is_sm103=is_sm103)))
                if r <= GLOBAL_MAX_ROWS and r * GLOBAL_SPLITS[0] <= num_sms:
                    vup_keys.add(
                        (
                            GLOBAL_SPLITS[0],
                            pick_vup_blocks(r, num_heads, num_sms, is_sm103=is_sm103),
                        )
                    )
            combine_vup_fns = {
                (ns, vb): _kernel.compile_combine_vup_variant(
                    num_heads, ns, vb, device_id, use_pdl=pdl
                )
                for ns, vb in sorted(vup_keys)
            }
            max_row_splits = min(GLOBAL_DIRECT_MAX_ROWS * max(GLOBAL_SPLITS), num_sms)
            workspaces = _WorkspacePool(
                device_id,
                max_rows=GLOBAL_DIRECT_MAX_ROWS,
                num_heads=num_heads,
                max_row_splits=max_row_splits,
            )
    return CompiledDsMlaSparseDecode(
        device_index=device_id,
        num_heads=num_heads,
        num_sms=num_sms,
        fns=fns,
        global_fns=global_fns,
        global_direct_fns=global_direct_fns,
        combine_vup_fns=combine_vup_fns,
        coop_direct_vup_fns=coop_direct_vup_fns,
        direct_fns=direct_fns,
        workspaces=workspaces,
        is_sm103=is_sm103,
    )


def supports_fused_vup(
    rows: int, compiled: CompiledDsMlaSparseDecode, *, direct: bool = True
) -> bool:
    """Whether fused combine+V-up serves `rows` on this compiled SparseMLA bundle."""
    if getattr(compiled, "combine_vup_fns", None) is None or rows < 1:
        return False
    if rows * compiled.num_heads > _FUSED_VUP_MAX_ROW_HEADS:
        return False
    if direct and compiled.global_direct_fns:
        return _pick_low_row_direct_splits(rows, compiled, allow_ns8=True) is not None
    return rows <= GLOBAL_MAX_ROWS and rows * GLOBAL_SPLITS[0] <= compiled.num_sms


def _pick_low_row_direct_splits(
    rows: int, compiled: CompiledDsMlaSparseDecode, *, allow_ns8: bool = False
) -> int | None:
    """Choose split-K count fitting in one SM wave for low/mid-row direct decode."""
    if not compiled.global_direct_fns:
        return None
    return _select_low_row_direct_splits(
        rows,
        compiled.num_sms,
        compiled.global_direct_fns,
        allow_ns8=allow_ns8,
        num_heads=compiled.num_heads,
    )


def _runs_global(rows: int, compiled: CompiledDsMlaSparseDecode) -> bool:
    """Whether a call with `rows` rows runs the SM107 2-launch global-index variant."""
    return (
        compiled.global_fns is not None
        and 1 <= rows <= GLOBAL_MAX_ROWS
        and rows * GLOBAL_SPLITS[0] <= compiled.num_sms
    )


def _acquire_workspace(
    rows: int, num_splits: int, compiled: CompiledDsMlaSparseDecode, device: torch.device
) -> torch.Tensor:
    ws = compiled.workspaces.for_current_stream() if compiled.workspaces is not None else None
    need = rows * num_splits * compiled.num_heads * 516
    if ws is not None and ws.numel() >= need:
        return ws[:need].view(rows, num_splits, compiled.num_heads, 516)
    return torch.empty(
        (rows, num_splits, compiled.num_heads, 516), dtype=torch.float32, device=device
    )


def _resolve_req_indices(
    indices: torch.Tensor,
    req_id: torch.Tensor | None,
    block_table: torch.Tensor | None,
    block_size: int,
    stride_factor: int,
    layer_id: int,
) -> torch.Tensor:
    if req_id is None or block_table is None:
        return indices
    tok = indices.long()
    max_blocks = block_table.shape[1]
    block = torch.div(tok, block_size, rounding_mode="floor")
    in_block = tok - block * block_size + layer_id * block_size
    valid = (tok >= 0) & (block < max_blocks)
    rows_idx = req_id.long().unsqueeze(1).expand_as(tok)
    if max_blocks > 0:
        base = block_table.long()[rows_idx, block.clamp(0, max_blocks - 1)]
        valid &= base >= 0
        return torch.where(valid, base * stride_factor + in_block, torch.full_like(tok, -1)).to(
            torch.int32
        )
    return torch.full_like(indices, -1)


def _decode_latent_reference(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    h_out: int,
    *,
    req_id: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    block_size: int = 0,
    stride_factor: int = 0,
    layer_id: int = 0,
) -> torch.Tensor:
    indices = _resolve_req_indices(
        indices, req_id, block_table, block_size, stride_factor, layer_id
    )
    flat = kv_cache.view(torch.uint8).reshape(-1, ROW_BYTES)
    res = torch.zeros((q.shape[0], h_out, D_NOPE), dtype=torch.float32, device=q.device)
    with true_fp32_matmul():
        for r in range(q.shape[0]):
            idx = indices[r]
            idx = idx[idx >= 0].long()
            if idx.numel() == 0:
                continue
            rows = flat[idx]
            codes = rows[:, :D_NOPE].contiguous().view(torch.float8_e4m3fn).float()
            scale = rows[:, D_NOPE : D_NOPE + 16].contiguous().view(torch.float32)
            nope = (codes.view(-1, D_NOPE // TILE, TILE) * scale.unsqueeze(-1)).view(-1, D_NOPE)
            rope = rows[:, D_NOPE + 16 :].contiguous().view(torch.bfloat16).float()
            k = torch.cat([nope, rope], 1)
            s = (q[r, :h_out].float() @ k.T) * softmax_scale
            res[r] = torch.softmax(s, -1) @ nope
    return res


def _validate_common_decode_inputs(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    *,
    compiled: CompiledDsMlaSparseDecode,
    expected_out_dim: int,
    req_id: torch.Tensor | None,
    block_table: torch.Tensor | None,
    block_size: int,
    stride_factor: int,
    layer_id: int,
) -> int:
    heads = out.shape[1]
    if heads not in HEADS or heads != compiled.num_heads:
        raise ValueError(
            f"{heads} heads: the kernel runs {HEADS}, compiled for {compiled.num_heads}"
        )
    if q.dim() != 3 or q.shape[1] < heads or q.shape[2] != D_QK:
        raise ValueError(f"q must be [rows, h_q >= {heads}, {D_QK}]")
    if out.shape[0] != q.shape[0] or out.shape[2] != expected_out_dim:
        raise ValueError(f"out must be [rows, heads, {expected_out_dim}]")
    if indices.shape != (q.shape[0], TOPK) or indices.dtype != torch.int32:
        raise ValueError(f"indices must be int32 [rows, {TOPK}] slots")
    if kv_cache.shape[-1] != ROW_BYTES or kv_cache.dim() != 4 or kv_cache.shape[2] != 1:
        raise ValueError("kv_cache must be [pages, page_size, 1, 656]")
    if q.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise ValueError("q and out must be bf16")
    for name, t in (("q", q), ("kv_cache", kv_cache), ("indices", indices), ("out", out)):
        if not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError(f"{name} must be contiguous and 16-byte aligned")
        if t.device.index != compiled.device_index:
            raise ValueError(f"{name} is not on the compiled device")
    if (req_id is None) != (block_table is None):
        raise ValueError("req_id and block_table must be passed together")
    if req_id is not None and block_table is not None:
        if (
            req_id.shape != (q.shape[0],)
            or req_id.dtype != torch.int32
            or not req_id.is_contiguous()
        ):
            raise ValueError(f"req_id must be contiguous int32 [{q.shape[0]}]")
        if block_table.dim() != 2 or block_table.dtype != torch.int32 or block_table.stride(1) != 1:
            raise ValueError("block_table must be 2D int32 with unit last-dim stride")
        if block_size <= 0 or stride_factor <= 0 or layer_id < 0:
            raise ValueError("block_size, stride_factor must be > 0 and layer_id >= 0")
        if (layer_id + 1) * block_size > stride_factor:
            raise ValueError("layer_id exceeds page stride_factor")
        if (
            req_id.device.index != compiled.device_index
            or block_table.device.index != compiled.device_index
        ):
            raise ValueError("req_id and block_table must be on the compiled device")
    return heads


def splits_for(rows: int, compiled: CompiledDsMlaSparseDecode) -> int:
    """The split-K count a call with `rows` rows runs."""
    if _runs_global(rows, compiled):
        return GLOBAL_SPLITS[0]
    return _kernel.pick_splits(rows, compiled.num_sms)


class CuteDslDsMlaSparseDecode(OpWrapper):
    """For every query row r and head h < `out.shape[1]`::

        K[j]   = [e4m3(row_j[:512]) * tile_scale_j (per 128) | bf16(row_j[528:656])]
        p      = softmax_j(softmax_scale * q[r, h] . K[j]),  j in indices[r] (-1 skipped)
        out[r, h] = sum_j p[j] * K[j][:512]

    `kv_cache`: uint8 `[pages, page_size, 1, 656]`, contiguous; a slot is
    `page * page_size + offset`. `indices`: int32 `[rows, 2048]` slots (or request-local token
    indices when `req_id` and `block_table` are passed), -1 padded, contiguous. `q`: bf16
    `[rows, h_q, 576]`, contiguous, the real heads first: h_q is the caller's scratch width
    and `out` (bf16 `[rows, heads, 512]`, contiguous) names how many heads are real, 4, 8 or 16.
    `compiled`: `build(device, num_heads=heads)`. Writes `out` and returns it.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    # spec: `rows` sequences of one query row, `heads` real heads read from a `h_q`-head
    # query, `topk` slots over `kv_len`-token sequences in a pool of `pages` pages of
    # `page_size` x `owners` rows; `layers` calls; `captured` replays from a CUDA graph;
    # `holes` scatters -1 through short rows; `nope` zeroes the rope halves.
    # The "1M" cells build a pool of `blocks` blocks on the device, every byte 0xFF (e4m3,
    # fp32 and bf16 NaN) but one owner row of the pages 16 decode sequences hold (keys
    # `kv_len`, `kv_len` - 31, ... down to 1); a row r is a decode row of sequence r % 16;
    # `far` puts those pages at the pool's top and the first sequence's last key on its top
    # block; `graph_batches` captures each batch and replays it on new queries and slots;
    # `q_offset` makes q and out tail views from that row of a 32768-row step scratch.
    CELLS: tuple[Cell, ...] = (
        tuple(
            Cell(
                why=f"tep4/tp4 decode batch {b}: 16 heads, graph replay, 3 layers",
                spec=dict(
                    rows=b,
                    heads=16,
                    h_q=16,
                    topk=2048,
                    kv_len=32768,
                    page_size=32,
                    owners=63,
                    pages=1100 * b // 16 + 64,
                    layers=3,
                    captured=True,
                ),
            )
            for b in (1, 2, 4, 8, 16)
        )
        + tuple(
            Cell(
                why=f"tp4 decode batch {b}: 16 heads, graph replay ({s} CTAs per row)",
                spec=dict(
                    rows=b,
                    heads=16,
                    h_q=16,
                    topk=2048,
                    kv_len=32768,
                    page_size=32,
                    owners=63,
                    pages=1100 * b // 16 + 64,
                    layers=2,
                    captured=True,
                ),
            )
            for b, s in ((32, 4), (64, 2), (128, 1), (256, 1))
        )
        + tuple(
            Cell(
                why=f"tep8/tp8 decode batch {b}: 8 heads, graph replay, 3 layers",
                spec=dict(
                    rows=b,
                    heads=8,
                    h_q=8,
                    topk=2048,
                    kv_len=32768,
                    page_size=32,
                    owners=63,
                    pages=1100 * b // 16 + 64,
                    layers=3,
                    captured=True,
                ),
            )
            for b in (1, 2, 4, 8, 16, 64, 256)
        )
        + (
            Cell(
                why="mixed step: generation rows behind context rows read 16 of the "
                "prefill scratch's 64 heads",
                spec=dict(
                    rows=24,
                    heads=16,
                    h_q=64,
                    topk=2048,
                    kv_len=9000,
                    page_size=32,
                    owners=63,
                    pages=512,
                    layers=1,
                ),
            ),
            Cell(
                why="mixed step at world 8: 8 of the prefill scratch's 64 heads",
                spec=dict(
                    rows=5,
                    heads=8,
                    h_q=64,
                    topk=2048,
                    kv_len=9000,
                    page_size=32,
                    owners=63,
                    pages=512,
                    layers=1,
                ),
            ),
            Cell(
                why="short sequences: -1 tails and scattered holes",
                spec=dict(
                    rows=16,
                    heads=16,
                    h_q=16,
                    topk=2048,
                    kv_len=700,
                    page_size=32,
                    owners=63,
                    pages=512,
                    layers=1,
                    holes=True,
                ),
            ),
            Cell(
                why="short sequences at 8 heads: -1 tails and scattered holes",
                spec=dict(
                    rows=40,
                    heads=8,
                    h_q=8,
                    topk=2048,
                    kv_len=700,
                    page_size=32,
                    owners=63,
                    pages=512,
                    layers=1,
                    holes=True,
                ),
            ),
            Cell(
                why="NoPE layer: zero query and key rope halves",
                spec=dict(
                    rows=16,
                    heads=16,
                    h_q=16,
                    topk=2048,
                    kv_len=9000,
                    page_size=32,
                    owners=63,
                    pages=512,
                    layers=1,
                    nope=True,
                ),
            ),
        )
        # The tep4/tp4 and tep8/tp8 cells at 64-token pages: the same rows, heads, top-k,
        # lengths and graph replays, half the pages for the same token capacity.
        + tuple(
            Cell(
                why=f"64-token pages: decode batch {b}: {h} heads, graph replay, 3 layers",
                spec=dict(
                    rows=b,
                    heads=h,
                    h_q=h,
                    topk=2048,
                    kv_len=32768,
                    page_size=64,
                    owners=63,
                    pages=550 * b // 16 + 32,
                    layers=3,
                    captured=True,
                ),
            )
            for h in (16, 8)
            for b in (1, 4, 16, 64)
        )
        + (
            Cell(
                why="64-token pages: short sequences: -1 tails and scattered holes",
                spec=dict(
                    rows=16,
                    heads=16,
                    h_q=16,
                    topk=2048,
                    kv_len=700,
                    page_size=64,
                    owners=63,
                    pages=256,
                    layers=1,
                    holes=True,
                ),
            ),
            Cell(
                why="64-token pages: NoPE layer: zero query and key rope halves",
                spec=dict(
                    rows=16,
                    heads=16,
                    h_q=16,
                    topk=2048,
                    kv_len=9000,
                    page_size=64,
                    owners=63,
                    pages=256,
                    layers=1,
                    nope=True,
                ),
            ),
        )
    )
    # The 1M config's call sites: DecodeTarget's generation rows (captured at every batch the
    # LLM API's default list reaches, 1..16) at 16 and 8 heads on the boot, far and bound pools,
    # the larger batches every split variant runs, PrefillTarget._attn_gen's generation rows
    # behind a chunk (16 / 8 of the prefill scratch's 64 heads, tail views of the step's
    # scratch), a NoPE layer's shared row, and the boot captures' short keys.
    CELLS += (
        Cell(
            why="1M tp4/tep4 decode graphs at every batch 1..16, boot pool (large): 16 heads, "
            "74183 blocks (98.1 GB), rows of 1048576 keys down to 1, the pool's last slot read, "
            "3 layers",
            spec=dict(
                _1M,
                rows=16,
                heads=16,
                h_q=16,
                blocks=_BOOT_BLOCKS,
                layers=3,
                captured=True,
                graph_batches=tuple(range(1, 17)),
                far=True,
                large=True,
            ),
        ),
        Cell(
            why="1M tp8/tep8 decode graphs at every batch 1..16, bound pool (large): 8 heads, "
            "147456 blocks (195 GB), the top slot read, 3 layers",
            spec=dict(
                _1M,
                rows=16,
                heads=8,
                h_q=8,
                blocks=_BOUND_BLOCKS,
                layers=3,
                captured=True,
                graph_batches=tuple(range(1, 17)),
                far=True,
                large=True,
            ),
        ),
        Cell(
            why="1M tp4/tep4 decode graph 16, far pool (large): 107917 blocks (142.7 GB), the "
            "top slot read at byte 1.427e11, 3 layers",
            spec=dict(
                _1M,
                rows=16,
                heads=16,
                h_q=16,
                blocks=_FAR_BLOCKS,
                layers=3,
                captured=True,
                far=True,
                large=True,
            ),
        ),
        Cell(
            why="1M decode batches 32, 64, 128 and 256 at 16 heads (every split variant), keys to "
            "1048576 on the boot pool (large), captured",
            spec=dict(
                _1M,
                rows=256,
                heads=16,
                h_q=16,
                blocks=_BOOT_BLOCKS,
                layers=2,
                captured=True,
                graph_batches=(32, 64, 128, 256),
                far=True,
                large=True,
            ),
        ),
        Cell(
            why="1M decode batches 32, 64 and 256 at 8 heads, keys to 1048576 on the boot pool "
            "(large), captured",
            spec=dict(
                _1M,
                rows=256,
                heads=8,
                h_q=8,
                blocks=_BOOT_BLOCKS,
                layers=2,
                captured=True,
                graph_batches=(32, 64, 256),
                far=True,
                large=True,
            ),
        ),
        Cell(
            why="1M tp4/tep4 mixed step's 13 generation rows (large): 16 of the prefill scratch's "
            "64 heads, q and out tail views from row 32755 of a 32768-row scratch, boot pool",
            spec=dict(
                _1M,
                rows=13,
                heads=16,
                h_q=64,
                blocks=_BOOT_BLOCKS,
                layers=3,
                q_offset=32755,
                far=True,
                large=True,
            ),
        ),
        Cell(
            why="1M tp8/tep8 mixed step's 16 generation rows (large): 8 of the prefill scratch's "
            "64 heads, q and out tail views from row 32752, boot pool",
            spec=dict(
                _1M,
                rows=16,
                heads=8,
                h_q=64,
                blocks=_BOOT_BLOCKS,
                layers=3,
                q_offset=32752,
                far=True,
                large=True,
            ),
        ),
        Cell(
            why="1M NoPE decode graph 16 (large): owner row 35 as its nine sharers read it, zero "
            "query and key rope halves, boot pool",
            spec=dict(
                _1M,
                rows=16,
                heads=16,
                h_q=16,
                blocks=_BOOT_BLOCKS,
                layers=9,
                captured=True,
                nope=True,
                far=True,
                large=True,
            ),
        ),
        Cell(
            why="1M pre-merge decode graphs at every batch 1..16 to 2049 keys (2048 of 2049 "
            "valid, -1 tails below 2048), 16 heads, a 512-block pool",
            spec=dict(
                _1M,
                rows=16,
                heads=16,
                h_q=16,
                kv_len=2049,
                blocks=512,
                layers=3,
                captured=True,
                graph_batches=tuple(range(1, 17)),
            ),
        ),
    )

    CELLS += tuple(
        Cell(
            why=f"DSpark 1M mixed step (large): 13 four-token verification blocks, {h} heads "
            "in the prefill scratch's 64 heads, tail view after 32716 context rows",
            spec=dict(
                _1M,
                rows=52,
                heads=h,
                h_q=64,
                blocks=_BOOT_BLOCKS,
                layers=3,
                q_offset=32716,
                far=True,
                large=True,
            ),
        )
        for h in (8, 16)
    )

    CELLS += (
        Cell(
            why="tp16 decode batch 4: 4 heads, graph replay, 3 layers",
            spec=dict(
                rows=4,
                heads=4,
                h_q=4,
                topk=2048,
                kv_len=32768,
                page_size=32,
                owners=63,
                pages=339,
                layers=3,
                captured=True,
            ),
        ),
        Cell(
            why="tp16 decode batch 16: 4 heads with direct req-index lookup",
            spec=dict(
                rows=16,
                heads=4,
                h_q=4,
                topk=2048,
                kv_len=32768,
                page_size=32,
                owners=63,
                pages=1164,
                layers=2,
                direct=True,
            ),
        ),
        Cell(
            why="tp4 low-row decode batch 4: 16 heads with SM107 direct req-index global split",
            spec=dict(
                rows=4,
                heads=16,
                h_q=16,
                topk=2048,
                kv_len=32768,
                page_size=32,
                owners=63,
                pages=339,
                layers=2,
                direct=True,
            ),
        ),
    )

    note = """
    Call sites: the mistral_large4 NVFP4 tp4 and tep4 deployments (also run at world 8 as tp8
    and tep8), the generation rows of every layer, decode and mixed steps. Kernel (sm_103):
    `_ds_mla_sparse_decode_kernel`, one launch, split-K partials merged in the cluster.
    On SM107, rows 1 to 8 whose 16 CTAs per row fit in one wave of the SMs instead
    run 16 independent split CTAs per row and one combine launch. The FP32 partial
    workspace has 516 elements per (row, split, head), including the 512-wide
    normalized output and LSE. When the compiled workspace pool holds a per-stream
    buffer large enough for the launch, it is reused; otherwise a workspace tensor
    is allocated via PyTorch, preserving stream and graph-pool lifetimes. Other
    shapes and devices use the original cluster path.
    It replaces flash_mla_sparse_decode's head64 kernel on these targets, which needs the
    query padded to 64 heads, a scheduler kernel and a combine kernel.

    Numerics: FlashMLA's (15f13e5, built --use_fast_math), operation for operation. Stage,
    FlashMLA (csrc/sm100/decode/head64/kernel.cuh unless named) -> this kernel:
      scale        sparse_decode.h:387, common.h:12: fp32 sm_scale * 1.44269504f
                   -> scale_log2_of, the same fp32 product on the host.
      K/V dequant  :708 cvt.rz.ue8m0x2.f32 of the fp32 scales, :788 cvt.rn.bf16x2.ue8m0x2,
                   :802 helpers.h fp8x2_to_bf16x2_with_scale (bf16(e4m3) * bf16 scale)
                   -> the same two PTX conversions, cvt e4m3x2 -> bf16x2, mul.rn.bf16x2.
                   Rope bf16 as stored. Invalid slots: :703/:710 TMA coordinate -1 and
                   scale bytes 0 -> TMA zero-fills the row (codes and scales 0); the
                   token is masked below either way, so K and V of it never reach a sum.
      Q            bf16 as given (UTCCP into TMEM, :465) -> TMA into SMEM, bf16.
      QK           :542 rope (clear) then :552 NoPE, a dual GEMM: two fp32 accumulators,
                   half 0 = rope[0:32], NoPE chunks 0,2,4,6; half 1 = rope[32:64], chunks
                   1,3,5,7; K = 16 per MMA in that order; :192 float2_add (add.rn.f32)
                   of the halves -> two TMEM accumulators fed in the same order, add.rn.
      mask         :215 p = -inf for an invalid token -> the same select.
      row max      :222 max of the raw scores, :224 * sm_scale_div_log2 (mul.ftz), :229
                   max with the other 32 tokens -> max over the tile's 64 tokens, then
                   mul.ftz (max commutes with the monotone product).
      real max     :230 real_mi = max(real_mi, cur) -> the same.
      rescale vote :231 __any_sync(cur - mi > 6.0f) over the warp's 32 heads (16 real +
                   16 zero-query heads at 16 real; the zero heads never vote after the
                   first valid tile and vote with the real ones on it) -> OR over the
                   real heads of sub.ftz(cur, mi) > 6.
      new max      :240-244 1.0f / max(cur, mi), exp2f(mi - new_max) -> ex2.approx.ftz of
                   sub.ftz, exactly 1.0 when the max stays.
      exponent     :254 float2_fma (fma.rn.f32) of p, scale, -new_max; :255 exp2f
                   (ex2.approx.ftz) -> the same two instructions.
      P            :258 __float22bfloat162_rn -> cvt.rn.bf16x2.f32.
      denominator  :257 cur_sum += d (add.rn.f32, even and odd tokens of each 32-token
                   half in order), :260 li = fma(li, scale_for_old, x + y) (fma.ftz,
                   add.ftz), :311 li(tokens 0-31) + li(32-63) -> warps 4-5 sum the fp32 P
                   the softmax hands over in that order with those instructions.
      O rescale    :269-283 if block != first and voted: float2_mul (mul.rn.f32) in TMEM
                   -> the same condition and mul.rn.f32, before the tile's PV.
      PV           :580 bf16 P x bf16 V, fp32 accumulation in TMEM, K = 16 tokens per MMA
                   in token order, cleared on the first block -> the same, swapped
                   (O^T = V^T P^T).
      no valid key :301-306 li = 0, mi = -inf -> the same.
      no split     :346 li == 0 ? 0 : __fdividef(1, li + exp2f(-inf - mi)) (= li),
                   :358 float2_mul, :359 __float22bfloat162_rn -> div.approx.ftz,
                   mul.rn.f32, cvt.rn.bf16x2.f32.
      split        :387 __fdividef(1, li), :400 float2_mul into fp32 o_accum, :321
                   lse = log2f(li) + mi -> div.approx.ftz, mul.rn.f32 into the fp32
                   partial in shared memory, lg2.approx.ftz + add.ftz.
      combine      combine.cu:84-88 max lse (0 when -inf), :93-96 sum of exp2f(lse - max)
                   over a xor butterfly, :98 global = sum == 0 ? +inf : log2f(sum) + max,
                   :117 w = exp2f(lse - global), :136 result += w * o (fma.ftz from 0, in
                   split order), :154 bf16 -> the same operations and order, through the
                   cluster's shared memory.
    What is not FlashMLA's: the split partition. FlashMLA's scheduler gives every
    partition ceil(37 B / 152) + 5 block-units of load (32 blocks + 5 overhead per row), so
    a row's split count moves with the batch (32 one-block splits at 1-4 rows, 8 at 16, 4
    at 32, 2 at 64, 1 at 128); this kernel splits a row in 8, 4, 2 or 1 equal parts by
    batch (`_kernel.pick_splits`). Where the two partitions coincide the output is
    bit-identical to FlashMLA's (the GPU test checks it at 16/32/64/128 rows, 16 and 8
    heads, with holes and NoPE). Elsewhere the partition sets which tile maxima the online
    softmax rescales against and which partials the combine merges -- a reordering of the
    same fp32 sums, with P rounded to bf16 against a different running max.

    Addressing: a pool row is fetched whole by a TMA `tile::gather4` of the pool viewed
    `[rows, 82]` int64 (row index int32, byte offset row * 656 in the TMA unit's 64-bit
    address); the index ring, the query and the output are addressed per row from int32
    offsets under 2**31. At the 1M config's pools (74183 to 147456 blocks of 63 x 32 rows,
    up to 2.97e8 rows and 1.95e11 bytes) the gathers read past 2**31 and 2**32 bytes; the
    "1M" cells read the pool's top slot. Keys up to 1048576 change nothing else: the kernel
    sees 2048 slots a row whatever the sequence. The 1M cells are bitwise FlashMLA's output
    where the partitions coincide (16 / 32 / 64 / 128 rows, 16 and 8 heads, on the boot
    pool), as the 32K ones are.
    """

    def __call__(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        softmax_scale: float,
        out: torch.Tensor,
        *,
        compiled: CompiledDsMlaSparseDecode,
        req_id: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        block_size: int = 0,
        stride_factor: int = 0,
        layer_id: int = 0,
    ) -> torch.Tensor:
        direct = req_id is not None and block_table is not None
        rows = q.shape[0]
        if direct:
            low_ns = _pick_low_row_direct_splits(rows, compiled, allow_ns8=True)
            if (
                low_ns is not None
                and compiled.global_direct_fns is not None
                and low_ns in compiled.global_direct_fns
            ):
                workspace = _acquire_workspace(rows, low_ns, compiled, q.device)
                return _kernel.launch_global_direct(
                    compiled.global_direct_fns[low_ns],
                    q,
                    kv_cache,
                    indices,
                    out,
                    softmax_scale,
                    workspace,
                    req_id=req_id,
                    block_table=block_table,
                    block_size=block_size,
                    stride_factor=stride_factor,
                    layer_id=layer_id,
                )
            ns = _kernel.pick_splits(rows, compiled.num_sms)
            if compiled.direct_fns is None or ns not in compiled.direct_fns:
                raise ValueError(
                    f"direct req-index variant not compiled for splits={ns}, heads={compiled.num_heads}"
                )
            return _kernel.launch_direct(
                compiled.direct_fns[ns],
                q,
                kv_cache,
                indices,
                out,
                softmax_scale,
                req_id=req_id,
                block_table=block_table,
                block_size=block_size,
                stride_factor=stride_factor,
                layer_id=layer_id,
            )
        if _runs_global(rows, compiled):
            workspace = _acquire_workspace(rows, GLOBAL_SPLITS[0], compiled, q.device)
            return _kernel._launch_global(
                compiled.global_fns, q, kv_cache, indices, out, softmax_scale, workspace
            )
        fn = compiled.fns[_kernel.pick_splits(rows, compiled.num_sms)]
        return _kernel.launch(fn, q, kv_cache, indices, out, softmax_scale)

    def reference(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        softmax_scale: float,
        out: torch.Tensor,
        *,
        compiled: CompiledDsMlaSparseDecode | None = None,
        req_id: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        block_size: int = 0,
        stride_factor: int = 0,
        layer_id: int = 0,
    ) -> torch.Tensor:
        """fp32, exact dequantization, softmax over the valid slots; a new tensor shaped
        like `out`, rounded to bf16 once. `compiled` is not read."""
        res = _decode_latent_reference(
            q,
            kv_cache,
            indices,
            softmax_scale,
            out.shape[1],
            req_id=req_id,
            block_table=block_table,
            block_size=block_size,
            stride_factor=stride_factor,
            layer_id=layer_id,
        )
        return res.to(out.dtype)

    def is_valid(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        softmax_scale: float,
        out: torch.Tensor,
        *,
        compiled: CompiledDsMlaSparseDecode,
        req_id: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        block_size: int = 0,
        stride_factor: int = 0,
        layer_id: int = 0,
    ) -> None:
        _validate_common_decode_inputs(
            q,
            kv_cache,
            indices,
            out,
            compiled=compiled,
            expected_out_dim=D_NOPE,
            req_id=req_id,
            block_table=block_table,
            block_size=block_size,
            stride_factor=stride_factor,
            layer_id=layer_id,
        )


class CuteDslDsMlaSparseDecodeVUp(OpWrapper):
    """Sparse MLA decode fused with combine+V-up projection on SM107 low-row batches::

        lat[r, h] = sparse_mla_decode(q[r, h], kv_cache, indices[r], softmax_scale)  # [rows, H, 512]
        out[r, h] = bf16(lat[r, h]) @ v_b[h]^T                                       # [rows, H, 128]

    `v_b` must be pre-prepared at weight load as contiguous, 16-byte aligned bf16
    `[heads, 128, 512]` (i.e. `wkv_b`'s V half before transposing to `v_b_t`), so `__call__`
    launches zero layout copies on the hot path. Serves `1 <= rows <= GLOBAL_MAX_ROWS` on SM107
    via the 2-launch split-K partial + fused combine+V-up kernel (`_global_combine_vup_kernel`).
    Writes `out` (`[rows, heads, 128]` bf16, contiguous) and returns it.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="SM107 tp4 batch 1 (16 heads, 32 splits, direct req-index) fused combine+V-up",
            spec=dict(
                rows=1,
                heads=16,
                h_q=16,
                topk=2048,
                kv_len=32768,
                page_size=32,
                owners=63,
                pages=128,
                layers=2,
                direct=True,
                captured=True,
            ),
        ),
        Cell(
            why="SM107 tp4 batch 4 (16 heads, 32 splits, global slots) fused combine+V-up",
            spec=dict(
                rows=4,
                heads=16,
                h_q=16,
                topk=2048,
                kv_len=32768,
                page_size=32,
                owners=63,
                pages=339,
                layers=2,
                direct=False,
                captured=True,
            ),
        ),
        Cell(
            why="SM107 tp8 batch 8 (8 heads, 16 splits, direct req-index) max low-row V-up",
            spec=dict(
                rows=8,
                heads=8,
                h_q=8,
                topk=2048,
                kv_len=32768,
                page_size=32,
                owners=63,
                pages=614,
                layers=2,
                direct=True,
                captured=True,
            ),
        ),
        Cell(
            why="SM107 tp16 batch 4 (4 heads, direct req-index, holes) fused combine+V-up",
            spec=dict(
                rows=4,
                heads=4,
                h_q=4,
                topk=2048,
                kv_len=700,
                page_size=32,
                owners=63,
                pages=128,
                layers=1,
                direct=True,
                holes=True,
            ),
        ),
        Cell(
            why="SM103/SM107 tp8 batch 4 (8 heads, 32 splits, direct req-index) coop combine+V-up",
            spec=dict(
                rows=4,
                heads=8,
                h_q=8,
                topk=2048,
                kv_len=32768,
                page_size=32,
                owners=63,
                pages=339,
                layers=2,
                direct=True,
                captured=True,
            ),
        ),
        Cell(
            why="SM103/SM107 tp8 batch 16 (8 heads, 8 splits, direct req-index) fused combine+V-up",
            spec=dict(
                rows=16,
                heads=8,
                h_q=8,
                topk=2048,
                kv_len=32768,
                page_size=32,
                owners=63,
                pages=614,
                layers=1,
                direct=True,
                captured=True,
            ),
        ),
        Cell(
            why="SM103/SM107 tp4 batch 16 (16 heads, global_direct ns=8 + bmm_out fallback)",
            spec=dict(
                rows=16,
                heads=16,
                h_q=16,
                topk=2048,
                kv_len=32768,
                page_size=32,
                owners=63,
                pages=614,
                layers=1,
                direct=True,
                captured=True,
            ),
        ),
        Cell(
            why="SM103/SM107 tp8 batch 20 (8 heads, global_direct ns=4 fused combine+V-up)",
            spec=dict(
                rows=20,
                heads=8,
                h_q=8,
                topk=2048,
                kv_len=32768,
                page_size=32,
                owners=63,
                pages=768,
                layers=1,
                direct=True,
                captured=True,
            ),
        ),
        Cell(
            why="SM103/SM107 tp4 batch 40 (16 heads, >GLOBAL_DIRECT_MAX_ROWS fallback to decode + bmm_out)",
            spec=dict(
                rows=40,
                heads=16,
                h_q=16,
                topk=2048,
                kv_len=32768,
                page_size=32,
                owners=63,
                pages=614,
                layers=1,
                direct=True,
                captured=True,
            ),
        ),
    )

    note = """
    SM107 SparseMLA decode with fused combine+V-up epilogue for low rows (1..8) and automatic
    shape-boundary fallback to `cute_dsl_ds_mla_sparse_decode` + `bmm_out` above `GLOBAL_MAX_ROWS`.
    `v_b` is prepared once at load as contiguous `[heads, 128, 512]` with no hot-path copy.
    """

    def __call__(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        v_b: torch.Tensor,
        softmax_scale: float,
        out: torch.Tensor,
        *,
        compiled: CompiledDsMlaSparseDecode,
        req_id: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        block_size: int = 0,
        stride_factor: int = 0,
        layer_id: int = 0,
        lat_out: torch.Tensor | None = None,
        v_b_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # MV2-EXCEPTION(op): companion split-K partial + fused/coop combine+V-up kernels for low/mid rows,
        # and shape-boundary fallback to cute_dsl_ds_mla_sparse_decode + bmm_out above GLOBAL_DIRECT_MAX_ROWS.
        direct = req_id is not None and block_table is not None
        rows = q.shape[0]
        if not supports_fused_vup(rows, compiled, direct=direct):
            lat = (
                lat_out if lat_out is not None else q.new_empty((rows, compiled.num_heads, D_NOPE))
            )
            cute_dsl_ds_mla_sparse_decode(
                q,
                kv_cache,
                indices,
                softmax_scale,
                lat,
                compiled=compiled,
                req_id=req_id,
                block_table=block_table,
                block_size=block_size,
                stride_factor=stride_factor,
                layer_id=layer_id,
            )
            vb_t = v_b_t if v_b_t is not None else torch.transpose(v_b, 1, 2)
            bmm_out(torch.transpose(lat, 0, 1), vb_t, torch.transpose(out, 0, 1))
            return out
        if not v_b.is_contiguous():
            raise ValueError("v_b must be pre-prepared contiguous bf16 [heads, 128, 512]")
        v_b_2d = v_b.view(compiled.num_heads * 128, D_NOPE)
        ns = (
            _pick_low_row_direct_splits(rows, compiled, allow_ns8=True) or GLOBAL_SPLITS[0]
            if direct
            else GLOBAL_SPLITS[0]
        )
        workspace = _acquire_workspace(rows, ns, compiled, q.device)
        coop_key = (
            _coop_direct_vup_key(compiled.num_heads, rows, ns, is_sm103=compiled.is_sm103)
            if direct
            else None
        )
        if (
            coop_key is not None
            and compiled.coop_direct_vup_fns is not None
            and coop_key in compiled.coop_direct_vup_fns
            and rows * ns <= compiled.num_sms
            and compiled.workspaces is not None
        ):
            bar_buf = compiled.workspaces.bar_for_current_stream(ns)
            if bar_buf is not None:
                return _kernel.launch_coop_direct_vup(
                    compiled.coop_direct_vup_fns[coop_key],
                    q,
                    kv_cache,
                    indices,
                    v_b_2d,
                    out,
                    softmax_scale,
                    workspace,
                    bar_buf,
                    req_id=req_id,
                    block_table=block_table,
                    block_size=block_size,
                    stride_factor=stride_factor,
                    layer_id=layer_id,
                )
        vb = pick_vup_blocks(rows, compiled.num_heads, compiled.num_sms, is_sm103=compiled.is_sm103)
        combine_vup_fn = compiled.combine_vup_fns[(ns, vb)]
        if direct and compiled.global_direct_fns is not None and ns in compiled.global_direct_fns:
            return _kernel.launch_global_direct_vup(
                compiled.global_direct_fns[ns][0],
                combine_vup_fn,
                q,
                kv_cache,
                indices,
                v_b_2d,
                out,
                softmax_scale,
                workspace,
                req_id=req_id,
                block_table=block_table,
                block_size=block_size,
                stride_factor=stride_factor,
                layer_id=layer_id,
            )
        return _kernel.launch_global_vup(
            compiled.global_fns[0],
            combine_vup_fn,
            q,
            kv_cache,
            indices,
            v_b_2d,
            out,
            softmax_scale,
            workspace,
        )

    def reference(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        v_b: torch.Tensor,
        softmax_scale: float,
        out: torch.Tensor,
        *,
        compiled: CompiledDsMlaSparseDecode | None = None,
        req_id: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        block_size: int = 0,
        stride_factor: int = 0,
        layer_id: int = 0,
        lat_out: torch.Tensor | None = None,
        v_b_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """fp32 sparse MLA decode rounded once to bf16, projected by `v_b` (`[heads, 128, 512]`).
        `compiled`, `lat_out`, and `v_b_t` are not read."""
        del compiled, lat_out, v_b_t
        res = _decode_latent_reference(
            q,
            kv_cache,
            indices,
            softmax_scale,
            v_b.shape[0],
            req_id=req_id,
            block_table=block_table,
            block_size=block_size,
            stride_factor=stride_factor,
            layer_id=layer_id,
        )
        with true_fp32_matmul():
            lat_bf16 = res.to(torch.bfloat16).float()
            vup = torch.einsum("mhk,hvk->mhv", lat_bf16, v_b.float())
        return vup.to(out.dtype).reshape(out.shape)

    def is_valid(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        v_b: torch.Tensor,
        softmax_scale: float,
        out: torch.Tensor,
        *,
        compiled: CompiledDsMlaSparseDecode,
        req_id: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        block_size: int = 0,
        stride_factor: int = 0,
        layer_id: int = 0,
        lat_out: torch.Tensor | None = None,
        v_b_t: torch.Tensor | None = None,
    ) -> None:
        del lat_out, v_b_t
        heads = _validate_common_decode_inputs(
            q,
            kv_cache,
            indices,
            out,
            compiled=compiled,
            expected_out_dim=128,
            req_id=req_id,
            block_table=block_table,
            block_size=block_size,
            stride_factor=stride_factor,
            layer_id=layer_id,
        )
        if (
            v_b.dim() != 3
            or tuple(v_b.shape) != (heads, 128, D_NOPE)
            or v_b.dtype != torch.bfloat16
        ):
            raise ValueError(f"v_b must be bf16 [{heads}, 128, {D_NOPE}]")
        direct = req_id is not None and block_table is not None
        if supports_fused_vup(q.shape[0], compiled, direct=direct) and (
            not v_b.is_contiguous() or v_b.data_ptr() % 16
        ):
            raise ValueError("v_b must be contiguous and 16-byte aligned")
        if v_b.device.index != compiled.device_index:
            raise ValueError("v_b is not on the compiled device")


cute_dsl_ds_mla_sparse_decode = CuteDslDsMlaSparseDecode()
cute_dsl_ds_mla_sparse_decode_vup = CuteDslDsMlaSparseDecodeVUp()
