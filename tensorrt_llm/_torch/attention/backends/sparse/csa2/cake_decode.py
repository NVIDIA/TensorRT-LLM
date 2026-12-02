# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 SM120 decode attention on the Cake DeepSeek-V4.1 mixed-cache sparse-MLA decode.

Generation-only CSA2 rows on SM120 otherwise run ``StageCompact`` /
``StageDequant`` (packed rows -> BF16 staging pools) followed by the two-launch
Triton split sink attention. CSA2's persistent caches are byte-identical to the
DeepSeek-V4.1 ``fp8_dsv41_fp4_ca`` footer formats at page_size=1:

* SWA rows ``[rows, 528]``: 512 E4M3 + 16 UE8M0 scales per 32 channels;
* main (compressed) rows ``[rows, 288]``: 256 B packed E2M1 (low nibble = even
  channel) + 32 E4M3 scales per 16 channels.

So the Cake kernel reads both pools in place and dequantizes on chip (exact:
E4M3 x 2^e and E2M1 x E4M3 are representable in BF16), with BF16 QK / PV,
fp32 softmax and accumulation, and the same attention-sink epilogue
``out *= sigmoid(lse - sink)``. That is the staging + split-sink math in
another order (split partials are fp32, merged in fp32, one BF16 output
rounding). This module adds one small launch that turns the layer's selections
into the int32 physical-slot indices Cake takes (``-1`` masks a slot;
out-of-pool slots are masked like the staging kernels mask them) and drives the
decode with caller-owned split scratch, so it is CUDA-graph safe once a shape
has been warmed up.

The decode is the DeepSeek-V4.1-Flash-1017 SM120 target's native op
(``cake_sparse_mla_dsv41_mixed_decode``, adapted from FlashInfer's Cake export;
its planner is the target's ``attention/cake_decode_plan.py``), for 16 query
heads (TP4); it is available once that target has loaded its native library.
"""

from __future__ import annotations

import functools
import importlib

import torch
import triton
import triton.language as tl

_HEAD_DIM = 512
_TARGET = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4."
    "v41_flash_1017__sm_120__tp4_moetp2ep2"
)
_TARGET_OPS = "mv2_deepseek_v4_v41_flash_1017_sm_120_tp4_moetp2ep2"
_OP_NAME = "cake_sparse_mla_dsv41_mixed_decode"

# Decode counts whose Cake decode body fires its PDL trigger on entry, so the PDL merge and
# csa2_lowm_wo_a behind it launch while the body runs. Launch timing only (every dependent waits for
# the whole body grid before it reads or writes global memory). ON only at the counts with a measured
# same-slot win (cold-L2 40-layer chain, experiments/ascent/cake_q1/chain_332.py); other counts
# launch as before.
_BODY_TRIGGER_ENTRY_COUNTS: frozenset[int] = frozenset((1, 2, 3, 4))


# Every runtime argument stays unspecialized: eager mixed steps see new batch shapes
# (page-table rows, slice offsets), and a value/alignment specialization would JIT a
# new variant mid-serving instead of reusing the one warmed up before capture.
_RUNTIME_INTS = [
    "swa_rs",
    "swa_cs",
    "swa_capacity",
    "main_rs",
    "main_cs",
    "main_capacity",
    "table_rows",
    "table_cols",
    "table_stride",
    "page_size",
    "max_positions",
]
_RUNTIME_PTRS = [
    "swa_ptr",
    "swa_out",
    "main_ptr",
    "main_out",
    "table_ptr",
    "requests_ptr",
    "visible_ptr",
]


@triton.jit(do_not_specialize=_RUNTIME_INTS, do_not_specialize_on_alignment=_RUNTIME_PTRS)
def _cake_index_prep_kernel(
    swa_ptr,
    swa_rs,
    swa_cs,
    swa_capacity,
    swa_out,
    main_ptr,
    main_rs,
    main_cs,
    main_capacity,
    main_out,
    table_ptr,
    table_rows,
    table_cols,
    table_stride,
    page_size,
    max_positions,
    requests_ptr,
    visible_ptr,
    SWA_W: tl.constexpr,
    SWA_P2: tl.constexpr,
    MAIN_W: tl.constexpr,
    MAIN_P2: tl.constexpr,
    HAS_MAIN: tl.constexpr,
    MAPPED: tl.constexpr,
    HAS_SWA: tl.constexpr = True,
):
    q = tl.program_id(0).to(tl.int64)
    if HAS_SWA:
        cols = tl.arange(0, SWA_P2)
        live = cols < SWA_W
        slot = tl.load(swa_ptr + q * swa_rs + cols * swa_cs, mask=live, other=-1).to(tl.int64)
        ok = (slot >= 0) & (slot < swa_capacity)
        tl.store(swa_out + q * SWA_W + cols, tl.where(ok, slot, -1).to(tl.int32), mask=live)
    if HAS_MAIN:
        cols = tl.arange(0, MAIN_P2)
        live = cols < MAIN_W
        x = tl.load(main_ptr + q * main_rs + cols * main_cs, mask=live, other=-1).to(tl.int64)
        if MAPPED:
            # ``map_logical_slot`` (csa2/kernel.py) for every entry, visibility applied.
            request = tl.load(requests_ptr + q).to(tl.int64)
            visible = tl.load(visible_ptr + q).to(tl.int64)
            logical = tl.maximum(x, 0)
            page = logical // page_size
            safe_request = tl.minimum(tl.maximum(request, 0), table_rows - 1)
            safe_page = tl.minimum(page, table_cols - 1)
            has_table = (table_rows > 0) & (table_cols > 0)
            physical = tl.load(
                table_ptr + safe_request * table_stride + safe_page,
                mask=live & has_table & (x >= 0),
                other=-1,
            ).to(tl.int64)
            valid = has_table & (x >= 0) & (x < max_positions) & (page < table_cols)
            valid = valid & (request >= 0) & (request < table_rows) & (physical >= 0)
            valid = valid & (x < visible)
            slot = tl.where(valid, physical * page_size + logical % page_size, -1)
        else:
            slot = x
        ok = (slot >= 0) & (slot < main_capacity)
        tl.store(main_out + q * MAIN_W + cols, tl.where(ok, slot, -1).to(tl.int32), mask=live)


def prepare_cake_indices(
    swa_slots,
    swa_capacity,
    swa_out,
    main=None,
    main_capacity=0,
    main_out=None,
    mapping=None,
    has_swa=True,
):
    """Write int32 physical slots (``-1`` = masked) for Cake, one launch.

    ``swa_slots`` ``[count, swa_width]`` int32/int64 physical SWA rows; ``main``
    ``[count, main_width]`` either physical main rows (``mapping is None``) or
    logical positions mapped through ``mapping = (table, page_size,
    max_positions, requests, visible)`` exactly as the staging kernels do.
    ``has_swa=False`` writes only the main half (``swa_out`` is left untouched).
    """
    count, swa_width = swa_slots.shape
    has_main = main is not None and main.shape[1] > 0
    mapped = has_main and mapping is not None
    if not has_swa and not has_main:
        return
    if mapped:
        table, page_size, max_positions, requests, visible = mapping
        table_stride = table.stride(0) if table.shape[0] > 1 else table.shape[1]
        table_rows, table_cols = table.shape
    else:
        table, page_size, max_positions = swa_out, 1, 0
        requests = visible = swa_out
        table_stride, table_rows, table_cols = 0, 0, 0
    main_width = int(main.shape[1]) if has_main else 1
    _cake_index_prep_kernel[(count,)](
        swa_slots,
        swa_slots.stride(0),
        swa_slots.stride(1) if swa_width > 1 else 1,
        int(swa_capacity),
        swa_out,
        main if has_main else swa_slots,
        main.stride(0) if has_main else 0,
        (main.stride(1) if main.shape[1] > 1 else 1) if has_main else 1,
        int(main_capacity),
        main_out if has_main else swa_out,
        table,
        int(table_rows),
        int(table_cols),
        int(table_stride),
        int(page_size),
        int(max_positions),
        requests,
        visible,
        SWA_W=int(swa_width),
        SWA_P2=triton.next_power_of_2(max(int(swa_width), 1)),
        MAIN_W=main_width,
        MAIN_P2=triton.next_power_of_2(main_width),
        HAS_MAIN=has_main,
        MAPPED=mapped,
        HAS_SWA=bool(has_swa),
        num_warps=4,
    )


# int32 main slots shared by the layers of one staging group, per (count, main_width, device).
# Stream order makes one buffer per shape safe: groups are contiguous layer ranges, and
# the forward's registry (metadata.csa2_cake_shared) names the group that last wrote it.
_SHARED_MAIN_SLOTS: dict[tuple, torch.Tensor] = {}


def _shared_main_slots(key: tuple) -> torch.Tensor:
    buffer = _SHARED_MAIN_SLOTS.get(key)
    if buffer is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up the CSA2 Cake decode shape before CUDA Graph capture")
        count, main_width, device = key
        buffer = torch.full((count, main_width), -1, dtype=torch.int32, device=device)
        _SHARED_MAIN_SLOTS[key] = buffer
    return buffer


@functools.lru_cache(maxsize=None)
def _sm120(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (12, 0)


def _target_op_loaded() -> bool:
    """Whether the target's native library (with the Cake decode op) is loaded in this process.

    Only a process serving the target loads it (the target imports its ``native`` module while
    the model loads), so this never imports the target package on its own.
    """
    return hasattr(getattr(torch.ops, _TARGET_OPS), _OP_NAME)


def cake_available(device_index: int) -> bool:
    """Whether the Cake SM120 DSv4.1 mixed-cache decode can serve this device."""
    return _sm120(device_index) and _target_op_loaded()


@functools.cache
def _plan_module():
    return importlib.import_module(f"{_TARGET}.attention.cake_decode_plan")


def supported(q, swa_pool, swa_slots, main_pool, main_slots) -> bool:
    count, heads, dim = q.shape
    if not q.is_cuda or not cake_available(q.device.index):
        return False
    if dim != _HEAD_DIM or q.dtype != torch.bfloat16 or not q.is_contiguous() or count == 0:
        return False
    if heads != _plan_module().HEADS:
        return False
    if (
        swa_pool is None
        or swa_slots is None
        or swa_pool.dtype != torch.uint8
        or swa_pool.ndim != 2
        or swa_pool.shape[1] != 528
        or swa_pool.stride(1) != 1
        or swa_pool.stride(0) % 16
        or swa_pool.data_ptr() % 16
        or swa_slots.ndim != 2
        or swa_slots.shape[0] != count
        or swa_slots.shape[1] < 1
        or swa_slots.dtype not in (torch.int32, torch.int64)
        or swa_pool.shape[0] >= 2**31
    ):
        return False
    if main_slots is not None and main_slots.shape[1] > 0:
        if (
            main_pool is None
            or main_pool.dtype != torch.uint8
            or main_pool.ndim != 2
            or main_pool.shape[1] != 288
            or main_pool.stride(1) != 1
            or main_pool.stride(0) % 16
            or main_pool.data_ptr() % 16
            or main_slots.ndim != 2
            or main_slots.shape[0] != count
            or main_slots.dtype not in (torch.int32, torch.int64)
            or main_pool.shape[0] >= 2**31
        ):
            return False
    return True


class CakeDecode:
    """Per-shape scratch (int32 indices, fp32 split partials, LSE), plan and the Cake launch.

    The 16-head decode bodies write their split-K partials in fp32 and one fp32 merge launch
    combines them, so the only BF16 rounding is the output's, as in the split sink path. Dual (SWA
    + compressed) calls of at most 16 tokens run the `sa+pw+lq+el` render of the body, the rest the
    plain `default` render (``cake_decode_plan.plan``).
    """

    #: Eager-only shapes kept, least recently used first out. Eager decode rows and compressed widths
    #: change almost every mixed (prefill + decode) step, so an unbounded per-shape cache grew without
    #: limit (6.6 GiB per rank in 1096 shapes at concurrency 32 on DeepSeek-V4.1-Flash TP4).
    _MAX_EAGER_SHAPES = 16
    # One scratch set per shape for every layer (each layer's backend owns a CakeDecode). The layers'
    # decode calls run one after another on one stream, and the scratch (index rows, split partials,
    # LSE) never outlives a call: only ``out``, the caller's, does. Per-layer copies multiplied the
    # scratch by the layer count (960 sets, 6.45 GiB per rank, with a per-layer bound of 16).
    # Dict order is the LRU order (pop and re-insert on use).
    _SHARED_BUFFERS: dict[tuple, dict] = {}
    # Shapes used while a CUDA graph was captured: the graph keeps their buffers, never evicted.
    _SHARED_CAPTURED: set[tuple] = set()

    def __init__(self) -> None:
        self._buffers = CakeDecode._SHARED_BUFFERS
        self._captured = CakeDecode._SHARED_CAPTURED

    def _scratch(self, count, heads, swa_width, main_width, device):
        key = (count, heads, swa_width, main_width, device)
        capturing = torch.cuda.is_current_stream_capturing()
        buffers = self._buffers.pop(key, None)
        if buffers is None:
            if capturing:
                raise RuntimeError("Warm up the CSA2 Cake decode shape before CUDA Graph capture")
            eager = [k for k in self._buffers if k not in self._captured]
            while len(eager) >= self._MAX_EAGER_SHAPES:
                del self._buffers[eager.pop(0)]
            cdp = _plan_module()
            plan = cdp.plan(count, swa_width, main_width, cdp.num_sms(device.index))
            splits = max(cdp.num_chunks(swa_width, main_width), 1)
            buffers = {
                "swa": torch.full((count, swa_width), -1, dtype=torch.int32, device=device),
                "main": torch.full(
                    (count, max(main_width, 1)), -1, dtype=torch.int32, device=device
                ),
                "lse": torch.empty((count, heads), dtype=torch.float32, device=device),
                "mid_out": torch.empty(
                    (count, heads, splits, _HEAD_DIM), dtype=torch.float32, device=device
                ),
                "mid_lse": torch.empty((count, heads, splits), dtype=torch.float32, device=device),
                "plan": plan,
                "entry_trigger": count in _BODY_TRIGGER_ENTRY_COUNTS,
            }
        if capturing:
            self._captured.add(key)
        self._buffers[key] = buffers
        return buffers

    def __call__(
        self,
        q,
        swa_pool,
        swa_slots,
        main_pool,
        main_slots,
        sink,
        scale,
        out,
        mapping=None,
        pdl_consumer=False,
        swa_ready=None,
        main_share=None,
    ):
        """``out[i]`` = sink attention of ``q[i]`` over its selected SWA and main rows.

        ``pdl_consumer``: the next launch is a PDL kernel that reads ``out`` only after its
        griddepcontrol.wait (csa2_lowm_wo_a), so the fp32 split merge may trigger its
        dependents first. Launch attributes only; same math.

        ``swa_ready``: this layer's int32 SWA slots already in Cake form (``-1`` unless
        0 <= slot < ``swa_pool`` rows), written by the forward's SWA refresh launch, so the
        prep skips its SWA half. ``main_share = (registry, group)``: layers with one
        ``group`` in a forward (same KV owner, index source, selections, page mapping and
        visibility) share one int32 main-slot buffer; the first of them prepares it.
        """
        count, heads, _ = q.shape
        swa_width = int(swa_slots.shape[1])
        has_main = main_slots is not None and main_slots.shape[1] > 0
        main_width = int(main_slots.shape[1]) if has_main else 0
        buffers = self._scratch(count, heads, swa_width, main_width, q.device)
        swa_index = buffers["swa"]
        prep_swa = True
        if (
            swa_ready is not None
            and swa_ready.dtype == torch.int32
            and tuple(swa_ready.shape) == (count, swa_width)
            and swa_ready.is_contiguous()
            and swa_ready.device == q.device
        ):
            swa_index, prep_swa = swa_ready, False
        main_index = buffers["main"] if has_main else None
        prep_main = has_main
        if has_main and main_share is not None:
            registry, group = main_share
            slot_key = (count, main_width, q.device)
            main_index = _shared_main_slots(slot_key)
            if registry.get(slot_key) == group:
                prep_main = False  # an earlier layer of this group wrote it in this forward
            else:
                registry[slot_key] = group
        if prep_swa or prep_main:
            prepare_cake_indices(
                swa_slots,
                swa_pool.shape[0],
                swa_index,
                main_slots if prep_main else None,
                main_pool.shape[0] if prep_main else 0,
                main_index if prep_main else None,
                mapping if prep_main else None,
                has_swa=prep_swa,
            )
        if sink.dtype != torch.float32 or not sink.is_contiguous():
            sink = sink.float().contiguous()
        _plan_module().launch(
            q,
            swa_pool,
            swa_index,
            main_pool if has_main else None,
            main_index,
            sink,
            out,
            buffers["lse"],
            buffers["mid_out"],
            buffers["mid_lse"],
            buffers["plan"],
            float(scale),
            pdl=True,
            merge_trigger_first=bool(pdl_consumer),
            body_trigger_entry=buffers["entry_trigger"],
        )
        return out


__all__ = ["CakeDecode", "cake_available", "prepare_cake_indices", "supported"]
