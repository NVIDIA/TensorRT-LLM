# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# FORKED_FROM: tensorrt_llm/_torch/cute_dsl_kernels/cutedsl_megamoe/helpers/kernel_stamps.py@0d95ec46cc

"""Opt-in in-kernel elapsed-time stamps: per-CTA ``%globaltimer`` events and ``%clock64`` wait sums.

A kernel that enables stamps registers one Int64 local-workspace region of ``cta_count * slots`` records (plus
any auxiliary records) and hands a :class:`KernelStamps` to its roles. Every record is written by lane 0 of the
warp that owns it, once per launch, so a zero record after a launch means the event never happened. With stamps
off (the default) no role receives a recorder and the generated code is unchanged.
"""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.base_dsl.dsl import extract_mlir_values, get_mlir_types, new_from_mlir_values
from cutlass.cutlass_dsl import Int32, Int64, T, dsl_user_op

from .ptx_helpers import read_clock64, stg_b64


@dsl_user_op
def read_globaltimer(
    *, loc: Optional[ir.Location] = None, ip: Optional[ir.InsertionPoint] = None
) -> Int64:
    """Read the GPU-wide nanosecond timer."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %globaltimer;",
            "=l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


class MegaMoeStampSlot:
    """Per-CTA record layout of the fused MegaMoE kernel (``gt`` = globaltimer ns, ``cyc`` = summed clock64)."""

    entry_gt = 0
    entry_clk = 1
    init_done_gt = 2
    sizes_ready_gt = 3
    first_publish_gt = 4
    tail_publish_gt = 5
    tma_a_end_gt = 6
    tma_a_empty_wait_cyc = 7
    tma_b_first_input_gt = 8
    tma_b_end_gt = 9
    tma_b_fc1_input_wait_cyc = 10
    tma_b_fc2_dep_wait_cyc = 11
    tma_b_empty_wait_cyc = 12
    mma_first_gt = 13
    mma_end_gt = 14
    mma_full_wait_cyc = 15
    mma_acc_wait_cyc = 16
    mma_fc1_tiles = 17
    mma_fc2_tiles = 18
    mma_k_blocks = 19
    mma_valid_tokens = 20
    mma_first_fc2_gt = 21
    epi_start_gt = 22
    epi_end_gt = 23
    token_in_start_gt = 24
    token_in_end_gt = 25
    token_back_start_gt = 26
    token_back_end_gt = 27
    finalize_done_gt = 28
    reset_done_gt = 29
    exit_gt = 30
    exit_clk = 31
    tma_b_fc2_first_wait_cyc = 32
    tma_b_fc2_max_wait_cyc = 33
    tma_b_fc2_late_tiles = 34
    tma_b_fc2_peek_ready_tiles = 35
    mma_full_wait_tile_start_cyc = 36
    tma_b_fc1_first_wait_cyc = 37
    mma_full_wait_first_cyc = 38
    tma_b_fc2_late_wait_cyc = 39
    lw_start_gt = 40
    lw_cyc = 41
    lw_initial_value = 42
    lw_counter_slot = 43
    lw_expert = 44
    lw_tile_m = 45
    lw2_start_gt = 46
    lw2_cyc = 47
    # Per-phase MMA-warp split: ab-full waits, accumulator waits and the whole per-tile span (from the accumulator
    # acquire to the last k-block release), each summed over the FC1 or the FC2 tiles.
    mma_fc1_full_cyc = 48
    mma_fc2_full_cyc = 49
    mma_fc1_acc_cyc = 50
    mma_fc2_acc_cyc = 51
    mma_fc1_span_cyc = 52
    mma_fc2_span_cyc = 53
    # Epilogue warp 0: waits for a full accumulator and the busy time from it to the accumulator release, per phase;
    # the per-tile store drain plus epilogue rendezvous; and the wait for the next scheduled tile.
    epi_fc1_wait_cyc = 54
    epi_fc2_wait_cyc = 55
    epi_fc1_busy_cyc = 56
    epi_fc2_busy_cyc = 57
    epi_drain_cyc = 58
    epi_sched_cyc = 59
    # Scheduler warp: time inside publish (waiting for a free tile slot) and inside claim + mapping.
    sched_publish_cyc = 60
    sched_gen_cyc = 61
    # Time the MMA and the TMA-A warps spend waiting for the next scheduled tile.
    mma_sched_cyc = 62
    tma_a_sched_cyc = 63
    # MMA-warp time inside the non-blocking-looking try-waits (they can suspend until the stage fills) and the
    # number of k-blocks whose stage was not full when the warp first checked it, per phase.
    mma_fc1_try_cyc = 64
    mma_fc2_try_cyc = 65
    mma_fc1_notready_kb = 66
    mma_fc2_notready_kb = 67
    count = 68


class GenphaseStampSlot:
    """Per-CTA record layout of the generation-phase MegaMoE kernel (``gt`` = globaltimer ns, ``cyc`` = clock64 sum).

    MMA records are written by the leader CTA of each two-CTA pair only; every other record by every CTA.
    """

    entry_gt = 0
    entry_clk = 1
    sizes_ready_gt = 2
    first_publish_gt = 3
    tail_publish_gt = 4
    tma_a_first_issue_gt = 5
    tma_a_fill_gt = 6
    tma_a_end_gt = 7
    tma_a_empty_wait_cyc = 8
    tma_a_k_tiles = 9
    tma_b_first_issue_gt = 10
    tma_b_sf_wait_cyc = 11
    tma_b_fc2_dep_wait_cyc = 12
    tma_b_fc2_max_wait_cyc = 13
    tma_b_end_gt = 14
    tma_b_empty_wait_cyc = 15
    gather_ready_gt = 16
    gather_end_gt = 17
    mma_first_gt = 18
    mma_end_gt = 19
    mma_full_wait_cyc = 20
    mma_first_wait_cyc = 21
    mma_acc_wait_cyc = 22
    mma_fc1_tiles = 23
    mma_fc2_tiles = 24
    mma_first_fc2_gt = 25
    mma_last_fc1_gt = 26
    epi_ready_gt = 27
    epi_end_gt = 28
    tail_sync_gt = 29
    reset_done_gt = 30
    exit_gt = 31
    exit_clk = 32
    mma_valid_tokens = 33
    tma_b_fc2_late_tiles = 34
    tma_a_fc1_tiles = 35
    tma_a_fc2_tiles = 36
    scheduler_die_gt = 37
    scheduler_first_work_gt = 38
    count = 39


class GenphaseCommStampSlot:
    """Per-CTA record layout of the generation-phase token communication (``gt`` = globaltimer ns).

    A CTA writes only the records of the roles it runs. Past the CTA table come two auxiliary records per refine
    block: the time its readiness was published and ``expert | group << 16 | cta << 20``.
    """

    entry_gt = 0
    exchange_staged_gt = 1
    exchange_sent_gt = 2
    sort_topk_seen_gt = 3
    sort_counts_published_gt = 4
    sort_prefix_seen_gt = 5
    sort_scatter_done_gt = 6
    helper_counts_seen_gt = 7
    helper_sizes_published_gt = 8
    helper_prefix_published_gt = 9
    pusher_classified_gt = 10
    pusher_sf_pass_gt = 11
    pusher_data_pass_gt = 12
    pusher_drained_gt = 13
    pusher_published_gt = 14
    refine_prefix_seen_gt = 15
    refine_metadata_seen_gt = 16
    refine_sf_seen_gt = 17
    refine_table_gt = 18
    refine_first_claim_gt = 19
    refine_group0_first_publish_gt = 20
    refine_group0_last_publish_gt = 21
    refine_group1_first_publish_gt = 22
    refine_group1_last_publish_gt = 23
    refine_group0_blocks = 24
    refine_group1_blocks = 25
    exit_gt = 26
    exchange_copied_gt = 27
    exchange_fenced_gt = 28
    pusher_drain_seen_gt = 29
    pusher_fenced_gt = 30
    sort_sf_published_gt = 31
    count = 32
    aux_records_per_block = 2


class KernelStamps:
    """Device-side writer for one CTA's records (trace-time object; holds runtime base address and CTA index)."""

    def __init__(self, base_address: Int64, cta_index: Int32, slots: int) -> None:
        self.base_address = Int64(base_address)
        self.cta_index = Int32(cta_index)
        self.slots = slots

    def __extract_mlir_values__(self) -> list:
        return extract_mlir_values(self.base_address) + extract_mlir_values(self.cta_index)

    def __new_from_mlir_values__(self, values: list) -> "KernelStamps":
        return KernelStamps(
            new_from_mlir_values(self.base_address, values[:1]),
            new_from_mlir_values(self.cta_index, values[1:2]),
            self.slots,
        )

    def __get_mlir_types__(self) -> list:
        return get_mlir_types(self.base_address) + get_mlir_types(self.cta_index)

    def _address(self, slot: int, *, loc=None, ip=None) -> Int64:
        return self.base_address + (
            Int64(self.cta_index) * Int64(self.slots) + Int64(slot)
        ) * Int64(8)

    @cute.jit
    def store(self, slot: cutlass.Constexpr[int], value: Int64) -> None:
        """Lane 0 of the calling warp writes ``value`` to ``slot``."""
        if cute.arch.lane_idx() == Int32(0):
            stg_b64(self._address(slot), value)

    @cute.jit
    def mark(self, slot: cutlass.Constexpr[int]) -> None:
        """Lane 0 of the calling warp writes the current globaltimer to ``slot``."""
        now = read_globaltimer()
        if cute.arch.lane_idx() == Int32(0):
            stg_b64(self._address(slot), now)

    @cute.jit
    def store_at(self, record_index: Int32, value: Int64) -> None:
        """Lane 0 writes ``value`` to an absolute record index (auxiliary records past the CTA table)."""
        if cute.arch.lane_idx() == Int32(0):
            stg_b64(self.base_address + Int64(record_index) * Int64(8), value)


class TileTrace:
    """Device-side writer of the opt-in per-tile trace: ``rows`` rows of ``fields`` Int64 records per CTA.

    Row 0 is the CTA header (:class:`TileTraceField` ``hdr_*``); row ``1 + i`` holds the ``i``-th work tile the CTA
    consumed. Each record is written by lane 0 of its owning warp with ``%clock64`` (one SM clock per CTA, so the
    records of one CTA compare directly); rows past the capacity are dropped, never wrapped.
    """

    fields = 8

    def __init__(self, base_address: Int64, cta_index: Int32, rows: int) -> None:
        self.base_address = Int64(base_address)
        self.cta_index = Int32(cta_index)
        self.rows = rows

    def __extract_mlir_values__(self) -> list:
        return extract_mlir_values(self.base_address) + extract_mlir_values(self.cta_index)

    def __new_from_mlir_values__(self, values: list) -> "TileTrace":
        return TileTrace(
            new_from_mlir_values(self.base_address, values[:1]),
            new_from_mlir_values(self.cta_index, values[1:2]),
            self.rows,
        )

    def __get_mlir_types__(self) -> list:
        return get_mlir_types(self.base_address) + get_mlir_types(self.cta_index)

    @cute.jit
    def store(self, row: Int32, field: cutlass.Constexpr[int], value: Int64) -> None:
        """Lane 0 of the calling warp writes ``value`` to ``field`` of ``row`` (dropped past the capacity)."""
        if cute.arch.lane_idx() == Int32(0):
            if row < Int32(self.rows):
                address = self.base_address + (
                    (Int64(self.cta_index) * Int64(self.rows) + Int64(row)) * Int64(self.fields)
                    + Int64(field)
                ) * Int64(8)
                stg_b64(address, value)


class TileTraceField:
    """Record layout of one :class:`TileTrace` row (``clk`` = ``%clock64``, ``gt`` = ``%globaltimer``)."""

    # Tile rows (1 + tile index): MMA warp of the leader CTA, the first epilogue warp, the TMA-B warp.
    mma_start_clk = 0  # the MMA warp got the tile
    mma_acc_clk = 1  # accumulator stage acquired
    mma_first_full_clk = 2  # first k-block stage full
    mma_end_clk = 3  # last k-block MMAs queued and released
    meta = (
        4  # phase | valid tokens << 4 | tile_m << 16 | tile_n << 32 | expert << 48 (epilogue warp)
    )
    epi_full_clk = 5  # accumulator full: the tile's MMAs completed
    epi_done_clk = 6  # epilogue returned (accumulator released, stores issued)
    tma_b_ready_clk = 7  # TMA-B passed the tile's input / FC2 dependency wait
    # Header row 0 (scheduler warp at entry, MMA warp at exit).
    hdr_entry_gt = 0
    hdr_entry_clk = 1
    hdr_exit_gt = 2
    hdr_exit_clk = 3
    hdr_mma_tiles = 4


def clock() -> Int64:
    """Per-SM cycle counter for wait sums."""
    return read_clock64()


__all__ = [
    "GenphaseCommStampSlot",
    "GenphaseStampSlot",
    "KernelStamps",
    "MegaMoeStampSlot",
    "TileTrace",
    "TileTraceField",
    "clock",
    "read_globaltimer",
]
