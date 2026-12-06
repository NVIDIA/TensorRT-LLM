# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Software grid and NVLink synchronization for persistent kernels."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64

from .device_workspace import DeviceWorkspace
from .ptx_helpers import (
    ld_acquire_sys_s32,
    ld_relaxed_sys_s32,
    nanosleep,
    red_add_relaxed_sys_s32,
    st_relaxed_sys_s32,
)


class SoftwareGridSync:
    """Reusable device-local barrier over a phase-flipping GMEM counter."""

    finish_sum_tag = 0x80000000
    grid_counter_region = "software_grid_sync.counter"

    def __init__(self, *, barrier_id: int, grid_sync_spin_ns: int = 0) -> None:
        self.barrier_id = barrier_id
        self.grid_sync_spin_ns = max(0, int(grid_sync_spin_ns))
        self._grid_counter = None

    def __extract_mlir_values__(self) -> list:
        return []

    def __new_from_mlir_values__(self, values: list) -> "SoftwareGridSync":
        if values:
            raise ValueError(f"SoftwareGridSync expected no MLIR values, got {len(values)}.")
        return self

    def register_device_workspace(self, workspace: DeviceWorkspace) -> None:
        workspace.register(
            self.grid_counter_region,
            cutlass.Int32,
            (1,),
            buffer_space="local",
            byte_alignment=16,
            reset="zero_on_first_allocate",
        )

    @cute.jit
    def assign_device_members(self, workspace: DeviceWorkspace) -> None:
        self._grid_counter = workspace.ptr(self.grid_counter_region)

    def remove_device_members(self) -> None:
        self._grid_counter = None

    @cute.jit
    def _cta_rendezvous(self, participating_threads: int) -> None:
        cute.arch.barrier(barrier_id=self.barrier_id, number_of_threads=participating_threads)

    @cute.jit
    def sync(
        self,
        participating_threads: int,
        actual_cta_count: Int32,
        linear_cta_idx: Int32,
        thread_idx_in_group: Int32,
    ) -> None:
        self._cta_rendezvous(participating_threads)
        leader_delta = Int32(-self.finish_sum_tag) - (actual_cta_count - Int32(1))
        _inline_grid_sync(
            self._grid_counter,
            linear_cta_idx,
            leader_delta,
            Int32(1),
            thread_idx_in_group,
            self.grid_sync_spin_ns,
        )
        self._cta_rendezvous(participating_threads)

    @cute.jit
    def arrive_only_gather_cta0(
        self,
        participating_threads: int,
        actual_cta_count: Int32,
        linear_cta_idx: Int32,
        thread_idx_in_group: Int32,
    ) -> None:
        """One-way arrive-only local grid gather into CTA 0.

        Non-zero CTAs publish a GPU-scope release increment and return without spinning; CTA 0
        waits for all peers, acquires their writes, resets the counter, and synchronizes its own
        participating threads before continuing. Valid only as the final grid barrier of a kernel
        when non-zero CTAs perform no further workspace accesses or barriers afterwards.
        """
        self._cta_rendezvous(participating_threads)
        if linear_cta_idx != Int32(0):
            if thread_idx_in_group == Int32(0):
                cute.arch.atomic_add(self._grid_counter, Int32(1), sem="release", scope="gpu")
        else:
            if thread_idx_in_group == Int32(0):
                target = actual_cta_count - Int32(1)
                while cute.arch.load(self._grid_counter, Int32, sem="relaxed", scope="gpu") != target:
                    if cutlass.const_expr(self.grid_sync_spin_ns > 0):
                        nanosleep(self.grid_sync_spin_ns)
                _ = cute.arch.load(self._grid_counter, Int32, sem="acquire", scope="gpu")
                cute.arch.store(self._grid_counter, Int32(0), sem="relaxed", scope="gpu")
            self._cta_rendezvous(participating_threads)


class NvlinkBarrier(SoftwareGridSync):
    """All-rank NVLink barrier layered over software grid sync.

    When ``lockfree_barrier=True`` and ``world_size <= 32``, uses a lock-free 32-byte-strided
    per-rank epoch matrix (one cache sector per peer rank) driven by warp 0 of CTA 0; otherwise
    falls back to the sense-reversing ``red.add.relaxed.sys`` barrier.
    """

    period = 4
    max_lockfree_world_size = 32
    lockfree_slot_stride_bytes = 32
    grid_counter_region = "nvlink.token_comm.grid_sync_counter"
    phase_counter_region = "nvlink.token_comm.nvlink_phase_counter"
    signal_region = "nvlink.token_comm.nvlink_signal"
    signal_ranks_region = "nvlink.token_comm.nvlink_signal_ranks"

    def __init__(
        self,
        *,
        world_size: int,
        barrier_id: int,
        lockfree_barrier: bool = False,
        grid_sync_spin_ns: int = 0,
        nvlink_spin_ns: int = 0,
    ) -> None:
        super().__init__(barrier_id=barrier_id, grid_sync_spin_ns=grid_sync_spin_ns)
        self.world_size = world_size
        self.lockfree_barrier = bool(lockfree_barrier) and (self.world_size <= self.max_lockfree_world_size)
        self.nvlink_spin_ns = max(0, int(nvlink_spin_ns))
        self._phase_counter = None
        self._signal = None
        self._signal_ranks = None
        self._local_rank = None
        self._peer_rank_ptr_mapper = None

    def register_device_workspace(self, workspace: DeviceWorkspace) -> None:
        super().register_device_workspace(workspace)
        workspace.register(
            self.phase_counter_region,
            cutlass.Int32,
            (1,),
            buffer_space="local",
            byte_alignment=16,
            reset="zero_on_first_allocate",
        )
        workspace.register(
            self.signal_region,
            cutlass.Int32,
            (2,),
            buffer_space="shared",
            byte_alignment=16,
            reset="zero_on_first_allocate",
        )
        if self.lockfree_barrier:
            workspace.register(
                self.signal_ranks_region,
                cutlass.Int32,
                (self.max_lockfree_world_size * (self.lockfree_slot_stride_bytes // 4),),
                buffer_space="shared",
                byte_alignment=128,
                reset="zero_on_first_allocate",
            )

    @cute.jit
    def assign_device_members(
        self,
        workspace: DeviceWorkspace,
        peer_rank_ptr_mapper,
        local_rank=None,
    ) -> None:
        # Explicit base call: inside a @cute.jit method a zero-argument super() resolves from the
        # runtime type, so a subclass of NvlinkBarrier would recurse into this method instead.
        SoftwareGridSync.assign_device_members(self, workspace)
        self._phase_counter = workspace.ptr(self.phase_counter_region)
        self._signal = workspace.ptr(self.signal_region)
        if cutlass.const_expr(self.lockfree_barrier):
            self._signal_ranks = workspace.ptr(self.signal_ranks_region)
        else:
            self._signal_ranks = None
        self._local_rank = local_rank
        self._peer_rank_ptr_mapper = peer_rank_ptr_mapper

    def remove_device_members(self) -> None:
        super().remove_device_members()
        self._phase_counter = None
        self._signal = None
        self._signal_ranks = None
        self._local_rank = None
        self._peer_rank_ptr_mapper = None

    @cute.jit
    def arrive_and_wait(
        self,
        participating_threads: int,
        actual_cta_count: Int32,
        linear_cta_idx: Int32,
        thread_idx_in_group: Int32,
        *,
        prologue_grid_sync: bool,
        epilogue_grid_sync: bool,
        arrive_only_gather: bool = False,
    ) -> None:
        use_lockfree = self.lockfree_barrier and (self._local_rank is not None)
        use_arrive_only = (
            arrive_only_gather
            and use_lockfree
            and prologue_grid_sync
            and (not epilogue_grid_sync)
        )
        if cutlass.const_expr(prologue_grid_sync):
            if cutlass.const_expr(use_arrive_only):
                self.arrive_only_gather_cta0(
                    participating_threads,
                    actual_cta_count,
                    linear_cta_idx,
                    thread_idx_in_group,
                )
            else:
                self.sync(
                    participating_threads,
                    actual_cta_count,
                    linear_cta_idx,
                    thread_idx_in_group,
                )

        if linear_cta_idx == Int32(0):
            if cutlass.const_expr(use_lockfree):
                if cutlass.const_expr(not prologue_grid_sync):
                    self._cta_rendezvous(participating_threads)
                if thread_idx_in_group < Int32(32):
                    target_epoch = Int32(0)
                    if thread_idx_in_group == Int32(0):
                        target_epoch = (
                            cute.arch.load(
                                self._phase_counter,
                                Int32,
                                sem="relaxed",
                                scope="gpu",
                            )
                            + Int32(1)
                        )
                    target_epoch = Int32(cute.arch.shuffle_sync(target_epoch, Int32(0)))
                    # All 32 lanes of warp 0 issue fence.acq_rel.sys in lockstep (one MEMBAR.SYS)
                    # so every lane's peer store is formally ordered after the CTA rendezvous.
                    cute.arch.fence_acq_rel_sys()
                    signal_ranks_base = self._signal_ranks.toint()
                    stride_bytes = self.lockfree_slot_stride_bytes
                    my_byte_off = Int64(self._local_rank) * Int64(stride_bytes)
                    if thread_idx_in_group < Int32(self.world_size):
                        dst_addr = self._peer_rank_ptr_mapper.map(
                            signal_ranks_base,
                            thread_idx_in_group,
                            my_byte_off,
                        )
                        st_relaxed_sys_s32(dst_addr, target_epoch)
                    cute.arch.sync_warp()
                    my_slot = signal_ranks_base + Int64(thread_idx_in_group) * Int64(stride_bytes)
                    not_ready = cutlass.Boolean(False)
                    if thread_idx_in_group < Int32(self.world_size):
                        not_ready = (ld_relaxed_sys_s32(my_slot) - target_epoch) < Int32(0)
                    while Int32(cute.arch.vote_ballot_sync(not_ready)) != Int32(0):
                        if cutlass.const_expr(self.nvlink_spin_ns > 0):
                            nanosleep(self.nvlink_spin_ns)
                        if thread_idx_in_group < Int32(self.world_size):
                            not_ready = (ld_relaxed_sys_s32(my_slot) - target_epoch) < Int32(0)
                    if thread_idx_in_group < Int32(self.world_size):
                        _ = ld_acquire_sys_s32(my_slot)
                    cute.arch.sync_warp()
                    if thread_idx_in_group == Int32(0):
                        cute.arch.store(self._phase_counter, target_epoch)
                self._cta_rendezvous(participating_threads)
            else:
                status = cute.arch.load(
                    self._phase_counter,
                    Int32,
                    sem="relaxed",
                    scope="gpu",
                ) & Int32(3)
                signal_phase = status & Int32(1)
                signal_direction = status >> Int32(1)
                signal_delta = Int32(1)
                signal_target = Int32(self.world_size)
                if signal_direction != Int32(0):
                    signal_delta = Int32(-1)
                    signal_target = Int32(0)

                self._cta_rendezvous(participating_threads)
                if thread_idx_in_group == Int32(0):
                    cute.arch.fence_acq_rel_sys()
                self._cta_rendezvous(participating_threads)

                rank_round_count = (
                    self.world_size + participating_threads - 1
                ) // participating_threads
                signal_base_address = self._signal.toint()
                signal_byte_offset = Int64(signal_phase * Int32(4))
                for rank_round in cutlass.range_constexpr(rank_round_count):
                    destination_rank = (
                        Int32(rank_round * participating_threads)
                        + thread_idx_in_group
                    )
                    if destination_rank < Int32(self.world_size):
                        destination_address = self._peer_rank_ptr_mapper.map(
                            signal_base_address,
                            destination_rank,
                            signal_byte_offset,
                        )
                        red_add_relaxed_sys_s32(
                            destination_address,
                            signal_delta,
                        )

                self._cta_rendezvous(participating_threads)
                if thread_idx_in_group == Int32(0):
                    cute.arch.atomic_add(
                        self._phase_counter,
                        Int32(1),
                        sem="relaxed",
                        scope="gpu",
                    )
                    local_signal = self._signal + signal_phase
                    while cute.arch.load(
                        local_signal,
                        Int32,
                        sem="acquire",
                        scope="sys",
                    ) != signal_target:
                        pass

        if cutlass.const_expr(epilogue_grid_sync):
            self.sync(
                participating_threads,
                actual_cta_count,
                linear_cta_idx,
                thread_idx_in_group,
            )

    @cute.jit
    def finalize(
        self,
        completed_calls: int,
        participating_threads: int,
        actual_cta_count: Int32,
        linear_cta_idx: Int32,
        thread_idx_in_group: Int32,
    ) -> None:
        period = 1 if self.lockfree_barrier else self.period
        padding_calls = (-completed_calls) % period
        for _ in cutlass.range_constexpr(padding_calls):
            self.arrive_and_wait(
                participating_threads,
                actual_cta_count,
                linear_cta_idx,
                thread_idx_in_group,
                prologue_grid_sync=True,
                epilogue_grid_sync=True,
            )


@cute.jit
def _inline_grid_sync(
    counter,
    linear_cta_idx,
    leader_delta,
    other_delta,
    thread_idx_in_group,
    spin_ns: int = 0,
) -> None:
    if cutlass.const_expr(spin_ns > 0):
        spin_body = (
            "SPIN:\n\t"
            "ld.relaxed.gpu.global.b32 %current, [$0];\n\t"
            "xor.b32 %current, %current, %old;\n\t"
            "and.b32 %current, %current, 0x80000000;\n\t"
            "setp.eq.u32 %waiting, %current, 0;\n\t"
            "@!%waiting bra AFTER_SPIN;\n\t"
            f"nanosleep.u32 {int(spin_ns)};\n\t"
            "bra SPIN;\n\t"
            "AFTER_SPIN:\n\t"
        )
    else:
        spin_body = (
            "SPIN:\n\t"
            "ld.relaxed.gpu.global.b32 %current, [$0];\n\t"
            "xor.b32 %current, %current, %old;\n\t"
            "and.b32 %current, %current, 0x80000000;\n\t"
            "setp.eq.u32 %waiting, %current, 0;\n\t"
            "@%waiting bra SPIN;\n\t"
        )
    llvm.inline_asm(
        None,
        [
            counter.toint().ir_value(),
            Int32(linear_cta_idx).ir_value(),
            leader_delta.ir_value(),
            other_delta.ir_value(),
            Int32(thread_idx_in_group).ir_value(),
        ],
        (
            "{\n\t"
            ".reg .b32 %delta; .reg .b32 %old; .reg .b32 %current;\n\t"
            ".reg .pred %not_leader; .reg .pred %is_cta0; "
            ".reg .pred %waiting;\n\t"
            "setp.ne.u32 %not_leader, $4, 0;\n\t"
            "@%not_leader bra DONE;\n\t"
            "setp.eq.u32 %is_cta0, $1, 0;\n\t"
            "selp.b32 %delta, $2, $3, %is_cta0;\n\t"
            "atom.release.gpu.global.add.u32 %old, [$0], %delta;\n\t"
            + spin_body
            + "fence.acq_rel.gpu;\n\t"
            "DONE:\n\t"
            "}"
        ),
        "l,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
    )


__all__ = ["NvlinkBarrier", "SoftwareGridSync"]
