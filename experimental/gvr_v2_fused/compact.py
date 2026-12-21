# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compact packed MXFP4 candidate banks for GVR and restore logical key indices."""

from collections.abc import Callable
from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.utils.smem_allocator import SmemAllocator


class PackGvrCandidates:
    """Produce a contiguous FP32 prefix and logical key indices for each row."""

    def __init__(self, banks: int) -> None:
        self.banks = banks

    @cute.jit
    def __call__(
        self,
        raw: cute.Tensor,
        ends: cute.Tensor,
        counts: cute.Tensor,
        queue: cute.Tensor,
        scores: cute.Tensor,
        positions: cute.Tensor,
        lengths: cute.Tensor,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(raw, ends, counts, queue, scores, positions, lengths).launch(
            grid=(raw.shape[0], 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        raw: cute.Tensor,
        ends: cute.Tensor,
        counts: cute.Tensor,
        queue: cute.Tensor,
        scores: cute.Tensor,
        positions: cute.Tensor,
        lengths: cute.Tensor,
    ) -> None:
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        tid = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0]
        # Each recovery task covers four rows. An overflow sets the count negative.
        if row % 4 == 0 and tid < 32:
            task = row + tid
            repair = False
            if tid < 4:
                repair = (ends[task] > 512) & (counts[task] < 512)
            active = cute.arch.vote_ballot_sync(repair)
            if tid == 0 and active != 0:
                slot = cute.arch.atomic_add(
                    queue.iterator.llvm_ptr, cutlass.Int32(1), sem="relaxed", scope="gpu"
                )
                queue[slot + 1] = row // 4

        count = counts[row]
        usable = (count >= 512) & (ends[row] > 512)
        if tid == 0:
            length = cutlass.Int32(0)
            if usable:
                length = count
            lengths[row] = length
        if usable:
            # The first eight words hold bank lengths. The payload pairs score bits and key IDs.
            lanes = 256 // self.banks
            span = (raw.shape[1] - 8) // self.banks
            bank = tid // lanes
            lane = tid % lanes
            start = cutlass.Int32(0)
            for b in cutlass.range_constexpr(self.banks - 1):
                if bank > b:
                    start = start + cutlass.Int32(raw[row, b])
            amount = cutlass.Int32(raw[row, bank])
            for i in cutlass.range(lane, amount, lanes):
                pair = cutlass.Uint64(raw[row, 8 + bank * span + i])
                word = cutlass.Uint32(pair >> 32)
                scores[row, start + i] = cutlass.Float32(
                    llvm.bitcast(cutlass.Float32.mlir_type, word.ir_value())
                )
                positions[row, start + i] = cutlass.Int32(pair & 0xFFFFFFFF)


class MapSingleCutoffCta:
    """Distribute 512 gathers and the compressed prefix scan across eight warps."""

    @cute.jit
    def __call__(
        self,
        scores: cute.Tensor,
        chosen: cute.Tensor,
        positions: cute.Tensor,
        lengths: cute.Tensor,
        ends: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(scores, chosen, positions, lengths, ends, out).launch(
            grid=(out.shape[0], 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        scores: cute.Tensor,
        chosen: cute.Tensor,
        positions: cute.Tensor,
        lengths: cute.Tensor,
        ends: cute.Tensor,
        out: cute.Tensor,
    ):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        row = cute.arch.block_idx()[0]
        end = ends[row]
        size = lengths[row]
        smem = SmemAllocator()
        part_min = smem.allocate_tensor(
            element_type=cutlass.Float32, layout=cute.make_layout((8,)), byte_alignment=32
        )
        part_count = smem.allocate_tensor(
            element_type=cutlass.Int32, layout=cute.make_layout((8,)), byte_alignment=32
        )
        part_id = smem.allocate_tensor(
            element_type=cutlass.Int32, layout=cute.make_layout((8,)), byte_alignment=32
        )
        if end <= 512 or size < 512:
            for j in cutlass.range_constexpr(2):
                col = tid + 256 * j
                value = cutlass.Int32(-1)
                if end <= 512 and col < end:
                    value = col
                out[row, col] = value
        else:
            selected = cute.make_rmem_tensor((2,), cutlass.Float32)
            ids = cute.make_rmem_tensor((2,), cutlass.Int32)
            invalid = cutlass.Int32(0)
            for j in cutlass.range_constexpr(2):
                idx = chosen[row, tid + 256 * j]
                safe = min(max(idx, 0), size - 1)
                word = positions[row, safe]
                if idx != safe:
                    word = cutlass.Int32(-1)
                    invalid = cutlass.Int32(1)
                selected[j] = scores[row, safe]
                ids[j] = word
            val = cute.arch.fmax(-selected[0], -selected[1])
            for bit in cutlass.range_constexpr(5):
                val = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, offset=1 << bit))
            if lane == 0:
                part_min[warp] = val
            cute.arch.sync_threads()
            # Each subgroup of eight lanes receives the same eight partials.
            val = part_min[lane % 8]
            for bit in cutlass.range_constexpr(3):
                val = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, offset=1 << bit))
            pivot = -val
            hits = invalid * 2
            for j in cutlass.range_constexpr(2):
                hits = hits + cutlass.Int32(selected[j] == pivot)
            hits = cute.arch.warp_reduction_sum(hits)
            if lane == 0:
                part_count[warp] = hits
            cute.arch.sync_threads()
            # Four copies of each partial contribute to this warp-wide sum.
            hits = cute.arch.warp_reduction_sum(part_count[lane % 8])
            # With one selected cutoff score, prefer its largest logical ID in
            # the compact candidate set. Multiple selected ties retain GVR order.
            if hits == 4:
                largest = cutlass.Int32(-1)
                for i in cutlass.range(tid, size, 256):
                    if scores[row, i] == pivot:
                        largest = max(largest, positions[row, i])
                for bit in cutlass.range_constexpr(5):
                    largest = max(largest, cute.arch.shuffle_sync_bfly(largest, offset=1 << bit))
                if lane == 0:
                    part_id[warp] = largest
                cute.arch.sync_threads()
                largest = part_id[lane % 8]
                for bit in cutlass.range_constexpr(3):
                    largest = max(largest, cute.arch.shuffle_sync_bfly(largest, offset=1 << bit))
                for j in cutlass.range_constexpr(2):
                    if selected[j] == pivot:
                        ids[j] = largest
            for j in cutlass.range_constexpr(2):
                out[row, tid + 256 * j] = ids[j]


PackGvrCandidates.kernel.set_name_prefix(
    PackGvrCandidates.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
MapSingleCutoffCta.kernel.set_name_prefix(
    MapSingleCutoffCta.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@lru_cache(maxsize=8)
def compile_compaction(banks: int, device: int) -> tuple[Callable, Callable]:
    """Compile the two dynamic-shape kernels for the current device."""
    i32, i64, f32 = cutlass.Int32, cutlass.Int64, cutlass.Float32

    def fake(dtype: type, rank: int) -> cute.Tensor:
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            tuple(cute.sym_int() for _ in range(rank)),
            stride_order=tuple(reversed(range(rank))),
            assumed_align=16,
        )

    def compile_kernel(kernel: object, *specs: tuple[type, int]) -> Callable:
        return cute.compile(
            kernel,
            *[fake(dtype, rank) for dtype, rank in specs],
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    vector = (i32, 1)
    matrix = (i32, 2)
    pack = compile_kernel(
        PackGvrCandidates(banks), (i64, 2), vector, vector, vector, (f32, 2), matrix, vector
    )
    remap = compile_kernel(MapSingleCutoffCta(), (f32, 2), matrix, matrix, vector, vector, matrix)
    return pack, remap
