# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""FP6 and FP8 PLP attention kernels: two-stage Blackwell attention on rotated queries and
centered keys.

One class holds the kernel. A class for each format sets what differs:

* FP8 stores Q and K as E4M3, takes 96-key tiles and accumulates FP32 scores with the CuTe MMA.
* FP6 stores Q and K as E2M3, takes 160-key tiles and accumulates FP16 scores with an MMA that
  it issues in PTX. Clusters of CTAs share its K/V tiles.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ..constants import E4M3_MAX, PARTIAL_ROW_PITCH, SCORE_STEPS, TILE, VALUE_ROWS
from . import tile_scheduler
from .common import (
    BOX_MODES,
    MMA_TILE_MODES,
    _pack_float8_codes,
    _tmem_acquire,
    _tmem_release,
    cp_async_bulk_1d_global2shared,
    make_aligned_tensor,
    select_pipeline,
    select_ternary,
    subgroup_sync,
    tcgen05_mma_f8f6f4,
    thread_fmax,
    tma_partition_tiles,
)
from .tail_plan import TailLimits

LOG2_P8_SCALE_SPLIT = 15.75
# The kernel stores a probability as an E5M2 float: one sign bit, five exponent bits and two
# mantissa bits. Its code is that bit pattern read as an integer. The lowest exponent bit has
# the weight 4, thus the code increases by 4 each time the probability doubles:
#   1.0 = 0 01111 00 = 60
#   2.0 = 0 10000 00 = 64
#   4.0 = 0 10001 00 = 68
# The softmax calculates the code as a linear function of the score.
PROBABILITY_EXPONENT_BIAS = 15.0
PROBABILITY_CODES_PER_OCTAVE = 4.0
ROW_HEADROOM_OCTAVES = 10.0
# The largest probability code.
CODE_TOP = (LOG2_P8_SCALE_SPLIT + PROBABILITY_EXPONENT_BIAS) * PROBABILITY_CODES_PER_OCTAVE
LOAD_POLL_NS = 32

THREADS_PER_WARP = 32
WARPS_PER_CTA = 16
# The kernel has no code that is specific to one architecture: the name selects the size of
# tensor memory.
ARCH = "sm_100"
QUERY_STAGES = 2
# Keys of one block of the values, which one P.V product multiplies.
KEY_BLOCK = 32
# One box of the output store: the rows of one warp, half of the channels.
OUTPUT_BOX = (THREADS_PER_WARP, TILE // 2)
# First tensor memory column of the output of each query stage: the outputs are the last
# columns.
OUTPUT_COLUMN = tuple(
    cute.arch.get_max_tmem_alloc_cols(ARCH) - (QUERY_STAGES - stage) * VALUE_ROWS
    for stage in range(QUERY_STAGES)
)


def _key_tile(fp16_scores: bool) -> int:
    """Keys of a key tile: the largest number of blocks of keys whose scores and probabilities
    fit in the tensor memory columns in front of the outputs. A key has one column of FP32
    scores for each query stage, or one column of FP16 scores for all query stages, and a
    quarter of a column of probabilities for each query stage."""
    quarter_columns_per_key = (4 if fp16_scores else 4 * QUERY_STAGES) + QUERY_STAGES
    return 4 * OUTPUT_COLUMN[0] // quarter_columns_per_key // KEY_BLOCK * KEY_BLOCK


FP6_KEY_TILE = _key_tile(fp16_scores=True)
# FP16 code arithmetic of the FP6 kernel: score * scale + (CODE_OFFSET + CODE_TOP - anchor),
# clamped below at CODE_OFFSET, whose FP16 bits carry the code in the low byte. CODE_OFFSET is
# thus a multiple of 256 from 1024 to 1792: FP16 numbers from 1024 to 2048 are integers.
CODE_OFFSET = 1536.0
assert CODE_OFFSET % 256 == 0 and 1024 <= CODE_OFFSET and CODE_OFFSET + 256 <= 2048
# The FP6 kernel stores queries and keys as E2M3: the largest rotated element of a query row,
# and of a K/V head's keys, at 7.5.
FP6_MAX = {"e2m3": 7.5, "e3m2": 28.0}
FP6_TYPE = {"e2m3": 3, "e3m2": 4}
FP6_Q_FORMAT = "e2m3"
FP6_K_FORMAT = "e2m3"
# FP16 scores (|score| <= 128 * 7.5 * 7.5): one 16-bit score per TMEM column.
FP6_QK_IDESC = (
    (0 << 4)
    | (FP6_TYPE[FP6_Q_FORMAT] << 7)
    | (FP6_TYPE[FP6_K_FORMAT] << 10)
    | ((FP6_KEY_TILE >> 3) << 17)
    | ((TILE >> 4) << 24)
)


def _follower_ready(barrier, phase, wait_ns):
    """Whether the followers of the cluster arrived at `barrier`. `wait_ns` is the time operand
    of the instruction; None leaves it out."""
    time = "" if wait_ns is None else f", {wait_ns}"
    waited = cute.arch.inline_ptx(
        "{ .reg .pred ready; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "ready, [{$r0}], {$r1}" + time + "; selp.u32 {$w0}, 1, 0, ready; }",
        write_only_types=[Int32],
        read_only_args=[Int32(barrier.toint()), phase],
    )
    return waited != Int32(0)


def _load_scores_f16(taddr: Int32):
    """Read adjacent pairs of loosely stored FP16 scores."""
    assembly = "{ .reg .b32 column; "
    for start in range(0, FP6_KEY_TILE, 64):
        pairs = min(FP6_KEY_TILE - start, 64) // 2
        registers = ", ".join("{$w%d}" % (start // 2 + i) for i in range(pairs))
        assembly += (
            f"add.u32 column, {{$r0}}, {start}; "
            f"tcgen05.ld.sync.aligned.32x32b.x{pairs}.pack::16b.b32 "
            "{" + registers + "}, [column]; "
        )
    return list(
        cute.arch.inline_ptx(
            assembly + "tcgen05.wait::ld.sync.aligned; }",
            write_only_types=[Int32] * (FP6_KEY_TILE // 2),
            read_only_args=[taddr],
        )
    )


def _mask_pair(pair: Int32, first_key: int, last_keys: Int32) -> Int32:
    """Scores of keys at or past `last_keys` set to -inf (FP16)."""
    lo = select_ternary(first_key < last_keys, pair & Int32(0xFFFF), Int32(0xFC00), Int32)
    hi = select_ternary(first_key + 1 < last_keys, pair & Int32(-65536), Int32(-67108864), Int32)
    return lo | hi


def max_packed_f16x2(a: Int32, b: Int32) -> Int32:
    """The larger value of `a` and `b` in each half. Each argument holds two FP16 values."""
    return cute.arch.inline_ptx(
        "max.f16x2 {$w0}, {$r0}, {$r1};", write_only_types=[Int32], read_only_args=[a, b]
    )


def thread_fmax_f16(pairs) -> Float32:
    """The largest of the FP16 values that one thread holds in registers, as FP32.

    `pairs` is a Python list of 32-bit register values. Each one holds two FP16 values. The
    function emits a tree that reduces three pairs to one in each step.
    """
    while len(pairs) > 2:
        groups = len(pairs) // 3
        pairs = [
            max_packed_f16x2(max_packed_f16x2(pairs[i * 3], pairs[i * 3 + 1]), pairs[i * 3 + 2])
            for i in range(groups)
        ] + pairs[groups * 3 :]
    maximum = max_packed_f16x2(*pairs) if len(pairs) == 2 else pairs[0]
    return cute.arch.inline_ptx(
        "{ .reg .b16 l, h, m; mov.b32 {l, h}, {$r0}; max.f16 m, l, h; cvt.f32.f16 {$w0}, m; }",
        write_only_types=[Float32],
        read_only_args=[maximum],
    )


def cvt_f32_to_f16x2(x: Float32, rnd: str) -> Int32:
    """`x` converted to FP16, in the two halves of the result.

    `rnd` is the rounding mode: "rn" rounds to the nearest value and "rm" rounds toward minus
    infinity.
    """
    assert rnd in ("rn", "rm")
    return cute.arch.inline_ptx(
        f"{{ .reg .b16 h; cvt.{rnd}.f16.f32 h, {{$r0}}; mov.b32 {{$w0}}, {{h, h}}; }}",
        write_only_types=[Int32],
        read_only_args=[x],
    )


def cvt_f16x2_low_to_f32(x: Int32) -> Float32:
    """The FP16 value in the low half of `x`, converted to FP32."""
    return cute.arch.inline_ptx(
        "{ .reg .b16 l, h; mov.b32 {l, h}, {$r0}; cvt.f32.f16 {$w0}, l; }",
        write_only_types=[Float32],
        read_only_args=[x],
    )


def _codes_f16(p0: Int32, p1: Int32, scale: Int32, offset: Int32) -> Int32:
    """Four E5M2 weight codes from four FP16 scores: score * scale + offset lands in [1024, 2048)
    where FP16 steps are integers, so the FMA rounds to the code; codes below zero clamp to the
    1536 offset; the low byte of each half is the code."""
    return cute.arch.inline_ptx(
        "{ .reg .b32 a, b, floor;\n"
        " mov.b32 floor, 0x66006600;\n"
        " fma.rn.f16x2 a, {$r0}, {$r2}, {$r3};\n"
        " fma.rn.f16x2 b, {$r1}, {$r2}, {$r3};\n"
        " max.f16x2 a, a, floor;\n"
        " max.f16x2 b, b, floor;\n"
        " prmt.b32 {$w0}, a, b, 0x6420; }",
        write_only_types=[Int32],
        read_only_args=[p0, p1, scale, offset],
    )


def _unpack_f16x2(x: Int32):
    return cute.arch.inline_ptx(
        "{ .reg .b16 l, h; mov.b32 {l, h}, {$r0}; cvt.f32.f16 {$w0}, l; cvt.f32.f16 {$w1}, h; }",
        write_only_types=[Float32, Float32],
        read_only_args=[x],
    )


def _smem_desc_lo(addr: Int32) -> Int32:
    """Low word of a K-major SW32 shared-memory descriptor (start address, LBO 16 bytes).

    A descriptor has 64 bits. Its high word is the same for all the operands of the product,
    thus `_issue_qk_blocks` writes it as a constant. The kernel keeps only the low word of each
    operand: a 64-bit descriptor occupies two 32-bit registers, and the product warps have few
    registers.
    """
    return ((addr >> 4) & Int32(16383)) | Int32(65536)


def _issue_qk_blocks(d_addr: Int32, a_lo: Int32, b_lo: Int32) -> None:
    """The four 32-channel blocks of one score product, issued by one elected lane: E2M3 queries
    x E2M3 keys, both K-major SW32 (SBO 256 bytes); FP16 accumulation."""
    high = (256 >> 4) | (1 << 14) | (6 << 29)
    body = (
        "{\n .reg .pred leader;\n .reg .b32 id, low_a, low_b, hi;\n .reg .b64 ad, bd;\n"
        " elect.sync _|leader, -1;\n"
        f" mov.b32 id, {FP6_QK_IDESC};\n mov.b32 hi, {high};\n"
        " mov.b32 low_a, {$r1};\n mov.b32 low_b, {$r2};\n"
    )
    for block in range(4):
        if block:
            body += f" add.u32 low_a, low_a, {(TILE * 32) >> 4};\n add.u32 low_b, low_b, {(FP6_KEY_TILE * 32) >> 4};\n"
        body += (
            " mov.b64 ad, {low_a, hi};\n mov.b64 bd, {low_b, hi};\n"
            f" @leader tcgen05.mma.cta_group::1.kind::f8f6f4 [{{$r0}}], ad, bd, id, {1 if block else 0};\n"
        )
    cute.arch.inline_ptx(body + "}", read_only_args=[d_addr, a_lo, b_lo])


class _BlackwellRotatedAttention:
    """The attention kernel of the two formats. `attend` is the body of the kernel; a class for
    one format has the kernel that runs it, so that the kernel carries the name of its class."""

    arch_str = ARCH
    head_dim = TILE
    acc_dtype = Float32
    query_stages = QUERY_STAGES
    threads_per_cta = THREADS_PER_WARP * WARPS_PER_CTA
    # A group of threads has one thread for each row of a query tile. Each query stage has a
    # group of softmax threads. One more group makes the corrections. The softmax groups are
    # the first warps, then the correction group, then the other warps.
    threads_per_group = TILE
    warps_per_group = threads_per_group // THREADS_PER_WARP
    correction_warp = QUERY_STAGES * warps_per_group
    mma_warp_stage0 = correction_warp + warps_per_group
    load_warp = mma_warp_stage0 + 1
    mma_warp_stage1 = mma_warp_stage0 + 2
    # The correction warps and the warps from mma_warp_stage0 on share 128 registers between them.
    registers_softmax = 192
    registers_mma = 72
    registers_correction = 128 - registers_mma
    output_column = OUTPUT_COLUMN

    # A class for one format sets the attributes below.

    # Facts of the format.
    # The largest stored magnitude of a query element and of a key element.
    q_max: float
    k_max: float
    # Channels that the rotation of the queries and of the keys combines.
    rotation: int
    # The scores accumulate in FP16 and both query stages use one score region. Without it they
    # accumulate in FP32 and each query stage has its score region.
    fp16_scores: bool

    # Numeric recipe. The preparation kernels use the same values.
    # A key is stored as key * key_gain / extent.
    key_gain: float
    # The rotation is not normalized: q_norm is the share of the queries in its normalization.
    q_norm: float
    # Rows whose scores could exceed this many octaves take the FP32 relative path.
    absolute_mode_octaves: float

    # Performance switches. They do not change the result.
    # CTAs of a cluster that shares one multicast K/V stream, and the size of the clusters that
    # the launch falls back to (None: the launch has no fallback).
    cluster_ctas: int
    fallback_cluster_ctas: int | None
    tail_limits: TailLimits
    # The load warp polls for a free K/V slot. Without it the warp blocks.
    poll_kv_slots: bool
    # Poll interval of the output warps for the accumulators of a stage (None: they block).
    output_poll_ns: int | None
    # Time operand of the leader's wait for the followers of its cluster (None: none).
    follower_wait_ns: int | None

    def __init_subclass__(cls):
        super().__init_subclass__()
        # Keys of a key tile.
        cls.key_tile = _key_tile(cls.fp16_scores)
        # The share of the keys in the normalization of the rotation.
        cls.key_norm = cls.rotation / cls.q_norm
        cls.qk_tile = (TILE, cls.key_tile, TILE)
        cls.pv_tile = (TILE, TILE, cls.key_tile)
        score_columns = cls.key_tile if cls.fp16_scores else 2 * cls.key_tile
        cls.score_column = (0, cls.key_tile)
        cls.probability_column = (score_columns, score_columns + cls.key_tile // 4)
        # One slot of packed K/V: the keys of a tile, then VALUE_ROWS rows of its values.
        cls.packed_v_offset = cls.key_tile * TILE
        cls.packed_kv_slot = cls.packed_v_offset + VALUE_ROWS * cls.key_tile

    def __init__(self, queries, keys, heads, kv_heads, tail, multicast, kv_stages=6):
        self.queries = queries
        self.heads = heads
        self.kv_heads = kv_heads
        self.query_group = heads // kv_heads
        self.keys = keys
        self.key_tiles = (keys + self.key_tile - 1) // self.key_tile
        self.tail = tail
        self.multicast = multicast
        self.kv_stages = kv_stages
        self.full_queries = queries % (2 * TILE) == 0
        # The copy engine drops the rows of a box that lie past the end of the output, so the last
        # query tile needs no separate store path.
        self.tma_store = True
        self.last_pv_phases = ((keys - 1) % self.key_tile) // KEY_BLOCK + 1
        self.tmem_alloc_barrier = pipeline.NamedBarrier(2, self.threads_per_cta)
        self.tmem_free_barrier = pipeline.NamedBarrier(7, self.threads_per_group)
        clusters = (self.cluster_ctas, self.fallback_cluster_ctas) if multicast else (1, 1)
        self.launch_clusters = {"cluster": (clusters[0], 1, 1)}
        if self.fallback_cluster_ctas is not None:
            self.launch_clusters["fallback_cluster"] = (clusters[1], 1, 1)

    @cute.jit
    def __call__(
        self,
        q_codes,
        q_multiplier,
        k_extent,
        v_scale,
        v_center,
        packed_kv,
        partials,
        out,
        stream: cuda.CUstream,
    ):
        output_tile = OUTPUT_BOX
        rows = self.queries
        # A compile-time row count that fits in one store box divides into a single box, and
        # every box index then addresses that box. Such a count is a run-time value: the
        # boxes of the warps whose rows lie past the end then start outside the output, where
        # the copy engine drops them.
        if cutlass.const_expr(self.queries <= output_tile[0]):
            rows = Int32(self.queries)
        heads = ((self.query_group, self.kv_heads), 1)
        layout = cute.make_layout(
            (rows, TILE, heads),
            stride=(
                self.heads * TILE,
                1,
                ((TILE, TILE * self.query_group), rows * self.heads * TILE),
            ),
        )
        query = cute.make_tensor(q_codes.iterator, layout)
        output = cute.make_tensor(out.iterator, layout)
        query_scale = cute.make_tensor(
            q_multiplier.iterator,
            cute.make_layout(
                (rows, heads), stride=(self.heads, ((1, self.query_group), self.heads * rows))
            ),
        )
        out_tma = None
        if cutlass.const_expr(self.tma_store):
            output_layout = sm100_utils.make_smem_layout_epi(
                cutlass.BFloat16, utils.LayoutEnum.ROW_MAJOR, output_tile, 1
            )
            output_layout = cute.slice_(output_layout, (None, None, 0))
            atom, tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(), output, output_layout, output_tile
            )
            out_tma = (tensor, atom, output_layout)

        params, grid = tile_scheduler.compute_grid(
            cute.shape((rows, TILE, heads)),
            (2 * TILE, TILE, TILE),
            True,
            tail_plan=self.tail,
            cluster_ctas=self.cluster_ctas,
        )
        if cutlass.const_expr(self.multicast):
            grid = ((grid[0] // self.cluster_ctas) * self.cluster_ctas, 1, 1)
        if cutlass.const_expr(self.tail is not None):
            grid = (self.tail[0], 1, 1)

        group = tcgen05.CtaGroup.ONE
        qk = sm100_utils.make_trivial_tiled_mma(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            group,
            self.qk_tile[:2],
        )
        pv = sm100_utils.make_trivial_tiled_mma(
            cutlass.Float8E5M2,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            group,
            self.pv_tile[:2],
            tcgen05.OperandSource.TMEM,
        )
        sw32 = tcgen05.make_smem_layout_atom(
            tcgen05.SmemLayoutAtomKind.K_SW32, cutlass.Float8E4M3FN
        )
        q_shape = qk.partition_shape_A((TILE, TILE))
        q_layout = tcgen05.tile_to_mma_shape(
            sw32, cute.append(q_shape, self.query_stages), order=(1, 2, 3)
        )
        k_shape = qk.partition_shape_B((self.key_tile, TILE))
        k_layout = tcgen05.tile_to_mma_shape(
            sw32, cute.append(k_shape, self.kv_stages), order=(1, 2, 3)
        )
        k_layout = cute.append(
            cute.select(k_layout, mode=[0, 1, 2]),
            cute.make_layout(self.kv_stages, stride=self.packed_kv_slot),
        )
        q_stage_layout = cute.select(q_layout, mode=[0, 1, 2])
        q_atom, q_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(group),
            query,
            q_stage_layout,
            self.qk_tile,
            qk,
            (1, 1, 1, 1),
        )

        @cute.struct
        class SharedStorage:
            q_barriers: cute.struct.MemRange[Int64, 2 * self.query_stages]
            kv_barriers: cute.struct.MemRange[Int64, 2 * self.kv_stages]
            peer_ready: cute.struct.MemRange[Int64, self.kv_stages if self.multicast else 0]
            score0_barriers: cute.struct.MemRange[Int64, 2]
            score1_barriers: cute.struct.MemRange[Int64, 2]
            p0_barriers: cute.struct.MemRange[Int64, 2]
            p1_barriers: cute.struct.MemRange[Int64, 2]
            ref0_barriers: cute.struct.MemRange[Int64, 2]
            ref1_barriers: cute.struct.MemRange[Int64, 2]
            output_barriers: cute.struct.MemRange[Int64, 4]
            tmem_base: Int32
            references: cute.struct.MemRange[Float32, 2 * TILE * 2]
            output_stage: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, self.threads_per_group * OUTPUT_BOX[1]],
                1024,
            ]
            q: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(q_layout)], 1024
            ]
            kv: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, self.kv_stages * self.packed_kv_slot], 1024
            ]

        self.storage = SharedStorage
        operands = (
            qk,
            pv,
            q_atom,
            q_tensor,
            q_layout,
            k_layout,
            query_scale,
            k_extent,
            v_scale,
            v_center,
            packed_kv,
            partials,
            output,
            out_tma,
            params,
        )
        self.attention(operands).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            **self.launch_clusters,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )

    @cute.jit
    def attend(
        self,
        qk,
        pv,
        q_atom,
        q_tensor,
        q_layout,
        k_layout,
        q_scale,
        k_extent,
        v_scale,
        v_center,
        packed_kv,
        partials,
        output,
        out_tma,
        params,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tid, _, _ = cute.arch.thread_idx()
        s = utils.SmemAllocator().allocate(self.storage)
        cluster = None
        peer = None
        leader = None
        mc_mask = None
        cluster_size = None
        if cutlass.const_expr(self.multicast):
            cluster = cute.make_layout((self.cluster_ctas, 1))
            if cutlass.const_expr(self.fallback_cluster_ctas is None):
                leader = (cute.arch.block_idx()[0] & Int32(1)) == Int32(0)
            else:
                # The launch may fall back to smaller clusters: the cluster size is a run-time
                # value.
                cluster_size = Int32(cute.arch.cluster_size())
                leader = Int32(cute.arch.block_idx_in_cluster()) == Int32(0)
                mc_mask = (Int32(1) << cluster_size) - Int32(1)
            peer = s.peer_ready.data_ptr()
            if tid == 0:
                for slot in cutlass.range_constexpr(self.kv_stages):
                    if cutlass.const_expr(cluster_size is None):
                        cute.arch.mbarrier_init(peer + slot, 1)
                    else:
                        cute.arch.mbarrier_init(peer + slot, cluster_size - Int32(1))
        if warp == self.load_warp:
            cute.nvgpu.cpasync.prefetch_descriptor(q_atom)

        single = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        row_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_group)
        q_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=self.query_stages,
            producer_group=single,
            consumer_group=single,
            tx_count=TILE * TILE,
            barrier_storage=s.q_barriers.data_ptr(),
            defer_sync=True,
        )
        kv_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=self.kv_stages,
            producer_group=single,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
            tx_count=self.packed_kv_slot,
            barrier_storage=s.kv_barriers.data_ptr(),
            defer_sync=True,
        )
        load_q, q_reader0 = q_pipe.make_participants()
        _, q_reader1 = q_pipe.make_participants()
        load_kv, kv_reader0 = kv_pipe.make_participants()
        _, kv_reader1 = kv_pipe.make_participants()
        score0 = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=single,
            consumer_group=row_group,
            barrier_storage=s.score0_barriers.data_ptr(),
            defer_sync=True,
        )
        score1 = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=single,
            consumer_group=row_group,
            barrier_storage=s.score1_barriers.data_ptr(),
            defer_sync=True,
        )
        score0_writer, _ = score0.make_participants()
        score1_writer, _ = score1.make_participants()

        prob0 = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=row_group,
            consumer_group=single,
            barrier_storage=s.p0_barriers.data_ptr(),
            defer_sync=True,
        )
        _, p_reader0 = prob0.make_participants()
        prob1 = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=row_group,
            consumer_group=single,
            barrier_storage=s.p1_barriers.data_ptr(),
            defer_sync=True,
        )
        _, p_reader1 = prob1.make_participants()
        ref0 = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=row_group,
            consumer_group=row_group,
            barrier_storage=s.ref0_barriers.data_ptr(),
            defer_sync=True,
        )
        _, ref_reader0 = ref0.make_participants()
        ref1 = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=row_group,
            consumer_group=row_group,
            barrier_storage=s.ref1_barriers.data_ptr(),
            defer_sync=True,
        )
        _, ref_reader1 = ref1.make_participants()
        out_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=self.query_stages,
            producer_group=single,
            consumer_group=row_group,
            barrier_storage=s.output_barriers.data_ptr(),
            defer_sync=True,
        )
        out_writer0, out_reader = out_pipe.make_participants()
        out_writer1, _ = out_pipe.make_participants()

        # Both softmax groups run one program; these are their ends of the pipelines above.
        stage = warp // self.warps_per_group
        _, read_scores = select_pipeline(stage, score0, score1).make_participants()
        send_prob, _ = select_pipeline(stage, prob0, prob1).make_participants()
        send_ref, _ = select_pipeline(stage, ref0, ref1).make_participants()

        allocator = utils.TmemAllocator(
            s.tmem_base.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.correction_warp,
            arch=self.arch_str,
        )
        pipeline_init_arrive(cluster, is_relaxed=True)
        sq = s.q.get_tensor(q_layout.outer, swizzle=q_layout.inner)
        kv_base = s.kv.data_ptr()
        q_frag, k_frag = None, None
        if cutlass.const_expr(not self.fp16_scores):
            sk = cute.make_tensor(
                cute.recast_ptr(kv_base, k_layout.inner, dtype=cutlass.Float8E4M3FN), k_layout.outer
            )
        qk_thr = qk.get_slice(0)
        pv_thr = pv.get_slice(0)
        if cutlass.const_expr(not self.fp16_scores):
            q_frag = qk_thr.make_fragment_A(sq)
            k_frag = qk_thr.make_fragment_B(sk)
        scheduler = tile_scheduler.create_plp_tile_scheduler(
            params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work = scheduler.initial_work_tile_info()
        pipeline_init_wait(cluster)
        allocator.allocate(cute.arch.get_max_tmem_alloc_cols(self.arch_str))
        allocator.wait_for_alloc()
        tmem = allocator.retrieve_ptr(Float32)
        cute.arch.inline_ptx("griddepcontrol.wait;")
        tile_s = qk_thr.make_fragment_C(qk_thr.partition_shape_C(self.qk_tile[:2])).layout
        tile_o = pv_thr.make_fragment_C(pv_thr.partition_shape_C(self.pv_tile[:2])).layout
        scores1 = None
        if cutlass.const_expr(self.fp16_scores):
            scores0 = cute.make_tensor(tmem, tile_s)
        else:
            scores0 = cute.make_tensor(tmem + self.score_column[0], tile_s)
            scores1 = cute.make_tensor(tmem + self.score_column[1], tile_s)
        output0 = cute.make_tensor(tmem + self.output_column[0], tile_o)
        output1 = cute.make_tensor(tmem + self.output_column[1], tile_o)
        refs = s.references.get_tensor(cute.make_layout((2, TILE, 2), stride=(1, 2, 2 * TILE)))

        if warp >= self.mma_warp_stage0:
            cute.arch.setmaxregister_decrease(self.registers_mma)
        if warp == self.load_warp:
            self.load_tiles(
                q_atom,
                q_tensor,
                sq,
                qk_thr,
                packed_kv,
                kv_base,
                peer,
                leader,
                load_q,
                load_kv,
                scheduler,
                work,
                mc_mask,
            )
        if warp == self.mma_warp_stage0:
            self.issue_mma(
                0,
                self.score_operands(qk, q_frag, k_frag, scores0, s, score1),
                Int32(tmem.toint()),
                Int32(kv_base.toint()),
                q_reader0,
                kv_reader0,
                score0_writer,
                p_reader0,
                out_writer0,
                scheduler,
                work,
            )
        if warp == self.mma_warp_stage1:
            self.issue_mma(
                1,
                self.score_operands(qk, q_frag, k_frag, scores1, s, score0),
                Int32(tmem.toint()),
                Int32(kv_base.toint()),
                q_reader1,
                kv_reader1,
                score1_writer,
                p_reader1,
                out_writer1,
                scheduler,
                work,
            )
        if warp < self.correction_warp:
            cute.arch.setmaxregister_increase(self.registers_softmax)
            self.softmax(
                stage,
                qk_thr,
                pv_thr,
                scores0,
                output0,
                refs,
                q_scale,
                k_extent,
                read_scores,
                send_prob,
                send_ref,
                scheduler,
                work,
            )
        if warp >= self.correction_warp and warp < self.mma_warp_stage0:
            cute.arch.setmaxregister_decrease(self.registers_correction)
            self.store_tiles(
                pv_thr,
                output0,
                output1,
                refs,
                partials,
                output,
                out_tma,
                v_scale,
                v_center,
                s.output_stage.data_ptr(),
                ref_reader0,
                ref_reader1,
                out_reader,
                scheduler,
                work,
            )
            allocator.relinquish_alloc_permit()
            subgroup_sync(self.tmem_free_barrier)
            allocator.free(tmem)

    @cute.jit
    def key_tile_range(self, slot: Int32, all_kv_tiles: Int32):
        first = Int32(0)
        end = all_kv_tiles
        if cutlass.const_expr(self.tail is not None):
            _, _, tail_ctas, splits, _, single_helpers = self.tail
            if slot > 0:
                if cutlass.const_expr(single_helpers < 0):
                    split = (slot - 1) // tail_ctas
                    first = split * all_kv_tiles // splits
                    end = (split + 1) * all_kv_tiles // splits
                else:
                    split = (slot - 1) // tail_ctas
                    output_cluster = ((slot - 1) % tail_ctas) // 2
                    middle = select_ternary(
                        output_cluster < single_helpers,
                        (all_kv_tiles + 1) // 2,
                        (2 * all_kv_tiles + 2) // 3,
                        Int32,
                    )
                    first = select_ternary(split == 0, 0, middle, Int32)
                    end = select_ternary(split == 0, middle, all_kv_tiles, Int32)
        return first, end - first

    @cute.jit
    def multicast_slot(self, dst, src, full_barrier, arrival, phase, lead, mask):
        """One slot of packed K/V for every CTA of the cluster. The leader waits for its
        followers and issues the copy; a follower tells the leader that its slot is free.
        `mask` selects the CTAs of the cluster (None: the two CTAs of a pair)."""
        if lead:
            while not _follower_ready(arrival, phase, self.follower_wait_ns):
                cute.arch.inline_ptx(f"nanosleep.u32 {LOAD_POLL_NS};")
            with cute.arch.elect_one():
                if cutlass.const_expr(mask is None):
                    cute.arch.inline_ptx(
                        "{ .reg .b16 mask; mov.b16 mask, 3; "
                        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
                        "[{$r0}], [{$r1}], {$r2}, [{$r3}], mask; }",
                        read_only_args=[
                            Int32(dst.toint()),
                            Int64(src.toint()),
                            Int32(self.packed_kv_slot),
                            Int32(full_barrier.toint()),
                        ],
                    )
                else:
                    cute.arch.inline_ptx(
                        "{ .reg .b16 mask; cvt.u16.u32 mask, {$r4}; "
                        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
                        "[{$r0}], [{$r1}], {$r2}, [{$r3}], mask; }",
                        read_only_args=[
                            Int32(dst.toint()),
                            Int64(src.toint()),
                            Int32(self.packed_kv_slot),
                            Int32(full_barrier.toint()),
                            mask,
                        ],
                    )
        else:
            with cute.arch.elect_one():
                cute.arch.inline_ptx(
                    "{ .reg .b32 leader; mapa.shared::cluster.u32 leader, {$r0}, 0; "
                    "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [leader]; }",
                    read_only_args=[Int32(arrival.toint())],
                )

    @cute.jit
    def load_slot(self, base, source, handle, peer, leader, mc_mask):
        destination = base + handle.index * self.packed_kv_slot
        if cutlass.const_expr(self.multicast):
            phase = (handle.count // self.kv_stages) & Int32(1)
            self.multicast_slot(
                destination, source, handle.barrier, peer + handle.index, phase, leader, mc_mask
            )
        else:
            cp_async_bulk_1d_global2shared(destination, source, self.packed_kv_slot, handle.barrier)

    @cute.jit
    def load_tiles(
        self,
        q_atom,
        q_tensor,
        s_q,
        qk_thr,
        packed_kv,
        kv_base,
        peer,
        leader,
        load_q,
        load_kv,
        scheduler,
        work,
        mc_mask,
    ):
        query_tiles = cute.flat_divide(q_tensor, (TILE, TILE))
        q_smem, q_global = tma_partition_tiles(
            q_atom, s_q, qk_thr.partition_A(query_tiles), MMA_TILE_MODES
        )
        while work.is_valid_tile:
            query_tile, (split, _), head = work.tile_idx
            first, count = self.key_tile_range(split, self.key_tiles)
            source = (
                packed_kv.iterator
                + (Int64(head[0] // self.query_group) * self.key_tiles + first)
                * self.packed_kv_slot
            )
            # The first K/V tiles of a work tile do not depend on its query buffers, which are
            # released only by the previous tile's last score products: issue them first.
            ahead = cutlass.min(count, Int32(2))
            for i in cutlass.range(0, ahead, unroll=1):
                kv = load_kv.acquire_and_advance()
                self.load_slot(
                    kv_base, source + Int64(i) * self.packed_kv_slot, kv, peer, leader, mc_mask
                )
            q0 = load_q.acquire_and_advance()
            cute.copy(
                q_atom,
                q_global[None, 2 * query_tile, 0, head],
                q_smem[None, q0.index],
                tma_bar_ptr=q0.barrier,
            )
            q1 = load_q.acquire_and_advance()
            cute.copy(
                q_atom,
                q_global[None, 2 * query_tile + 1, 0, head],
                q_smem[None, q1.index],
                tma_bar_ptr=q1.barrier,
            )
            for i in cutlass.range(ahead, count, unroll=1):
                if cutlass.const_expr(self.poll_kv_slots):
                    free_slot = load_kv.try_acquire()
                    while not free_slot:
                        cute.arch.inline_ptx(f"nanosleep.u32 {LOAD_POLL_NS};")
                        free_slot = load_kv.try_acquire()
                    kv = load_kv.acquire_and_advance(free_slot)
                else:
                    kv = load_kv.acquire_and_advance()
                self.load_slot(
                    kv_base, source + Int64(i) * self.packed_kv_slot, kv, peer, leader, mc_mask
                )
            scheduler.advance_to_next_work()
            work = scheduler.get_current_work()

    def score_operands(self, qk, q, k, scores, storage, peer_scores):
        """What the score products of one query stage take, for `issue_mma`."""
        if self.fp16_scores:
            return (
                Int32(storage.q.data_ptr().toint()),
                peer_scores.sync_object_empty.barrier_storage,
            )
        return (qk, q, k, scores)

    def tile_operands(self, operands, query, k_handle):
        """The operands of one score product: those of the stage, with the key tile in the slot
        of `k_handle` and, for FP32 scores, the query tile `query`."""
        if self.fp16_scores:
            q_lo, k_lo0, s_addr, peer_empty = operands
            return (q_lo, k_lo0 + k_handle.index * (self.packed_kv_slot >> 4), s_addr, peer_empty)
        qk, _, k, scores = operands
        return (qk, query, k[None, None, None, k_handle.index], scores)

    @cute.jit
    def issue_qk(self, operands, score_writer, stage: cutlass.Constexpr[int]):
        handle = score_writer.acquire_and_advance()
        if cutlass.const_expr(self.fp16_scores):
            q_lo, k_lo, s_addr, peer_empty = operands
            # The two stages alternate over one score region. The peer releases
            # its generation after every warp has drained the FP16 scores.
            phase = (handle.count & Int32(1)) ^ Int32(1 - stage)
            cute.arch.mbarrier_wait(peer_empty, phase)
            _tmem_acquire()
            _issue_qk_blocks(s_addr, q_lo, k_lo)
        else:
            # Each query stage has independent score columns and waits only for its own consumer.
            qk, q, k, scores = operands
            _tmem_acquire()
            mma = cutlass.new_from_mlir_values(qk, cutlass.extract_mlir_values(qk))
            for block in cutlass.range_constexpr(4):
                mma.set(tcgen05.Field.ACCUMULATE, block != 0)
                cute.gemm(mma, scores, q[None, None, block], k[None, None, block], scores)
        handle.commit()
        return score_writer

    @cute.jit
    def issue_pv(self, p_addr, o_addr, v_addr, p_reader, overwrite_result, phases=None):
        """Issue the P.V product of one key tile.

        With `overwrite_result`, the product replaces the output in tensor memory. Without it,
        the product adds to that output.
        """
        p = p_reader.wait_and_advance()
        _tmem_acquire()
        # The extra eight columns include the denominator generated by the same FP8 MMA.
        # FP32 output, E5M2 probabilities, E4M3 values, VALUE_ROWS output columns, TILE rows.
        idesc = (1 << 4) | (1 << 7) | ((VALUE_ROWS >> 3) << 17) | ((TILE >> 4) << 24)
        # One block of V is VALUE_ROWS rows of KEY_BLOCK keys, K-major with 32-byte swizzle.
        block_layout = tcgen05.tile_to_mma_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW32, cutlass.Float8E4M3FN),
            ((VALUE_ROWS, KEY_BLOCK), 1, 1),
        )
        v_start = cute.make_ptr(
            cutlass.Float8E4M3FN, v_addr, cute.AddressSpace.smem, assumed_align=16
        )
        first_block = cute.make_tensor(
            cute.recast_ptr(v_start, block_layout.inner, dtype=cutlass.Float8E4M3FN),
            block_layout.outer,
        )[(None, 0, 0)]
        v_desc = tcgen05.smem_descriptor_to_int(
            tcgen05.make_umma_smem_desc(first_block.iterator, first_block.layout, "k")
        )
        # The low bits of a descriptor hold the start address in units of 16 bytes.
        block_step = VALUE_ROWS * KEY_BLOCK // 16
        with cute.arch.elect_one():
            for block in cutlass.range_constexpr(self.key_tile // KEY_BLOCK):
                issue = True
                if cutlass.const_expr(phases is not None and block >= self.last_pv_phases):
                    issue = block < phases
                if issue:
                    acc = select_ternary(overwrite_result, 0, 1, Int32) if block == 0 else Int32(1)
                    tcgen05_mma_f8f6f4(
                        o_addr, p_addr + 8 * block, v_desc + block_step * block, idesc, acc
                    )
        p.release()
        return p_reader

    @cute.jit
    def issue_mma(
        self,
        stage: cutlass.Constexpr[int],
        operands,
        tmem,
        kv_base,
        q_reader,
        kv_reader,
        score_writer,
        p_reader,
        out_writer,
        scheduler,
        work,
    ):
        """Issue the Q.K and P.V products of one query stage. One MMA warp runs this for each stage.

        For each query tile, the warp goes through the key tiles of the tile in order:

        1. Issue Q.K for key tiles 0 and 1.
        2. For each later key tile i: issue P.V for key tile i - 2, then Q.K for key tile i.
        3. Issue P.V for the last two key tiles.

        The softmax warps of the stage change the scores of a key tile into probabilities between
        its Q.K and its P.V. Thus Q.K stays two key tiles ahead of P.V.

        The warp releases the query buffer after the last Q.K and each K/V slot after its P.V.
        The output slot of the stage is ready after the last P.V.
        """
        if cutlass.const_expr(self.fp16_scores):
            q_base, peer_empty = operands
            # Descriptor low words: the query buffer of this stage is fixed; key slots step by a
            # slot.
            q_lo = _smem_desc_lo(q_base + stage * (TILE * TILE))
            k_lo0 = _smem_desc_lo(kv_base)
            operands = (q_lo, k_lo0, tmem, peer_empty)
        p_addr = tmem + self.probability_column[stage]
        o_addr = tmem + self.output_column[stage]
        v_base = kv_base + self.packed_v_offset
        if cutlass.const_expr(stage == 1):
            out_writer.advance()
        while work.is_valid_tile:
            first, count = self.key_tile_range(work.tile_idx[1][0], self.key_tiles)
            has_next = select_ternary(count > 1, 1, 0, Int32)
            if cutlass.const_expr(stage == 0):
                q_handle = q_reader.wait_and_advance()
                q_reader.advance()
            else:
                q_reader.advance()
                q_handle = q_reader.wait_and_advance()
            query = None
            if cutlass.const_expr(not self.fp16_scores):
                query = operands[1][None, None, None, q_handle.index]
            k_handle = kv_reader.wait_and_advance()
            score_writer = self.issue_qk(
                self.tile_operands(operands, query, k_handle), score_writer, stage
            )
            previous = k_handle
            for _ in cutlass.range(0, has_next, unroll=1):
                k_handle = kv_reader.wait_and_advance()
                score_writer = self.issue_qk(
                    self.tile_operands(operands, query, k_handle), score_writer, stage
                )
            ready = out_writer.acquire_and_advance()
            out_writer.advance()

            for i in cutlass.range(1, count - 1, unroll=1):
                # Score two tiles ahead while the softmax warpgroup publishes the
                # probabilities of the tiles between. Both MMA warps release every K/V slot.
                consumed = previous
                previous = k_handle
                p_reader = self.issue_pv(
                    p_addr,
                    o_addr,
                    v_base + consumed.index * self.packed_kv_slot,
                    p_reader,
                    # The first P.V of a query tile replaces the output of the tile before.
                    overwrite_result=i == 1,
                )
                consumed.release()
                k_handle = kv_reader.wait_and_advance()
                score_writer = self.issue_qk(
                    self.tile_operands(operands, query, k_handle), score_writer, stage
                )
            q_handle.release()
            for _ in cutlass.range(0, has_next, unroll=1):
                p_reader = self.issue_pv(
                    p_addr,
                    o_addr,
                    v_base + previous.index * self.packed_kv_slot,
                    p_reader,
                    overwrite_result=count == 2,
                )
                previous.release()
            phases = None
            if cutlass.const_expr(self.last_pv_phases < self.key_tile // KEY_BLOCK):
                phases = select_ternary(
                    first + count == self.key_tiles,
                    self.last_pv_phases,
                    self.key_tile // KEY_BLOCK,
                    Int32,
                )
            p_reader = self.issue_pv(
                p_addr,
                o_addr,
                v_base + k_handle.index * self.packed_kv_slot,
                p_reader,
                overwrite_result=count == 1,
                phases=phases,
            )
            ready.commit()
            k_handle.release()
            scheduler.advance_to_next_work()
            work = scheduler.get_current_work()

    @cute.jit
    def softmax(
        self,
        stage,
        qk_thr,
        pv_thr,
        scores,
        output0,
        refs,
        q_scale,
        k_extent,
        score_reader,
        prob_writer,
        ref_writer,
        scheduler,
        work,
    ):
        """Change the scores of one query stage into probabilities. One warp group runs this for
        each stage, one thread for each query row.

        For each key tile of a query tile, the group reads the Q.K scores from tensor memory and
        writes the probabilities to tensor memory as FP8 values for the P.V product. The
        probabilities of a row are relative to the largest score of the row.

        The function does not calculate the denominator. The P.V product makes it in the extra
        value rows, and the store warps divide the output by it.
        """
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % TILE
        score_coords = qk_thr.partition_C(cute.make_identity_tensor((TILE, self.key_tile)))
        if cutlass.const_expr(not self.fp16_scores):
            stage_scores = cute.make_tensor(scores.iterator + stage * self.key_tile, scores.layout)
            load_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32
            )
            load = tcgen05.make_tmem_copy(load_atom, stage_scores)
            load_thr = load.get_slice(lane)
            score_src = load_thr.partition_S(stage_scores)
            score_shape = load_thr.partition_D(score_coords).shape
            score_source = (load, score_src, score_shape)
        p_columns = cute.make_layout((TILE, self.key_tile // 4))
        probability = cute.make_tensor(
            scores.iterator + self.probability_column[0] + stage * (self.key_tile // 4),
            cute.composition(scores.layout, p_columns),
        )
        p_coords = cute.make_tensor(
            score_coords.iterator, cute.composition(score_coords.layout, p_columns)
        )
        store = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(8)), Float32),
            probability,
        )
        store_thr = store.get_slice(lane)
        p_dst = store_thr.partition_D(probability)
        p_partition = store_thr.partition_S(p_coords)
        p_shape = p_partition.shape
        query_in_tile = p_partition[0][0]

        output = cute.make_tensor(
            output0.iterator + stage * (self.output_column[1] - self.output_column[0]),
            output0.layout,
        )
        sums = cute.make_tensor(output.iterator + TILE, output.layout)
        carry_copies = (
            self.o_chunk_copies(pv_thr, output, 64),
            self.o_chunk_copies(pv_thr, sums, 2),
        )
        full_last_keys = self.keys - (self.key_tiles - 1) * self.key_tile
        if cutlass.const_expr(self.fp16_scores):
            # TMEM address of this warp's 32 lanes of the stage's score columns.
            score_source = Int32(scores.iterator.toint()) + ((lane // 32) * 32 << 16)
        while work.is_valid_tile:
            tile, (split, _), head = work.tile_idx
            first, count = self.key_tile_range(split, self.key_tiles)
            last_keys = select_ternary(
                first + count == self.key_tiles, full_last_keys, self.key_tile, Int32
            )
            row = (2 * tile + stage) * TILE + query_in_tile
            if cutlass.const_expr(not self.full_queries):
                row = cutlass.min(row, self.queries - 1)
            # Key scale: extent / (key gain * key share of the normalization of the rotation).
            scale_k = cute.arch.fmax(
                k_extent[head[0] // self.query_group], Float32(1e-30)
            ) * Float32(1.0 / (self.key_gain * self.key_norm))
            # The scores stay integers. One factor for each row changes a score into the base-2
            # exponent of its probability (octaves), a second one into steps of the FP8 code.
            steps = abs(q_scale[row, head] * scale_k)
            to_octaves = steps * Float32(1.0 / SCORE_STEPS)
            to_code = to_octaves * Float32(PROBABILITY_CODES_PER_OCTAVE)
            # The largest exponent that a score of this row can have.
            scaled_bound = to_octaves * Float32(TILE * self.q_max * self.k_max)
            pipelines = (score_reader, prob_writer)
            copies = (score_source, store, p_dst, p_shape, carry_copies)
            anchor = -Float32.inf
            reference_scale = Float32(1.0 / PROBABILITY_CODES_PER_OCTAVE)
            # Absolute mode: the exponents of all rows of the warp are small. The anchor is in
            # code steps and goes into the offset of the code. Relative mode: the anchor is in
            # score units and is subtracted from the scores in FP32 before the scale, which keeps
            # the precision of large scores. The warp votes, thus its threads take one branch.
            if cute.arch.vote_ballot_sync(
                scaled_bound <= Float32(self.absolute_mode_octaves)
            ) == cutlass.Uint32(0xFFFFFFFF):
                anchor, pipelines = self.softmax_loop(
                    count, last_keys, to_octaves, to_code, pipelines, copies, False
                )
                reference_scale = Float32(1.0 / PROBABILITY_CODES_PER_OCTAVE)
            else:
                anchor, pipelines = self.softmax_loop(
                    count, last_keys, to_octaves, to_code, pipelines, copies, True
                )
                reference_scale = to_octaves
            score_reader, prob_writer = pipelines
            if cutlass.const_expr(self.tail is not None):
                if split > 0:
                    # The row is split between CTAs. Publish the anchor and its unit for the
                    # merge of the parts.
                    ref_handle = ref_writer.acquire_and_advance()
                    refs[0, query_in_tile, stage] = anchor
                    refs[1, query_in_tile, stage] = reference_scale
                    ref_handle.commit()
            scheduler.advance_to_next_work()
            work = scheduler.get_current_work()

    @cute.jit
    def softmax_loop(
        self,
        count,
        last_keys,
        to_octaves,
        to_code,
        pipelines,
        copies,
        relative: cutlass.Constexpr[bool],
    ):
        """Change the scores of the key tiles of one query tile into probabilities, one key tile
        after the other. Return the anchor of each row and the pipelines.
        """
        # The FP16 code arithmetic takes its scale in FP16.
        scale2, scale = None, None
        if cutlass.const_expr(self.fp16_scores):
            scale2, scale = Int32(0), Float32(0)
            if cutlass.const_expr(not relative):
                scale2 = cvt_f32_to_f16x2(to_code, "rn")
                scale = cvt_f16x2_low_to_f32(scale2)
        anchor, peak = -Float32.inf, -Float32.inf
        peek = pipelines[0].try_wait()
        if count > 1:
            anchor, peak, peek, pipelines = self.softmax_tile(
                Int32(0),
                last_keys,
                to_octaves,
                to_code,
                scale2,
                scale,
                anchor,
                peak,
                peek,
                pipelines,
                copies,
                0,
                relative,
            )
            for tile in cutlass.range(1, count - 1, unroll=1):
                anchor, peak, peek, pipelines = self.softmax_tile(
                    tile,
                    last_keys,
                    to_octaves,
                    to_code,
                    scale2,
                    scale,
                    anchor,
                    peak,
                    peek,
                    pipelines,
                    copies,
                    1,
                    relative,
                )
        anchor, peak, peek, pipelines = self.softmax_tile(
            count - 1,
            last_keys,
            to_octaves,
            to_code,
            scale2,
            scale,
            anchor,
            peak,
            peek,
            pipelines,
            copies,
            2,
            relative,
        )
        return anchor, pipelines

    @cute.jit
    def softmax_tile(
        self,
        tile,
        last_keys,
        to_octaves,
        to_code,
        scale2,
        scale,
        anchor,
        peak,
        peek,
        pipelines,
        copies,
        phase: cutlass.Constexpr[int],
        relative: cutlass.Constexpr[bool],
    ):
        """Change the scores of one key tile into probabilities.

        `phase` is 0 for the first key tile of a query tile, 1 for a middle one and 2 for the
        last one. The anchor of a row is the reference that its probabilities are relative to.
        """
        score_reader, prob_writer = pipelines
        score_source, store, p_dst, p_shape, carry_copies = copies
        handle = score_reader.wait_and_advance(peek)
        _tmem_acquire()
        if cutlass.const_expr(self.fp16_scores):
            pairs = cute.make_rmem_tensor(self.key_tile // 2, Int32)
            loaded = _load_scores_f16(score_source)
            for i in cutlass.range_constexpr(self.key_tile // 2):
                pairs[i] = loaded[i]
        else:
            load, score_src, score_shape = score_source
            rscore = cute.make_rmem_tensor(score_shape, Float32)
            cute.copy(load, score_src, rscore)
            cute.arch.fence_view_async_tmem_load()
        _tmem_release()
        handle.release()

        # In the last key tile, the positions after the last key get the lowest score.
        if cutlass.const_expr(self.fp16_scores):
            if cutlass.const_expr(phase == 2):
                for i in cutlass.range_constexpr(self.key_tile // 2):
                    pairs[i] = _mask_pair(pairs[i], 2 * i, last_keys)
            rscore = cute.make_rmem_tensor(self.key_tile, Float32)
            if cutlass.const_expr(relative):
                for i in cutlass.range_constexpr(self.key_tile // 2):
                    rscore[2 * i], rscore[2 * i + 1] = _unpack_f16x2(pairs[i])
                tile_max = thread_fmax([rscore[i] for i in range(self.key_tile)])
            else:
                tile_max = thread_fmax_f16([pairs[i] for i in range(self.key_tile // 2)])
        else:
            if cutlass.const_expr(phase == 2):
                if last_keys < self.key_tile:
                    for i in cutlass.range_constexpr(self.key_tile):
                        rscore[i] = select_ternary(
                            i < last_keys, rscore[i], Float32(-3.402823466e38), Float32
                        )
            tile_max = thread_fmax([rscore[i] for i in range(self.key_tile)])
        # The anchor follows the largest score of the row, with headroom. It moves only when a
        # row of the warp goes above its headroom. The warp votes, thus its threads take one
        # branch.
        peak = cute.arch.fmax(peak, tile_max)
        previous_anchor = anchor
        refresh = True
        if cutlass.const_expr(relative):
            raw_delta = peak - anchor
            changed = True
            if cutlass.const_expr(phase == 0):
                anchor = tile_max
            else:
                changed = raw_delta > Float32(ROW_HEADROOM_OCTAVES) / to_octaves
                refresh = cute.arch.vote_ballot_sync(changed) != 0
                if refresh:
                    changed = peak > anchor
                    anchor = select_ternary(changed, peak, anchor, Float32)
            shift = (Float32(0.0) - anchor, Float32(0.0) - anchor)
            intercept = Float32(
                (LOG2_P8_SCALE_SPLIT + PROBABILITY_EXPONENT_BIAS - ROW_HEADROOM_OCTAVES)
                * PROBABILITY_CODES_PER_OCTAVE
            )
        else:
            code_scale = to_code
            if cutlass.const_expr(self.fp16_scores):
                # The codes are formed in FP16: use the FP16 scale, and an anchor whose code
                # offset (rounded down, so codes never exceed 123) is exact in FP16.
                code_scale = scale
            max_code, proposed = cute.arch.fma_packed_f32x2(
                (tile_max, peak),
                (code_scale, code_scale),
                (Float32(0.0), Float32(ROW_HEADROOM_OCTAVES * PROBABILITY_CODES_PER_OCTAVE)),
            )
            if cutlass.const_expr(phase == 0):
                anchor = proposed
            else:
                refresh = cute.arch.vote_ballot_sync(max_code > anchor) != 0
                if refresh:
                    anchor = cute.arch.fmax(anchor, proposed)
            if cutlass.const_expr(self.fp16_scores):
                offset2 = cvt_f32_to_f16x2(Float32(CODE_OFFSET + CODE_TOP) - anchor, "rm")
                anchor = Float32(CODE_OFFSET + CODE_TOP) - cvt_f16x2_low_to_f32(offset2)
            else:
                intercept = Float32(CODE_TOP) - anchor

        # The byte of an FP8 value is almost linear in the logarithm of the value. Thus the
        # probability byte is a linear function of the score, and no exponential is necessary.
        # The P.V product decodes the byte.
        probabilities = cute.make_rmem_tensor(p_shape, Float32)
        words = cute.recast_tensor(probabilities, dtype=Int32)
        if cutlass.const_expr(relative or not self.fp16_scores):
            for i in range(0, self.key_tile, 4):
                low = (rscore[i], rscore[i + 1])
                high = (rscore[i + 2], rscore[i + 3])
                if cutlass.const_expr(relative):
                    low = cute.arch.add_packed_f32x2(low, shift)
                    high = cute.arch.add_packed_f32x2(high, shift)
                low = cute.arch.fma_packed_f32x2(low, (to_code, to_code), (intercept, intercept))
                high = cute.arch.fma_packed_f32x2(high, (to_code, to_code), (intercept, intercept))
                words[i // 4] = _pack_float8_codes(low, high)
        else:
            for i in cutlass.range_constexpr(self.key_tile // 4):
                words[i] = _codes_f16(pairs[2 * i], pairs[2 * i + 1], scale2, offset2)
        p_handle = prob_writer.acquire_and_advance()
        _tmem_acquire()
        cute.copy(store, probabilities, p_dst)
        if cutlass.const_expr(phase != 0):
            # The anchor moved. Multiply the partial output and the partial denominator in tensor
            # memory by 2^(old anchor - new anchor) to put them on the new anchor.
            if (cutlass.const_expr(phase == 1) or tile != 0) and refresh:
                if cutlass.const_expr(relative):
                    rescale = select_ternary(
                        changed, -raw_delta * to_octaves, Float32(0.0), Float32
                    )
                else:
                    rescale = (previous_anchor - anchor) * Float32(
                        1.0 / PROBABILITY_CODES_PER_OCTAVE
                    )
                self.rescale_local_pv(carry_copies, cute.math.exp2(rescale, fastmath=True))
        cute.arch.fence_view_async_tmem_store()
        _tmem_release()
        p_handle.commit()
        if cutlass.const_expr(phase != 2):
            peek = score_reader.try_wait()
        return anchor, peak, peek, (score_reader, prob_writer)

    def o_chunk_copies(self, thr_mma, tOtO, chunk):
        """This thread's tensor-memory load and store of `chunk` accumulator columns."""
        cO = cute.make_identity_tensor(self.pv_tile[:2])
        tOcO = thr_mma.partition_C(cO)
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(chunk)), self.acc_dtype
        )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(chunk)), self.acc_dtype
        )
        chunk_layout = cute.make_layout((TILE, chunk))
        tOtO_i = cute.make_tensor(tOtO.iterator, cute.composition(tOtO.layout, chunk_layout))
        tOcO_i = cute.make_tensor(tOcO.iterator, cute.composition(tOcO.layout, chunk_layout))
        tiled_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tOtO_i)
        tiled_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tOtO_i)
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % TILE
        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        thr_tmem_store = tiled_tmem_store.get_slice(thread_idx)
        return (
            tiled_tmem_load,
            tiled_tmem_store,
            thr_tmem_load.partition_S(tOtO_i),
            thr_tmem_store.partition_D(tOtO_i),
            thr_tmem_load.partition_D(tOcO_i).shape,
        )

    def rescale_local_pv(self, copies, carry):
        (
            (load, store, load_base, store_base, shape),
            (load_sums, store_sums, sum_src, sum_dst, sum_shape),
        ) = copies
        lower = cute.make_rmem_tensor(shape, self.acc_dtype)
        upper = cute.make_rmem_tensor(shape, self.acc_dtype)
        sums = cute.make_rmem_tensor(sum_shape, self.acc_dtype)
        cute.copy(load, load_base, lower)
        cute.copy(load, cute.make_tensor(load_base.iterator + 64, load_base.layout), upper)
        cute.copy(load_sums, sum_src, sums)
        cute.arch.fence_view_async_tmem_load()
        for fragment in (lower, upper):
            for index in range(0, 64, 2):
                fragment[index], fragment[index + 1] = cute.arch.mul_packed_f32x2(
                    (fragment[index], fragment[index + 1]), (carry, carry)
                )
        sums[0], sums[1] = cute.arch.mul_packed_f32x2((sums[0], sums[1]), (carry, carry))
        cute.copy(store, lower, store_base)
        cute.copy(store, upper, cute.make_tensor(store_base.iterator + 64, store_base.layout))
        cute.copy(store_sums, sums, sum_dst)

    @cute.jit
    def store_tiles(
        self,
        pv_thr,
        output0,
        output1,
        refs,
        partials,
        output,
        out_tma,
        v_scale,
        v_center,
        output_smem,
        ref0,
        ref1,
        pv_ready,
        scheduler,
        work,
    ):
        tid, _, _ = cute.arch.thread_idx()
        local_thread = tid % TILE
        warp = local_thread // THREADS_PER_WARP
        staged = output_smem + warp * (OUTPUT_BOX[0] * OUTPUT_BOX[1])
        coords = pv_thr.partition_C(cute.make_identity_tensor((TILE, TILE)))
        coords = cute.make_tensor(
            coords.iterator, cute.composition(coords.layout, cute.make_layout((TILE, 16)))
        )
        copy = self.o_chunk_copies(pv_thr, output0, 16)[0]
        lane = copy.get_slice(local_thread).partition_D(coords)[0][0]
        while work.is_valid_tile:
            qtile, (split, _), head = work.tile_idx
            row = qtile * (2 * TILE) + lane
            row_b = row + TILE
            valid_a = row < self.queries
            valid_b = row_b < self.queries
            row_a_safe = cutlass.min(row, self.queries - 1)
            row_b_safe = cutlass.min(row_b, self.queries - 1)
            clamp_a = row - row_a_safe
            clamp_b = row_b - row_b_safe
            center = None
            if cutlass.const_expr(v_center is not None):
                value_head = (head[0] // self.query_group) * TILE
            scales = Float32(v_scale[head[0] // self.query_group])
            if cutlass.const_expr(v_center is not None):
                center = cute.make_tensor(v_center.iterator + value_head, cute.make_layout(TILE))
            reference_a = refs[None, lane, 0]
            reference_b = refs[None, lane, 1]
            if cutlass.const_expr(self.tail is not None):
                if split > 0:
                    # Split slots contain two 128-row stages with FP32 reference records.
                    partial_index = split - 1
                    partial_base = (partial_index * (2 * TILE) + lane) * PARTIAL_ROW_PITCH
                    first = partials.iterator + cute.assume(partial_base, divby=8)
                    second = first + TILE * PARTIAL_ROW_PITCH
                    ref0, pv_ready = self.store_stage(
                        pv_thr,
                        output0,
                        reference_a,
                        ref0,
                        pv_ready,
                        first,
                        valid_a,
                        staged,
                        PARTIAL_ROW_PITCH,
                        Int32(0),
                        scales,
                        center,
                        True,
                        None,
                    )
                    ref1, pv_ready = self.store_stage(
                        pv_thr,
                        output1,
                        reference_b,
                        ref1,
                        pv_ready,
                        second,
                        valid_b,
                        staged,
                        PARTIAL_ROW_PITCH,
                        Int32(0),
                        scales,
                        center,
                        True,
                        None,
                    )
                else:
                    pv_ready = self.store_regular(
                        pv_thr,
                        output0,
                        output1,
                        pv_ready,
                        output,
                        out_tma,
                        head,
                        (row, row_b),
                        (row_a_safe, row_b_safe),
                        (valid_a, valid_b),
                        (clamp_a, clamp_b),
                        scales,
                        center,
                        lane,
                        staged,
                    )
            else:
                pv_ready = self.store_regular(
                    pv_thr,
                    output0,
                    output1,
                    pv_ready,
                    output,
                    out_tma,
                    head,
                    (row, row_b),
                    (row_a_safe, row_b_safe),
                    (valid_a, valid_b),
                    (clamp_a, clamp_b),
                    scales,
                    center,
                    lane,
                    staged,
                )
            scheduler.advance_to_next_work()
            work = scheduler.get_current_work()
        if cutlass.const_expr(self.tma_store):
            if cute.arch.lane_idx() == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=False)

    @cute.jit
    def store_regular(
        self,
        pv_thr,
        output0,
        output1,
        pv_ready,
        output,
        out_tma,
        head,
        rows,
        safe_rows,
        valid,
        clamp,
        scales,
        center,
        lane,
        staged,
    ):
        tma_a, tma_b = None, None
        if cutlass.const_expr(self.tma_store):
            tma_a = (out_tma, (rows[0] - (lane % 32), head))
            tma_b = (out_tma, (rows[1] - (lane % 32), head))
        # This address stays 64-bit even when the sequence size exceeds a 32-bit byte offset.
        offset_a = (Int64(safe_rows[0]) * self.heads + head[0]) * TILE
        offset_b = (Int64(safe_rows[1]) * self.heads + head[0]) * TILE
        out_a = output.iterator + cute.assume(offset_a, divby=TILE)
        out_b = output.iterator + cute.assume(offset_b, divby=TILE)
        _, pv_ready = self.store_stage(
            pv_thr,
            output0,
            None,
            None,
            pv_ready,
            out_a,
            valid[0],
            staged,
            self.heads * TILE,
            clamp[0],
            scales,
            center,
            False,
            tma_a,
        )
        _, pv_ready = self.store_stage(
            pv_thr,
            output1,
            None,
            None,
            pv_ready,
            out_b,
            valid[1],
            staged,
            self.heads * TILE,
            clamp[1],
            scales,
            center,
            False,
            tma_b,
        )
        return pv_ready

    @cute.jit
    def store_stage(
        self,
        pv_thr,
        accum,
        reference,
        ref_reader,
        pv_ready,
        output,
        valid,
        staged,
        row_stride,
        row_clamp,
        scales,
        center,
        partial: cutlass.Constexpr[bool],
        tma_info,
    ):
        row_anchor, anchor_scale = Float32(0.0), Float32(0.0)
        if cutlass.const_expr(partial):
            ref_handle = ref_reader.wait_and_advance()
            row_anchor, anchor_scale = reference[0], reference[1]
            ref_handle.release()
        if cutlass.const_expr(self.output_poll_ns is None):
            # A blocking wait suspends the warp in hardware instead of polling for the whole
            # work tile.
            consumed = pv_ready.wait_and_advance()
        else:
            ready = pv_ready.try_wait()
            while not ready:
                cute.arch.inline_ptx(f"nanosleep.u32 {self.output_poll_ns};")
                ready = pv_ready.try_wait()
            consumed = pv_ready.wait_and_advance(ready)
        _tmem_acquire()
        sums = cute.make_tensor(accum.iterator + TILE, accum.layout)
        sum_load, _, sum_src, _, sum_shape = self.o_chunk_copies(pv_thr, sums, 2)
        norms = cute.make_rmem_tensor(sum_shape, Float32)
        cute.copy(sum_load, sum_src, norms)
        denominator = norms[0] + norms[1]
        normalizer = Float32(0.0)
        if cutlass.const_expr(partial):
            if valid:
                stats = cute.make_rmem_tensor(4, Float32)
                stats[0], stats[1], stats[2], stats[3] = (
                    denominator,
                    row_anchor,
                    anchor_scale,
                    Float32(0.0),
                )
                make_aligned_tensor(output + TILE, Float32, cute.AddressSpace.gmem, 4).store(
                    stats.load()
                )
        else:
            normalizer = scales / denominator

        load, _, value_src, _, shape = self.o_chunk_copies(pv_thr, accum, 16)
        lane = cute.arch.lane_idx()
        valid_rows = cutlass.Uint32(0xFFFFFFFF)
        if cutlass.const_expr(not self.full_queries):
            valid_rows = cute.arch.vote_ballot_sync(valid)
        for chunk in cutlass.range_constexpr(TILE // 16):
            values = cute.make_rmem_tensor(shape, Float32)
            cute.copy(
                load,
                cute.make_tensor(value_src.iterator + 16 * chunk, value_src.layout),
                values,
            )
            if cutlass.const_expr(not partial):
                for j in cutlass.range_constexpr(0, 16, 2):
                    if cutlass.const_expr(center is None):
                        values[j], values[j + 1] = cute.arch.mul_packed_f32x2(
                            (values[j], values[j + 1]), (normalizer, normalizer)
                        )
                    else:
                        # The values are packed without a center, so the kernel adds zero.
                        values[j], values[j + 1] = cute.arch.fma_packed_f32x2(
                            (values[j], values[j + 1]),
                            (normalizer, normalizer),
                            (Float32(0.0), Float32(0.0)),
                        )
            rounded = cute.make_rmem_tensor(16, cutlass.BFloat16)
            rounded.store(values.load().to(cutlass.BFloat16))
            if cutlass.const_expr(chunk == (TILE // 16) - 1):
                cute.arch.fence_view_async_tmem_load()
                _tmem_release()
                consumed.release()
            for half in cutlass.range_constexpr(2):
                segment = 2 * (chunk % 4) + half
                sector = lane * 8 + (segment ^ (lane & 7))
                make_aligned_tensor(
                    staged + 8 * sector, cutlass.BFloat16, cute.AddressSpace.smem, 8
                ).store(cute.make_tensor(rounded.iterator + 8 * half, cute.make_layout(8)).load())

            if cutlass.const_expr(chunk % 4 == 3):
                if cutlass.const_expr(tma_info is not None and not partial):
                    self.store_output_half(staged, tma_info, chunk // 4)
                else:
                    cute.arch.sync_warp()
                    segment = lane & 7
                    first_row = lane >> 3
                    start = (
                        output
                        + (row_clamp + first_row - lane) * row_stride
                        + (chunk // 4) * OUTPUT_BOX[1]
                        + 8 * segment
                    )
                    for i in cutlass.range_constexpr(8):
                        row = first_row + 4 * i
                        offset = row * OUTPUT_BOX[1] + 8 * (segment ^ (row & 7))
                        data = make_aligned_tensor(
                            staged + offset, cutlass.BFloat16, cute.AddressSpace.smem, 8
                        ).load()
                        if ((valid_rows >> row) & cutlass.Uint32(1)) != 0:
                            make_aligned_tensor(
                                start + 4 * i * row_stride,
                                cutlass.BFloat16,
                                cute.AddressSpace.gmem,
                                8,
                            ).store(data)
                    cute.arch.sync_warp()
        return ref_reader, pv_ready

    @cute.jit
    def store_output_half(self, stage_rows, tma_info, half: int):
        # The asynchronous copy engine may read every lane's generic SMEM writes.
        cute.arch.fence_view_async_shared()
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            (o_tensor, atom, layout), (warp_row, warp_head) = tma_info
            pointer = cute.make_ptr(
                cutlass.BFloat16, stage_rows.toint(), cute.AddressSpace.smem, assumed_align=1024
            )
            source = cute.make_tensor(pointer, layout)
            target_rows = o_tensor[None, None, warp_head]
            target = cute.local_tile(target_rows, OUTPUT_BOX, (warp_row // OUTPUT_BOX[0], half))
            source_part, target_part = tma_partition_tiles(atom, source, target, BOX_MODES)
            cute.copy(atom, source_part, target_part)
            cute.arch.cp_async_bulk_commit_group()
            # The next half reuses the same 4 KiB warp buffer.
            cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.sync_warp()


class BlackwellRotatedFp8Attention(_BlackwellRotatedAttention):
    """E4M3 queries and keys, 96-key tiles, FP32 scores from the CuTe MMA."""

    q_max = E4M3_MAX
    k_max = E4M3_MAX
    # A 16-channel rotation: q.k = (Hq).(Hk) / 16.
    rotation = 16
    fp16_scores = False

    key_gain = 28.0
    q_norm = 4.0
    absolute_mode_octaves = 262144.0

    cluster_ctas = 2
    fallback_cluster_ctas = None
    tail_limits = TailLimits(cluster_ctas=2, min_keys=4, max_splits=32, helpers=True)
    poll_kv_slots = True
    output_poll_ns = 64
    follower_wait_ns = None

    @cute.kernel
    def attention(self, operands):
        self.attend(*operands)


class BlackwellRotatedFp6Attention(_BlackwellRotatedAttention):
    """E2M3 queries and keys, 160-key tiles, FP16 scores from an MMA issued in PTX. Clusters of
    four CTAs share the K/V tiles, and the launch may fall back to pairs."""

    q_format = FP6_Q_FORMAT
    k_format = FP6_K_FORMAT
    q_max = FP6_MAX[FP6_Q_FORMAT]
    k_max = FP6_MAX[FP6_K_FORMAT]
    # A 128-channel rotation: q.k = (Hq).(Hk) / 128.
    rotation = TILE
    fp16_scores = True

    key_gain = FP6_MAX[FP6_K_FORMAT]
    q_norm = 8.0
    absolute_mode_octaves = 8192.0

    cluster_ctas = 4
    fallback_cluster_ctas = 2
    tail_limits = TailLimits(cluster_ctas=4, min_keys=4, max_splits=32, helpers=False)
    poll_kv_slots = False
    output_poll_ns = None
    follower_wait_ns = 10000000

    @cute.kernel
    def attention(self, operands):
        self.attend(*operands)


BlackwellRotatedFp8Attention.attention.set_name_prefix(
    BlackwellRotatedFp8Attention.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
BlackwellRotatedFp6Attention.attention.set_name_prefix(
    BlackwellRotatedFp6Attention.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
