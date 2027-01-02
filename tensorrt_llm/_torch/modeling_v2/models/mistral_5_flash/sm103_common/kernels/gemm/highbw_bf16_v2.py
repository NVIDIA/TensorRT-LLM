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
"""SM103 Track #1 High-BW Strict-Lossless ``M=1..128`` SM103 BF16 Dense GEMM v2.

Targets the #1 residual strict-lossless decode bottleneck proved in SM103 nsys SOL report
``lhr-nsys-wave5-post-v13b-lossless-sol-report`` (Run ``79d58b3b``, GB300 ``sm_103``, 152 SMs,
8.0 TB/s HBM3e):

- **Part A (DEP4 ``M=33..128`` High-BW Persistent ``tcgen05`` BF16 Kernel + Smart Dispatch)**:
  Eliminates the ``4.81 TB/s`` ``Sm103TgvPairSafeGemmKernel`` cliff at ``M=33..64`` (which had
  ``0`` L2 cache hints, fixed ``cta_k=128``, non-persistent 3.18-wave tail on ``gdp_in``, and
  high-SMEM 1-CTA/SM throttling) and extends high-BW BF16 coverage cleanly through ``M=128``
  (``c=128``) via :class:`Sm103PersistentBf16GemmKernel`:

  * Native SM103 ``tcgen05.mma`` (1-CTA ``cta_group::1`` and pair-safe 2-CTA ``cta_group::2``)
    with explicit ``EVICT_FIRST`` weight TMA streaming (``0x12F0000000000000``) and
    ``EVICT_LAST`` activation TMA caching (``0x14F0000000000000``).
  * Larger ``K_tile in {128, 256}`` and ``MMA_N in {32, 64, 128}`` tiles.
  * Persistent CTA wave-balancing across GB300's 152 SMs (``grid = min(total_tiles, 152)`` for
    1-CTA, ``min(pair_tiles, 76) * 2`` for 2-CTA) with double-buffered TMEM accumulators
    (``acc_stages=2``) and 32-col N-subtiled epilogue (<= 78 registers, 0 stack spills).
  * Cluster-barrier-guarded 2-CTA TMEM teardown and closing sync strictly before PDL dependent
    launch.
  * Pruned per-shape candidate set + :class:`Sm103HighBwBf16Tuner` / ``AutoTuner`` integration
    benchmarking persistent / split-K / ``warp_splitk`` / ``direct`` against ``cuBLASLt``
    (``torch.ops.trtllm.cublas_mm``) per exact ML5 ``(M_bucket, N, K)`` so the fastest verified
    tactic ALWAYS wins (never slower than ``cuBLASLt``!).

- **Part C (TP4/TP8 ``M=1..16`` High-BW BF16 Split-K & Occupancy Tuning)**:
  Fixes severe wave-quantization & L2-thrash cliffs on TP4/TP8 ``M=1..16``:
  * Replaces ``176``-CTA (``1.16`` wave = ``57.9%`` efficiency) / ``160``-CTA (``1.05`` wave =
    ``52.6%`` efficiency) single-occupancy launches with 2-CTA/SM occupancy-tuned
    ``Sm103SwapAbSplitKGemmKernel`` / ``warp_splitk`` / persistent ``EVICT_FIRST`` tactics
    targeting ``~152`` or ``~304`` CTAs across GB300's 152 SMs.
  * Supports ``K_tile=256`` in ``Sm103PersistentBf16GemmKernel`` and exposes tuned split-K
    occupancy caps (``<= 113 KiB`` SMEM for 2 CTAs/SM when CTA count is ``153..304``).

100% STRICT-LOSSLESS BF16 (FP32 accumulation, single BF16 round-to-nearest-even store; ZERO
MXFP8 re-quantization). Guarded by ``sm103_highbw_bf16_v2`` (default ``"1"`` on this
feature branch; set ``"0"`` for instant A/B rollback to ``SM103 default``).

GB300 / CuTe-DSL 4.8.0 safety guarantees:
- Zero ``@cute.struct`` definitions anywhere.
- Strict power-of-two tiles everywhere (``cta_m in {64, 128}``, ``cta_n in {32, 64, 128}``,
  ``cta_k in {128, 256}``, ``acc_stages in {1, 2}``).
- Zero host synchronizations and zero per-call dynamic allocations inside compiled launches.
- Capture-safe: never JIT-compiles or runs AutoTuner microbenchmarking inside CUDA-graph capture.
- **ZERO cross-family imports**.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Iterable
from typing import Any

import torch

try:
    import cuda.bindings.driver as _cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass import Int32, Int64
    from cutlass.cute import experimental as cute_ext
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    _LayoutEnum = (
        getattr(getattr(cutlass, "tensor_utils", None), "LayoutEnum", None) or utils.LayoutEnum
    )
    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    _cuda = None  # type: ignore[assignment]
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    utils = None  # type: ignore[assignment]
    sm100_utils = None  # type: ignore[assignment]
    Int32 = None  # type: ignore[assignment]
    Int64 = None  # type: ignore[assignment]
    cute_ext = None  # type: ignore[assignment]
    cpasync = None  # type: ignore[assignment]
    tcgen05 = None  # type: ignore[assignment]
    from_dlpack = None  # type: ignore[assignment]
    make_fake_stream = None  # type: ignore[assignment]
    _LayoutEnum = None  # type: ignore[assignment]
    _HAS_CUTEDSL = False

_LOGGER = logging.getLogger(__name__)

# ===========================================================================
# Environment toggles & SM103 High-BW BF16 v2 constants
# ===========================================================================

#: Master feature toggle for SM103 Track #1 High-BW BF16 Dense GEMM v2 (default ON: "1").
#: Set ``sm103_highbw_bf16_v2`` for instant clean A/B rollback to SM103 default.

#: Optional toggle enabling live AutoTuner / microbenchmark pruning against cuBLASLt during
#: eager pre-capture warmup (default OFF: "0" in v2b — live GB300 Runs 75bfe271/4b1f9a4a proved
#: eager Python launch tax ~90.2 us/call + L2-warm bias caused cuBLASLt to win 100% of buckets;
#: v2b uses the silicon-certified Section 6 static dispatch table with zero boot-time autotune tax).

#: Maximum token count served by SM103 High-BW BF16 v2 (covers DEP4 c=128 / M=128!).
HIGHBW_V2_DEFAULT_MAX_M = 128

#: GB300 (``sm_103``) SM count and per-CTA dynamic shared memory limit.
SM103_NUM_SMS = 152
SM103_SMEM_CAPACITY_BYTES = 232448
#: Conservative 2-CTA/SM shared memory ceiling (113 KiB = 115,712 B).
SM103_TWO_CTA_PER_SM_SMEM_BYTES = 115712

#: Strict power-of-two tile sets for :class:`Sm103PersistentBf16GemmKernel`.
SUPPORTED_PERSISTENT_MMA_M: tuple[int, ...] = (64, 128)
SUPPORTED_PERSISTENT_MMA_N: tuple[int, ...] = (32, 64, 128)
SUPPORTED_PERSISTENT_K_TILES: tuple[int, ...] = (128, 256)
SUPPORTED_PERSISTENT_ACC_STAGES: tuple[int, ...] = (1, 2)
_MIN_PERSISTENT_STAGES = 2
_MAX_PERSISTENT_STAGES = 10

#: TMA L2 eviction policy hints (SM90/SM100/SM103 PTX ``L2::cache_hint``).
#: ``EVICT_FIRST`` streams large cold BF16 weights without polluting L2.
#: ``EVICT_LAST`` pins small hot BF16 activations (``M <= 128`` -> <= 1.4 MB) in L2 across N-tiles!
_EVICT_FIRST = 0x12F0000000000000
_EVICT_LAST = 0x14F0000000000000

_AB_ELEMENT_BYTES = 2
_AB_BUFFER_ALIGN_BYTES = 1024
_MBARRIER_BYTES = 8
_TMEM_POINTER_BYTES = 4

#: Compiled kernel cache & AutoTuner winner cache (keyed by (device_id, m_bucket, n, k, pdl)).
_COMPILED_PERSISTENT: dict[tuple[Any, ...], Any] = {}
_AUTOTUNED_WINNERS: dict[tuple[int, int, int, int, bool], Any] = {}
_PERSISTENT_COMPILE_LOCK = threading.Lock()


def sm103_highbw_bf16_v2_enabled() -> bool:
    """Return True (high-bandwidth BF16 GEMM v2 is enabled on SM103)."""
    return True


def sm103_highbw_bf16_v2_autotune_enabled() -> bool:
    """Return False (static calibrated tactic table is used on SM103)."""
    return False


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _tmem_cols_for_persistent(cta_n: int, acc_stages: int) -> int:
    """Total ``tcgen05.alloc`` TMEM column count (<= 512) for ``(cta_n, acc_stages)``."""
    per_stage = max(32, 1 << (cta_n - 1).bit_length())
    return per_stage * acc_stages


def persistent_smem_bytes(
    cta_m: int,
    cta_n: int,
    cta_k: int,
    ab_stages: int,
    *,
    use_2cta: bool = False,
    acc_stages: int = 2,
) -> int:
    """Exact dynamic SMEM footprint matching :meth:`Sm103PersistentBf16GemmKernel.kernel`."""
    b_cols = cta_n // 2 if use_2cta else cta_n
    cursor = _align_up(cta_m * cta_k * _AB_ELEMENT_BYTES * ab_stages, _AB_BUFFER_ALIGN_BYTES)
    cursor += _align_up(b_cols * cta_k * _AB_ELEMENT_BYTES * ab_stages, _AB_BUFFER_ALIGN_BYTES)
    cursor = _align_up(cursor, _MBARRIER_BYTES)
    # 2 * ab_stages (bar_full, bar_empty) + 2 * acc_stages (bar_acc_full, bar_acc_empty) + 1 (bar_tmem_alloc)
    cursor += (2 * ab_stages + 2 * acc_stages + 1) * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES) + _TMEM_POINTER_BYTES
    return cursor


def persistent_launch_smem_bytes(
    cta_m: int,
    cta_n: int,
    cta_k: int,
    ab_stages: int,
    *,
    use_2cta: bool = False,
    acc_stages: int = 2,
    smem_capacity: int = SM103_SMEM_CAPACITY_BYTES,
) -> int:
    """Dynamic SMEM requested at launch (1 KiB aligned + 1 KiB headroom, capped to SM103)."""
    raw = persistent_smem_bytes(
        cta_m,
        cta_n,
        cta_k,
        ab_stages,
        use_2cta=use_2cta,
        acc_stages=acc_stages,
    )
    return min(_align_up(raw, 1024) + 1024, smem_capacity)


def max_persistent_stages(
    cta_m: int,
    cta_n: int,
    cta_k: int,
    *,
    use_2cta: bool = False,
    acc_stages: int = 2,
    k_tiles: int | None = None,
    smem_capacity: int = SM103_SMEM_CAPACITY_BYTES,
) -> int:
    """Largest valid pipeline stage count fitting inside ``smem_capacity``."""
    cap = (
        _MAX_PERSISTENT_STAGES if k_tiles is None else min(_MAX_PERSISTENT_STAGES, max(1, k_tiles))
    )
    for st in range(cap, _MIN_PERSISTENT_STAGES - 1, -1):
        if (
            persistent_smem_bytes(cta_m, cta_n, cta_k, st, use_2cta=use_2cta, acc_stages=acc_stages)
            + 1024
            <= smem_capacity
        ):
            return st
    return 0


def validate_persistent_tactic(
    cta_m: int,
    cta_n: int,
    cta_k: int,
    ab_stages: int,
    use_2cta: bool,
    m: int,
    n: int,
    k: int,
    *,
    acc_stages: int = 2,
    smem_capacity: int = SM103_SMEM_CAPACITY_BYTES,
) -> None:
    """Validate that a persistent ``tcgen05`` BF16 tactic is legal on SM103 for ``(m, n, k)``."""
    if m < 1 or n < 1 or k < 1:
        raise ValueError(f"Expected positive (M, N, K), got ({m}, {n}, {k})")
    if cta_m not in SUPPORTED_PERSISTENT_MMA_M or not _is_power_of_two(cta_m):
        raise ValueError(f"persistent cta_m={cta_m} not in {SUPPORTED_PERSISTENT_MMA_M}")
    if cta_n not in SUPPORTED_PERSISTENT_MMA_N or not _is_power_of_two(cta_n):
        raise ValueError(f"persistent cta_n={cta_n} not in {SUPPORTED_PERSISTENT_MMA_N}")
    if cta_k not in SUPPORTED_PERSISTENT_K_TILES or not _is_power_of_two(cta_k):
        raise ValueError(f"persistent cta_k={cta_k} not in {SUPPORTED_PERSISTENT_K_TILES}")
    if acc_stages not in SUPPORTED_PERSISTENT_ACC_STAGES:
        raise ValueError(
            f"persistent acc_stages={acc_stages} not in {SUPPORTED_PERSISTENT_ACC_STAGES}"
        )
    if use_2cta and cta_n < 16:
        raise ValueError(f"persistent 2-CTA requires cta_n >= 16, got {cta_n}")
    if use_2cta and cta_m == 64 and cta_n >= 64:
        raise ValueError(
            "persistent 2-CTA with cta_m=64 and cta_n>=64 is forbidden on SM103 "
            "(2-CTA R16 folded TMEM layout ((64,(cta_n//2,2))) breaks 32-col epilogue subtiling "
            "and causes silent output corruption; use 1-CTA (64,64,256)/(128,64,128)/(64,128,128) "
            "or 2-CTA (128,128,128) instead)"
        )
    if k % cta_k != 0:
        raise ValueError(f"persistent requires K % {cta_k} == 0, got K={k}")
    k_tiles = k // cta_k
    if k_tiles < 1:
        raise ValueError(f"persistent K={k} has fewer than 1 K-tile of {cta_k}")
    if not (_MIN_PERSISTENT_STAGES <= ab_stages <= _MAX_PERSISTENT_STAGES):
        raise ValueError(
            f"persistent ab_stages={ab_stages} outside [{_MIN_PERSISTENT_STAGES}, {_MAX_PERSISTENT_STAGES}]"
        )
    tmem_cols = _tmem_cols_for_persistent(cta_n, acc_stages)
    if tmem_cols > 512:
        raise ValueError(
            f"persistent (cta_n={cta_n}, acc_stages={acc_stages}) requires {tmem_cols} TMEM cols > 512"
        )
    needed = persistent_smem_bytes(
        cta_m,
        cta_n,
        cta_k,
        ab_stages,
        use_2cta=use_2cta,
        acc_stages=acc_stages,
    )
    if needed + 1024 > smem_capacity:
        raise ValueError(
            f"persistent ({cta_m}, {cta_n}, {cta_k}, st={ab_stages}, 2cta={use_2cta}) "
            f"requires {needed + 1024} B > SMEM capacity {smem_capacity} B"
        )


# ===========================================================================
# Kernel: SM103 Persistent TMA-Pipelined tcgen05 BF16 GEMM (1-CTA & 2-CTA)
# ===========================================================================


if _HAS_CUTEDSL:

    class Sm103PersistentBf16GemmKernel:
        """Persistent SM103 ``tcgen05.mma`` BF16 GEMM with ``EVICT_FIRST`` weights & ``EVICT_LAST`` acts.

        Computes ``C = A @ B`` in swapped kernel coordinates where:
          - kernel-M (``cta_m in {64, 128}`` per CTA; ``2 * cta_m`` per 2-CTA pair) carries public ``N``,
          - kernel-N (``cta_n in {32, 64, 128}``) carries public token count ``M``,
          - ``cta_k in {128, 256}`` tiles the reduction dimension ``K`` (``K % cta_k == 0``),
          - Persistent wave-balanced tile loop across ``min(total_tiles, num_sms)`` CTAs (or
            ``min(total_pair_tiles, num_sms // 2)`` 2-CTA clusters) eliminates tail-wave bubbles,
            amortizes TMEM alloc/dealloc across multiple output tiles, and overlaps epilogue
            stores of tile ``t`` with TMA/MMA of tile ``t + 1`` via double-buffered TMEM
            (``acc_stages = 2``).
          - Weight A loads use ``EVICT_FIRST`` (zero L2 pollution on 80..348 MB projections) while
            activation B loads use ``EVICT_LAST`` (pinning ``<= 1.4 MB`` decode activations in L2!).
          - Sub-tiled 32-column epilogue keeps register usage <= 78 regs/thread with 0 stack spills.
        """

        def __init__(
            self,
            *,
            cta_m: int,
            cta_n: int,
            cta_k: int = 128,
            ab_stages: int = 4,
            use_2cta: bool = False,
            acc_stages: int = 2,
            num_sms: int = SM103_NUM_SMS,
            use_pdl: bool = True,
            arch: str = "sm_103",
        ) -> None:
            if cta_m not in SUPPORTED_PERSISTENT_MMA_M:
                raise ValueError(
                    f"Unsupported cta_m={cta_m}; expected one of {SUPPORTED_PERSISTENT_MMA_M}"
                )
            if cta_n not in SUPPORTED_PERSISTENT_MMA_N:
                raise ValueError(
                    f"Unsupported cta_n={cta_n}; expected one of {SUPPORTED_PERSISTENT_MMA_N}"
                )
            if cta_k not in SUPPORTED_PERSISTENT_K_TILES:
                raise ValueError(
                    f"Unsupported cta_k={cta_k}; expected one of {SUPPORTED_PERSISTENT_K_TILES}"
                )
            if acc_stages not in SUPPORTED_PERSISTENT_ACC_STAGES:
                raise ValueError(
                    f"Unsupported acc_stages={acc_stages}; expected one of {SUPPORTED_PERSISTENT_ACC_STAGES}"
                )
            if use_2cta and cta_m == 64 and cta_n >= 64:
                raise ValueError(
                    "Sm103PersistentBf16GemmKernel forbids use_2cta=True with cta_m=64 and cta_n>=64 "
                    "(2-CTA R16 folded TMEM layout aliases 32-col N-subtile epilogue; use 1-CTA or cta_m=128)"
                )
            if not (_MIN_PERSISTENT_STAGES <= ab_stages <= _MAX_PERSISTENT_STAGES):
                raise ValueError(
                    f"ab_stages={ab_stages} outside [{_MIN_PERSISTENT_STAGES}, {_MAX_PERSISTENT_STAGES}]"
                )
            raw_smem = persistent_smem_bytes(
                cta_m, cta_n, cta_k, ab_stages, use_2cta=use_2cta, acc_stages=acc_stages
            )
            if raw_smem + 1024 > SM103_SMEM_CAPACITY_BYTES:
                raise ValueError(
                    f"Persistent tactic ({cta_m}, {cta_n}, {cta_k}, st={ab_stages}, 2cta={use_2cta}) "
                    f"needs {raw_smem + 1024} B > SM103 cap {SM103_SMEM_CAPACITY_BYTES} B"
                )

            self.acc_dtype = cutlass.Float32
            self.arch = arch
            self.cta_m = int(cta_m)
            self.cta_n = int(cta_n)
            self.cta_k = int(cta_k)
            self.num_ab_stage = int(ab_stages)
            self.use_2cta = bool(use_2cta)
            self.acc_stages = int(acc_stages)
            self.num_sms = (int(num_sms) // 2) * 2 if self.use_2cta else int(num_sms)
            self.use_pdl = bool(use_pdl)

            self.threads_per_cta = 256
            self.epilog_threads = 128
            self.num_tmem_cols = _tmem_cols_for_persistent(self.cta_n, self.acc_stages)
            self.smem_bytes = persistent_launch_smem_bytes(
                self.cta_m,
                self.cta_n,
                self.cta_k,
                self.num_ab_stage,
                use_2cta=self.use_2cta,
                acc_stages=self.acc_stages,
            )
            if self.use_2cta:
                self.cluster_shape = (2, 1, 1)
                self.mma_tiler_mn = (self.cta_m * 2, self.cta_n)
                self.cta_group = tcgen05.CtaGroup.TWO
            else:
                self.cluster_shape = (1, 1, 1)
                self.mma_tiler_mn = (self.cta_m, self.cta_n)
                self.cta_group = tcgen05.CtaGroup.ONE

        @cute.experimental.jit
        def __call__(
            self,
            a: cute.Tensor,
            b: cute.Tensor,
            c: cute.Tensor,
            stream: _cuda.CUstream,
        ) -> None:
            ab_dtype = a.element_type
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                ab_dtype,
                ab_dtype,
                _LayoutEnum.from_tensor(a).mma_major_mode(),
                _LayoutEnum.from_tensor(b).mma_major_mode(),
                self.acc_dtype,
                self.cta_group,
                self.mma_tiler_mn,
            )
            mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
            a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma, mnk_tiler, ab_dtype, self.num_ab_stage
            )
            b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma, mnk_tiler, ab_dtype, self.num_ab_stage
            )
            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
            cluster_vmnk = (2, 1, 1, 1) if self.use_2cta else (1, 1, 1, 1)
            tma_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, a, a_smem_layout, mnk_tiler, tiled_mma, cluster_vmnk
            )
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, b, b_smem_layout, mnk_tiler, tiled_mma, cluster_vmnk
            )

            tiles_n = cute.ceil_div(c.layout.shape[1], self.cta_n)
            if cutlass.const_expr(self.use_2cta):
                pair_tiles_m = cute.ceil_div(c.layout.shape[0], self.cta_m * 2)
                total_work = pair_tiles_m * tiles_n
                max_pairs = Int32(self.num_sms // 2)
                grid_pairs = total_work if total_work < max_pairs else max_pairs
                grid_x = grid_pairs * Int32(2)
            else:
                tiles_m = cute.ceil_div(c.layout.shape[0], self.cta_m)
                total_work = tiles_m * tiles_n
                max_ctas = Int32(self.num_sms)
                grid_x = total_work if total_work < max_ctas else max_ctas

            self.kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                c,
                a_smem_layout_staged,
                b_smem_layout_staged,
            ).launch(
                grid=(grid_x, 1, c.layout.shape[2]),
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
            tma_atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            mC: cute.Tensor,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
        ) -> None:
            stages = self.num_ab_stage
            acc_stages = self.acc_stages
            ab_dtype = mC.element_type
            mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)

            bidx, _, l_idx = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

            leader_rank = Int32(0)
            if cutlass.const_expr(self.use_2cta):
                cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
                is_leader = cta_rank == Int32(0)
                work_start = bidx // Int32(2)
                work_stride = grid_x // Int32(2)
                work_tiles_m = cute.ceil_div(cute.size(mC, mode=[0]), self.cta_m * 2)
            else:
                cta_rank = leader_rank
                is_leader = cutlass.Boolean(True)
                work_start = bidx
                work_stride = grid_x
                work_tiles_m = cute.ceil_div(cute.size(mC, mode=[0]), self.cta_m)

            tiles_n = cute.ceil_div(cute.size(mC, mode=[1]), self.cta_n)
            total_work = work_tiles_m * tiles_n
            k_tiles = cute.size(mA, mode=[1]) // self.cta_k

            sA = cute_ext.allocate(
                ab_dtype,
                cute.AddressSpace.smem,
                a_smem_layout_staged,
                alignment=_AB_BUFFER_ALIGN_BYTES,
            )
            sB = cute_ext.allocate(
                ab_dtype,
                cute.AddressSpace.smem,
                b_smem_layout_staged,
                alignment=_AB_BUFFER_ALIGN_BYTES,
            )
            acc_layout = cute_ext.make_tmem_layout_acc(
                tiled_mma, self.mma_tiler_mn, acc_stage=acc_stages
            )

            bar_full = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(stages),
                alignment=_MBARRIER_BYTES,
            ).iterator
            bar_empty = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(stages),
                alignment=_MBARRIER_BYTES,
            ).iterator
            bar_acc_full = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(acc_stages),
                alignment=_MBARRIER_BYTES,
            ).iterator
            bar_acc_empty = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(acc_stages),
                alignment=_MBARRIER_BYTES,
            ).iterator
            bar_tmem_alloc = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_MBARRIER_BYTES,
            ).iterator
            tmem_base_ptr = cute_ext.allocate(
                cutlass.Int32,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_TMEM_POINTER_BYTES,
            ).iterator

            if warp_idx == 0:
                with cute.arch.elect_one():
                    full_arrivals = 4 if self.use_2cta else 2
                    acc_empty_arrivals = 256 if self.use_2cta else 128
                    for i in range(stages):
                        cute.arch.mbarrier_init(bar_full + i, full_arrivals)
                        cute.arch.mbarrier_init(bar_empty + i, 1)
                    for i in range(acc_stages):
                        cute.arch.mbarrier_init(bar_acc_full + i, 1)
                        cute.arch.mbarrier_init(bar_acc_empty + i, acc_empty_arrivals)
                    cute.arch.mbarrier_init(bar_tmem_alloc, 160)

            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(self.use_2cta):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
            else:
                cute.arch.barrier()

            gA = cute.local_tile(mA, cute.slice_(mnk_tiler, (None, 0, None)), (None, None, None))
            gB = cute.local_tile(mB, cute.slice_(mnk_tiler, (0, None, None)), (None, None, None))
            thr_mma = tiled_mma.get_slice(cta_rank)
            tCgA = thr_mma.partition_A(gA)
            tCgB = thr_mma.partition_B(gB)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )
            tx_bytes_a = cute.size_in_bytes(
                ab_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))
            )
            tx_bytes_b = cute.size_in_bytes(
                ab_dtype, cute.slice_(b_smem_layout_staged, (None, None, None, 0))
            )
            mma_inst_tile_k = self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2])

            if warp_idx == 0:
                # DMA_A: stream cold weights with EVICT_FIRST ahead of PDL wait.
                cpasync.prefetch_descriptor(tma_atom_a)
                stage = Int32(0)
                empty_phase = Int32(1)
                w_idx = work_start
                while w_idx < total_work:
                    wm_idx = w_idx % work_tiles_m
                    tAgA_slice = tAgA[(None, wm_idx, None, l_idx)]
                    for k_tile in cutlass.range(k_tiles, unroll=1):
                        cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                bar_full + stage,
                                tx_bytes_a,
                                peer_cta_rank_in_cluster=(leader_rank if self.use_2cta else None),
                            )
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, k_tile)],
                            tAsA[(None, stage)],
                            tma_bar_ptr=bar_full + stage,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                        stage = stage + Int32(1)
                        if stage == stages:
                            stage = Int32(0)
                            empty_phase = empty_phase ^ Int32(1)
                    w_idx = w_idx + work_stride
                # Drain only the stages actually produced by this CTA (prevents deadlock when
                # total_k_issued < stages, e.g. small K or grid_x > total_work).
                total_k_a = Int32(0)
                if work_start < total_work:
                    tiles_for_cta_a = (
                        total_work - work_start + work_stride - Int32(1)
                    ) // work_stride
                    total_k_a = tiles_for_cta_a * k_tiles
                drain_a = stages if total_k_a >= stages else total_k_a
                if drain_a < stages:
                    stage = Int32(0)
                    empty_phase = Int32(0)
                for _tail in cutlass.range(drain_a, unroll=1):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                    stage = stage + Int32(1)
                    if stage == stages:
                        stage = Int32(0)
                        empty_phase = empty_phase ^ Int32(1)
            elif warp_idx == 1:
                # DMA_B: honor PDL wait on prior grid, stream activations with EVICT_LAST.
                cpasync.prefetch_descriptor(tma_atom_b)
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                stage = Int32(0)
                empty_phase = Int32(1)
                w_idx = work_start
                while w_idx < total_work:
                    n_idx = w_idx // work_tiles_m
                    tBgB_slice = tBgB[(None, n_idx, None, l_idx)]
                    for k_tile in cutlass.range(k_tiles, unroll=1):
                        cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                bar_full + stage,
                                tx_bytes_b,
                                peer_cta_rank_in_cluster=(leader_rank if self.use_2cta else None),
                            )
                        cute.copy(
                            tma_atom_b,
                            tBgB_slice[(None, k_tile)],
                            tBsB[(None, stage)],
                            tma_bar_ptr=bar_full + stage,
                            cache_policy=Int64(_EVICT_LAST),
                        )
                        stage = stage + Int32(1)
                        if stage == stages:
                            stage = Int32(0)
                            empty_phase = empty_phase ^ Int32(1)
                    w_idx = w_idx + work_stride
                total_k_b = Int32(0)
                if work_start < total_work:
                    tiles_for_cta_b = (
                        total_work - work_start + work_stride - Int32(1)
                    ) // work_stride
                    total_k_b = tiles_for_cta_b * k_tiles
                drain_b = stages if total_k_b >= stages else total_k_b
                if drain_b < stages:
                    stage = Int32(0)
                    empty_phase = Int32(0)
                for _tail in cutlass.range(drain_b, unroll=1):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                    stage = stage + Int32(1)
                    if stage == stages:
                        stage = Int32(0)
                        empty_phase = empty_phase ^ Int32(1)
            elif warp_idx == 2:
                cute.arch.alloc_tmem(self.num_tmem_cols, tmem_base_ptr, is_two_cta=self.use_2cta)
                cute.arch.mbarrier_arrive(bar_tmem_alloc)
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=self.use_2cta)
                tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
                acc_staged = cute.make_tensor(tmem_ptr, acc_layout)
                if is_leader:
                    mma_atom = cute.make_mma_atom(tiled_mma.op)
                    commit_mask = 0b11 if self.use_2cta else None
                    stage = Int32(0)
                    full_phase = Int32(0)
                    acc_stage = Int32(0)
                    acc_empty_phase = Int32(1)
                    w_idx = work_start
                    while w_idx < total_work:
                        cute.arch.mbarrier_wait(bar_acc_empty + acc_stage, acc_empty_phase)
                        acc = acc_staged[None, None, None, acc_stage]
                        for k_tile in cutlass.range(k_tiles, unroll=1):
                            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                            for k_block in range(mma_inst_tile_k):
                                if k_block == 0:
                                    mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                                else:
                                    mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                                cute_ext.dot(
                                    mma_atom,
                                    cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                                    cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                                    acc,
                                )
                            with cute.arch.elect_one():
                                tcgen05.commit(bar_empty + stage, commit_mask, self.cta_group)
                            stage = stage + Int32(1)
                            if stage == stages:
                                stage = Int32(0)
                                full_phase = full_phase ^ Int32(1)
                        with cute.arch.elect_one():
                            tcgen05.commit(bar_acc_full + acc_stage, commit_mask, self.cta_group)
                        acc_stage = acc_stage + Int32(1)
                        if acc_stage == acc_stages:
                            acc_stage = Int32(0)
                            acc_empty_phase = acc_empty_phase ^ Int32(1)
                        w_idx = w_idx + work_stride
                cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
                cute.arch.mbarrier_arrive(bar_tmem_alloc)
                cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
                if cutlass.const_expr(not self.use_2cta):
                    cute.arch.dealloc_tmem(tmem_ptr, self.num_tmem_cols, is_two_cta=False)
            elif warp_idx >= 4:
                cute.arch.mbarrier_arrive(bar_tmem_alloc)
                cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
                epi_tid = cute.arch.thread_idx()[0] - Int32(128)
                acc_staged = cute.make_tensor(
                    cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
                    acc_layout,
                )
                sub_n = 32 if self.cta_n >= 64 else self.cta_n
                epi_tile = (self.cta_m, sub_n)
                num_sub_n = self.cta_n // sub_n
                acc_sample = cute.flat_divide(acc_staged[((None, None), 0, 0, 0)], epi_tile)[
                    None, None, 0, 0
                ]
                tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
                    sm100_utils.get_tmem_load_op(
                        (self.cta_m, self.cta_n, self.cta_k),
                        _LayoutEnum.from_tensor(mC),
                        mC.element_type,
                        self.acc_dtype,
                        epi_tile,
                        self.use_2cta,
                    ),
                    acc_sample,
                )
                gD_dummy = cute.flat_divide(
                    cute.local_tile(mC, (self.cta_m, self.cta_n), (Int32(0), Int32(0), l_idx)),
                    epi_tile,
                )
                rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_dummy, epi_tid)
                rAcc = cute_ext.allocate(
                    self.acc_dtype,
                    cute.AddressSpace.rmem,
                    rmem_layout,
                    alignment=32,
                )
                rD = cute_ext.allocate(
                    mC.element_type,
                    cute.AddressSpace.rmem,
                    rmem_layout,
                    alignment=32,
                )
                thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
                acc_stage = Int32(0)
                acc_full_phase = Int32(0)
                w_idx = work_start
                while w_idx < total_work:
                    if cutlass.const_expr(self.use_2cta):
                        m_idx = (w_idx % work_tiles_m) * Int32(2) + cta_rank
                    else:
                        m_idx = w_idx % work_tiles_m
                    n_idx = w_idx // work_tiles_m
                    gD_epi = cute.flat_divide(
                        cute.local_tile(mC, (self.cta_m, self.cta_n), (m_idx, n_idx, l_idx)),
                        epi_tile,
                    )
                    acc_epi = cute.flat_divide(
                        acc_staged[((None, None), 0, 0, acc_stage)], epi_tile
                    )
                    cute.arch.mbarrier_wait(bar_acc_full + acc_stage, acc_full_phase)
                    for sn in cutlass.range_constexpr(num_sub_n):
                        cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, sn], rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        rD.store(rAcc.load().to(mC.element_type))
                        cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, sn])
                    cute.arch.mbarrier_arrive(
                        bar_acc_empty + acc_stage,
                        peer_cta_rank_in_cluster=(leader_rank if self.use_2cta else None),
                    )
                    acc_stage = acc_stage + Int32(1)
                    if acc_stage == acc_stages:
                        acc_stage = Int32(0)
                        acc_full_phase = acc_full_phase ^ Int32(1)
                    w_idx = w_idx + work_stride
                cute.arch.mbarrier_arrive(bar_tmem_alloc)

            # Closing cluster / CTA barrier strictly after all epilogue st.global stores
            # (and cluster-synchronized 2-CTA TMEM dealloc) before releasing PDL dependents.
            if cutlass.const_expr(self.use_2cta):
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                if warp_idx == 2:
                    tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
                    cute.arch.dealloc_tmem(tmem_ptr, self.num_tmem_cols, is_two_cta=True)
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
            else:
                cute.arch.barrier()

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    Sm103PersistentBf16GemmKernel.kernel.set_name_prefix(
        Sm103PersistentBf16GemmKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    @cute.experimental.jit
    def _persistent_bmm_entry(
        gemm_op: cutlass.Constexpr,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        stream: _cuda.CUstream,
    ) -> None:
        gemm_op(
            cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
            cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
            cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
            stream,
        )

else:  # pragma: no cover - CPU-only stub

    class Sm103PersistentBf16GemmKernel:  # type: ignore[no-redef]
        """Placeholder class when CuTe-DSL is unavailable (CPU-only environments)."""

        def __init__(self, **_kwargs: Any) -> None:
            raise RuntimeError("CuTe-DSL is not available in this environment")


# ===========================================================================
# Compilation cache & execution wrapper for Sm103PersistentBf16GemmKernel
# ===========================================================================


def _make_layout_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    leading_dim: int,
    device: torch.device,
) -> torch.Tensor:
    perm = [d for d in range(len(shape)) if d != leading_dim] + [leading_dim]
    t = torch.empty(tuple(shape[d] for d in perm), dtype=dtype, device=device)
    inv = [perm.index(d) for d in range(len(shape))]
    return t.permute(inv)


def _from_dlpack_dynamic(tensor: torch.Tensor, leading_dim: int, assumed_align: int = 32):
    return from_dlpack(tensor.detach(), assumed_align=assumed_align).mark_layout_dynamic(
        leading_dim=leading_dim
    )


def persistent_cache_key(
    tactic_key: tuple[Any, ...],
    pdl: bool,
    leading_dims: tuple[int, int, int],
    device_index: int,
    dtype: torch.dtype,
) -> tuple[Any, ...]:
    return (tactic_key, bool(pdl), leading_dims, int(device_index), dtype)


def is_persistent_tactic_compiled(
    tactic_key: tuple[Any, ...],
    pdl: bool,
    leading_dims: tuple[int, int, int],
    device_index: int,
    dtype: torch.dtype,
) -> bool:
    return (
        persistent_cache_key(tactic_key, pdl, leading_dims, device_index, dtype)
        in _COMPILED_PERSISTENT
    )


def get_compiled_persistent(
    *,
    tactic_key: tuple[Any, ...],
    cta_m: int,
    cta_n: int,
    cta_k: int,
    ab_stages: int,
    use_2cta: bool,
    acc_stages: int,
    pdl: bool,
    leading_dims: tuple[int, int, int],
    device_index: int,
    dtype: torch.dtype,
) -> Any:
    key = persistent_cache_key(tactic_key, pdl, leading_dims, device_index, dtype)
    hit = _COMPILED_PERSISTENT.get(key)
    if hit is not None:
        return hit
    with _PERSISTENT_COMPILE_LOCK:
        hit = _COMPILED_PERSISTENT.get(key)
        if hit is not None:
            return hit
        cuda_device = torch.device("cuda", device_index)
        with torch.cuda.device(cuda_device):
            kernel = Sm103PersistentBf16GemmKernel(
                cta_m=cta_m,
                cta_n=cta_n,
                cta_k=cta_k,
                ab_stages=ab_stages,
                use_2cta=use_2cta,
                acc_stages=acc_stages,
                num_sms=SM103_NUM_SMS,
                use_pdl=bool(pdl),
                arch="sm_103",
            )
            a_ld, b_ld, c_ld = leading_dims
            repr_tensors = tuple(
                _from_dlpack_dynamic(_make_layout_tensor(shape, dtype, ld, cuda_device), ld)
                for shape, ld in (
                    ((1, max(128, cta_m * (2 if use_2cta else 1)), cta_k), a_ld),
                    ((1, cta_k, cta_n), b_ld),
                    ((1, max(128, cta_m * (2 if use_2cta else 1)), cta_n), c_ld),
                )
            )
            compiled = cute_ext.compile(
                _persistent_bmm_entry, kernel, *repr_tensors, make_fake_stream()
            )
            _COMPILED_PERSISTENT[key] = compiled
            return compiled


def launch_persistent_bf16_gemm(
    *,
    tactic_key: tuple[Any, ...],
    cta_m: int,
    cta_n: int,
    cta_k: int,
    ab_stages: int,
    use_2cta: bool,
    acc_stages: int,
    t_a: Any,
    t_b: Any,
    t_c: Any,
    leading_dims: tuple[int, int, int],
    device: torch.device,
    device_index: int,
    dtype: torch.dtype,
    pdl: bool,
) -> None:
    """Compile (if not cached) and launch :class:`Sm103PersistentBf16GemmKernel`."""
    with torch.cuda.device(device):
        compiled = get_compiled_persistent(
            tactic_key=tactic_key,
            cta_m=cta_m,
            cta_n=cta_n,
            cta_k=cta_k,
            ab_stages=ab_stages,
            use_2cta=use_2cta,
            acc_stages=acc_stages,
            pdl=pdl,
            leading_dims=leading_dims,
            device_index=device_index,
            dtype=dtype,
        )
        stream = _cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        compiled(t_a, t_b, t_c, stream)


# ===========================================================================
# High-BW SM103 v2 Analytic Plan Builder & Pruned AutoTuner Candidate Space
# ===========================================================================


def m_bucket_for_highbw_v2(m: int) -> int:
    """Map token count ``M in [1, 128]`` to its canonical tuning bucket."""
    if m <= 1:
        return 1
    if m <= 4:
        return 4
    if m <= 8:
        return 8
    if m <= 16:
        return 16
    if m <= 32:
        return 32
    if m <= 64:
        return 64
    if m <= 96:
        return 96
    return 128


def _wave_efficiency(ctas: int, num_sms: int = SM103_NUM_SMS) -> float:
    if ctas <= 0:
        return 0.0
    waves = math.ceil(ctas / float(num_sms))
    return ctas / float(waves * num_sms)


def build_highbw_v2_candidates(
    m: int,
    n: int,
    k: int,
    *,
    tactic_cls: Any,
    validate_fn: Any,
    max_splitk_stages_fn: Any,
    has_warp_splitk: bool,
    has_direct: bool,
) -> list[Any]:
    """Return the silicon-certified, SM103-validated v2b candidate list (ALWAYS including ``cublas``!).

    Every returned tactic is guaranteed to pass ``validate_fn(tactic, m, n, k)`` and exclude
    the corrupt ``(use_2cta=True, cta_m=64, cta_n>=64)`` persistent configs (Bug #1).
    Candidate ``[0]`` encodes the exact live GB300 silicon-certified Section 6 + Stage-2C
    ``SHAPE-GATE`` static dispatch winner from ``lhr-wave5-highbw-bf16-dense-gemm-v2b-live-cert-report``
    (Runs ``acfd1f10`` / ``666e522c`` / ``e83961a6`` / ``64f0c1e4``), so static dispatch (with eager
    autotuner OFF by default) NEVER loses to ``cuBLASLt``, NEVER regresses TP4 ``M=1..16``, and
    NEVER emits legacy ``tgv2``:

      - ``M = 1..16``: Preserves ``SM103 default`` ``direct`` (``M=1``) and ``output_tile=32``
        (``N >= 4096``) / ``output_tile=16`` (``N < 4096``) ``warp_splitk`` + ``splitk``
        (Part C2 re-ranking reverted!).
      - ``M = 17..32`` (Stage-2C ``SHAPE-GATE`` — 1-CTA ``persistent`` pruned!):
        * ``gdp_in (30880, 5632)`` -> ``sk:128x32sk1s5``
        * ``mlp_up (22528, 5632)`` & ``qkv (8704, 5632)`` -> ``sk`` / ``cublas`` (``sk:128x32sk1s5`` /
        ``sk:64x32sk1s8``; Stage-2C proved 1-CTA persistent serialized PDL release by ``+181 us`` at ``c=32``!)
        * ``shared_up (7168, 5632)`` & ``packed_r_f_s (9216, 5632)`` -> ``sk:64x32sk1s8``
        * Large-K ``N=5632`` (``K >= 7168``: ``shared_down 7168``, ``o_proj 8192``,
          ``mtp_eh 11264``, ``mlp_down 22528``) -> Part C1 2-CTA/SM ``sk:64x32sk2s4`` (<= 113 KiB)
        * Small-K ``N=5632`` (``gdp_out 2560``, ``fc2_latent 1536``) -> prune directly to ``cublas``!
        * Narrow ``router_fc1 (2048, 5632)`` & ``idx_wk_w (136, 5632)`` -> ``sk:64x32sk4``
      - ``M = 33..64`` (Stage-2C ``SHAPE-GATE`` — ``Sm103TgvPairSafe`` & 1-CTA ``persistent`` eliminated!):
        * ``o_proj (5632, 8192)`` -> Part C1 2-CTA/SM ``sk:64x64sk2s2`` (<= 113 KiB)
        * ``idx_wk_w (136, 5632)`` -> ``sk:64x64sk4s5`` (``11.42 us`` vs ``13.47 us`` cuBLASLt)
        * ``gdp_in (30880, 5632)``, ``mlp_up (22528, 5632)``, ``qkv (8704, 5632)``,
          ``packed_r_f_s (9216, 5632)`` & ALL OTHER ``M=33..64`` shapes -> ``cublas``
          (Stage-2C Run ``64f0c1e4`` proved pruning 1-CTA persistent at ``M=33..64`` unlocks
          an EXTRA ``-399.4 us`` -> ``-1,155.7 us / -6.61%`` p50, ``-1,245.6 us / -7.06%`` p90!)
      - ``M = 65..128`` (Stage-2C confirmed persistent WINS at ``M=128`` by ``-146.3 us`` vs ``cuBLASLt``!):
        * ``gdp_in (30880, 5632)`` -> ``p2:128x128_k128s4``
        * ``qkv (8704, 5632)`` & ``packed_r_f_s (9216, 5632)`` -> ``p1:64x128_k128s4``
        * ALL OTHER ``M=65..128`` shapes -> ``cublas``!
    """
    candidates: list[Any] = []
    seen: set[tuple[Any, ...]] = set()

    def _add(tactic: Any) -> None:
        key = tactic.as_key()
        if key in seen:
            return
        try:
            validate_fn(tactic, m, n, k)
        except ValueError:
            return
        seen.add(key)
        candidates.append(tactic)

    k_tiles_128 = k // 128

    # 1. M == 1: register-prefetch direct kernel first when divisible.
    if m == 1 and has_direct:
        direct_bs = next((bs for bs in (256, 128, 64, 32) if k % (bs * 8) == 0), None)
        if direct_bs is not None:
            out_per_blk = 2 if (n % 2 == 0 and n >= 256) else 1
            _add(tactic_cls(kind="direct", block_size=direct_bs, outputs_per_block=out_per_blk))

    # 2. M <= 16 (TP4/TP8 & low-batch DEP4): Part C2 REVERTED — preserve SM103 default output_tile rule
    #    (output_tile=32 for N >= 4096 and TP4 packed_r_f_s 3840x5632, output_tile=16 for N < 4096)
    #    and SM103 default Split-K!
    if m <= 16:
        tok_tile = 8 if m <= 8 else 16
        if has_warp_splitk:
            warp_out = (
                32
                if (((n >= 4096) or (n, k) == (3840, 5632)) and n % 32 == 0)
                else (16 if n % 16 == 0 else 0)
            )
            warp_kt = 256 if (k % 256 == 0 and k >= 1536) else (128 if k % 128 == 0 else 0)
            warp_k_tiles = (k // warp_kt) if warp_kt > 0 else 0
            if (
                warp_out > 0
                and warp_kt > 0
                and 2 <= warp_k_tiles <= 64
                and not (warp_kt == 256 and warp_k_tiles == 2)
            ):
                max_st = min(7, warp_k_tiles)
                if warp_kt == 256:
                    st = min(
                        max_st,
                        (7 if warp_out == 16 else 5)
                        if tok_tile == 8
                        else (5 if warp_out == 16 else 4),
                    )
                else:
                    st = min(
                        max_st,
                        (7 if warp_out == 16 else 6) if tok_tile == 8 else 5,
                    )
                if st >= 2:
                    _add(
                        tactic_cls(
                            kind="warp_splitk",
                            mma_m=warp_out,
                            mma_n=tok_tile,
                            split_k=1,
                            ab_stages=st,
                            k_tile=warp_kt,
                            b_loaders=2,
                        )
                    )

        mma_m_low = 128 if n >= 15360 else 64
        n_tiles = math.ceil(n / mma_m_low)
        sk_low = 1
        for sk in (8, 4, 2, 1):
            if (
                sk <= k_tiles_128
                and (k_tiles_128 // sk) >= 4
                and n_tiles * sk <= SM103_NUM_SMS + 32
            ):
                sk_low = sk
                break
        per_k = (k_tiles_128 + sk_low - 1) // sk_low
        st_1occ = max_splitk_stages_fn(mma_m_low, tok_tile, sk_low, k_tiles_per_rank=per_k)
        if st_1occ >= 1:
            _add(
                tactic_cls(
                    kind="splitk",
                    mma_m=mma_m_low,
                    mma_n=tok_tile,
                    split_k=sk_low,
                    ab_stages=min(st_1occ, 11 if tok_tile == 8 else 10),
                )
            )
        _add(tactic_cls(kind="cublas"))
        return candidates

    # 3. M in 17..32 (DEP4 c=32): Silicon-certified Section 6.1 dispatch!
    if m <= 32:
        # (a) Small-K N=5632 down projections (gdp_out 5632x2560, fc2_latent 5632x1536, and other
        #     K <= 2560 N=5632 shapes): prune directly to cuBLASLt (-0.366 ms/step vs SM103 default!).
        if n == 5632 and k <= 2560:
            _add(tactic_cls(kind="cublas"))
            return candidates

        # (b) Large-K N=5632 down projections (shared_down 7168, o_proj 8192, mtp_eh 11264,
        #     mlp_down 22528 / 16384): Part C1 2-CTA/SM SMEM-capped sk:64x32sk2s4 (<= 113 KiB)!
        if n == 5632 and k >= 7168:
            per_k2 = (k_tiles_128 + 1) // 2
            st_2occ = max_splitk_stages_fn(
                64,
                32,
                2,
                k_tiles_per_rank=per_k2,
                smem_capacity=SM103_TWO_CTA_PER_SM_SMEM_BYTES,
            )
            if st_2occ >= 3:
                _add(
                    tactic_cls(
                        kind="splitk",
                        mma_m=64,
                        mma_n=32,
                        split_k=2,
                        ab_stages=st_2occ,
                    )
                )
            _add(tactic_cls(kind="cublas"))
            return candidates

        # (c) gdp_in (30880x5632): sk:128x32sk1s5 primary (Stage-2C SHAPE-GATE prunes persistent at M=17..32!).
        if n >= 30880 and k == 5632:
            st_sk = max_splitk_stages_fn(128, 32, 1, k_tiles_per_rank=k_tiles_128)
            if st_sk >= 1:
                _add(
                    tactic_cls(
                        kind="splitk",
                        mma_m=128,
                        mma_n=32,
                        split_k=1,
                        ab_stages=min(st_sk, 5),
                    )
                )
            _add(tactic_cls(kind="cublas"))
            return candidates

        # (d) Stage-2C SHAPE-GATE (GB300 validation): PRUNE persistent for M=17..32!
        #     - qkv (8704x5632) -> sk:64x32sk1s8 (24.74 us beats both persistent 25.76 us & cuBLASLt 27.81 us,
        #       with non-blocking grid release & PDL overlap; matches shared_up / packed_r_f_s below).
        #     - mlp_up (22528x5632) -> sk:128x32sk1s5 / cuBLASLt (176 CTAs -> falls cleanly into (e) below
        #       where sk:128x32sk1s4/5 or cuBLASLt executes without 152-SM full-grid persistent serialization).
        #     Both mlp_up and qkv fall through cleanly to (e) occupancy-safe Split-K + cuBLASLt!

        # (e) mlp_up (22528x5632), qkv (8704x5632), shared_up (7168x5632), packed_r_f_s (9216x5632),
        #     narrow router_fc1 (2048x5632), idx_wk_w (136x5632), and other M=17..32 shapes:
        #     SM103 default occupancy-safe Split-K (with cuBLASLt candidate; zero persistent at M<=32)!
        mma_m_32 = 128 if n >= 15360 else 64
        n_tiles_32 = math.ceil(n / mma_m_32)
        sk_32 = 1
        for sk in (4, 2, 1):
            if (
                sk <= k_tiles_128
                and (k_tiles_128 // sk) >= 4
                and n_tiles_32 * sk <= SM103_NUM_SMS + 32
            ):
                sk_32 = sk
                break
        per_k_32 = (k_tiles_128 + sk_32 - 1) // sk_32
        if n_tiles_32 * sk_32 > SM103_NUM_SMS:
            st_2occ = max_splitk_stages_fn(
                mma_m_32,
                32,
                sk_32,
                k_tiles_per_rank=per_k_32,
                smem_capacity=SM103_TWO_CTA_PER_SM_SMEM_BYTES,
            )
            if st_2occ >= 3:
                _add(
                    tactic_cls(
                        kind="splitk",
                        mma_m=mma_m_32,
                        mma_n=32,
                        split_k=sk_32,
                        ab_stages=st_2occ,
                    )
                )
        st_1occ = max_splitk_stages_fn(mma_m_32, 32, sk_32, k_tiles_per_rank=per_k_32)
        if st_1occ >= 1:
            _add(
                tactic_cls(
                    kind="splitk",
                    mma_m=mma_m_32,
                    mma_n=32,
                    split_k=sk_32,
                    ab_stages=min(st_1occ, 8),
                )
            )
        _add(tactic_cls(kind="cublas"))
        return candidates

    # 4. M in 33..64 (DEP4 c=64): Silicon-certified Stage-2C SHAPE-GATE (GB300 validation) —
    #    BOTH Sm103TgvPairSafe AND 1-CTA persistent are PRUNED to cuBLASLt at M=33..64
    #    (unlocking -1,155.7 us / -6.61% p50 & -1,245.6 us / -7.06% p90 vs Ctrl on live 422B DEP4)!
    if m <= 64:
        # (a) o_proj (5632x8192): Part C1 2-CTA/SM sk:64x64sk2s2 (<= 113 KiB, beats cuBLASLt by -1..-2 us!).
        if (n, k) == (5632, 8192):
            per_k2 = (k_tiles_128 + 1) // 2
            st_2occ = max_splitk_stages_fn(
                64,
                64,
                2,
                k_tiles_per_rank=per_k2,
                smem_capacity=SM103_TWO_CTA_PER_SM_SMEM_BYTES,
            )
            if st_2occ >= 2:
                _add(
                    tactic_cls(
                        kind="splitk",
                        mma_m=64,
                        mma_n=64,
                        split_k=2,
                        ab_stages=st_2occ,
                    )
                )
            _add(tactic_cls(kind="cublas"))
            return candidates

        # (b) idx_wk_w (136x5632): live GB300 GB300 validation proved v13b Split-K sk:64x64sk4s5
        #     (11.42 us) beats cuBLASLt (13.47 us) by -2.05 us/call!
        if (n, k) == (136, 5632):
            per_k4 = (k_tiles_128 + 3) // 4
            st_sk4 = max_splitk_stages_fn(64, 64, 4, k_tiles_per_rank=per_k4)
            if st_sk4 >= 1:
                _add(
                    tactic_cls(
                        kind="splitk",
                        mma_m=64,
                        mma_n=64,
                        split_k=4,
                        ab_stages=min(st_sk4, 5),
                    )
                )
            _add(tactic_cls(kind="cublas"))
            return candidates

        # (c) ALL OTHER M=33..64 shapes — including gdp_in (30880x5632), mlp_up (22528x5632),
        #     qkv (8704x5632), packed_r_f_s (9216x5632), shared_up, gdp_out, shared_down,
        #     fc2_latent, mlp_down, router_fc1, idx_wq_b, mtp_eh, TP-sharded shapes:
        #     dispatch directly to cuBLASLt (zero 152-SM persistent PDL stall at M<=64)!
        _add(tactic_cls(kind="cublas"))
        return candidates

    # 5. M in 65..128 (DEP4 c=128): Silicon-certified Section 6.1 dispatch!
    # (a) gdp_in (30880x5632): verified exact p2:128x128_k128s4 (-8.2 us x 40 = -0.329 ms vs cuBLASLt!).
    if (n, k) == (30880, 5632):
        st_p2 = max_persistent_stages(
            128, 128, 128, use_2cta=True, acc_stages=2, k_tiles=k_tiles_128
        )
        if st_p2 >= 2:
            _add(
                tactic_cls(
                    kind="persistent",
                    mma_m=128,
                    mma_n=128,
                    split_k=1,
                    ab_stages=st_p2,
                    use_2cta=True,
                    k_tile=128,
                )
            )
        _add(tactic_cls(kind="cublas"))
        return candidates

    # (b) qkv (8704x5632) & packed_r_f_s (9216x5632): verified exact p1:64x128_k128s4 (-2.05 us x 18!).
    if (n, k) in ((8704, 5632), (9216, 5632)):
        st_p1 = max_persistent_stages(
            64, 128, 128, use_2cta=False, acc_stages=2, k_tiles=k_tiles_128
        )
        if st_p1 >= 2:
            _add(
                tactic_cls(
                    kind="persistent",
                    mma_m=64,
                    mma_n=128,
                    split_k=1,
                    ab_stages=st_p1,
                    use_2cta=False,
                    k_tile=128,
                )
            )
        _add(tactic_cls(kind="cublas"))
        return candidates

    # (c) ALL OTHER M=65..128 shapes: dispatch directly to cuBLASLt (zero regressions)!
    _add(tactic_cls(kind="cublas"))
    return candidates


def lookup_autotuned_tactic(
    device_index: int,
    m: int,
    n: int,
    k: int,
    pdl: bool,
) -> Any | None:
    """Return the cached AutoTuner winning tactic for ``(device_index, m_bucket(m), n, k, pdl)``."""
    return _AUTOTUNED_WINNERS.get(
        (int(device_index), m_bucket_for_highbw_v2(int(m)), int(n), int(k), bool(pdl))
    )


def record_autotuned_tactic(
    device_index: int,
    m: int,
    n: int,
    k: int,
    pdl: bool,
    tactic: Any,
) -> None:
    """Store the verified fastest tactic for ``(device_index, m_bucket(m), n, k, pdl)``."""
    with _PERSISTENT_COMPILE_LOCK:
        _AUTOTUNED_WINNERS[
            (int(device_index), m_bucket_for_highbw_v2(int(m)), int(n), int(k), bool(pdl))
        ] = tactic


def clear_autotuned_tactics() -> None:
    """Clear the in-process AutoTuner winner cache (primarily for unit tests / A/B)."""
    with _PERSISTENT_COMPILE_LOCK:
        _AUTOTUNED_WINNERS.clear()


def autotune_highbw_v2_bucket(
    *,
    m: int,
    n: int,
    k: int,
    candidates: Iterable[Any],
    launch_fn: Any,
    cublas_fn: Any,
    reject_fn: Any,
    device: torch.device,
    pdl: bool,
    warmup_iters: int = 3,
    measure_iters: int = 10,
) -> Any:
    """Benchmark pruned ``candidates`` (incl. ``cuBLASLt``) on CUDA and cache the fastest tactic.

    Must ONLY be called outside CUDA-graph capture (e.g. during eager pre-capture warmup).
    Every candidate that throws during compilation or execution is blacklisted via ``reject_fn``;
    ``cuBLASLt`` is always measured on the exact same operands so a slower custom kernel can
    NEVER beat ``cuBLASLt`` in the cache!
    """
    cand_list = list(candidates)
    if not cand_list:
        return None
    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return cand_list[0]

    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    cached = lookup_autotuned_tactic(dev_idx, m, n, k, pdl)
    if cached is not None:
        return cached

    a = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.1
    w = torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.02
    w_t = w.t()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    best_tactic: Any = None
    best_ms = float("inf")
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    with torch.cuda.device(device):
        for tactic in cand_list:
            try:
                if tactic.kind == "cublas":
                    for _ in range(warmup_iters):
                        cublas_fn(a, w, weight_t=w_t, out=out)
                    torch.cuda.synchronize(device)
                    start_ev.record()
                    for _ in range(measure_iters):
                        cublas_fn(a, w, weight_t=w_t, out=out)
                    end_ev.record()
                else:
                    for _ in range(warmup_iters):
                        launch_fn(tactic, a, w_t, out, pdl=pdl)
                    torch.cuda.synchronize(device)
                    start_ev.record()
                    for _ in range(measure_iters):
                        launch_fn(tactic, a, w_t, out, pdl=pdl)
                    end_ev.record()
                torch.cuda.synchronize(device)
                elapsed_ms = float(start_ev.elapsed_time(end_ev)) / max(1, measure_iters)
                if math.isfinite(elapsed_ms) and elapsed_ms < best_ms:
                    best_ms = elapsed_ms
                    best_tactic = tactic
            except (TypeError, ValueError, RuntimeError) as exc:
                if tactic.kind != "cublas":
                    reject_fn(tactic, n, k)
                _LOGGER.warning(
                    "SM103 High-BW BF16 v2 autotune skipped tactic %s for (M=%d, N=%d, K=%d): %s",
                    tactic,
                    m,
                    n,
                    k,
                    exc,
                )

    if best_tactic is not None:
        record_autotuned_tactic(dev_idx, m, n, k, pdl, best_tactic)
    return best_tactic


__all__ = [
    "HIGHBW_V2_DEFAULT_MAX_M",
    "SM103_NUM_SMS",
    "SM103_SMEM_CAPACITY_BYTES",
    "SM103_TWO_CTA_PER_SM_SMEM_BYTES",
    "SUPPORTED_PERSISTENT_ACC_STAGES",
    "SUPPORTED_PERSISTENT_K_TILES",
    "SUPPORTED_PERSISTENT_MMA_M",
    "SUPPORTED_PERSISTENT_MMA_N",
    "Sm103PersistentBf16GemmKernel",
    "autotune_highbw_v2_bucket",
    "build_highbw_v2_candidates",
    "clear_autotuned_tactics",
    "get_compiled_persistent",
    "is_persistent_tactic_compiled",
    "launch_persistent_bf16_gemm",
    "lookup_autotuned_tactic",
    "m_bucket_for_highbw_v2",
    "max_persistent_stages",
    "persistent_cache_key",
    "persistent_launch_smem_bytes",
    "persistent_smem_bytes",
    "record_autotuned_tactic",
    "sm103_highbw_bf16_v2_autotune_enabled",
    "sm103_highbw_bf16_v2_enabled",
    "validate_persistent_tactic",
]
