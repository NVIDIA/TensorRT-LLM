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
"""Low-M SM103 CuTe-DSL BF16 GEMM kernels & tactic planner for Mistral 5 Flash (SM103).

Computes ``out = a @ weight.T`` for row-major ``a [M, K]`` and row-major ``weight [N, K]``
(or column-major ``weight_t [K, N]``), BF16 input/output with FP32 accumulation, tailored
specifically to NVIDIA GB300 (``sm_103``, 152 SMs, 8 TB/s HBM3e) and Mistral 5 Flash's
exact unquantized BF16 dense projections across TEP2/4/8 and DEP4/8/16 for ``1 <= M <= 64``:

- **40 GDP layers**: ``gdp_in`` (``K=5632, N=30880/tp`` -> ``3860, 7720, 15440, 30880``)
  and ``gdp_out`` (``K=2560/tp`` -> ``320, 640, 1280, 2560``, ``N=5632``).
- **12 main + 3 MTP DSA attention layers**: ``qkv`` (``K=5632, N=8192/tp + 512`` ->
  ``1536, 2560, 4608, 8704``), ``o_proj`` (``K=8192/tp`` -> ``1024, 2048, 4096, 8192``,
  ``N=5632``), and DSA indexer ``wq_b`` (``1024 x 5632``) & packed ``wk_w`` (``136 x 5632``).
- **36 main + 3 MTP MoE dense projections**: ``shared_up`` (``K=5632, N=7168/tp`` or
  ``14336/tp``), ``shared_down`` (``K=7168/tp, N=5632``), TEP concatenated
  ``[shared_down, fc2_latent_shard]`` (``K=8704/tp, N=5632``), standalone ``router``
  (``512 x 5632``) & ``fc1_latent`` (``1536 x 5632``), packed ``router+fc1_latent``
  (``2048 x 5632``), and ``fc2_latent`` (``5632 x 1536``).
- **4 dense MLP blocks**: ``mlp_up`` (``K=5632, N=22528/tp`` or ``32768/tp``) and
  ``mlp_down`` (``K=22528/tp`` or ``16384/tp``, ``N=5632``).
- **3 MTP draft projections**: ``mtp_eh_proj`` full (``N=5632, K=11264``), K-sharded
  (``N=5632, K=11264/tp`` -> ``5632, 2816, 1408``), and N-sharded
  (``N=5632/tp`` -> ``2816, 1408, 704``, ``K=11264``).

Three CuTe-DSL kernel families are unified under one zero-cross-family, CUDA-graph-safe
dispatcher:

1. **``direct``** (``flashinfer.gemm.kernels.dense_bf16_gemm_direct.run_direct_dense``):
   SIMT whole-K register-prefetch kernel for ``M <= 4`` on narrow/medium shapes where
   ``K`` is divisible by ``block_size * 8`` and ``N`` is divisible by ``outputs_per_block``.
2. **``splitk``** (:class:`Sm103SwapAbSplitKGemmKernel`, self-contained SM103 CuTe-DSL):
   Warp-specialized swap-AB ``tcgen05.mma`` (1-CTA ``cta_group::1``) with front-heavy
   cluster split-K across ``split_k in {1, 2, 4, 8}`` reduced in-kernel via 1-way
   bank-conflict-free DSMEM ``st.async.v4`` + ``ld.shared.v4`` + Blackwell ``FADD2``
   (zero second launch, zero ``TRYWAIT``/``NANOSLEEP``, exact dynamic SMEM sizing,
   ``EVICT_FIRST`` weight TMA hint, power-of-two tiles ``mma_m in {64, 128}``,
   ``mma_n in {8, 16, 32, 64}``, full PDL support, serves arbitrary ``K % 128 == 0``
   without requiring ``(K // 128) % split_k == 0``!).
3. **``tgv``** (:class:`Sm103TgvPairSafeGemmKernel`, subclassing FlashInfer's
   ``TgvGemmCuteExtKernel``): 1-CTA or pair-synchronized 2-CTA ``tcgen05.mma`` TGV GEMM
   with cluster-barrier-guarded 2-CTA TMEM deallocation (preventing SM CGA peer-exit faults
   on ``use_2cta=True``) for wider ``N`` / higher ``M in (32, 64]`` regimes.

GB300 / CuTe-DSL 4.8.0 safety guarantees:
- Zero ``@cute.struct`` definitions anywhere (especially never inside ``__init__``).
- Strict power-of-two tile dimensions everywhere (``mma_m in {64, 128}``,
  ``mma_n in {8, 16, 32, 64}``, ``cta_k = 128``, ``split_k in {1, 2, 4, 8}``).
- Every multi-instruction inline PTX helper with outputs uses explicit early-clobber
  constraints (``=&r`` / ``=&f``).
- Zero host synchronizations and zero per-call dynamic allocations inside compiled kernel
  launches; compiled callables are cached ahead of CUDA-graph capture via warmup.
- Clean fallback to ``torch.ops.trtllm.cublas_mm`` (CUDA) or ``F.linear`` (CPU) whenever
  ``sm103_lowm_bf16``, ``M > max_m``, ``K % 128 != 0`` (e.g. TP8
  ``gdp_out`` ``K=320`` or TP8 ``tep_down_concat`` ``K=1088``), non-BF16, non-contiguous,
  unaligned (``data_ptr() % 32 != 0``), or non-SM100+/SM103 hardware.
- **ZERO cross-family imports** (never imports ``kimi_k31`` or any sibling model family).
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import logging
import math
import os
import threading
from collections.abc import Iterable, Mapping
from typing import Any

import torch
import torch.nn.functional as F

from .highbw_bf16_v2 import HIGHBW_V2_DEFAULT_MAX_M as HIGHBW_V2_DEFAULT_MAX_M
from .highbw_bf16_v2 import SM103_TWO_CTA_PER_SM_SMEM_BYTES as SM103_TWO_CTA_PER_SM_SMEM_BYTES
from .highbw_bf16_v2 import SUPPORTED_PERSISTENT_ACC_STAGES as SUPPORTED_PERSISTENT_ACC_STAGES
from .highbw_bf16_v2 import SUPPORTED_PERSISTENT_K_TILES as SUPPORTED_PERSISTENT_K_TILES
from .highbw_bf16_v2 import SUPPORTED_PERSISTENT_MMA_M as SUPPORTED_PERSISTENT_MMA_M
from .highbw_bf16_v2 import SUPPORTED_PERSISTENT_MMA_N as SUPPORTED_PERSISTENT_MMA_N
from .highbw_bf16_v2 import Sm103PersistentBf16GemmKernel as Sm103PersistentBf16GemmKernel
from .highbw_bf16_v2 import (
    autotune_highbw_v2_bucket,
    build_highbw_v2_candidates,
    is_persistent_tactic_compiled,
    launch_persistent_bf16_gemm,
)
from .highbw_bf16_v2 import clear_autotuned_tactics as clear_autotuned_tactics
from .highbw_bf16_v2 import lookup_autotuned_tactic as lookup_autotuned_tactic
from .highbw_bf16_v2 import m_bucket_for_highbw_v2 as m_bucket_for_highbw_v2
from .highbw_bf16_v2 import max_persistent_stages as max_persistent_stages
from .highbw_bf16_v2 import persistent_launch_smem_bytes as persistent_launch_smem_bytes
from .highbw_bf16_v2 import persistent_smem_bytes as persistent_smem_bytes
from .highbw_bf16_v2 import record_autotuned_tactic as record_autotuned_tactic
from .highbw_bf16_v2 import (
    sm103_highbw_bf16_v2_autotune_enabled as sm103_highbw_bf16_v2_autotune_enabled,
)
from .highbw_bf16_v2 import sm103_highbw_bf16_v2_enabled as sm103_highbw_bf16_v2_enabled
from .highbw_bf16_v2 import validate_persistent_tactic as validate_persistent_tactic

_LOGGER = logging.getLogger(__name__)

try:
    import cuda.bindings.driver as _cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass import Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cute import experimental as cute_ext
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.cute.runtime import from_dlpack, make_fake_stream
    from cutlass.cutlass_dsl import T, dsl_user_op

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
    llvm = None  # type: ignore[assignment]
    cute_ext = None  # type: ignore[assignment]
    cpasync = None  # type: ignore[assignment]
    tcgen05 = None  # type: ignore[assignment]
    from_dlpack = None  # type: ignore[assignment]
    make_fake_stream = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _LayoutEnum = None  # type: ignore[assignment]

    def dsl_user_op(fn):  # type: ignore[misc]
        return fn

    _HAS_CUTEDSL = False

try:
    from flashinfer.gemm.kernels import dense_bf16_gemm_direct as _fi_direct
    from flashinfer.gemm.kernels import tgv_gemm_cute_ext as _fi_tgv

    _HAS_FLASHINFER_GEMM = True
except ImportError:  # pragma: no cover - CPU-only environments without flashinfer
    _fi_direct = None  # type: ignore[assignment]
    _fi_tgv = None  # type: ignore[assignment]
    _HAS_FLASHINFER_GEMM = False

try:
    from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as _fi_warp_splitk

    _HAS_FLASHINFER_WARP_SPLITK = callable(getattr(_fi_warp_splitk, "run_warp_splitk_dense", None))
except ImportError:  # pragma: no cover - older FlashInfer builds without warp_splitk
    _fi_warp_splitk = None  # type: ignore[assignment]
    _HAS_FLASHINFER_WARP_SPLITK = False


# ===========================================================================
# Environment toggles & SM103 hardware constants
# ===========================================================================

#: Master kill-switch for SM103 low-M CuTe-DSL BF16 dense GEMMs (default ON: "1").
#: Set ``sm103_lowm_bf16`` to route every call back to ``cublas_mm``.

#: SM103 lossless BF16 extended tactic coverage toggle (default ON: "1"; rollback: "0").
#: Enables SM103-tuned extended tactics (including FlashInfer ``warp_splitk`` where available
#: and tuned split-K/direct tactics for dense MLP ``(22528, 5632)``/``(5632, 22528)``, DEP4
#: ``gdp_in (30880, 5632)``, ``(5632, 5632)``, ``fc1_latent``/``fc2_latent``, ``qkv``,
#: ``shared_up``, and TP4/TP8 sharded projections) plus eager pre-capture warmup covering
#: transposed/leading-dim variants. Set ``0`` for instant rollback to baseline B4-GEMM tactics.

#: Optional upper bound override on token count ``M`` served by low-M kernels (default 64).

#: Optional PDL toggle scoped to SM103 low-M BF16 GEMMs (also respects ``TRTLLM_ENABLE_PDL``).

#: Live-calibrated GB300 cuBLASLt shape pruning toggle (default ON: "1"; rollback: "0").
#: CG-timed 256 MiB L2-flushed GB300 measurements atop ``SM103 default`` (Run ``2c421bd1`` / Job
#: ``1412489``) proved ``warp_splitk`` already ties or BEATS ``cublas_mm`` by up to 2.0 us/call
#: across ``M <= 16``, whereas ``splitk:64x32`` loses to ``cublas_mm`` by 2.1-4.1 us/call strictly
#: for ``M >= 17`` (e.g. ``M=32``). Pruning is therefore tightened strictly to ``min_m = 17`` so
#: ``M <= 16`` NEVER loses ``warp_splitk``! Set ``0`` for clean A-B-A isolation.

#: Mapping ``(N, K) -> min_m`` of live-measured GB300 shapes where ``cublas_mm`` beats
#: ``low_m_bf16`` strictly in the ``M >= 17`` (``splitk:64x32``) regime when
#: ``sm103_lowm_bf16`` (NEVER prunes ``M <= 16``!).
ML5_SM103_LOWM_CUBLAS_PRUNED_SHAPES: dict[tuple[int, int], int] = {
    (
        2560,
        5632,
    ): 17,  # TP4 qkv:      cuBLASLt 15.30 vs splitk 19.33 us (-4.03 us) at M>=17; M<=16 keeps direct/wsk
    (
        5632,
        2048,
    ): 17,  # TP4 o_proj:   cuBLASLt 13.18 vs splitk 17.28 us (-4.10 us) at M>=17; M<=16 keeps direct/wsk
    (
        5632,
        2176,
    ): 17,  # TP4 down_cat: cuBLASLt 13.18 vs splitk 17.28 us (-4.10 us) at M>=17; M<=16 keeps wsk
    (
        5632,
        2816,
    ): 17,  # TP4 mtp_eh:   cuBLASLt 15.20 vs splitk 19.33 us (-4.13 us) at M>=17; M<=16 keeps direct/wsk (-2 us!)
    (
        2816,
        5632,
    ): 17,  # TP4 mlp_up:   cuBLASLt 17.25 vs splitk 19.33 us (-2.08 us) at M>=17; M<=16 keeps direct/wsk
}

#: Default maximum token count routed to low-M SM103 BF16 GEMMs (decode & verify M <= 64).
DEFAULT_MAX_M = 64

#: NVIDIA GB300 (``sm_103``) streaming multiprocessor count.
SM103_NUM_SMS = 152

#: Per-CTA dynamic shared-memory capacity on SM100 / SM103 (227 KiB = 232,448 B).
SM103_SMEM_CAPACITY_BYTES = 232448

#: K-tile extent of Blackwell ``tcgen05.mma`` BF16 swap-AB kernels.
_CTA_K = 128

#: Strict power-of-two kernel-M (output-N) tiles.
SUPPORTED_MMA_M: tuple[int, ...] = (64, 128)

#: Strict power-of-two kernel-N (token-M) tiles covering ``1 <= M <= 64``.
SUPPORTED_MMA_N: tuple[int, ...] = (8, 16, 32, 64)

#: Strict power-of-two cluster split-K sizes (``split_k = 1`` elides DSMEM reduction).
SUPPORTED_SPLIT_K: tuple[int, ...] = (1, 2, 4, 8)

#: Power-of-two warp split-K tile sets (FlashInfer ``dense_bf16_gemm_warp_splitk``).
SUPPORTED_WARP_OUTPUT_TILES: tuple[int, ...] = (16, 32)
SUPPORTED_WARP_TOKEN_TILES: tuple[int, ...] = (8, 16)
SUPPORTED_WARP_K_TILES: tuple[int, ...] = (128, 256)
SUPPORTED_WARP_B_LOADERS: tuple[int, ...] = (1, 2)
_WARP_SPLITK_MAX_M = 16
#: FlashInfer ``dense_bf16_gemm_warp_splitk.validate_inputs`` hard upper bound on K tiles
#: (``K <= 64 * k_tile``, i.e. ``<= 16384`` for ``k_tile=256`` and ``<= 8192`` for ``k_tile=128``).
_WARP_SPLITK_MAX_K_TILES = 64
#: Proven live-certified upper bound on ``warp_splitk`` pipeline stages for SM103 GB300
#: (FlashInfer ``dense_bf16_gemm_warp_splitk`` also enforces ``min_stages <= stages <= min(16, k // k_tile)``).
_WARP_SPLITK_MAX_STAGES = 7

#: Power-of-two direct-kernel block sizes (16-byte vector width = 8 BF16 elements/lane).
_DIRECT_VECTOR_WIDTH = 8
_SUPPORTED_DIRECT_BLOCK_SIZES: tuple[int, ...] = (32, 64, 128, 256)
_SUPPORTED_DIRECT_OUTPUTS: tuple[int, ...] = (1, 2, 4)
_DIRECT_MAX_M = 32

#: SMEM layout byte constants matching :class:`Sm103SwapAbSplitKGemmKernel`.
_AB_ELEMENT_BYTES = 2
_AB_BUFFER_ALIGN_BYTES = 1024
_FP32_BYTES = 4
_MAILBOX_ALIGN_BYTES = 128
_MBARRIER_BYTES = 8
_TMEM_POINTER_BYTES = 4
_MIN_AB_STAGES = 1
_MAX_AB_STAGES = 12

#: L2 eviction policy hint for streamed cold weights (CacheHintSm90::EVICT_FIRST).
_EVICT_FIRST = 0x12F0000000000000

#: Cluster rank owning the DSMEM reduction mailbox and global output store.
_OWNER_RANK = 0

#: Globally unique PTX local label counter for mbarrier spin loops.
_MBAR_WAIT_LABEL_ID = [0]

#: Registry of compiled kernel callables and lock for thread-safe warmup/init.
_COMPILED_DIRECT: dict[tuple[Any, ...], Any] = {}
_COMPILED_SPLITK: dict[tuple[Any, ...], Any] = {}
_COMPILED_TGV: dict[tuple[Any, ...], Any] = {}
_COMPILED_WARP_SPLITK: dict[tuple[Any, ...], Any] = {}
#: Defense-in-depth blacklist of ``(tactic, n, k)`` triples that failed validation or JIT compile
#: during warmup or first eager launch, so subsequent calls cleanly degrade to ``splitk``/``cublas_mm``.
_REJECTED_TACTICS: set[tuple[LowMBf16Tactic, int, int]] = set()
_COMPILE_LOCK = threading.Lock()


# ===========================================================================
# Environment & capability helpers
# ===========================================================================


def sm103_low_m_bf16_gemm_enabled() -> bool:
    """Return True (SM103 low-M BF16 CuTe-DSL GEMM is enabled)."""
    return True


def sm103_low_m_bf16_extended_enabled() -> bool:
    """Return True (extended M=1..128 low-M BF16 GEMM dispatch is enabled)."""
    return True


def sm103_low_m_bf16_cublas_prune_enabled() -> bool:
    """Return True (cuBLASLt-faster shapes are pruned from custom BF16 GEMM)."""
    return True


def is_low_m_bf16_cublas_pruned(
    m: int,
    n: int,
    k: int,
    *,
    cublas_prune: bool | None = None,
) -> bool:
    """Return True if ``(m, n, k)`` is pruned to ``cublas_mm`` per GB300 ``M >= 17`` calibration."""
    prune_on = (
        sm103_low_m_bf16_cublas_prune_enabled() if cublas_prune is None else bool(cublas_prune)
    )
    if not prune_on:
        return False
    min_m = ML5_SM103_LOWM_CUBLAS_PRUNED_SHAPES.get((int(n), int(k)))
    return min_m is not None and int(m) >= min_m


def sm103_low_m_bf16_max_m() -> int:
    """Return active max M threshold for low-M SM103 BF16 GEMM dispatch (128)."""
    return HIGHBW_V2_DEFAULT_MAX_M


_TRTLLM_ENABLE_PDL_DEFAULT: bool = os.environ.get("TRTLLM_ENABLE_PDL", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


def sm103_low_m_bf16_pdl_enabled() -> bool:
    """Return whether PDL is enabled via core TRTLLM_ENABLE_PDL (resolved once at import)."""
    return _TRTLLM_ENABLE_PDL_DEFAULT


@functools.lru_cache(maxsize=32)
def _device_is_sm10x_blackwell(device_index: int) -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(device_index)
    return major == 10 and minor in (0, 3)


def is_sm103_low_m_bf16_gemm_available(device: torch.device | int | None = None) -> bool:
    """Whether SM100/SM103 Blackwell CUDA hardware + CuTe-DSL runtime are available."""
    if not _HAS_CUTEDSL or not torch.cuda.is_available():
        return False
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    elif isinstance(device, torch.device):
        if device.type != "cuda":
            return False
        idx = 0 if device.index is None else int(device.index)
    else:
        return False
    return _device_is_sm10x_blackwell(idx)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _num_tmem_cols_for(cta_n: int) -> int:
    """Smallest valid ``tcgen05.alloc`` TMEM column count (power of 2 in [32, 512])."""
    return max(32, 1 << (cta_n - 1).bit_length())


# ===========================================================================
# Tactic dataclass, SMEM footprint & validation
# ===========================================================================


@dataclasses.dataclass(frozen=True)
class LowMBf16Tactic:
    """Immutable execution tactic for one SM103 low-M BF16 GEMM shape/batch bucket.

    Attributes:
        kind: One of ``"direct"``, ``"warp_splitk"``, ``"splitk"``, ``"tgv"``, or ``"cublas"``.
        mma_m: Output-N CTA tile (power of 2 in ``{64, 128}`` for ``splitk`` / ``tgv``;
            ``{16, 32}`` output tile for ``warp_splitk``).
        mma_n: Token-M CTA tile (power of 2 in ``{8, 16, 32, 64}`` for ``splitk`` / ``tgv``;
            ``{8, 16}`` token tile for ``warp_splitk``).
        split_k: Cluster split-K factor (power of 2 in ``{1, 2, 4, 8}`` for ``splitk``).
        ab_stages: Pipeline stage depth for TMA / ``cp.async`` A/B buffers.
        use_2cta: Whether ``tgv`` runs in pair-synchronized 2-CTA mode (``cluster=(2,1,1)``).
        block_size: Thread count per CTA for ``direct`` (power of 2 in ``{32, 64, 128, 256}``).
        outputs_per_block: Output columns per CTA for ``direct`` (``{1, 2, 4}``).
        k_tile: K tile width for ``warp_splitk`` (``{128, 256}``).
        b_loaders: Activation loader warp count for ``warp_splitk`` (``{1, 2}``).
    """

    kind: str
    mma_m: int = 0
    mma_n: int = 0
    split_k: int = 1
    ab_stages: int = 1
    use_2cta: bool = False
    block_size: int = 0
    outputs_per_block: int = 0
    k_tile: int = 0
    b_loaders: int = 0

    def as_key(self) -> tuple[Any, ...]:
        """Return a hashable canonical key uniquely identifying compiled kernels."""
        if self.kind == "direct":
            return (self.kind, self.block_size, self.outputs_per_block)
        if self.kind == "warp_splitk":
            return (
                self.kind,
                self.mma_m,
                self.mma_n,
                self.k_tile,
                self.ab_stages,
                self.b_loaders,
            )
        if self.kind == "splitk":
            return (self.kind, self.mma_m, self.mma_n, self.split_k, self.ab_stages)
        if self.kind == "tgv":
            return (self.kind, self.mma_m, self.mma_n, self.ab_stages, self.use_2cta)
        if self.kind == "persistent":
            cta_k = self.k_tile if self.k_tile > 0 else _CTA_K
            return (self.kind, self.mma_m, self.mma_n, cta_k, self.ab_stages, self.use_2cta)
        return ("cublas",)


def _t_direct(block_size: int, outputs_per_block: int) -> LowMBf16Tactic:
    return LowMBf16Tactic(
        kind="direct",
        block_size=block_size,
        outputs_per_block=outputs_per_block,
    )


def _t_warp_splitk(
    output_tile: int,
    token_tile: int,
    k_tile: int,
    stages: int,
    b_loaders: int,
) -> LowMBf16Tactic:
    return LowMBf16Tactic(
        kind="warp_splitk",
        mma_m=output_tile,
        mma_n=token_tile,
        split_k=1,
        ab_stages=stages,
        k_tile=k_tile,
        b_loaders=b_loaders,
    )


def _t_splitk(mma_m: int, mma_n: int, split_k: int, ab_stages: int) -> LowMBf16Tactic:
    return LowMBf16Tactic(
        kind="splitk",
        mma_m=mma_m,
        mma_n=mma_n,
        split_k=split_k,
        ab_stages=ab_stages,
    )


def _t_tgv(cta_m: int, cta_n: int, ab_stages: int, use_2cta: bool = True) -> LowMBf16Tactic:
    return LowMBf16Tactic(
        kind="tgv",
        mma_m=cta_m,
        mma_n=cta_n,
        split_k=1,
        ab_stages=ab_stages,
        use_2cta=use_2cta,
    )


def _t_persistent(
    cta_m: int,
    cta_n: int,
    k_tile: int,
    ab_stages: int,
    use_2cta: bool = False,
) -> LowMBf16Tactic:
    return LowMBf16Tactic(
        kind="persistent",
        mma_m=cta_m,
        mma_n=cta_n,
        split_k=1,
        ab_stages=ab_stages,
        use_2cta=use_2cta,
        k_tile=k_tile,
    )


_T_CUBLAS = LowMBf16Tactic(kind="cublas")


def splitk_smem_bytes(mma_m: int, mma_n: int, split_k: int, ab_stages: int) -> int:
    """Exact dynamic SMEM footprint matching :meth:`Sm103SwapAbSplitKGemmKernel.kernel`."""
    cursor = (
        _align_up(mma_m * _CTA_K * _AB_ELEMENT_BYTES * ab_stages, _AB_BUFFER_ALIGN_BYTES)
        + mma_n * _CTA_K * _AB_ELEMENT_BYTES * ab_stages
    )
    cursor = _align_up(cursor, _MBARRIER_BYTES)
    # 2 * ab_stages (bar_full, bar_empty) + 2 (bar_mma_epilog, bar_tmem_alloc).
    cursor += (2 * ab_stages + 2) * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES) + _TMEM_POINTER_BYTES
    if split_k == 1:
        return cursor
    return (
        _align_up(
            _align_up(cursor, _MAILBOX_ALIGN_BYTES) + (split_k - 1) * mma_m * mma_n * _FP32_BYTES,
            _MBARRIER_BYTES,
        )
        + _MBARRIER_BYTES
    )


def splitk_launch_smem_bytes(
    mma_m: int,
    mma_n: int,
    split_k: int,
    ab_stages: int,
    *,
    smem_capacity: int = SM103_SMEM_CAPACITY_BYTES,
) -> int:
    """Dynamic SMEM requested at launch (1 KiB aligned + 1 KiB headroom, capped to SM103)."""
    raw = splitk_smem_bytes(mma_m, mma_n, split_k, ab_stages)
    return min(_align_up(raw, 1024) + 1024, smem_capacity)


def _tgv_smem_bytes(cta_m: int, cta_n: int, ab_stages: int, use_2cta: bool) -> int:
    """Conservative SMEM estimate for :class:`Sm103TgvPairSafeGemmKernel`."""
    b_cols = cta_n // 2 if use_2cta else cta_n
    cursor = (
        _align_up(cta_m * _CTA_K * _AB_ELEMENT_BYTES * ab_stages, _AB_BUFFER_ALIGN_BYTES)
        + b_cols * _CTA_K * _AB_ELEMENT_BYTES * ab_stages
    )
    cursor = _align_up(cursor, _MBARRIER_BYTES) + (2 * ab_stages + 3) * _MBARRIER_BYTES
    return _align_up(cursor, _TMEM_POINTER_BYTES) + _TMEM_POINTER_BYTES


def _max_splitk_stages(
    mma_m: int,
    mma_n: int,
    split_k: int,
    *,
    k_tiles_per_rank: int | None = None,
    smem_capacity: int = SM103_SMEM_CAPACITY_BYTES,
) -> int:
    cap = (
        _MAX_AB_STAGES
        if k_tiles_per_rank is None
        else min(_MAX_AB_STAGES, max(1, k_tiles_per_rank))
    )
    for st in range(cap, 0, -1):
        if splitk_smem_bytes(mma_m, mma_n, split_k, st) + 1024 <= smem_capacity:
            return st
    return 0


def _direct_rows_per_block(m: int) -> int:
    if m <= 8:
        return m
    return next(rows for rows in (8, 4, 2, 1) if m % rows == 0)


def validate_low_m_tactic(
    tactic: LowMBf16Tactic,
    m: int,
    n: int,
    k: int,
    *,
    smem_capacity: int = SM103_SMEM_CAPACITY_BYTES,
) -> None:
    """Validate that ``tactic`` is legal for ``(m, n, k)`` on SM103, raising ``ValueError`` otherwise."""
    if m < 1 or n < 1 or k < 1:
        raise ValueError(f"Expected positive (M, N, K), got ({m}, {n}, {k})")
    if tactic.kind == "cublas":
        return
    if tactic.kind == "direct":
        if not (1 <= m <= _DIRECT_MAX_M):
            raise ValueError(f"direct tactic requires 1 <= M <= {_DIRECT_MAX_M}, got M={m}")
        if tactic.block_size not in _SUPPORTED_DIRECT_BLOCK_SIZES:
            raise ValueError(
                f"direct block_size={tactic.block_size} not in {_SUPPORTED_DIRECT_BLOCK_SIZES}"
            )
        if tactic.outputs_per_block not in _SUPPORTED_DIRECT_OUTPUTS:
            raise ValueError(
                f"direct outputs_per_block={tactic.outputs_per_block} not in {_SUPPORTED_DIRECT_OUTPUTS}"
            )
        if n % tactic.outputs_per_block != 0:
            raise ValueError(
                f"direct N={n} not divisible by outputs_per_block={tactic.outputs_per_block}"
            )
        k_tile = tactic.block_size * _DIRECT_VECTOR_WIDTH
        if k % k_tile != 0:
            raise ValueError(f"direct K={k} not divisible by block_size*8={k_tile}")
        return
    if tactic.kind == "warp_splitk":
        if not (1 <= m <= _WARP_SPLITK_MAX_M):
            raise ValueError(
                f"warp_splitk tactic requires 1 <= M <= {_WARP_SPLITK_MAX_M}, got M={m}"
            )
        if tactic.mma_m not in SUPPORTED_WARP_OUTPUT_TILES or not _is_power_of_two(tactic.mma_m):
            raise ValueError(
                f"warp_splitk output_tile={tactic.mma_m} not in {SUPPORTED_WARP_OUTPUT_TILES}"
            )
        if tactic.mma_n not in SUPPORTED_WARP_TOKEN_TILES or not _is_power_of_two(tactic.mma_n):
            raise ValueError(
                f"warp_splitk token_tile={tactic.mma_n} not in {SUPPORTED_WARP_TOKEN_TILES}"
            )
        if tactic.k_tile not in SUPPORTED_WARP_K_TILES or not _is_power_of_two(tactic.k_tile):
            raise ValueError(f"warp_splitk k_tile={tactic.k_tile} not in {SUPPORTED_WARP_K_TILES}")
        if tactic.b_loaders not in SUPPORTED_WARP_B_LOADERS:
            raise ValueError(
                f"warp_splitk b_loaders={tactic.b_loaders} not in {SUPPORTED_WARP_B_LOADERS}"
            )
        if n % tactic.mma_m != 0:
            raise ValueError(f"warp_splitk N={n} not divisible by output_tile={tactic.mma_m}")
        if k % tactic.k_tile != 0:
            raise ValueError(f"warp_splitk K={k} not divisible by k_tile={tactic.k_tile}")
        if k > _WARP_SPLITK_MAX_K_TILES * tactic.k_tile:
            raise ValueError(
                f"warp_splitk K={k} exceeds max {_WARP_SPLITK_MAX_K_TILES} tiles of "
                f"k_tile={tactic.k_tile} (max {_WARP_SPLITK_MAX_K_TILES * tactic.k_tile})"
            )
        k_tiles = k // tactic.k_tile
        if tactic.k_tile == 256 and k_tiles == 2:
            raise ValueError(
                f"warp_splitk unsupported k_tile={tactic.k_tile} for K={k} (k_tiles=2)"
            )
        max_legal_stages = min(_WARP_SPLITK_MAX_STAGES, k_tiles)
        if not (2 <= tactic.ab_stages <= max_legal_stages):
            raise ValueError(
                f"warp_splitk stages={tactic.ab_stages} outside [2, {max_legal_stages}] "
                f"(k_tiles={k_tiles}, max={_WARP_SPLITK_MAX_STAGES})"
            )
        # Conservative SMEM check for cp.async warp split-K (A + B staged buffers + 4-warp FP32 partials).
        smem_est = (
            (tactic.mma_m + tactic.mma_n) * tactic.k_tile * _AB_ELEMENT_BYTES * tactic.ab_stages
            + 4 * tactic.mma_m * tactic.mma_n * _FP32_BYTES
            + 4096
        )
        if smem_est > smem_capacity:
            raise ValueError(
                f"warp_splitk {tactic} estimated {smem_est} B > SMEM capacity {smem_capacity} B"
            )
        if (
            _HAS_FLASHINFER_WARP_SPLITK
            and _fi_warp_splitk is not None
            and callable(getattr(_fi_warp_splitk, "validate_tactic", None))
            and hasattr(_fi_warp_splitk, "WarpSplitKTactic")
        ):
            warp_tactic = _fi_warp_splitk.WarpSplitKTactic(
                tactic.mma_m,
                tactic.mma_n,
                tactic.k_tile,
                tactic.ab_stages,
                tactic.b_loaders,
            )
            _fi_warp_splitk.validate_tactic(warp_tactic, m, n, k)
        return
    if tactic.kind == "splitk":
        if tactic.mma_m not in SUPPORTED_MMA_M or not _is_power_of_two(tactic.mma_m):
            raise ValueError(f"splitk mma_m={tactic.mma_m} not in {SUPPORTED_MMA_M}")
        if tactic.mma_n not in SUPPORTED_MMA_N or not _is_power_of_two(tactic.mma_n):
            raise ValueError(f"splitk mma_n={tactic.mma_n} not in {SUPPORTED_MMA_N}")
        if tactic.split_k not in SUPPORTED_SPLIT_K or not _is_power_of_two(tactic.split_k):
            raise ValueError(f"splitk split_k={tactic.split_k} not in {SUPPORTED_SPLIT_K}")
        if k % _CTA_K != 0:
            raise ValueError(f"splitk requires K % {_CTA_K} == 0, got K={k}")
        k_tiles = k // _CTA_K
        if k_tiles < tactic.split_k:
            raise ValueError(f"splitk K={k} ({k_tiles} K-tiles) < split_k={tactic.split_k}")
        if not (_MIN_AB_STAGES <= tactic.ab_stages <= _MAX_AB_STAGES):
            raise ValueError(
                f"splitk ab_stages={tactic.ab_stages} outside [{_MIN_AB_STAGES}, {_MAX_AB_STAGES}]"
            )
        values_per_thread = (tactic.mma_m * tactic.mma_n) // 128
        if values_per_thread % 4 != 0:
            raise ValueError(
                f"splitk ({tactic.mma_m}, {tactic.mma_n}) gives {values_per_thread} values/thread; "
                "DSMEM st.async.v4 requires a multiple of 4"
            )
        needed = splitk_smem_bytes(tactic.mma_m, tactic.mma_n, tactic.split_k, tactic.ab_stages)
        if needed + 1024 > smem_capacity:
            raise ValueError(
                f"splitk {tactic} requires {needed + 1024} B > SMEM capacity {smem_capacity} B"
            )
        return
    if tactic.kind == "tgv":
        if tactic.mma_m not in SUPPORTED_MMA_M or not _is_power_of_two(tactic.mma_m):
            raise ValueError(f"tgv cta_m={tactic.mma_m} not in {SUPPORTED_MMA_M}")
        if tactic.mma_n not in SUPPORTED_MMA_N or not _is_power_of_two(tactic.mma_n):
            raise ValueError(f"tgv cta_n={tactic.mma_n} not in {SUPPORTED_MMA_N}")
        if tactic.use_2cta and tactic.mma_n < 16:
            raise ValueError(f"tgv 2-CTA requires cta_n >= 16, got {tactic.mma_n}")
        if k % _CTA_K != 0:
            raise ValueError(f"tgv requires K % {_CTA_K} == 0, got K={k}")
        if not (_MIN_AB_STAGES <= tactic.ab_stages <= _MAX_AB_STAGES):
            raise ValueError(
                f"tgv ab_stages={tactic.ab_stages} outside [{_MIN_AB_STAGES}, {_MAX_AB_STAGES}]"
            )
        needed = _tgv_smem_bytes(tactic.mma_m, tactic.mma_n, tactic.ab_stages, tactic.use_2cta)
        if needed + 1024 > smem_capacity:
            raise ValueError(
                f"tgv {tactic} requires {needed + 1024} B > SMEM capacity {smem_capacity} B"
            )
        return
    if tactic.kind == "persistent":
        cta_k = tactic.k_tile if tactic.k_tile > 0 else _CTA_K
        validate_persistent_tactic(
            tactic.mma_m,
            tactic.mma_n,
            cta_k,
            tactic.ab_stages,
            tactic.use_2cta,
            m,
            n,
            k,
            acc_stages=2,
            smem_capacity=smem_capacity,
        )
        return
    raise ValueError(f"Unknown low-M BF16 tactic kind: {tactic.kind!r}")


# ===========================================================================
# ML5-specific SM103 (152-SM) tactic table & wave-balanced fallback heuristic
# ===========================================================================
#
# Each entry maps ``(N, K)`` -> tuple of ``(m_upper_bound, LowMBf16Tactic)`` in
# ascending ``m_upper_bound``.  Every tactic is analytically sized for GB300's
# 152 SMs (keeping total CTAs near 1-2 full waves, <= 227 KiB dynamic SMEM,
# power-of-two tiles, and high HBM3e occupancy):
#   - M == 1 on small/medium shapes (K % 256 == 0 or 512 == 0): ``direct``
#     register-prefetch kernel (zero TMA/TMEM startup latency).
#   - M in 1..32 across all ML5 dense shapes: ``splitk`` swap-AB tcgen05 with
#     power-of-two ``split_k in {1, 2, 4, 8}`` maximizing 152-SM wave fill.
#   - M in 33..64: wide-tile ``splitk`` (``mma_n = 64``) on narrow/medium N
#     (where split-K keeps SMs saturated) and pair-synchronized 2-CTA ``tgv``
#     (``cta_m = 64, cta_n = 64, use_2cta = True``) on wide N >= 7168 (where
#     2-CTA halves activation TMA reads across the pair!).

_PlanRows = tuple[tuple[int, LowMBf16Tactic], ...]


def _narrow_k5632_plan(n: int) -> _PlanRows:
    """SM103 152-SM plan for narrow ``K=5632`` projections (``N <= 1024``, ``t64 <= 16``)."""
    # t64 in [3..16]; K=5632 -> 44 K-tiles. split_k=8 gives 24..128 CTAs (<= 1 wave,
    # ceil(44 / 8) = 6 K-tiles/rank) so capping ab_stages <= 6 halves SMEM (~116 KiB -> 2 CTAs/SM).
    k_tiles = 5632 // _CTA_K
    st8 = min(10, math.ceil(k_tiles / 8))
    st16 = min(8, math.ceil(k_tiles / 8))
    direct_out = 2 if (n % 2 == 0 and n >= 512) else 1
    return (
        (1, _t_direct(64, direct_out)),
        (8, _t_splitk(64, 8, 8, st8)),
        (16, _t_splitk(64, 16, 8, st16)),
        (32, _t_splitk(64, 32, 4, 7)),
        (64, _t_splitk(64, 64, 4, 5)),
    )


def _mid_k5632_plan(n: int) -> _PlanRows:
    """SM103 152-SM plan for mid ``K=5632`` projections (``1024 < N <= 2560``, ``t64 in 24..40``)."""
    # t64 in 24..40; split_k=4 gives 96..160 CTAs (~1 full 152-SM wave, 11 K tiles/rank).
    return (
        (1, _t_direct(64, 2)),
        (8, _t_splitk(64, 8, 4, 10)),
        (16, _t_splitk(64, 16, 4, 9)),
        (32, _t_splitk(64, 32, 4, 7)),
        (64, _t_splitk(64, 64, 2, 6)),
    )


def _wide_k5632_plan(n: int) -> _PlanRows:
    """SM103 152-SM plan for wide ``K=5632`` projections (``2560 < N <= 6144``, ``t64 in 44..96``)."""
    # t64 in 44..88; split_k=2 gives 88..176 CTAs (~1 wave, 22 K tiles/rank).
    return (
        (1, _t_direct(64, 2)),
        (8, _t_splitk(64, 8, 2, 11)),
        (16, _t_splitk(64, 16, 2, 10)),
        (32, _t_splitk(64, 32, 2, 8)),
        (64, _t_splitk(64, 64, 2, 6)),
    )


def _very_wide_k5632_plan(n: int) -> _PlanRows:
    """SM103 152-SM plan for very wide ``K=5632`` projections (``N > 6144``, ``t64 >= 112``)."""
    # t64 in 112..512; split_k=1 already fills >= 1 wave; at M > 32, 2-CTA TGV halves B TMA loads.
    if n >= 15360:
        # Very large N (gdp_in tp2=15440, dep=30880; mlp_up dep=22528, 32768):
        # 128-row weight tiles keep CTA count compact (121..256 CTAs = 1-2 waves).
        return (
            (1, _t_direct(64, 2)),
            (8, _t_splitk(128, 8, 1, 6)),
            (16, _t_splitk(128, 16, 1, 6)),
            (32, _t_splitk(128, 32, 1, 5)),
            (64, _t_tgv(64, 64, 9, True)),
        )
    return (
        (1, _t_direct(64, 2)),
        (8, _t_splitk(64, 8, 1, 11)),
        (16, _t_splitk(64, 16, 1, 10)),
        (32, _t_splitk(64, 32, 1, 8)),
        (64, _t_tgv(64, 64, 9, True)),
    )


def _n5632_down_plan(k: int) -> _PlanRows:
    """SM103 152-SM plan for ``N=5632`` output/down projections (``t64 = 88, t128 = 44``)."""
    k_tiles = k // _CTA_K
    # Choose direct block_size for M==1 when K divides cleanly by block_size * 8.
    direct_bs = next(
        (bs for bs in (128, 64, 32) if k % (bs * _DIRECT_VECTOR_WIDTH) == 0),
        None,
    )
    # Choose split_k for M <= 32 so CTAs = 88 * split_k stays near 1-2 waves without starving K.
    if k_tiles >= 12:
        sk_small = 2  # 88 * 2 = 176 CTAs (~1.16 waves on 152 SMs)
    else:
        sk_small = 1  # 88 CTAs (short K: avoid cluster DSMEM overhead)
    st8 = _max_splitk_stages(64, 8, sk_small, k_tiles_per_rank=(k_tiles + sk_small - 1) // sk_small)
    st16 = _max_splitk_stages(
        64, 16, sk_small, k_tiles_per_rank=(k_tiles + sk_small - 1) // sk_small
    )
    st32 = _max_splitk_stages(
        64, 32, sk_small, k_tiles_per_rank=(k_tiles + sk_small - 1) // sk_small
    )
    st64 = _max_splitk_stages(64, 64, 1, k_tiles_per_rank=k_tiles)
    rows: list[tuple[int, LowMBf16Tactic]] = []
    if direct_bs is not None:
        rows.append((1, _t_direct(direct_bs, 2)))
    rows.extend(
        [
            (8, _t_splitk(64, 8, sk_small, max(1, min(st8, 11)))),
            (16, _t_splitk(64, 16, sk_small, max(1, min(st16, 10)))),
            (32, _t_splitk(64, 32, sk_small, max(1, min(st32, 8)))),
            (64, _t_splitk(64, 64, 1, max(1, min(st64, 7)))),
        ]
    )
    return tuple(rows)


#: Exact SM103 tactic lookup table covering EVERY Mistral 5 Flash BF16 dense projection
#: across TEP2/4/8 and DEP4/8/16 (both canonical checkpoint dimensions and spec variants).
ML5_SM103_LOWM_SHAPES: dict[tuple[int, int], _PlanRows] = {
    # ---- 40 GDP in_proj: K=5632, N=30880/tp -> 3860, 7720, 15440, 30880 ----
    (3860, 5632): _wide_k5632_plan(3860),
    (7720, 5632): _very_wide_k5632_plan(7720),
    (15440, 5632): _very_wide_k5632_plan(15440),
    (30880, 5632): _very_wide_k5632_plan(30880),
    # ---- 40 GDP out_proj: N=5632, K=2560/tp -> (320 fallback), 640, 1280, 2560 ----
    (5632, 640): _n5632_down_plan(640),
    (5632, 1280): _n5632_down_plan(1280),
    (5632, 2560): _n5632_down_plan(2560),
    # ---- 12+3 DSA Attention qkv: K=5632, N=8192/tp + 512 -> 1536, 2560, 4608, 8704 ----
    (1536, 5632): _mid_k5632_plan(1536),  # also fc1_latent standalone
    (2560, 5632): _mid_k5632_plan(2560),
    (4608, 5632): _wide_k5632_plan(4608),
    (8704, 5632): _very_wide_k5632_plan(8704),
    # ---- 12+3 DSA Attention o_proj: N=5632, K=8192/tp -> 1024, 2048, 4096, 8192 ----
    (5632, 1024): _n5632_down_plan(1024),
    (5632, 2048): _n5632_down_plan(2048),  # also 16384/8 mlp_down
    (5632, 4096): _n5632_down_plan(4096),  # also 16384/4 mlp_down
    (5632, 8192): _n5632_down_plan(8192),  # also 16384/2 mlp_down
    # ---- 12+3 DSA Indexer: wq_b (1024 x 5632) & packed wk_w (136 x 5632) ----
    (1024, 5632): _narrow_k5632_plan(1024),
    (136, 5632): _narrow_k5632_plan(136),
    # ---- 36+3 MoE shared_up: K=5632, N=7168/tp (896, 1792, 3584, 7168) & 14336/tp (14336) ----
    (896, 5632): _narrow_k5632_plan(896),
    (1792, 5632): _mid_k5632_plan(1792),
    (3584, 5632): _wide_k5632_plan(3584),
    (7168, 5632): _very_wide_k5632_plan(7168),
    (14336, 5632): _very_wide_k5632_plan(14336),
    # ---- 36+3 MoE shared_down: N=5632, K=7168/tp -> 896, 1792, 3584, 7168 ----
    (5632, 896): _n5632_down_plan(896),
    (5632, 1792): _n5632_down_plan(1792),
    (5632, 3584): _n5632_down_plan(3584),
    (5632, 7168): _n5632_down_plan(7168),
    # ---- 36+3 TEP concatenated [shared_down, fc2_latent_shard]: N=5632, K=8704/tp -> 2176, 4352 ----
    # Note: TP8 K=1088 has 1088 % 128 == 64 -> cleanly falls back to cublas_mm.
    (5632, 2176): _n5632_down_plan(2176),
    (5632, 4352): _n5632_down_plan(4352),
    # ---- 36+3 MoE router, fc1_latent, packed router+fc1_latent, fc2_latent ----
    (512, 5632): _narrow_k5632_plan(512),
    (2048, 5632): _mid_k5632_plan(2048),  # packed router (512) + fc1_latent (1536)
    (5632, 1536): _n5632_down_plan(1536),  # fc2_latent
    # ---- 4 Dense MLP blocks: canonical 22528/tp & 32768/tp up, 22528/tp & 16384/tp down ----
    (2816, 5632): _wide_k5632_plan(2816),
    (5632, 5632): _wide_k5632_plan(5632),  # also mlp_down tp4 & mtp_eh_proj k_tp2
    (11264, 5632): _very_wide_k5632_plan(11264),
    (22528, 5632): _very_wide_k5632_plan(22528),
    (4096, 5632): _wide_k5632_plan(4096),
    (8192, 5632): _very_wide_k5632_plan(8192),
    (16384, 5632): _very_wide_k5632_plan(16384),
    (32768, 5632): _very_wide_k5632_plan(32768),
    (5632, 2816): _n5632_down_plan(2816),  # also mtp_eh_proj k_tp4
    (5632, 11264): _n5632_down_plan(11264),  # also mtp_eh_proj full & mlp_down tp2
    (5632, 16384): _n5632_down_plan(16384),
    (5632, 22528): _n5632_down_plan(22528),
    # ---- 3 MTP eh_proj TP-sharded variants ----
    # K-sharded TP8 (N=5632, K=1408); K-sharded TP4 (5632, 2816) & TP2 (5632, 5632) above.
    (5632, 1408): _n5632_down_plan(1408),
    # N-sharded (column-parallel) variants: N=5632/tp -> 704, 1408, 2816; K=11264 (88 K-tiles).
    (704, 11264): (
        (1, _t_direct(128, 2)),
        (8, _t_splitk(64, 8, 8, 10)),
        (16, _t_splitk(64, 16, 8, 8)),
        (32, _t_splitk(64, 32, 4, 7)),
        (64, _t_splitk(64, 64, 4, 5)),
    ),
    (1408, 11264): (
        (1, _t_direct(128, 2)),
        (8, _t_splitk(64, 8, 4, 10)),
        (16, _t_splitk(64, 16, 4, 9)),
        (32, _t_splitk(64, 32, 4, 7)),
        (64, _t_splitk(64, 64, 2, 6)),
    ),
    (2816, 11264): (
        (1, _t_direct(128, 2)),
        (8, _t_splitk(64, 8, 2, 11)),
        (16, _t_splitk(64, 16, 2, 10)),
        (32, _t_splitk(64, 32, 2, 8)),
        (64, _t_splitk(64, 64, 2, 6)),
    ),
}


def _extended_warp_or_splitk_plan(
    n: int,
    k: int,
    *,
    prefer_warp: bool = False,
    warp_out_override: int | None = None,
) -> _PlanRows:
    """Build SM103-tuned extended lossless BF16 tactics for ``(n, k)``.

    Specifically tunes the critical lossless BF16 decode GEMMs across TP4, TP8, DEP4, and DEP16:
      - DEP4 ``gdp_in`` ``(30880, 5632)`` (``30880 = 965 * 32``) & TP2 ``(15440, 5632)``
        (``15440 = 965 * 16``): uses ``warp_splitk(32/16, 8/16, 256, stages, 2)`` for ``M=2..16``
        when FlashInfer's ``dense_bf16_gemm_warp_splitk`` is available (exact zero-padding tiling,
        cp.async + mma.sync warp split-K), cleanly falling back to ``splitk(128, ...)`` when absent!
      - Dense MLP ``(22528, 5632)`` & ``(5632, 22528)``: full SM103 wave saturation via
        ``direct(256, 2)`` at ``M=1`` (for ``K=22528``), ``warp_splitk(32, ...)`` /
        ``splitk(64/128, ...)`` for ``M <= 32``, and 2-CTA ``tgv`` / ``splitk(64, 64, ...)`` for
        ``M <= 64``.
      - ``(5632, 5632)``, ``fc1_latent (1536, 5632)``, ``fc2_latent (5632, 1536)``, ``qkv``,
        ``shared_up``, and TP4/TP8 sharded projections (``N in 1024..7168, K in 1408..7168``):
        tight ``ab_stages`` & ``split_k`` tuned for 152-SM GB300 wave fill + ``warp_splitk``
        for ``M=2..16`` on 16/32-divisible shapes where ``K % 256 == 0`` (or ``K % 128 == 0``).
    """
    k_tiles = k // _CTA_K
    direct_bs = next(
        (bs for bs in (256, 128, 64, 32) if k % (bs * _DIRECT_VECTOR_WIDTH) == 0),
        None,
    )
    direct_out = 2 if (n % 2 == 0 and n >= 256) else 1
    rows: list[tuple[int, LowMBf16Tactic]] = []
    if direct_bs is not None:
        rows.append((1, _t_direct(direct_bs, direct_out)))

    # Warp split-K for M in 2..16 on shapes divisible by output_tile in {32, 16} and k_tile in {256, 128},
    # strictly respecting FlashInfer dense_bf16_gemm_warp_splitk's K <= 64 * k_tile (<= 16384 for k_tile=256),
    # 2 <= stages <= min(7, k // k_tile) (and avoiding k_tile=256, k_tiles=2), so K=22528
    # (DEP4 dense MLP down_proj) routes cleanly to tcgen05 splitk and TP8/TP4/TP2 k_tile=128
    # shapes ((5632, 1024) o_proj, (5632, 1408) eh_proj, (5632, 2176) down_concat, (5632, 1280)
    # gdp_out) NEVER emit illegal stages=9!
    warp_out = (
        int(warp_out_override)
        if (warp_out_override is not None and n % int(warp_out_override) == 0)
        else (32 if (n >= 4096 and n % 32 == 0) else (16 if n % 16 == 0 else 0))
    )
    warp_kt = 256 if (k % 256 == 0 and k >= 1536) else (128 if k % 128 == 0 else 0)
    warp_k_tiles = (k // warp_kt) if warp_kt > 0 else 0
    if (
        prefer_warp
        and warp_out > 0
        and warp_kt > 0
        and 2 <= warp_k_tiles <= _WARP_SPLITK_MAX_K_TILES
        and not (warp_kt == 256 and warp_k_tiles == 2)
    ):
        max_st = min(_WARP_SPLITK_MAX_STAGES, warp_k_tiles)
        if warp_kt == 256:
            st8 = min(max_st, 7 if warp_out == 16 else 5)
            st16 = min(max_st, 5 if warp_out == 16 else 4)
        else:
            st8 = min(max_st, 7 if warp_out == 16 else 6)
            st16 = min(max_st, 5 if warp_out == 16 else 5)
        rows.append((8, _t_warp_splitk(warp_out, 8, warp_kt, st8, 2)))
        rows.append((16, _t_warp_splitk(warp_out, 16, warp_kt, st16, 2)))
    else:
        mma_m_low = 128 if n >= 15360 else 64
        n_tiles = math.ceil(n / mma_m_low)
        sk_low = 1
        for sk in (8, 4, 2, 1):
            if sk <= k_tiles and (k_tiles // sk) >= 4 and n_tiles * sk <= SM103_NUM_SMS + 32:
                sk_low = sk
                break
        per_k = (k_tiles + sk_low - 1) // sk_low
        st8 = max(1, min(_max_splitk_stages(mma_m_low, 8, sk_low, k_tiles_per_rank=per_k), 11))
        st16 = max(1, min(_max_splitk_stages(mma_m_low, 16, sk_low, k_tiles_per_rank=per_k), 10))
        rows.append((8, _t_splitk(mma_m_low, 8, sk_low, st8)))
        rows.append((16, _t_splitk(mma_m_low, 16, sk_low, st16)))

    # M in 17..32 and 33..64: SM103 tcgen05 splitk or 2-CTA TGV.
    mma_m_32 = 128 if n >= 15360 else 64
    n_tiles_32 = math.ceil(n / mma_m_32)
    sk_32 = 1
    for sk in (4, 2, 1):
        if sk <= k_tiles and (k_tiles // sk) >= 4 and n_tiles_32 * sk <= SM103_NUM_SMS + 32:
            sk_32 = sk
            break
    per_k_32 = (k_tiles + sk_32 - 1) // sk_32
    st32 = max(1, min(_max_splitk_stages(mma_m_32, 32, sk_32, k_tiles_per_rank=per_k_32), 8))
    rows.append((32, _t_splitk(mma_m_32, 32, sk_32, st32)))

    if n >= 7168 and k >= 4096:
        rows.append((64, _t_tgv(64, 64, 9, True)))
    else:
        n_tiles_64 = math.ceil(n / 64)
        sk_64 = (
            4
            if (n_tiles_64 * 4 <= SM103_NUM_SMS + 32 and k_tiles >= 16)
            else (2 if (n_tiles_64 * 2 <= SM103_NUM_SMS + 32 and k_tiles >= 8) else 1)
        )
        per_k_64 = (k_tiles + sk_64 - 1) // sk_64
        st64 = max(1, min(_max_splitk_stages(64, 64, sk_64, k_tiles_per_rank=per_k_64), 7))
        rows.append((64, _t_splitk(64, 64, sk_64, st64)))

    return tuple(rows)


#: SM103 extended SM103 lossless BF16 tactic overrides active when
#: ``sm103_lowm_bf16`` (default ON; set ``0`` to roll back cleanly to
#: ``ML5_SM103_LOWM_SHAPES``). Covers ALL critical ML5 BF16 decode GEMMs across TP4, TP8,
#: DEP4, and DEP16 including DEP4 ``gdp_in (30880, 5632)`` ``warp_splitk``, dense MLP
#: ``(22528, 5632)`` / ``(5632, 22528)``, ``(5632, 5632)``, ``fc1_latent (1536, 5632)``,
#: ``fc2_latent (5632, 1536)``, ``qkv``, ``shared_up``, and TP4/TP8 sharded projections
#: (``N in {1024..7168}, K in {1408..7168}``) + non-128-K fallback shapes via direct at M <= 4.
ML5_SM103_LOWM_EXTENDED_SHAPES: dict[tuple[int, int], _PlanRows] = {
    # DEP4 / DEP16 gdp_in (30880 = 965 * 32, K=5632 = 22 * 256): warp_splitk(32, ...) for M=2..16!
    (30880, 5632): _extended_warp_or_splitk_plan(30880, 5632, prefer_warp=True),
    (15440, 5632): _extended_warp_or_splitk_plan(15440, 5632, prefer_warp=True),
    # Dense MLP up & down (DEP4/DEP16 & TP4/TP8)
    (22528, 5632): _extended_warp_or_splitk_plan(22528, 5632, prefer_warp=True),
    (5632, 22528): _extended_warp_or_splitk_plan(5632, 22528, prefer_warp=True),
    (11264, 5632): _extended_warp_or_splitk_plan(11264, 5632, prefer_warp=True),
    (5632, 11264): _extended_warp_or_splitk_plan(5632, 11264, prefer_warp=True),
    (5632, 5632): _extended_warp_or_splitk_plan(5632, 5632, prefer_warp=True),
    (2816, 5632): _extended_warp_or_splitk_plan(2816, 5632, prefer_warp=True),
    (5632, 2816): _extended_warp_or_splitk_plan(5632, 2816, prefer_warp=True),
    # Latent & router projections
    (1536, 5632): _extended_warp_or_splitk_plan(1536, 5632, prefer_warp=True),
    (5632, 1536): _extended_warp_or_splitk_plan(5632, 1536, prefer_warp=True),
    (2048, 5632): _extended_warp_or_splitk_plan(2048, 5632, prefer_warp=True),
    # DSA Attention qkv & o_proj (DEP4/DEP16 & TP4/TP8)
    (8704, 5632): _extended_warp_or_splitk_plan(8704, 5632, prefer_warp=True),
    (4608, 5632): _extended_warp_or_splitk_plan(4608, 5632, prefer_warp=True),
    (2560, 5632): _extended_warp_or_splitk_plan(2560, 5632, prefer_warp=True),
    (5632, 8192): _extended_warp_or_splitk_plan(5632, 8192, prefer_warp=True),
    (5632, 4096): _extended_warp_or_splitk_plan(5632, 4096, prefer_warp=True),
    (5632, 2048): _extended_warp_or_splitk_plan(5632, 2048, prefer_warp=True),
    (5632, 1024): _extended_warp_or_splitk_plan(5632, 1024, prefer_warp=True),
    # MoE shared_up & shared_down (DEP4/DEP16 & TP4/TP8)
    (7168, 5632): _extended_warp_or_splitk_plan(7168, 5632, prefer_warp=True),
    (3584, 5632): _extended_warp_or_splitk_plan(3584, 5632, prefer_warp=True),
    (1792, 5632): _extended_warp_or_splitk_plan(1792, 5632, prefer_warp=True),
    (5632, 7168): _extended_warp_or_splitk_plan(5632, 7168, prefer_warp=True),
    (5632, 3584): _extended_warp_or_splitk_plan(5632, 3584, prefer_warp=True),
    (5632, 1792): _extended_warp_or_splitk_plan(5632, 1792, prefer_warp=True),
    # GDP out_proj (DEP4/DEP16 & TP4) & TP8 MTP eh_proj K-shard (5632, 1408)
    (5632, 2560): _extended_warp_or_splitk_plan(5632, 2560, prefer_warp=True),
    (5632, 1280): _extended_warp_or_splitk_plan(5632, 1280, prefer_warp=True),
    (5632, 1408): _extended_warp_or_splitk_plan(5632, 1408, prefer_warp=True),
    # Indexer wq_b (1024, 5632) & TP4/TP8 additional sharded shapes (N in {1024..7168}, K in {1408..7168})
    (1024, 5632): _extended_warp_or_splitk_plan(1024, 5632, prefer_warp=True),
    (5632, 2176): _extended_warp_or_splitk_plan(5632, 2176, prefer_warp=True),
    (5632, 4352): _extended_warp_or_splitk_plan(5632, 4352, prefer_warp=True),
    # Also explicit transposed-shape entries (K, N) for eager pre-capture / square-dual coverage
    # where N in {1408..7168}, K in {1408..7168} (e.g. TP4/TP8 sharded projections).
    (1408, 5632): _extended_warp_or_splitk_plan(1408, 5632, prefer_warp=True),
    (2176, 5632): _extended_warp_or_splitk_plan(2176, 5632, prefer_warp=True),
    (4352, 5632): _extended_warp_or_splitk_plan(4352, 5632, prefer_warp=True),
    (6144, 5632): _extended_warp_or_splitk_plan(6144, 5632, prefer_warp=True),
    (5632, 6144): _extended_warp_or_splitk_plan(5632, 6144, prefer_warp=True),
    # SM103 Part B packed co-input BF16 projections:
    # - Packed router + fc1_latent + shared_up (MTP & shared-input MoE):
    #   TP8: 2048 + 896 = 2944; TP4: 2048 + 1792 = 3840; TP2: 2048 + 3584 = 5632 (above);
    #   DEP: 2048 + 7168 = 9216 (and 14336 variant: 16384).
    (2944, 5632): _extended_warp_or_splitk_plan(2944, 5632, prefer_warp=True),
    # TP4 packed_r_f_s (3840x5632 = 120 * 32): live GB300 Run 1/3 proved output_tile=32 wins
    # (15.17 us vs 17.22 us with output_tile=16 at M=16; Section 7 item #3)!
    (3840, 5632): _extended_warp_or_splitk_plan(3840, 5632, prefer_warp=True, warp_out_override=32),
    (9216, 5632): _extended_warp_or_splitk_plan(9216, 5632, prefer_warp=True),
    (16384, 5632): _extended_warp_or_splitk_plan(16384, 5632, prefer_warp=True),
    # - Packed shared_up + fc1_latent (optional 2-way pack): 2432 (TP8), 3328 (TP4), 5120 (TP2), 8704 (DEP, above).
    (2432, 5632): _extended_warp_or_splitk_plan(2432, 5632, prefer_warp=True),
    (3328, 5632): _extended_warp_or_splitk_plan(3328, 5632, prefer_warp=True),
    (5120, 5632): _extended_warp_or_splitk_plan(5120, 5632, prefer_warp=True),
    # - Packed qkv + idx_wk_w (and qkv + idx_wq_b + idx_wk_w when co-input packed):
    #   qkv + 136: 1672 (TP8), 2696 (TP4), 4744 (TP2), 8840 (DEP).
    #   qkv + 1024 + 136 = qkv + 1160: 2696 (TP8), 3720 (TP4), 5768 (TP2), 9864 (DEP).
    (1672, 5632): _extended_warp_or_splitk_plan(1672, 5632, prefer_warp=True),
    (2696, 5632): _extended_warp_or_splitk_plan(2696, 5632, prefer_warp=True),
    (3720, 5632): _extended_warp_or_splitk_plan(3720, 5632, prefer_warp=True),
    (4744, 5632): _extended_warp_or_splitk_plan(4744, 5632, prefer_warp=True),
    (5768, 5632): _extended_warp_or_splitk_plan(5768, 5632, prefer_warp=True),
    (8840, 5632): _extended_warp_or_splitk_plan(8840, 5632, prefer_warp=True),
    (9864, 5632): _extended_warp_or_splitk_plan(9864, 5632, prefer_warp=True),
    # - Packed indexer wq_b + wk_w (1024 + 136 = 1160 x 5632) when inputs align.
    (1160, 5632): _extended_warp_or_splitk_plan(1160, 5632, prefer_warp=True),
}


def _v13b_row_tactic(m: int, n: int, k: int) -> LowMBf16Tactic | None:
    """Return the exact ``SM103 default`` static tactic for ``(m, n, k)`` from EXTENDED / LOWM tables."""
    rows = ML5_SM103_LOWM_EXTENDED_SHAPES.get((n, k))
    if rows is None:
        rows = ML5_SM103_LOWM_SHAPES.get((n, k))
    if rows is None:
        return None
    for bound, tactic in rows:
        if m <= bound:
            return tactic
    return None


def _build_highbw_v2_plan_for_shape(n: int, k: int) -> _PlanRows:
    """Build SM103 High-BW BF16 v2b silicon-certified static plan rows covering ``M=1..128`` for ``(n, k)``."""
    rows: list[tuple[int, LowMBf16Tactic]] = []
    for bound in (1, 8, 16, 32, 64, 128):
        if bound <= 16:
            v13b_tac = _v13b_row_tactic(bound, n, k)
            if v13b_tac is not None:
                rows.append((bound, v13b_tac))
                continue
        cands = build_highbw_v2_candidates(
            bound,
            n,
            k,
            tactic_cls=LowMBf16Tactic,
            validate_fn=validate_low_m_tactic,
            max_splitk_stages_fn=_max_splitk_stages,
            has_warp_splitk=True,
            has_direct=True,
        )
        best = cands[0] if cands else _T_CUBLAS
        rows.append((bound, best))
    return tuple(rows)


#: SM103 Track #1 High-BW ``M=1..128`` strict-lossless BF16 tactic table active when
#: ``sm103_lowm_bf16`` (default ON; set ``0`` for clean A/B rollback to v14/v13b).
ML5_SM103_HIGHBW_V2_SHAPES: dict[tuple[int, int], _PlanRows] = {
    shape: _build_highbw_v2_plan_for_shape(shape[0], shape[1])
    for shape in dict.fromkeys(
        (*ML5_SM103_LOWM_SHAPES.keys(), *ML5_SM103_LOWM_EXTENDED_SHAPES.keys())
    )
}


def get_highbw_v2_tactic_candidates(
    m: int,
    n: int,
    k: int,
    *,
    include_warp_splitk: bool | None = None,
    include_direct: bool | None = None,
) -> list[LowMBf16Tactic]:
    """Return pruned SM103-validated candidate tactics (ALWAYS including ``cublas``) for ``(m, n, k)``."""
    if m < 1 or m > HIGHBW_V2_DEFAULT_MAX_M or n < 1 or k < 1 or k % _CTA_K != 0:
        return [_T_CUBLAS]
    use_ws = (
        _HAS_FLASHINFER_WARP_SPLITK if include_warp_splitk is None else bool(include_warp_splitk)
    )
    use_dir = _HAS_FLASHINFER_GEMM if include_direct is None else bool(include_direct)
    return build_highbw_v2_candidates(
        m,
        n,
        k,
        tactic_cls=LowMBf16Tactic,
        validate_fn=validate_low_m_tactic,
        max_splitk_stages_fn=_max_splitk_stages,
        has_warp_splitk=use_ws,
        has_direct=use_dir,
    )


def _heuristic_splitk_tactic(m: int, n: int, k: int) -> LowMBf16Tactic:
    """Analytic 152-SM fallback tactic for valid ``(M <= max_m, N, K % 128 == 0)`` shapes."""
    if k % _CTA_K != 0 or m < 1 or n < 1:
        return _T_CUBLAS
    k_tiles = k // _CTA_K
    if k_tiles < 1:
        return _T_CUBLAS
    if m == 1:
        direct_bs = next(
            (bs for bs in (128, 64, 32) if k % (bs * _DIRECT_VECTOR_WIDTH) == 0),
            None,
        )
        if direct_bs is not None:
            outputs = 2 if (n % 2 == 0 and n >= 256) else 1
            return _t_direct(direct_bs, outputs)

    mma_m = 128 if n >= 15360 and m <= 32 else 64
    mma_n = 8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else 64))
    n_tiles = math.ceil(n / mma_m)
    m_tiles = math.ceil(m / mma_n)
    base_ctas = n_tiles * m_tiles
    # Pick the largest power-of-two split_k that keeps CTAs near 1 wave (~152 SMs) and >= 4 K-tiles/rank.
    chosen_sk = 1
    for sk in (8, 4, 2, 1):
        if sk <= k_tiles and (k_tiles // sk) >= 4 and base_ctas * sk <= SM103_NUM_SMS + 32:
            chosen_sk = sk
            break
    if mma_n == 64 and chosen_sk > 4:
        chosen_sk = 4
    per_rank_k = (k_tiles + chosen_sk - 1) // chosen_sk
    stages = _max_splitk_stages(mma_m, mma_n, chosen_sk, k_tiles_per_rank=per_rank_k)
    if stages < 1:
        chosen_sk = 1
        stages = _max_splitk_stages(mma_m, mma_n, 1, k_tiles_per_rank=k_tiles)
    if stages < 1:
        return _T_CUBLAS
    return _t_splitk(mma_m, mma_n, chosen_sk, stages)


def select_ml5_low_m_tactic(
    m: int,
    n: int,
    k: int,
    *,
    max_m: int | None = None,
    allow_heuristic: bool = True,
    plan_table: Mapping[tuple[int, int], _PlanRows] | None = None,
    extended: bool | None = None,
    cublas_prune: bool | None = None,
    highbw_v2: bool | None = None,
) -> LowMBf16Tactic:
    """Select the SM103 low-M BF16 GEMM tactic for ``[M, K] @ [N, K].T -> [M, N]``.

    Returns ``LowMBf16Tactic(kind="cublas")`` whenever:
    - ``M < 1`` or ``M > effective_max_m`` (default ``128`` when High-BW v2 is enabled, ``64`` when off),
    - ``K % 128 != 0`` (e.g. TP8 ``gdp_out`` ``K=320`` or TP8 ``tep_down_concat`` ``K=1088``),
    - ``(m, n, k)`` matches ``ML5_SM103_LOWM_CUBLAS_PRUNED_SHAPES`` (``M >= 17``) while
      ``sm103_lowm_bf16`` (default ON, skipped when an explicit
      ``plan_table`` override is passed),
    - or no valid tactic serves ``(M, N, K)``.
    """
    use_v2 = sm103_highbw_bf16_v2_enabled() if highbw_v2 is None else bool(highbw_v2)
    eff_max_m = sm103_low_m_bf16_max_m() if max_m is None else int(max_m)
    if highbw_v2 is False and max_m is None:
        eff_max_m = min(eff_max_m, DEFAULT_MAX_M)
    if m < 1 or m > eff_max_m or n < 1 or k < 1:
        return _T_CUBLAS
    if k % _CTA_K != 0:
        return _T_CUBLAS
    if plan_table is None and is_low_m_bf16_cublas_pruned(m, n, k, cublas_prune=cublas_prune):
        return _T_CUBLAS

    use_ext = sm103_low_m_bf16_extended_enabled() if extended is None else bool(extended)
    if plan_table is not None:
        rows = plan_table.get((n, k))
    else:
        rows = ML5_SM103_HIGHBW_V2_SHAPES.get((n, k)) if (use_v2 and use_ext) else None
        if rows is None and use_ext:
            rows = ML5_SM103_LOWM_EXTENDED_SHAPES.get((n, k))
        if rows is None:
            rows = ML5_SM103_LOWM_SHAPES.get((n, k))

    if rows is not None:
        for bound, tactic in rows:
            if m <= bound:
                if tactic.kind == "cublas":
                    return _T_CUBLAS
                if tactic.kind == "warp_splitk" and not _HAS_FLASHINFER_WARP_SPLITK:
                    # Degrade cleanly to ML5_SM103_LOWM_SHAPES (SM103 default splitk) first, then
                    # non-warp_splitk v2 candidate, then heuristic splitk.
                    base_rows = ML5_SM103_LOWM_SHAPES.get((n, k))
                    if base_rows is not None:
                        for b_bound, b_tactic in base_rows:
                            if m <= b_bound:
                                if b_tactic.kind == "cublas":
                                    return _T_CUBLAS
                                validate_low_m_tactic(b_tactic, m, n, k)
                                return b_tactic
                    if use_v2:
                        v2_cands = get_highbw_v2_tactic_candidates(
                            m, n, k, include_warp_splitk=False
                        )
                        for cand in v2_cands:
                            if cand.kind != "cublas":
                                validate_low_m_tactic(cand, m, n, k)
                                return cand
                    fallback_sk = _heuristic_splitk_tactic(m, n, k)
                    if fallback_sk.kind != "cublas":
                        validate_low_m_tactic(fallback_sk, m, n, k)
                    return fallback_sk
                validate_low_m_tactic(tactic, m, n, k)
                return tactic
        return _T_CUBLAS

    if not allow_heuristic:
        return _T_CUBLAS
    if use_v2:
        v2_cands = get_highbw_v2_tactic_candidates(m, n, k)
        if v2_cands:
            best = v2_cands[0]
            if best.kind != "cublas":
                validate_low_m_tactic(best, m, n, k)
            return best
        return _T_CUBLAS
    tactic = _heuristic_splitk_tactic(m, n, k)
    if tactic.kind != "cublas":
        validate_low_m_tactic(tactic, m, n, k)
    return tactic


# ===========================================================================
# Self-contained SM103 inline PTX helpers (early-clobber compliant)
# ===========================================================================


@dsl_user_op
def _mbarrier_test_wait_cta(
    mbar_ptr: Any,
    phase: Any,
    *,
    loc=None,
    ip=None,
) -> None:
    """Spin on ``mbarrier.test_wait`` (CTA acquire) until ``mbar_ptr`` reaches ``phase``."""
    _MBAR_WAIT_LABEL_ID[0] += 1
    label = f"ML5_LOWM_CTA_WAIT_{_MBAR_WAIT_LABEL_ID[0]}"
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(),
            phase.ir_value(loc=loc, ip=ip),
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
def _mbarrier_test_wait_cluster(
    mbar_ptr: Any,
    phase: Any,
    *,
    loc=None,
    ip=None,
) -> None:
    """Spin on ``mbarrier.test_wait`` (cluster acquire) until peer DSMEM stores complete."""
    _MBAR_WAIT_LABEL_ID[0] += 1
    label = f"ML5_LOWM_CLUS_WAIT_{_MBAR_WAIT_LABEL_ID[0]}"
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(),
            phase.ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\t"
        f"{label}:\n\t"
        "mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1;\n\t"
        f"@!p bra {label};\n\t}}",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _map_shared_rank(
    smem_ptr: Any,
    peer_cta_rank_in_cluster: Any,
    *,
    loc=None,
    ip=None,
) -> Any:
    """Map an SMEM pointer into a peer CTA's cluster-shared address space."""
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
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _store_shared_remote_v4(
    value0,
    value1,
    value2,
    value3,
    smem_ptr: Any,
    mbar_ptr: Any,
    peer_cta_rank_in_cluster: Any,
    *,
    loc=None,
    ip=None,
) -> None:
    """Publish four FP32 partials into rank-0 SMEM mailbox, crediting 16 bytes."""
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
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_shared_f32x4(smem_ptr: Any, *, loc=None, ip=None):
    """Load four contiguous FP32 partials via 128-bit ``ld.shared.v4.f32``."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [smem_ptr.toint(loc=loc, ip=ip).ir_value()],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _add_f32x2(a0, a1, b0, b1, *, loc=None, ip=None):
    """Packed IEEE-754 round-to-nearest-even 2x FP32 add (Blackwell ``FADD2``).

    Uses explicit early-clobber ``=&f,=&f`` on multi-instruction inline PTX outputs so
    ptxas never aliases output registers with live inputs across the ``mov.b64`` pack/unpack.
    """
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [
            a0.ir_value(loc=loc, ip=ip),
            a1.ir_value(loc=loc, ip=ip),
            b0.ir_value(loc=loc, ip=ip),
            b1.ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b64 va, vb, vc;\n\t"
        "mov.b64 va, {$2, $3};\n\t"
        "mov.b64 vb, {$4, $5};\n\t"
        "add.rn.f32x2 vc, va, vb;\n\t"
        "mov.b64 {$0, $1}, vc;\n\t}",
        "=&f,=&f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _tcgen05_fence(*, before: bool, loc=None, ip=None) -> None:
    """``tcgen05.fence::{before,after}_thread_sync`` around mbarrier hand-offs."""
    llvm.inline_asm(
        None,
        [],
        f"tcgen05.fence::{'before' if before else 'after'}_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ===========================================================================
# Kernel 1: Self-contained SM103 Swap-AB Cluster Split-K CuTe-DSL BF16 GEMM
# ===========================================================================


if _HAS_CUTEDSL:

    class Sm103SwapAbSplitKGemmKernel:
        """SM103 warp-specialized swap-AB ``tcgen05.mma`` BF16 GEMM with cluster split-K.

        Computes ``C = A @ B`` in swapped kernel coordinates where:
          - kernel-M (``cta_m in {64, 128}``) carries public output dimension ``N`` (weights),
          - kernel-N (``cta_n in {8, 16, 32, 64}``) carries public token count ``M``,
          - ``cta_k = 128`` tiles the inner reduction dimension ``K`` (``K % 128 == 0``),
          - ``split_k in {1, 2, 4, 8}`` splits K-tiles into front-heavy contiguous chunks across
            cluster ranks ``(1, split_k, 1)``, reducing FP32 partials in-kernel via 1-way
            bank-conflict-free DSMEM ``st.async.v4`` + ``ld.shared.v4`` + ``FADD2`` before a
            single BF16 round and store.
        """

        def __init__(
            self,
            *,
            mma_m: int,
            mma_n: int,
            split_k: int,
            ab_stages: int,
            use_pdl: bool,
            arch: str = "sm_103",
        ) -> None:
            if mma_m not in SUPPORTED_MMA_M:
                raise ValueError(f"Unsupported mma_m={mma_m}; expected one of {SUPPORTED_MMA_M}")
            if mma_n not in SUPPORTED_MMA_N:
                raise ValueError(f"Unsupported mma_n={mma_n}; expected one of {SUPPORTED_MMA_N}")
            if split_k not in SUPPORTED_SPLIT_K:
                raise ValueError(
                    f"Unsupported split_k={split_k}; expected one of {SUPPORTED_SPLIT_K}"
                )
            if not (_MIN_AB_STAGES <= ab_stages <= _MAX_AB_STAGES):
                raise ValueError(
                    f"ab_stages={ab_stages} outside [{_MIN_AB_STAGES}, {_MAX_AB_STAGES}]"
                )

            self.acc_dtype = cutlass.Float32
            self.arch = arch
            self.cta_m = int(mma_m)
            self.cta_n = int(mma_n)
            self.cta_k = _CTA_K
            self.num_ab_stage = int(ab_stages)
            self.split_k = int(split_k)
            self.use_pdl = bool(use_pdl)

            smem_cap = SM103_SMEM_CAPACITY_BYTES
            self.smem_bytes = splitk_launch_smem_bytes(
                self.cta_m,
                self.cta_n,
                self.split_k,
                self.num_ab_stage,
                smem_capacity=smem_cap,
            )
            self.num_tmem_cols = _num_tmem_cols_for(self.cta_n)

            self.threads_per_cta = 256
            self.epilog_threads = 128
            self.mma_tiler_mn = (self.cta_m, self.cta_n)
            self.cta_group = tcgen05.CtaGroup.ONE
            self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
            self.cluster_shape = (1, self.split_k, 1)

            values_per_thread = (self.cta_m * self.cta_n) // self.epilog_threads
            if values_per_thread % 4 != 0:
                raise ValueError(
                    f"CTA tile ({self.cta_m}, {self.cta_n}) yields {values_per_thread} values/thread; "
                    "must be a multiple of 4 for st.async.v4 DSMEM reduction"
                )
            self.mailbox_elements = (self.split_k - 1) * self.epilog_threads * values_per_thread
            self.expected_transaction_bytes = self.mailbox_elements * _FP32_BYTES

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
        ) -> None:
            stages = self.num_ab_stage
            ab_dtype = mB.element_type
            mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
            block_idx = cute.arch.block_idx()
            bidx = block_idx[0]
            if cutlass.const_expr(self.split_k > 1):
                split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
                n_idx = block_idx[1] // self.split_k
            else:
                split_rank = Int32(0)
                n_idx = block_idx[1]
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
                sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
                alignment=_AB_BUFFER_ALIGN_BYTES,
            )

            acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
            c_tiler_mn = (self.cta_m, self.cta_n)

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
            bar_mma_epilog = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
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

            if cutlass.const_expr(self.split_k > 1):
                mailbox = cute_ext.allocate(
                    cutlass.Float32,
                    cute.AddressSpace.smem,
                    cute.make_layout(self.mailbox_elements),
                    alignment=_MAILBOX_ALIGN_BYTES,
                )
                bar_reduce = cute_ext.allocate(
                    cutlass.Int64,
                    cute.AddressSpace.smem,
                    cute.make_layout(1),
                    alignment=_MBARRIER_BYTES,
                ).iterator
            else:
                mailbox = sA
                bar_reduce = bar_mma_epilog

            if warp_idx == 0:
                with cute.arch.elect_one():
                    for i in range(stages):
                        cute.arch.mbarrier_init(bar_full + i, 2)
                        cute.arch.mbarrier_init(bar_empty + i, 1)
                    cute.arch.mbarrier_init(bar_mma_epilog, 1)
                    cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                    if cutlass.const_expr(self.split_k > 1):
                        cute.arch.mbarrier_init(bar_reduce, 1)

            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(self.split_k > 1):
                cute.arch.cluster_arrive_relaxed()
            else:
                cute.arch.barrier()

            # Front-heavy K chunks: first (k_tiles % split_k) ranks get base + 1 K-tiles.
            k_tiles = cute.size(mB, mode=[1]) // self.cta_k
            if cutlass.const_expr(self.split_k > 1):
                base = k_tiles // self.split_k
                extra = k_tiles - base * self.split_k
                k_tile_count = base
                k_tile_start = split_rank * base + extra
                if split_rank < extra:
                    k_tile_count = base + 1
                    k_tile_start = split_rank * base + split_rank
                cute.arch.cluster_wait()
            else:
                k_tile_count = k_tiles
                k_tile_start = Int32(0)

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
                self.dma_warp_b(
                    bar_full,
                    bar_empty,
                    cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                    sB,
                    cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                    k_tile_start,
                    k_tile_count,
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
            elif warp_idx >= 4:
                self.epilog_warp(
                    bar_mma_epilog,
                    bar_tmem_alloc,
                    tmem_base_ptr,
                    acc_layout,
                    cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                    cute.arch.thread_idx()[0] - 128,
                    mC.element_type,
                    _LayoutEnum.from_tensor(mC),
                    mailbox,
                    bar_reduce,
                    split_rank,
                )

            # Closing cluster / CTA barrier after all warps reconverge (and all epilogue
            # st.global / peer DSMEM st.async stores have retired) before releasing PDL dependents.
            if cutlass.const_expr(self.split_k > 1):
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
            else:
                cute.arch.barrier()

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

        @cute.experimental.jit
        def dma_warp_a(
            self,
            bar_full,
            bar_empty,
            tma_atom_a: cute.CopyAtom,
            tAgA_slice: cute.Tensor,
            tAsA: cute.Tensor,
            tx_bytes: cutlass.Constexpr,
            k_tile_start: cutlass.Int32,
            k_tile_count: cutlass.Int32,
        ) -> None:
            """Stream weight A tiles via TMA with ``EVICT_FIRST`` ahead of PDL wait."""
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
        def dma_warp_b(
            self,
            bar_full,
            bar_empty,
            g_tile: cute.Tensor,
            s_tile: cute.Tensor,
            cta_v_map: cute.Layout,
            k_tile_start: cutlass.Int32,
            k_tile_count: cutlass.Int32,
        ) -> None:
            """Wait on prior grid under PDL, stream activation B tiles, then drain producer."""
            stages = self.num_ab_stage
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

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
        def _drain_producer(
            self,
            bar_empty,
            empty_phase: cutlass.Int32,
            k_tile_count: cutlass.Int32,
        ) -> None:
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
            k_tile_count: cutlass.Int32,
        ) -> None:
            num_tmem_cols = self.num_tmem_cols
            cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
            _tcgen05_fence(before=True)
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

            tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
            accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
            mma_atom = cute.make_mma_atom(tiled_mma.op)

            full_phase = Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.num_ab_stage
                _mbarrier_test_wait_cta(bar_full + stage, full_phase)
                _tcgen05_fence(before=False)
                for k_block in range(mma_inst_tile_k):
                    if k_block == 0:
                        mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                    else:
                        mma_atom.set(tcgen05.Field.ACCUMULATE, True)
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

            _mbarrier_test_wait_cta(bar_tmem_alloc, Int32(0))
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            _mbarrier_test_wait_cta(bar_tmem_alloc, Int32(1))
            _tcgen05_fence(before=False)
            cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

        @cute.experimental.jit
        def epilog_warp(
            self,
            bar_mma_epilog,
            bar_tmem_alloc,
            tmem_base_ptr,
            acc_layout: cutlass.Constexpr,
            gD_tile: cute.Tensor,
            epi_tid: cutlass.Int32,
            c_dtype: cutlass.Constexpr,
            d_layout: cutlass.Constexpr,
            mailbox,
            bar_reduce,
            split_rank: cutlass.Int32,
        ) -> None:
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            _mbarrier_test_wait_cta(bar_tmem_alloc, Int32(0))
            _tcgen05_fence(before=False)

            acc_view = cute.make_tensor(
                cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
                acc_layout,
            )[((None, None), 0, 0, 0)]

            epi_tile = (self.cta_m, self.cta_n)
            tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
                sm100_utils.get_tmem_load_op(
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
                self.acc_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            rD = cute_ext.allocate(
                c_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

            _mbarrier_test_wait_cta(bar_mma_epilog, Int32(0))
            _tcgen05_fence(before=False)
            cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
            cute.arch.fence_view_async_tmem_load()
            _tcgen05_fence(before=True)
            cute.arch.mbarrier_arrive(bar_tmem_alloc)

            if cutlass.const_expr(self.split_k > 1):
                assert cute.size(rmem_layout) == self.mailbox_elements // (
                    (self.split_k - 1) * self.epilog_threads
                )
                values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
                values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
                group_stride = cutlass.const_expr(self.epilog_threads * 4)
                if split_rank != _OWNER_RANK:
                    peer_base = (split_rank - Int32(1)) * values_per_peer + epi_tid * Int32(4)
                    for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                        group = cutlass.const_expr(value_idx // 4)
                        _store_shared_remote_v4(
                            rAcc[value_idx],
                            rAcc[value_idx + 1],
                            rAcc[value_idx + 2],
                            rAcc[value_idx + 3],
                            mailbox.iterator + peer_base + Int32(group * group_stride),
                            bar_reduce,
                            Int32(_OWNER_RANK),
                        )
                else:
                    if epi_tid == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_reduce, self.expected_transaction_bytes
                        )
                    _mbarrier_test_wait_cluster(bar_reduce, Int32(0))
                    tid_off = epi_tid * Int32(4)
                    for peer in cutlass.range_constexpr(self.split_k - 1):
                        peer_off = Int32(peer * values_per_peer) + tid_off
                        for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                            group = cutlass.const_expr(value_idx // 4)
                            p0, p1, p2, p3 = _load_shared_f32x4(
                                mailbox.iterator + peer_off + Int32(group * group_stride)
                            )
                            s0, s1 = _add_f32x2(rAcc[value_idx], rAcc[value_idx + 1], p0, p1)
                            s2, s3 = _add_f32x2(rAcc[value_idx + 2], rAcc[value_idx + 3], p2, p3)
                            rAcc[value_idx] = s0
                            rAcc[value_idx + 1] = s1
                            rAcc[value_idx + 2] = s2
                            rAcc[value_idx + 3] = s3

            if split_rank == _OWNER_RANK:
                rD.store(rAcc.load().to(c_dtype))
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])

    Sm103SwapAbSplitKGemmKernel.kernel.set_name_prefix(
        Sm103SwapAbSplitKGemmKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    @cute.experimental.jit
    def _splitk_bmm_entry(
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

    class Sm103SwapAbSplitKGemmKernel:  # type: ignore[no-redef]
        """Placeholder class when CuTe-DSL is unavailable (CPU-only environments)."""

        def __init__(self, **_kwargs: Any) -> None:
            raise RuntimeError("CuTe-DSL is not available in this environment")


# ===========================================================================
# Kernel 2: Pair-Synchronized 2-CTA TGV CuTe-DSL GEMM (wraps FlashInfer TGV)
# ===========================================================================


if _HAS_CUTEDSL and _HAS_FLASHINFER_GEMM:

    class Sm103TgvPairSafeGemmKernel(_fi_tgv.TgvGemmCuteExtKernel):
        """FlashInfer TGV CuTe-DSL GEMM with cluster-synchronized 2-CTA TMEM teardown.

        In stock 2-CTA TGV, each CTA executes ``tcgen05.dealloc.cta_group::2`` immediately after
        its own epilogue finishes, which can race against a peer CTA that already exited (causing
        an SM CGA cluster-target-block-not-present exception). Here both CTAs meet at a cluster
        barrier before and after ``dealloc_tmem(is_two_cta=True)``.
        """

        @cute.experimental.kernel
        def kernel(
            self,
            mA: cute.Tensor,
            mB: cute.Tensor,
            mC: cute.Tensor,
            mBias: cute.Tensor,
        ) -> None:
            dma_stage = self.num_ab_stage
            a_major = _LayoutEnum.from_tensor(mA).mma_major_mode()
            b_major = _LayoutEnum.from_tensor(mB).mma_major_mode()
            ab_dtype = mA.element_type
            c_dtype = mC.element_type
            d_layout = _LayoutEnum.from_tensor(mC)

            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                ab_dtype,
                ab_dtype,
                a_major,
                b_major,
                self.acc_dtype,
                self.cta_group,
                self.mma_tiler_mn,
            )
            num_mma_ctas = cute.size(tiled_mma.thr_id.shape)
            mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
            mma_inst_tile_k = self.cta_k // mma_inst_shape_k

            mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
            a_tiler_mk = (self.cta_m, self.cta_k)
            b_tiler_nk = (self.cta_n // num_mma_ctas, self.cta_k)
            c_tiler_mn = (self.cta_m, self.cta_n)

            bidx, bidy, bidz = cute.arch.block_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx, _, _ = cute.arch.thread_idx()

            leader_rank = cutlass.Int32(0)
            if cutlass.const_expr(self.use_2cta):
                cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
                is_leader = cta_rank_in_cluster == 0
            else:
                cta_rank_in_cluster = leader_rank
                is_leader = cutlass.Boolean(True)

            sA = cute_ext.allocate(
                ab_dtype,
                cute.AddressSpace.smem,
                sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, dma_stage),
                alignment=1024,
            )
            sB = cute_ext.allocate(
                ab_dtype,
                cute.AddressSpace.smem,
                sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, dma_stage),
                alignment=1024,
            )
            acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)

            bar_full = cute_ext.allocate(
                cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(dma_stage), alignment=8
            ).iterator
            bar_empty = cute_ext.allocate(
                cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(dma_stage), alignment=8
            ).iterator
            bar_tma_epilog = cute_ext.allocate(
                cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
            ).iterator
            bar_mma_epilog = cute_ext.allocate(
                cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
            ).iterator
            bar_tmem_alloc = cute_ext.allocate(
                cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
            ).iterator
            tmem_base_ptr = cute_ext.allocate(
                cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4
            ).iterator

            if warp_idx == 0:
                with cute.arch.elect_one():
                    for i in range(dma_stage):
                        cute.arch.mbarrier_init(bar_full + i, 2 * num_mma_ctas)
                    for i in range(dma_stage):
                        cute.arch.mbarrier_init(bar_empty + i, 1)
                    cute.arch.mbarrier_init(bar_tma_epilog, 32)
                    cute.arch.mbarrier_init(bar_mma_epilog, 1)
                    cute.arch.mbarrier_init(bar_tmem_alloc, 160)

            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(self.use_2cta):
                cute.arch.cluster_arrive_relaxed()
            else:
                cute.arch.barrier()

            k_tile_count = cute.ceil_div(cute.size(mA, mode=[1]), self.cta_k)
            a_cta_v_map = cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A")
            b_cta_v_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")

            gA_tile = cute.local_tile(mA, a_tiler_mk, (bidx, None, bidz))
            if cutlass.const_expr(self.use_2cta):
                gB_n_idx = bidy * num_mma_ctas + cta_rank_in_cluster
            else:
                gB_n_idx = bidy
            gB_tile = cute.local_tile(mB, b_tiler_nk, (gB_n_idx, None, bidz))
            gD_tile = cute.local_tile(mC, c_tiler_mn, (bidx, bidy, bidz))
            gBias_tile = cute.local_tile(mBias, c_tiler_mn, (bidx, bidy, bidz))

            if cutlass.const_expr(self.use_2cta):
                cute.arch.cluster_wait()

            if warp_idx == 0:
                self.dma_a_warp(
                    bar_full, bar_empty, leader_rank, gA_tile, sA, a_cta_v_map, k_tile_count
                )
            elif warp_idx == 1:
                self.dma_b_warp(
                    bar_full,
                    bar_empty,
                    bar_tma_epilog,
                    leader_rank,
                    gB_tile,
                    sB,
                    b_cta_v_map,
                    k_tile_count,
                )
            elif warp_idx == 2:
                self.mma_warp(
                    is_leader,
                    bar_full,
                    bar_empty,
                    bar_mma_epilog,
                    bar_tmem_alloc,
                    tiled_mma,
                    sA,
                    sB,
                    tmem_base_ptr,
                    acc_layout,
                    mma_inst_tile_k,
                    k_tile_count,
                )
            elif warp_idx >= 4:
                self.epilog_warp(
                    bar_tma_epilog,
                    bar_mma_epilog,
                    bar_tmem_alloc,
                    tmem_base_ptr,
                    acc_layout,
                    gD_tile,
                    gBias_tile,
                    tidx - 128,
                    c_dtype,
                    d_layout,
                )

            self._pair_teardown(warp_idx, tmem_base_ptr)

        @cute.experimental.jit
        def dma_a_warp(
            self,
            bar_full,
            bar_empty,
            leader_rank: cutlass.Int32,
            gA_tile: cute.Tensor,
            sA: cute.Tensor,
            a_cta_v_map: cute.Layout,
            k_tile_count: cutlass.Int32,
        ) -> None:
            """Stream A tiles via TMA without premature ``griddepcontrol_launch_dependents``.

            Unlike stock ``TgvGemmCuteExtKernel.dma_a_warp``, PDL dependent launch is deferred
            to :meth:`_pair_teardown` strictly after ``epilog_warp`` completes all ``st.global``
            stores and cluster/CTA reconvergence.
            """
            dma_stage = self.num_ab_stage
            empty_phase = cutlass.Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % dma_stage
                cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_full + stage,
                        cute.size_in_bytes(
                            sA.element_type,
                            cute.slice_(sA.layout, (None, None, None, 0)),
                        ),
                        peer_cta_rank_in_cluster=leader_rank if self.use_2cta else None,
                    )
                cute_ext.tma_load(
                    gA_tile[None, None, k_tile],
                    sA[None, None, None, stage],
                    (bar_full + stage).value,
                    cta_v_map=a_cta_v_map,
                    tma_operation_type=self.tma_op,
                    update_expect_tx=False,
                )
                if stage == (dma_stage - 1):
                    empty_phase = empty_phase ^ 1

            for k_tile in cutlass.range(dma_stage, unroll=1):
                stage = (k_tile + k_tile_count) % dma_stage
                cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                if stage == (dma_stage - 1):
                    empty_phase = empty_phase ^ 1

        @cute.experimental.jit
        def mma_warp(
            self,
            is_leader: cutlass.Boolean,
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
            k_tile_count: cutlass.Int32,
        ) -> None:
            dma_stage = self.num_ab_stage
            num_tmem_cols = 256
            cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=self.use_2cta)
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=self.use_2cta)

            tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
            acc_view = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]

            if is_leader:
                mma_atom = cute.make_mma_atom(tiled_mma.op)
                commit_mask = 0b11 if self.use_2cta else None
                full_phase = cutlass.Int32(0)
                for k_tile in cutlass.range(k_tile_count, unroll=1):
                    stage = k_tile % dma_stage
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
                            acc_view,
                        )
                    with cute.arch.elect_one():
                        tcgen05.commit(bar_empty + stage, commit_mask, self.cta_group)
                    if (k_tile % dma_stage) == (dma_stage - 1):
                        full_phase = full_phase ^ 1
                with cute.arch.elect_one():
                    tcgen05.commit(bar_mma_epilog, commit_mask, self.cta_group)

            cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
            if cutlass.const_expr(not self.use_2cta):
                cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

        @cute.experimental.jit
        def _pair_teardown(self, warp_idx, tmem_base_ptr) -> None:
            if cutlass.const_expr(self.use_2cta):
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                if warp_idx == 2:
                    tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
                    cute.arch.dealloc_tmem(tmem_ptr, 256, is_two_cta=True)
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
            else:
                cute.arch.barrier()

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    Sm103TgvPairSafeGemmKernel.kernel.set_name_prefix(
        Sm103TgvPairSafeGemmKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

else:  # pragma: no cover - CPU-only stub

    class Sm103TgvPairSafeGemmKernel:  # type: ignore[no-redef]
        """Placeholder class when CuTe-DSL / FlashInfer TGV is unavailable."""

        def __init__(self, **_kwargs: Any) -> None:
            raise RuntimeError("CuTe-DSL / FlashInfer TGV is not available in this environment")


# ===========================================================================
# Compilation, swap-AB tensor marshaling & execution wrappers
# ===========================================================================


def _detect_leading_dim(tensor: torch.Tensor, preferred_dim: int | None = None) -> int:
    """Return the stride-1 dimension in ``[1, ndim)``, handling ``size == 1`` ties cleanly.

    When an axis has extent ``1`` (e.g. ``N == 1`` with row-major ``weight_t [K, 1]`` whose
    transpose has shape ``(1, 1, K)`` and stride ``(K, 1, 1)``), multiple dimensions carry
    ``stride == 1``. Prefer a stride-1 dimension with ``size > 1`` first, then ``preferred_dim``
    if its stride is 1, and finally the innermost stride-1 dimension so K-major/N-major layout
    classification never flips spuriously on unit-extent shapes.
    """
    strides = tensor.stride()
    shape = tensor.shape
    candidates = [dim for dim in range(1, tensor.ndim) if strides[dim] == 1]
    if not candidates:
        raise ValueError(f"Tensor of shape {tuple(shape)} stride {strides} has no stride-1 dim")
    if len(candidates) == 1:
        return candidates[0]
    non_unit = [dim for dim in candidates if shape[dim] > 1]
    if len(non_unit) == 1:
        return non_unit[0]
    if preferred_dim is not None and preferred_dim in candidates:
        return preferred_dim
    return candidates[-1]


def _from_dlpack_dynamic(tensor: torch.Tensor, leading_dim: int, assumed_align: int = 32):
    return from_dlpack(tensor.detach(), assumed_align=assumed_align).mark_layout_dynamic(
        leading_dim=leading_dim
    )


def _make_layout_tensor(
    shape: tuple[int, ...], dtype: torch.dtype, leading_dim: int, device: torch.device
) -> torch.Tensor:
    perm = [d for d in range(len(shape)) if d != leading_dim] + [leading_dim]
    t = torch.empty(tuple(shape[d] for d in perm), dtype=dtype, device=device)
    inv = [perm.index(d) for d in range(len(shape))]
    return t.permute(inv)


def _detect_swap_leading_dims(
    a: torch.Tensor, w_t: torch.Tensor, out: torch.Tensor
) -> tuple[int, int, int]:
    """Detect ``(a_leading, b_leading, c_leading)`` for swap-AB views without touching CuTe."""
    a_swap = w_t.unsqueeze(0).transpose(-2, -1)  # (1, N, K) -> preferred K-major dim=2
    b_swap = a.unsqueeze(0).transpose(-2, -1)  # (1, K, M) -> preferred K-major dim=1
    c_swap = out.unsqueeze(0).transpose(-2, -1)  # (1, N, M) -> preferred M-major dim=1
    return (
        _detect_leading_dim(a_swap, preferred_dim=2),
        _detect_leading_dim(b_swap, preferred_dim=1),
        _detect_leading_dim(c_swap, preferred_dim=1),
    )


def _to_cute_swap(a: torch.Tensor, w_t: torch.Tensor, out: torch.Tensor):
    tensors = (
        w_t.unsqueeze(0).transpose(-2, -1),
        a.unsqueeze(0).transpose(-2, -1),
        out.unsqueeze(0).transpose(-2, -1),
    )
    preferred = (2, 1, 1)
    leading_dims = tuple(
        _detect_leading_dim(t, preferred_dim=pref)
        for t, pref in zip(tensors, preferred, strict=True)
    )
    return (
        *(_from_dlpack_dynamic(t, ld) for t, ld in zip(tensors, leading_dims, strict=True)),
        leading_dims,
    )


def _direct_kernel_accepts_num_rows() -> bool:
    """Return True if FlashInfer's ``DirectDenseGemmKernel.__init__`` takes ``num_rows`` (<=0.6.18)."""
    if _fi_direct is None:
        return False
    kernel_cls = getattr(_fi_direct, "DirectDenseGemmKernel", None)
    if kernel_cls is None:
        return False
    try:
        return "num_rows" in inspect.signature(kernel_cls.__init__).parameters
    except (TypeError, ValueError):
        return False


def _direct_supports_public_run() -> bool:
    """Return True when FlashInfer exposes ``run_direct_dense`` (preferred public API on 0.7.3+)."""
    return _fi_direct is not None and callable(getattr(_fi_direct, "run_direct_dense", None))


def _direct_cache_key(
    tactic: LowMBf16Tactic,
    m: int,
    n: int,
    k: int,
    pdl: bool,
    device_index: int,
    dtype: torch.dtype,
) -> tuple[Any, ...]:
    rows_per_block = _direct_rows_per_block(int(m))
    # FlashInfer >= 0.7.3 compiles DirectDenseGemmKernel dynamically in M keyed by
    # (device_index, dtype, n, k, DirectTactic(block_size, outputs_per_block, rows_per_block), pdl).
    # Keep m in the key only for legacy FlashInfer <= 0.6.18 static-M kernels that take num_rows.
    key_m = int(m) if _direct_kernel_accepts_num_rows() else 0
    return (
        tactic.as_key(),
        key_m,
        int(n),
        int(k),
        int(rows_per_block),
        bool(pdl),
        int(device_index),
        dtype,
    )


def _warp_splitk_cache_key(
    tactic: LowMBf16Tactic,
    n: int,
    k: int,
    pdl: bool,
    device_index: int,
    dtype: torch.dtype,
) -> tuple[Any, ...]:
    return (tactic.as_key(), int(n), int(k), bool(pdl), int(device_index), dtype)


def _splitk_cache_key(
    tactic: LowMBf16Tactic,
    pdl: bool,
    leading_dims: tuple[int, int, int],
    device_index: int,
    dtype: torch.dtype,
) -> tuple[Any, ...]:
    return (tactic.as_key(), bool(pdl), leading_dims, int(device_index), dtype)


def _tgv_cache_key(
    tactic: LowMBf16Tactic,
    pdl: bool,
    leading_dims: tuple[int, int, int],
    device_index: int,
    dtype: torch.dtype,
) -> tuple[Any, ...]:
    return (tactic.as_key(), bool(pdl), leading_dims, int(device_index), dtype)


def _is_tactic_compiled(
    tactic: LowMBf16Tactic,
    a: torch.Tensor,
    w_t: torch.Tensor,
    out: torch.Tensor,
    *,
    pdl: bool,
) -> bool:
    """Return True if the compiled kernel for ``(tactic, a, w_t, out, pdl)`` is already cached."""
    device_index = 0 if a.device.index is None else int(a.device.index)
    if tactic.kind == "direct":
        m, k = int(a.shape[0]), int(a.shape[1])
        n = int(w_t.shape[1])
        return _direct_cache_key(tactic, m, n, k, pdl, device_index, a.dtype) in _COMPILED_DIRECT
    if tactic.kind == "warp_splitk":
        k = int(a.shape[1])
        n = int(w_t.shape[1])
        return (
            _warp_splitk_cache_key(tactic, n, k, pdl, device_index, a.dtype)
            in _COMPILED_WARP_SPLITK
        )
    if tactic.kind == "splitk":
        leading_dims = _detect_swap_leading_dims(a, w_t, out)
        return (
            _splitk_cache_key(tactic, pdl, leading_dims, device_index, a.dtype) in _COMPILED_SPLITK
        )
    if tactic.kind == "tgv":
        leading_dims = _detect_swap_leading_dims(a, w_t, out)
        return _tgv_cache_key(tactic, pdl, leading_dims, device_index, a.dtype) in _COMPILED_TGV
    if tactic.kind == "persistent":
        leading_dims = _detect_swap_leading_dims(a, w_t, out)
        return is_persistent_tactic_compiled(
            tactic.as_key(), pdl, leading_dims, device_index, a.dtype
        )
    return False


def _is_stream_capturing(device: torch.device) -> bool:
    if not torch.cuda.is_available() or device.type != "cuda":
        return False
    try:
        with torch.cuda.device(device):
            return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


def _get_compiled_direct(
    tactic: LowMBf16Tactic,
    m: int,
    n: int,
    k: int,
    pdl: bool,
    device_index: int,
    dtype: torch.dtype,
):
    key = _direct_cache_key(tactic, m, n, k, pdl, device_index, dtype)
    hit = _COMPILED_DIRECT.get(key)
    if hit is not None:
        return hit
    with _COMPILE_LOCK:
        hit = _COMPILED_DIRECT.get(key)
        if hit is not None:
            return hit
        if dtype != torch.bfloat16:
            raise ValueError(f"direct GEMM supports BF16; got {dtype}")
        cuda_device = torch.device("cuda", device_index)
        rows_per_block = _direct_rows_per_block(int(m))
        direct_tactic = _fi_direct.DirectTactic(
            tactic.block_size, tactic.outputs_per_block, rows_per_block
        )
        # Prefer FlashInfer's public dynamic-M API (`run_direct_dense`) when available
        # and `DirectDenseGemmKernel.__init__` no longer accepts `num_rows`.
        if _direct_supports_public_run() and not _direct_kernel_accepts_num_rows():
            with torch.cuda.device(cuda_device):
                get_fi_kernel = getattr(_fi_direct, "_get_compiled_direct_kernel", None)
                if callable(get_fi_kernel):
                    get_fi_kernel(
                        int(device_index),
                        dtype,
                        int(n),
                        int(k),
                        direct_tactic,
                        bool(pdl),
                    )
            _COMPILED_DIRECT[key] = _fi_direct.run_direct_dense
            return _COMPILED_DIRECT[key]

        with torch.cuda.device(cuda_device):
            ctor_kwargs: dict[str, Any] = {
                "element_type": cutlass.BFloat16,
                "k_extent": int(k),
                "tactic": direct_tactic,
                "use_pdl": bool(pdl),
            }
            if _direct_kernel_accepts_num_rows():
                ctor_kwargs["num_rows"] = int(m)
            kernel = _fi_direct.DirectDenseGemmKernel(**ctor_kwargs)
            repr_tensors = tuple(
                from_dlpack(tensor, assumed_align=32)
                for tensor in (
                    torch.empty((int(m), int(k)), dtype=dtype, device=cuda_device),
                    torch.empty((int(n), int(k)), dtype=dtype, device=cuda_device),
                    torch.empty((int(m), int(n)), dtype=dtype, device=cuda_device),
                )
            )
            compiled = cute_ext.compile(
                kernel,
                *repr_tensors,
                make_fake_stream(),
                options=_fi_direct._COMPILE_OPTIONS,
            )
            _COMPILED_DIRECT[key] = compiled
            return compiled


def _get_compiled_splitk(
    tactic: LowMBf16Tactic,
    pdl: bool,
    leading_dims: tuple[int, int, int],
    device_index: int,
    dtype: torch.dtype,
):
    key = _splitk_cache_key(tactic, pdl, leading_dims, device_index, dtype)
    hit = _COMPILED_SPLITK.get(key)
    if hit is not None:
        return hit
    with _COMPILE_LOCK:
        hit = _COMPILED_SPLITK.get(key)
        if hit is not None:
            return hit
        cuda_device = torch.device("cuda", device_index)
        with torch.cuda.device(cuda_device):
            kernel = Sm103SwapAbSplitKGemmKernel(
                mma_m=tactic.mma_m,
                mma_n=tactic.mma_n,
                split_k=tactic.split_k,
                ab_stages=tactic.ab_stages,
                use_pdl=bool(pdl),
                arch="sm_103",
            )
            a_ld, b_ld, c_ld = leading_dims
            repr_tensors = tuple(
                _from_dlpack_dynamic(_make_layout_tensor(shape, dtype, ld, cuda_device), ld)
                for shape, ld in (
                    ((1, 64, _CTA_K), a_ld),
                    ((1, _CTA_K, 8), b_ld),
                    ((1, 64, 8), c_ld),
                )
            )
            compiled = cute_ext.compile(
                _splitk_bmm_entry, kernel, *repr_tensors, make_fake_stream()
            )
            _COMPILED_SPLITK[key] = compiled
            return compiled


def _get_compiled_tgv(
    tactic: LowMBf16Tactic,
    pdl: bool,
    leading_dims: tuple[int, int, int],
    device_index: int,
    dtype: torch.dtype,
):
    key = _tgv_cache_key(tactic, pdl, leading_dims, device_index, dtype)
    hit = _COMPILED_TGV.get(key)
    if hit is not None:
        return hit
    with _COMPILE_LOCK:
        hit = _COMPILED_TGV.get(key)
        if hit is not None:
            return hit
        cuda_device = torch.device("cuda", device_index)
        with torch.cuda.device(cuda_device):
            gemm = Sm103TgvPairSafeGemmKernel(
                acc_dtype=cutlass.Float32,
                cta_m=tactic.mma_m,
                cta_n=tactic.mma_n,
                cta_k=_CTA_K,
                num_ab_stage=tactic.ab_stages,
                use_2cta=tactic.use_2cta,
                use_pdl=bool(pdl),
                pdl_launch=bool(pdl),
                has_bias=False,
            )
            ra, rb, rc, _ = _fi_tgv._make_compile_repr_tensors(dtype, False, *leading_dims)
            compiled = cute_ext.compile(_fi_tgv._bmm_no_bias, gemm, ra, rb, rc, make_fake_stream())
            _COMPILED_TGV[key] = compiled
            return compiled


def _canonicalize_2d_row_major_stride(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy canonicalize 2-D contiguous tensors with non-canonical ``stride(0)`` (PyTorch M=1 quirk).

    On PyTorch ``M=1`` column slices such as ``normed_embed[:, k0:k1].contiguous()`` (TP4/TP8 MTP
    draft warmup), ``t.shape == (1, K)`` retains ``t.stride() == (H, 1)`` with ``H != K`` because
    PyTorch treats unit-row tensors as contiguous. CuTe-DSL ``mark_compact_shape_dynamic`` inside
    FlashInfer ``run_direct_dense`` rejects ``stride(0) != shape(1)`` with
    ``RuntimeError: The stride_order is not consistent with the layout``.
    """
    if t.ndim == 2 and t.is_contiguous() and t.stride(0) != t.shape[1]:
        return torch.as_strided(t, (int(t.shape[0]), int(t.shape[1])), (int(t.shape[1]), 1))
    return t


def _canonicalize_2d_col_major_stride(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy canonicalize 2-D col-major ``w_t [K, N]`` when ``N == 1`` has non-canonical ``stride(1)``."""
    if t.ndim == 2 and t.shape[1] == 1 and t.stride(0) == 1 and t.stride(1) != t.shape[0]:
        return torch.as_strided(t, (int(t.shape[0]), 1), (1, int(t.shape[0])))
    return t


def _launch_tactic(
    tactic: LowMBf16Tactic,
    a: torch.Tensor,
    w_t: torch.Tensor,
    out: torch.Tensor,
    *,
    pdl: bool,
) -> torch.Tensor:
    """Execute one validated SM103 CuTe-DSL BF16 GEMM tactic into ``out``."""
    a_det = _canonicalize_2d_row_major_stride(a.detach())
    w_t_det = _canonicalize_2d_col_major_stride(w_t.detach())
    out_det = _canonicalize_2d_row_major_stride(out.detach())
    device_index = (
        torch.cuda.current_device()
        if (a_det.device.index is None and torch.cuda.is_available())
        else (0 if a_det.device.index is None else int(a_det.device.index))
    )

    if tactic.kind == "direct":
        if not _HAS_FLASHINFER_GEMM:
            raise RuntimeError("flashinfer.gemm.kernels.dense_bf16_gemm_direct is unavailable")
        m, k = int(a_det.shape[0]), int(a_det.shape[1])
        n = int(w_t_det.shape[1])
        rows_per_block = _direct_rows_per_block(m)
        direct_tactic = _fi_direct.DirectTactic(
            tactic.block_size, tactic.outputs_per_block, rows_per_block
        )
        key = _direct_cache_key(tactic, m, n, k, pdl, device_index, a_det.dtype)
        with torch.cuda.device(a_det.device):
            if _direct_supports_public_run() and not _direct_kernel_accepts_num_rows():
                _fi_direct.run_direct_dense(a_det, w_t_det, out_det, bool(pdl), direct_tactic)
                _COMPILED_DIRECT[key] = _fi_direct.run_direct_dense
            else:
                _fi_direct._validate_runtime_tensors(a_det, w_t_det, out_det, direct_tactic)
                compiled = _get_compiled_direct(tactic, m, n, k, pdl, device_index, a_det.dtype)
                if compiled is _fi_direct.run_direct_dense:
                    _fi_direct.run_direct_dense(a_det, w_t_det, out_det, bool(pdl), direct_tactic)
                else:
                    tensors = tuple(
                        from_dlpack(t, assumed_align=32) for t in (a_det, w_t_det.T, out_det)
                    )
                    stream = _cuda.CUstream(torch.cuda.current_stream(a_det.device).cuda_stream)
                    compiled(*tensors, stream)
        return out

    if tactic.kind == "warp_splitk":
        if not _HAS_FLASHINFER_WARP_SPLITK or _fi_warp_splitk is None:
            raise RuntimeError("flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk is unavailable")
        k = int(a_det.shape[1])
        n = int(w_t_det.shape[1])
        warp_tactic = _fi_warp_splitk.WarpSplitKTactic(
            tactic.mma_m,
            tactic.mma_n,
            tactic.k_tile,
            tactic.ab_stages,
            tactic.b_loaders,
        )
        key = _warp_splitk_cache_key(tactic, n, k, pdl, device_index, a_det.dtype)
        with torch.cuda.device(a_det.device):
            _fi_warp_splitk.run_warp_splitk_dense(a_det, w_t_det, out_det, bool(pdl), warp_tactic)
            _COMPILED_WARP_SPLITK[key] = _fi_warp_splitk.run_warp_splitk_dense
        return out

    if tactic.kind == "splitk":
        with torch.cuda.device(a_det.device):
            t_a, t_b, t_c, leading_dims = _to_cute_swap(a_det, w_t_det, out_det)
            compiled = _get_compiled_splitk(tactic, pdl, leading_dims, device_index, a_det.dtype)
            stream = _cuda.CUstream(torch.cuda.current_stream(a_det.device).cuda_stream)
            compiled(t_a, t_b, t_c, stream)
        return out

    if tactic.kind == "tgv":
        if not _HAS_FLASHINFER_GEMM:
            raise RuntimeError("flashinfer.gemm.kernels.tgv_gemm_cute_ext is unavailable")
        with torch.cuda.device(a_det.device):
            a_, b_, c_, leading_dims = _to_cute_swap(a_det, w_t_det, out_det)
            compiled = _get_compiled_tgv(tactic, pdl, leading_dims, device_index, a_det.dtype)
            stream = _cuda.CUstream(torch.cuda.current_stream(a_det.device).cuda_stream)
            compiled(a_, b_, c_, stream)
        return out

    if tactic.kind == "persistent":
        cta_k = tactic.k_tile if tactic.k_tile > 0 else _CTA_K
        with torch.cuda.device(a_det.device):
            t_a, t_b, t_c, leading_dims = _to_cute_swap(a_det, w_t_det, out_det)
            launch_persistent_bf16_gemm(
                tactic_key=tactic.as_key(),
                cta_m=tactic.mma_m,
                cta_n=tactic.mma_n,
                cta_k=cta_k,
                ab_stages=tactic.ab_stages,
                use_2cta=tactic.use_2cta,
                acc_stages=2,
                t_a=t_a,
                t_b=t_b,
                t_c=t_c,
                leading_dims=leading_dims,
                device=a_det.device,
                device_index=device_index,
                dtype=a_det.dtype,
                pdl=pdl,
            )
        return out

    raise ValueError(f"Cannot launch non-CuTe-DSL tactic {tactic}")


def _cublas_or_ref_linear(
    a: torch.Tensor,
    weight: torch.Tensor,
    *,
    weight_t: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Clean fallback to ``torch.ops.trtllm.cublas_mm`` on CUDA or ``F.linear`` on CPU."""
    if a.shape[0] == 0:
        if out is not None:
            return out
        return a.new_empty((0, weight.shape[0]), dtype=a.dtype)
    if (
        a.is_cuda
        and weight.is_cuda
        and a.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        try:
            cublas_op = torch.ops.trtllm.cublas_mm
        except AttributeError:
            cublas_op = None
        if cublas_op is not None:
            w_t = weight.t() if weight_t is None else weight_t
            res = cublas_op(a, w_t, None, None, 0, None)
            if out is not None:
                out.copy_(res)
                return out
            return res
    res = F.linear(a, weight)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _fallback_splitk_or_none(
    m: int,
    n: int,
    k: int,
    *,
    rejected: set[tuple[LowMBf16Tactic, int, int]] | None = None,
) -> LowMBf16Tactic | None:
    """Resolve a non-rejected ``splitk`` fallback tactic for ``(m, n, k)``, or ``None`` for ``cublas_mm``."""
    rej = _REJECTED_TACTICS if rejected is None else rejected
    # Try the baseline ML5_SM103_LOWM_SHAPES table first (exact tuned splitk/tgv/direct tactics).
    base_rows = ML5_SM103_LOWM_SHAPES.get((n, k))
    if base_rows is not None:
        for b_bound, b_tactic in base_rows:
            if m <= b_bound:
                if b_tactic.kind == "splitk" and (b_tactic, n, k) not in rej:
                    try:
                        validate_low_m_tactic(b_tactic, m, n, k)
                        return b_tactic
                    except ValueError:
                        pass
                break
    # Otherwise fall back to the self-contained SM103 heuristic splitk tactic (using max(2, m)
    # so M=1 does not pick direct when direct itself was rejected or unavailable).
    fallback_sk = _heuristic_splitk_tactic(max(2, m), n, k)
    if fallback_sk.kind == "splitk" and (fallback_sk, n, k) not in rej:
        try:
            validate_low_m_tactic(fallback_sk, m, n, k)
            return fallback_sk
        except ValueError:
            pass
    return None


def _reject_tactic(tactic: LowMBf16Tactic, n: int, k: int) -> bool:
    """Record ``(tactic, n, k)`` in ``_REJECTED_TACTICS``; return True if newly added."""
    key = (tactic, int(n), int(k))
    with _COMPILE_LOCK:
        if key in _REJECTED_TACTICS:
            return False
        _REJECTED_TACTICS.add(key)
        return True


def _resolve_runtime_tactic(
    m: int,
    n: int,
    k: int,
    *,
    max_m: int | None = None,
    allow_heuristic: bool = True,
    plan_table: Mapping[tuple[int, int], _PlanRows] | None = None,
    device_index: int | None = None,
    pdl: bool | None = None,
) -> LowMBf16Tactic | None:
    """Resolve the active runtime tactic including AutoTuner winners, degradation, and blacklist."""
    if (
        plan_table is None
        and device_index is not None
        and sm103_highbw_bf16_v2_enabled()
        and sm103_highbw_bf16_v2_autotune_enabled()
    ):
        eff_max_m = sm103_low_m_bf16_max_m() if max_m is None else int(max_m)
        if 1 <= m <= eff_max_m and k % _CTA_K == 0:
            use_pdl = sm103_low_m_bf16_pdl_enabled() if pdl is None else bool(pdl)
            tuned = lookup_autotuned_tactic(device_index, m, n, k, use_pdl)
            if tuned is not None:
                if tuned.kind == "cublas":
                    return None
                if (tuned, int(n), int(k)) not in _REJECTED_TACTICS:
                    return tuned
    try:
        tactic = select_ml5_low_m_tactic(
            m,
            n,
            k,
            max_m=max_m,
            allow_heuristic=allow_heuristic,
            plan_table=plan_table,
        )
    except ValueError as exc:
        _LOGGER.warning(
            "SM103 low-M BF16 GEMM rejected invalid tactic for (M=%d, N=%d, K=%d): %s; "
            "falling back to splitk/cublas_mm",
            m,
            n,
            k,
            exc,
        )
        return _fallback_splitk_or_none(m, n, k)
    if tactic.kind == "cublas":
        return None
    if (tactic, int(n), int(k)) in _REJECTED_TACTICS:
        if tactic.kind == "splitk":
            return None
        return _fallback_splitk_or_none(m, n, k)
    if tactic.kind == "warp_splitk" and not _HAS_FLASHINFER_WARP_SPLITK:
        return _fallback_splitk_or_none(m, n, k)
    if tactic.kind in ("direct", "tgv") and not _HAS_FLASHINFER_GEMM:
        # Cleanly degrade direct/tgv to self-contained split-K when FlashInfer is absent.
        return _fallback_splitk_or_none(m, n, k)
    return tactic


def can_use_sm103_low_m_bf16_gemm(
    a: torch.Tensor,
    weight: torch.Tensor,
    *,
    weight_t: torch.Tensor | None = None,
    max_m: int | None = None,
    allow_heuristic: bool = True,
    plan_table: Mapping[tuple[int, int], _PlanRows] | None = None,
    pdl: bool | None = None,
) -> LowMBf16Tactic | None:
    """Return the selected :class:`LowMBf16Tactic` if ``a @ weight.T`` qualifies, else ``None``.

    Enforces every runtime safety guard before touching CuTe-DSL:
      - ``sm103_lowm_bf16 != 0``,
      - CUDA SM100/SM103 Blackwell device + CuTe-DSL present,
      - 2D BF16 contiguous row-major ``a [M, K]`` & ``weight [N, K]`` (and dense column-major
        ``weight_t [K, N]`` when provided),
      - 32-byte pointer alignment on ``a`` and ``weight``,
      - ``1 <= M <= max_m`` and valid tactic in ``ML5_SM103_HIGHBW_V2_SHAPES`` / ``ML5_SM103_LOWM_SHAPES`` (or
      heuristic).
    """
    if not sm103_low_m_bf16_gemm_enabled():
        return None
    if a.ndim != 2 or weight.ndim != 2:
        return None
    if a.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if not a.is_cuda or weight.device != a.device:
        return None
    if not a.is_contiguous() or not weight.is_contiguous():
        return None
    if weight_t is not None:
        if (
            weight_t.ndim != 2
            or weight_t.shape != (weight.shape[1], weight.shape[0])
            or weight_t.dtype != torch.bfloat16
            or weight_t.device != a.device
            or not weight_t.t().is_contiguous()
            or weight_t.data_ptr() % 32 != 0
        ):
            return None
    if a.data_ptr() % 32 != 0 or weight.data_ptr() % 32 != 0:
        return None
    m, k = int(a.shape[0]), int(a.shape[1])
    n, wk = int(weight.shape[0]), int(weight.shape[1])
    if k != wk:
        return None
    if not is_sm103_low_m_bf16_gemm_available(a.device):
        return None
    dev_idx = (
        torch.cuda.current_device()
        if (a.device.index is None and torch.cuda.is_available())
        else (0 if a.device.index is None else int(a.device.index))
    )
    return _resolve_runtime_tactic(
        m,
        n,
        k,
        max_m=max_m,
        allow_heuristic=allow_heuristic,
        plan_table=plan_table,
        device_index=dev_idx,
        pdl=pdl,
    )


def low_m_bf16_gemm_ref(a: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Exact FP32-accumulated BF16 reference ``(a.float() @ weight.float().T).to(bfloat16)``."""
    if a.ndim != 2 or weight.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors, got a={tuple(a.shape)}, weight={tuple(weight.shape)}"
        )
    if a.shape[1] != weight.shape[1]:
        raise ValueError(f"K mismatch: a={tuple(a.shape)}, weight={tuple(weight.shape)}")
    if a.shape[0] == 0:
        return a.new_empty((0, weight.shape[0]), dtype=a.dtype)
    if not a.is_cuda:
        return (a.float() @ weight.float().t()).to(a.dtype)
    # Disable TF32 to keep the reference strictly true-FP32 on CUDA.
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        return (a.float() @ weight.float().t()).to(a.dtype)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def low_m_bf16_gemm(
    a: torch.Tensor,
    weight: torch.Tensor,
    *,
    weight_t: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    pdl: bool | None = None,
    max_m: int | None = None,
    allow_heuristic: bool = True,
    plan_table: Mapping[tuple[int, int], _PlanRows] | None = None,
) -> torch.Tensor:
    """Compute ``a @ weight.T`` using SM103 low-M CuTe-DSL BF16 GEMMs when eligible, else ``cublas_mm``.

    Accepts 2D ``[M, K]`` (or higher-rank ``[..., K]``, flattened transparently) BF16 activations
    and row-major ``weight [N, K]``. When ``out`` is supplied on CUDA for an eligible low-M call,
    writes directly into ``out`` (zero extra output allocation — ideal for static CUDA-graph
    scratch buffers!).
    """
    orig_ndim = a.ndim
    if orig_ndim < 2:
        raise ValueError(f"Expected activation with ndim >= 2, got shape {tuple(a.shape)}")
    if orig_ndim > 2:
        leading_shape = a.shape[:-1]
        expected_out_shape = (*leading_shape, weight.shape[0])
        a_2d = a.reshape(-1, a.shape[-1])
        out_2d: torch.Tensor | None = None
        needs_copy_back = False
        if out is not None:
            if tuple(out.shape) != expected_out_shape:
                raise ValueError(f"Expected out shape {expected_out_shape}, got {tuple(out.shape)}")
            try:
                out_2d = out.view(-1, weight.shape[0])
            except RuntimeError:
                out_2d = None
                needs_copy_back = True
        res_2d = low_m_bf16_gemm(
            a_2d,
            weight,
            weight_t=weight_t,
            out=out_2d,
            pdl=pdl,
            max_m=max_m,
            allow_heuristic=allow_heuristic,
            plan_table=plan_table,
        )
        res = res_2d.view(*expected_out_shape)
        if out is not None:
            if needs_copy_back:
                out.copy_(res)
            elif res_2d is not out_2d:
                out.copy_(res)
            return out
        return res

    if a.shape[0] == 0:
        if out is not None:
            return out
        return a.new_empty((0, weight.shape[0]), dtype=a.dtype)

    use_pdl = (
        sm103_low_m_bf16_pdl_enabled()
        if pdl is None
        else (bool(pdl) and sm103_low_m_bf16_pdl_enabled())
    )
    tactic = can_use_sm103_low_m_bf16_gemm(
        a,
        weight,
        weight_t=weight_t,
        max_m=max_m,
        allow_heuristic=allow_heuristic,
        plan_table=plan_table,
        pdl=use_pdl,
    )
    if tactic is None:
        return _cublas_or_ref_linear(a, weight, weight_t=weight_t, out=out)

    if out is not None:
        if (
            out.ndim != 2
            or out.shape != (a.shape[0], weight.shape[0])
            or out.dtype != a.dtype
            or out.device != a.device
            or not out.is_contiguous()
            or out.data_ptr() % 32 != 0
        ):
            return _cublas_or_ref_linear(a, weight, weight_t=weight_t, out=out)
        dst = out
    else:
        dst = torch.empty((a.shape[0], weight.shape[0]), dtype=a.dtype, device=a.device)

    w_t = weight.t() if weight_t is None else weight_t
    # Challenger [L1]: canonicalize 2-D strides BEFORE _is_tactic_compiled so M=1 strided slices
    # match the exact canonical compile cache keys of _launch_tactic.
    a_canon = _canonicalize_2d_row_major_stride(a)
    w_t_canon = _canonicalize_2d_col_major_stride(w_t)
    dst_canon = _canonicalize_2d_row_major_stride(dst)
    # Never trigger CuTe-DSL JIT compilation (or cuModuleLoadData) inside CUDA-graph capture;
    # fall back cleanly to cublas_mm/F.linear on an un-warmed capture-time cache miss.
    is_capturing = _is_stream_capturing(a.device)
    is_compiled = _is_tactic_compiled(tactic, a_canon, w_t_canon, dst_canon, pdl=use_pdl)
    if is_capturing and not is_compiled:
        return _cublas_or_ref_linear(a, weight, weight_t=weight_t, out=out)
    if is_compiled:
        return _launch_tactic(tactic, a_canon, w_t_canon, dst_canon, pdl=use_pdl)
    try:
        return _launch_tactic(tactic, a_canon, w_t_canon, dst_canon, pdl=use_pdl)
    except (TypeError, ValueError, RuntimeError) as exc:
        n_dim = int(weight.shape[0])
        k_dim = int(a.shape[1])
        if _reject_tactic(tactic, n_dim, k_dim):
            _LOGGER.warning(
                "SM103 low-M BF16 GEMM blacklisted failing tactic %s for (M=%d, N=%d, K=%d): %s; "
                "falling back to cublas_mm",
                tactic,
                int(a.shape[0]),
                n_dim,
                k_dim,
                exc,
            )
        return _cublas_or_ref_linear(a, weight, weight_t=weight_t, out=out)


def expand_shapes_with_transposed(
    shapes: Iterable[tuple[int, int]],
    *,
    include_transposed: bool = True,
) -> list[tuple[int, int]]:
    """Return deduplicated ``(N, K)`` shapes optionally augmented with transposed ``(K, N)`` pairs.

    In eager pre-capture warmup, including eligible transposed ``(K, N)`` counterparts (where
    ``N % 128 == 0`` and ``K >= 128``) ensures every up/down dual projection shape (such as
    ``(22528, 5632) <-> (5632, 22528)``, ``(1536, 5632) <-> (5632, 1536)``,
    ``(7168, 5632) <-> (5632, 7168)``, and TP4/TP8 sharded projections) is pre-compiled before
    CUDA-graph capture so ZERO JIT/tactic-selection overhead occurs inside capture or first decode.
    """
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for n_raw, k_raw in shapes:
        pair = (int(n_raw), int(k_raw))
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
        if include_transposed:
            t_pair = (pair[1], pair[0])
            if t_pair[0] >= 128 and t_pair[1] % _CTA_K == 0 and t_pair not in seen:
                seen.add(t_pair)
                out.append(t_pair)
    return out


def warmup_ml5_low_m_bf16_tactics(
    shapes: Iterable[tuple[int, int]],
    m_values: Iterable[int] | None = None,
    *,
    device: torch.device | str = "cuda",
    pdl: bool | None = None,
    include_transposed: bool | None = None,
    autotune: bool | None = None,
) -> int:
    """Pre-compile and cache all SM103 low-M tactics for ``(shapes, m_values)`` before CUDA-graph capture.

    When SM103 High-BW BF16 v2b is enabled (``sm103_lowm_bf16``):
      - Default ``m_values`` extends through ``M=128``: ``(1, 2, 4, 8, 12, 16, 32, 64, 96, 128)``.
      - Eager ``autotune`` is **OFF by default** (``sm103_lowm_bf16``),
        using the silicon-certified static ``ML5_SM103_HIGHBW_V2_SHAPES`` dispatch table with zero
        boot-time autotune tax (explicit opt-in ``'1'`` still supported for diagnostics).

    When ``include_transposed`` is ``True`` (default when ``sm103_lowm_bf16``),
    eagerly warms eligible transposed ``(K, N)`` counterparts alongside ``(N, K)`` so ZERO JIT or
    tactic-selection overhead occurs inside CUDA-graph capture or first decode.

    Returns the number of unique tactics warmed (``0`` on CPU or when disabled).
    """
    dev = torch.device(device)
    if (
        dev.type != "cuda"
        or not sm103_low_m_bf16_gemm_enabled()
        or not is_sm103_low_m_bf16_gemm_available(dev)
    ):
        return 0
    if _is_stream_capturing(dev):
        return 0

    use_v2 = sm103_highbw_bf16_v2_enabled()
    if m_values is None:
        eff_m_values: tuple[int, ...] = (
            (1, 2, 4, 8, 12, 16, 32, 64, 96, 128) if use_v2 else (1, 2, 4, 8, 12, 16, 32, 64)
        )
    else:
        eff_m_values = tuple(int(v) for v in m_values)

    use_pdl = (
        sm103_low_m_bf16_pdl_enabled()
        if pdl is None
        else (bool(pdl) and sm103_low_m_bf16_pdl_enabled())
    )
    do_transpose = (
        sm103_low_m_bf16_extended_enabled()
        if include_transposed is None
        else bool(include_transposed)
    )
    do_autotune = (
        (use_v2 and sm103_highbw_bf16_v2_autotune_enabled()) if autotune is None else bool(autotune)
    )
    primary_shapes = [(int(n), int(k)) for n, k in shapes]
    primary_set = set(primary_shapes)
    eff_shapes = expand_shapes_with_transposed(primary_shapes, include_transposed=do_transpose)
    dev_idx = (
        torch.cuda.current_device()
        if (dev.index is None and torch.cuda.is_available())
        else (0 if dev.index is None else int(dev.index))
    )

    # Phase 1: Pruned AutoTuner candidate pruning against cuBLASLt on primary ML5 decode buckets.
    if do_autotune and torch.cuda.is_available():
        autotune_buckets = sorted(
            {m_bucket_for_highbw_v2(m) for m in eff_m_values if 1 <= m <= HIGHBW_V2_DEFAULT_MAX_M}
        )
        for n, k in primary_shapes:
            if k % _CTA_K != 0:
                continue
            for m_b in autotune_buckets:
                if lookup_autotuned_tactic(dev_idx, m_b, n, k, use_pdl) is not None:
                    continue
                cands = get_highbw_v2_tactic_candidates(m_b, n, k)
                if len(cands) > 1:
                    autotune_highbw_v2_bucket(
                        m=m_b,
                        n=n,
                        k=k,
                        candidates=cands,
                        launch_fn=_launch_tactic,
                        cublas_fn=_cublas_or_ref_linear,
                        reject_fn=_reject_tactic,
                        device=dev,
                        pdl=use_pdl,
                    )

    warmed: set[tuple[Any, ...]] = set()
    for n, k in eff_shapes:
        for m in eff_m_values:
            tactic = _resolve_runtime_tactic(
                m,
                n,
                k,
                device_index=(dev_idx if (n, k) in primary_set else None),
                pdl=use_pdl,
            )
            if tactic is None:
                continue
            if tactic.kind == "direct":
                cache_key: tuple[Any, ...] = (tactic.as_key(), m, n, k)
            elif tactic.kind == "warp_splitk":
                cache_key = (tactic.as_key(), n, k)
            else:
                cache_key = (tactic.as_key(),)
            if cache_key in warmed:
                continue
            a = torch.zeros((m, k), dtype=torch.bfloat16, device=dev)
            w = torch.zeros((n, k), dtype=torch.bfloat16, device=dev)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            tactic_checked = can_use_sm103_low_m_bf16_gemm(a, w, weight_t=w.t(), pdl=use_pdl)
            if tactic_checked is None:
                continue
            try:
                _launch_tactic(tactic_checked, a, w.t(), out, pdl=use_pdl)
            except (TypeError, ValueError, RuntimeError) as exc:
                # Never crash server startup if a single shape/tactic fails validation or JIT compile
                # on a mismatched FlashInfer/CuTe-DSL build; blacklist it so runtime dispatch degrades
                # cleanly to splitk / cublas_mm instead of crashing eager warmup or decode.
                _reject_tactic(tactic_checked, n, k)
                _LOGGER.warning(
                    "SM103 low-M BF16 GEMM warmup blacklisted unsupported tactic %s for "
                    "(M=%d, N=%d, K=%d): %s",
                    tactic_checked,
                    m,
                    n,
                    k,
                    exc,
                )
                # Opportunistically warm the degraded fallback tactic (e.g. splitk) if one exists.
                fallback_tactic = _resolve_runtime_tactic(
                    m, n, k, device_index=dev_idx, pdl=use_pdl
                )
                if fallback_tactic is not None and fallback_tactic != tactic_checked:
                    fb_key: tuple[Any, ...] = (
                        (fallback_tactic.as_key(), m, n, k)
                        if fallback_tactic.kind == "direct"
                        else (
                            (fallback_tactic.as_key(), n, k)
                            if fallback_tactic.kind == "warp_splitk"
                            else (fallback_tactic.as_key(),)
                        )
                    )
                    if fb_key not in warmed:
                        try:
                            _launch_tactic(fallback_tactic, a, w.t(), out, pdl=use_pdl)
                        except (TypeError, ValueError, RuntimeError) as fb_exc:
                            _reject_tactic(fallback_tactic, n, k)
                            _LOGGER.warning(
                                "SM103 low-M BF16 GEMM warmup blacklisted fallback tactic %s for "
                                "(M=%d, N=%d, K=%d): %s",
                                fallback_tactic,
                                m,
                                n,
                                k,
                                fb_exc,
                            )
                        else:
                            warmed.add(fb_key)
                continue
            warmed.add(cache_key)
    return len(warmed)
