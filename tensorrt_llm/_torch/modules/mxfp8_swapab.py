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

"""Autotunable Blackwell CuTe DSL MXFP8 dense GEMM backends and zero-copy TMA row padding.

Provides three native MXFP8 (E4M3 x swizzled UE8M0, block size 32) CuTe DSL backends on
Blackwell (SM100/SM103/SM107):

- :class:`MXFP8SwapABGemmRunner` (``cutedsl_swap_ab``): Swap-AB tiles with ``a_evict_first``
  L2 eviction for streamed weights and zero-copy TMA row padding on SM103.
- :class:`MXFP8DenseCuTeDSLRunner` (``cutedsl_dense``): Bitwise-exact (``split_k=1``, FP32
  K-accumulation) Low-M/Mid-M/High-M persistent CuTe DSL tactics covering L2 cache policies
  (``a_evict_first`` / ``b_evict_first``), PDL prefetch/early-PDL, rasterization, and
  cluster swizzle.
- :class:`MXFP8SplitKCuTeDSLRunner` (``cutedsl_splitk``): Low-M narrow-grid hardware
  TMA-reduce BF16 Split-K tactics for long-K projections (native MXFP8 format, non-deterministic;
  disabled automatically when ``FORCE_DETERMINISTIC=1``).
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import NamedTuple

import torch

from tensorrt_llm import _jit_share as jit_share
from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter

from ..autotuner import OptimizationProfile, TunableRunner, TuningConfig
from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

# Candidate (MMA tiler (M, N), cluster (M, N)) configurations for MXFP8SwapABGemmRunner.
_Tile = tuple[tuple[int, int], tuple[int, int]]
_TILE_CONFIGS: tuple[_Tile, ...] = (
    ((256, 64), (2, 1)),
    ((256, 192), (4, 1)),
    ((256, 128), (2, 1)),
    ((256, 256), (2, 1)),
    ((128, 64), (1, 1)),
    ((128, 128), (1, 1)),
)


class _CuTeGemmConfig(NamedTuple):
    tile: tuple[int, int]
    cluster: tuple[int, int]
    swap_ab: bool
    a_evict_first: bool = False
    b_evict_first: bool = False
    swizzle_size: int = 1
    raster_along_m: bool = True
    early_pdl_mode: int = 0
    pdl_prefetch_a: int = 0
    pdl_prefetch_b: int = 0
    split_k: int = 1
    stream_k: bool = False
    stream_k_planes: int = 3


# Bitwise-exact (split_k=1) persistent CuTe DSL tactics profiled by MXFP8DenseCuTeDSLRunner.
# Indices are stable for AutoTuner JSON cache serialization (append-only).
_DENSE_CONFIGS: tuple[_CuTeGemmConfig, ...] = (
    # Low-M (m <= 256): Swap-AB with a_evict_first + PDL, plus normal 1-CTA tiles.
    _CuTeGemmConfig(
        (128, 64), (1, 1), True, a_evict_first=True, early_pdl_mode=1, pdl_prefetch_a=4
    ),
    _CuTeGemmConfig(
        (256, 64), (2, 1), True, a_evict_first=True, early_pdl_mode=1, pdl_prefetch_a=4
    ),
    _CuTeGemmConfig(
        (128, 64), (1, 1), False, b_evict_first=True, early_pdl_mode=1, pdl_prefetch_b=4
    ),
    _CuTeGemmConfig((128, 128), (1, 1), False, b_evict_first=True, pdl_prefetch_b=4),
    _CuTeGemmConfig((128, 192), (1, 1), False, b_evict_first=True),
    _CuTeGemmConfig((128, 256), (1, 1), False, b_evict_first=True),
    # Mid-M / High-M (m > 128): 2-CTA persistent tiles across cluster/swizzle/raster schedules.
    _CuTeGemmConfig(
        (256, 128), (2, 1), False, b_evict_first=False, raster_along_m=False, pdl_prefetch_b=4
    ),
    _CuTeGemmConfig(
        (256, 128), (2, 2), False, b_evict_first=False, raster_along_m=False, pdl_prefetch_b=4
    ),
    _CuTeGemmConfig(
        (256, 192), (2, 1), False, b_evict_first=False, raster_along_m=True, pdl_prefetch_b=4
    ),
    _CuTeGemmConfig(
        (256, 192), (2, 1), False, b_evict_first=True, raster_along_m=False, pdl_prefetch_b=4
    ),
    _CuTeGemmConfig((256, 192), (2, 2), False, b_evict_first=True, raster_along_m=True),
    _CuTeGemmConfig((256, 192), (4, 1), False, b_evict_first=False, raster_along_m=False),
    _CuTeGemmConfig((256, 192), (4, 2), False, b_evict_first=True, raster_along_m=True),
    _CuTeGemmConfig(
        (256, 256), (2, 1), False, b_evict_first=False, swizzle_size=4, raster_along_m=True
    ),
    _CuTeGemmConfig((256, 256), (2, 2), False, b_evict_first=False, raster_along_m=False),
    _CuTeGemmConfig((256, 256), (4, 1), False, b_evict_first=False, raster_along_m=False),
)

# The High O-B tile has no N padding. A 4x2 cluster multicasts B
# across two 2-CTA MMA groups, and A across the two N tiles.
_CSA2_OB_CONFIG = _CuTeGemmConfig(
    (256, 256),
    (4, 2),
    False,
    b_evict_first=True,
    early_pdl_mode=1,
    pdl_prefetch_b=4,
)

CSA2_STREAMK_ROWS = (16, 32)
CSA2_STREAMK_CLUSTERS = 76
_CSA2_STREAMK_CONFIG = _CuTeGemmConfig(
    (256, 64),
    (2, 1),
    True,
    a_evict_first=True,
    early_pdl_mode=1,
    pdl_prefetch_a=8,
    stream_k=True,
    stream_k_planes=5,
)


# Low-M narrow-grid hardware TMA-reduce Split-K tactics (MXFP8SplitKCuTeDSLRunner).
# Indices are stable for AutoTuner JSON cache serialization (append-only).
_SPLITK_CONFIGS: tuple[_CuTeGemmConfig, ...] = (
    # Swap-AB (128, 64) with a_evict_first + early PDL + prefetch A for narrow-N low-M GEMMs.
    _CuTeGemmConfig(
        (128, 64), (1, 1), True, a_evict_first=True, early_pdl_mode=1, pdl_prefetch_a=4, split_k=4
    ),
    _CuTeGemmConfig(
        (128, 64), (1, 1), True, a_evict_first=True, early_pdl_mode=1, pdl_prefetch_a=4, split_k=8
    ),
    _CuTeGemmConfig(
        (128, 64), (1, 1), True, a_evict_first=True, early_pdl_mode=1, pdl_prefetch_a=4, split_k=10
    ),
    # Swap-AB (256, 64) for 128 < M <= 256.
    _CuTeGemmConfig((256, 64), (2, 1), True, a_evict_first=True, pdl_prefetch_a=4, split_k=2),
    _CuTeGemmConfig((256, 64), (2, 1), True, a_evict_first=True, pdl_prefetch_a=4, split_k=3),
    # Normal (128, 64) and (128, 128) with b_evict_first + early PDL + prefetch B.
    _CuTeGemmConfig(
        (128, 64), (1, 1), False, b_evict_first=True, early_pdl_mode=1, pdl_prefetch_b=4, split_k=5
    ),
    _CuTeGemmConfig(
        (128, 128), (1, 1), False, b_evict_first=True, early_pdl_mode=1, pdl_prefetch_b=8, split_k=2
    ),
    _CuTeGemmConfig(
        (128, 128), (1, 1), False, b_evict_first=True, early_pdl_mode=1, pdl_prefetch_b=8, split_k=3
    ),
)

_COMPILED: dict = {}
_ALPHA: dict[int, torch.Tensor] = {}
_ACTIVE_CLUSTERS_CACHE: dict[tuple[int, int, int], int] = {}

# SM103 zero-copy TMA row-alignment targets: 24 -> 32 and 48 -> 64.
_TMA_PAD_TARGETS: dict[int, int] = {24: 32, 48: 64}


def cached_max_active_clusters(device_id: int, cluster_size: int) -> int | None:
    """Return max active clusters cached by ``(device_id, cluster_size, sm_reserve())``.

    Warmup populates the entry once per ``(device_id, cluster_size, sm_reserve())`` so
    warm hot-path calls and CUDA graph capture never invoke CuTe DSL's
    ``HardwareInfo.get_max_active_clusters()`` occupancy probe (which compiles and loads a
    probe CUBIN). Returns ``None`` on a cache miss during CUDA graph capture.
    """
    from ..cute_dsl_utils import sm_reserve

    key = (device_id, cluster_size, sm_reserve())
    cached = _ACTIVE_CLUSTERS_CACHE.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return None
    import cutlass

    value = cutlass.utils.HardwareInfo(device_id=device_id).get_max_active_clusters(cluster_size)
    _ACTIVE_CLUSTERS_CACHE[key] = value
    return value


def is_force_deterministic() -> bool:
    """Whether to keep K-order accumulation in the MXFP8 dispatch."""
    return os.environ.get("FORCE_DETERMINISTIC", "0") == "1"


def mxfp8_splitk_allowed() -> bool:
    """Single runtime predicate governing SM100/SM103 Split-K MXFP8 GEMM eligibility."""
    return is_blackwell_datacenter() and not is_force_deterministic()


def _pad(x: int, a: int) -> int:
    return (x + a - 1) // a * a


@lru_cache(maxsize=8)
def _is_sm103() -> bool:
    return get_sm_version() == 103


def tma_padded_row_target(rows: int) -> int:
    """Return the SM103 TMA-aligned row count for ``rows`` (24->32, 48->64), else ``rows``."""
    if not _is_sm103():
        return rows
    return _TMA_PAD_TARGETS.get(rows, rows)


def can_tma_pad_input(tensor: torch.Tensor, target_rows: int) -> bool:
    """Whether ``tensor`` has enough trailing backing storage to read ``target_rows`` via TMA.

    Because the padded rows stay inside the same 128-row scale tile, the swizzled scale
    buffer requires no extra capacity.
    """
    if (
        tensor.ndim != 2
        or target_rows <= tensor.shape[0]
        or _pad(target_rows, 128) != _pad(tensor.shape[0], 128)
        or not tensor.is_contiguous()
    ):
        return False
    avail_bytes = (
        tensor.untyped_storage().nbytes() - tensor.storage_offset() * tensor.element_size()
    )
    return avail_bytes >= target_rows * tensor.shape[1] * tensor.element_size()


def alloc_tma_padded(
    rows: int, cols: int, *, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, int]:
    """Allocate a contiguous ``[rows, cols]`` view backed by ``tma_padded_row_target(rows)`` rows.

    On SM103 at ``rows`` in ``{24, 48}``, returns a zero-copy prefix view ``buf[:rows]`` and the
    allocated backing row count (32 or 64) so downstream TMA GEMMs can safely read/write aligned
    rows without copying or aliasing neighboring tensors.
    """
    target = tma_padded_row_target(rows)
    if target > rows:
        return torch.empty((target, cols), dtype=dtype, device=device)[:rows], target
    return torch.empty((rows, cols), dtype=dtype, device=device), rows


@lru_cache(maxsize=8)
def _supports_blackwell_index(device_index: int | None) -> bool:
    return torch.cuda.get_device_capability(device_index) in ((10, 0), (10, 3), (10, 7))


def _supports_blackwell_device(device: torch.device) -> bool:
    return device.type == "cuda" and _supports_blackwell_index(device.index)


@lru_cache(maxsize=8)
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _valid_mxfp8_inputs(output_dtype: torch.dtype, inputs: list[torch.Tensor]) -> bool:
    act, act_scale, weight, weight_scale = inputs
    if (
        output_dtype != torch.bfloat16
        or act.ndim != 2
        or weight.ndim != 2
        or act.shape[1] != weight.shape[1]
    ):
        return False
    m, k = act.shape
    n = weight.shape[0]
    if min(m, n, k) <= 0 or k % 32 or n % 8:
        return False
    return not (
        not IS_CUTLASS_DSL_AVAILABLE
        or not _supports_blackwell_device(act.device)
        or act.dtype != torch.float8_e4m3fn
        or weight.dtype != torch.float8_e4m3fn
        or act_scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        or weight_scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        or any(t.device != act.device or not t.is_contiguous() for t in inputs)
        or any(t.data_ptr() % alignment for t, alignment in zip(inputs, (32, 16, 32, 16)))
        or act_scale.numel() < _pad(m, 128) * _pad(k // 32, 4)
        or weight_scale.numel() < _pad(n, 128) * _pad(k // 32, 4)
    )


def _get_alpha(device: torch.device) -> torch.Tensor:
    alpha = _ALPHA.get(device.index)
    if alpha is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Compile the CuTe DSL MXFP8 GEMM before CUDA graph capture")
        alpha = _ALPHA[device.index] = torch.ones(1, dtype=torch.float32, device=device)
    return alpha


def _resolve_cache(runner_cache: dict | None) -> dict:
    if isinstance(runner_cache, jit_share.SharedKernelCache):
        return runner_cache
    return _COMPILED


def _gemm_cache_key(
    cfg: _CuTeGemmConfig,
    device_index: int,
    clusters: int,
    m_exec: int,
    n: int,
    k: int,
    defer_streamk: bool,
) -> tuple:
    key = (
        cfg.tile,
        cfg.cluster,
        cfg.swap_ab,
        cfg.a_evict_first,
        cfg.b_evict_first,
        cfg.swizzle_size,
        cfg.raster_along_m,
        cfg.early_pdl_mode,
        cfg.pdl_prefetch_a,
        cfg.pdl_prefetch_b,
        cfg.split_k,
        device_index,
        clusters,
    )
    if cfg.stream_k:
        return (*key, "streamk", cfg.stream_k_planes, defer_streamk, m_exec, n, k)
    return key


def _ready_tactics(
    act: torch.Tensor, configs: tuple[_CuTeGemmConfig, ...], tactics: list[int], cache: dict
) -> list[int]:
    if not torch.cuda.is_current_stream_capturing():
        return tactics
    store = _resolve_cache(cache)
    ready = []
    for tactic in tactics:
        cfg = configs[tactic]
        clusters = cached_max_active_clusters(act.device.index, cfg.cluster[0] * cfg.cluster[1])
        # These configurations have shape-independent cache keys.
        if (
            clusters is not None
            and _gemm_cache_key(cfg, act.device.index, clusters, 0, 0, 0, False) in store
        ):
            ready.append(tactic)
    return ready


def csa2_streamk_ready(
    inputs: list[torch.Tensor], *, defer: bool = False, cache: dict | None = None
) -> bool:
    """Check CSA2 Stream-K shape, launch capacity, and graph warmup."""
    act, _, weight, _ = inputs
    if (
        is_force_deterministic()
        or act.ndim != 2
        or act.shape[0] not in ((64,) if defer else CSA2_STREAMK_ROWS)
        or weight.shape != (5120, 8192)
        or not _valid_mxfp8_inputs(torch.bfloat16, inputs)
        or torch.cuda.get_device_capability(act.device) != (10, 3)
    ):
        return False
    # Qualify only the measured full GB300 launch and its five-fragment layout.
    clusters = cached_max_active_clusters(act.device.index, 2)
    if clusters != CSA2_STREAMK_CLUSTERS:
        return False
    if not torch.cuda.is_current_stream_capturing():
        return True
    key = _gemm_cache_key(
        _CSA2_STREAMK_CONFIG, act.device.index, clusters, act.shape[0], 5120, 8192, defer
    )
    return key in _resolve_cache(cache)


def _run_cutedsl_mxfp8_gemm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    cfg: _CuTeGemmConfig,
    *,
    cache: dict | None = None,
    defer_streamk: bool = False,
) -> torch.Tensor:
    """Execute ``act[M, K] @ weight[N, K].T`` using persistent CuTe DSL with TVM-FFI.

    Applies zero-copy TMA row padding (24->32, 48->64) on SM103 whenever ``act``
    carries sufficient trailing backing storage; the output buffer is allocated at the
    padded height and sliced back to ``[:M]`` so rows ``0..M-1`` are bitwise identical.
    """
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from ..kernels.blackwell.dense_blockscaled_gemm_persistent import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )
    from ..kernels.blackwell.mxfp8_streamk_gemm import StreamKLayout, streamk_column_masks

    m, k = act.shape
    n = weight.shape[0]
    target_m = tma_padded_row_target(m)
    m_exec = target_m if can_tma_pad_input(act, target_m) else m
    if defer_streamk:
        out = None
    elif cfg.split_k > 1:
        out = torch.zeros((m_exec, n), dtype=torch.bfloat16, device=act.device)
    else:
        out = torch.empty((m_exec, n), dtype=torch.bfloat16, device=act.device)
    # Every Stream-K fragment is written once. Only the follow-up epilogue reads it,
    # and only when its tile's partition spans that plane.
    partials = out
    if cfg.stream_k:
        partials = torch.empty(
            (cfg.stream_k_planes, m_exec, n), dtype=torch.float32, device=act.device
        )
    assert partials is not None
    sf_m, sf_n, sf_k = _pad(m_exec, 128) // 128, _pad(n, 128) // 128, _pad(k // 32, 4) // 4
    alpha = _get_alpha(act.device)

    clusters = cached_max_active_clusters(act.device.index, cfg.cluster[0] * cfg.cluster[1])
    if clusters is None:
        raise RuntimeError("Compile the CuTe DSL MXFP8 GEMM before CUDA graph capture")
    store = _resolve_cache(cache)
    key = _gemm_cache_key(cfg, act.device.index, clusters, m_exec, n, k, defer_streamk)
    compiled = store.get(key)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Compile the CuTe DSL MXFP8 GEMM before CUDA graph capture")
        gemm = Sm100BlockScaledPersistentDenseGemmKernel(
            32,
            cfg.tile,
            cfg.cluster,
            use_prefetch=False,
            swizzle_size=cfg.swizzle_size,
            raster_along_m=cfg.raster_along_m,
            split_k=cfg.split_k,
            a_evict_first=cfg.a_evict_first,
            b_evict_first=cfg.b_evict_first,
            early_pdl=cfg.early_pdl_mode > 0,
            early_pdl_mode=cfg.early_pdl_mode if cfg.early_pdl_mode > 0 else 1,
            pdl_prefetch_a=cfg.pdl_prefetch_a,
            pdl_prefetch_b=cfg.pdl_prefetch_b,
            stream_k=cfg.stream_k,
            stream_k_planes=cfg.stream_k_planes,
        )

        def ptr(t: torch.Tensor, dtype: type[cutlass.Numeric], align: int) -> cute.Pointer:
            return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)

        pa = ptr(act, cutlass.Float8E4M3FN, 32)
        pb = ptr(weight, cutlass.Float8E4M3FN, 32)
        psa = ptr(act_scale, cutlass.Float8E8M0FNU, 16)
        psb = ptr(weight_scale, cutlass.Float8E8M0FNU, 16)
        pc = ptr(partials, cutlass.Float32 if cfg.stream_k else cutlass.BFloat16, 16)
        streamk_args = {}
        if cfg.stream_k:
            tile_m = cfg.tile[0] // (2 if cfg.tile[0] == 256 else 1)
            cluster_m, cluster_n = tile_m * cfg.cluster[0], cfg.tile[1] * cfg.cluster[1]
            layout = StreamKLayout(m_exec, cluster_m, cluster_n, clusters, cfg.stream_k_planes)
            masks = streamk_column_masks(layout, n, (k + 127) // 128)
            if not masks or not cfg.swap_ab:
                raise ValueError("Stream-K reduction requires a one-row Swap-AB grid")
            if out is not None:
                streamk_args = dict(
                    stream_k_out=ptr(out, cutlass.BFloat16, 16), stream_k_masks=masks
                )
        if cfg.swap_ab:
            compiled = cute.compile(
                gemm.wrapper,
                n,
                m_exec,
                k,
                sf_n,
                sf_m,
                sf_k,
                1,
                pb,
                pa,
                psb,
                psa,
                pc,
                cute.runtime.from_dlpack(alpha),
                clusters,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                True,
                options="--opt-level 2 --enable-tvm-ffi",
                **streamk_args,
            )
        else:
            compiled = cute.compile(
                gemm.wrapper,
                m_exec,
                n,
                k,
                sf_m,
                sf_n,
                sf_k,
                1,
                pa,
                pb,
                psa,
                psb,
                pc,
                cute.runtime.from_dlpack(alpha),
                clusters,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                False,
                options="--opt-level 2 --enable-tvm-ffi",
            )
        store[key] = compiled

    if cfg.swap_ab:
        compiled(
            n,
            m_exec,
            k,
            sf_n,
            sf_m,
            sf_k,
            weight.data_ptr(),
            act.data_ptr(),
            weight_scale.data_ptr(),
            act_scale.data_ptr(),
            partials.data_ptr(),
            alpha,
            *((out.data_ptr(),) if cfg.stream_k and out is not None else ()),
        )
    else:
        assert out is not None
        compiled(
            m_exec,
            n,
            k,
            sf_m,
            sf_n,
            sf_k,
            act.data_ptr(),
            weight.data_ptr(),
            act_scale.data_ptr(),
            weight_scale.data_ptr(),
            out.data_ptr(),
            alpha,
        )
    if out is None:
        return partials
    return out[:m] if m_exec != m else out


_SWAP_AB_CONFIGS = tuple(
    _CuTeGemmConfig(tiler, cluster, swap_ab=True, a_evict_first=True)
    for tiler, cluster in _TILE_CONFIGS
)


class MXFP8SwapABGemmRunner(TunableRunner):
    """Profile the supported Swap-AB tiles as an independent MXFP8 backend."""

    # Use exact input shapes: 192 and 256 rows can require different tile counts.
    tuning_config = TuningConfig()
    kernel_cache = _COMPILED

    def __init__(self, output_dtype: torch.dtype) -> None:
        self.output_dtype = output_dtype

    def unique_id(self) -> tuple[torch.dtype]:
        return (self.output_dtype,)

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list[int]:
        if not _valid_mxfp8_inputs(self.output_dtype, inputs):
            return []
        # Distinct tile IDs also let the autotuner prime every cached JIT variant.
        return _ready_tactics(
            inputs[0], _SWAP_AB_CONFIGS, list(range(len(_TILE_CONFIGS))), self.kernel_cache
        )

    def forward(self, inputs: list[torch.Tensor], *, tactic: int = -1) -> torch.Tensor:
        if not _valid_mxfp8_inputs(self.output_dtype, inputs):
            raise ValueError("Unsupported inputs or tactic for the MXFP8 Swap-AB GEMM")
        if tactic == -1:
            valid = self.get_valid_tactics(inputs, None)
            if not valid:
                raise RuntimeError("Compile the CuTe DSL MXFP8 GEMM before CUDA graph capture")
            tactic = valid[0]
        elif not (0 <= tactic < len(_TILE_CONFIGS)):
            raise ValueError("Unsupported inputs or tactic for the MXFP8 Swap-AB GEMM")
        act, act_scale, weight, weight_scale = inputs
        return _run_cutedsl_mxfp8_gemm(
            act,
            act_scale.view(torch.uint8),
            weight,
            weight_scale.view(torch.uint8),
            _SWAP_AB_CONFIGS[tactic],
            cache=self.kernel_cache,
        )


def mxfp8_swapab_gemm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    tile: _Tile,
) -> torch.Tensor:
    """Compute ``act[M, K] @ weight[N, K].T`` with BF16 output using a swapped GEMM.

    Inputs are contiguous E4M3 tensors with their swizzled UE8M0 block scales.
    The compiled kernel must be warmed up before CUDA graph capture.
    """
    tiler, cluster = tile
    return _run_cutedsl_mxfp8_gemm(
        act,
        act_scale.view(torch.uint8),
        weight,
        weight_scale.view(torch.uint8),
        _CuTeGemmConfig(tiler, cluster, swap_ab=True, a_evict_first=True),
    )


class MXFP8DenseCuTeDSLRunner(TunableRunner):
    """Profile bitwise-exact (``split_k=1``) Blackwell persistent CuTe DSL MXFP8 tactics.

    Exposes Low-M Swap-AB (``a_evict_first`` + PDL) and Mid-M/High-M persistent tiles
    (cluster/swizzle/rasterization schedules) in AutoTuner.
    """

    tuning_config = TuningConfig()
    kernel_cache = _COMPILED

    def __init__(self, output_dtype: torch.dtype) -> None:
        self.output_dtype = output_dtype

    def unique_id(self) -> tuple[torch.dtype]:
        return (self.output_dtype,)

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list[int]:
        if not is_blackwell_datacenter() or not _valid_mxfp8_inputs(self.output_dtype, inputs):
            return []
        act, _, weight, _ = inputs
        m, k = act.shape
        n = weight.shape[0]
        if k < 128 or n < 64:
            return []
        valid: list[int] = []
        for idx, cfg in enumerate(_DENSE_CONFIGS):
            if cfg.swap_ab:
                # Swap-AB low-M tactics target m <= 256 (weight occupies MMA M).
                if m > 256 or (cfg.tile[0] == 256 and n < 256):
                    continue
            else:
                if cfg.tile[0] == 128:
                    # 1-CTA tiles target low/small M (<= 256) or narrow M.
                    if m > 256:
                        continue
                    if cfg.tile[1] >= 192 and n < cfg.tile[1]:
                        continue
                else:
                    # 2-CTA 256-row tiles require m > 128 so both CTAs do useful work.
                    if m <= 128:
                        continue
                    if cfg.cluster[1] > 1 and n < cfg.tile[1] * cfg.cluster[1]:
                        continue
                    if cfg.cluster[0] >= 4 and m < 512:
                        continue
                    if cfg.swizzle_size > 1 and m < 1024:
                        continue
            valid.append(idx)
        return _ready_tactics(act, _DENSE_CONFIGS, valid, self.kernel_cache)

    def forward(self, inputs: list[torch.Tensor], *, tactic: int = -1) -> torch.Tensor:
        if not is_blackwell_datacenter() or not _valid_mxfp8_inputs(self.output_dtype, inputs):
            raise ValueError("Unsupported inputs or tactic for the MXFP8 Dense CuTe DSL GEMM")
        if tactic == -1:
            valid_tactics = self.get_valid_tactics(inputs, None)
            if not valid_tactics:
                raise ValueError("Unsupported inputs or tactic for the MXFP8 Dense CuTe DSL GEMM")
            tactic = valid_tactics[0]
        elif not (0 <= tactic < len(_DENSE_CONFIGS)):
            raise ValueError("Unsupported inputs or tactic for the MXFP8 Dense CuTe DSL GEMM")
        act, act_scale, weight, weight_scale = inputs
        return _run_cutedsl_mxfp8_gemm(
            act,
            act_scale.view(torch.uint8),
            weight,
            weight_scale.view(torch.uint8),
            _DENSE_CONFIGS[tactic],
            cache=self.kernel_cache,
        )


class MXFP8Csa2OutputGemmRunner(MXFP8DenseCuTeDSLRunner):
    """SM103 CSA2 O-B tactics with B/SFB multicast or FP32 Stream-K."""

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list[int]:
        act, _, weight, _ = inputs
        if self.output_dtype != torch.bfloat16:
            return []
        if act.ndim == 2 and act.shape[0] in CSA2_STREAMK_ROWS:
            return [1] if csa2_streamk_ready(inputs, cache=self.kernel_cache) else []
        if (
            act.shape != (1536, 8192)
            or weight.shape != (5120, 8192)
            or not _valid_mxfp8_inputs(self.output_dtype, inputs)
            or torch.cuda.get_device_capability(act.device) != (10, 3)
        ):
            return []
        active_clusters = cached_max_active_clusters(act.device.index, 8)
        # There are 30 clusters: 3 M groups by 10 N groups.
        if active_clusters is None or active_clusters < 15:
            return []
        if torch.cuda.is_current_stream_capturing():
            key = _gemm_cache_key(
                _CSA2_OB_CONFIG, act.device.index, active_clusters, 1536, 5120, 8192, False
            )
            if key not in _resolve_cache(self.kernel_cache):
                return []
        return [0]

    def forward(self, inputs: list[torch.Tensor], *, tactic: int = -1) -> torch.Tensor:
        valid = self.get_valid_tactics(inputs, None)
        if tactic == -1 and valid:
            tactic = valid[0]
        if tactic not in valid:
            raise ValueError("Unsupported inputs or tactic for the CSA2 O-B GEMM")
        act, act_scale, weight, weight_scale = inputs
        return _run_cutedsl_mxfp8_gemm(
            act,
            act_scale.view(torch.uint8),
            weight,
            weight_scale.view(torch.uint8),
            _CSA2_OB_CONFIG if tactic == 0 else _CSA2_STREAMK_CONFIG,
            cache=self.kernel_cache,
        )


class MXFP8SplitKCuTeDSLRunner(TunableRunner):
    """Profile Low-M narrow-grid hardware TMA-reduce Split-K CuTe DSL MXFP8 tactics.

    Active only for low-M (12 <= M <= 256), long-K (K >= 2048) projections whose output
    tile grid under-occupies the GPU's SMs, and disabled when ``FORCE_DETERMINISTIC=1``.
    """

    tuning_config = TuningConfig()
    kernel_cache = _COMPILED

    def __init__(self, output_dtype: torch.dtype) -> None:
        self.output_dtype = output_dtype

    def unique_id(self) -> tuple[torch.dtype]:
        return (self.output_dtype,)

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list[int]:
        if not mxfp8_splitk_allowed():
            return []
        if not _valid_mxfp8_inputs(self.output_dtype, inputs):
            return []
        act, _, weight, _ = inputs
        m, k = act.shape
        n = weight.shape[0]
        if not (12 <= m <= 256) or k < 2048 or k % 128 != 0 or n % 128 != 0:
            return []
        sms = _sm_count(act.device.index)
        k_blocks = k // 128
        valid: list[int] = []
        for idx, cfg in enumerate(_SPLITK_CONFIGS):
            if k_blocks < cfg.split_k:
                continue
            if cfg.swap_ab:
                if cfg.tile[0] == 256 and (m <= 128 or n < 256):
                    continue
                if cfg.tile[0] == 128 and m > 128:
                    continue
                base_tiles = (
                    _pad(n, cfg.tile[0]) // cfg.tile[0] * (_pad(m, cfg.tile[1]) // cfg.tile[1])
                )
            else:
                if m > 128:
                    continue
                base_tiles = (
                    _pad(m, cfg.tile[0]) // cfg.tile[0] * (_pad(n, cfg.tile[1]) // cfg.tile[1])
                )
            # Only offer Split-K when the unsplit tile grid under-occupies the GPU.
            if base_tiles >= sms:
                continue
            valid.append(idx)
        return _ready_tactics(act, _SPLITK_CONFIGS, valid, self.kernel_cache)

    def forward(self, inputs: list[torch.Tensor], *, tactic: int = -1) -> torch.Tensor:
        if is_force_deterministic():
            raise ValueError("MXFP8 Split-K CuTe DSL GEMM is disabled when FORCE_DETERMINISTIC=1")
        if not is_blackwell_datacenter() or not _valid_mxfp8_inputs(self.output_dtype, inputs):
            raise ValueError("Unsupported inputs or tactic for the MXFP8 Split-K CuTe DSL GEMM")
        if tactic == -1:
            valid_tactics = self.get_valid_tactics(inputs, None)
            if not valid_tactics:
                raise ValueError("Unsupported inputs or tactic for the MXFP8 Split-K CuTe DSL GEMM")
            tactic = valid_tactics[0]
        elif not (0 <= tactic < len(_SPLITK_CONFIGS)):
            raise ValueError("Unsupported inputs or tactic for the MXFP8 Split-K CuTe DSL GEMM")
        act, act_scale, weight, weight_scale = inputs
        cfg = _SPLITK_CONFIGS[tactic]
        k = act.shape[1]
        n = weight.shape[0]
        if k % 128 != 0 or n % 128 != 0 or k // 128 < cfg.split_k:
            raise ValueError("Unsupported inputs or tactic for the MXFP8 Split-K CuTe DSL GEMM")
        return _run_cutedsl_mxfp8_gemm(
            act,
            act_scale.view(torch.uint8),
            weight,
            weight_scale.view(torch.uint8),
            cfg,
            cache=self.kernel_cache,
        )
