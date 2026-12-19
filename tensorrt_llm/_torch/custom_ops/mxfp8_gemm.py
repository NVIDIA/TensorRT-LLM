# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MXFP8 GEMM implementations with explicit, externally selected tactics.

All backends in ``MXFP8_DEFAULT_BACKENDS`` (including ``cutedsl_dense``) accumulate over K in
FP32 without split-K and match each other bit for bit on Blackwell. The optional
``cutedsl_splitk`` backend keeps native MXFP8 operands (no weight/activation down-quantization)
and reduces K slices through hardware TMA BF16 atomic add; it is non-deterministic and
automatically disabled (with cached tactics falling back to a deterministic backend) when
``FORCE_DETERMINISTIC=1``. The SM107 native backend can differ from Blackwell backends at BF16
rounding boundaries; its accuracy contract is the MXFP8 operator tolerance against dequantized
operands, rather than equality to another backend's output bytes.
"""

from dataclasses import replace
from functools import lru_cache
from typing import ClassVar

import torch

from tensorrt_llm import _jit_share as jit_share
from tensorrt_llm.logger import logger

from ..autotuner import (
    AutoTuner,
    BuildStrategy,
    DistributedTuningStrategy,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
)
from ..modules.mxfp8_cublaslt import CuBLASLtMXFP8GemmRunner
from ..modules.mxfp8_swapab import _DENSE_CONFIGS as _CUTEDSL_DENSE_CONFIGS
from ..modules.mxfp8_swapab import _SPLITK_CONFIGS as _CUTEDSL_SPLITK_CONFIGS
from ..modules.mxfp8_swapab import _TILE_CONFIGS as _SWAPAB_TILES
from ..modules.mxfp8_swapab import (
    MXFP8Csa2OutputGemmRunner,
    MXFP8DenseCuTeDSLRunner,
    MXFP8SplitKCuTeDSLRunner,
    MXFP8SwapABGemmRunner,
    is_force_deterministic,
)

MXFP8_DEFAULT_BACKENDS = (
    "flashinfer_cutlass",
    "flashinfer_cute_dsl",
    "cutedsl_swap_ab",
    "cutedsl_dense",
    "trtllm_cutlass",
)
_MXFP8_SUPPORTED_BACKENDS = (
    *MXFP8_DEFAULT_BACKENDS,
    "cutedsl_splitk",
    "cutedsl_sm107",
    "cutedsl_sm103_ob",
    "cublaslt",
)
# Decode-graph GEMMs read their weights from HBM on every use: profile with a cold L2.
_COLD_L2_FLUSH_BYTES = 256 << 20  # 256 MiB
CSA2_QB_MXFP8_AUTOTUNED_OP = "trtllm::csa2_qb_mxfp8_gemm"


def validate_mxfp8_backends(backends: tuple[str, ...]) -> tuple[str, ...]:
    """Validate and canonicalize the ordered MXFP8 candidate list."""
    if not backends or any(backend not in _MXFP8_SUPPORTED_BACKENDS for backend in backends):
        raise ValueError(
            f"Invalid MXFP8 allowed backends {backends!r}; "
            f"expected a nonempty subset of {_MXFP8_SUPPORTED_BACKENDS!r}"
        )
    return tuple(dict.fromkeys(backends))


def _max_active_clusters(kernel_key: object) -> int | None:
    """The persistent grid FlashInfer compiles a CuTe DSL MXFP8 GEMM kernel for: the max active
    clusters of its launch cluster (``cluster_shape_mn`` times split-K) on this process's GPU,
    which the SMs that ``cute_dsl_utils.sm_reserve()`` keeps out lower. None for a key of
    another layout than FlashInfer 0.7's ``(sf_vec_size, mma_tiler_mn, cluster_shape_mn,
    swap_ab, use_prefetch, enable_pdl, out_dtype, split_k_slices)``."""
    if not (isinstance(kernel_key, tuple) and len(kernel_key) == 8):
        return None
    cluster_shape_mn, split_k = kernel_key[2], kernel_key[-1]
    if not (
        isinstance(cluster_shape_mn, tuple)
        and len(cluster_shape_mn) == 2
        and all(isinstance(v, int) for v in (*cluster_shape_mn, split_k))
    ):
        return None
    from flashinfer.cute_dsl.utils import get_max_active_clusters

    return get_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1] * split_k)


class _FlashInferKernelCache(jit_share.SharedKernelCache):
    """FlashInfer's CuTe DSL MXFP8 GEMM kernels, shared like a runner's ``kernel_cache``.

    Keys are ``(device index, kernel key)`` and values ``(kernel, max active clusters)``. A kernel
    is compiled for the max active clusters of its launch cluster on its device
    (:func:`_max_active_clusters`), which depend on the device's SMs and on the SMs a process
    reserves: it is named by that count rather than by the device's index, and one exported for
    another count is neither exported nor loaded.
    """

    def _shared_text(self, key: object) -> str | None:
        if not (isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], int)):
            return None
        clusters = _max_active_clusters(key[1])
        if clusters is None:
            return None
        return super()._shared_text((clusters, key[1]))

    def _export(self, key: tuple, value: tuple, obj: str, name: str, meta: str) -> None:
        kernel, clusters = value
        if clusters != _max_active_clusters(key[1]):
            raise ValueError(f"compiled for {clusters} active clusters, not this name's")
        jit_share._export_kernel(kernel, obj, name, meta, extra=clusters)

    def _load(self, key: tuple, obj: str, name: str, meta: str) -> tuple:
        clusters = jit_share._exported_extra(meta)
        if clusters != _max_active_clusters(key[1]):
            raise ValueError(f"exported for {clusters} active clusters")
        return jit_share._load_kernel(obj, name, meta), clusters


@lru_cache
def _flashinfer_runner(backend: str, major: int, minor: int, output_dtype: torch.dtype):
    # These runner interfaces belong to the pinned flashinfer-python dependency.
    from flashinfer.gemm.gemm_base import _cute_dsl_gemm_mxfp8_runner, get_cutlass_mxfp8_gemm_module

    if backend == "flashinfer_cutlass":
        return get_cutlass_mxfp8_gemm_module(major).cutlass_mxfp8_gemm_runner()
    return _cute_dsl_gemm_mxfp8_runner(major, minor, True, output_dtype)


class FlashInferMXFP8GemmRunner(TunableRunner):
    """Adapt a FlashInfer backend without invoking its autotuner or tactic cache."""

    def __init__(self, output_dtype: torch.dtype, backend: str = "flashinfer_cutlass"):
        if backend not in MXFP8_DEFAULT_BACKENDS[:2]:
            raise ValueError(f"Invalid FlashInfer MXFP8 backend: {backend}")
        self.output_dtype = output_dtype
        self.backend = backend

    def unique_id(self) -> tuple:
        return (self.output_dtype, self.backend)

    def _supports(self, inputs: list[torch.Tensor]) -> bool:
        from flashinfer.gemm.gemm_base import (
            _check_mm_mxfp8_problem_size,
            _cute_dsl_gemm_mxfp8_requirement,
            _cutlass_gemm_mxfp8_requirement,
        )

        act, act_scale, weight, weight_scale = inputs
        if (
            act.device.type != "cuda"
            or any(t.device != act.device or not t.is_contiguous() for t in inputs)
            or act.ndim != 2
            or weight.ndim != 2
            or min(*act.shape, *weight.shape) <= 0
        ):
            return False
        requirement = (
            _cutlass_gemm_mxfp8_requirement
            if self.backend == "flashinfer_cutlass"
            else _cute_dsl_gemm_mxfp8_requirement
        )
        args = (act, weight.t(), act_scale, weight_scale)
        kwargs = dict(out_dtype=self.output_dtype, use_8x4_sf_layout=False)
        try:
            _check_mm_mxfp8_problem_size(*args, **kwargs)
            return bool(requirement(*args, **kwargs))
        except (ValueError, RuntimeError):
            # An unavailable architecture/layout can still be served by a peer.
            return False

    def _prepare(self, inputs: list[torch.Tensor]):
        from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE, _get_cache_buf

        act, act_scale, weight, weight_scale = inputs
        major, minor = torch.cuda.get_device_capability(act.device)
        runner = _flashinfer_runner(self.backend, major, minor, self.output_dtype)
        out = act.new_empty((act.shape[0], weight.shape[0]), dtype=self.output_dtype)
        workspace = _get_cache_buf("mm_mxfp8_workspace", DEFAULT_WORKSPACE_SIZE, act.device)
        return runner, [act, weight.t(), act_scale, weight_scale, self.output_dtype, out, workspace]

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list:
        if not self._supports(inputs):
            return []
        runner, prepared = self._prepare(inputs)
        tactics = runner.get_valid_tactics(prepared, None)
        if self.backend == "flashinfer_cute_dsl":
            # Split-K tactics (last field > 1) reduce K in another order; keep the bits fixed.
            tactics = [t for t in tactics if not isinstance(t, tuple) or t[-1] == 1]
        return tactics

    def forward(self, inputs: list[torch.Tensor], tactic=-1) -> torch.Tensor:
        runner, prepared = self._prepare(inputs)
        runner.forward(prepared, tactic=tactic)
        return prepared[-2]


class TrtllmMXFP8GemmRunner(TunableRunner):
    """TensorRT-LLM's CUTLASS MXFP8 GEMM with an explicit config as the tactic."""

    _ALPHA: ClassVar[dict] = {}

    def __init__(self, output_dtype: torch.dtype):
        self.output_dtype = output_dtype

    def unique_id(self) -> tuple:
        return (self.output_dtype,)

    def _native(self):
        from .torch_custom_ops import MXFP8GemmRunner

        return MXFP8GemmRunner(self.output_dtype)

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list:
        act, act_scale, weight, weight_scale = inputs
        if (
            act.ndim != 2
            or weight.ndim != 2
            or act.dtype != torch.float8_e4m3fn
            or weight.dtype != torch.float8_e4m3fn
            or act.shape[1] != weight.shape[1]
            or any(t.device != act.device or not t.is_contiguous() for t in inputs)
        ):
            return []
        return list(range(self._native().mxfp8_gemm_runner.get_num_configs()))

    def forward(self, inputs: list[torch.Tensor], tactic=-1) -> torch.Tensor:
        act = inputs[0]
        alpha = self._ALPHA.get(act.device.index)
        if alpha is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Run the native MXFP8 GEMM once before CUDA graph capture")
            alpha = self._ALPHA[act.device.index] = torch.ones(
                1, dtype=torch.float32, device=act.device
            )
        return self._native().forward([*inputs, alpha], tactic=tactic)


class Sm107MXFP8GemmRunner(TunableRunner):
    """Expose the native prefill tile for the SM107 CSA2 O-B projection."""

    _ALPHA: ClassVar[dict] = {}

    def __init__(self, output_dtype: torch.dtype):
        self.output_dtype = output_dtype

    def unique_id(self) -> tuple:
        return (self.output_dtype,)

    def _supports(self, inputs: list[torch.Tensor]) -> bool:
        act, act_scale, weight, weight_scale = inputs
        return (
            self.output_dtype == torch.bfloat16
            and act.is_cuda
            and act.ndim == weight.ndim == 2
            and 1024 <= act.shape[0] <= 2048
            and tuple(weight.shape) == (5120, 8192)
            and act.shape[1] == 8192
            and act.dtype == weight.dtype == torch.float8_e4m3fn
            and act_scale.dtype == weight_scale.dtype == torch.uint8
            and act_scale.numel() == ((act.shape[0] + 127) // 128) * 128 * 256
            and weight_scale.numel() == 5120 * 256
            and all(t.device == act.device and t.is_contiguous() for t in inputs)
            and torch.cuda.get_device_capability(act.device) == (10, 7)
        )

    def _prepare(self, inputs: list[torch.Tensor]):
        from .cute_dsl_custom_ops import CuteDSLMXFP8RubinLinear

        act, act_scale, weight, weight_scale = inputs
        alpha = self._ALPHA.get(act.device.index)
        if alpha is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Run the SM107 MXFP8 GEMM before CUDA graph capture")
            alpha = self._ALPHA[act.device.index] = torch.ones(
                1, dtype=torch.float32, device=act.device
            )
        return CuteDSLMXFP8RubinLinear(self.output_dtype), [
            act,
            weight,
            act_scale,
            weight_scale,
            alpha,
        ]

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list:
        if not self._supports(inputs):
            return []
        from . import cute_dsl_custom_ops

        if not hasattr(cute_dsl_custom_ops, "CuteDSLMXFP8RubinLinear"):
            return []
        from .cute_dsl_custom_ops import _mxfp8_prefill_tactic_sm107

        runner, prepared = self._prepare(inputs)
        tactic = _mxfp8_prefill_tactic_sm107(runner, prepared)
        return [tactic] if tactic is not None else []

    def forward(self, inputs: list[torch.Tensor], tactic=-1) -> torch.Tensor:
        if not self._supports(inputs):
            raise ValueError("SM107 MXFP8 O-B GEMM does not support these inputs")
        if tactic == -1:
            tactics = self.get_valid_tactics(inputs, None)
            if not tactics:
                raise ValueError("SM107 MXFP8 O-B GEMM does not support these inputs")
            tactic = tactics[0]
        runner, prepared = self._prepare(inputs)
        return runner(prepared, tactic=tactic)


class MXFP8GemmUnifiedRunner(TunableRunner):
    """Compare explicit FlashInfer, CUTLASS, Swap-AB, Dense/Split-K CuTe DSL and SM107 tactics."""

    # Graph warmup visits each capture shape; cache and profiling use that exact M. The ranks of
    # the tuning group time a share of the tactics each, and compile each FlashInfer CuTe DSL kernel
    # once when they share JIT builds (share_library_kernel_caches). The swap-AB CuTe DSL tiles
    # stay in mxfp8_swapab's cache: every rank that runs one compiles it.
    tuning_config = TuningConfig(
        cold_l2_flush_bytes=_COLD_L2_FLUSH_BYTES,
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL,
        build_strategy=BuildStrategy.SHARED,
    )
    # Its tactics compile on their first run: loaded winners are primed before graph capture.
    primes_cached_tactics: ClassVar[bool] = True

    def __init__(
        self, output_dtype: torch.dtype, allowed_backends: tuple[str, ...] = MXFP8_DEFAULT_BACKENDS
    ):
        self.output_dtype = output_dtype
        self.allowed_backends = validate_mxfp8_backends(tuple(allowed_backends))
        self.runners = {
            backend: (
                MXFP8SwapABGemmRunner(output_dtype)
                if backend == "cutedsl_swap_ab"
                else MXFP8DenseCuTeDSLRunner(output_dtype)
                if backend == "cutedsl_dense"
                else MXFP8SplitKCuTeDSLRunner(output_dtype)
                if backend == "cutedsl_splitk"
                else TrtllmMXFP8GemmRunner(output_dtype)
                if backend == "trtllm_cutlass"
                else MXFP8Csa2OutputGemmRunner(output_dtype)
                if backend == "cutedsl_sm103_ob"
                else Sm107MXFP8GemmRunner(output_dtype)
                if backend == "cutedsl_sm107"
                else CuBLASLtMXFP8GemmRunner(output_dtype)
                if backend == "cublaslt"
                else FlashInferMXFP8GemmRunner(output_dtype, backend)
            )
            for backend in self.allowed_backends
        }

    def unique_id(self) -> tuple:
        return (self.output_dtype, self.allowed_backends)

    def tactic_space_key(self) -> tuple[str, ...] | None:
        keys = []
        if (
            self.runners.keys() & {"cutedsl_splitk", "cutedsl_sm103_ob"}
            and is_force_deterministic()
        ):
            keys.append("force_deterministic")
        if "cublaslt" in self.runners:
            keys.extend((str(torch.__version__), str(torch.version.cuda)))
        return tuple(keys) or None

    @classmethod
    def share_library_kernel_caches(cls) -> None:
        """Share FlashInfer's cache of CuTe DSL MXFP8 kernels across the processes that share JIT
        builds (``jit_share.share_kernel_caches``)."""
        try:
            import flashinfer
            from flashinfer.gemm import gemm_base
        except ImportError:
            return
        cache = getattr(gemm_base, "_CUTE_DSL_MM_MXFP8_KERNEL_CACHE", None)
        if isinstance(cache, dict) and not isinstance(cache, jit_share.SharedKernelCache):
            gemm_base._CUTE_DSL_MM_MXFP8_KERNEL_CACHE = _FlashInferKernelCache(
                f"flashinfer-{flashinfer.__version__}.mm_mxfp8.cute_dsl", cache
            )

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list[tuple]:
        return [
            (backend, tactic)
            for backend, runner in self.runners.items()
            for tactic in runner.get_valid_tactics(inputs, profile)
        ]

    def build_key(self, profile: OptimizationProfile, tactic):
        """Return the kernel that a CuTe DSL tactic compiles, which is the same for all shapes: its
        tile or its config. Other tactics use the default key."""
        if isinstance(tactic, tuple):
            backend, sub_tactic = tactic
            if backend == "cutedsl_swap_ab":
                return ("mxfp8_swapab", _SWAPAB_TILES[sub_tactic], self.output_dtype)
            if backend == "cutedsl_dense":
                return ("mxfp8_cutedsl", _CUTEDSL_DENSE_CONFIGS[sub_tactic], self.output_dtype)
            if backend == "cutedsl_splitk":
                return ("mxfp8_cutedsl", _CUTEDSL_SPLITK_CONFIGS[sub_tactic], self.output_dtype)
            if backend == "flashinfer_cute_dsl":
                return ("flashinfer.mm_mxfp8.cute_dsl", repr(sub_tactic), self.output_dtype)
        return super().build_key(profile, tactic)

    def forward(self, inputs: list[torch.Tensor], tactic=-1) -> torch.Tensor:
        if tactic == -1:
            for name, runner in self.runners.items():
                if name == "cutedsl_splitk" and is_force_deterministic():
                    continue
                supported = (
                    runner._supports(inputs)
                    if isinstance(runner, FlashInferMXFP8GemmRunner)
                    else bool(runner.get_valid_tactics(inputs, None))
                )
                if supported:
                    return runner(inputs, tactic=-1)
            raise ValueError("No allowed MXFP8 GEMM backend supports these inputs")
        backend, sub_tactic = tactic
        if backend == "cutedsl_splitk" and is_force_deterministic():
            # A profiling cache written without determinism must not launch non-deterministic
            # Split-K under FORCE_DETERMINISTIC=1; fall back to a deterministic backend.
            return self.forward(inputs, tactic=-1)
        if backend == "cublaslt" and not self.runners[backend].get_valid_tactics(inputs, None):
            return self.forward(inputs, tactic=-1)
        if backend == "cutedsl_sm103_ob":
            valid = self.runners[backend].get_valid_tactics(inputs, None)
            if sub_tactic not in valid:
                return self.forward(inputs, tactic=-1)
        return self.runners[backend](inputs, tactic=sub_tactic)


class CSA2QbMXFP8GemmRunner(MXFP8GemmUnifiedRunner):
    """Tune Q-B independently because attention-DP ranks may take different paths."""

    tuning_config = replace(
        MXFP8GemmUnifiedRunner.tuning_config,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )


def agree_mxfp8_tactics(custom_op: str) -> int:
    """Make the tuner's tensor-parallel ranks hold the tactics most of them chose for ``custom_op``,
    the MXFP8 quantizer, and the CSA2 dense projection ops tuned with it, since a step waits for
    its slowest rank. Collective. Returns how many of this rank's tactics changed.

    The GEMM's PARALLEL tuning already left every rank of the group the fastest entry of each
    profile that all of them tuned; the vote settles the independently-tuned quantizer, CSA2
    Q-B/O-A projections, and any GEMM profile only some ranks tuned."""
    from ..attention.backends.sparse.csa2.projection import CSA2_GROUPED_OUTPUT_AUTOTUNED_OP
    from ..attention.backends.sparse.csa2.query_projection import CSA2_FP8_QUERY_AUTOTUNED_OP
    from .torch_custom_ops import _MXFP8_QUANTIZE_AUTOTUNED_OP

    changed = AutoTuner.get().post_tune_merge_tactics(
        {
            custom_op,
            _MXFP8_QUANTIZE_AUTOTUNED_OP,
            CSA2_GROUPED_OUTPUT_AUTOTUNED_OP,
            CSA2_FP8_QUERY_AUTOTUNED_OP,
            CSA2_QB_MXFP8_AUTOTUNED_OP,
        },
        majority=True,
    )
    if changed:
        logger.info(f"[MXFP8] {changed} quantize/GEMM tactics set to the ranks' majority")
    return changed
