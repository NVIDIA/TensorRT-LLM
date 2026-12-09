# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from .gate_up_swiglu_quack import _quack_gemm_act


@lru_cache(maxsize=1)
def _quack_bf16_gemm_runner():
    """Lazily load QuACK gemm_tuned.fn with the pinned SM100 256x512 swap_ab=True config.

    Calls ``_quack_gemm_act()`` first so CUTLASS-DSL compatibility shims are installed
    through the allowlisted catalog provider in ``gate_up_swiglu_quack.py`` before
    importing ``quack``. Pinning ``GemmConfig`` directly avoids cold-start autotuning
    and removes any dependency on ``QUACK_CACHE_DIR``.
    """
    if _quack_gemm_act() is None:
        return None
    try:
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_tuned
    except (ImportError, AttributeError) as exc:
        logger.warning(f"QuACK gemm_tuned is unavailable: {exc}")
        return None
    cfg = GemmConfig(
        tile_m=256,
        tile_n=512,
        tile_k=None,
        num_warps=None,
        pingpong=False,
        is_dynamic_persistent=True,
        cluster_m=2,
        cluster_n=1,
        cluster_k=1,
        swap_ab=True,
        max_swizzle_size=8,
        device_capacity=10,
        use_tma_gather=False,
    )
    return gemm_tuned.fn, cfg


_QUACK_BF16_FAILED_DEVICES: set[int] = set()


def _is_sm100_device(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is None:
        return get_sm_version() == 100
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (10, 0)


def bf16_gemm_quack_available(device: torch.device | None = None) -> bool:
    if not (_is_sm100_device(device) and _quack_bf16_gemm_runner() is not None):
        return False
    dev_idx = (
        device.index
        if device is not None and device.index is not None
        else torch.cuda.current_device()
    )
    return dev_idx not in _QUACK_BF16_FAILED_DEVICES


def bf16_gemm_quack_shape_ok(in_features: int, out_features: int) -> bool:
    # TMA requires 16-byte alignment in each operand's contiguous dimension (8 BF16 elements).
    return in_features > 0 and out_features > 0 and in_features % 8 == 0 and out_features % 8 == 0


def _is_recoverable_quack_setup_error(exc: Exception) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return False
    if isinstance(
        exc, (ImportError, AttributeError, FileNotFoundError, PermissionError, NotImplementedError)
    ):
        return True
    name = type(exc).__name__.lower()
    if any(
        token in name for token in ("compiler", "compile", "dsl", "jit", "nvrtc", "ptx", "cache")
    ):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "compile",
            "compiler",
            "nvrtc",
            "ptxas",
            "cutlass",
            "tvm_ffi",
            "cache",
            "no module named",
        )
    )


@torch.library.custom_op(
    "trtllm::visual_gen_v2_bf16_gemm_quack",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _bf16_gemm_quack(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.device != x.device
        or x.ndim != 2
        or weight.ndim != 2
        or weight.shape[1] != x.shape[1]
        or not bf16_gemm_quack_shape_ok(x.shape[1], weight.shape[0])
    ):
        raise ValueError(
            "Expected BF16 x [M,K] and weight [N,K] on one device, "
            "with K and N positive and divisible by 8."
        )
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[0]))
    if not bf16_gemm_quack_available(x.device):
        return F.linear(x, weight)
    runner = _quack_bf16_gemm_runner()
    if runner is None:
        return F.linear(x, weight)
    gemm_fn, cfg = runner
    dev_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    x_contig = x.contiguous()
    if x_contig.data_ptr() % 16 != 0:
        x_contig = x_contig.clone()
    w_contig = weight.contiguous()
    if w_contig.data_ptr() % 16 != 0:
        w_contig = w_contig.clone()
    out = x_contig.new_empty((x_contig.shape[0], w_contig.shape[0]))
    try:
        with torch.cuda.device(x_contig.device):
            gemm_fn(
                x_contig,
                w_contig.t(),
                out,
                C=None,
                bias=None,
                dynamic_scheduler=cfg.is_dynamic_persistent,
                config=cfg,
            )
        return out
    except Exception as exc:
        if not _is_recoverable_quack_setup_error(exc):
            raise
        del x_contig, w_contig, out
        _QUACK_BF16_FAILED_DEVICES.add(dev_idx)
        logger.warning(
            "QuACK BF16 GEMM setup failed on cuda:%d (%s); falling back to F.linear.",
            dev_idx,
            exc,
        )
        return F.linear(x, weight)


@_bf16_gemm_quack.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


_QUACK_BF16_DEFAULT_MIN_M = 4096
_QUACK_BF16_DEFAULT_MIN_K = 2048
_QUACK_BF16_DEFAULT_MIN_N = 2048


class Bf16GemmQuack(OpWrapper):
    """Apply pinned SM100 QuACK 2-CTA 256x512 swap_ab=True BF16 GEMM: x[M,K] @ weight[N,K].T."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            "Large BF16 projection with partial token tile",
            dict(m=4099, k=2048, n=2048),
        ),
        Cell(
            "Small BF16 projection with partial token and output tiles",
            dict(m=133, k=256, n=200),
        ),
    )

    def supports_linear(
        self,
        *,
        in_features: int,
        out_features: int,
        has_quant: bool = False,
        has_bias: bool = False,
        min_k: int = _QUACK_BF16_DEFAULT_MIN_K,
        min_n: int = _QUACK_BF16_DEFAULT_MIN_N,
    ) -> bool:
        """Check load-invariant linear eligibility once at module construction."""
        return (
            not has_quant
            and not has_bias
            and bf16_gemm_quack_available()
            and in_features >= min_k
            and out_features >= min_n
            and bf16_gemm_quack_shape_ok(in_features, out_features)
        )

    def can_use(
        self,
        *,
        enabled: bool,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        min_m: int = _QUACK_BF16_DEFAULT_MIN_M,
    ) -> bool:
        """Check dynamic per-call tensor shape, dtype, and minimum token threshold."""
        if (
            not enabled
            or bias is not None
            or x.ndim < 2
            or not x.is_cuda
            or not bf16_gemm_quack_available(x.device)
            or x.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or weight.device != x.device
            or x.shape[-1] != weight.shape[1]
        ):
            return False
        if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
            return False
        if x.ndim == 2:
            m = x.shape[0]
        elif x.ndim == 3:
            m = x.shape[0] * x.shape[1]
        else:
            m = x.numel() // x.shape[-1]
        return m >= min_m

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _bf16_gemm_quack(x, weight)

    def reference(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        with true_fp32_matmul():
            return F.linear(x.float(), weight.float()).to(x.dtype)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        assert x.is_cuda and weight.device == x.device
        assert x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
        assert x.ndim == 2 and weight.ndim == 2 and weight.shape[1] == x.shape[1]
        assert bf16_gemm_quack_shape_ok(x.shape[1], weight.shape[0])


bf16_gemm_quack = Bf16GemmQuack()
