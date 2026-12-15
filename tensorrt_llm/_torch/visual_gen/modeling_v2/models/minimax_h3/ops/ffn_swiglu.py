# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 fused BF16 gate_up projection + SwiGLU op wrapper with SM100/SM107 backend dispatch."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm.logger import logger

from ....catalog.activation.swiglu import swiglu
from ....catalog.gemm.gate_up_swiglu_quack import (
    gate_up_swiglu_quack_available,
    gate_up_swiglu_quack_shape_ok,
)
from ....catalog.gemm.gate_up_swiglu_quack import gate_up_swiglu_quack_bf16 as quack_gate_up_swiglu
from ..kernels import gate_up_swiglu_sm107 as _rubin_gate_up_swiglu
from ..kernels.ffn_swiglu_cute import (
    I_DIM,
    K_DIM,
    ffn_swiglu_cute,
    ffn_swiglu_cute_available,
    ffn_swiglu_cute_shape_ok,
    validate_gate_up_swiglu_inputs,
)
from ..kernels.ffn_swiglu_cute_u8 import (
    BANDED_THRESHOLD,
    U8_MAX_ROWS,
    U8_MIN_ROWS,
    ffn_swiglu_cute_u8,
    ffn_swiglu_cute_u8_available,
    ffn_swiglu_cute_u8_banded,
    ffn_swiglu_cute_u8_variants,
)

SM107_LAYOUT = "row_major_contiguous_256b"
SM107_ALIGNMENT_BYTES = 256

# The SM107 kernel's output equals the stock path's (F.linear + SwiGLU) bit for bit from 16 rows up,
# as observed on the TRT-LLM 1.4.0rc6 runtime at small, uneven and tile-boundary row counts up to
# 40,000; the stock GEMM's kernel choice belongs to the runtime's cuBLAS, so a new runtime is
# measured again. Below 16 rows the stock GEMM takes a kernel with another summation order, so
# those rows keep the stock path.
SM107_MIN_ROWS = 16


def _is_sm107_device(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is None:
        return torch.cuda.get_device_capability() == (10, 7)
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (10, 7)


def ffn_swiglu_rubin_available(device: torch.device | None = None) -> bool:
    """Return True when the SM107 Rubin CuTe-DSL BF16 Gate+Up+SwiGLU kernel can run."""
    return _rubin_gate_up_swiglu.AVAILABLE and _is_sm107_device(device)


def ffn_swiglu_rubin_projection_ok(weight_shape: tuple[int, ...], in_features: int) -> bool:
    """Return True when projection dimensions match the H3 FFN shape (28672, 5376)."""
    return (
        tuple(weight_shape) == (_rubin_gate_up_swiglu.N_TOT, _rubin_gate_up_swiglu.K_DIM)
        and in_features == _rubin_gate_up_swiglu.K_DIM
    )


def _rubin_tensor_layout(x: torch.Tensor, weight: torch.Tensor, *, check_ptr: bool = True) -> str:
    if (
        x.ndim != 2
        or weight.ndim != 2
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.stride(1) != 1
        or weight.stride(1) != 1
    ):
        return "non_contiguous"
    if check_ptr and (
        x.data_ptr() % SM107_ALIGNMENT_BYTES != 0 or weight.data_ptr() % SM107_ALIGNMENT_BYTES != 0
    ):
        return "unaligned"
    return SM107_LAYOUT


def ffn_swiglu_rubin_shape_ok(
    x: torch.Tensor, weight: torch.Tensor, *, check_ptr: bool = True
) -> bool:
    """Return True for at least ``SM107_MIN_ROWS`` rows of the H3 FFN shape in the kernel's layout."""
    if x.ndim < 2 or weight.ndim != 2 or weight.shape[1] != x.shape[-1]:
        return False
    x_2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
    return (
        x_2d.shape[0] >= SM107_MIN_ROWS
        and ffn_swiglu_rubin_projection_ok(weight.shape, x_2d.shape[1])
        and _rubin_tensor_layout(x_2d, weight, check_ptr=check_ptr) == SM107_LAYOUT
    )


def _ensure_rubin_compiled(device: torch.device | None = None) -> Callable[..., None] | None:
    """The SM107 kernel for ``device``, compiled at its first call; None if it does not compile.

    Nothing is remembered about a failure: the caller keeps the answer (``GatedMLP`` asks once,
    at load, through ``H3GateUpSwiGLU.supports_projection``), and a later caller compiles again.
    """
    dev_idx = (
        device.index
        if device is not None and device.index is not None
        else torch.cuda.current_device()
    )
    try:
        return _rubin_gate_up_swiglu.get_compiled(dev_idx)
    except _rubin_gate_up_swiglu.COMPILE_ERRORS as exc:
        logger.warning(
            f"Rubin BF16 GateUpSwiGLU compile failed on cuda:{dev_idx}; "
            f"falling back to base BF16 SwiGLU: {exc}"
        )
        return None


def _fallback_rubin_gate_up_swiglu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return swiglu(F.linear(x, weight), None)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ffn_swiglu_rubin_cute",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def ffn_swiglu_rubin_cute(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Opaque custom op for SM107 H3 BF16 FFN Gate+Up+SwiGLU; other rows take the stock path."""
    validate_gate_up_swiglu_inputs(x, weight)
    if x.shape[0] == 0:
        return torch.empty((0, weight.shape[0] // 2), dtype=x.dtype, device=x.device)
    if (
        ffn_swiglu_rubin_available(x.device)
        and weight.is_cuda
        and weight.device == x.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and ffn_swiglu_rubin_shape_ok(x, weight, check_ptr=True)
    ):
        launch = _ensure_rubin_compiled(x.device)
        if launch is not None:
            out = x.new_empty((x.shape[0], _rubin_gate_up_swiglu.D_HALF))
            if out.data_ptr() % SM107_ALIGNMENT_BYTES == 0:
                launch(x, weight, out)
                return out
    return _fallback_rubin_gate_up_swiglu(x, weight)


@ffn_swiglu_rubin_cute.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0] // 2))


# The SM100 U8 kernel variants (by ``ffn_swiglu_cute_u8_banded`` value) that compiled on each
# device, resolved at load by ``H3GateUpSwiGLU.supports_projection``. A device with no entry,
# or a variant missing from its entry, keeps the stock SM100 kernel.
_u8_variants: dict[int, frozenset[bool]] = {}


def _resolve_u8_variants(device: torch.device | None) -> frozenset[bool]:
    """Compile the U8 kernel variants for ``device`` once and say on rank 0 which rows they take."""
    idx = device.index if device is not None and device.index is not None else None
    idx = torch.cuda.current_device() if idx is None else idx
    if idx not in _u8_variants:
        variants = ffn_swiglu_cute_u8_variants(torch.device("cuda", idx))
        _u8_variants[idx] = variants
        rank0 = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        if variants and rank0:
            spans = {
                False: f"{U8_MIN_ROWS} to {BANDED_THRESHOLD - 1}",
                True: f"{BANDED_THRESHOLD} to {U8_MAX_ROWS}",
            }
            rows = " and ".join(spans[banded] for banded in sorted(variants))
            logger.info(
                f"MiniMax-H3 GateUp+SwiGLU: the SM100 U8 kernel takes {rows} rows; "
                "other rows keep the default kernel."
            )
    return _u8_variants[idx]


def _u8_takes(x: torch.Tensor) -> bool:
    """Whether the SM100 U8 kernel variant for these rows compiled at load on x's device."""
    rows = x.shape[0]
    return U8_MIN_ROWS <= rows <= U8_MAX_ROWS and ffn_swiglu_cute_u8_banded(
        rows
    ) in _u8_variants.get(x.device.index, frozenset())


class H3GateUpSwiGLU(OpWrapper):
    """Fused BF16 ``gate_up_proj + SwiGLU`` dispatching SM107 CuTe-DSL, SM100 CuTe-DSL, or QuACK.

    On SM100, calls of 1,024 to 8,192 rows take the U8 2-CTA kernel when its variant for those
    rows compiled at load (``supports_projection``); other rows take the stock SM100 kernel.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_107})
    CELLS = (
        Cell(
            "Released MiniMax-H3 FFN shape (SM100 CuTe-DSL cluster=(4,1) kernel)",
            dict(tokens=257, hidden=K_DIM, intermediate=I_DIM),
        ),
        Cell(
            "MiniMax-H3 SM107 supported GateUp+SwiGLU shape",
            dict(tokens=9478, hidden=K_DIM, intermediate=I_DIM),
        ),
        Cell(
            "Non-H3 BF16 shape (catalog QuACK SwiGLU fallback)",
            dict(tokens=133, hidden=256, intermediate=200),
        ),
    )

    def available(self, device: torch.device | None = None) -> bool:
        return (
            ffn_swiglu_cute_available(device)
            or ffn_swiglu_rubin_available(device)
            or gate_up_swiglu_quack_available()
        )

    def supports_projection(self, proj) -> bool:
        """Check load-invariant projection preconditions once at load time."""
        has_bias = (
            proj.has_bias if hasattr(proj, "has_bias") else getattr(proj, "bias", None) is not None
        )
        if proj.has_any_quant or proj.tp_size != 1 or has_bias:
            return False
        if hasattr(proj, "in_features") and hasattr(proj, "out_features"):
            in_features, out_features = proj.in_features, proj.out_features
        else:
            out_features, in_features = proj.weight.shape
        if out_features % 2 != 0:
            return False
        proj_dev = proj.weight.device if hasattr(proj, "weight") and proj.weight.is_cuda else None
        if ffn_swiglu_rubin_available(proj_dev) and ffn_swiglu_rubin_projection_ok(
            (out_features, in_features), in_features
        ):
            return _ensure_rubin_compiled(proj_dev) is not None
        if ffn_swiglu_cute_u8_available(proj_dev) and ffn_swiglu_cute_shape_ok(
            (out_features, in_features), in_features
        ):
            _resolve_u8_variants(proj_dev)
        return ffn_swiglu_cute_shape_ok(
            (out_features, in_features), in_features
        ) or gate_up_swiglu_quack_shape_ok(in_features, out_features // 2)

    def can_use(self, *, enabled: bool, weight: torch.Tensor, x: torch.Tensor) -> bool:
        """Check dynamic per-step tensor preconditions for fused BF16 gate_up + SwiGLU."""
        if (
            not enabled
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.ndim < 2
            or torch.is_grad_enabled()
            or weight.dtype != torch.bfloat16
            or weight.device != x.device
        ):
            return False
        if ffn_swiglu_rubin_available(x.device):
            if not ffn_swiglu_rubin_projection_ok(weight.shape, x.shape[-1]):
                return False
            return ffn_swiglu_rubin_shape_ok(x, weight, check_ptr=not torch.compiler.is_compiling())
        if ffn_swiglu_cute_available(x.device) and ffn_swiglu_cute_shape_ok(
            weight.shape, x.shape[-1]
        ):
            return True
        return gate_up_swiglu_quack_available() and gate_up_swiglu_quack_shape_ok(
            x.shape[-1], weight.shape[0] // 2
        )

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if ffn_swiglu_rubin_available(x.device) and ffn_swiglu_rubin_projection_ok(
            weight.shape, x.shape[-1]
        ):
            return ffn_swiglu_rubin_cute(x, weight)
        if ffn_swiglu_cute_available(x.device) and ffn_swiglu_cute_shape_ok(
            weight.shape, x.shape[-1]
        ):
            if _u8_takes(x):
                return ffn_swiglu_cute_u8(x, weight)
            return ffn_swiglu_cute(x, weight)
        return quack_gate_up_swiglu(x, weight)

    def reference(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        gate_w, up_w = weight.float().chunk(2, dim=0)
        with true_fp32_matmul():
            gate = F.linear(x.float(), gate_w)
            up = F.linear(x.float(), up_w)
        return (F.silu(gate) * up).to(x.dtype)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        assert x.is_cuda and weight.device == x.device
        assert x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
        assert x.ndim == 2 and weight.ndim == 2 and weight.shape[1] == x.shape[1]
        assert weight.shape[0] % 2 == 0
        assert (
            ffn_swiglu_rubin_projection_ok(weight.shape, x.shape[1])
            or ffn_swiglu_cute_shape_ok(weight.shape, x.shape[1])
            or gate_up_swiglu_quack_shape_ok(x.shape[1], weight.shape[0] // 2)
        )


h3_gate_up_swiglu = H3GateUpSwiGLU()
