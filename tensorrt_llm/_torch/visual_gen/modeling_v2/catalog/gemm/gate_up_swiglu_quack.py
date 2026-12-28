# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import install_cutlass_dsl_compatibility
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger


@lru_cache(maxsize=1)
def _quack_gemm_act():
    try:
        install_cutlass_dsl_compatibility()
        from quack.gemm_interface import gemm_act
    except (ImportError, AttributeError) as exc:
        logger.warning(f"QuACK gemm_act is unavailable: {exc}")
        return None
    return gemm_act


def gate_up_swiglu_quack_available() -> bool:
    return (
        torch.cuda.is_available()
        and get_sm_version() in (100, 103)
        and _quack_gemm_act() is not None
    )


def gate_up_swiglu_quack_fp16_available(device: torch.device | None = None) -> bool:
    """Return True when the tested SM100 FP16 QuACK SwiGLU path is usable on ``device``."""
    if not torch.cuda.is_available() or _quack_gemm_act() is None:
        return False
    if device is None:
        return get_sm_version() == 100
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (10, 0)


def gate_up_swiglu_quack_shape_ok(hidden_size: int, intermediate_size: int) -> bool:
    # TMA requires 16-byte alignment in each operand's contiguous dimension.
    return hidden_size % 8 == 0 and intermediate_size % 8 == 0


@torch.library.custom_op(
    "trtllm::visual_gen_v2_gate_up_swiglu_bf16", mutates_args=(), device_types="cuda"
)
def _gate_up_swiglu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.device != x.device
        or x.ndim != 2
        or weight.ndim != 2
        or weight.shape[1] != x.shape[1]
        or weight.shape[0] % 2
        or not gate_up_swiglu_quack_shape_ok(x.shape[1], weight.shape[0] // 2)
    ):
        raise ValueError(
            "Expected BF16 x [M,K] and weight [2I,K] on one device, with K and I divisible by 8."
        )
    gemm_act = _quack_gemm_act()
    if gemm_act is None:
        raise RuntimeError("QuACK gemm_act is unavailable.")
    _, out = gemm_act(
        x.contiguous(),
        weight.t(),
        activation="swiglu",
        store_preact=False,
        tuned=False,
        concat_layout=("B",),
    )
    return out


@_gate_up_swiglu.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0] // 2))


class GateUpSwiGLU(OpWrapper):
    """Apply the QuACK BF16 GEMM SwiGLU epilogue to packed gate/up weight rows."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            "Compiled projection with partial token and output tiles",
            dict(tokens=133, hidden=256, intermediate=200),
        ),
    )

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _gate_up_swiglu(x, weight)

    def reference(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        gate_weights, up_weights = weight.float().chunk(2, dim=0)
        with true_fp32_matmul():
            gate = F.linear(x.float(), gate_weights)
            up = F.linear(x.float(), up_weights)
        return (F.silu(gate) * up).to(x.dtype)


gate_up_swiglu_quack_bf16 = GateUpSwiGLU()


def pack_interleaved_swiglu_for_quack(
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    gate_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pack ``[up; gate]`` (or ``[gate; up]``) SwiGLU parameters into QuACK interleaved ``[g0, u0, ...]``."""
    if weight.ndim != 2 or weight.shape[0] % 2 != 0:
        raise ValueError(f"Expected 2D weight with even rows, got {tuple(weight.shape)}")
    half = weight.shape[0] // 2
    first, second = weight.chunk(2, dim=0)
    w_gate, w_up = (first, second) if gate_first else (second, first)
    w_interleaved = (
        torch.stack((w_gate, w_up), dim=1).reshape(2 * half, weight.shape[1]).contiguous()
    )
    b_interleaved: torch.Tensor | None = None
    if bias is not None:
        if bias.ndim != 1 or bias.shape[0] != 2 * half:
            raise ValueError(f"Expected 1D bias of length {2 * half}, got {tuple(bias.shape)}")
        bfirst, bsecond = bias.chunk(2, dim=0)
        b_gate, b_up = (bfirst, bsecond) if gate_first else (bsecond, bfirst)
        b_interleaved = torch.stack((b_gate, b_up), dim=1).reshape(2 * half).contiguous()
    return w_interleaved, b_interleaved


@torch.library.custom_op(
    "trtllm::visual_gen_v2_gate_up_swiglu_fp16",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _gate_up_swiglu_fp16(
    x: torch.Tensor,
    weight_interleaved: torch.Tensor,
    bias_interleaved: torch.Tensor | None = None,
    tuned: bool = False,
) -> torch.Tensor:
    if (
        not x.is_cuda
        or x.dtype != torch.float16
        or weight_interleaved.dtype != torch.float16
        or weight_interleaved.device != x.device
        or weight_interleaved.ndim != 2
        or weight_interleaved.shape[1] != x.shape[-1]
        or weight_interleaved.shape[0] % 2 != 0
        or not gate_up_swiglu_quack_shape_ok(x.shape[-1], weight_interleaved.shape[0] // 2)
    ):
        raise ValueError(
            "Expected CUDA FP16 x [..., K] and weight [2I, K] on one device, with K and I divisible by 8."
        )
    if bias_interleaved is not None and (
        bias_interleaved.device != x.device
        or bias_interleaved.ndim != 1
        or bias_interleaved.shape[0] != weight_interleaved.shape[0]
        or bias_interleaved.dtype not in (torch.float16, torch.float32)
    ):
        raise ValueError("Expected 1D FP16/FP32 bias matching weight.shape[0] on x.device.")
    gemm_act = _quack_gemm_act()
    if gemm_act is None:
        raise RuntimeError("QuACK gemm_act is unavailable.")
    out_shape = (*x.shape[:-1], weight_interleaved.shape[0] // 2)
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    if x_2d.shape[0] == 0:
        return x.new_empty(out_shape)
    if x_2d.data_ptr() % 16 != 0:
        x_2d = x_2d.clone()
    w_contig = weight_interleaved.contiguous()
    if w_contig.data_ptr() % 16 != 0:
        w_contig = w_contig.clone()
    bias_arg = bias_interleaved.contiguous() if bias_interleaved is not None else None
    _, out = gemm_act(
        x_2d,
        w_contig.t(),
        bias=bias_arg,
        activation="swiglu",
        store_preact=False,
        tuned=tuned,
        concat_layout=None,
    )
    return out.reshape(out_shape)


@_gate_up_swiglu_fp16.register_fake
def _(
    x: torch.Tensor,
    weight_interleaved: torch.Tensor,
    bias_interleaved: torch.Tensor | None = None,
    tuned: bool = False,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight_interleaved.shape[0] // 2), dtype=torch.float16)


class GateUpSwiGLUFp16(OpWrapper):
    """Apply QuACK FP16 GEMM + optional bias + SwiGLU to interleaved ``[g0, u0, ...]`` weights."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            "FP16 SwiGLU with bias and partial token tile",
            dict(tokens=133, hidden=256, intermediate=200, with_bias=True),
        ),
        Cell(
            "FP16 SwiGLU without bias",
            dict(tokens=64, hidden=128, intermediate=256, with_bias=False),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight_interleaved: torch.Tensor,
        bias_interleaved: torch.Tensor | None = None,
        *,
        tuned: bool = False,
    ) -> torch.Tensor:
        if torch.is_grad_enabled() and (
            x.requires_grad
            or weight_interleaved.requires_grad
            or (bias_interleaved is not None and bias_interleaved.requires_grad)
        ):
            raise ValueError("QuACK FP16 GateUpSwiGLU does not support autograd.")
        return _gate_up_swiglu_fp16(x, weight_interleaved, bias_interleaved, bool(tuned))

    def reference(
        self,
        x: torch.Tensor,
        weight_interleaved: torch.Tensor,
        bias_interleaved: torch.Tensor | None = None,
        *,
        tuned: bool = False,
    ) -> torch.Tensor:
        del tuned
        w_gate = weight_interleaved[0::2].float()
        w_up = weight_interleaved[1::2].float()
        b_gate = bias_interleaved[0::2].float() if bias_interleaved is not None else None
        b_up = bias_interleaved[1::2].float() if bias_interleaved is not None else None
        with true_fp32_matmul():
            gate = F.linear(x.float(), w_gate, b_gate)
            up = F.linear(x.float(), w_up, b_up)
        return (F.silu(gate) * up).to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight_interleaved: torch.Tensor,
        bias_interleaved: torch.Tensor | None = None,
        *,
        tuned: bool = False,
    ) -> None:
        del tuned
        assert x.is_cuda and weight_interleaved.device == x.device
        assert x.dtype == torch.float16 and weight_interleaved.dtype == torch.float16
        assert weight_interleaved.ndim == 2 and weight_interleaved.shape[1] == x.shape[-1]
        assert weight_interleaved.shape[0] % 2 == 0
        assert gate_up_swiglu_quack_shape_ok(x.shape[-1], weight_interleaved.shape[0] // 2)
        if bias_interleaved is not None:
            assert bias_interleaved.device == x.device and bias_interleaved.ndim == 1
            assert bias_interleaved.shape[0] == weight_interleaved.shape[0]
            assert bias_interleaved.dtype in (torch.float16, torch.float32)


gate_up_swiglu_quack_fp16 = GateUpSwiGLUFp16()


@torch.library.custom_op(
    "trtllm::visual_gen_v2_gate_up_swiglu_bf16_bias",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _gate_up_swiglu_bf16_bias(
    x: torch.Tensor,
    weight_interleaved: torch.Tensor,
    bias_interleaved: torch.Tensor | None = None,
    tuned: bool = False,
) -> torch.Tensor:
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight_interleaved.dtype != torch.bfloat16
        or weight_interleaved.device != x.device
        or weight_interleaved.ndim != 2
        or weight_interleaved.shape[1] != x.shape[-1]
        or weight_interleaved.shape[0] % 2 != 0
        or not gate_up_swiglu_quack_shape_ok(x.shape[-1], weight_interleaved.shape[0] // 2)
    ):
        raise ValueError(
            "Expected CUDA BF16 x [..., K] and weight [2I, K] on one device, with K and I divisible by 8."
        )
    if bias_interleaved is not None and (
        bias_interleaved.device != x.device
        or bias_interleaved.ndim != 1
        or bias_interleaved.shape[0] != weight_interleaved.shape[0]
        or bias_interleaved.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("Expected 1D BF16/FP32 bias matching weight.shape[0] on x.device.")
    gemm_act = _quack_gemm_act()
    if gemm_act is None:
        raise RuntimeError("QuACK gemm_act is unavailable.")
    out_shape = (*x.shape[:-1], weight_interleaved.shape[0] // 2)
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    if x_2d.shape[0] == 0:
        return x.new_empty(out_shape)
    bias_arg = bias_interleaved.contiguous() if bias_interleaved is not None else None
    _, out = gemm_act(
        x_2d,
        weight_interleaved.contiguous().t(),
        bias=bias_arg,
        activation="swiglu",
        store_preact=False,
        tuned=tuned,
        concat_layout=None,
    )
    return out.reshape(out_shape)


@_gate_up_swiglu_bf16_bias.register_fake
def _(
    x: torch.Tensor,
    weight_interleaved: torch.Tensor,
    bias_interleaved: torch.Tensor | None = None,
    tuned: bool = False,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight_interleaved.shape[0] // 2), dtype=torch.bfloat16)


class GateUpSwiGLUBf16Bias(OpWrapper):
    """Apply QuACK BF16 GEMM + optional bias + SwiGLU to interleaved ``[g0, u0, ...]`` weights."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "BF16 SwiGLU with bias and partial token tile",
            dict(tokens=133, hidden=256, intermediate=200, with_bias=True),
        ),
        Cell(
            "BF16 SwiGLU without bias",
            dict(tokens=64, hidden=128, intermediate=256, with_bias=False),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight_interleaved: torch.Tensor,
        bias_interleaved: torch.Tensor | None = None,
        *,
        tuned: bool = False,
    ) -> torch.Tensor:
        if torch.is_grad_enabled() and (
            x.requires_grad
            or weight_interleaved.requires_grad
            or (bias_interleaved is not None and bias_interleaved.requires_grad)
        ):
            raise ValueError("QuACK BF16 GateUpSwiGLUBf16Bias does not support autograd.")
        return _gate_up_swiglu_bf16_bias(x, weight_interleaved, bias_interleaved, bool(tuned))

    def reference(
        self,
        x: torch.Tensor,
        weight_interleaved: torch.Tensor,
        bias_interleaved: torch.Tensor | None = None,
        *,
        tuned: bool = False,
    ) -> torch.Tensor:
        del tuned
        w_gate = weight_interleaved[0::2].float()
        w_up = weight_interleaved[1::2].float()
        b_gate = bias_interleaved[0::2].float() if bias_interleaved is not None else None
        b_up = bias_interleaved[1::2].float() if bias_interleaved is not None else None
        with true_fp32_matmul():
            gate = F.linear(x.float(), w_gate, b_gate)
            up = F.linear(x.float(), w_up, b_up)
        return (F.silu(gate) * up).to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight_interleaved: torch.Tensor,
        bias_interleaved: torch.Tensor | None = None,
        *,
        tuned: bool = False,
    ) -> None:
        del tuned
        assert x.is_cuda and weight_interleaved.device == x.device
        assert x.dtype == torch.bfloat16 and weight_interleaved.dtype == torch.bfloat16
        assert weight_interleaved.ndim == 2 and weight_interleaved.shape[1] == x.shape[-1]
        assert weight_interleaved.shape[0] % 2 == 0
        assert gate_up_swiglu_quack_shape_ok(x.shape[-1], weight_interleaved.shape[0] // 2)
        if bias_interleaved is not None:
            assert bias_interleaved.device == x.device and bias_interleaved.ndim == 1
            assert bias_interleaved.shape[0] == weight_interleaved.shape[0]
            assert bias_interleaved.dtype in (torch.bfloat16, torch.float32)


gate_up_swiglu_quack_bf16_bias = GateUpSwiGLUBf16Bias()
