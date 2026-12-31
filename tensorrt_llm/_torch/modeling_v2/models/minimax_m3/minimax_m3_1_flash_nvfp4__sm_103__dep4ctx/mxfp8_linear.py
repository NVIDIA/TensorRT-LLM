# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# MV2-EXCEPTION(kernel): Dep4ctxMXFP8LinearMethod overrides the CUTLASS-path apply() of the shared MXFP8LinearMethod
# (tensorrt_llm/_torch/modules/linear.py), which cannot take a producer's MXFP8 input or an output buffer.
"""The MXFP8 linear method of this ModelCore's MXFP8 projections.

`install` swaps :class:`Dep4ctxMXFP8LinearMethod` onto every `Linear` on the shared `MXFP8LinearMethod`. Its `apply`
is bitwise the shared one and differs in four ways:

* Offered input: a producer that already wrote `trtllm::mxfp8_quantize(x, True)` hands it over with
  `offer_quantized_input`, and the next `apply` with that very tensor skips its own quantize.
* Eager activations of at least `FI_QUANT_MIN_ROWS` rows quantize with FlashInfer's CUDA MXFP8 quantizer.
* Eager GEMMs of at least `CUBLASLT_MIN_ROWS` rows run on cuBLASLt's block-scaled MXFP8 kernel (FP32 accumulation, no
  split-K) once warmup has tuned the native op, optionally into a buffer from `offer_output`.
* The native MXFP8 autotuner also profiles the exact row counts `SMALL_M_ROWS`, at which the prefill CUDA graphs
  replay their GEMMs.

Every other GEMM runs the shared method's dispatch.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from flashinfer import mxfp8_quantize as _fi_mxfp8_quantize
from torch import nn

from tensorrt_llm._torch.custom_ops.torch_custom_ops import MXFP8GemmRunner
from tensorrt_llm._torch.modules.linear import Linear, MXFP8LinearMethod
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

CUBLASLT_MIN_ROWS = 1024
FI_QUANT_MIN_ROWS = 8192
SMALL_M_ROWS: Tuple[int, ...] = (256, 512, 1024, 2048)

# Module attributes carrying the hand-offs to the next apply().
_OFFERED_INPUT = "_mxfp8_offered_input"
_OFFERED_INPUT_REQUIRED = "_mxfp8_offered_input_required"
_OFFERED_OUTPUT = "_mxfp8_offered_output"


def offer_quantized_input(
    module: Linear,
    input: torch.Tensor,
    act_e4m3: torch.Tensor,
    act_sf: torch.Tensor,
    required: bool = False,
) -> None:
    """Hand the next `apply` on `input` its MXFP8 quantization.

    `(act_e4m3, act_sf)` must equal `trtllm::mxfp8_quantize(input, True)`. `apply` uses them only for this very
    tensor and otherwise quantizes itself, or raises when `required` (the producer did not write `input`).
    """
    setattr(module, _OFFERED_INPUT, (input, act_e4m3, act_sf))
    setattr(module, _OFFERED_INPUT_REQUIRED, bool(required))


def withdraw_quantized_input(module: Linear) -> None:
    """Drop an offer that `apply` did not consume."""
    setattr(module, _OFFERED_INPUT, None)
    setattr(module, _OFFERED_INPUT_REQUIRED, False)


def has_offered_input(module: Linear) -> bool:
    """Whether an offered input is pending on `module`."""
    return getattr(module, _OFFERED_INPUT, None) is not None


def offer_output(module: Linear, out: torch.Tensor) -> None:
    """Hand the next `apply` a tensor to write its result into.

    Only the eager cuBLASLt GEMM takes it, so the caller compares the result with `out` and withdraws the offer
    after the call.
    """
    setattr(module, _OFFERED_OUTPUT, out)


def withdraw_output(module: Linear) -> None:
    """Drop an output offer that `apply` did not consume."""
    setattr(module, _OFFERED_OUTPUT, None)


def takes_offered_input(module: nn.Module) -> bool:
    """Whether `module` runs this ModelCore's linear method."""
    return isinstance(getattr(module, "quant_method", None), Dep4ctxMXFP8LinearMethod)


def _take_offered_input(
    module: Linear, input: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    offered = getattr(module, _OFFERED_INPUT, None)
    if offered is None:
        return None
    required = getattr(module, _OFFERED_INPUT_REQUIRED, False)
    withdraw_quantized_input(module)
    source, act_e4m3, act_sf = offered
    if source is not input:
        if required:
            raise RuntimeError(
                "[M3.1 dep4ctx] a required upstream MXFP8 input was offered but apply() got a different tensor; the "
                "offered tensor was not written, so it cannot be quantized here"
            )
        logger.warning_once(
            "[M3.1 dep4ctx] an upstream MXFP8 input was offered but apply() got a different tensor; quantizing here",
            key="dep4ctx_mxfp8_offer_mismatch",
        )
        return None
    return act_e4m3.reshape(-1, act_e4m3.shape[-1]), act_sf


def _take_offered_output(module: Linear, rows: int, dtype: torch.dtype) -> Optional[torch.Tensor]:
    out = getattr(module, _OFFERED_OUTPUT, None)
    if out is None:
        return None
    setattr(module, _OFFERED_OUTPUT, None)
    if (
        tuple(out.shape) != (rows, int(module.weight.shape[0]))
        or out.dtype != dtype
        or not out.is_contiguous()
    ):
        return None
    return out


def mxfp8_quantize(input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """`torch.ops.trtllm.mxfp8_quantize(input, True)` bit for bit, on FlashInfer's quantizer for large eager inputs."""
    if (
        input.dim() == 2
        and input.dtype == torch.bfloat16
        and input.shape[0] >= FI_QUANT_MIN_ROWS
        and input.shape[1] % 32 == 0
        and input.is_contiguous()
        and not is_torch_compiling()
        and not torch.cuda.is_current_stream_capturing()
    ):
        q, sf = _fi_mxfp8_quantize(input, True, backend="cuda")
        return q.view(torch.float8_e4m3fn), sf.view(torch.uint8).reshape(-1)
    return torch.ops.trtllm.mxfp8_quantize(input, True)


def _cublaslt_gemm(
    act_e4m3: torch.Tensor,
    act_sf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """`act @ weight.T` on cuBLASLt's block-scaled MXFP8 GEMM, into `out` when given."""
    e8m0 = torch.float8_e8m0fnu
    if out is not None:
        return torch._scaled_mm(
            act_e4m3,
            weight.t(),
            act_sf.view(e8m0),
            weight_scale.view(e8m0),
            out_dtype=out_dtype,
            out=out,
        )
    return torch._scaled_mm(
        act_e4m3, weight.t(), act_sf.view(e8m0), weight_scale.view(e8m0), out_dtype=out_dtype
    )


class Dep4ctxMXFP8LinearMethod(MXFP8LinearMethod):
    """The shared MXFP8 linear method with this ModelCore's apply() (see the module docstring)."""

    def apply(self, module: Linear, input: torch.Tensor, bias: Optional[torch.Tensor]):
        offered = _take_offered_input(module, input)
        original_shape = input.shape
        if input.dim() > 2:
            input = input.reshape(-1, input.shape[-1])
        input = input.contiguous()
        act_e4m3, act_sf = offered if offered is not None else mxfp8_quantize(input)
        rows = int(act_e4m3.shape[0])
        if (
            self.backend == "trtllm"
            and not self.needs_native_autotune
            and not is_torch_compiling()
            and rows >= CUBLASLT_MIN_ROWS
            and module.dtype in (torch.bfloat16, torch.float16)
        ):
            output = _cublaslt_gemm(
                act_e4m3,
                act_sf,
                module.weight,
                module.weight_scale,
                module.dtype,
                out=_take_offered_output(module, rows, module.dtype),
            )
        else:
            output = self._gemm_quantized(module, act_e4m3, act_sf)
        if bias is not None:
            output = output + bias
        if len(original_shape) > 2:
            output = output.reshape(*original_shape[:-1], output.shape[-1])
        return output


def install(model: nn.Module) -> int:
    """Swap :class:`Dep4ctxMXFP8LinearMethod` onto every shared `MXFP8LinearMethod` and add `SMALL_M_ROWS` to the
    autotuner. Returns the swap count.

    Call it after the weights exist and before warmup. Raises when a method has no CUTLASS path.
    """
    MXFP8GemmRunner.tune_exact_rows(SMALL_M_ROWS)
    count = 0
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if type(method) is not MXFP8LinearMethod:
            continue
        if not method.use_cutlass:
            raise RuntimeError(
                f"[M3.1 dep4ctx] {name}: the MXFP8 linear method has no CUTLASS path on this GPU"
            )
        method.__class__ = Dep4ctxMXFP8LinearMethod
        count += 1
    return count


__all__ = [
    "CUBLASLT_MIN_ROWS",
    "FI_QUANT_MIN_ROWS",
    "SMALL_M_ROWS",
    "Dep4ctxMXFP8LinearMethod",
    "has_offered_input",
    "install",
    "mxfp8_quantize",
    "offer_output",
    "offer_quantized_input",
    "takes_offered_input",
    "withdraw_output",
    "withdraw_quantized_input",
]
