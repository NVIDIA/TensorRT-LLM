# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 hand-offs: a kernel that already wrote the MXFP8 form of the next projection's input offers it, and that
projection's GEMM skips its own quantization.

A producer (a fused add + RMSNorm, the MSA decode's epilogue, a SwiGLU) that wrote `x` and, in the same launch, the
E4M3 rows and swizzled UE8M0 scales `trtllm::mxfp8_quantize(x, True)` would write, calls `offer(linear, x, q8, sf)`.
The linear's next `apply` takes the pair when it is called with that very tensor `x` and runs the GEMM the stock
apply runs on the same operands: the decode-graph AutoTuner GEMM (`mxfp8_gemm_autotuned`, the same op key and
tactics as the stock quantize-and-GEMM) under its dispatch, the quantized GEMM otherwise. A call with another tensor
ignores the offer (a view or copy made in between is quantized as usual) unless the producer marked it `required`
(it left `x` itself unwritten), which raises. `withdraw` drops an offer nobody took.

`install(linear)` gives an MXFP8 linear this method; `set_gemm_override` lets an area of the ModelCore run its
pinned GEMM on the taken operands where the stock apply would take its AutoTuner dispatch (the override returns None for
shapes it does not pin or backends the linear's allowlist excludes). It is set once, at load. A method without the
compiled MXFP8 GEMM (`use_cutlass` false) ignores an optional offer and raises on a required one.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch

from tensorrt_llm._torch.custom_ops.torch_custom_ops import mxfp8_gemm_autotuned
from tensorrt_llm._torch.modules.linear import Linear, MXFP8LinearMethod

#: `(act_e4m3, act_sf, weight, weight_scale, out_dtype, allowed_backends) -> Optional[Tensor]`: the GEMM a projection
#: runs on taken operands, or None for the stock dispatch. `allowed_backends` is the linear's
#: `mxfp8_allowed_backends`.
GemmOverride = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.dtype, Tuple[str, ...]],
    Optional[torch.Tensor],
]


_GEMM_OVERRIDE: Optional[GemmOverride] = None


def set_gemm_override(override: Optional[GemmOverride]) -> None:
    """The GEMM every hand-off method runs on taken operands before its stock dispatch; set once, at load."""
    global _GEMM_OVERRIDE
    _GEMM_OVERRIDE = override


def offer(
    linear: Linear,
    source: torch.Tensor,
    act_e4m3: torch.Tensor,
    act_sf: torch.Tensor,
    required: bool = False,
) -> None:
    """Hand `linear`'s next `apply` on `source` the MXFP8 operands a producer wrote for it."""
    linear._mxfp8_offered_input = (source, act_e4m3, act_sf)
    linear._mxfp8_offered_input_required = bool(required)


def withdraw(linear: Linear) -> None:
    """Drop an offer `apply` did not take."""
    linear._mxfp8_offered_input = None
    linear._mxfp8_offered_input_required = False


def _take(
    linear: Linear, x: torch.Tensor, usable: bool = True
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The offered operands when the offer is for `x` and the method can run them (`usable`), else None; the offer
    is dropped either way. An unusable required offer raises: its producer left `x` unwritten."""
    offered = getattr(linear, "_mxfp8_offered_input", None)
    if offered is None:
        return None
    required = getattr(linear, "_mxfp8_offered_input_required", False)
    withdraw(linear)
    source, act_e4m3, act_sf = offered
    if source is not x or not usable:
        if required:
            raise RuntimeError(
                "an MXFP8 hand-off that left its BF16 rows unwritten was offered, but the projection got another "
                "tensor or cannot run the MXFP8 GEMM"
            )
        return None
    return act_e4m3.reshape(-1, act_e4m3.shape[-1]), act_sf


class HandoffMxfp8LinearMethod(MXFP8LinearMethod):
    """`MXFP8LinearMethod` that runs its GEMM on an offered MXFP8 input (module docstring); every other call is the
    stock apply."""

    def apply(self, module: Linear, input: torch.Tensor, bias: Optional[torch.Tensor]):
        taken = _take(module, input, self.use_cutlass)
        if taken is None:
            return super().apply(module, input, bias)
        act_e4m3, act_sf = taken
        output = None
        autotune_dispatch = self._autotune_dispatch()
        if _GEMM_OVERRIDE is not None and autotune_dispatch:
            output = _GEMM_OVERRIDE(
                act_e4m3,
                act_sf,
                module.weight,
                module.weight_scale,
                module.dtype,
                module.mxfp8_allowed_backends,
            )
        if output is None:
            if autotune_dispatch:
                output = mxfp8_gemm_autotuned(
                    act_e4m3,
                    act_sf,
                    module.weight,
                    module.weight_scale,
                    module.dtype,
                    module.mxfp8_allowed_backends,
                )
            else:
                output = self._gemm_quantized(module, act_e4m3, act_sf)
        if input.dim() > 2:
            output = output.reshape(*input.shape[:-1], output.shape[-1])
        return output if bias is None else output + bias


def install(linear: Optional[Linear]) -> bool:
    """Give `linear` the hand-off method when it runs the stock MXFP8 method; returns whether it carries it."""
    method = getattr(linear, "quant_method", None)
    if type(method) is MXFP8LinearMethod:
        method.__class__ = HandoffMxfp8LinearMethod
    return isinstance(method, HandoffMxfp8LinearMethod)
