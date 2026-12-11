# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MXFP8 linears of the sm_103 DEP target: an upstream MXFP8 hand-off and the fixed decode GEMM tactics.

``HandoffMxfp8LinearMethod`` is ``MXFP8LinearMethod`` with two changes:

* A producer that already wrote the MXFP8 form of a linear's input (E4M3 rows and the 128x4-swizzled UE8M0 scales of
  ``trtllm::mxfp8_quantize(x, True)``, bit for bit) hands it over with ``offer``; the next ``apply`` on that very
  tensor skips its own quantize. Any other input drops the offer and quantizes.
* In the decode graphs (and their warmup passes) the GEMM runs the fixed CuTe DSL tactic of ``gemm_pins`` before the
  AutoTuner's per-bucket choice; the tactics write the same bits, so only the time changes. A tuning pass keeps the
  stock dispatch, so the tuned cache stays complete for the shapes the table does not hold.

Everything else is the stock method; the eager GEMM half below is ``MXFP8LinearMethod.apply``'s.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch

from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
    mxfp8_gemm_autotuned,
    mxfp8_quantize_autotuned,
    mxfp8_quantize_gemm_autotuned,
)
from tensorrt_llm._torch.modules import linear as _linear
from tensorrt_llm._torch.modules.linear import Linear, MXFP8LinearMethod
from tensorrt_llm._torch.utils import is_torch_compiling

from . import gemm_pins

_OFFER = "_dep_mxfp8_offer"


def offer(
    module: Linear, input: torch.Tensor, act_e4m3: torch.Tensor, act_sf: torch.Tensor
) -> None:
    """Hand the next ``apply`` of ``module`` on ``input`` its MXFP8 form (``act_e4m3``, ``act_sf``)."""
    module.__dict__[_OFFER] = (input, act_e4m3, act_sf)


def withdraw(module: Linear) -> None:
    """Drop an offer no ``apply`` took."""
    module.__dict__.pop(_OFFER, None)


def take(module: Linear, input: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The offered MXFP8 form of ``input`` when it is the offered tensor, else None; drops the offer either way."""
    offered = module.__dict__.pop(_OFFER, None)
    if offered is None or offered[0] is not input:
        return None
    _, act_e4m3, act_sf = offered
    return act_e4m3.reshape(-1, act_e4m3.shape[-1]), act_sf


class HandoffMxfp8LinearMethod(MXFP8LinearMethod):
    """``MXFP8LinearMethod`` with the upstream hand-off and the fixed decode GEMM tactics (module docstring)."""

    def apply(self, module: Linear, input: torch.Tensor, bias: Optional[torch.Tensor]):
        offered = take(module, input)
        if not self.use_cutlass:
            return super().apply(module, input, bias)
        decode_graph = self.uses_mxfp8_backend_autotune
        if offered is None and not decode_graph:
            return super().apply(module, input, bias)
        original_shape = input.shape
        x = input.reshape(-1, input.shape[-1]) if input.dim() > 2 else input
        x = x.contiguous()
        if decode_graph:
            tune = _linear._FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get()
            if tune:
                output = mxfp8_quantize_gemm_autotuned(
                    x,
                    module.weight,
                    module.weight_scale,
                    module.dtype,
                    module.mxfp8_allowed_backends,
                    quantized=offered,
                )
            else:
                act_e4m3, act_sf = offered if offered is not None else mxfp8_quantize_autotuned(x)
                output = gemm_pins.run(
                    act_e4m3, act_sf, module.weight, module.weight_scale, module.dtype
                )
                if output is None:
                    output = mxfp8_gemm_autotuned(
                        act_e4m3,
                        act_sf,
                        module.weight,
                        module.weight_scale,
                        module.dtype,
                        module.mxfp8_allowed_backends,
                    )
        else:
            output = self._eager_gemm(module, *offered)
        if bias is not None:
            output = output + bias
        if len(original_shape) > 2:
            output = output.reshape(*original_shape[:-1], output.shape[-1])
        return output

    def _eager_gemm(
        self, module: Linear, act_e4m3: torch.Tensor, act_sf: torch.Tensor
    ) -> torch.Tensor:
        """The GEMM of ``MXFP8LinearMethod.apply``'s eager branch on an already quantized activation."""
        use_flashinfer = self.backend == "flashinfer" or (
            self.backend == "auto"
            and not is_torch_compiling()
            and (
                _linear._FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get()
                or (
                    self._flashinfer_autotuned
                    and _linear._FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get()
                )
            )
        )
        if use_flashinfer:
            flashinfer_mxfp8 = self._flashinfer_mxfp8
            assert flashinfer_mxfp8 is not None
            return flashinfer_mxfp8(
                act_e4m3, act_sf, module.weight, module.weight_scale, module.dtype
            )
        output = _linear._mxfp8_prefill_gemm_sm107(
            module, act_e4m3, act_sf, module.weight, module.weight_scale
        )
        if output is None:
            gemm = (
                torch.ops.trtllm.mxfp8_mxfp8_gemm_autotuned
                if self.needs_native_autotune
                else torch.ops.trtllm.mxfp8_mxfp8_gemm
            )
            output = gemm(
                act_e4m3,
                act_sf,
                module.weight,
                module.weight_scale,
                module._mxfp8_alpha,
                module.dtype,
            )
        return output


def is_handoff(module: Optional[torch.nn.Module]) -> bool:
    """Whether ``module`` is a linear running ``HandoffMxfp8LinearMethod``."""
    return isinstance(getattr(module, "quant_method", None), HandoffMxfp8LinearMethod)


def install(modules: Iterable[torch.nn.Module]) -> int:
    """Swap every stock ``MXFP8LinearMethod`` linear among ``modules`` (and their submodules) to
    ``HandoffMxfp8LinearMethod``; returns how many run it, including any an earlier call swapped."""
    count = 0
    seen = set()
    for root in modules:
        if root is None:
            continue
        for module in root.modules():
            if id(module) in seen or not isinstance(module, Linear):
                continue
            seen.add(id(module))
            method = getattr(module, "quant_method", None)
            if type(method) is MXFP8LinearMethod:
                method.__class__ = HandoffMxfp8LinearMethod
            if type(method) is HandoffMxfp8LinearMethod:
                count += 1
    return count
