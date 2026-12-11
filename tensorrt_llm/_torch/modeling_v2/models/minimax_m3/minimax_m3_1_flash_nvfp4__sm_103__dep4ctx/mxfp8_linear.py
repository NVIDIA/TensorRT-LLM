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
"""The dep4ctx target's MXFP8 linear method: the MXFP8 dense projections of the sm_103 context worker.

Every MXFP8 `Linear` of the target (QKV + index projection, o_proj, dense MLPs, shared experts) runs
:class:`Dep4ctxMXFP8LinearMethod` (`install`). It is main's `MXFP8LinearMethod` with these changes, each bitwise
the stock operands and outputs:

* Offered input: a producer that already wrote `mxfp8_quantize(x, True)` for the next call (the fused
  add + RMSNorm + MXFP8 boundary, the MSA combine's MXFP8 copy) offers the pair (`offer_quantized_input`); the next
  `apply` on that module with that very tensor skips its own quantize. Any other call quantizes as stock.
* Large eager activations (at least `FI_QUANT_MIN_ROWS` rows) quantize through FlashInfer's CUDA MXFP8 quantizer,
  which writes the same E4M3 data and swizzled UE8M0 scales as `trtllm::mxfp8_quantize`.
* Eager GEMMs of at least `CUBLASLT_MIN_ROWS` rows run on cuBLASLt's block-scaled MXFP8 kernel
  (`torch._scaled_mm` on the same operands; FP32 accumulation, no split-K, the native op's bits). The first
  eligible call probes it once; a build without it keeps the native GEMM for the process.
* The native MXFP8 autotuner also profiles and registers the row counts the prefill piecewise CUDA graphs replay
  (`tune_small_m`): below the large-M bands the native serving cache is keyed by exact M.

Under torch.compile and CUDA graph capture the method is the stock one: these items are eager only.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import torch
from torch import nn

from tensorrt_llm._torch.modules import linear as _linear
from tensorrt_llm._torch.modules.linear import Linear, MXFP8LinearMethod
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

__all__ = [
    "CUBLASLT_MIN_ROWS",
    "FI_QUANT_MIN_ROWS",
    "SMALL_M_ROWS",
    "Dep4ctxMXFP8LinearMethod",
    "install",
    "mxfp8_quantize",
    "tune_small_m",
]

# Eager MXFP8 GEMMs from this many rows run on cuBLASLt.
CUBLASLT_MIN_ROWS = 1024
# Eager activations from this many rows quantize through FlashInfer's CUDA MXFP8 quantizer.
FI_QUANT_MIN_ROWS = 8192
# The prefill piecewise CUDA graph sizes whose exact-M native tactics the autotuner registers.
SMALL_M_ROWS: Tuple[int, ...] = (256, 512, 1024, 2048)

# None: not probed yet; True / False: cuBLASLt MXFP8 is / is not usable in this process.
_CUBLASLT_STATE: Dict[str, Optional[bool]] = {"ok": None}
_FI_QUANT_STATE = {"logged": False, "broken": False}


def _eager() -> bool:
    return not is_torch_compiling() and not torch.cuda.is_current_stream_capturing()


def mxfp8_quantize(input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """`torch.ops.trtllm.mxfp8_quantize(input, True)`; large eager bf16 rows go through FlashInfer's CUDA quantizer
    (the same bytes). A FlashInfer failure keeps the trtllm op for the rest of the process."""
    if (
        not _FI_QUANT_STATE["broken"]
        and input.dim() == 2
        and input.dtype == torch.bfloat16
        and input.shape[0] >= FI_QUANT_MIN_ROWS
        and input.shape[1] % 32 == 0
        and input.is_contiguous()
        and _eager()
    ):
        try:
            from flashinfer import mxfp8_quantize as fi_mxfp8_quantize

            q, sf = fi_mxfp8_quantize(input, True, backend="cuda")
        except (ImportError, RuntimeError, TypeError, ValueError) as error:
            _FI_QUANT_STATE["broken"] = True
            logger.warning(
                f"[M3.1 dep4ctx] FlashInfer MXFP8 quantize failed ({error!r}); trtllm::mxfp8_quantize serves "
                "every activation"
            )
        else:
            if not _FI_QUANT_STATE["logged"]:
                _FI_QUANT_STATE["logged"] = True
                logger.info(
                    f"[M3.1 dep4ctx] FlashInfer CUDA MXFP8 quantize taken (rows {input.shape[0]}, "
                    f"k {input.shape[1]}, min rows {FI_QUANT_MIN_ROWS})"
                )
            return q.view(torch.float8_e4m3fn), sf.view(torch.uint8).reshape(-1)
    return torch.ops.trtllm.mxfp8_quantize(input, True)


def _cublaslt_gemm(
    act_e4m3: torch.Tensor,
    act_sf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """cuBLASLt MXFP8 GEMM through `torch._scaled_mm` (swizzled UE8M0 scales), or None for the native op."""
    ok = _CUBLASLT_STATE["ok"]
    if ok is False:
        return None
    e8m0 = torch.float8_e8m0fnu
    if ok is None:
        # The first eligible call (the startup warmup, outside any capture) probes once.
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            out = torch._scaled_mm(
                act_e4m3,
                weight.t(),
                act_sf.view(e8m0),
                weight_scale.view(e8m0),
                out_dtype=out_dtype,
            )
        except (RuntimeError, AttributeError, TypeError) as error:
            _CUBLASLT_STATE["ok"] = False
            logger.warning(
                f"[M3.1 dep4ctx] cuBLASLt MXFP8 GEMM unavailable ({error}); the native MXFP8 GEMM serves every row "
                "count"
            )
            return None
        _CUBLASLT_STATE["ok"] = True
        logger.info(
            f"[M3.1 dep4ctx] eager MXFP8 GEMMs of at least {CUBLASLT_MIN_ROWS} rows run on cuBLASLt (first M="
            f"{act_e4m3.shape[0]} N={weight.shape[0]} K={weight.shape[1]})"
        )
        return out
    return torch._scaled_mm(
        act_e4m3, weight.t(), act_sf.view(e8m0), weight_scale.view(e8m0), out_dtype=out_dtype
    )


class Dep4ctxMXFP8LinearMethod(MXFP8LinearMethod):
    """Main's MXFP8 linear method with the target's offered input, FlashInfer quantize and cuBLASLt prefill GEMM."""

    @staticmethod
    def offer_quantized_input(
        module: Linear, input: torch.Tensor, act_e4m3: torch.Tensor, act_sf: torch.Tensor
    ) -> None:
        """Hand the next `apply` on `input` its MXFP8 quantization from upstream.

        `(act_e4m3, act_sf)` must be exactly `trtllm::mxfp8_quantize(input, True)` (E4M3 data and swizzled
        UE8M0 scales). `apply` uses it only when called with this very tensor; a view or copy made in between
        quantizes again.
        """
        module._mxfp8_offered_input = (input, act_e4m3, act_sf)

    @staticmethod
    def withdraw_quantized_input(module: Linear) -> None:
        """Drop an offer that `apply` did not consume."""
        module._mxfp8_offered_input = None

    @staticmethod
    def _take_offered_input(
        module: Linear, input: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        offered = getattr(module, "_mxfp8_offered_input", None)
        if offered is None:
            return None
        module._mxfp8_offered_input = None
        source, act_e4m3, act_sf = offered
        if source is not input:
            logger.warning_once(
                "[M3.1 dep4ctx] an MXFP8 input was offered but apply() got another tensor; it quantizes itself",
                key="dep4ctx_mxfp8_offer_mismatch",
            )
            return None
        return act_e4m3.reshape(-1, act_e4m3.shape[-1]), act_sf

    def apply(self, module: Linear, input: torch.Tensor, bias: Optional[torch.Tensor]):
        offered = self._take_offered_input(module, input)
        if not self.use_cutlass or self.uses_mxfp8_backend_autotune:
            # The reference path and the warmup / decode-graph backend autotune keep main's dispatch.
            return super().apply(module, input, bias)
        original_shape = input.shape
        if input.dim() > 2:
            input = input.reshape(-1, input.shape[-1])
        input = input.contiguous()
        act_e4m3, act_sf = offered if offered is not None else mxfp8_quantize(input)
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
            output = self._flashinfer_mxfp8(
                act_e4m3, act_sf, module.weight, module.weight_scale, module.dtype
            )
        else:
            output = None
            if (
                not self.needs_native_autotune
                and not is_torch_compiling()
                and act_e4m3.shape[0] >= CUBLASLT_MIN_ROWS
                and module.dtype in (torch.bfloat16, torch.float16)
            ):
                output = _cublaslt_gemm(
                    act_e4m3, act_sf, module.weight, module.weight_scale, module.dtype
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
        if bias is not None:
            output = output + bias
        if len(original_shape) > 2:
            output = output.reshape(*original_shape[:-1], output.shape[-1])
        return output


def install(model: nn.Module) -> int:
    """Switch every module whose quant method is main's `MXFP8LinearMethod` (exactly that class) to
    :class:`Dep4ctxMXFP8LinearMethod`, keeping the method's state; returns how many. Call it once the model is built,
    before its first forward (the engine's warmup finds the target methods through `isinstance`)."""
    count = 0
    for module in model.modules():
        method = getattr(module, "quant_method", None)
        if type(method) is MXFP8LinearMethod:
            method.__class__ = Dep4ctxMXFP8LinearMethod
            count += 1
    return count


def small_m_rows(max_num_tokens: int, rows: Iterable[int] = SMALL_M_ROWS) -> Tuple[int, ...]:
    """The small-M rows the native autotuner profiles for a worker of `max_num_tokens`."""
    return tuple(int(r) for r in rows if 0 < int(r) <= int(max_num_tokens))


def tune_small_m(max_num_tokens: int) -> Tuple[int, ...]:
    """Have the native MXFP8 autotuner profile and register the prefill graph row counts (`SMALL_M_ROWS` up to
    `max_num_tokens`) in every tuning pass from here on; returns them. Process-wide; call before the warmup."""
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import MXFP8GemmRunner

    rows = small_m_rows(max_num_tokens)
    MXFP8GemmRunner.tune_exact_rows(rows)
    logger.info_once(
        f"[M3.1 dep4ctx] the native MXFP8 autotuner also tunes M={list(rows)}",
        key="dep4ctx_mxfp8_small_m",
    )
    return rows
