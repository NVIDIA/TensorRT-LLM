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
"""MiniMax's route and NVFP4 producer for a symmetric MegaMoE launch bucket."""

from __future__ import annotations

import functools
import os
from typing import Any, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import MegaMoeBuffers
from tensorrt_llm.logger import logger

from ....native import family_ops

#: Padded (row, top-k) cells above which the route-quant launch leaves the padded tail to two fills: the launch
#: resets the tail from a single CTA, which at prefill rows outlasts the routing and quantizing CTAs.
ROUTEQ_SPLIT_TAIL_MIN_CELLS = 4096
#: Rows from which the route-quant seat is the routing launch plus FlashInfer's NVFP4 quantizer writing the stage; the
#: single fused launch is faster below it.
ROUTEQ_PORT_MIN_ROWS = 2048


def _flashinfer_nvfp4_quantizer(device: torch.device) -> Any:
    """FlashInfer's NVFP4 quantizer module for the device, which writes into caller-owned outputs, or None.

    None also while a FlashInfer NVFP4 environment knob is set: those change the quantized bits.
    """
    try:
        from flashinfer.quantization import fp4_quantization
    except ImportError:
        return None
    if any(os.environ.get(name) for name in getattr(fp4_quantization, "NVFP4_QUANT_ENV_VARS", ())):
        return None
    major, minor = torch.cuda.get_device_capability(device)
    return _load_flashinfer_nvfp4_quantizer(f"{major}{minor}")


@functools.cache
def _flashinfer_fp4_quantize_tail_args() -> Tuple:
    """The quantizer's trailing arguments after ``enable_pdl``: FlashInfer releases with the NVFP4 4over6 recipe take
    its code, here the environment's (plain NVFP4: the quantizer is not used while a FlashInfer NVFP4 knob is set)."""
    from flashinfer.quantization import fp4_quantization

    code = getattr(fp4_quantization, "NVFP4_4OVER6_CODE_FROM_ENV", None)
    return () if code is None else (code,)


@functools.cache
def _load_flashinfer_nvfp4_quantizer(arch: str) -> Any:
    from flashinfer.quantization import fp4_quantization

    gen = getattr(fp4_quantization, f"gen_fp4_quantization_sm{arch}_module", None)
    if gen is None:
        return None
    try:
        return gen().build_and_load()
    except (ImportError, RuntimeError, OSError) as e:
        logger.warning(
            f"MegaMoECuteDslLocal: FlashInfer's SM{arch} NVFP4 quantizer did not load ({e})."
        )
        return None


class RouteQuant(OpWrapper):
    """Write the live activations and all routes, including the masked bucket tail."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(why="partial decode bucket with a dummy request", spec=dict(rows=23, capacity=32)),
        Cell(why="split tail clearing", spec=dict(rows=37, capacity=2048)),
        Cell(why="prefill quantizer", spec=dict(rows=2048, capacity=2048)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: torch.Tensor,
        factor: float,
        bufs: MegaMoeBuffers,
        mask: torch.Tensor | None,
        split_tail: bool,
        quantizer: Any,
        tail_args: tuple,
        enable_pdl: bool,
    ) -> None:
        rows, top_k = x.shape[0], bufs.topk_idx_local.shape[1]
        ids, scores = bufs.topk_idx_local, bufs.topk_weights
        kwargs = {} if mask is None else {"pad_mask": mask}
        if (
            quantizer is not None
            and rows >= ROUTEQ_PORT_MIN_ROWS
            and (rows + 15) // 16 * 16 <= ids.shape[0]
        ):
            family_ops().noaux_tc_route_stage_out(
                logits, bias, top_k, factor, ids, scores, **kwargs
            )
            quantizer.fp4_quantize(
                x,
                scale,
                bufs.activation[:rows],
                bufs.activation_sf[:rows],
                16,
                False,
                False,
                False,
                False,
                enable_pdl,
                *tail_args,
            )
            return
        split = split_tail and (ids.shape[0] - rows) * top_k > ROUTEQ_SPLIT_TAIL_MIN_CELLS
        end = rows if split else ids.shape[0]
        family_ops().noaux_tc_fp4_quantize_stage_out(
            logits,
            bias,
            x,
            scale,
            top_k,
            factor,
            rows,
            ids[:end],
            scores[:end],
            bufs.activation,
            bufs.activation_sf,
            ids[:0],
            scores[:0],
            bufs.activation[:0],
            bufs.activation_sf[:0],
            **kwargs,
        )
        if split:
            ids[rows:].fill_(-1)
            scores[rows:].zero_()

    def is_valid(
        self,
        x: torch.Tensor,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: torch.Tensor,
        factor: float,
        bufs: MegaMoeBuffers,
        mask: torch.Tensor | None,
        split_tail: bool,
        quantizer: Any,
        tail_args: tuple,
        enable_pdl: bool,
    ) -> None:
        rows, hidden = x.shape
        cap, top_k = bufs.topk_idx_local.shape
        assert x.dtype == torch.bfloat16 and 0 < rows <= cap and hidden % 64 == 0
        assert logits.shape == (rows, bias.numel()) and 0 < top_k <= bias.numel() <= 256
        assert logits.dtype == bias.dtype == scale.dtype == bufs.topk_weights.dtype == torch.float32
        assert scale.numel() == 1 and bufs.topk_idx_local.dtype == torch.int32
        assert bufs.topk_weights.shape == (cap, top_k)
        assert bufs.activation.shape == (cap, hidden // 2) and bufs.activation_sf.shape == (
            cap,
            hidden // 16,
        )
        assert bufs.activation.dtype == bufs.activation_sf.dtype == torch.uint8
        for t in (
            x,
            logits,
            bias,
            scale,
            bufs.activation,
            bufs.activation_sf,
            bufs.topk_idx_local,
            bufs.topk_weights,
        ):
            assert t.device == x.device and t.is_contiguous()
        if mask is not None:
            assert mask.shape == (rows,) and mask.dtype == torch.uint8
            assert mask.device == x.device and mask.is_contiguous()

    def reference(
        self,
        x: torch.Tensor,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: torch.Tensor,
        factor: float,
        bufs: MegaMoeBuffers,
        mask: torch.Tensor | None,
        split_tail: bool,
        quantizer: Any,
        tail_args: tuple,
        enable_pdl: bool,
    ) -> None:
        n, k = x.shape[0], bufs.topk_idx_local.shape[1]
        values, indices = noaux_tc_op.reference(logits, bias, 1, 1, k, factor)
        packed, sf = fp4_quantize.reference(x, scale, 16, False, False)
        if mask is not None:
            indices.masked_fill_(mask.bool()[:, None], -1)
            values.masked_fill_(mask.bool()[:, None], 0)
        bufs.topk_idx_local.fill_(-1)[:n].copy_(indices)
        bufs.topk_weights.zero_()[:n].copy_(values)
        bufs.activation[:n].copy_(packed.view(torch.uint8))
        bufs.activation_sf[:n].copy_(sf.view(torch.uint8).view(n, -1))


route_quant = RouteQuant()
