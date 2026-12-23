# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sparse layers' generation attention of the MiniMax-M3.1-Flash sm_103 DEP ModelCore.

A decode step of a sparse layer runs, each kernel a programmatic dependent of the one before:

1. the five-way QKV + index projection (the built-in layer's) and the decode producer (`producer`): q / index-q as
   FP8, the step's K / V and index-K into the NVFP4 KV and index-K pages;
2. the Q8KV4 index score over the NVFP4 index-K pages and the top-16 select written token-major (`indexer`,
   `select`, on the shared plan `cost_plan` refreshes once per forward);
3. the Q8KV4 sparse decode attention (`q8kv4_decode`), its MXFP8 output handed to the o_proj.

`backend` carries these on the family's MSA backend, step metadata and KV cache manager. The kernels come from MSA v1
(`msa_v1_q8kv4`, fetched from MiniMax-AI/MSA), built with this ModelCore's options.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.step_hooks import msa_kv_update

from ..layers.kernels import solopt_mxfp8_pins as _pins
from . import producer as _producer
from . import q8kv4_decode as _q8kv4_decode
from .backend import runtime_hooks_fields

if TYPE_CHECKING:
    from ..deployment import DepPlan

__all__ = [
    "finalize",
    "install",
    "msa_kv_update",
    "prepare",
    "process_state",
    "runtime_hooks_fields",
]


def prepare(plan: "DepPlan") -> None:
    """Fix the Q8KV4 decode plan's options for this deployment (the low-row KV split folded into the kernel at 32
    ranks), before any plan is built."""
    _q8kv4_decode.configure(plan.world_size)


def process_state():
    """The process-wide values `prepare` and `install` set: the Q8KV4 decode options and the weight-first GEMM
    epilogue the producer's fold gives the MXFP8 pins."""
    return ((_q8kv4_decode, "_configured"), (_pins, "_WF_EPILOGUE"))


def install(model: torch.nn.Module, plan: "DepPlan") -> Dict[str, int]:
    """Set the producer and the family-derived MSA backend on every sparse layer."""
    del plan
    layers, rebuilt = _producer.install(model.model.layers)
    return {"sparse layers": layers, "MSA backends": rebuilt}


def finalize(model: torch.nn.Module, plan: "DepPlan") -> Dict[str, int]:
    """Once the o_projs carry their quant methods: the o_proj MXFP8 hand-off on every sparse layer. Then load the
    producer's kernels on the model's device, outside any graph capture."""
    del plan
    counts = {"o_proj MXFP8 hand-offs": _producer.install_handoffs(model.model.layers)}
    device = next(model.parameters()).device
    counts["producer kernels loaded"] = int(device.type == "cuda")
    if counts["producer kernels loaded"]:
        with torch.cuda.device(device):
            _producer.warm(device)
    return counts
