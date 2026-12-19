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
"""Shared routed-expert kernel (K2) and loader helpers for the GLM-5.2 three-kernel MoE block.

This package avoids importing CuTe DSL at module import time so CPU-only test environments and
deployments with the switch off do not pull in ``cutlass.cute``. Import ``.op`` directly when
invoking the routed kernel.
"""

import os
from typing import Optional

import torch

# Opt-in switch for the three-kernel low-latency MoE block (decode steps with at most 8 rows).
# Why it exists: the routed kernel keeps a second device copy of NVFP4 routed expert weights in its
# own layout (~47 GB per GPU on GLM-5.2 TP8) while larger batches use the existing MoE backend.
# Default: off ("0").
# When to enable: set to "1" on low-latency TP8 decode deployments with sufficient GPU memory.
ENV = "TRTLLM_GLM52_THREE_KERNEL"
ROWS = 8
ROUTED_EXTRA = {"act_words": 1, "act_t": 1, "act_hint": 0}

_LOGGED: set[str] = set()


def enabled() -> bool:
    """Return True when the three-kernel MoE switch is enabled in the process environment."""
    return os.environ.get(ENV, "0") == "1"


def routed_extra(rows: int) -> dict:
    """Return the routed-kernel options for a call of ``rows`` rows."""
    return {**ROUTED_EXTRA, "xfer_bulk": 1} if rows <= 4 else dict(ROUTED_EXTRA)


def log_once(key: str, message: str) -> None:
    """Emit one info line per process and ``key``."""
    if key not in _LOGGED:
        _LOGGED.add(key)
        from tensorrt_llm.logger import logger

        logger.info(f"[three-kernel MoE] {message}")


def _backend(experts):
    return getattr(experts, "backend", experts)


def routed_state(experts) -> Optional[dict]:
    """Return the K2 weights attached to ``experts`` or its backend, or None."""
    state = getattr(experts, "_three_kernel", None)
    if state is not None:
        return state
    return getattr(getattr(experts, "backend", None), "_three_kernel", None)


def attach_routed_weights(experts, module_weights: dict, tp_rank: int, tp_size: int) -> None:
    """Prepare and attach this rank's NVFP4 routed-expert weights in K2 layout."""
    backend = _backend(experts)
    if not hasattr(backend, "fc31_alpha"):
        return  # Non-NVFP4 layers (such as the BF16 MTP layer) stay on the default path.
    from . import op as routed_op

    device = backend.fc31_alpha.device
    num = backend.fc31_alpha.numel()

    def chunk_rows(key: str, dim: int, chunks: int):
        return torch.chunk(module_weights[key][:], chunks, dim=dim)

    codes = {"w1": [], "w3": [], "w2": []}
    scales = {"w1": [], "w3": [], "w2": []}
    for e in range(num):
        for w, dim in (("w1", 0), ("w3", 0), ("w2", 1)):
            codes[w].append(
                chunk_rows(f"{e}.{w}.weight", dim, tp_size)[tp_rank].to(device, non_blocking=True)
            )
            scales[w].append(
                chunk_rows(f"{e}.{w}.weight_scale", dim, tp_size)[tp_rank]
                .view(torch.uint8)
                .to(device, non_blocking=True)
            )

    def pair(w: str):
        return torch.stack(codes[w]).contiguous(), torch.stack(scales[w]).contiguous()

    log_once("attach", f"K2 weights of {num} experts attached (rank slice {tp_rank} of {tp_size})")
    experts._three_kernel = dict(
        routed=routed_op.prepare_weights(
            pair("w1"),
            pair("w3"),
            pair("w2"),
            backend.fc31_alpha.data,
            backend.fc31_scale_c.data,
            backend.fc2_alpha.data,
        ),
        global_scale=float(backend.fc31_input_scale.float().item()),
    )


__all__ = [
    "ENV",
    "ROUTED_EXTRA",
    "ROWS",
    "attach_routed_weights",
    "enabled",
    "log_once",
    "routed_extra",
    "routed_state",
]
