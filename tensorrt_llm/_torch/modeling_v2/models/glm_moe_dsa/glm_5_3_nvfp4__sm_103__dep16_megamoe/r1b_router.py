# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""R1b: the GLM-5.3 router GEMM at 17-96 rows on ``kernels/router_logits_mma.py`` (mma.sync BF16, FP32 accumulate,
weight TMA before the PDL wait) in place of ``dsv3_router_gemm_op``'s cuBLAS fallback (split-K GEMM + reduce).

Not bitwise to cuBLAS (another summation order at the same precision); deterministic. Engaged inside CUDA graph
capture only (eager calls keep the op: a Python CuTe launch costs more host time than the op's). The first eager call
of each row count runs both and logs R1b's max |difference| / max |logit| against the op (warning level), so the logs
show where it engaged and how close it is.
"""

import types

import torch

from tensorrt_llm._torch.models.modeling_deepseekv3 import DeepseekV3Gate
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from .kernels import router_logits_mma as r1b

_checked = {}
_logged = False


def _pdl() -> bool:
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    return bool(get_env_enable_pdl())


def _forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not r1b.can_run(hidden_states, self.weight):
        return DeepseekV3Gate.forward(self, hidden_states)
    rows = hidden_states.shape[0]
    capturing = torch.cuda.is_current_stream_capturing()
    if rows not in _checked:
        if capturing:
            return DeepseekV3Gate.forward(self, hidden_states)
        ref = DeepseekV3Gate.forward(self, hidden_states)
        got = r1b.router_logits(hidden_states, self.weight, use_pdl=_pdl())
        den = ref.abs().max().clamp_min(1e-30)
        err = ((got - ref).abs().max() / den).item()
        _checked[rows] = err < 1e-3
        logger.warning(
            f"R1b router logits for {rows} rows: max |R1b - op| / max |op| = {err:.2e}, "
            f"{'engaged' if _checked[rows] else 'NOT engaged (kept the op)'}"
        )
        return ref
    if not _checked[rows] or not capturing:
        return DeepseekV3Gate.forward(self, hidden_states)
    return r1b.router_logits(hidden_states, self.weight, use_pdl=_pdl())


def enable_router_r1b(model) -> int:
    """Route every plain ``DeepseekV3Gate`` of ``model`` through R1b at 17-96 rows; returns how many gates."""
    global _logged
    if get_sm_version() != 103:
        return 0
    count = 0
    for module in model.modules():
        if (
            type(module) is DeepseekV3Gate
            and module._locality_domain_weight_shards is None
            and not module.use_cute_dsl_bf16_gemm
            and tuple(module.weight.shape) == (r1b.NUM_EXPERTS, r1b.HIDDEN_SIZE)
        ):
            module.forward = types.MethodType(_forward, module)
            count += 1
    if count:
        r1b.precompile(_pdl())
        if not _logged:
            _logged = True
            logger.warning(
                f"R1b: router GEMM at {r1b.MIN_M}-{r1b.MAX_M} rows on the mma.sync kernel ({count} gates)"
            )
    return count
