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

from typing import Callable, Optional

import torch
import torch.nn as nn

from tensorrt_llm._utils import nvtx_range

from ..attention.backends import AttentionMetadata
from .context_logits import project_context_logits
from .embedding import LMHead
from .linear import Linear
from .logits_cast import widen_logits_to_fp32

# A model's replacement of the logits widening, installed at load time:
# fn(logits) returns exactly ``logits.float()`` (the same values and a
# contiguous layout) or None, and the stock widening then runs. None (the
# default) keeps the stock widening.
_LogitsWidenOverride = Callable[[torch.Tensor], Optional[torch.Tensor]]
_LOGITS_WIDEN_OVERRIDE: Optional[_LogitsWidenOverride] = None


# MV2-EXCEPTION(op): set_logits_widen_override - the M3.1 DEP target installs its logits widening op for the shared
# LogitsProcessor its built-in parent model builds; the processor has no protected widen step to override. None keeps
# the stock copy.
def set_logits_widen_override(fn: Optional[_LogitsWidenOverride]) -> None:
    """Install (or, with None, remove) the logits widen override used by
    ``LogitsProcessor.forward``."""
    global _LOGITS_WIDEN_OVERRIDE
    _LOGITS_WIDEN_OVERRIDE = fn


# A model's replacement of the head GEMM, installed on its own LogitsProcessor
# instances at load time, so it lives and dies with that model:
# fn(processor, hidden_states, lm_head, attn_metadata) returns exactly
# ``lm_head(hidden_states)`` (the same values, dtype and layout) or None, and
# the head then runs. None (the default) keeps the head.
_LmHeadOverride = Callable[
    ["LogitsProcessor", torch.Tensor, Linear, Optional[AttentionMetadata]],
    Optional[torch.Tensor]]


def install_lm_head_override(processor: "LogitsProcessor",
                             fn: Optional[_LmHeadOverride]) -> None:
    """Install (or, with None, remove) the head override of ``processor``."""
    processor.lm_head_override = fn


# A model's choice to keep its lm_head output in the head's own dtype,
# installed on one LogitsProcessor instance at load time (the target's, not a
# drafter's): fn(logits) is True when every consumer of that processor's logits
# reads the dtype with the same values as its exact float32 widening (each
# widens on load), and the logits are then returned unwidened.
_LogitsKeep = Callable[[torch.Tensor], bool]
# Whether the model of the running engine has a logits keep predicate, so
# consumers that only read float32 widen first. Each engine sets it from its own
# model before it runs a forward step or samples (set_logits_keep_installed).
LOGITS_KEEP_INSTALLED = False


def install_logits_keep(processor: "LogitsProcessor",
                        fn: Optional[_LogitsKeep]) -> None:
    """Install (or, with None, remove) the logits keep predicate of ``processor``."""
    processor.logits_keep = fn


def has_logits_keep(model: nn.Module) -> bool:
    """Whether ``model``'s own logits processor has a logits keep predicate."""
    processor = getattr(model, "logits_processor", None)
    return (isinstance(processor, LogitsProcessor)
            and processor.logits_keep is not None)


def set_logits_keep_installed(installed: bool) -> None:
    """Set LOGITS_KEEP_INSTALLED for the engine that runs next."""
    global LOGITS_KEEP_INSTALLED
    LOGITS_KEEP_INSTALLED = installed


def scale_and_soft_cap_logits(logits: torch.Tensor, multiplier: float,
                              soft_cap: Optional[float]) -> torch.Tensor:
    """Return `soft_cap * tanh(logits * multiplier / soft_cap)` in FP32.

    The logit epilogue of models that scale and soft-cap their LM head output,
    shared with the DFlash drafters trained on it. Works in place when `logits`
    is already FP32, so pass a tensor the caller owns; a `soft_cap` of None
    skips the cap.
    """
    logits = logits.float()
    if multiplier != 1.0:
        logits.mul_(multiplier)
    if soft_cap is not None:
        logits.div_(soft_cap).tanh_().mul_(soft_cap)
    return logits


class LogitsProcessor(nn.Module):

    def __init__(self, *, allow_context_logits_plan: bool = True):
        super().__init__()
        self.allow_context_logits_plan = allow_context_logits_plan
        self.logits_keep: Optional[_LogitsKeep] = None
        self.lm_head_override: Optional[_LmHeadOverride] = None

    @nvtx_range("LogitsProcessor")
    def forward(self,
                hidden_states: torch.Tensor,
                lm_head: Linear,
                attn_metadata: AttentionMetadata,
                return_context_logits: bool = False,
                *,
                keep_lm_head_dtype: bool = False) -> torch.Tensor:
        """Logits as fp32, or in the LM head's dtype with ``keep_lm_head_dtype``."""

        if (self.allow_context_logits_plan and return_context_logits
                and isinstance(lm_head, LMHead)
                and lm_head.context_logits_workspace is not None):
            planned_logits = project_context_logits(hidden_states, lm_head)
            if planned_logits is not None:
                return planned_logits

        if not return_context_logits:
            if attn_metadata is not None:
                last_tokens = torch.cumsum(
                    attn_metadata.seq_lens_cuda,
                    dim=0,
                    dtype=torch.long,
                ) - 1
                hidden_states = hidden_states[last_tokens]
            else:
                hidden_states = hidden_states[-1]

        logits = None
        if self.lm_head_override is not None:
            logits = self.lm_head_override(self, hidden_states, lm_head,
                                           attn_metadata)
        if logits is None:
            logits = lm_head(hidden_states)
        if keep_lm_head_dtype:
            return logits
        if self.logits_keep is not None and self.logits_keep(logits):
            return logits
        widened = (None if _LOGITS_WIDEN_OVERRIDE is None else
                   _LOGITS_WIDEN_OVERRIDE(logits))
        if widened is not None:
            return widened
        # Bit-identical to .float(); the vectorized kernel runs at HBM
        # bandwidth when the logits fit it (see logits_cast.py).
        return widen_logits_to_fp32(logits)
