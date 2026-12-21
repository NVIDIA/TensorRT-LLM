# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The spec sampler's compute-probs override: softmax with temperature and the top-p renorm as one launch of the
family's `minimax_m31_fused_softmax_topp` (`minimax_m3/ops/m31_fused_softmax_topp.py`).

With this target's sampler overrides installed, `compute_probs_from_logits_op` without top-k runs the softmax
override (`m31_softmax_mc`) and then the top-p renorm override (`m31_topp_det`:
FlashInfer's deterministic renorm, rows with top_p >= 1 keeping every element) wherever the renorm override takes the
call. The fused op computes exactly those probabilities, so `compute_probs` takes the calls the renorm override
would take and that are inside the fused op's contract (one request at draft length 7: the draft's 7 rows and the
verify's 8, fp32, full vocab), and returns None otherwise, keeping the two steps.

`install` sets it as the sampler's compute-probs override (`sampler/ops/flashinfer.set_compute_probs_override`)
once the softmax and top-p renorm overrides are installed; `prebuild` allocates the fused op's workspace before
warmup and any graph capture.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m31_fused_softmax_topp as _fused
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as _sampler_flashinfer

from . import m31_softmax_mc as _softmax_mc
from . import m31_topp_det as _topp_det


def compute_probs(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: Optional[torch.Tensor],
    top_p: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """`compute_probs_from_logits_op(logits, temperatures, top_k, top_p)` with the softmax and top-p renorm overrides
    installed, in one launch; None (the sampler keeps its steps) with top-k, without top-p, where the renorm override
    declines the call, or outside the fused op's contract."""
    if (
        top_k is not None
        or not isinstance(top_p, torch.Tensor)
        or not isinstance(logits, torch.Tensor)
    ):
        return None
    if logits.dim() != 2 or not logits.is_cuda:
        return None
    if not _topp_det.top_p_renorm_det_takes(int(logits.shape[0]), top_p, logits.device):
        return None
    return _fused.fused_softmax_topp(logits, temperatures, top_p)


def install() -> bool:
    """Set `compute_probs` as the sampler's compute-probs override when the softmax and top-p renorm overrides it
    reproduces and the fused op are built; whether it was set. Call after those overrides are installed."""
    if (
        _softmax_mc.softmax_mc_op() is None
        or _topp_det.topp_det_op() is None
        or _fused.fused_softmax_topp_op() is None
    ):
        return False
    _sampler_flashinfer.set_compute_probs_override(compute_probs)
    return True


def prebuild() -> None:
    """The fused op's persistent workspace on this rank's device, outside any CUDA-graph capture."""
    _fused.prebuild()
