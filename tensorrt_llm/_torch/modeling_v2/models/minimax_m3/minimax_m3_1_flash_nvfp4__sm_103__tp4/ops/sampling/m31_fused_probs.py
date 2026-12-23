# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The spec sampler's compute-probs override: softmax with temperature and the top-p renorm as one launch of the
family's `minimax_m31_fused_softmax_topp` (`minimax_m3/ops/m31_fused_softmax_topp.py`).

With this target's sampler overrides installed, `compute_probs_from_logits_op` without top-k runs the softmax override
(`m31_softmax_mc`, FlashInfer's softmax algorithm, not bit for bit) and then the top-p renorm override (`m31_topp_det`:
FlashInfer's deterministic renorm, with rows at top_p >= 1 keeping every element up to `KEEP_ALL_MAX_ROWS` rows). The
fused op computes exactly those probabilities for calls of at most `KEEP_ALL_MAX_ROWS` rows (one request at draft length
7: the draft's 7 rows and the verify's 8), so `compute_probs` takes those calls the renorm override takes and that are
inside the fused op's contract, and returns None otherwise, keeping the two steps (two requests: 14 / 16 rows, where
every row is renormed).

`install` sets it as the sampler's compute-probs override (`sampler/ops/flashinfer.set_compute_probs_override`)
once the softmax and top-p renorm overrides are installed; `prebuild` allocates the fused op's workspace before
warmup and any graph capture.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m31_fused_softmax_topp as _fused
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as _sampler_flashinfer

from . import m31_topp_det as _topp_det


def compute_probs(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: Optional[torch.Tensor],
    top_p: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """`compute_probs_from_logits_op(logits, temperatures, top_k, top_p)` with the softmax and top-p renorm overrides
    installed, in one launch; None (the sampler keeps its steps) with top-k, without top-p, above
    `KEEP_ALL_MAX_ROWS` rows, without the renorm override's workspace, or outside the fused op's contract."""
    if (
        top_k is not None
        or not isinstance(top_p, torch.Tensor)
        or not isinstance(logits, torch.Tensor)
        or logits.dim() != 2
        or not logits.is_cuda
        or not 1 <= logits.shape[0] <= _topp_det.KEEP_ALL_MAX_ROWS
        or _topp_det.prebuild(logits.device) is None
    ):
        return None
    return _fused.fused_softmax_topp(logits, temperatures, top_p)


def install() -> None:
    """Set `compute_probs` as the sampler's compute-probs override. Call after the softmax and top-p renorm overrides
    it reproduces are installed."""
    _sampler_flashinfer.set_compute_probs_override(compute_probs)


def prebuild() -> None:
    """The fused op's persistent workspace on this rank's device, outside any CUDA-graph capture."""
    _fused.prebuild()
