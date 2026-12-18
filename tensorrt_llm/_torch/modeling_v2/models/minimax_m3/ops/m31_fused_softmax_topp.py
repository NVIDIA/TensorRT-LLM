# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The spec sampler's softmax with temperature and deterministic top-p renorm in one launch
(`mv2_minimax_m3::minimax_m31_fused_softmax_topp`, csrc/m31/fusedSoftmaxToppSm103.cu).

The op computes, bit for bit, what `minimax_m31_softmax_mc` followed by `minimax_m31_topp_renorm_det_v3`
(FlashInfer's deterministic `top_p_renorm_probs` on rows with top_p < 1; rows with top_p >= 1 keep every element)
computes, in one launch of rows x 16 co-resident CTAs instead of their separate launches. The softmax is FlashInfer's
Path A algorithm, not bit for bit `flashinfer.sampling.softmax`: against it, the result differs in most
elements by at most about 5.4e-6 relative (72 ulp).

Workspace: one zero-initialized byte buffer per device, `MAX_ROWS` rows of
`minimax_m31_fused_softmax_topp_ws_bytes`, kept for the life of the process (CUDA graphs captured with it keep its
address). Every launch leaves it ready for the next, so it is zeroed once, and the allocating stream is synchronized
after the zero-fill so that a first launch on any stream finds it zeroed. `prebuild` allocates it outside any
CUDA-graph capture; a call that finds no workspace allocates one when the device's current stream is not capturing, and
inside a capture returns None rather than allocating from the graph's private pool. Allocation holds a module lock,
so concurrent first calls on one device allocate one workspace and every caller gets it. Calls that share it must be
stream-ordered.
"""

from __future__ import annotations

import threading
from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

# CTAs per row; a launch needs rows x CTAS_PER_ROW co-resident CTAs.
CTAS_PER_ROW = 16

# The rows the workspace holds: one request at draft length 7 (the draft's 7 rows and the verify's 8).
MAX_ROWS = 8

# The kernel's vocab contract (FlashInfer's softmax Path A needs d >= 24576; a CTA's registers hold d <= 262144).
MIN_VOCAB = 24576
MAX_VOCAB = 262144

# The family op when the build carries it, decided once per process.
_STATE: dict = {}
# Per device index: the persistent workspace and the SM count.
_WORKSPACES: dict = {}
_SMS: dict = {}
# Serializes workspace allocation; an entry, once in _WORKSPACES, is never replaced.
_WORKSPACE_LOCK = threading.Lock()


def fused_softmax_topp_op():
    """The family's `minimax_m31_fused_softmax_topp` if this build carries it, else None (also when the build has
    no family library)."""
    if "op" not in _STATE:
        try:
            ops = family_ops()
        except NoTarget:
            ops = None
        op = getattr(ops, "minimax_m31_fused_softmax_topp", None)
        _STATE["op"] = op
        _STATE["ws_bytes"] = (
            int(ops.minimax_m31_fused_softmax_topp_ws_bytes()) if op is not None else 0
        )
    return _STATE["op"]


def _device_index(device: Optional[torch.device]) -> int:
    idx = None if device is None else torch.device(device).index
    return torch.cuda.current_device() if idx is None else idx


def prebuild(device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
    """Allocate (once) the device's zeroed workspace for MAX_ROWS rows; must run outside a CUDA-graph capture.
    Returns it, or None when the op is not built or the device's current stream is capturing."""
    if fused_softmax_topp_op() is None:
        return None
    idx = _device_index(device)
    workspace = _WORKSPACES.get(idx)
    if workspace is not None:
        return workspace
    with _WORKSPACE_LOCK:
        # Another thread may have allocated it while this one waited for the lock.
        workspace = _WORKSPACES.get(idx)
        if workspace is not None:
            return workspace
        with torch.cuda.device(idx):
            if torch.cuda.is_current_stream_capturing():
                return None
            workspace = torch.zeros(
                MAX_ROWS * _STATE["ws_bytes"], dtype=torch.uint8, device=torch.device("cuda", idx)
            )
            # The zero-fill runs on this stream; the first launch may run on another.
            torch.cuda.current_stream(idx).synchronize()
        _WORKSPACES[idx] = workspace
    return workspace


def _sm_count(idx: int) -> int:
    if idx not in _SMS:
        _SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _SMS[idx]


def takes(logits: torch.Tensor, temperatures: torch.Tensor, top_p: torch.Tensor) -> bool:
    """Whether `fused_softmax_topp` takes these operands: fp32 logits [rows, d] (contiguous, 16-byte aligned,
    1 <= rows <= MAX_ROWS, rows x CTAS_PER_ROW <= SMs, d % 4 == 0, MIN_VOCAB <= d <= MAX_VOCAB), contiguous fp32 [rows]
    temperatures and top_p on logits' device, and the op built."""
    if (
        not isinstance(logits, torch.Tensor)
        or not isinstance(temperatures, torch.Tensor)
        or not isinstance(top_p, torch.Tensor)
        or not logits.is_cuda
        or logits.dtype != torch.float32
        or logits.dim() != 2
        or not logits.is_contiguous()
        or logits.data_ptr() % 16 != 0
    ):
        return False
    rows, d = logits.shape
    if (
        not 1 <= rows <= MAX_ROWS
        or d % 4 != 0
        or not MIN_VOCAB <= d <= MAX_VOCAB
        or rows * CTAS_PER_ROW > _sm_count(_device_index(logits.device))
    ):
        return False
    for t in (temperatures, top_p):
        if (
            t.dtype != torch.float32
            or t.dim() != 1
            or t.shape[0] != rows
            or not t.is_contiguous()
            or t.device != logits.device
        ):
            return False
    return fused_softmax_topp_op() is not None


def fused_softmax_topp(
    logits: torch.Tensor, temperatures: torch.Tensor, top_p: torch.Tensor
) -> Optional[torch.Tensor]:
    """The probs of fp32 logits [rows, d] at per-row temperatures and top_p (see the module docstring), or None when
    `takes` declines the operands or no workspace can be had (first use inside a capture)."""
    if not takes(logits, temperatures, top_p):
        return None
    workspace = prebuild(logits.device)
    if workspace is None:
        return None
    out = torch.empty_like(logits)
    fused_softmax_topp_op()(logits, temperatures, top_p, out, workspace)
    return out
