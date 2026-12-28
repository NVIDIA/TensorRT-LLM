# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The spec sampler's top-p renorm as one persistent C++ launch, exact vs FlashInfer's deterministic
`top_p_renorm_probs` (`minimax_m31_topp_renorm_det`, kernels/minimaxM31/toppRenormDetSm103.cu).

`minimax_m31_topp_renorm_det_v3` (kernels/minimaxM31/toppRenormDetV3Sm103.cu) is the same renorm, bitwise the same
output, with a redundant per-CTA selection, candidate-list radix passes and a programmatic dependent launch; it is
used when the build carries it.

The target installs `top_p_renorm_det` as the sampler's top-p renorm override
(`sampler/ops/flashinfer.set_top_p_renorm_override`); it returns None, and the sampler keeps the stock FlashInfer
call, whenever the op is not built or the input is outside the kernel's contract.

Workspace: one zero-initialized byte buffer per device, `MAX_ROWS` rows of `minimax_m31_topp_renorm_det_ws_bytes`,
kept for the life of the process (CUDA graphs captured with it keep its address). The kernel leaves it ready for the
next launch, so it is zeroed once. `prebuild` allocates it outside any CUDA-graph capture (the target calls it from
`cache_derived_state`, before the executor's warmup and captures); a call that finds no workspace allocates one when
the stream is not capturing, and inside a capture returns None (stock FlashInfer for that call) rather than allocating
from the graph's private pool.
"""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401: registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm.logger import logger

# The largest CTA count per row (the persistent grid is rows x ctas_per_row 1024-thread CTAs, all co-resident).
MAX_CTAS_PER_ROW = 16

# The rows the workspace holds and the override takes: one request at draft length 7 (the draft's 7 rows and the
# verify's 8). Larger calls keep the stock kernel.
MAX_ROWS = 8

# The family op when the build carries it, decided once per process.
_STATE: dict = {}
# Per device index: the persistent workspace and the SM count.
_WORKSPACES: dict = {}
_SMS: dict = {}


def topp_det_op():
    """The renorm op this process uses, decided once: `minimax_m31_topp_renorm_det_v3` when it is built, else
    `minimax_m31_topp_renorm_det` when built, else None."""
    if "op" not in _STATE:
        ops = family_ops()
        op, ws, v3 = None, 0, False
        op = getattr(ops, "minimax_m31_topp_renorm_det_v3", None)
        if op is not None:
            v3 = True
            ws = int(ops.minimax_m31_topp_renorm_det_v3_ws_bytes())
        else:
            op = getattr(ops, "minimax_m31_topp_renorm_det", None)
            ws = int(ops.minimax_m31_topp_renorm_det_ws_bytes()) if op is not None else 0
        _STATE["op"], _STATE["ws_bytes"], _STATE["v3"] = op, ws, v3
        if v3:
            logger.info("[M3.1] top-p renorm: candidate-list fused passes (cap 4096)")
    return _STATE["op"]


def is_v3() -> bool:
    """Whether the engaged op is `minimax_m31_topp_renorm_det_v3`."""
    topp_det_op()
    return _STATE["v3"]


def ws_bytes_per_row() -> int:
    """Workspace bytes per row (0 when the op is not built)."""
    topp_det_op()
    return _STATE["ws_bytes"]


def sm_count(device: torch.device) -> int:
    """The device's SM count, cached per device."""
    idx = torch.device(device).index
    idx = torch.cuda.current_device() if idx is None else idx
    if idx not in _SMS:
        _SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _SMS[idx]


def ctas_per_row(rows: int, sms: int) -> int:
    """The largest power of two <= MAX_CTAS_PER_ROW with ctas x rows <= sms (1 past that: one CTA per row needs no
    co-residency)."""
    g = MAX_CTAS_PER_ROW
    while g > 1 and g * rows > sms:
        g //= 2
    return g


def prebuild(device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
    """Allocate (once) the device's zeroed workspace for MAX_ROWS rows; must run outside a CUDA-graph capture.
    Returns it, or None when the op is not built or the stream is capturing."""
    if topp_det_op() is None:
        return None
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    if dev.index not in _WORKSPACES:
        if torch.cuda.is_current_stream_capturing():
            return None
        _WORKSPACES[dev.index] = torch.zeros(
            MAX_ROWS * ws_bytes_per_row(), dtype=torch.uint8, device=dev
        )
    return _WORKSPACES[dev.index]


class M31ToppDet(OpWrapper):
    """FlashInfer's `top_p_renorm_probs(probs, top_p, is_deterministic=True)` of fp32 probs [rows, d] with fp32
    per-row top_p [rows], bit for bit on every row with top_p < 1, in ONE launch of rows x ctas_per_row CTAs
    (FlashInfer's: five launches, apply on one CTA per row). Rows with top_p >= 1 keep every element (FlashInfer may
    drop tail buckets there, in both of its modes); their output is
    `ftz(ftz(p) * norm)`. `workspace` is the persistent zeroed buffer of `prebuild`. `__call__` returns None
    (the caller keeps the stock call) for a non-fp32, non-contiguous or misaligned input, a width not divisible by 4,
    a top_p that is not a contiguous fp32 [rows] tensor on probs' device, more rows than the workspace holds, or when
    the op is not built."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="the draft's 7 rows at one request (vocab 200064)", spec=dict(rows=7, d=200064)),
        Cell(why="the verify's 8 rows at one request (vocab 200064)", spec=dict(rows=8, d=200064)),
        Cell(why="one row (the smallest grid, 16 CTAs)", spec=dict(rows=1, d=200064)),
    )

    note = """
    Exact by construction: the det histograms are integer (any aggregation order is FlashInfer's), the per-pass
    selection is FlashInfer's last-block code on them, and the kept sum is FlashInfer's 1024 per-thread chains into
    the same cub BlockReduce. Built with --use_fast_math, as FlashInfer's JIT builds it.
    """

    def __call__(
        self,
        probs: torch.Tensor,
        top_p: torch.Tensor,
        workspace: Optional[torch.Tensor],
        ctas_per_row: int,
    ) -> Optional[torch.Tensor]:
        if (
            not isinstance(top_p, torch.Tensor)
            or workspace is None
            or not probs.is_cuda
            or probs.dtype != torch.float32
            or probs.dim() != 2
            or not probs.is_contiguous()
            or probs.shape[0] < 1
            or probs.shape[1] % 4 != 0
            or probs.data_ptr() % 16 != 0
            or top_p.dtype != torch.float32
            or top_p.dim() != 1
            or top_p.shape[0] != probs.shape[0]
            or not top_p.is_contiguous()
            or top_p.device != probs.device
            or workspace.device != probs.device
            or ctas_per_row < 1
            or 1024 % ctas_per_row != 0
        ):
            return None
        op = topp_det_op()
        if (
            op is None
            or workspace.numel() * workspace.element_size() < probs.shape[0] * ws_bytes_per_row()
        ):
            return None
        out = torch.empty_like(probs)
        if is_v3():
            # The two flags: programmatic dependent launch and the candidate-list radix passes.
            op(probs, top_p, workspace, out, int(ctas_per_row), True, True)
        else:
            op(probs, top_p, workspace, out, int(ctas_per_row))
        return out

    def reference(self, probs, top_p, workspace=None, ctas_per_row=None) -> torch.Tensor:
        """FlashInfer's deterministic renorm (rows with top_p < 1; workspace and ctas_per_row are ignored)."""
        import flashinfer.sampling

        return flashinfer.sampling.top_p_renorm_probs(probs, top_p, is_deterministic=True)

    def is_valid(self, probs, top_p, workspace=None, ctas_per_row=None, **kwargs) -> None:
        assert probs.dtype == torch.float32 and probs.dim() == 2, "probs: fp32 [rows, d]"


m31_topp_det = M31ToppDet()


def top_p_renorm_det(probs: torch.Tensor, top_p: torch.Tensor) -> Optional[torch.Tensor]:
    """The sampler's top-p renorm override: the det renorm of probs [rows, d] at per-row top_p, or None (the sampler
    runs stock FlashInfer) when the op is not built, rows exceed MAX_ROWS, no workspace can be had (first use inside
    a capture) or the input is outside the contract."""
    if not isinstance(top_p, torch.Tensor) or not probs.is_cuda or probs.dim() != 2:
        return None
    rows = probs.shape[0]
    if rows < 1 or rows > MAX_ROWS or topp_det_op() is None:
        return None
    workspace = prebuild(probs.device)
    if workspace is None:
        return None
    return m31_topp_det(probs, top_p, workspace, ctas_per_row(rows, sm_count(probs.device)))


def top_p_renorm_det_takes(rows: int, top_p: torch.Tensor, device: torch.device) -> bool:
    """Whether `top_p_renorm_det` takes the renorm of `rows` fp32 probability rows on `device` (a softmax output:
    fresh, contiguous, 16-byte aligned, width divisible by 4) at `top_p`: the same declines, other than the probs
    layout. The sampler's fused softmax + top-p op reproduces this override, rows with top_p >= 1 keeping every token,
    only where it holds.
    """
    if not isinstance(top_p, torch.Tensor) or not 1 <= rows <= MAX_ROWS or topp_det_op() is None:
        return False
    if (
        top_p.dtype != torch.float32
        or top_p.dim() != 1
        or top_p.shape[0] != rows
        or not top_p.is_contiguous()
        or top_p.device != torch.device(device)
    ):
        return False
    workspace = prebuild(device)
    return (
        workspace is not None
        and workspace.numel() * workspace.element_size() >= rows * ws_bytes_per_row()
    )


top_p_renorm_det.m31_keep_all_takes = top_p_renorm_det_takes
