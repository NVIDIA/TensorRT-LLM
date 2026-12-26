# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The spec sampler's deterministic top-p renorm as one persistent launch.

`mv2_minimax_m3::minimax_m31_topp_renorm_det_v3` (the family library, csrc/m31/toppRenormDetV3Sm103.cu) computes
FlashInfer's `top_p_renorm_probs(probs, top_p, is_deterministic=True)` bit for bit, in one launch of
rows x ctas_per_row CTAs. The target installs `top_p_renorm_det` as the sampler's top-p renorm override
(`sampler/ops/flashinfer.set_top_p_renorm_override`):

* at up to `KEEP_ALL_MAX_ROWS` rows (one request: the draft's 7 rows, the verify's 8), rows with top_p >= 1 keep
  every element (the keep-all rule);
* from `KEEP_ALL_MAX_ROWS + 1` to `MAX_ROWS` rows (two requests) every row is FlashInfer's deterministic renorm,
  rows with top_p >= 1 included, so every TP rank computes the same probs;
* larger calls, and calls outside the kernel's contract, return None and the sampler runs the stock FlashInfer call.

Workspace: one zero-initialized byte buffer per device, `MAX_ROWS` rows of
`minimax_m31_topp_renorm_det_v3_ws_bytes()`, kept for the life of the process (CUDA graphs captured with it keep its
address). The kernel leaves it ready for the next launch, so it is zeroed once. `prebuild` allocates it outside any
CUDA-graph capture (the target calls it at load, before the executor's warmup and captures); a call that finds no
workspace allocates one when the stream is not capturing, and inside a capture returns None (stock FlashInfer for
that call) rather than allocating from the graph's private pool.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

# The largest CTA count per row (the persistent grid is rows x ctas_per_row 1024-thread CTAs, all co-resident).
MAX_CTAS_PER_ROW = 16

# The rows up to which the override applies the keep-all rule at top_p >= 1: one request at draft length 7.
KEEP_ALL_MAX_ROWS = 8
# The rows the workspace holds and the override takes: two requests at draft length 7 (the decode batch limit).
MAX_ROWS = 16

# Per device index: the persistent workspace and the SM count.
_WORKSPACES: dict = {}
_SMS: dict = {}
# The op's workspace bytes per row, read once.
_WS_BYTES: list = []


def topp_det_op():
    """`mv2_minimax_m3::minimax_m31_topp_renorm_det_v3`."""
    return family_ops().minimax_m31_topp_renorm_det_v3


def ws_bytes_per_row() -> int:
    """Workspace bytes per row."""
    if not _WS_BYTES:
        _WS_BYTES.append(int(family_ops().minimax_m31_topp_renorm_det_v3_ws_bytes()))
    return _WS_BYTES[0]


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
    Returns it, or None when the stream is capturing and no workspace exists yet."""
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
    per-row top_p [rows], bit for bit, in one launch of rows x ctas_per_row CTAs (FlashInfer: five launches, the apply
    on one CTA per row).

    `keep_all_ge1`: rows with top_p >= 1 keep every element, their output `ftz(ftz(p) * norm)` (FlashInfer drops
    near-zero tail buckets on some of these rows, in both of its modes); False runs FlashInfer's radix passes on them
    too, so every row is FlashInfer's deterministic output. `workspace` is the persistent zeroed buffer of
    `prebuild`. `__call__` returns None (the caller keeps the stock call) for a non-fp32, non-contiguous or
    misaligned input, a width not divisible by 4, a top_p that is not a contiguous fp32 [rows] tensor on probs'
    device, more rows than the workspace holds, or a grid of several CTAs per row that exceeds the SM count."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one request's draft: 7 rows (vocab 200064), keep-all at top_p >= 1",
            spec=dict(rows=7, d=200064, keep_all_ge1=True),
        ),
        Cell(
            why="one request's verify: 8 rows (vocab 200064), keep-all at top_p >= 1",
            spec=dict(rows=8, d=200064, keep_all_ge1=True),
        ),
        Cell(
            why="one row (the smallest grid, 16 CTAs), keep-all at top_p >= 1",
            spec=dict(rows=1, d=200064, keep_all_ge1=True),
        ),
        Cell(
            why="two requests' draft: 14 rows, every row FlashInfer's deterministic renorm",
            spec=dict(rows=14, d=200064, keep_all_ge1=False),
        ),
        Cell(
            why="two requests' verify: 16 rows, every row FlashInfer's deterministic renorm",
            spec=dict(rows=16, d=200064, keep_all_ge1=False),
        ),
    )

    note = """
    Exact by construction: the deterministic histograms are integer (any aggregation order gives FlashInfer's), the
    per-pass selection is FlashInfer's last-block code on them, and the kept sum is FlashInfer's 1024 per-thread
    chains into the same cub BlockReduce. Built with --use_fast_math, as FlashInfer's JIT builds it.
    """

    def __call__(
        self,
        probs: torch.Tensor,
        top_p: torch.Tensor,
        workspace: Optional[torch.Tensor],
        ctas_per_row: int,
        keep_all_ge1: bool,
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
            or not workspace.is_contiguous()
            or workspace.data_ptr() % 16 != 0
            or ctas_per_row < 1
            or 1024 % ctas_per_row != 0
            # A row's CTAs wait for each other: more than one per row needs every CTA of the grid resident.
            or (ctas_per_row > 1 and ctas_per_row * probs.shape[0] > sm_count(probs.device))
            or workspace.numel() * workspace.element_size() < probs.shape[0] * ws_bytes_per_row()
        ):
            return None
        out = torch.empty_like(probs)
        # PDL and the candidate-list radix passes on; the list path and the 8-pass histograms off.
        topp_det_op()(
            probs,
            top_p,
            workspace,
            out,
            int(ctas_per_row),
            True,
            True,
            False,
            False,
            bool(keep_all_ge1),
        )
        return out

    def reference(
        self, probs, top_p, workspace=None, ctas_per_row=None, keep_all_ge1=False
    ) -> torch.Tensor:
        """FlashInfer's deterministic renorm; with `keep_all_ge1`, rows with top_p >= 1 are probs / their sum
        (workspace and ctas_per_row are ignored)."""
        import flashinfer.sampling

        out = flashinfer.sampling.top_p_renorm_probs(probs, top_p, is_deterministic=True)
        if keep_all_ge1:
            keep = top_p >= 1.0
            out[keep] = probs[keep] / probs[keep].sum(dim=-1, keepdim=True)
        return out

    def is_valid(
        self, probs, top_p, workspace=None, ctas_per_row=None, keep_all_ge1=False, **kwargs
    ) -> None:
        assert probs.dtype == torch.float32 and probs.dim() == 2, "probs: fp32 [rows, d]"


m31_topp_det = M31ToppDet()


def top_p_renorm_det(probs: torch.Tensor, top_p: torch.Tensor) -> Optional[torch.Tensor]:
    """The sampler's top-p renorm override: the deterministic renorm of probs [rows, d] at per-row top_p (keep-all at
    top_p >= 1 up to KEEP_ALL_MAX_ROWS rows), or None (the sampler runs stock FlashInfer) when rows exceed MAX_ROWS,
    no workspace can be had (first use inside a capture) or the input is outside the contract."""
    if not isinstance(top_p, torch.Tensor) or not probs.is_cuda or probs.dim() != 2:
        return None
    rows = probs.shape[0]
    if rows < 1 or rows > MAX_ROWS:
        return None
    workspace = prebuild(probs.device)
    if workspace is None:
        return None
    return m31_topp_det(
        probs,
        top_p,
        workspace,
        ctas_per_row(rows, sm_count(probs.device)),
        rows <= KEEP_ALL_MAX_ROWS,
    )
