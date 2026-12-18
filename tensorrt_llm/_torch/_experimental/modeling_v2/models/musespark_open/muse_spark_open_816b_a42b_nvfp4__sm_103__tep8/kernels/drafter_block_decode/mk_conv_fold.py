# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash 2 block convolutions' ``prepare`` as one launch at 2..6-request blocks (knob
``MUSESPARK_OPEN_TEP8_MK_CONV_FOLD=1``, default off).

``prepare(x)`` is the coefficient projection GEMM (``drafter_fixed_gemms``: the split-K kernel at the drafter table's
tactic) followed by the side-0 convolution (``drafter_block_conv``: ``dflash2_block_conv``). Here both run as
``ops/gemm/mk_dflash2_conv_gemm.run_conv_coef``: the cluster split-K GEMM at the table's ``split_k`` (4), with the
side-0 convolution in its epilogue. The side-0 output and the side-1 coefficients ``finish`` (or the drafter hop)
takes are bitwise the two launches'. The kernel reads the projection weight with its side-0 rows tile-interleaved by
tap (``permute_weight``): one extra copy of each weight (32 MB per convolution).

Installed per convolution as an instance ``prepare``; the class and every other method stay as they are, so the
checks of the other drafter installs (``type(conv) is FusedDFlash2BlockConv``) still hold. A call at any other block
width or with operands the kernel does not take runs the class's ``prepare``.
"""

from __future__ import annotations

import os
import types

import torch
from torch import nn

from tensorrt_llm.logger import logger

from ...ops.gemm import fixed_low_m_gemm as _fixed
from ...ops.gemm import mk_dflash2_conv_gemm as _conv_gemm
from ...ops.gemm import mk_wide_gemm as _wide

ENV = "MUSESPARK_OPEN_TEP8_MK_CONV_FOLD"
#: The block rows taken: 2..6 requests of K + 1 = 8 rows (the widths the op test covers).
ROWS = (16, 24, 32, 40, 48)
BLOCK = 8
#: Widths whose first fused call has been logged.
_SEEN: set = set()


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip() == "1"


def _tactic(rows: int) -> _wide.WideTactic:
    """The fused launch's tactic at ``rows``: 64-row weight tiles, split_k 4, 32 / 64 token columns."""
    mma_n = 32 if rows <= 32 else 64
    probe = _wide.WideTactic(64, mma_n, 4, 1, 1, 64, False, 0)
    return _wide.WideTactic(64, mma_n, 4, 1, min(_wide.max_stages(probe), 12), 64, False, 0)


def _decline(conv: nn.Module) -> str | None:
    """Why ``conv``'s prepare cannot run fused (the result would not be the served launches' bits), or None."""
    proj = getattr(conv, "kernel_projection", None)
    if type(conv).__name__ != "FusedDFlash2BlockConv":
        return f"is {type(conv).__name__}, not FusedDFlash2BlockConv (drafter_block_conv)"
    if type(proj).__name__ != "FixedTacticProjection":
        return "kernel_projection is not on drafter_fixed_gemms"
    if (conv.taps, conv.group_size, conv.num_groups) != (
        _conv_gemm.TAPS,
        _conv_gemm.GROUP,
        _conv_gemm.GROUPS,
    ):
        return f"geometry taps {conv.taps} group {conv.group_size} groups {conv.num_groups}"
    if proj.weight.dtype != torch.bfloat16 or conv.base_kernel.dtype != torch.bfloat16:
        return f"dtypes weight {proj.weight.dtype} base {conv.base_kernel.dtype}"
    for rows in ROWS:
        tactic = _fixed.tactic_for(
            rows, _conv_gemm.HIDDEN, proj.weight.shape[0], proj._fixed_gemm_tactics
        )
        if tactic is None or rows > _fixed.MAX_M or tactic[0] != 64 or tactic[2] != 4:
            return f"served projection at {rows} rows is {tactic} (MAX_M {_fixed.MAX_M}), not split_k 4"
    return None


def folded_prepare(self, hidden_states: torch.Tensor, block_size: int):
    """``prepare`` with the projection and the side-0 convolution in one launch at the fold's widths."""
    fold = self.__dict__["_mk_fold"]
    rows = hidden_states.shape[0]
    if (
        block_size == BLOCK
        and rows in fold["tactics"]
        and hidden_states.dim() == 2
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and hidden_states.data_ptr() % 16 == 0
        and not torch.is_grad_enabled()
    ):
        y, delta = _conv_gemm.run_conv_coef(
            hidden_states,
            fold["weight"],
            fold["base0"],
            block_size,
            fold["pdl"],
            fold["tactics"][rows],
        )
        if rows not in _SEEN:
            _SEEN.add(rows)
            logger.info(f"[musespark_open] mk_conv_fold: first fused prepare at {rows} rows")
        return y, delta.view(rows, 2, self.taps, self.num_groups)[:, 1]
    return type(self).prepare(self, hidden_states, block_size)


def install(draft_model: nn.Module) -> int:
    """Bind the folded ``prepare`` on every block convolution of ``draft_model``; return how many.

    Idempotent (a repeated call re-takes the weights). All or none: a convolution that does not take it leaves every one
    unchanged (logged)."""
    convs = list(getattr(draft_model, "attention_convs", None) or ()) + list(
        getattr(draft_model, "mlp_convs", None) or ()
    )
    reasons = [(i, _decline(conv)) for i, conv in enumerate(convs)]
    reasons = [(i, r) for i, r in reasons if r is not None]
    if not convs or reasons:
        logger.warning(
            f"[musespark_open] mk_conv_fold not installed: {reasons or 'no block convolutions'}"
        )
        return 0
    tactics = {rows: _tactic(rows) for rows in ROWS}
    for conv in convs:
        # A repeated install (another load stage) re-takes the weights.
        proj = conv.kernel_projection
        conv._mk_fold = {
            "weight": _conv_gemm.permute_weight(proj.weight.detach()),
            "base0": conv.base_kernel.detach()[0],
            "pdl": bool(proj._fixed_gemm_pdl),
            "tactics": tactics,
        }
        conv.prepare = types.MethodType(folded_prepare, conv)
    logger.info(
        f"[musespark_open] mk_conv_fold: {len(convs)} block convolutions fused at rows {list(ROWS)} "
        f"(pdl {bool(convs[0].kernel_projection._fixed_gemm_pdl)}, +{len(convs) * 32} MB of permuted weights)"
    )
    return len(convs)
