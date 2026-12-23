# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-model speculative sampler's probabilities (softmax with temperature, then the top-p renorm) and CUDA-graph
padding-row fills.

* Probabilities (`sampler/ops/flashinfer.set_compute_probs_override`): a call without top-k of 1..8 rows (16
  co-resident CTAs per row) runs as the family's `minimax_m31_fused_softmax_topp` (`ops/m31_fused_softmax_topp`),
  one launch that is bit for bit the softmax below followed by the top-p renorm below. Other calls return None and run
  the two steps.
* Softmax (`set_softmax_override`): FlashInfer's Path A shapes (1..128 rows, vocab >= 24576) run as the family's
  `minimax_m31_softmax_mc` (FlashInfer's Map kernel, then its Reduce prologue in `softmax_write_ctas` CTAs per
  row), the softmax arithmetic the fused launch has. Other shapes keep FlashInfer's call.
* Top-p renorm (`sampler/ops/flashinfer.set_top_p_renorm_override`): the draft block's and the verify's
  `top_p_renorm_probs` run as the family's `minimax_m31_topp_renorm_det_v3`: FlashInfer's deterministic AIR
  top-p renorm in one persistent launch of `ctas_per_row` CTAs per row, bit for bit FlashInfer's
  `top_p_renorm_probs(probs, top_p, is_deterministic=True)` on rows with `top_p < 1`. Rows with `top_p >= 1`
  keep every element (`keep_all_ge1`), which is what `top_p = 1` means. A row's result depends only on its own
  row, not on the launch it is in or its CTA count, so a call runs as consecutive launches (`renorm_launches`): at
  most `TOPP_MAX_ROWS` rows each, and a launch of more rows than half the SMs, which would run one CTA per row, as two
  launches of half the rows with more CTAs per row. Every row count takes the deterministic renorm. Inputs outside the
  kernel's contract (dtype, layout) return None and the stock call runs. The candidate list is on; the list path and
  the wide histograms are off.
* Padding rows (`speculative/interface.set_padding_rows_fill_override` and `set_cheap_padding_rows`): a padding
  request's logits row is zeroed with a one-hot logit at token 0, and its probs row is uniform after the filters. The
  family's `minimax_m31_fill_padding_rows` writes only the padding rows, with the values the stock masked fills
  write; the real rows are neither read nor written.

The workspaces (the renorm's `TOPP_MAX_ROWS` rows of `minimax_m31_topp_renorm_det_v3_ws_bytes()`, zeroed, which
the kernel leaves ready for its next launch; the softmax partials; the fused launch's rows) are allocated once, at load,
outside any CUDA-graph capture.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as _sampler_flashinfer
from tensorrt_llm._torch.speculative import interface as _spec_interface

from ...native import family_ops
from ...ops import m31_fused_softmax_topp as _fused

#: Rows per renorm launch (the workspace's rows); larger calls run as consecutive launches.
TOPP_MAX_ROWS = 512
#: The largest CTA count per row of the persistent renorm grid.
TOPP_MAX_CTAS_PER_ROW = 16

#: FlashInfer's softmax Path A (rows <= 128, vocab >= 24576), its slice, and the widest vocab the partials hold.
SOFTMAX_MAX_ROWS = 128
SOFTMAX_MIN_VOCAB = 24576
SOFTMAX_SLICE = 8192
SOFTMAX_MAX_VOCAB = 1 << 20
#: (largest row count, write CTAs per row) of the softmax's Reduce prologue.
SOFTMAX_WRITE_CTAS = ((12, 16), (24, 8), (SOFTMAX_MAX_ROWS, 4))

_PAD_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


class _State:
    """The ops and the renorm workspace, fixed at load."""

    topp_op = None
    topp_ws_bytes = 0
    softmax_op = None
    fill_op = None
    workspace: Optional[torch.Tensor] = None
    partials: Optional[torch.Tensor] = None
    sms = 0


def ctas_per_row(rows: int, sms: int) -> int:
    """The largest power of two <= TOPP_MAX_CTAS_PER_ROW with ctas x rows <= sms (1 past that: one CTA per row needs no
    co-residency)."""
    ctas = TOPP_MAX_CTAS_PER_ROW
    while ctas > 1 and ctas * rows > sms:
        ctas //= 2
    return ctas


def renorm_launches(rows: int, sms: int):
    """The renorm's launches for a call of `rows` rows: (first row, end row, CTAs per row) in row order."""
    launches = []
    for start in range(0, rows, TOPP_MAX_ROWS):
        end = min(start + TOPP_MAX_ROWS, rows)
        n = end - start
        if 2 * n > sms and n > 1:
            mid = start + (n + 1) // 2
            launches.append((start, mid, ctas_per_row(mid - start, sms)))
            launches.append((mid, end, ctas_per_row(end - mid, sms)))
        else:
            launches.append((start, end, ctas_per_row(n, sms)))
    return launches


def softmax_write_ctas(rows: int) -> int:
    """The softmax's write CTAs per row for a call of `rows` rows (1..SOFTMAX_MAX_ROWS)."""
    for top, ctas in SOFTMAX_WRITE_CTAS:
        if rows <= top:
            return ctas
    return SOFTMAX_WRITE_CTAS[-1][1]


def softmax(logits: torch.Tensor, temperature) -> Optional[torch.Tensor]:
    """The sampler's softmax override (module docstring), or None for FlashInfer's call."""
    partials = _State.partials
    if (
        partials is None
        or _State.sms == 0
        or not isinstance(logits, torch.Tensor)
        or not logits.is_cuda
        or logits.dtype != torch.float32
        or logits.dim() != 2
        or not logits.is_contiguous()
        or logits.data_ptr() % 16 != 0
        or logits.device != partials.device
    ):
        return None
    rows, vocab = logits.shape
    if not (1 <= rows <= SOFTMAX_MAX_ROWS and SOFTMAX_MIN_VOCAB <= vocab <= SOFTMAX_MAX_VOCAB):
        return None
    if temperature is None:
        temp_arr, temp_val = None, 1.0
    elif isinstance(temperature, torch.Tensor):
        if (
            temperature.dtype != torch.float32
            or temperature.dim() != 1
            or temperature.shape[0] != rows
            or not temperature.is_contiguous()
            or temperature.device != logits.device
        ):
            return None
        temp_arr, temp_val = temperature, 0.0
    elif isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
        temp_arr, temp_val = None, float(temperature)
    else:
        return None
    out = torch.empty_like(logits)
    _State.softmax_op(logits, temp_arr, temp_val, partials, out, softmax_write_ctas(rows))
    return out


def compute_probs(logits, temperatures, top_k, top_p) -> Optional[torch.Tensor]:
    """The sampler's probabilities override (module docstring), or None for the two steps."""
    if top_k is not None or top_p is None:
        return None
    return _fused.fused_softmax_topp(logits, temperatures, top_p)


def topp_outside_contract(probs: torch.Tensor, top_p) -> bool:
    """Whether `probs` / `top_p` fall outside the renorm's contract: contiguous 16-byte aligned fp32
    [rows >= 1, d] probs with d divisible by 4, and a contiguous fp32 [rows] top_p on the same device."""
    return (
        not isinstance(top_p, torch.Tensor)
        or not isinstance(probs, torch.Tensor)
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
    )


def top_p_renorm(probs: torch.Tensor, top_p: torch.Tensor) -> Optional[torch.Tensor]:
    """The sampler's top-p renorm override (module docstring), or None for the stock call."""
    workspace = _State.workspace
    if (
        workspace is None
        or _State.sms == 0
        or topp_outside_contract(probs, top_p)
        or workspace.device != probs.device
    ):
        return None
    out = torch.empty_like(probs)
    for start, end, ctas in renorm_launches(probs.shape[0], _State.sms):
        _State.topp_op(
            probs[start:end],
            top_p[start:end],
            workspace,
            out[start:end],
            ctas,
            True,
            True,
            list_path=False,
            wide_hist=False,
            keep_all_ge1=True,
            chain_prefetch=False,
        )
    return out


def pad_outside_contract(rows: torch.Tensor, is_padding: torch.Tensor) -> bool:
    """Whether `rows` / `is_padding` fall outside the fill's contract: a contiguous 2-D float CUDA `rows` of at
    most 65535 rows and a contiguous bool `is_padding` with one entry per row on the same device."""
    return (
        not isinstance(rows, torch.Tensor)
        or not isinstance(is_padding, torch.Tensor)
        or not rows.is_cuda
        or rows.dim() != 2
        or rows.dtype not in _PAD_DTYPES
        or not rows.is_contiguous()
        or rows.shape[0] > 65535
        or is_padding.dtype != torch.bool
        or is_padding.dim() != 1
        or is_padding.numel() != rows.shape[0]
        or not is_padding.is_contiguous()
        or is_padding.device != rows.device
    )


def pad_rows_fill(
    rows: torch.Tensor, is_padding: torch.Tensor, value: float, col0_value: Optional[float] = None
) -> Optional[torch.Tensor]:
    """The padding-row fill override: `rows` with each padding row set to `value` (its column 0 to
    `col0_value` when given) in place, or None (the stock fills) outside the contract."""
    if pad_outside_contract(rows, is_padding):
        return None
    _State.fill_op(rows, is_padding, value, col0_value)
    return rows


def prepare() -> None:
    """Install the overrides for this process (before warmup)."""
    ops = family_ops()
    _State.topp_op = ops.minimax_m31_topp_renorm_det_v3
    _State.topp_ws_bytes = int(ops.minimax_m31_topp_renorm_det_v3_ws_bytes())
    _State.softmax_op = ops.minimax_m31_softmax_mc
    _State.fill_op = ops.minimax_m31_fill_padding_rows
    _sampler_flashinfer.set_top_p_renorm_override(top_p_renorm)
    _sampler_flashinfer.set_softmax_override(softmax)
    _sampler_flashinfer.set_compute_probs_override(compute_probs)
    _spec_interface.set_padding_rows_fill_override(pad_rows_fill)
    _spec_interface.set_cheap_padding_rows(True)


def reserve(device: torch.device) -> int:
    """Allocate the workspaces on `device` once, outside any capture; returns their bytes. The SM count is set last,
    so a reservation that raised part way is redone in full by the next call and its overrides decline meanwhile."""
    if _State.sms == 0:
        _State.workspace = torch.zeros(
            TOPP_MAX_ROWS * _State.topp_ws_bytes, dtype=torch.uint8, device=device
        )
        slices = (SOFTMAX_MAX_VOCAB + SOFTMAX_SLICE - 1) // SOFTMAX_SLICE
        _State.partials = torch.empty(
            2 * SOFTMAX_MAX_ROWS * slices, dtype=torch.float32, device=device
        )
        _State.sms = torch.cuda.get_device_properties(device).multi_processor_count
    fused = _fused.prebuild(device)
    return (
        _State.workspace.numel()
        + _State.partials.numel() * _State.partials.element_size()
        + (0 if fused is None else fused.numel())
    )
