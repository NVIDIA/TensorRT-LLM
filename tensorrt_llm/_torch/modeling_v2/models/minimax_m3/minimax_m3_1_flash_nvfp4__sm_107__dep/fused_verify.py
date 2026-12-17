# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_FUSED_VERIFY: the decode step's rejection accept straight from the target logits, through the spec sampler's
fused verify override (``speculative/interface.install_fused_verify_override``, on its spec worker).

The stock accept materializes the target distribution twice at [rows, vocab] FP32 (SOFTMAX_MC's probabilities, then
TOPP_DET's renormalized copy), fills the padding requests' rows and re-reads the rows in REJ_MC_FI's chain sampling.
``mv2_minimax_m3::minimax_m31_fused_verify`` (csrc/m31/fusedVerifySm107.cu) computes the same values without the
[rows, vocab] buffers: SOFTMAX_MC's Map partials and row reduction, every probability recomputed with its write
expression into TOPP_DET's pass-0 integer histogram (and a list of those >= 2^-15; BF16 logits are counted per 16-bit
pattern and the histogram is built from the distinct patterns), TOPP_DET's pass selections and chain sums per row (in
the row's last Hist CTA, or split over a cluster for rows whose threshold lies below 2^-15), then REJ_MC_FI's chain
sampling with each target probability computed in place. The tokens and
counts are the stock chain's bit for bit (the same softmax partials, integer histograms, chain sums, Philox draws and
residual sums), and so are the target probabilities the chain reads (the op's oracle output).

Taken (``fused_verify``) on a decode-only rejection accept whose steps are the softmax at the row temperature, the
deterministic top-p renorm and the slot-indexed chain sampling (``SpecWorkerBase._fused_verify``), at 1..MAX_ROWS rows
of BF16 or FP32 logits (the rows where SOFTMAX_MC takes FlashInfer's Path A; Path B rows keep the stock steps), a
vocabulary of 24576..MAX_VOCAB divisible by 4, and on a build that carries the op. Anything else returns None and the
stock steps run.

The kernel's scheduling (each the same arithmetic, so the same tokens):

* the cluster launch that finishes the rows whose threshold lies below 2^-15
does not wait for every row's selection: its clusters take the queued rows in turn and start each one as soon as its
selection publishes it, so those rows finish under the other rows' selections; the same per-row arithmetic, so the
same thresholds, renorm factors and tokens.

* at 57..64 rows (8 requests x 8) each softmax Map CTA takes two 8192-element
slices instead of four, which fills whole waves of the GPU there; per-slice arithmetic unchanged, so the same partials.

* the chain sampling takes its Philox uniforms and the target logits at the
draft tokens (inputs of the call) before it waits for the selections, reads every target row's renorm inputs at once
and finds the first rejected draft with one warp vote: the same draws and compares.

* the chain sampling's last CTA per request finds the sampled chunk from one
running sum over the chunk sums in order (the same adds) with one warp vote, and writes the outputs in parallel.

* BF16 logits: each row's selection copies the row's candidate list (or
logit-pattern list) into shared memory once, and its later passes read that copy: the same entries, binned by integer
adds and summed in index order.

* BF16 logits: a row's logit-pattern list (each Hist CTA adds its present
pattern pairs) holds up to 32768 entries instead of 8192, so a row whose threshold lies below 2^-15 takes its passes 1
and 2 from the patterns in its selection even when 13 or more Hist CTAs bin it (16 rows a call on 212 SMs) instead of
re-reading the row over a cluster: the same integer histograms, so the same thresholds and tokens.

* BF16 logits: each pattern Hist CTA counts its logit patterns (which need
only the logits, inputs of the call) before it waits for the softmax Map, and lists them after the wait: the same
integer counts and lists.

* each row's radix selections (Select A, and the passes Select B runs)
form a pass's warp sums from the bucket values each thread just computed, the block sum on pass 0 only (later passes
start from the carried remainder), and run both scans on registers; Select A stops once every entry under the
selected prefix holds one value (each later pass then has a single non-empty bucket, which the selection takes
whatever the sums), and a row whose threshold lies below 2^-15 bins its last pattern pass from the pattern pairs its
previous pass binned. The same values, adds and comparisons, so the same thresholds, renorm factors and tokens.

* BF16 logits: the cluster launch that finishes the rows whose threshold lies
below 2^-15 takes one cluster per row instead of a queue: each cluster computes its row's chain values as soon as the
row's Hist is past the softmax Map, while the row's selection still runs, and finishes the row (kept mask, chain sums
in index order, the same block sum) once the selection hands it over; a row its selection finished ends the cluster.

Workspace: one zero-initialized byte buffer per device (``minimax_m31_fused_verify_ws_bytes()``, ~67 MB), kept for
the life of the process (captured graphs keep its address); every launch leaves it ready for the next. ``prebuild``
allocates it outside any capture.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm.logger import logger

from . import rej_mc_fi

#: SOFTMAX_MC's Path A rows (FlashInfer: batch <= 128) and the op's vocabulary bounds.
MAX_ROWS = 128
MIN_VOCAB = 24576
MAX_VOCAB = 64 * 4096
MAX_DRAFT = 32

_STATE: dict = {}
_WORKSPACES: dict = {}
_SMS: dict = {}
_TAKEN: set = set()
_NOT_TAKEN: set = set()


def fused_verify_op():
    """``mv2_minimax_m3::minimax_m31_fused_verify`` when this build carries it, else None."""
    if "op" not in _STATE:
        op = getattr(family_ops(), "minimax_m31_fused_verify", None)
        _STATE["op"] = op
        _STATE["ws_bytes"] = (
            int(family_ops().minimax_m31_fused_verify_ws_bytes()) if op is not None else 0
        )
    return _STATE["op"]


def _sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SMS:
        _SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _SMS[idx]


def hist_ctas(rows: int, sms: int) -> int:
    """Hist CTAs per row for a call of ``rows`` rows: one 1024-thread CTA per SM over the call (at most 64 per row)."""
    return max(1, min(64, sms // max(rows, 1)))


def chain_ctas(batch: int, sms: int) -> int:
    """REJ_MC_FI's split: the largest power of two <= 32 with ctas x batch <= sms, else 1."""
    g = rej_mc_fi.MAX_CTAS_PER_ROW
    while g > 1 and g * batch > sms:
        g //= 2
    return g


def prebuild(device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
    """Allocate (once) the device's zeroed workspace; must run outside a graph capture. Returns it, or None when the
    op is not built or the stream is capturing."""
    if fused_verify_op() is None:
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
        _WORKSPACES[dev.index] = torch.zeros(_STATE["ws_bytes"], dtype=torch.uint8, device=dev)
    return _WORKSPACES[dev.index]


def outside_contract(
    logits, temperatures, top_ps, draft_token_ids, draft_buf, slot_ids, seed, offset
) -> Optional[str]:
    """Why the op does not take these operands, or None."""
    if not all(
        isinstance(t, torch.Tensor)
        for t in (logits, temperatures, top_ps, draft_token_ids, draft_buf, slot_ids, seed, offset)
    ):
        return "an operand is not a tensor"
    if logits.dim() != 2 or logits.dtype not in (torch.bfloat16, torch.float32):
        return f"logits {logits.dtype} {tuple(logits.shape)}"
    rows, vocab = logits.shape
    if (
        logits.stride(1) != 1
        or logits.stride(0) % 4 != 0
        or logits.data_ptr() % (8 if logits.dtype == torch.bfloat16 else 16) != 0
    ):
        return "logits rows not aligned"
    if not 1 <= rows <= MAX_ROWS:
        return f"{rows} rows (SOFTMAX_MC Path A: 1..{MAX_ROWS})"
    if not MIN_VOCAB <= vocab <= MAX_VOCAB or vocab % 4 != 0:
        return f"vocab {vocab}"
    if draft_token_ids.dim() != 2 or draft_token_ids.dtype != torch.int32:
        return f"draft tokens {draft_token_ids.dtype} {tuple(draft_token_ids.shape)}"
    batch, num_draft = draft_token_ids.shape
    if num_draft > MAX_DRAFT or rows != batch * (num_draft + 1):
        return f"{rows} rows for {batch} requests x {num_draft} drafts"
    if (
        draft_buf.dtype != torch.float32
        or draft_buf.dim() != 3
        or not draft_buf.is_contiguous()
        or draft_buf.shape[1] < num_draft
        or draft_buf.shape[2] < vocab
        or draft_buf.shape[2] % 4 != 0
        or draft_buf.data_ptr() % 16 != 0
    ):
        return f"draft rows {draft_buf.dtype} {tuple(draft_buf.shape)}"
    if slot_ids.dtype != torch.int64 or slot_ids.dim() != 1 or slot_ids.numel() != batch:
        return f"slot ids {slot_ids.dtype} {tuple(slot_ids.shape)}"
    for name, t in (("temperatures", temperatures), ("top_ps", top_ps)):
        if t.dtype != torch.float32 or t.dim() != 1 or t.numel() != rows:
            return f"{name} {t.dtype} {tuple(t.shape)}"
    if (
        seed.dtype != torch.int64
        or offset.dtype != torch.int64
        or seed.dim() != 1
        or offset.dim() != 1
        or seed.numel() != batch
        or offset.numel() != batch
    ):
        return "seed / offset"
    devices = {
        t.device
        for t in (logits, temperatures, top_ps, draft_token_ids, draft_buf, slot_ids, seed, offset)
    }
    if len(devices) != 1 or not logits.is_cuda:
        return "operands not on one CUDA device"
    return None


def fused_verify(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_buf: torch.Tensor,
    slot_ids: torch.Tensor,
    padding_slot: int,
    seed: torch.Tensor,
    offset: torch.Tensor,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """The spec sampler's fused verify override: the stock accept's (tokens, counts) bit for bit, or None."""
    op = fused_verify_op()
    if op is None:
        return None
    why = outside_contract(
        logits, temperatures, top_ps, draft_token_ids, draft_buf, slot_ids, seed, offset
    )
    workspace = None if why is not None else prebuild(logits.device)
    if workspace is None:
        why = why or "workspace first needed inside a capture"
        if why not in _NOT_TAKEN:
            _NOT_TAKEN.add(why)
            logger.info(f"[M3.1 DEP] DEP_FUSED_VERIFY not taken: {why}")
        return None
    rows = logits.shape[0]
    batch = draft_token_ids.shape[0]
    sms = _sm_count(logits.device)
    out = op(
        logits,
        temperatures.contiguous(),
        top_ps.contiguous(),
        draft_token_ids.contiguous(),
        draft_buf,
        slot_ids.contiguous(),
        int(padding_slot),
        1.0 / logits.shape[1],
        seed,
        offset,
        workspace,
        hist_ctas(rows, sms),
        chain_ctas(batch, sms),
        None,
        0,
    )
    if rows not in _TAKEN:
        _TAKEN.add(rows)
        logger.info(
            f"[M3.1 DEP] DEP_FUSED_VERIFY taken on device {logits.device.index} ({rows} rows = {batch} requests x "
            f"{draft_token_ids.shape[1] + 1}, "
            f"{logits.dtype}, hist CTAs {hist_ctas(rows, sms)} per row, chain CTAs {chain_ctas(batch, sms)})"
        )
    return out


def engagement() -> str:
    """The log line's state: whether the override is installed in this process."""
    if fused_verify_op() is None:
        return "not taken: the op is not built; stock softmax + top-p + chain sampling"
    return f"engaged (bitwise the stock accept, rows <= {MAX_ROWS}, BF16 / FP32 logits)"


def log_engagement() -> None:
    logger.info(f"[M3.1 DEP] DEP_FUSED_VERIFY: {engagement()}")
