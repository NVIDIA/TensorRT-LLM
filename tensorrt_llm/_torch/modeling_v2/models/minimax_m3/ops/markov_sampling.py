# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark Markov-block sampler, Gumbel-max with one fused draw per
position, as the CUDA C++ ops ``mv2_minimax_m3::minimax_m31_markov_pick`` / ``_draw`` / ``_proposal``. Bit for bit the
Triton kernels of the former ``speculative/markov_sampling.py`` on the main class (vocab % 16 == 0 with 65..128 column
chunks of 2048: tokens, biased logits, statistics and the stored proposals), which this module
replaces; every other vocabulary runs the same kernels (more than 128 chunks: each thread folds its chunks first),
distribution-exact, not bitwise vs Triton.

Position k is drawn from ``q_k = softmax((base_k + bias(d_{k-1})) / T)`` as the argmax of ``(base_k + bias) / T + g``,
``g`` Gumbel noise from a Philox stream keyed by the request's draft ``(seed, offset)`` of position k, so every rank and
every graph replay draws the same token. Served launch order: the anchor pick, then per position the Markov GEMM
(``F.linear``, torch) and the draw with the fused pick (the row's last chunk CTA picks the token and gathers its w1
row), then one proposal launch for every ``q_k``; no PDL (the GEMM between draws does not take part in it).

The fused pick's per-row arrival counters live in one persistent zeroed buffer per device: the draw kernel resets
each row's counter with that row's last chunk CTA, so the buffer is zero again after every completed draw and no zero
fill launch is needed per block. The buffer is allocated outside capture (a captured block without one zeroes its own).

Packed pick: the fused pick reads the row's winner from one 64-bit word per row that every chunk CTA atomicMax-es (key
order, then the lower index, as a scan would), and every chunk CTA pulls its winner's w1 row into L2; the words live in
a persistent zeroed buffer next to the arrival counters (zero again after every draw). The draw is a PDL launch whose
Gumbel terms and base-logit loads run before its wait on the bias GEMM; a chunk CTA counts its arrival with one acq_rel
atomic add and the row's last CTA takes the winner word with one acquire exchange. The anchor pick and the proposal
launch with programmatic stream serialization too (both wait before their first load). All of these reorder the same
arithmetic: tokens, statistics, biased logits and proposals are bit for bit the scan pick's.

Early position 0 (``prestart``): position 0's bias depends only on the anchor (the request's last accepted token, known
before the drafter runs), so ``prestart`` runs the anchor pick and position 0's Markov GEMM on a side stream forked
after the drafter's layers, beside the draft head and its vocab-parallel exchange, and ``sample_markov_block`` waits for
the side stream and starts at the first draw (launched without PDL: its pre-wait loads read the base logits, whose
producer is now its stream predecessor). The same pick and the same ``F.linear`` on the same operands: tokens, biased
logits and proposals are bit for bit the in-block order's. A prestart the block does not consume is joined by
``join_early`` (the worker calls it after the block), so a captured graph never ends with the side stream open. In a
block that consumed a prestart the proposal launch (the stored ``q_k``, read only by the next step's verify) runs on the
side stream after the last draw, beside the worker's KV rewind and next-step input tokens kernels; the post hook joins
it before the step ends.

``sample_markov_block`` returns None only for invalid operands (``outside_contract``: dtype, device, rank, layout) or
with ``TRTLLM_M31_DISABLE_NATIVE_MARKOV_SAMPLING=1`` (read at import); the caller then runs the stock per-position
loop.
"""

from __future__ import annotations

from contextlib import nullcontext as _nullcontext
from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.m31_switches import m31_disabled
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm.logger import logger

NATIVE_MARKOV_SAMPLING = not m31_disabled("NATIVE_MARKOV_SAMPLING")
BLOCK = 2048
#: Early position 0: per device, the side stream, and the pending prestart (anchors, w1, w2, emb0, bias0, done event).
_SIDE: dict = {}
_EARLY: dict = {}
#: Side-stream proposals: per device, the done event of the side-stream proposals not joined yet.
_TAIL: dict = {}
_ARRIVALS: dict = {}
_PACKED: dict = {}
_LOGGED: set = set()


def _log_once(key: str, message: str) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(f"[M3.1] {message}")


_ARRIVALS_MIN = 256
_FLOAT = (torch.float32, torch.bfloat16)
_OPS: list = []


def ops():
    """(pick, draw, proposal) when this build carries them and NATIVE_MARKOV_SAMPLING is on, else None."""
    if not _OPS:
        ops = family_ops()
        found = (
            getattr(ops, "minimax_m31_markov_pick", None),
            getattr(ops, "minimax_m31_markov_draw", None),
            getattr(ops, "minimax_m31_markov_proposal", None),
        )
        _OPS.append(found if NATIVE_MARKOV_SAMPLING and all(found) else None)
    return _OPS[0]


def _arrivals(num_gens: int, device: torch.device) -> torch.Tensor:
    """Zeroed int32 arrival counters for ``num_gens`` rows: a slice of the persistent per-device buffer (zero between
    draws, see the module docstring), or a fresh zeroed tensor."""
    buf = _ARRIVALS.get(device)
    if (buf is None or buf.numel() < num_gens) and not torch.cuda.is_current_stream_capturing():
        buf = torch.zeros(max(num_gens, _ARRIVALS_MIN), dtype=torch.int32, device=device)
        _ARRIVALS[device] = buf
    if buf is not None and buf.numel() >= num_gens:
        return buf[:num_gens]
    return torch.zeros(num_gens, dtype=torch.int32, device=device)


def _packed(num_gens: int, device: torch.device) -> Optional[torch.Tensor]:
    """Zeroed int64 winner words for ``num_gens`` rows (the packed pick): a slice of the persistent per-device buffer,
    zero between draws (each row's last chunk CTA clears its word), or None when no buffer can be allocated here
    (inside a capture before the first eager block; the scan pick then runs)."""
    buf = _PACKED.get(device)
    if (buf is None or buf.numel() < num_gens) and not torch.cuda.is_current_stream_capturing():
        buf = torch.zeros(max(num_gens, _ARRIVALS_MIN), dtype=torch.int64, device=device)
        _PACKED[device] = buf
    if buf is not None and buf.numel() >= num_gens:
        return buf[:num_gens]
    return None


def outside_contract(
    logits: torch.Tensor,
    anchors: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    draft_probs: Optional[torch.Tensor],
    slot_ids: torch.Tensor,
) -> Optional[str]:
    """Why the ops do not take these operands, or None: contiguous bf16 / fp32 CUDA logits [gens, K, vocab >= 1]; bf16 /
    fp32 w1 / w2 of one dtype; int32 / int64 anchors; int64 seeds, offsets and slot ids; fp32 temperatures; an fp32
    3-D draft_probs with a unit last stride, or none."""
    if ops() is None:
        return "off (TRTLLM_M31_DISABLE_NATIVE_MARKOV_SAMPLING=1) or the ops are not built"
    if (
        logits.dim() != 3
        or logits.dtype not in _FLOAT
        or not logits.is_cuda
        or not logits.is_contiguous()
    ):
        return f"logits {logits.dtype} {tuple(logits.shape)}"
    vocab = logits.shape[2]
    if not 1 <= vocab < 2**31 or (vocab + BLOCK - 1) // BLOCK > 65535:
        return f"vocab {vocab}"
    if (
        markov_w1.dim() != 2
        or markov_w2.dim() != 2
        or markov_w1.dtype not in _FLOAT
        or markov_w2.dtype != markov_w1.dtype
        or markov_w1.stride(1) != 1
    ):
        return f"markov_w1 {markov_w1.dtype} / markov_w2 {markov_w2.dtype}"
    if anchors.dtype not in (torch.int32, torch.int64):
        return f"anchors {anchors.dtype}"
    if any(t.dtype != torch.int64 for t in (seeds, offsets, slot_ids)):
        return f"seeds {seeds.dtype} / offsets {offsets.dtype} / slots {slot_ids.dtype}"
    if temperatures.dtype != torch.float32:
        return f"temperatures {temperatures.dtype}"
    if draft_probs is not None and (
        draft_probs.dtype != torch.float32 or draft_probs.dim() != 3 or draft_probs.stride(2) != 1
    ):
        return f"draft_probs {draft_probs.dtype} {tuple(draft_probs.shape)}"
    return None


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = _SIDE.get(index)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _SIDE[index] = stream
    return stream


def prestart(anchors: torch.Tensor, markov_w1: torch.Tensor, markov_w2: torch.Tensor) -> bool:
    """Run the anchor pick and position 0's Markov GEMM (``F.linear(w1[anchor], w2)``) on a side
    stream that forks from the current stream here; ``sample_markov_block`` with the same operands waits for it and
    starts at the first draw. Returns whether it forked (ops not built or operands outside the contract: no)."""
    join_early()
    if ops() is None:
        return False
    if (
        anchors.dim() != 1
        or anchors.dtype not in (torch.int32, torch.int64)
        or not anchors.is_cuda
        or not anchors.is_contiguous()
        or markov_w1.dim() != 2
        or markov_w2.dim() != 2
        or markov_w1.dtype not in _FLOAT
        or markov_w2.dtype != markov_w1.dtype
        or markov_w1.stride(1) != 1
        or markov_w2.shape[1] != markov_w1.shape[1]
        or anchors.device != markov_w1.device
        or anchors.device != markov_w2.device
    ):
        return False
    vocab = int(markov_w2.shape[0])
    num_chunks = (vocab + BLOCK - 1) // BLOCK
    if not 1 <= vocab < 2**31 or num_chunks > 65535 or anchors.numel() == 0:
        return False
    pick = ops()[0]
    device = anchors.device
    main = torch.cuda.current_stream(device)
    side = _side_stream(device)
    side.wait_stream(main)
    num_gens = int(anchors.shape[0])
    with torch.cuda.stream(side):
        emb0 = torch.empty(num_gens, int(markov_w1.shape[1]), dtype=markov_w1.dtype, device=device)
        keys = torch.empty(num_gens, 1, dtype=torch.float32, device=device)
        idx = torch.empty(num_gens, 1, dtype=torch.int32, device=device)
        toks = torch.empty(num_gens, 1, dtype=torch.int32, device=device)
        # fromDraw False: the pick reads only the anchors and w1 (keys / indices / tokens are not touched).
        pick(keys, idx, toks, anchors, 0, 1, markov_w1, emb0, vocab, num_chunks, False, False)
        bias0 = F.linear(emb0, markov_w2)
        done = torch.cuda.Event()
        done.record(side)
    _EARLY[device] = (anchors, markov_w1, markov_w2, emb0, bias0, done)
    return True


def join_early(device: Optional[torch.device] = None) -> None:
    """Join and drop a prestart nothing consumed (every device's when ``device`` is None); with ``device`` None also
    join the side-stream proposals of the blocks drawn since the last join."""
    for dev in [device] if device is not None else list(_EARLY):
        entry = _EARLY.pop(dev, None)
        if entry is not None:
            torch.cuda.current_stream(dev).wait_event(entry[5])
    if device is None:
        for dev in list(_TAIL):
            torch.cuda.current_stream(dev).wait_event(_TAIL.pop(dev))


def _take_early(anchors, markov_w1, markov_w2, vocab: int):
    """The pending prestart for these operands (joined into the current stream): (emb0, bias0), else None."""
    entry = _EARLY.get(anchors.device)
    if entry is None:
        return None
    a, w1, w2, emb0, bias0, done = entry
    if (
        a is not anchors
        or w1 is not markov_w1
        or w2 is not markov_w2
        or int(bias0.shape[1]) != vocab
    ):
        return None
    del _EARLY[anchors.device]
    main = torch.cuda.current_stream(anchors.device)
    main.wait_event(done)
    emb0.record_stream(main)
    bias0.record_stream(main)
    return emb0, bias0


def sample_markov_block(
    logits: torch.Tensor,
    anchors: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    offset_step: int,
    draft_probs: Optional[torch.Tensor],
    slot_ids: torch.Tensor,
    padding_slot: int,
) -> Optional[torch.Tensor]:
    """Draw the ``[num_gens, K]`` int32 block from contiguous ``[num_gens, K, vocab]`` base ``logits`` (read only), or
    None outside the contract. Position k draws at Philox offset ``offsets + k * offset_step``; ``q_k`` goes to
    ``draft_probs[slot_ids, k, :vocab]`` unless ``draft_probs`` is None. No host synchronization."""
    if (
        outside_contract(
            logits,
            anchors,
            markov_w1,
            markov_w2,
            temperatures,
            seeds,
            offsets,
            draft_probs,
            slot_ids,
        )
        is not None
    ):
        return None
    pick, draw, proposal = ops()
    num_gens, num_pos, vocab = logits.shape
    rank = markov_w1.shape[1]
    num_chunks = (vocab + BLOCK - 1) // BLOCK
    device = logits.device
    tokens = torch.empty(num_gens, num_pos, dtype=torch.int32, device=device)
    emb = torch.empty(num_gens, rank, dtype=markov_w1.dtype, device=device)
    keys = torch.empty(num_gens, num_chunks, dtype=torch.float32, device=device)
    indices = torch.empty(num_gens, num_chunks, dtype=torch.int32, device=device)
    run_max = torch.empty(num_gens, num_pos, num_chunks, dtype=torch.float32, device=device)
    run_sum = torch.empty_like(run_max)
    # The biased logits the draws scale, kept in float32 for the proposal kernel to recompute exactly.
    biased = torch.empty(num_gens, num_pos, vocab, dtype=torch.float32, device=device)
    # The fused pick's per-row arrival counters: zero on entry, reset by each row's last chunk CTA.
    arrivals = _arrivals(num_gens, device)
    packed = _packed(num_gens, device)
    draw_pdl = packed is not None
    extra = {"packed": packed} if packed is not None else {}
    early = _take_early(anchors, markov_w1, markov_w2, vocab)
    if early is None:
        join_early(device)
        pick(
            keys,
            indices,
            tokens,
            anchors.contiguous(),
            0,
            num_pos,
            markov_w1,
            emb,
            vocab,
            num_chunks,
            False,
            True,
        )
    else:
        _log_once("pos0", f"early position 0 taken (at {num_gens} rows): the anchor pick and position 0's GEMM "
                  "ran beside the drafter")  # fmt: skip
    for k in range(num_pos):
        bias = early[1] if k == 0 and early is not None else F.linear(emb, markov_w2)
        draw(
            logits, biased, bias, temperatures, seeds, offsets, slot_ids, keys, indices, run_max, run_sum,
            k, num_pos, offset_step, padding_slot, vocab, num_chunks, arrivals, tokens, markov_w1, emb,
            draw_pdl and not (k == 0 and early is not None), **extra,
        )  # fmt: skip
    if draft_probs is not None:
        side = None
        if early is not None:
            # The proposals are read only by the next step's verify; they run on the side stream
            # beside the block's bookkeeping kernels and the side stream joins at the worker's post hook.
            main = torch.cuda.current_stream(device)
            side = _side_stream(device)
            side.wait_stream(main)
            for t in (biased, temperatures, run_max, run_sum, slot_ids, draft_probs):
                t.record_stream(side)
        with torch.cuda.stream(side) if side is not None else _nullcontext():
            proposal(
                biased,
                temperatures,
                run_max,
                run_sum,
                slot_ids,
                draft_probs,
                vocab,
                num_chunks,
                num_pos,
                side is None,
            )
        if side is not None:
            done = torch.cuda.Event()
            done.record(side)
            _TAIL[device] = done
            _log_once("proposal_side", "the proposals run beside the block's bookkeeping")
    return tokens
