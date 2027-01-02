# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-CTA top-p sampling of the speculative sampler on SM90.

With rejection sampling, every step of the speculative sampler draws each draft token together
with its proposal distribution q and computes the target distribution p of the verified rows,
through the fused sampling op (`pyexecutor/sampler/ops/custom.py`). At a few rows and a 262272
vocabulary that op gives each row one CTA for its final pass, so the GPU idles through most of
it. `fast_topp_sm90` computes that distribution, up to the differences below, with each row
spread over 129 CTAs. `FastTopPSampler` calls it with the arguments of the fused op.

What it shares with the fused op: temperature (1 / T; a greedy row, temperature at or below the
threshold in FP32, is the one-hot of its argmax, the lowest index among equal maxima), then
min-p (a fraction of the maximum weight), top-k (by count, every tie at the k-th weight kept),
top-p over the survivors (the largest weight whose mass and everything above exceed top_p times
the surviving mass; every tie at it kept), the same disable spellings, and probabilities that
are the kept weights renormalized. A token's weight is 2**e with the exponent
e = (x / T - max) * log2(e), each step rounded to FP32, as the fused op's `__expf` computes it.
The token and the probabilities of one call come from the same kept weights. Random draws are a
function of the row's own (seed, offset) when those are per row, and of the shared pair and the
row index otherwise.

Where it differs: the filters compare exponents, not FP32 weights, so two tokens tie when their
exponents are equal. The fused op compares the approximate weights `__expf` gives, which can
also tie two neighboring exponents. At logits 0 and -2**-26 and a top-k of 1, this op keeps the
first token alone, and the fused op can keep both. min-p keeps the exponents of at least
log2(min_p), rounded to FP32. Masses are fixed-point integers (`fixed_point_scale`). The kernels
sum them exactly and compare them exactly with their targets, so the result is bit for bit the
same on every rank, stream and CTA schedule. The masses round: a weight below half a unit of that
scale (2**-44 of the maximum at vocabulary 262272) gets probability 0, at most 1.5e-8 of a row's
mass. The top-p target is the FP64 product of top_p and the integer total, truncated, and a draw
takes a uniform value on a grid of 2**-52. The draws come from Triton's Philox, not curand: the
same (seed, offset) can produce a different token than the fused op. A negative top_p (rejected
by SamplingParams) keeps the maximal tokens; the fused op keeps all.

A sampled row whose logits are all -inf has no weight. This op and its reference then give the
one-hot of the row's argmax, the lowest index among equal maxima. The fused op computes such a
row otherwise: its mass stays zero, and it multiplies the zero weights by the reciprocal of that
mass.

This op and its reference take a NaN logit as -inf. The fused op passes a NaN logit to its
online softmax. The total mass of the row then becomes NaN, and the argmax of a greedy row can
differ from this op's. On a sampled row, a +inf logit is the maximum, and every exponent of the
row is then NaN or -inf. Such a row has no weight, and this op and its reference give the
one-hot of its argmax, the first +inf logit. If the row has no NaN, the fused op also takes +inf
as the maximum. It then gives a +inf logit the weight `__expf(+inf - +inf)`, which is NaN.

`exact_probs` is the exponent-based FP64 reference of this op, not a reference of the fused op.
On rows whose logits are finite or -inf, with at least one finite, the known differences from
the fused op are the following. The filters compare FP32 exponents, and min-p compares them with
log2(min_p) rounded to FP32. The fused op compares its `__expf` weights, and min-p compares them
with min_p itself. So one of them can keep a tied token, or a token at the min-p boundary, that
the other drops. The masses round differently, and the top-p cut can differ. So can the argmax of
a greedy row whose largest logit is -FLT_MAX, the lowest finite FP32 value. The fused op starts
each running maximum at -FLT_MAX with the first index of its split. A tie keeps the earlier
entry, so the fused op returns token 0 for such a row.

At a top-p cut the kernels and the reference (`exact_probs`) can keep different tokens. The
kernels sum FP32 weights in fixed point, and the reference sums FP64 weights. Two weights that
differ by less than an FP32 unit can thus be equal in the kernels only. At logits 0 and -2**-26,
T = 1 and top_p 0.5, the FP64 weights keep the first token alone. FP32 rounds both weights to 1,
so the kernels can keep both tokens at 0.5 each. A probability at a cut can thus differ from the
reference's by much more than the rounding of a weight.
"""

from __future__ import annotations

import math

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.sampling.fast_topp_sm90 import (
    fast_topp_final_kernel,
    fast_topp_hist_kernel,
    fast_topp_sample_kernel,
    fast_topp_stats_kernel,
)
from ..spans import plain_bits, spans_apart

__all__ = [
    "MAX_ROWS",
    "MAX_ROW_STRIDE",
    "MAX_VOCAB",
    "MIN_VOCAB",
    "FastTopPSampler",
    "FastTopPWorkspace",
    "exact_probs",
    "exact_probs_cuts",
    "fast_topp_sm90",
    "fixed_point_scale",
    "supports",
]

#: Logits a program reads: one chunk per CTA.
BLOCK = 2048
#: Chunks a row may have; the vocabulary limit is MAX_CHUNKS * BLOCK.
MAX_CHUNKS = 256
MAX_VOCAB = MAX_CHUNKS * BLOCK
#: Below this vocabulary the fused op's single-CTA rows are short already: the sampler declines.
MIN_VOCAB = 32768
#: Rows of one call: the fused op's multi-CTA bound. The verify rows of more requests take the
#: fused op.
MAX_ROWS = 32
#: Elements between the logits rows: the deployed vocabulary, padded, is far below it.
MAX_ROW_STRIDE = 2**20
#: The largest magnitude of a sampled row's scaled logit: one binade below the FP32 maximum.
MAX_SCALED_LOGIT = 2.0**127
#: log2(e); the FP32 multiply of the exponent rounds it as the kernels do.
_LOG2E = 1.4426950408889634
_N_BINS = 256
_N_STRIPES = 4
_N_PASSES = 8
_N_SLOTS = _N_PASSES + 1
_HIST = _N_PASSES * _N_STRIPES * _N_BINS
_ZERO = 64
_WARPS = 4
_LOGIT_DTYPES = (torch.float32, torch.bfloat16)


def fixed_point_scale(vocab: int) -> float:
    """2**s with s = 62 - ceil(log2(vocab)): a row of weights at most 1 sums below 2**62."""
    return float(2 ** (62 - max(vocab - 1, 1).bit_length()))


class FastTopPWorkspace:
    """Scratch of `fast_topp_sm90` on one device, allocated once at load.

    A call leaves nothing in it that the next call reads: the first launch of a call clears the
    histograms the later ones accumulate into, and every other buffer is written before it is
    read. Calls on one device are therefore safe in any order as long as they are stream
    ordered (the sampler runs on the model's stream; CUDA graphs replay on it), and every CUDA
    graph may capture the same workspace.
    """

    def __init__(self, device: torch.device, max_rows: int = MAX_ROWS) -> None:
        def buf(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.max_rows = max_rows
        self.chunk_max = buf(max_rows, MAX_CHUNKS, dtype=torch.float32)
        self.chunk_arg = buf(max_rows, MAX_CHUNKS, dtype=torch.int32)
        self.chunk_kept = buf(max_rows, MAX_CHUNKS, dtype=torch.int64)
        self.row_max = buf(max_rows, dtype=torch.float32)
        self.row_arg = buf(max_rows, dtype=torch.int32)
        self.hist_mass = buf(max_rows, _HIST, dtype=torch.int64)
        self.hist_cnt = buf(max_rows, _HIST, dtype=torch.int32)
        self.st32 = buf(max_rows, _N_SLOTS, 8, dtype=torch.int32)
        self.st64 = buf(max_rows, _N_SLOTS, 8, dtype=torch.int64)


def _row_param(t: torch.Tensor | None, rows: int, dtype: torch.dtype, device) -> bool:
    return (
        t is not None
        and t.device == device
        and t.dtype == dtype
        and t.dim() == 1
        and t.shape[0] == rows
        and (rows == 1 or t.stride(0) == 1)
    )


def supports(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor | None,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor | None,
    seed: torch.Tensor | None,
    offset: torch.Tensor | None,
    workspace: FastTopPWorkspace,
    need_tokens: bool,
) -> bool:
    """Whether the op computes these inputs, from shapes, dtypes and devices alone (so every
    rank agrees, and a CUDA graph replays the choice of its capture): at most `MAX_ROWS` rows
    and the rows of the workspace, a vocabulary of `MIN_VOCAB` to `MAX_VOCAB`, logits of unit
    stride along the vocabulary, and dense per-row parameters, all on the workspace's device.
    When there is more than one row, the rows are at least a vocabulary and at most
    `MAX_ROW_STRIDE` elements apart. The kernels launch on the current CUDA device, which the
    caller makes that device."""
    if logits.dim() != 2 or logits.dtype not in _LOGIT_DTYPES or logits.device != workspace.device:
        return False
    rows, vocab = logits.shape
    if not (1 <= rows <= min(MAX_ROWS, workspace.max_rows) and MIN_VOCAB <= vocab <= MAX_VOCAB):
        return False
    if logits.stride(1) != 1 or (rows > 1 and not vocab <= logits.stride(0) <= MAX_ROW_STRIDE):
        return False
    dev = logits.device
    if not (
        _row_param(temperatures, rows, torch.float32, dev)
        and _row_param(top_ks, rows, torch.int32, dev)
        and _row_param(top_ps, rows, torch.float32, dev)
        and _row_param(min_ps, rows, torch.float32, dev)
    ):
        return False
    if need_tokens:
        for t in (seed, offset):
            if t is None or t.device != dev or t.dtype != torch.int64 or not t.is_contiguous():
                return False
        if seed.numel() != offset.numel() or seed.numel() not in (1, rows):
            return False
    return True


def _row_exponents(x: torch.Tensor, temp: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The FP32 exponents `e = (x / T - max) * log2(e)` of one row and their FP64 weights 2**e.

    Each step rounds to FP32 as in the kernels: the FP32 logit times the IEEE FP32 quotient
    1 / T, minus the row's maximum, times log2(e). The exponents select the kept tokens; the
    weights give the masses. -inf and NaN logits, and every logit of a row of -inf only, have
    exponent -inf and weight 0. A non-positive temperature above the greedy threshold scales
    by 1 / 1e-6, as the fused op does.
    """
    inv = torch.tensor(1.0) / torch.tensor(temp if temp > 0.0 else 1e-6, dtype=torch.float32)
    z = x.float() * inv.to(x.device)
    z = torch.where(torch.isnan(z), torch.full_like(z, float("-inf")), z)
    e = (z - z.max()) * torch.tensor(_LOG2E, dtype=torch.float32, device=x.device)
    e = torch.where(torch.isnan(e), torch.full_like(e, float("-inf")), e)
    return e, torch.exp2(e.double())


def _floor_exponent(min_p: float) -> float:
    """The smallest exponent min-p keeps: log2(min_p) rounded to FP32, -inf for min_p 0."""
    if min_p <= 0.0:
        return float("-inf")
    return float(torch.tensor(math.log2(min_p), dtype=torch.float64).float())


def exact_probs(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor | None,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor | None,
    greedy_threshold: float,
    top_p_scale: float = 1.0,
) -> torch.Tensor:
    """The exponent-based FP64 reference of this op: the filtered, renormalized distribution of
    each row. It agrees with the fused op up to the differences of the module docstring.

    A row is greedy when its temperature is at most the threshold in FP32, as in the kernels
    and the fused op. The exponents of a sampled row are rounded to FP32 as in the kernels
    (`_row_exponents`). min-p, top-k and top-p select by the exponents, so tokens of one
    exponent tie. top-p walks the exponents of the survivors from the largest down and sums the
    FP64 weights 2**e of each, and the probabilities are the kept weights renormalized.
    `top_p_scale` multiplies every row's top_p (tests bracket the knife edge of a top-p cut with
    it). Returns `[rows, vocab]` FP64 on the logits' device.
    """
    return exact_probs_cuts(
        logits, temperatures, top_ks, top_ps, min_ps, greedy_threshold, (top_p_scale,)
    )[0]


def exact_probs_cuts(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor | None,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor | None,
    greedy_threshold: float,
    top_p_scales: tuple[float, ...],
) -> list[torch.Tensor]:
    """`exact_probs` at each of `top_p_scales`, from one pass over the weights of each row."""
    rows, vocab = logits.shape
    outs = [
        torch.zeros((rows, vocab), dtype=torch.float64, device=logits.device) for _ in top_p_scales
    ]
    greedy = float(torch.tensor(greedy_threshold, dtype=torch.float32))
    for r in range(rows):
        x = logits[r].double()
        # The argmax of a greedy row or of a row that keeps no weight takes a NaN logit as -inf.
        top = int(torch.argmax(torch.where(torch.isnan(x), torch.full_like(x, float("-inf")), x)))
        temp = float(temperatures[r])
        if temp <= greedy:
            for out in outs:
                out[r, top] = 1.0
            continue
        e, w = _row_exponents(logits[r], temp)
        min_p = 0.0 if min_ps is None else float(min_ps[r])
        floor = min(max(min_p, 0.0), 1.0) if min_p == min_p else 0.0
        threshold = torch.tensor(_floor_exponent(floor), dtype=torch.float32, device=logits.device)
        top_k = 0 if top_ks is None else int(top_ks[r])
        if 0 < top_k < vocab:
            survivors = torch.sort(e[e >= threshold], descending=True).values
            if survivors.numel() >= top_k:
                threshold = torch.maximum(threshold, survivors[top_k - 1])
        survivors = e >= threshold
        top_p = float(top_ps[r])
        if top_p < 1.0:
            # The exponent levels of the survivors, largest first, and the FP64 mass of each.
            levels, level = torch.unique(e[survivors], sorted=True, return_inverse=True)
            mass = torch.zeros(levels.numel(), dtype=torch.float64, device=logits.device)
            mass = mass.index_add_(0, level, w[survivors]).flip(0)
            levels, total, running = levels.flip(0), float(mass.sum()), torch.cumsum(mass, 0)
        for out, scale in zip(outs, top_p_scales):
            selected = survivors
            if top_p < 1.0:
                fired = torch.nonzero(running > max(top_p * scale * total, 0.0))
                if fired.numel():
                    selected = survivors & (e >= levels[int(fired[0])])
            kept = torch.where(selected, w, torch.zeros_like(w))
            mass_kept = float(kept.sum())
            if mass_kept > 0.0:
                out[r] = kept / mass_kept
            else:
                out[r, top] = 1.0
    return outs


class FastTopPSm90(OpWrapper):
    """Exponent-based top-p sampling with the fused sampling op's arguments: tokens and filtered
    probabilities, one row over all its chunks. It differs from the fused op as the module
    docstring says."""

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one draft row at the deployed sampling: T=1, top_p 0.95, vocabulary 262272",
            spec=dict(rows=1, vocab=262272, temps=(1.0,), top_ps=(0.95,)),
        ),
        Cell(
            why="the five verify rows of one request with four drafts, T=1, top_p 0.95",
            spec=dict(rows=5, vocab=262272, temps=(1.0,), top_ps=(0.95,)),
        ),
        Cell(
            why="eight rows mixing greedy, T=0.6 and T=1 with top_p 0.5, 0.9, 0.95 and 1.0",
            spec=dict(rows=8, vocab=262272, temps=(0.0, 0.6, 1.0), top_ps=(0.5, 0.9, 0.95, 1.0)),
        ),
        Cell(
            why="32 rows, the op's row bound: every temperature with every top_p",
            spec=dict(rows=32, vocab=262272, temps=(0.0, 0.6, 1.0), top_ps=(0.5, 0.9, 0.95, 1.0)),
        ),
        Cell(
            why="a vocabulary with a 489-logit last chunk (not a multiple of 2048 nor of 256)",
            spec=dict(rows=3, vocab=33257, temps=(0.6, 1.0), top_ps=(0.9, 0.95, 1.0)),
        ),
        Cell(
            why="exactly tied logits across the top-p cut: every tie at the threshold is kept",
            spec=dict(rows=4, vocab=65536, temps=(1.0,), top_ps=(0.5, 0.9), logits="ties"),
        ),
        Cell(
            why="the fused op's other filters: top-k alone, top-p over 50 top-k survivors that "
            "hold part of the mass, min-p then top-p, min_p 1 with the INT32_MAX top-k disable",
            spec=dict(
                rows=4,
                vocab=40000,
                temps=(1.0, 1.0, 0.6, 1.0),
                top_ps=(1.0, 0.9, 0.95, 0.9),
                top_ks=(50, 50, 0, 2_147_483_647),
                min_ps=(0.0, 0.0, 0.05, 1.0),
            ),
        ),
        Cell(
            why="two logits 2**-24 apart, 4 below the maximum, have one FP32 exponent: a top-k of 2 "
            "keeps both, and so does a top_p of 0.975 that the FP64 masses cut between them",
            spec=dict(
                rows=2,
                vocab=40000,
                temps=(1.0,),
                top_ps=(1.0, 0.975),
                top_ks=(2, 0),
                logits="near tie",
            ),
        ),
        Cell(
            why="T = 3/16384 puts logits 24 and 24 + 2**-19 1/96 apart, and FP32 rounds the "
            "scaled logits 1/64 apart: the probabilities and a top_p 0.503 cut follow FP32",
            spec=dict(
                rows=2, vocab=32768, temps=(3 / 16384,), top_ps=(1.0, 0.503), logits="scaled tie"
            ),
        ),
        Cell(
            why="logits 0, -1.5 - 2**-22 and -1.5 - 3 * 2**-23 at T=1: FP32 rounds the last two "
            "to one exponent, so a top-k of 2 keeps all three",
            spec=dict(
                rows=1, vocab=32768, temps=(1.0,), top_ps=(1.0,), top_ks=(2,), logits="base-2 tie"
            ),
        ),
        Cell(
            why="temperatures 0.1 and the next FP32 value above it at a greedy threshold of 0.1: "
            "FP32 compares the first equal, so that row is greedy and the other is sampled",
            spec=dict(
                rows=2,
                vocab=32768,
                temps=(0.1, 0.10000001),
                top_ps=(1.0,),
                greedy_threshold=0.1,
                logits="two maxima",
            ),
        ),
        Cell(
            why="padding rows as the sampler hands them over: zeroed and one-hot logits",
            spec=dict(rows=2, vocab=262272, temps=(1.0,), top_ps=(0.95,), logits="padding"),
        ),
        Cell(
            why="banned (-inf) and NaN logits, a row of -inf only, a greedy row with a NaN, and a "
            "greedy row of -inf with a NaN at index 0",
            spec=dict(
                rows=5,
                vocab=40000,
                temps=(1.0, 1.0, 1.0, 0.0, 0.0),
                top_ps=(0.9,),
                logits="nonfinite",
            ),
        ),
        Cell(
            why="BF16 logits straight from the output head",
            spec=dict(rows=2, vocab=262272, temps=(1.0,), top_ps=(0.95,), dtype="bfloat16"),
        ),
        Cell(
            why="logits 0 and -2**-26 at T=1 and top_p 0.5: the FP64 weights cut after the first, "
            "and FP32 weights that round both to 1 can keep both",
            spec=dict(rows=1, vocab=32768, temps=(1.0,), top_ps=(0.5,), logits="cutoff"),
        ),
        Cell(
            why="logits 0 and -2**-26 at T=1 and a top-k of 1: their FP32 exponents differ, so the "
            "op keeps the first alone where the fused op's __expf weights can tie both",
            spec=dict(
                rows=1, vocab=32768, temps=(1.0,), top_ps=(1.0,), top_ks=(1,), logits="top-k tie"
            ),
        ),
    )

    note = """
    Triton, eleven launches per call (ten without tokens), each over (rows, chunks of 2048)
    except the per-row draw. `FastTopPSampler.warm_up` compiles the variants for dense logits
    of the deployed vocabulary in new, aligned tensors. Triton specializes each pointer on its
    16-byte alignment. Logits, filters or Philox state at another alignment, or logits of
    another row stride, as `supports` admits them, can compile again on their first call, which
    a CUDA graph capture must not contain. Scratch is the caller's `FastTopPWorkspace`,
    allocated at load; the op allocates only its outputs, on the current stream, and reads
    nothing back to the host. Fixed launch configuration, no autotuning.

    `supports` admits the deployment domain from shapes alone. A launch is then at most 32 rows
    by 256 chunks, and every offset into the workspace is below 2**18. `is_valid` further
    requires a workspace that shares no byte with an input, since the kernels write it while
    they read the inputs. It also requires sampled rows with a finite temperature that is not a
    positive subnormal, and finite logits that stay at most 2**127 in magnitude at 1 / T. The
    kernels scale in FP32, and a row whose scaled logits overflow has no weight. A sampled row
    of a temperature of at most 0 scales by 1 / 1e-6.
    """

    def __call__(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        seed: torch.Tensor | None,
        offset: torch.Tensor | None,
        greedy_threshold: float,
        workspace: FastTopPWorkspace,
        need_tokens: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Draw one token per row (when `need_tokens`) and return the filtered distribution.

        Args:
            logits: `[rows, vocab]` FP32 or BF16, unit stride along the vocabulary.
            temperatures, top_ps, min_ps: `[rows]` FP32; top_ks `[rows]` INT32 (the fused mode
                passes every filter as a per-row tensor; a disabled one holds its sentinel).
            seed, offset: INT64 Philox state with one entry or one per row (tokens only).
            greedy_threshold: rows at or below this temperature are greedy.
            workspace: the device's scratch (`FastTopPWorkspace`).
            need_tokens: draw tokens as well as computing the probabilities.

        Returns:
            `[rows]` INT32 tokens (None without `need_tokens`) and `[rows, vocab]` FP32 probs.
        """
        rows, vocab = logits.shape
        device = logits.device
        probs = torch.empty((rows, vocab), dtype=torch.float32, device=device)
        tokens = torch.empty((rows,), dtype=torch.int32, device=device) if need_tokens else None
        if rows == 0:
            return tokens, probs
        ws = workspace
        n_chunks = triton.cdiv(vocab, BLOCK)
        scale = fixed_point_scale(vocab)
        grid = (rows, n_chunks)
        stride = logits.stride(0)
        fast_topp_stats_kernel[grid](
            logits,
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            ws.chunk_max,
            ws.chunk_arg,
            ws.hist_mass,
            ws.hist_cnt,
            ws.st32,
            ws.st64,
            stride,
            vocab,
            n_chunks,
            float(greedy_threshold),
            BLOCK=BLOCK,
            MAX_CHUNKS=MAX_CHUNKS,
            N_SLOTS=_N_SLOTS,
            HIST=_HIST,
            ZERO=_ZERO,
            num_warps=_WARPS,
            enable_fp_fusion=False,
        )
        for pass_idx in range(1, _N_PASSES + 1):
            fast_topp_hist_kernel[grid](
                logits,
                temperatures,
                top_ps,
                ws.chunk_max,
                ws.chunk_arg,
                ws.row_max,
                ws.row_arg,
                ws.hist_mass,
                ws.hist_cnt,
                ws.st32,
                ws.st64,
                stride,
                vocab,
                n_chunks,
                PASS=pass_idx,
                FP_SCALE=scale,
                BLOCK=BLOCK,
                MAX_CHUNKS=MAX_CHUNKS,
                N_SLOTS=_N_SLOTS,
                N_PASSES=_N_PASSES,
                N_STRIPES=_N_STRIPES,
                N_BINS=_N_BINS,
                num_warps=_WARPS,
                enable_fp_fusion=False,
            )
        fast_topp_final_kernel[grid](
            logits,
            temperatures,
            top_ps,
            ws.row_max,
            ws.row_arg,
            ws.hist_mass,
            ws.hist_cnt,
            ws.st32,
            ws.st64,
            probs,
            ws.chunk_kept,
            stride,
            probs.stride(0),
            vocab,
            FP_SCALE=scale,
            NEED_TOKENS=need_tokens,
            BLOCK=BLOCK,
            MAX_CHUNKS=MAX_CHUNKS,
            N_SLOTS=_N_SLOTS,
            N_PASSES=_N_PASSES,
            N_STRIPES=_N_STRIPES,
            N_BINS=_N_BINS,
            num_warps=_WARPS,
            enable_fp_fusion=False,
        )
        if need_tokens:
            fast_topp_sample_kernel[(rows,)](
                logits,
                temperatures,
                ws.row_max,
                ws.row_arg,
                ws.st32,
                ws.st64,
                ws.chunk_kept,
                seed,
                offset,
                tokens,
                stride,
                vocab,
                n_chunks,
                PER_ROW_RNG=seed.numel() == rows,
                FP_SCALE=scale,
                BLOCK=BLOCK,
                MAX_CHUNKS=MAX_CHUNKS,
                N_SLOTS=_N_SLOTS,
                N_PASSES=_N_PASSES,
                num_warps=_WARPS,
                enable_fp_fusion=False,
            )
        return tokens, probs

    def reference(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        seed: torch.Tensor | None,
        offset: torch.Tensor | None,
        greedy_threshold: float,
        workspace: FastTopPWorkspace,
        need_tokens: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """`exact_probs` in FP64, and tokens drawn from it by torch.multinomial.

        The tokens come from another generator than the kernel's Philox stream: they follow
        this distribution, not the kernel's draws. At a top-p cut the kernel's distribution can
        keep other tokens (see the module docstring). As in the kernel, a row's draw depends on
        its own (seed, offset) when they are per row, and on the shared pair and the row index
        otherwise, so the reference is reproducible.
        """
        del workspace
        probs = exact_probs(logits, temperatures, top_ks, top_ps, min_ps, greedy_threshold)
        tokens = None
        if need_tokens:
            rows = logits.shape[0]
            per_row = seed.numel() == rows
            tokens = torch.empty((rows,), dtype=torch.int32, device=logits.device)
            for r in range(rows):
                i, index = (r, 0) if per_row else (0, r)
                gen = torch.Generator(device="cpu").manual_seed(
                    (int(seed.reshape(-1)[i]) * 1_000_003 + int(offset.reshape(-1)[i]) + index)
                    & 0x7FFF_FFFF_FFFF_FFFF
                )
                tokens[r] = int(torch.multinomial(probs[r].cpu(), 1, generator=gen))
        return tokens, probs.float()

    def is_valid(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        seed: torch.Tensor | None,
        offset: torch.Tensor | None,
        greedy_threshold: float,
        workspace: FastTopPWorkspace,
        need_tokens: bool,
    ) -> None:
        """Reject what `supports` declines, lazily negated or conjugated inputs and a workspace
        that shares a byte with an input. Also reject sampled rows with a temperature that is not
        finite or is a positive subnormal, or with finite logits that overflow at 1 / T."""
        if not supports(
            logits, temperatures, top_ks, top_ps, min_ps, seed, offset, workspace, need_tokens
        ):
            raise ValueError(
                "fast_topp_sm90 takes [rows <= min(MAX_ROWS, workspace.max_rows), "
                "MIN_VOCAB..MAX_VOCAB] FP32 or BF16 logits on the workspace's device with dense "
                "per-row parameters"
            )
        inputs = (logits, temperatures, top_ks, top_ps, min_ps, seed, offset)
        assert plain_bits(*inputs), (
            "fast_topp_sm90: the kernels read the stored bits: no negated or conjugated view"
        )
        ws = workspace
        scratch = (ws.chunk_max, ws.chunk_arg, ws.chunk_kept, ws.row_max, ws.row_arg)
        scratch += (ws.hist_mass, ws.hist_cnt, ws.st32, ws.st64)
        assert all(spans_apart(a, b) for a in scratch for b in inputs if b is not None), (
            "fast_topp_sm90: the workspace shares no byte with an input"
        )
        # The kernels scale a sampled row by 1 / T in FP32, a greedy row not at all. At T = +inf
        # they scale a finite logit to 0 and an infinite one to NaN. A row with no finite logit
        # then has no weight and falls back to the argmax of its scaled logits, all -inf. The
        # reference takes the argmax of its logits. The inverse of a positive subnormal T would
        # rest on how the FP32 division treats subnormals; a T of at most 0 scales by 1 / 1e-6.
        sampled = ~(temperatures <= greedy_threshold)
        assert bool(torch.isfinite(temperatures[sampled]).all()), (
            "fast_topp_sm90: a sampled row's temperature is finite"
        )
        subnormal = (temperatures > 0.0) & (temperatures < torch.finfo(torch.float32).tiny)
        assert not bool((sampled & subnormal).any()), (
            "fast_topp_sm90: a sampled row's temperature is not a positive subnormal"
        )
        inv_t = 1.0 / torch.where(temperatures > 0.0, temperatures, 1e-6)
        x = logits.double()
        scaled = torch.where(torch.isfinite(x), x.abs() * inv_t.double()[:, None], 0.0)
        assert bool((scaled[sampled] <= MAX_SCALED_LOGIT).all()), (
            "fast_topp_sm90: a sampled row's finite logits are at most 2**127 at 1 / T"
        )


fast_topp_sm90 = FastTopPSm90()


class FastTopPSampler:
    """`fast_topp_sm90` with the arguments of the fused sampling op.

    `sample_with_probs` takes the arguments and defaults of
    `fused_sample_from_logits_with_probs`, and `compute_probs` those of
    `fused_compute_probs_from_logits`. Each method returns None for inputs `supports` declines
    (more rows than the op or the workspace takes, another vocabulary or dtype, a filter tensor
    or the Philox state missing), and the caller then runs the fused op on them; that choice
    depends on shapes and dtypes only, so every rank makes the same one.
    """

    def __init__(self, device: torch.device, max_rows: int = MAX_ROWS) -> None:
        self.workspace = FastTopPWorkspace(device, max_rows)

    def sample_with_probs(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor | None,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor | None,
        *,
        seed: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
        greedy_threshold: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """A token per row and the distribution it was drawn from, or None."""
        ws = self.workspace
        if not supports(logits, temperatures, top_ks, top_ps, min_ps, seed, offset, ws, True):
            return None
        return fast_topp_sm90(
            logits, temperatures, top_ks, top_ps, min_ps, seed, offset, greedy_threshold, ws, True
        )

    def compute_probs(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor | None,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor | None,
        greedy_threshold: float = 0.0,
    ) -> torch.Tensor | None:
        """The filtered, renormalized distribution, or None."""
        ws = self.workspace
        if not supports(logits, temperatures, top_ks, top_ps, min_ps, None, None, ws, False):
            return None
        return fast_topp_sm90(
            logits, temperatures, top_ks, top_ps, min_ps, None, None, greedy_threshold, ws, False
        )[1]

    def warm_up(self, vocab: int) -> None:
        """Compile and load every kernel variant the sampler launches, on one- and two-row
        inputs of the deployed vocabulary.

        Run it at load, outside any CUDA graph capture: the first launch of a variant compiles
        it, and a capture must not. The variants are the two logits dtypes, the tokens and
        probabilities call with a shared or per-row Philox state, and the probabilities call.
        Row counts are the launch grid, so no row count needs a variant of its own. Triton also
        specializes each pointer on its 16-byte alignment, and the warm-up tensors are new and
        dense. A caller whose logits, filters or Philox state start at another alignment, or
        whose logits have another row stride, runs one such call before a capture.
        """
        if not MIN_VOCAB <= vocab <= MAX_VOCAB:
            return
        dev = self.workspace.device
        for dtype in _LOGIT_DTYPES:
            for rows in (1, 2):
                logits = torch.zeros((rows, vocab), dtype=dtype, device=dev)
                temps = torch.ones((rows,), dtype=torch.float32, device=dev)
                top_ks = torch.zeros((rows,), dtype=torch.int32, device=dev)
                top_ps = torch.full((rows,), 0.95, dtype=torch.float32, device=dev)
                min_ps = torch.zeros((rows,), dtype=torch.float32, device=dev)
                seed = torch.zeros((1,), dtype=torch.int64, device=dev)
                offset = torch.zeros((1,), dtype=torch.int64, device=dev)
                self.compute_probs(logits, temps, top_ks, top_ps, min_ps, greedy_threshold=0.0)
                self.sample_with_probs(
                    logits,
                    temps,
                    top_ks,
                    top_ps,
                    min_ps,
                    seed=seed,
                    offset=offset,
                    greedy_threshold=0.0,
                )
        torch.cuda.synchronize(dev)
