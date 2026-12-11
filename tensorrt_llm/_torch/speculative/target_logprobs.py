# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target-model logprobs of the tokens a one-model speculative step emits.

For request ``b`` and emitted position ``j`` the score is

    (logit[row(b, j), token(b, j)] - max) / T  -  log(sum exp((logit[row(b, j), :] - max) / T))

with ``T = 1`` for ``LogprobMode.RAW`` and the request temperature for ``PROCESSED``. Row ``j`` is the target
distribution given the first ``j`` emitted tokens, so the same expression scores an accepted draft, the token
that replaces a rejected draft, and the bonus token: each is marginally a draw from that target row. The
softmax runs on the raw logits and only differences are scaled, so the most likely token scores exactly
``-log(#ties)`` at any temperature.

The scores come from one fused launch (two when a few rows must be split over the vocabulary to fill the GPU):

* one online-softmax pass reads every needed logits row exactly once, so nothing is materialised;
* a request that does not ask (divisor 0) or a position past ``new_tokens_lens`` exits before it touches the
  logits;
* shapes are static (``B * width`` programs), there is no host synchronisation, and the launch is CUDA-graph safe.
  The per-step counts are runtime arguments, so a new batch shape does not compile a new kernel.

Layout of the logits rows: context requests first, one row each; then ``width = draft_len + 1`` rows per
generation request.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

UNAVAILABLE_KEY = "target_logprobs_unavailable"
"""str: key of the worker outputs under which a step records why it published no scores."""

OUTPUT_KEY = "target_logprobs"
"""str: key of the worker outputs under which the model publishes the scores, ``[B, width]`` fp32."""

_BLOCK = 4096
_NUM_WARPS = 8
# A row is split over the vocabulary only while each part still has about this many entries to read.
_MIN_PART = 16384
_MAX_SPLITS = 32
_FLT_MAX = 3.4028234663852886e38
# Counts that change every step stay out of the kernels' specialization key (no recompilation per batch shape).
_RUNTIME_ARGS = ["num_contexts", "width", "tokens_stride", "splits"]


@triton.jit
def _row_of(b, j, num_contexts, width):
    # Context requests own one row each, generation requests ``width`` rows after them.
    return tl.where(
        b < num_contexts,
        b,
        num_contexts + (b - num_contexts) * width + j,
    ).to(tl.int64)


@triton.jit
def _scale_of(divisor):
    # 1 / divisor, kept finite so a vanishing temperature cannot produce inf * 0.
    return tl.minimum(1.0 / divisor, 3.4028234663852886e38)


@triton.jit
def _online_softmax_part(
    logits_ptr,
    row,
    stride,
    start,
    stop,
    inv_t,
    BLOCK: tl.constexpr,
):
    """Raw running max ``m`` and ``sum exp((x - m) * inv_t)`` of ``logits[row, start:stop]``."""
    row_ptr = logits_ptr + row * stride
    offsets = tl.arange(0, BLOCK)
    run_max = tl.full((BLOCK,), float("-inf"), tl.float32)
    run_sum = tl.zeros((BLOCK,), tl.float32)
    for base in range(start, stop, BLOCK):
        idx = base + offsets
        x = tl.load(row_ptr + idx, mask=idx < stop, other=float("-inf")).to(tl.float32)
        new_max = tl.maximum(run_max, x)
        # An all -inf lane (guided-decoding mask) must not turn exp(-inf - -inf) into NaN.
        safe = tl.where(new_max == float("-inf"), 0.0, new_max)
        run_sum = run_sum * tl.exp((run_max - safe) * inv_t) + tl.exp((x - safe) * inv_t)
        run_max = new_max
    part_max = tl.max(run_max, axis=0)
    safe_max = tl.where(part_max == float("-inf"), 0.0, part_max)
    part_sum = tl.sum(run_sum * tl.exp((run_max - safe_max) * inv_t), axis=0)
    return part_max, part_sum


@triton.jit(do_not_specialize=_RUNTIME_ARGS)
def _target_logprob_kernel(
    out_ptr,  # [B, width] fp32
    part_max_ptr,  # [B * width, splits] fp32 (unused when splits == 1)
    part_sum_ptr,
    logits_ptr,  # [rows, V]
    stride,
    tokens_ptr,  # [B, tokens_stride] emitted tokens
    tokens_stride,
    lens_ptr,  # [B] number of emitted tokens
    divisor_ptr,  # [B] 0 = no logprob requested
    num_contexts,
    width,
    vocab,
    splits,
    part,  # vocabulary entries per split, a multiple of BLOCK
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    b = pid // width
    j = pid % width
    divisor = tl.load(divisor_ptr + b)
    active = (divisor != 0.0) & (j < tl.load(lens_ptr + b))
    if not active:
        if splits == 1:
            tl.store(out_ptr + pid, 0.0)
        return
    inv_t = _scale_of(divisor)
    row = _row_of(b, j, num_contexts, width)
    start = split * part
    stop = tl.minimum(start + part, vocab)
    part_max, part_sum = _online_softmax_part(logits_ptr, row, stride, start, stop, inv_t, BLOCK)
    if splits == 1:
        token = tl.load(tokens_ptr + b * tokens_stride + j).to(tl.int64)
        logit = tl.load(logits_ptr + row * stride + token).to(tl.float32)
        safe_max = tl.where(part_max == float("-inf"), 0.0, part_max)
        # A fully masked row (every logit -inf) has no distribution: score 0.
        score = (logit - safe_max) * inv_t - tl.log(part_sum)
        tl.store(out_ptr + pid, tl.where(part_sum > 0, score, 0.0))
    else:
        tl.store(part_max_ptr + pid * splits + split, part_max)
        tl.store(part_sum_ptr + pid * splits + split, part_sum)


@triton.jit(do_not_specialize=_RUNTIME_ARGS)
def _combine_kernel(
    out_ptr,
    part_max_ptr,
    part_sum_ptr,
    logits_ptr,
    stride,
    tokens_ptr,
    tokens_stride,
    lens_ptr,
    divisor_ptr,
    num_contexts,
    width,
    splits,
    MAX_SPLITS: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // width
    j = pid % width
    divisor = tl.load(divisor_ptr + b)
    active = (divisor != 0.0) & (j < tl.load(lens_ptr + b))
    if not active:
        tl.store(out_ptr + pid, 0.0)
        return
    inv_t = _scale_of(divisor)
    parts = tl.arange(0, MAX_SPLITS)
    in_range = parts < splits
    part_max = tl.load(part_max_ptr + pid * splits + parts, mask=in_range, other=float("-inf"))
    part_sum = tl.load(part_sum_ptr + pid * splits + parts, mask=in_range, other=0.0)
    max_all = tl.max(part_max, axis=0)
    safe = tl.where(max_all == float("-inf"), 0.0, max_all)
    total = tl.sum(part_sum * tl.exp((part_max - safe) * inv_t), axis=0)
    row = _row_of(b, j, num_contexts, width)
    token = tl.load(tokens_ptr + b * tokens_stride + j).to(tl.int64)
    logit = tl.load(logits_ptr + row * stride + token).to(tl.float32)
    score = (logit - safe) * inv_t - tl.log(total)
    tl.store(out_ptr + pid, tl.where(total > 0, score, 0.0))


def _num_splits(programs: int, vocab: int, device: torch.device) -> int:
    """Vocabulary parts per row: enough programs to fill the GPU, each part still long enough to stream."""
    from ..attention.backends.fmha.utils import get_multi_processor_count_for_device

    want = triton.cdiv(
        4 * get_multi_processor_count_for_device(device.index or 0), max(programs, 1)
    )
    cap = max(1, vocab // _MIN_PART)
    return min(
        triton.next_power_of_2(want), triton.next_power_of_2(cap) if cap > 1 else 1, _MAX_SPLITS
    )


def target_logprobs(
    logits: torch.Tensor,
    new_tokens: torch.Tensor,
    new_tokens_lens: torch.Tensor,
    divisors: torch.Tensor,
    *,
    num_contexts: int,
    width: int,
) -> torch.Tensor:
    """Logprobs of the emitted tokens under the target logits.

    Args:
        logits: ``[rows, vocab]`` target logits (bf16 or fp32, row stride arbitrary, last dim contiguous).
        new_tokens: ``[B, >= width]`` emitted tokens; only the first ``new_tokens_lens[b]`` are read.
        new_tokens_lens: ``[B]`` number of emitted tokens per request.
        divisors: ``[B]`` fp32. ``0`` skips the request; ``1`` is RAW, the request temperature PROCESSED.
        num_contexts: leading requests that own one logits row (context requests).
        width: ``draft_len + 1``, the output columns and the rows per generation request.

    Returns:
        ``[B, width]`` fp32. Entries of skipped requests and positions past ``new_tokens_lens`` are 0.
    """
    if logits.dim() != 2 or logits.stride(-1) != 1:
        raise ValueError("logits must be [rows, vocab] with a contiguous last dimension")
    batch = new_tokens_lens.shape[0]
    vocab = logits.shape[1]
    if new_tokens.dim() != 2 or new_tokens.shape[0] != batch or new_tokens.shape[1] < width:
        raise ValueError("new_tokens must be [B, >= width]")
    if divisors.shape[0] < batch:
        raise ValueError("one divisor per request is required")
    out = torch.empty((batch, width), dtype=torch.float32, device=logits.device)
    programs = batch * width
    if programs == 0:
        return out
    splits = _num_splits(programs, vocab, logits.device)
    # Whole BLOCK tiles per part keep every part's start aligned for vectorized loads.
    part = triton.cdiv(triton.cdiv(vocab, splits), _BLOCK) * _BLOCK
    part_max = part_sum = out
    if splits > 1:
        part_max = torch.empty((programs, splits), dtype=torch.float32, device=logits.device)
        part_sum = torch.empty_like(part_max)
    _target_logprob_kernel[(programs, splits)](
        out,
        part_max,
        part_sum,
        logits,
        logits.stride(0),
        new_tokens,
        new_tokens.stride(0),
        new_tokens_lens,
        divisors,
        num_contexts,
        width,
        vocab,
        splits,
        part,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )
    if splits > 1:
        _combine_kernel[(programs,)](
            out,
            part_max,
            part_sum,
            logits,
            logits.stride(0),
            new_tokens,
            new_tokens.stride(0),
            new_tokens_lens,
            divisors,
            num_contexts,
            width,
            splits,
            MAX_SPLITS=_MAX_SPLITS,
            num_warps=1,
        )
    return out


def _unavailable(outputs: dict, reason: str) -> None:
    """Record why a step's emitted tokens are not scored (the sampler ends a request that asks and names the
    reason) and say so once."""
    outputs[UNAVAILABLE_KEY] = reason
    logger.warning_once(
        f"target logprobs are not available for this speculative step: {reason}",
        key=("spec_target_logprobs", reason),
    )


def publish_target_logprobs(
    outputs: dict, logits: object, spec_metadata: object, num_contexts: int | None
) -> None:
    """Publish the target logprob of every emitted token as ``outputs[OUTPUT_KEY]``.

    Called by ``SpecWorkerBase.forward`` after the worker has accepted tokens, so it covers every worker and every
    model through one launch. The scores read the dense ``[rows, vocab]`` target logits the worker verified. Nothing
    is published for a layout this cannot read (ragged windows, tree rows, logits that are vocabulary shards, such
    as a bound DFlash head hands over); the sampler then ends a request that asks.

    A step that cannot hold a logprob request publishes nothing and launches nothing: no divisors, a graph
    variant that never serves one (greedy or temperature-only), or an eager step whose scan found none. Every
    condition is static for a captured graph; a capture step still publishes so its graph scores.

    Args:
        outputs: The worker outputs; ``new_tokens`` ``[B, width]`` and ``new_tokens_lens`` ``[B]`` are read.
        logits: The target logits the worker was given: a ``[rows, vocab]`` tensor; anything else is not scored.
        spec_metadata: The step's speculative metadata, which owns the per-request divisors.
        num_contexts: Context requests of the batch, read from the attention metadata before the worker ran.
    """
    if spec_metadata is None or spec_metadata.request_logprob_divisors is None:
        return
    if not spec_metadata.can_hold_logprob_request:
        return
    if not spec_metadata.is_cuda_graph and not spec_metadata.has_logprob_request:
        return
    divisors = spec_metadata.request_logprob_divisors
    if spec_metadata.is_ragged_verify:
        return _unavailable(outputs, "ragged verification windows are not supported")
    if isinstance(logits, torch.Tensor) and not outputs.get("logits_vocab_shard"):
        local = logits
    else:
        return _unavailable(
            outputs, "the target logits are absent or are vocabulary shards, which are not scored"
        )
    if local.dim() != 2:
        return _unavailable(outputs, "the target logits are not a [rows, vocab] matrix")
    new_tokens = outputs["new_tokens"]
    new_tokens_lens = outputs["new_tokens_lens"]
    batch, width = new_tokens_lens.shape[0], new_tokens.shape[1]
    # One row per context request and ``width`` rows per generation request; a layout that differs is not scored.
    if (
        num_contexts is None
        or not 0 <= num_contexts <= batch
        or local.shape[0] != num_contexts + (batch - num_contexts) * width
        or batch > divisors.numel()
    ):
        return _unavailable(
            outputs,
            "the target logits do not have one row per context request and `width` per generation request",
        )
    outputs[OUTPUT_KEY] = target_logprobs(
        local,
        new_tokens,
        new_tokens_lens,
        divisors[:batch],
        num_contexts=num_contexts,
        width=width,
    )
