# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Log probabilities: the types the sampler produces and results report.

Also the prompt log probabilities the engine computes from context logits.
"""

from dataclasses import dataclass
from typing import NamedTuple, TypeAlias

import torch
import torch.nn.functional as F

__all__ = [
    "Logprob",
    "TokenLogprobs",
    "SimpleTokenLogprobs",
    "LogProbsResult",
    "reduce_prompt_logprobs",
    "prompt_logprobs_from_reduced",
    "compute_prompt_logprobs",
]


@dataclass(slots=True)
class Logprob:
    """Holds logprob and vocab rank for a token."""

    logprob: float
    rank: int | None = None


# List of token_id_to_Logprob dict for prompt or generation texts.
TokenLogprobs: TypeAlias = list[dict[int, Logprob]]


# Compact format: one logprob per token (the sampled token's logprob).
# Returned when `SamplingParams.{logprobs,prompt_logprobs}_simple_format` is set
# and the corresponding `logprobs` / `prompt_logprobs` is 0. Avoids the
# per-token `dict[int, Logprob]` allocation overhead of `TokenLogprobs`.
SimpleTokenLogprobs: TypeAlias = list[float]


class LogProbsResult(NamedTuple):
    """Optional prompt log probabilities computed post runtime."""

    prompt: TokenLogprobs | SimpleTokenLogprobs | None = None


_STREAMING_CUDA_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _reduce_prompt_logprobs_chunk_torch(
    logits: torch.Tensor,
    token_ids: list[int] | None,
    top_k: int,
    normalized: bool,
    target_only: bool = False,
) -> torch.Tensor:
    logprobs = logits.to(dtype=torch.float32)
    if not normalized:
        logprobs = F.log_softmax(logprobs, dim=-1)
    columns = []
    if token_ids is not None:
        targets = torch.tensor(token_ids, dtype=torch.int64, device=logprobs.device).unsqueeze(1)
        in_vocab = (targets >= 0) & (targets < logprobs.shape[-1])
        target_logprobs = logprobs.gather(1, targets.clamp(0, logprobs.shape[-1] - 1)).masked_fill(
            ~in_vocab, float("-inf")
        )
        if target_only:
            return target_logprobs.to(torch.float64).cpu()
        ranks = (logprobs > target_logprobs).sum(dim=1, keepdim=True) + 1
        columns += [target_logprobs, ranks]
    if top_k > 0:
        top_values, top_ids = torch.topk(logprobs, k=top_k, dim=-1)
        columns += [top_values, top_ids]
    if not columns:
        return torch.empty((logprobs.shape[0], 0), dtype=torch.float64)
    # FP64 holds FP32 logprobs and integer ranks/token ids exactly.
    return torch.cat([column.to(torch.float64) for column in columns], dim=1).cpu()


def _reduce_prompt_logprobs_cuda_streaming(
    logits: torch.Tensor,
    token_ids: list[int] | None,
    top_k: int,
    normalized: bool,
    target_only: bool = False,
) -> torch.Tensor:
    """Streaming CUDA reduction that never materializes a ``[rows, vocab]`` log-softmax buffer."""
    from tensorrt_llm._torch.pyexecutor.sampler.ops.triton import streaming_prompt_logprobs

    rows = logits.shape[0]
    if token_ids is None and top_k <= 0:
        return torch.empty((rows, 0), dtype=torch.float64)

    device = logits.device
    targets = (
        torch.tensor(token_ids, dtype=torch.int64, device=device) if token_ids is not None else None
    )
    # When only top-k is requested on already-normalized logprobs, skip the LSE scan.
    target_logprobs: torch.Tensor | None = None
    target_ranks: torch.Tensor | None = None
    row_max: torch.Tensor | None = None
    row_log_sum: torch.Tensor | None = None
    if targets is not None or not normalized:
        target_logprobs, target_ranks, row_max, row_log_sum = streaming_prompt_logprobs(
            logits, targets, normalized=normalized, compute_rank=not target_only
        )

    columns = []
    if target_only:
        assert target_logprobs is not None
        return target_logprobs.unsqueeze(1).to(torch.float64).cpu()
    if target_logprobs is not None and target_ranks is not None:
        columns += [target_logprobs.unsqueeze(1), target_ranks.unsqueeze(1)]
    if top_k > 0:
        if logits.is_contiguous():
            top_values, top_ids = torch.topk(logits, k=top_k, dim=-1)
        else:
            # PyTorch CUDA topk copies non-contiguous inputs via .contiguous();
            # bound that temporary copy to 16 MiB per slice.
            step = max(1, (16 * 1024 * 1024) // (logits.element_size() * logits.shape[-1]))
            parts = [
                torch.topk(logits[s : s + step], k=top_k, dim=-1) for s in range(0, rows, step)
            ]
            top_values = torch.cat([part.values for part in parts])
            top_ids = torch.cat([part.indices for part in parts])
        top_values = top_values.to(dtype=torch.float32)
        if not normalized:
            assert row_max is not None and row_log_sum is not None
            top_values = (top_values - row_max.unsqueeze(1)) - row_log_sum.unsqueeze(1)
        columns += [top_values, top_ids]
    # FP64 holds FP32 logprobs and integer ranks/token ids exactly.
    return torch.cat([column.to(torch.float64) for column in columns], dim=1).cpu()


def _reduce_prompt_logprobs_cpu_chunked(
    logits: torch.Tensor,
    token_ids: list[int] | None,
    top_k: int,
    normalized: bool,
    target_only: bool = False,
) -> torch.Tensor:
    """CPU fallback chunked to bound host scratch on very long prompts."""
    rows_per_chunk = max(1, (16 * 1024 * 1024) // (4 * logits.shape[-1]))
    chunks = []
    for start in range(0, logits.shape[0], rows_per_chunk):
        chunk = logits[start : start + rows_per_chunk]
        tokens = None if token_ids is None else token_ids[start : start + chunk.shape[0]]
        chunks.append(
            _reduce_prompt_logprobs_chunk_torch(chunk.cpu(), tokens, top_k, normalized, target_only)
        )
    return torch.cat(chunks) if len(chunks) > 1 else chunks[0]


def reduce_prompt_logprobs(
    logits: torch.Tensor,
    token_ids: list[int] | None,
    top_k: int,
    *,
    normalized: bool = False,
    simple: bool = False,
) -> torch.Tensor:
    """Reduce context logits to the values reported as prompt logprobs.

    The reduction runs on the logits' device and copies one small host tensor
    per bounded chunk, so no per-token host synchronization is needed. On CUDA
    with unit last stride and FP32/FP16/BF16 inputs, a streaming Triton kernel
    computes log-sum-exp stats and ranks without a ``[rows, vocab]`` buffer.
    Raw logits with targets need a second pass only for ranks. Top-k runs separately.

    Args:
        logits: ``[rows, vocab]`` (or ``[1, rows, vocab]``) logits of any
            floating dtype; row ``t`` predicts ``token_ids[t]``.
        token_ids: Target token ids, one per used row, or None to report only
            the top-k tokens. Out-of-vocabulary ids report logprob ``-inf``.
        top_k: Number of most likely tokens to report per row.
        normalized: ``logits`` already hold log probabilities, so they are
            reported as is instead of being log-softmaxed again.
        simple: With targets and zero top-k, return only the target logprob column.

    Returns:
        ``[rows, columns]`` FP64 host tensor. With ``token_ids``, the columns
        start with the target logprob and its optional 1-based rank.
        ``top_k`` logprobs and then ``top_k`` token ids follow.
    """
    if logits.dim() == 3:
        logits = logits.squeeze(0)
    if token_ids is not None:
        logits = logits[: len(token_ids)]
    target_only = simple and top_k == 0 and token_ids is not None
    if logits.shape[0] == 0:
        columns = 1 if target_only else (0 if token_ids is None else 2) + 2 * top_k
        return torch.empty((0, columns), dtype=torch.float64)
    streaming = logits.is_cuda and logits.stride(-1) == 1 and logits.dtype in _STREAMING_CUDA_DTYPES
    if streaming:
        # Chunk at 4096 rows to bound per-chunk outputs and topk workspace.
        rows_per_chunk = 4096
        reducer = _reduce_prompt_logprobs_cuda_streaming
    else:
        # Bound softmax scratch independently of prompt length on CPU/strided/other-dtype inputs.
        rows_per_chunk = max(1, (16 * 1024 * 1024) // (4 * logits.shape[-1]))
        reducer = _reduce_prompt_logprobs_chunk_torch
    chunks = []
    for start in range(0, logits.shape[0], rows_per_chunk):
        chunk = logits[start : start + rows_per_chunk]
        tokens = None if token_ids is None else token_ids[start : start + chunk.shape[0]]
        try:
            reduced = reducer(chunk, tokens, top_k, normalized, target_only)
        except torch.OutOfMemoryError:
            if not chunk.is_cuda:
                raise
            reduced = None
        if reduced is None:
            reduced = _reduce_prompt_logprobs_cpu_chunked(
                chunk, tokens, top_k, normalized, target_only
            )
        chunks.append(reduced)
    return torch.cat(chunks) if len(chunks) > 1 else chunks[0]


def prompt_logprobs_from_reduced(
    reduced: torch.Tensor, token_ids: list[int] | None, top_k: int, simple: bool
) -> TokenLogprobs | SimpleTokenLogprobs:
    """Build the user-facing prompt logprobs from ``reduce_prompt_logprobs`` rows.

    Args:
        reduced: ``[rows, columns]`` FP64 host tensor from
            ``reduce_prompt_logprobs`` with the same ``token_ids`` presence
            and ``top_k``.
        token_ids: The target token ids the rows were reduced against, or None.
        top_k: Number of top tokens reduced per row.
        simple: Return a flat list of target logprobs when ``top_k`` is 0.
    """
    rows = reduced.tolist()
    if top_k == 0:
        if token_ids is None:
            return []
        if simple:
            return [row[0] for row in rows]
        return [
            {token_id: Logprob(logprob=row[0], rank=int(row[1]))}
            for token_id, row in zip(token_ids, rows)
        ]
    first = 0 if token_ids is None else 2
    results: TokenLogprobs = []
    for index, row in enumerate(rows):
        values = row[first : first + top_k]
        ids = row[first + top_k : first + 2 * top_k]
        token_dict = {
            int(token_id): Logprob(logprob=value, rank=rank + 1)
            for rank, (value, token_id) in enumerate(zip(values, ids))
        }
        if token_ids is not None and token_ids[index] not in token_dict:
            token_dict[token_ids[index]] = Logprob(logprob=row[0], rank=int(row[1]))
        results.append(token_dict)
    return results


def compute_prompt_logprobs(
    k_prompt_logprobs: int | None,
    context_logits: torch.Tensor | None,
    prompt_token_ids: list[int] | None = None,
    simple_prompt_logprobs: bool = False,
) -> LogProbsResult:
    """Compute prompt token logprobs from context logits.

    When ``simple_prompt_logprobs`` is True and ``k_prompt_logprobs`` is 0,
    return a flat list of sampled-token logprobs instead of per-token dicts.
    """
    if k_prompt_logprobs is None or context_logits is None:
        return LogProbsResult(prompt=None)
    reduced = reduce_prompt_logprobs(
        context_logits, prompt_token_ids, k_prompt_logprobs, simple=simple_prompt_logprobs
    )
    tokens = None if prompt_token_ids is None else prompt_token_ids[: reduced.shape[0]]
    return LogProbsResult(
        prompt=prompt_logprobs_from_reduced(
            reduced, tokens, k_prompt_logprobs, simple_prompt_logprobs
        )
    )
