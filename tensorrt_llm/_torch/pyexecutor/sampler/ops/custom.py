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
"""Python interface to the fused sampling op.

A fused CUDA implementation applies temperature, min-p, top-k and top-p together and
skips, per row on device, whichever of them that row leaves neutral. Its internal
dispatcher selects a single-CTA or multi-CTA execution family. The three entry points
below differ only in which outputs they ask for, so each family is instantiated without
the half it does not need:

=========================================  =========================================
``fused_sample_from_logits``               tokens -- the target/draft samplers
``fused_compute_probs_from_logits``        probs  -- target probs for rejection
``fused_sample_from_logits_with_probs``    both   -- draft sampler + its draft probs
=========================================  =========================================

Unlike the flashinfer chain in :mod:`.flashinfer`, no filter is resolved away on the host:
every parameter is passed as a per-row tensor and neutrality is decided on device. That is
what lets one deploy serve a batch mixing filtered and unfiltered requests without a mode
per combination -- and what lets ``min_p`` be added without doubling the mode space.

Disable sentinels, matching ``SpecMetadata._scan_one_model_sampling``: ``top_k`` outside
``(0, vocab_size)`` (including ``INT32_MAX``), ``top_p >= 1``, ``min_p <= 0``.

A row whose temperature is at or below ``greedy_threshold`` is greedy: its token is the argmax, the
lowest index among equal logits (the tie rule of ``torch.argmax`` and ``greedy_argmax``), and its
probabilities are the one-hot of that token, whatever its other parameters say. A small temperature
alone cannot give that: exactly tied logits stay tied after scaling and would be drawn from. The default
0.0 forces no row, so a caller that resolves greedy rows itself, as ``TorchSampler`` does, still draws a
real low temperature. Speculative decoding, whose greedy rows carry the sentinel temperature below
``GREEDY_TEMPERATURE_THRESHOLD``, passes that threshold.

Random draws come from Philox ``(seed, offset)`` tensors holding one entry or one per row.
One entry for several rows is shared by them, and the row index then separates their
streams; a single-row call counts as per-row.
Per-row entries give each row the Philox subsequence its offset names, so a row's draws
are a function of its own ``(seed, offset)`` alone, independent of its position in the
batch. Rows need only distinct offsets, however many values each one draws.

Unlike the flashinfer ops, none of these carries ``@torch.compiler.disable``, and the
absence is deliberate rather than an omission: each is a single C++ custom op with a
registered fake kernel (:mod:`tensorrt_llm._torch.custom_ops.cpp_custom_ops`), so it
traces cleanly and has no python chain to break the graph on.
"""

from typing import Callable, Final, Optional

import torch

# First offset of the rows that carry no user seed. They all share one seed, which a user
# seed may equal, so they take offsets far beyond any a seeded stream reaches counting up
# from its sequence position.
UNSEEDED_OFFSET_BASE: Final = 1 << 62

_FAST_TOP_K_MAX_ROWS: Final = 32
_FAST_TOP_K_MIN_VOCAB: Final = 65536
_fast_sample_fn: Optional[Callable[..., torch.Tensor]] = None
_fast_sample_warmup_fn: Optional[Callable[[int], None]] = None
_fast_sample_warmed_devices: set[int] = set()
_sharded_fast_sample_max_rows: dict[tuple[int, int], int] = {}


def register_fast_top_k_sampler(
    sample_fn: Optional[Callable[..., torch.Tensor]],
    warmup_fn: Optional[Callable[[int], None]] = None,
) -> None:
    """Register (or clear with ``None``) a small-batch top-k sampling backend."""
    global _fast_sample_fn, _fast_sample_warmup_fn
    _fast_sample_fn = sample_fn
    _fast_sample_warmup_fn = warmup_fn
    if sample_fn is None:
        _fast_sample_warmed_devices.clear()


def unregister_fast_top_k_sampler(sample_fn: Callable[..., torch.Tensor]) -> None:
    """Clear the registered fast top-k sampler if it is still ``sample_fn``."""
    if _fast_sample_fn is sample_fn:
        register_fast_top_k_sampler(None)


def register_sharded_fast_sample_shape(device_index: int, shard_cols: int, max_rows: int) -> None:
    """Record (or clear with ``max_rows <= 0``) a TP-sharded BF16 vocab width served on ``device_index``."""
    key = (int(device_index), int(shard_cols))
    if max_rows > 0:
        _sharded_fast_sample_max_rows[key] = int(max_rows)
    else:
        _sharded_fast_sample_max_rows.pop(key, None)


def has_sharded_fast_sample_shape(device: torch.device, shard_cols: int, num_rows: int) -> bool:
    if device.type != "cuda":
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return 1 <= num_rows <= _sharded_fast_sample_max_rows.get((dev_idx, int(shard_cols)), 0)


def _resolve_fast_sample_op(device: torch.device) -> Optional[Callable[..., torch.Tensor]]:
    op = _fast_sample_fn
    if op is not None and device.type == "cuda":
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        if (
            dev_idx not in _fast_sample_warmed_devices
            and not torch.cuda.is_current_stream_capturing()
        ):
            if _fast_sample_warmup_fn is not None:
                _fast_sample_warmup_fn(dev_idx)
            _fast_sample_warmed_devices.add(dev_idx)
    return op


def fused_sample_from_logits(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    *,
    seed: Optional[torch.Tensor] = None,
    offset: Optional[torch.Tensor] = None,
    greedy_threshold: float = 0.0,
) -> torch.Tensor:
    """Sample one token per row. Returns ``[num_rows]`` int32."""
    if (
        _fast_sample_fn is not None
        and logits.dim() == 2
        and 1 <= logits.shape[0] <= _FAST_TOP_K_MAX_ROWS
        and (
            logits.shape[1] >= _FAST_TOP_K_MIN_VOCAB
            or (
                logits.dtype == torch.bfloat16
                and has_sharded_fast_sample_shape(logits.device, logits.shape[1], logits.shape[0])
            )
        )
    ):
        op = (
            _fast_sample_fn
            if torch.compiler.is_compiling()
            else _resolve_fast_sample_op(logits.device)
        )
        if op is not None:
            return op(
                logits,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seed,
                offset,
                greedy_threshold,
            )
    return torch.ops.trtllm.fused_sample_from_logits(
        logits, temperatures, top_ks, top_ps, min_ps, seed, offset, greedy_threshold
    )


def fused_sample_from_logits_with_probs(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    *,
    seed: Optional[torch.Tensor] = None,
    offset: Optional[torch.Tensor] = None,
    greedy_threshold: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a token AND return the filtered, renormalized distribution.

    The rejection path needs both, and needs them to come from the *same* filtering, or
    acceptance is computed against a distribution neither side sampled from.
    """
    return torch.ops.trtllm.fused_sample_from_logits_with_probs(
        logits, temperatures, top_ks, top_ps, min_ps, seed, offset, greedy_threshold
    )


def fused_compute_probs_from_logits(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    greedy_threshold: float = 0.0,
) -> torch.Tensor:
    """The filtered, renormalized distribution. Returns ``[num_rows, vocab]`` float32."""
    return torch.ops.trtllm.fused_compute_probs_from_logits(
        logits, temperatures, top_ks, top_ps, min_ps, greedy_threshold
    )
