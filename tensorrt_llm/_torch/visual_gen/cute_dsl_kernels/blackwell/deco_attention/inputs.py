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
"""Inputs of the DeCo preparation shared by all kernel families: rank_pair, sample_rows, key_order, prefix_lengths,
modality_grams, basis_inputs, hadamard and the record of the compensation of a call that the host API hands to a
family (Compensation). What the functions need is built on first use and kept: the default rows per sequence length,
row count and device, the priorities and unmasked key order per sequence length, and the rotation per device. Building
them is not capturable, so a first use under CUDA graph capture raises (the rule of a capture: api.py). Recent draws,
row orders, prefix lengths, and key orders for caller tensors are kept outside capture when those tensors carry a
version counter."""

import functools
from contextlib import nullcontext
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .._deco_eligibility import indexed_device as _indexed
from . import target
from .constants import HEAD_DIM, MIN_SAMPLE_ROWS, QK_BLOCK, SAMPLE_FRAC, VISUAL_WEIGHT
from .runtime import Basis, capture_cached, capture_graph, capture_token, not_under_capture

# Sort key of a position outside the order of a tagged sequence. The key exceeds every priority.
_NOT_DRAWN = 1 << 30
# Smallest number of positions a priority table is built for.
_MIN_PRIORITIES = 1 << 16
# The last draws of given tokens outside a capture, the newest first: per draw its key (tokens, their version
# counter, s, device, row count), its rows and the event of their completion on the draw stream.
# Two are kept: the rows of Q and the rows of K of a call may be draws of two rates.
_KEPT_DRAWS = 2
_token_draws = []
# Recent row orders, newest first. Each entry is (tensors, key, order, ready).
# Four entries hold the Q and K orders of two cross-attention calls.
_KEPT_ORDERS = 4
_row_orders = []
# Recent prefix bool masks and int32 valid lengths derived from caller key_padding_mask tensors.
_prefix_masks = []
_prefix_lengths = []
# Recent key permutations (key_order) for tagged or masked calls, newest first.
_key_orders = []


class Compensation(NamedTuple):
    """The compensation of a call of prepare, as the host API resolved it for a kernel family.

    rank          (r_q, r_k): the channels of the Q-residual and of the K-residual term
    bases         the kind: "shared" (one basis for both terms) or, with two terms, "separate" (each term on the
                  basis of the other operand)
    gram_weight   internal Q contribution for the eigensolver, as determined by the rank and basis kind
    rows_q, rows_k    int32 [m] or [B, m]: the tokens that the Gram matrices of Q and of K are taken over, the same
                  tensor when one set serves both; None with caller-supplied grams or basis, or when rank == (0, 0)
                  and the caller passed no rows
    map_rows      with valid lengths: the rows are the default draw over the padded sequence, which the eigensolver
                  maps into each valid prefix (row r stands for token floor(r n / S) of n valid tokens of S);
                  otherwise they are taken as given (a row at or past a length stands for the last valid token)
    basis         None, or the caller's basis, which the kernels read in place: no eigensolver runs and the rows are
                  not read
    grams         None, or contiguous FP32 [2, B, H, 128, 128] containing Gq and Gk before trace normalization; when
                  qk_smoothing is True, must be mean outer products matching the sample weights of k_mean
    qk_smoothing  whether the fused Q/K smoothing is enabled (constants.py)
    k_mean        None, or contiguous FP32 [B, H, 128] weighted mean of K paired with caller-supplied grams
    """

    rank: tuple[int, int]
    bases: str
    gram_weight: float
    rows_q: torch.Tensor | None
    rows_k: torch.Tensor | None
    map_rows: bool
    basis: Basis | None
    grams: torch.Tensor | None = None
    qk_smoothing: bool = False
    k_mean: torch.Tensor | None = None


def rank_pair(
    rank: int | tuple[int | None, int | None] | list[int] | list[int | None] | None,
    qk: str | None = None,
) -> tuple[int, int]:
    """Return the rank (r_q, r_k) of a rank argument for QK format `qk` (None selects the GPU default, among "nvfp4"
    and "mxfp8").

    The rank argument is None (the target's default rank for each term), an int r (r each) or a pair, a tuple or a
    list of two channel counts. A None count takes the target's default rank.

    Raises ValueError if `qk` is not offered on the target GPU, if either count is not a nonnegative multiple of 16,
    or if r_q + r_k exceeds the target's compensation channel ceiling for `qk`.
    """
    resolved = target.resolve_qk(qk)
    default = target.default_rank(resolved)
    if rank is None:
        return default, default
    if isinstance(rank, (tuple, list)) and len(rank) == 2:
        rank = tuple(default if r is None else r for r in rank)
    return _explicit_rank(rank, target.family().max_comp_channels(resolved))


def _explicit_rank(rank: object, limit: int | None) -> tuple[int, int]:
    r_q = r_k = None
    if type(rank) is int:
        r_q = r_k = rank
    elif isinstance(rank, (tuple, list)) and len(rank) == 2:
        r_q, r_k = rank
    if (
        type(r_q) is not int
        or type(r_k) is not int
        or r_q < 0
        or r_k < 0
        or r_q % QK_BLOCK
        or r_k % QK_BLOCK
        or (limit is not None and r_q + r_k > limit)
    ):
        rule = f"an int or a pair of ints, multiples of {QK_BLOCK} from 0 up"
        if limit is None:
            raise ValueError(f"invalid rank {rank!r}: {rule}")
        raise ValueError(
            f"rank {rank!r} is not offered on {target.arch()}: {rule}, r_q + r_k at most {limit}"
        )
    return r_q, r_k


def sample_count(
    s: int,
    rank: int | tuple[int, int] | list[int] | None = None,
    rate: float | None = None,
    min_rows: int | None = None,
    *,
    qk: str | None = None,
) -> int:
    """Return the number of sampled tokens of a sequence of `s` tokens: floor(s * rate), at least `min_rows`.

    * rank: compensation rank (resolved via rank_pair for QK format `qk`).
    * rate: fraction in (0, 1] (None selects 1 / SAMPLE_FRAC).
    * min_rows: floor on the draw size (None selects max(2 * max(rank), MIN_SAMPLE_ROWS)).
    * qk: QK format name ("nvfp4" or "mxfp8", None selects the target default).
    """
    return _sample_count(s, rank_pair(rank, qk), rate, min_rows)


def _sample_count(s: int, pair: tuple[int, int], rate: float | None, min_rows: int | None) -> int:
    if rate is None:
        rows = s // SAMPLE_FRAC
    elif type(rate) not in (float, int) or not 0.0 < rate <= 1.0:
        raise ValueError(f"rate must be a fraction of the tokens in (0, 1], got {rate!r}")
    else:
        rows = int(s * rate)
    if min_rows is None:
        min_rows = max(2 * max(pair), MIN_SAMPLE_ROWS)
    elif type(min_rows) is not int or min_rows < 1:
        raise ValueError(f"min_rows must be an int from 1 up, got {min_rows!r}")
    return max(rows, min_rows)


def _version(tensor: torch.Tensor | None) -> int | None:
    """Return the version counter of a tensor, which a write in place advances; None for no tensor and for an
    inference tensor, which has none."""
    return None if tensor is None or tensor.is_inference() else tensor._version


def _on_current_stream(cached: tuple[torch.Tensor, torch.cuda.Event | None]) -> torch.Tensor:
    """Wait for a cached tensor on its consumer stream. An eager call warms it before capture."""
    tensor, ready = cached
    if ready is not None:
        stream = torch.cuda.current_stream(tensor.device)
        if not stream.is_capturing():
            stream.wait_event(ready)
    return tensor


def _cached_lookup(
    entries: list,
    tensors: tuple[torch.Tensor | None, ...],
    key: tuple[object, ...],
    device: torch.device,
):
    """Look up a recent cached result by tensor identity and value key across CUDA streams."""
    for kept_tensors, kept_key, value, ready in entries:
        if kept_key == key and all(a is b for a, b in zip(kept_tensors, tensors)):
            if ready is not None:
                # Wait for the producer and keep this storage live on the consumer after eviction.
                stream = torch.cuda.current_stream(device)
                stream.wait_event(ready)
                for tensor in value if isinstance(value, tuple) else (value,):
                    tensor.record_stream(stream)
            return value
    return None


def _cached_store(
    entries: list,
    limit: int,
    tensors: tuple[torch.Tensor | None, ...],
    key: tuple[object, ...],
    value: object,
    device: torch.device,
) -> None:
    """Record a CUDA ready event for ``value`` and retain the newest ``limit`` entries."""
    ready = torch.cuda.current_stream(device).record_event() if device.type == "cuda" else None
    entries.insert(0, (tensors, key, value, ready))
    del entries[limit:]


def _cached_call(
    entries: list,
    limit: int,
    tensors: tuple[torch.Tensor | None, ...],
    extra_key: tuple[object, ...],
    device: torch.device,
    compute,
    *,
    non_inference: bool = False,
):
    """Run ``compute()`` and cache the result by tensor identity and version.

    Outside CUDA graph capture, caches up to ``limit`` entries in ``entries`` when every non-None
    tensor has a version counter. Inside a PyTorch CUDA graph capture, caches within the active
    ``(capture_id, stream)`` so all layers sharing the same tensors inside one graph run
    ``compute()`` once per graph replay and keep its output storage live throughout capture.
    """
    versions = tuple(_version(t) for t in tensors)
    has_versions = all(t is None or v is not None for t, v in zip(tensors, versions))
    token = capture_token(device)
    if token is not None:
        if has_versions:
            cap_key = (id(entries), versions, extra_key, device)
            return capture_cached(cap_key, tensors, compute, non_inference=non_inference)
        return compute()
    cache_key = None
    if has_versions:
        cache_key = (*versions, *extra_key, device)
        cached = _cached_lookup(entries, tensors, cache_key, device)
        if cached is not None:
            return cached
    if cache_key is not None and non_inference:
        with torch.inference_mode(False):
            value = compute()
    else:
        value = compute()
    if cache_key is not None:
        _cached_store(entries, limit, tensors, cache_key, value, device)
    return value


_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _check_key_tags(key_tags: object, seq_len_kv: int, device: torch.device) -> None:
    if (
        not torch.is_tensor(key_tags)
        or key_tags.dim() != 1
        or key_tags.shape[0] != seq_len_kv
        or key_tags.dtype not in _INT_DTYPES
        or key_tags.device != device
    ):
        got = (
            f"shape={tuple(key_tags.shape)}, dtype={key_tags.dtype}, device={key_tags.device}"
            if torch.is_tensor(key_tags)
            else type(key_tags).__name__
        )
        raise ValueError(
            f"key_tags must be a 1-D integer tensor of shape {(seq_len_kv,)} on {device}; got {got}"
        )


def _check_valid_kv_lens(valid_kv_lens: object, device: torch.device) -> None:
    if (
        not torch.is_tensor(valid_kv_lens)
        or valid_kv_lens.dim() != 1
        or valid_kv_lens.dtype not in _INT_DTYPES
        or valid_kv_lens.device != device
    ):
        got = (
            f"shape={tuple(valid_kv_lens.shape)}, dtype={valid_kv_lens.dtype}, device={valid_kv_lens.device}"
            if torch.is_tensor(valid_kv_lens)
            else type(valid_kv_lens).__name__
        )
        raise ValueError(f"valid_kv_lens must be a 1-D integer tensor on {device}; got {got}")


def check_perm(perm: torch.Tensor, batch: int, seq_len_kv: int, device: torch.device) -> int:
    """Validate a key permutation tensor and return its batch stride (``0`` or ``seq_len_kv``)."""
    if (
        not torch.is_tensor(perm)
        or perm.dtype != torch.int32
        or perm.device != device
        or not perm.is_contiguous()
        or perm.dim() != 2
        or perm.shape[1] != seq_len_kv
        or perm.shape[0] not in (1, batch)
        or (perm.numel() > 0 and perm.data_ptr() % 16 != 0)
    ):
        got = (
            f"shape={tuple(perm.shape)}, dtype={perm.dtype}, device={perm.device}, "
            f"align={perm.data_ptr() % 16}"
            if torch.is_tensor(perm)
            else type(perm).__name__
        )
        raise ValueError(
            f"perm must be a 16-byte aligned contiguous int32 tensor of shape {(1, seq_len_kv)} "
            f"or {(batch, seq_len_kv)} on {device}; got {got}"
        )
    return 0 if perm.shape[0] == 1 else seq_len_kv


def sample_rows(
    s: int,
    device: torch.device | str = "cuda",
    rank: int | tuple[int, int] | list[int] | None = None,
    tokens: torch.Tensor | None = None,
    *,
    rate: float | None = None,
    min_rows: int | None = None,
    qk: str | None = None,
) -> torch.Tensor:
    """Return the draw of the tokens that estimate a compensation basis: int32 indices, for
    m = sample_count(s, rank, rate, min_rows) [min(m, s)] of the default draw, [B, m] with `tokens`.

    * Default draw (no tokens): the first min(m, s) tokens of a permutation from a CUDA generator seeded 0, built
      once per length, m and device: the same tokens every call, and the draw of a smaller m is the start of a
      larger one's.
    * tokens is a mask [B, s]. The number n of nonzero mask entries of a batch element is its count of leading
      tokens. The kernels read valid lengths the same way. The draw takes the first n tokens in default permutation
      order and repeats them if needed. A sample without tokens gets row 0.
    * A draw with tokens runs on the device and reads nothing back to the host: a torch.cuda.CUDAGraph can capture
      it. Outside a capture the last _KEPT_DRAWS are reused when the mask has a version counter and its identity and
      version match. Inference tensors have no version counter and are sampled again.
    * The rows may be shared with later calls; clone them before writing. A CPU draw uses the requested channels
      or the minimum sampling floor with no rank, independent of GPU architecture.
    """
    device = _indexed(device)
    if s == 0 or tokens is not None:
        capture_graph(device)
    if device.type == "cpu":
        pair = (0, 0) if rank is None else _explicit_rank(rank, None)
        m = _sample_count(s, pair, rate, min_rows)
    else:
        m = sample_count(s, rank, rate, min_rows, qk=qk)
    if tokens is not None and (tokens.dim() != 2 or tokens.shape[1] != s):
        raise ValueError(f"tokens must be a mask [B, {s}], got {tuple(tokens.shape)}")
    if s == 0:
        shape = (0,) if tokens is None else (tokens.shape[0], m)
        return torch.zeros(shape, dtype=torch.int32, device=device)
    if tokens is None:
        return _on_current_stream(_sample_rows(s, device, m))
    # Even a hit in the draw cache must warm the rank table needed by a subsequent capture.
    rank_table = _permutation_ranks(s, device)

    def _compute_draw():
        token_counts = tokens.to(device=device, dtype=torch.bool).sum(-1, keepdim=True)
        tokens_prefix = torch.arange(s, device=device) < token_counts
        k = min(m, s)
        priority = _on_current_stream(rank_table)
        drawn_rows = torch.where(tokens_prefix, priority, s).topk(k, largest=False).indices
        num_drawn = token_counts.clamp(max=m)
        # Slot j holds draw j modulo the number drawn: a short draw repeats.
        index = torch.arange(m, device=device) % num_drawn.clamp(min=1)
        rows = drawn_rows.gather(-1, index)
        return rows.masked_fill(num_drawn == 0, 0).to(torch.int32)

    return _cached_call(_token_draws, _KEPT_DRAWS, (tokens,), (s, m), device, _compute_draw)


@functools.cache
def _priorities(
    device: torch.device, capacity: int
) -> tuple[torch.Tensor, torch.cuda.Event | None]:
    """Return the int32 priorities below `capacity` and their CUDA ready event. Position i has the same distinct
    30-bit priority whatever the capacity, so a tagged sequence orders its visual rows the same in every process."""
    not_under_capture(device, "priorities of a tagged sequence")
    # Every step is a bijection of the 30-bit integers.
    mask = _NOT_DRAWN - 1
    x = (torch.arange(capacity, dtype=torch.int64, device=device) + 0x9E3779B9) & mask
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & mask
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & mask
    priority = (x ^ (x >> 16)).to(torch.int32)
    ready = torch.cuda.current_stream(device).record_event() if device.type == "cuda" else None
    return priority, ready


def _permutation(s: int, device: torch.device) -> torch.Tensor:
    # CUDA generator construction checks the current device's capture state.
    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        generator = torch.Generator(device=device).manual_seed(0)
        return torch.randperm(s, device=device, generator=generator)


@functools.cache
def _permutation_ranks(
    s: int, device: torch.device
) -> tuple[torch.Tensor, torch.cuda.Event | None]:
    """Rank each token by its position in the default permutation. All masked sample sizes of one length share it."""
    not_under_capture(device, f"permutation ranks of sequence length {s}")
    order = _permutation(s, device)
    ranks = torch.empty(s, device=device, dtype=torch.int32)
    ranks.scatter_(0, order, torch.arange(s, device=device, dtype=torch.int32))
    ready = torch.cuda.current_stream(device).record_event() if device.type == "cuda" else None
    return ranks, ready


@functools.cache
def _sample_rows(
    s: int, device: torch.device, m: int
) -> tuple[torch.Tensor, torch.cuda.Event | None]:
    """Return the cached default draw of m rows and the event of its completion on the stream that drew it, which the
    streams of later callers wait on."""
    not_under_capture(device, f"sampled rows of sequence length {s}")
    rows = _permutation(s, device)[:m].to(torch.int32).contiguous()
    ready = torch.cuda.current_stream(device).record_event() if device.type == "cuda" else None
    return rows, ready


def _priority_prefix(device: torch.device, seq_len: int) -> torch.Tensor:
    """Return the first ``seq_len`` distinct 30-bit integer priorities on ``device``."""
    capacity = max(_MIN_PRIORITIES, 1 << (seq_len - 1).bit_length())
    return _on_current_stream(_priorities(device, capacity))[:seq_len]


@functools.cache
def _key_order_unmasked(
    s: int, device: torch.device
) -> tuple[torch.Tensor, torch.cuda.Event | None]:
    """Return the cached priority-ordered permutation ``[1, s]`` of all keys and its CUDA event."""
    not_under_capture(device, f"key order of sequence length {s}")
    priority = _priority_prefix(device, s)
    perm = torch.argsort(priority, stable=True).to(torch.int32).unsqueeze(0).contiguous()
    ready = torch.cuda.current_stream(device).record_event() if device.type == "cuda" else None
    return perm, ready


def key_order(
    seq_len_kv: int,
    device: torch.device | str = "cuda",
    *,
    key_tags: torch.Tensor | None = None,
    valid_kv_lens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the int32 key permutation ``perm`` for DeCo-Attention preparation.

    * Shape is ``[1, seq_len_kv]`` when ``valid_kv_lens`` is ``None`` (shared across batch and
      heads) and ``[B, seq_len_kv]`` when ``valid_kv_lens`` is provided (per batch element,
      shared across heads).
    * Valid keys are grouped strictly by modality tag (``tag >= 0``, ascending: ``VISUAL = 0``,
      then ``TEXT = 1``, ``AUDIO = 2``, ``ACTION = 3``, ...) without mixing modalities, and
      ordered within each modality by the deterministic 30-bit integer hash ``_priorities``
      (independent of PyTorch RNG streams across versions and devices). Without ``key_tags``,
      all valid keys share one modality.
    * Padded keys (``pos >= valid_kv_lens[b]``, or ``tag < 0``) remain after valid keys in caller
      order so prefix masking is preserved.
    * The returned tensor may be shared with later calls; clone it before writing.
    """
    device = _indexed(device)
    if key_tags is not None:
        _check_key_tags(key_tags, seq_len_kv, device)
    if valid_kv_lens is not None:
        _check_valid_kv_lens(valid_kv_lens, device)
    if seq_len_kv == 0:
        capture_graph(device)
        batch = 1 if valid_kv_lens is None else valid_kv_lens.shape[0]
        return torch.empty((batch, 0), dtype=torch.int32, device=device)
    if key_tags is None and valid_kv_lens is None:
        return _on_current_stream(_key_order_unmasked(seq_len_kv, device))
    capture_graph(device)
    # Even a cache hit must warm the priority table needed by a subsequent CUDA graph capture.
    priority = _priority_prefix(device, seq_len_kv)

    def _compute_order() -> torch.Tensor:
        if key_tags is None:
            assert valid_kv_lens is not None
            clamped = valid_kv_lens.to(dtype=torch.int64).clamp(0, seq_len_kv).to(dtype=torch.int32)
            pos = torch.arange(seq_len_kv, dtype=torch.int32, device=device)[None]
            keys = torch.where(pos < clamped[:, None], priority[None], _NOT_DRAWN)
        else:
            tags64 = key_tags.to(dtype=torch.int64)
            prio64 = priority.to(torch.int64)
            if key_tags.dtype == torch.int64:
                # Full-range int64 tags cannot pack alongside the 30-bit priority in one int64.
                # Stably sort by (pad_bucket, tag_if_valid, priority_if_valid_else_pos).
                pos = torch.arange(seq_len_kv, dtype=torch.int32, device=device)[None]
                if valid_kv_lens is not None:
                    clamped = (
                        valid_kv_lens.to(dtype=torch.int64)
                        .clamp(0, seq_len_kv)
                        .to(dtype=torch.int32)
                    )
                    in_prefix = pos < clamped[:, None]
                    pad_bucket = torch.where(in_prefix, torch.where(tags64[None] >= 0, 0, 1), 2).to(
                        torch.int8
                    )
                else:
                    pad_bucket = torch.where(tags64 >= 0, 0, 1).to(torch.int8)[None]
                valid_nonneg = pad_bucket == 0
                inner = torch.where(valid_nonneg, priority[None], pos)
                p1 = torch.argsort(inner, dim=-1, stable=True)
                tag_key = torch.where(valid_nonneg, tags64[None], 0).gather(-1, p1)
                p2 = p1.gather(-1, torch.argsort(tag_key, dim=-1, stable=True))
                return (
                    p2.gather(-1, torch.argsort(pad_bucket.gather(-1, p2), dim=-1, stable=True))
                    .to(torch.int32)
                    .contiguous()
                )
            # Pack (tag, 30-bit priority) into int64 so modalities stay disjoint in ascending
            # tag order while keys within each modality are shuffled deterministically.
            pad_tag = 1 << 62
            keys = torch.where(tags64 >= 0, (tags64 << 30) | prio64, pad_tag)[None]
            if valid_kv_lens is not None:
                clamped = (
                    valid_kv_lens.to(dtype=torch.int64).clamp(0, seq_len_kv).to(dtype=torch.int32)
                )
                pos = torch.arange(seq_len_kv, dtype=torch.int32, device=device)[None]
                keys = torch.where(pos < clamped[:, None], keys, pad_tag + 1)
        return torch.argsort(keys, dim=-1, stable=True).to(torch.int32).contiguous()

    return _cached_call(
        _key_orders,
        _KEPT_ORDERS,
        (key_tags, valid_kv_lens),
        (seq_len_kv,),
        device,
        _compute_order,
    )


def prefix_lengths(tokens: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Return int32 ``[B]`` valid prefix counts from ``tokens``, cached by mask identity/version."""
    device = _indexed(device)
    return _cached_call(
        _prefix_lengths,
        _KEPT_DRAWS,
        (tokens,),
        (),
        device,
        lambda: tokens.to(device=device, dtype=torch.bool).sum(dim=1, dtype=torch.int32),
        non_inference=True,
    )


@functools.cache
def _hadamard_cpu() -> torch.Tensor:
    h = torch.ones(1, 1, device="cpu")
    while h.shape[0] < HEAD_DIM:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    signs = torch.randint(
        0, 2, (HEAD_DIM,), generator=torch.Generator("cpu").manual_seed(0), device="cpu"
    )
    signs = signs * 2 - 1
    return (signs[:, None] * h).to(dtype=torch.bfloat16)


@functools.cache
def hadamard(device: torch.device | str) -> torch.Tensor:
    """Return the rotation of Q and K: the BF16 [HEAD_DIM, HEAD_DIM] Hadamard matrix with rows scaled by random signs
    (H H^T = HEAD_DIM I, exact in BF16; the signs of a generator seeded 0), built once per device (its host-to-device
    copy synchronizes)."""
    indexed = _indexed(device)
    if indexed != device:
        return hadamard(indexed)
    not_under_capture(device, "rotation matrix")
    return _hadamard_cpu().to(device=device)


@functools.cache
def hadamard_t(device: torch.device | str) -> torch.Tensor:
    """Return the transposed Hadamard rotation, contiguous BF16 [HEAD_DIM, HEAD_DIM], built on CPU and copied
    synchronously once per device."""
    indexed = _indexed(device)
    if indexed != device:
        return hadamard_t(indexed)
    not_under_capture(device, "transposed rotation matrix")
    return _hadamard_cpu().t().contiguous().to(device=device)


# The (rows, non_visual, valid) of _ordered_rows: rows [1, S] serve every sample, rows [B, S] one sample each.
_Selection = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _ordered_rows(
    tags: torch.Tensor, tokens: torch.Tensor | None, device: torch.device
) -> _Selection:
    """Pack all valid non-visual rows in sequence order, then valid visuals in priority order.

    Outside capture, reuse a recent order if the tags and tokens tensors and versions match."""
    return _cached_call(
        _row_orders,
        _KEPT_ORDERS,
        (tags, tokens),
        (),
        device,
        lambda: _order_rows(tags, tokens, device),
    )


def _order_rows(
    tags: torch.Tensor, tokens: torch.Tensor | None, device: torch.device
) -> _Selection:
    seq_len = tags.numel()
    tags = tags.to(device).reshape(-1)
    priority = _priority_prefix(device, seq_len)
    keys = torch.where(tags == 0, priority, _NOT_DRAWN).masked_fill(tags > 0, -1)[None]
    if tokens is not None:
        keys = torch.where(tokens.to(device), keys, _NOT_DRAWN)
    # A stable sort keeps all keys of -1 (text/audio) in sequence order. The unused suffix
    # has key _NOT_DRAWN. Counts and the row order are recomputed when a CUDA graph replays.
    rows = torch.argsort(keys, dim=-1, stable=True)
    non_visual = (keys < 0).sum(-1, dtype=torch.int32)
    valid = (keys < _NOT_DRAWN).sum(-1, dtype=torch.int32)
    return rows, non_visual, valid


@triton.jit
def _sum_outer_products(
    x,
    rows,
    count,
    left_channels,
    right_channels,
    stride_s,
    stride_d,
    tile: tl.constexpr,
    block_rows: tl.constexpr,
):
    gram = tl.full((tile, tile), 0, tl.float32)
    left_offsets = left_channels.to(tl.int64) * stride_d
    right_offsets = right_channels.to(tl.int64) * stride_d
    for block in range(tl.cdiv(count, block_rows)):
        slot = block * block_rows + tl.arange(0, block_rows)
        token = tl.load(rows + slot, mask=slot < count, other=0).to(tl.int64)
        row = x + token[:, None] * stride_s
        left = tl.load(row + left_offsets[None, :], mask=slot[:, None] < count, other=0)
        right = tl.load(row + right_offsets[None, :], mask=slot[:, None] < count, other=0)
        gram = tl.dot(tl.trans(left), right, gram)
    return gram


# Padded lengths, sampling budgets and length-dependent strides vary between requests.
@triton.jit(do_not_specialize=["budget", "seq_len", "visual_weight", "other_weight"])
def _modality_gram_kernel(
    x,
    row_indices,
    non_visual_counts,
    valid_counts,
    out,
    budget,
    seq_len,
    heads: tl.constexpr,
    head_groups: tl.constexpr,
    head_dim: tl.constexpr,
    stride_b,
    stride_s,
    stride_h,
    stride_d,
    per_sample: tl.constexpr,
    visual_weight,
    other_weight,
    tile: tl.constexpr,
    block_rows: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    batch, head = bh // heads, bh % heads
    sample = batch if per_sample else 0
    non_visual_count = tl.load(non_visual_counts + sample)
    visual_count = tl.minimum(tl.load(valid_counts + sample) - non_visual_count, budget)
    rows = row_indices + sample * seq_len
    x += batch * stride_b + (head // head_groups) * stride_h
    block = tl.program_id(1)
    left = (block // (head_dim // tile)) * tile + tl.arange(0, tile)
    right = (block % (head_dim // tile)) * tile + tl.arange(0, tile)
    # A single available group receives full weight, even at a configured endpoint.
    visual_scale = tl.where(non_visual_count > 0, visual_weight, 1.0)
    other_scale = tl.where(visual_count > 0, other_weight, 1.0)
    visual = _sum_outer_products(
        x,
        rows + non_visual_count,
        tl.where(visual_scale == 0.0, 0, visual_count),
        left,
        right,
        stride_s,
        stride_d,
        tile,
        block_rows,
    )
    other = _sum_outer_products(
        x,
        rows,
        tl.where(other_scale == 0.0, 0, non_visual_count),
        left,
        right,
        stride_s,
        stride_d,
        tile,
        block_rows,
    )
    gram = visual * (visual_scale / tl.maximum(visual_count, 1))
    gram += other * (other_scale / tl.maximum(non_visual_count, 1))
    tl.store(out + bh * head_dim * head_dim + left[:, None] * head_dim + right[None, :], gram)


def _launch_modality_grams(
    q: torch.Tensor,
    k: torch.Tensor,
    q_selection: _Selection,
    k_selection: _Selection,
    q_rows: int,
    k_rows: int,
    visual_weight: float,
) -> torch.Tensor:
    """q_selection and k_selection: the _ordered_rows of the tags of q and of k."""
    batch, _, heads, dim = q.shape
    out = torch.empty((2, batch, heads, dim, dim), dtype=torch.float32, device=q.device)
    other_weight = 1.0 - visual_weight
    tile = 64
    grid = (batch * heads, (dim // tile) ** 2)
    for x, (rows, non_visual, valid), budget, gram in (
        (q, q_selection, q_rows, out[0]),
        (k, k_selection, k_rows, out[1]),
    ):
        seq_len = x.shape[1]
        stride_b, stride_s, stride_h, stride_d = x.stride()
        _modality_gram_kernel[grid](
            x,
            rows,
            non_visual,
            valid,
            gram,
            min(budget, seq_len),
            seq_len,
            heads,
            heads // x.shape[2],
            dim,
            stride_b,
            stride_s,
            stride_h,
            stride_d,
            rows.shape[0] > 1,
            visual_weight,
            other_weight,
            tile,
            32,
        )
    return out


def _modality_selections(
    q: torch.Tensor,
    k: torch.Tensor,
    token_tags: torch.Tensor | None,
    tokens: torch.Tensor | None,
    kv_token_tags: torch.Tensor | None,
    q_rows: int,
    k_rows: int,
    visual_weight: float,
) -> tuple[_Selection, _Selection] | None:
    """Validate the inputs of modality_grams and modality_grams_and_k_mean. Return the _ordered_rows of q and of k,
    or None for empty inputs."""
    if type(visual_weight) not in (int, float) or not 0.0 <= visual_weight <= 1.0:
        raise ValueError(f"visual_weight must be a number between 0 and 1, got {visual_weight!r}")
    if (
        q.ndim != 4
        or k.ndim != 4
        or q.shape[-1] != HEAD_DIM
        or k.shape[-1] != HEAD_DIM
        or q.shape[0] != k.shape[0]
        or (kv_token_tags is None and q.shape[1] != k.shape[1])
        or (q.shape[2] != k.shape[2] and (k.shape[2] == 0 or q.shape[2] % k.shape[2]))
    ):
        raise ValueError(
            f"q must have shape [B,SQ,H,{HEAD_DIM}] and k [B,SK,Hkv,{HEAD_DIM}] with H a multiple of Hkv, and "
            "SK == SQ without kv_token_tags"
        )
    if not q.is_cuda or k.device != q.device or q.dtype != torch.bfloat16 or k.dtype != q.dtype:
        raise ValueError("q and k must be bfloat16 tensors on the same CUDA device")
    batch, seq_len, seq_len_kv = q.shape[0], q.shape[1], k.shape[1]
    if kv_token_tags is None and token_tags is None:
        raise ValueError("token_tags or kv_token_tags is required")
    if token_tags is not None and token_tags.numel() != seq_len:
        raise ValueError(f"token_tags must hold {seq_len} tags, got {tuple(token_tags.shape)}")
    if kv_token_tags is not None and kv_token_tags.numel() != seq_len_kv:
        raise ValueError(
            f"kv_token_tags must hold {seq_len_kv} tags, got {tuple(kv_token_tags.shape)}"
        )
    if tokens is not None and (tokens.dtype != torch.bool or tokens.shape != (batch, seq_len_kv)):
        raise ValueError(
            f"tokens must be a bool tensor of shape {(batch, seq_len_kv)}: the valid tokens of q and k, or with "
            "kv_token_tags the valid keys"
        )
    if any(type(budget) is not int or budget < 0 for budget in (q_rows, k_rows)):
        raise ValueError("q_rows and k_rows must be nonnegative integer visual row budgets")
    capture_graph(q.device)
    if not q.numel() or not k.numel():
        return None
    if kv_token_tags is None:
        selection = _ordered_rows(token_tags, tokens, q.device)
        return selection, selection
    if token_tags is None:
        token_tags = torch.zeros(seq_len, dtype=torch.int32, device=q.device)
    # with kv_token_tags, tokens marks the keys alone: every query is valid
    q_selection = _ordered_rows(token_tags, None, q.device)
    return q_selection, _ordered_rows(kv_token_tags, tokens, q.device)


def modality_grams(
    q: torch.Tensor,
    k: torch.Tensor,
    token_tags: torch.Tensor | None,
    tokens: torch.Tensor | None,
    *,
    q_rows: int,
    k_rows: int,
    visual_weight: float,
    kv_token_tags: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return raw FP32 Q and K Grams in input coordinates, contiguous [2,B,H,128,128].

    q is [B,SQ,H,128]. k is [B,SK,Hkv,128] with H a multiple of Hkv, and the K Gram of head h is that of head
    h // (H / Hkv) of k.

    For each operand and sample, take up to its row budget of valid visual tokens (tag 0)
    and every valid text/audio token (positive tags). Their mean outer products have weights
    visual_weight and 1 - visual_weight. A sole group has weight 1 and an empty sample yields
    zero. Negative tags and false mask entries are excluded. Without kv_token_tags, Q and K share the visual draw.
    With kv_token_tags [SK], k takes those tags and a draw of its own, q takes token_tags (every row visual when
    None), and tokens [B, SK] marks the keys alone.
    """
    selections = _modality_selections(
        q, k, token_tags, tokens, kv_token_tags, q_rows, k_rows, visual_weight
    )
    batch, _, heads, dim = q.shape
    if selections is None:
        return torch.zeros((2, batch, heads, dim, dim), dtype=torch.float32, device=q.device)
    with torch.cuda.device(q.device):
        return _launch_modality_grams(q, k, *selections, q_rows, k_rows, float(visual_weight))


@triton.jit(do_not_specialize=["budget", "seq_len", "visual_weight", "other_weight"])
def _modality_k_mean_kernel(
    x,
    row_indices,
    non_visual_counts,
    valid_counts,
    out,
    budget,
    seq_len,
    heads: tl.constexpr,
    head_groups: tl.constexpr,
    head_dim: tl.constexpr,
    stride_b,
    stride_s,
    stride_h,
    stride_d,
    per_sample: tl.constexpr,
    visual_weight,
    other_weight,
    block_rows: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    batch, head = bh // heads, bh % heads
    sample = batch if per_sample else 0
    non_visual_count = tl.load(non_visual_counts + sample)
    visual_count = tl.minimum(tl.load(valid_counts + sample) - non_visual_count, budget)
    rows = row_indices + sample * seq_len
    x += batch * stride_b + (head // head_groups) * stride_h
    cols = tl.arange(0, head_dim)
    visual_scale = tl.where(non_visual_count > 0, visual_weight, 1.0)
    other_scale = tl.where(visual_count > 0, other_weight, 1.0)

    v_sum = tl.zeros((head_dim,), dtype=tl.float32)
    v_cnt = tl.where(visual_scale == 0.0, 0, visual_count)
    for start in range(0, v_cnt, block_rows):
        slot = start + tl.arange(0, block_rows)
        tok = tl.load(rows + non_visual_count + slot, mask=slot < v_cnt, other=0).to(tl.int64)
        vals = tl.load(
            x + tok[:, None] * stride_s + cols[None, :] * stride_d,
            mask=slot[:, None] < v_cnt,
            other=0,
        ).to(tl.float32)
        v_sum += tl.sum(vals, axis=0)

    o_sum = tl.zeros((head_dim,), dtype=tl.float32)
    o_cnt = tl.where(other_scale == 0.0, 0, non_visual_count)
    for start in range(0, o_cnt, block_rows):
        slot = start + tl.arange(0, block_rows)
        tok = tl.load(rows + slot, mask=slot < o_cnt, other=0).to(tl.int64)
        vals = tl.load(
            x + tok[:, None] * stride_s + cols[None, :] * stride_d,
            mask=slot[:, None] < o_cnt,
            other=0,
        ).to(tl.float32)
        o_sum += tl.sum(vals, axis=0)

    mean = v_sum * (visual_scale / tl.maximum(visual_count, 1))
    mean += o_sum * (other_scale / tl.maximum(non_visual_count, 1))
    tl.store(out + bh * head_dim + cols, mean)


def _launch_modality_k_mean(
    k: torch.Tensor,
    selection: _Selection,
    k_rows: int,
    visual_weight: float,
    heads: int | None = None,
) -> torch.Tensor:
    """heads: the Q head count of the result, a multiple of the heads of k (None: those of k); head h takes head
    h // (heads / Hkv) of k."""
    batch, seq_len, kv_heads, dim = k.shape
    heads = kv_heads if heads is None else heads
    out = torch.zeros((batch, heads, dim), dtype=torch.float32, device=k.device)
    if not k.numel():
        return out
    rows, non_visual, valid = selection
    other_weight = 1.0 - visual_weight
    stride_b, stride_s, stride_h, stride_d = k.stride()
    _modality_k_mean_kernel[(batch * heads,)](
        k,
        rows,
        non_visual,
        valid,
        out,
        min(k_rows, seq_len),
        seq_len,
        heads,
        heads // kv_heads,
        dim,
        stride_b,
        stride_s,
        stride_h,
        stride_d,
        rows.shape[0] > 1,
        visual_weight,
        other_weight,
        32,
    )
    return out


def modality_k_mean(
    k: torch.Tensor,
    token_tags: torch.Tensor,
    tokens: torch.Tensor | None,
    *,
    k_rows: int,
    visual_weight: float = VISUAL_WEIGHT,
    heads: int | None = None,
) -> torch.Tensor:
    """Return the modality-weighted FP32 mean of K in input coordinates, contiguous [B, H, 128].

    Uses the same visual draw and visual_weight / (1 - visual_weight) weighting as modality_grams.
    k is [B,S,Hkv,128]. heads is the Q head count H, a multiple of Hkv (None: Hkv); head h of the result is that of
    head h // (H / Hkv) of k, as in modality_grams.
    """
    if type(visual_weight) not in (int, float) or not 0.0 <= visual_weight <= 1.0:
        raise ValueError(f"visual_weight must be a number between 0 and 1, got {visual_weight!r}")
    if k.ndim != 4 or k.shape[-1] != HEAD_DIM:
        raise ValueError(f"k must have shape [B,S,H,{HEAD_DIM}]")
    if not k.is_cuda or k.dtype != torch.bfloat16:
        raise ValueError("k must be a bfloat16 CUDA tensor")
    batch, seq_len, kv_heads, dim = k.shape
    heads = kv_heads if heads is None else heads
    if type(heads) is not int or kv_heads == 0 or heads <= 0 or heads % kv_heads:
        raise ValueError(
            f"heads must be a positive multiple of the {kv_heads} heads of k, got {heads!r}"
        )
    if token_tags.numel() != seq_len:
        raise ValueError(f"token_tags must hold {seq_len} tags, got {tuple(token_tags.shape)}")
    if tokens is not None and (tokens.dtype != torch.bool or tokens.shape != (batch, seq_len)):
        raise ValueError(f"tokens must be a bool tensor of shape {(batch, seq_len)}")
    if type(k_rows) is not int or k_rows < 0:
        raise ValueError("k_rows must be a nonnegative integer visual row budget")
    capture_graph(k.device)
    if not k.numel():
        return torch.zeros((batch, heads, dim), dtype=torch.float32, device=k.device)
    with torch.cuda.device(k.device):
        return _launch_modality_k_mean(
            k, _ordered_rows(token_tags, tokens, k.device), k_rows, float(visual_weight), heads
        )


def modality_grams_and_k_mean(
    q: torch.Tensor,
    k: torch.Tensor,
    token_tags: torch.Tensor | None,
    tokens: torch.Tensor | None,
    *,
    q_rows: int,
    k_rows: int,
    visual_weight: float = VISUAL_WEIGHT,
    kv_token_tags: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (grams, k_mean) computed from one _ordered_rows sort of the tags of each operand. k may hold grouped
    heads as in modality_grams; both results are at the head count of q."""
    selections = _modality_selections(
        q, k, token_tags, tokens, kv_token_tags, q_rows, k_rows, visual_weight
    )
    batch, _, heads, dim = q.shape
    if selections is None:
        return (
            torch.zeros((2, batch, heads, dim, dim), dtype=torch.float32, device=q.device),
            torch.zeros((batch, heads, dim), dtype=torch.float32, device=q.device),
        )
    visual_weight = float(visual_weight)
    with torch.cuda.device(q.device):
        grams = _launch_modality_grams(q, k, *selections, q_rows, k_rows, visual_weight)
        k_mean = _launch_modality_k_mean(k, selections[1], k_rows, visual_weight, heads)
        return grams, k_mean


def _prefix_mask(
    tokens: torch.Tensor | None,
    valid_seq_lens: torch.Tensor,
    seq_len_kv: int,
    device: torch.device,
) -> torch.Tensor:
    """Build ``arange(seq_len_kv) < valid_seq_lens[:, None]``, reusing it by caller mask identity."""

    def _compute_mask() -> torch.Tensor:
        positions = torch.arange(seq_len_kv, dtype=torch.int32, device=device)
        return positions < valid_seq_lens[:, None]

    if tokens is None:
        return _compute_mask()
    return _cached_call(
        _prefix_masks,
        _KEPT_DRAWS,
        (tokens,),
        (seq_len_kv,),
        device,
        _compute_mask,
        non_inference=True,
    )


def smoothing_basis_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    rank: tuple[int, int],
    tokens: torch.Tensor | None,
    valid_seq_lens: torch.Tensor | None,
    token_tags: torch.Tensor | None,
    *,
    q_rate: float,
    k_rate: float,
    min_rows: int,
    qk: str | None = None,
    qk_smoothing: bool = False,
    kv_token_tags: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Return the rows, grams and k_mean arguments of prepare for a call.

    A tagged sequence gets modality-weighted Grams from modality_grams at VISUAL_WEIGHT, and with qk_smoothing the
    matching K mean from the same sort of token_tags. An untagged sequence gets sampled rows from sample_rows. The
    rows are one draw when Q and K have equal lengths and sample budgets and a pair of draws otherwise. All three
    results are None without compensation channels (qk_smoothing samples Q and K directly on chip).

    * rank is the rank (r_q, r_k) that rank_pair returns for QK format qk.
    * tokens is the caller's mask [B, SK], or None. The sampler keeps its last draws by mask identity and version.
    * valid_seq_lens is the int32 [B] count of leading tokens per sample on the q device, or None without a mask.
      With SK != SQ or with kv_token_tags, tokens and valid_seq_lens mark the keys alone.
    * q_rate, k_rate and min_rows give the sample budgets of Q and K as in sample_count. min_rows is capped at the
      length of each.
    * kv_token_tags [SK] tags the keys apart from the queries, as in modality_grams.
    * Without tags, cross-attention (SK != SQ) draws the rows of K uniformly over its valid keys.
    """
    if rank == (0, 0):
        return None, None, None
    seq_len, seq_len_kv = q.shape[1], k.shape[1]
    q_budget, k_budget = (
        min(n, sample_count(n, rank, rate, min(min_rows, n), qk=qk))
        for n, rate in ((seq_len, q_rate), (seq_len_kv, k_rate))
    )
    if token_tags is not None or kv_token_tags is not None:
        if valid_seq_lens is not None:
            tokens = _prefix_mask(tokens, valid_seq_lens, seq_len_kv, q.device)
        if qk_smoothing:
            grams, k_mean = modality_grams_and_k_mean(
                q,
                k,
                token_tags,
                tokens,
                q_rows=q_budget,
                k_rows=k_budget,
                visual_weight=VISUAL_WEIGHT,
                kv_token_tags=kv_token_tags,
            )
            return None, grams, k_mean
        grams = modality_grams(
            q,
            k,
            token_tags,
            tokens,
            q_rows=q_budget,
            k_rows=k_budget,
            visual_weight=VISUAL_WEIGHT,
            kv_token_tags=kv_token_tags,
        )
        return None, grams, None
    # with keys of another length, tokens marks the keys alone
    q_tokens = tokens if seq_len_kv == seq_len else None
    rows = sample_rows(
        seq_len, q.device, rank, q_tokens, rate=q_rate, min_rows=min(min_rows, seq_len), qk=qk
    )
    if (seq_len_kv, k_budget) == (seq_len, q_budget):
        return rows, None, None
    if tokens is not None and q_tokens is None:
        # the rows of q and of k are both per batch element or both shared (one flag of the tcgen05 preparation)
        rows = rows[None].expand(q.shape[0], -1).contiguous()
    return (
        (
            rows,
            sample_rows(
                seq_len_kv,
                q.device,
                rank,
                tokens,
                rate=k_rate,
                min_rows=min(min_rows, seq_len_kv),
                qk=qk,
            ),
        ),
        None,
        None,
    )


def basis_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    rank: tuple[int, int],
    tokens: torch.Tensor | None,
    valid_seq_lens: torch.Tensor | None,
    token_tags: torch.Tensor | None,
    *,
    q_rate: float,
    k_rate: float,
    min_rows: int,
    qk: str | None = None,
    qk_smoothing: bool = False,
    kv_token_tags: torch.Tensor | None = None,
) -> tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor | None]:
    """Return the rows and grams arguments of prepare for a call (smoothing_basis_inputs). One of the two is None."""
    rows, grams, _ = smoothing_basis_inputs(
        q,
        k,
        rank,
        tokens,
        valid_seq_lens,
        token_tags,
        q_rate=q_rate,
        k_rate=k_rate,
        min_rows=min_rows,
        qk=qk,
        qk_smoothing=qk_smoothing,
        kv_token_tags=kv_token_tags,
    )
    return rows, grams
