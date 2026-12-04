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
"""Inputs of the DeCo preparation shared by all kernel families: rank_pair, sample_rows, modality_grams, hadamard
and the record of the compensation of a call that the host API hands to a family (Compensation). What the
functions need is built on first use and kept: the default rows per sequence length, row count and device,
the priorities of the drawn tokens and the rotation per device. Building them is not capturable, so a first use under
CUDA graph capture raises (the rule of a capture: api.py). The last two draws of given tokens are kept as well, for
the calls of a forward that pass the same tensors."""

import functools
from contextlib import nullcontext
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from . import target
from .constants import HEAD_DIM, MIN_SAMPLE_ROWS, QK_BLOCK, SAMPLE_FRAC
from .runtime import Basis, not_under_capture

# Key of a position that a draw of given tokens does not take, above every priority.
_NOT_DRAWN = 1 << 30
# Smallest number of positions a priority table is built for.
_MIN_PRIORITIES = 1 << 16
# The last draws of given tokens outside a capture, the newest first: per draw its key (token_tags, tokens, their
# version counters, s, device, row count, prefix mode), its rows and the event of their completion on the draw stream.
# Two are kept: the rows of Q and the rows of K of a call may be draws of two rates.
_KEPT_DRAWS = 2
_token_draws = []


class Compensation(NamedTuple):
    """The compensation of a call of prepare, as the host API resolved it for a kernel family.

    rank          (r_q, r_k): the channels of the Q-residual and of the K-residual term
    bases         the kind: "shared" (one basis for both terms) or, with two terms, "separate" (each term on the
                  basis of the other operand)
    gram_weight   internal Q contribution for the eigensolver, as determined by the rank and basis kind
    rows_q, rows_k    int32 [m] or [B, m]: the tokens that the Gram matrices of Q and of K are taken over, the same
                  tensor when one set serves both; None with caller-supplied grams or basis, or zero channels
    map_rows      with valid lengths: the rows are the default draw over the padded sequence, which the eigensolver
                  maps into each valid prefix (row r stands for token floor(r n / S) of n valid tokens); otherwise
                  they are taken as given (a row at or past a length stands for the last valid token)
    basis         None, or the caller's basis, which the kernels read in place: no eigensolver runs and the rows are
                  not read
    grams         None, or contiguous FP32 [2, B, H, 128, 128] containing the unnormalized Gq and Gk
    """

    rank: tuple[int, int]
    bases: str
    gram_weight: float
    rows_q: torch.Tensor | None
    rows_k: torch.Tensor | None
    map_rows: bool
    basis: Basis | None
    grams: torch.Tensor | None = None


def rank_pair(rank: int | tuple[int, int] | list[int] | None) -> tuple[int, int]:
    """Return the rank (r_q, r_k), the channels of the Q-residual and of the K-residual compensation term, of a rank
    argument: None (the target's default rank for each), an int r (r each) or a pair, a tuple or a list
    of two ints. ValueError for any other value, bools and floats among them, and unless both are multiples of
    QK_BLOCK from 0 up whose sum is within the target's max_comp_channels()."""
    if rank is None:
        default = target.default_rank()
        return default, default
    return _explicit_rank(rank, target.family().max_comp_channels())


def _explicit_rank(rank: int | tuple[int, int] | list[int], limit: int | None) -> tuple[int, int]:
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
) -> int:
    """Return the number of sampled tokens of a sequence of s tokens: floor(s rate), at least min_rows.

    * rank: a rank argument (rank_pair), checked whatever the other arguments.
    * rate: None is 1 / SAMPLE_FRAC; a fraction of the tokens in (0, 1], a float (or the int 1).
    * min_rows: None is twice the channels of the larger compensation term of the rank, at least MIN_SAMPLE_ROWS; an
      int from 1 up.
    """
    return _sample_count(s, rank_pair(rank), rate, min_rows)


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


def _indexed(device: torch.device | str) -> torch.device:
    """Return the device with its index ("cuda": the current CUDA device), so that cached tensors stay per device."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _version(tensor: torch.Tensor | None) -> int | None:
    """Return the version counter of a tensor, which a write in place advances; None for no tensor and for an
    inference tensor, which has none."""
    return None if tensor is None or tensor.is_inference() else tensor._version


def _capture_graph(device: torch.device) -> torch.cuda.CUDAGraph | None:
    """Get the capturing PyTorch graph that owns temporary allocations, or None in eager mode."""
    if device.type != "cuda" or not torch.cuda.current_stream(device).is_capturing():
        return None
    with torch.cuda.device(device):
        try:
            graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
        except RuntimeError:
            # A CUDA runtime capture is not registered with the PyTorch allocator.
            graph = None
    if not isinstance(graph, torch.cuda.CUDAGraph):
        raise RuntimeError(
            "DeCo operations that allocate temporary tensors require torch.cuda.CUDAGraph during capture."
        )
    return graph


def _on_current_stream(cached: tuple[torch.Tensor, torch.cuda.Event | None]) -> torch.Tensor:
    """Wait for a cached tensor on its consumer stream. An eager call warms it before capture."""
    tensor, ready = cached
    if ready is not None:
        stream = torch.cuda.current_stream(tensor.device)
        if not stream.is_capturing():
            stream.wait_event(ready)
    return tensor


def _tags_and_priorities(
    token_tags: torch.Tensor, s: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the flat modality tags and the same seeded priority per position for both kinds of draw."""
    if token_tags.numel() != s:
        raise ValueError(f"token_tags must hold {s} tags, got {tuple(token_tags.shape)}")
    tags = token_tags.to(device).reshape(-1)
    capacity = max(_MIN_PRIORITIES, 1 << (s - 1).bit_length())
    priority = _on_current_stream(_priorities(device, capacity))
    return tags, priority[:s]


def sample_rows(
    s: int,
    device: torch.device | str = "cuda",
    token_tags: torch.Tensor | None = None,
    rank: int | tuple[int, int] | list[int] | None = None,
    tokens: torch.Tensor | None = None,
    *,
    rate: float | None = None,
    min_rows: int | None = None,
    prefix: bool = False,
) -> torch.Tensor:
    """Return the draw of the tokens that estimate a compensation basis: int32 indices, for
    m = sample_count(s, rank, rate, min_rows) [min(m, s)] of the default draw, [m] with token_tags, [B, m] with
    `tokens`.

    * Default draw (neither token_tags nor tokens): the first min(m, s) tokens of a permutation from a CUDA generator
      seeded 0, built once per length, m and device: the same tokens every call, and the draw of a smaller m is the
      start of a larger one's.
    * token_tags (integer tensor [s]) marks the modality of every token of a packed multimodal sequence: 0 video,
      positive text or audio, negative padding (never drawn). The tagged draw takes half its rows from the text and
      audio tokens, so both groups weigh equally in the basis where the video tokens would otherwise leave the others
      almost unsampled.
        - A group with fewer tokens than its share gives them all and the other group fills the draw.
        - A sequence with fewer than m tokens repeats its draw; one without tokens gets row 0.
        - A group gives its tokens in a fixed pseudo-random order of the positions: the same tags, the same rows.
    * tokens (bool tensor [B, s]): True where a batch element holds a token, whatever the tag of the position. Without
      token_tags the draw takes the valid tokens in the order of the default permutation and repeats them if needed.
      With prefix=True, use the first n positions of each sample, where n is the number of True entries in its
      mask. This follows the kernels' valid prefix lengths and lets repeated calls reuse the original mask's draw.
    * A draw with token_tags or tokens runs on the device and reads nothing back to the host: a torch.cuda.CUDAGraph
      can capture it. Outside a capture the last _KEPT_DRAWS are reused when all supplied tensors have version counters
      and their identities and versions match. Inference tensors have no version counter and are sampled again.
    * The rows may be shared with later calls; clone them before writing. A CPU draw uses the requested channels
      or the minimum sampling floor with no rank, independent of GPU architecture.
    """
    device = _indexed(device)
    graph = (
        _capture_graph(device) if s == 0 or token_tags is not None or tokens is not None else None
    )
    if device.type == "cpu":
        pair = (0, 0) if rank is None else _explicit_rank(rank, None)
        m = _sample_count(s, pair, rate, min_rows)
    else:
        m = sample_count(s, rank, rate, min_rows)
    if tokens is not None and (
        tokens.dtype != torch.bool or tokens.dim() != 2 or tokens.shape[1] != s
    ):
        raise ValueError(f"tokens must be a bool tensor [B, {s}], got {tuple(tokens.shape)}")
    if s == 0:
        if token_tags is not None and token_tags.numel() != 0:
            raise ValueError(f"token_tags must hold 0 tags, got {tuple(token_tags.shape)}")
        shape = (m,) if token_tags is not None else (0,)
        if tokens is not None:
            shape = (tokens.shape[0], m)
        return torch.zeros(shape, dtype=torch.int32, device=device)
    if token_tags is None and tokens is None:
        return _on_current_stream(_sample_rows(s, device, m))
    # Even a hit in the draw cache must warm the rank table needed by a subsequent capture.
    rank_table = _permutation_ranks(s, device) if token_tags is None else None
    tag_version, token_version = _version(token_tags), _version(tokens)
    key = None
    if (
        graph is None
        and (token_tags is None or tag_version is not None)
        and (tokens is None or token_version is not None)
    ):
        key = (token_tags, tokens, tag_version, token_version, s, device, m, prefix)
        for kept, rows, drawn in _token_draws:
            if kept[0] is token_tags and kept[1] is tokens and kept[2:] == key[2:]:
                if drawn is not None:
                    # Wait for the producer and keep this storage live on the consumer after cache eviction.
                    stream = torch.cuda.current_stream(device)
                    stream.wait_event(drawn)
                    rows.record_stream(stream)
                return rows
    token_counts = None
    if tokens is not None:
        tokens = tokens.to(device)
        if token_tags is None or prefix:
            token_counts = tokens.sum(-1, keepdim=True)
            if prefix:
                tokens = torch.arange(s, device=device) < token_counts
    k = min(m, s)
    slot = torch.arange(m, device=device)
    if token_tags is None:
        assert rank_table is not None and token_counts is not None
        priority = _on_current_stream(rank_table)
        if graph is not None:
            graph.retain_object(priority, synchronize_before_release=True)
        elif priority.is_cuda:
            # Eviction can precede the last consumer stream's read.
            priority.record_stream(torch.cuda.current_stream(device))
        drawn_rows = torch.where(tokens, priority, s).topk(k, largest=False).indices
        num_drawn = token_counts.clamp(max=m)
        index = slot % num_drawn.clamp(min=1)
    else:
        tags, priority = _tags_and_priorities(token_tags, s, device)
        if tokens is not None:
            tags = torch.where(tokens, tags, -1)
        # Video tokens and the others, one group per leading index.
        groups = torch.stack([tags == 0, tags > 0])
        # The first k tokens of each group in priority order; behind the tokens of a shorter group come positions
        # that no slot below reads.
        video_rows, other_rows = (
            torch.where(groups, priority, _NOT_DRAWN).topk(k, largest=False).indices
        )
        num_video, num_other = groups.sum(-1, keepdim=True)
        take_other = num_other.clamp(max=m // 2)
        take_video = torch.minimum(num_video, m - take_other)
        take_other = torch.minimum(num_other, m - take_video)
        num_drawn = take_video + take_other
        slot = slot % num_drawn.clamp(min=1)
        index = torch.where(slot < take_video, slot, slot - take_video + k)
        drawn_rows = torch.cat([video_rows, other_rows], dim=-1)
    # Slot j holds draw j modulo the number drawn, the video tokens first: a short draw repeats.
    rows = drawn_rows.gather(-1, index)
    rows = rows.masked_fill(num_drawn == 0, 0).to(torch.int32)
    if key is not None:
        drawn = torch.cuda.current_stream(device).record_event() if device.type == "cuda" else None
        _token_draws.insert(0, (key, rows, drawn))
        del _token_draws[_KEPT_DRAWS:]
    return rows


@functools.cache
def _priorities(
    device: torch.device, capacity: int
) -> tuple[torch.Tensor, torch.cuda.Event | None]:
    """Return the int32 priorities below `capacity` and their CUDA ready event. Position i has the same distinct
    30-bit priority whatever the capacity, so a tagged sequence draws the same rows in every process."""
    not_under_capture(device, "priorities of the drawn tokens")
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


@functools.lru_cache(maxsize=4)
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


@functools.cache
def hadamard(device: torch.device | str) -> torch.Tensor:
    """Return the rotation of Q and K: the BF16 [HEAD_DIM, HEAD_DIM] Hadamard matrix with rows scaled by random signs
    (H H^T = HEAD_DIM I, exact in BF16; the signs of a generator seeded 0), built once per device (its host-to-device
    copy synchronizes)."""
    indexed = _indexed(device)
    if indexed != device:
        return hadamard(indexed)
    not_under_capture(device, "rotation matrix")
    h = torch.ones(1, 1, device="cpu")
    while h.shape[0] < HEAD_DIM:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    signs = torch.randint(
        0, 2, (HEAD_DIM,), generator=torch.Generator("cpu").manual_seed(0), device="cpu"
    )
    signs = signs * 2 - 1
    return (signs[:, None] * h).to(device=device, dtype=torch.bfloat16)


def _ordered_rows(
    tags: torch.Tensor, tokens: torch.Tensor | None, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack all valid text/audio in sequence order, then valid visuals in the tagged sampler's order."""
    seq_len = tags.numel()
    tags, priority = _tags_and_priorities(tags, seq_len, device)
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
    x += batch * stride_b + head * stride_h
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


def modality_grams(
    q: torch.Tensor,
    k: torch.Tensor,
    token_tags: torch.Tensor,
    tokens: torch.Tensor | None,
    *,
    q_rows: int,
    k_rows: int,
    visual_weight: float,
) -> torch.Tensor:
    """Return raw FP32 Q and K Grams in input coordinates, contiguous [2,B,H,128,128].

    For each operand and sample, take up to its row budget of valid visual tokens (tag 0)
    and every valid text/audio token (positive tags). Their mean outer products have weights
    visual_weight and 1 - visual_weight. A sole group has weight 1 and an empty sample yields
    zero. Negative tags and false mask entries are excluded. Q and K share the visual draw.
    """
    if type(visual_weight) not in (int, float) or not 0.0 <= visual_weight <= 1.0:
        raise ValueError(f"visual_weight must be a number between 0 and 1, got {visual_weight!r}")
    if q.ndim != 4 or q.shape[-1] != HEAD_DIM or q.shape != k.shape:
        raise ValueError(f"q and k must both have shape [B,S,H,{HEAD_DIM}]")
    if not q.is_cuda or k.device != q.device or q.dtype != torch.bfloat16 or k.dtype != q.dtype:
        raise ValueError("q and k must be bfloat16 tensors on the same CUDA device")
    batch, seq_len, heads, dim = q.shape
    if token_tags.numel() != seq_len:
        raise ValueError(f"token_tags must hold {seq_len} tags, got {tuple(token_tags.shape)}")
    if tokens is not None and (tokens.dtype != torch.bool or tokens.shape != (batch, seq_len)):
        raise ValueError(f"tokens must be a bool tensor of shape {(batch, seq_len)}")
    if any(type(budget) is not int or budget < 0 for budget in (q_rows, k_rows)):
        raise ValueError("q_rows and k_rows must be nonnegative integer visual row budgets")
    _capture_graph(q.device)
    shape = (2, batch, heads, dim, dim)
    if not q.numel():
        return torch.zeros(shape, dtype=torch.float32, device=q.device)

    # Form the complement before narrowing the two kernel arguments to FP32.
    visual_weight = float(visual_weight)
    other_weight = 1.0 - visual_weight
    with torch.cuda.device(q.device):
        rows, non_visual, valid = _ordered_rows(token_tags, tokens, q.device)
        out = torch.empty(shape, dtype=torch.float32, device=q.device)
        tile = 64
        grid = (batch * heads, (dim // tile) ** 2)
        for x, budget, gram in ((q, q_rows, out[0]), (k, k_rows, out[1])):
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
                dim,
                stride_b,
                stride_s,
                stride_h,
                stride_d,
                tokens is not None,
                visual_weight,
                other_weight,
                tile,
                32,
            )
        return out
