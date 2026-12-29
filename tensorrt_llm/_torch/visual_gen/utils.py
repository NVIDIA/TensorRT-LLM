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
"""Utility functions for visual generation pipelines."""

from __future__ import annotations

import os
from collections import OrderedDict
from enum import IntEnum
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell._deco_eligibility import (
    indexed_device,
)
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping


class Modality(IntEnum):
    """Row modality of an attention call.

    The values are the DeCo-Attention kernel tags. Negative values mark padding.
    DeCo key ordering groups valid keys by ascending tag value, so larger values
    land later in the key sequence (``VISUAL``, then ``TEXT``, ``AUDIO``, ``ACTION``).
    """

    NONE = -1  # Padding.
    VISUAL = 0
    TEXT = 1
    AUDIO = 2
    ACTION = 3


_TAGS_CACHE_MAXSIZE = 64
_TAGS_CACHE: OrderedDict[tuple[tuple[tuple[Modality, int], ...], torch.device], torch.Tensor] = (
    OrderedDict()
)


def modality_tags(*runs: tuple[Modality, int], device: torch.device | str) -> torch.Tensor:
    """Return int32 tags [S] for the (modality, count) runs.

    Eager calls return a cached tensor (do not write to the result); captured calls reuse a warmed
    cached tensor when present, and compiled or cold captured calls build a new tensor.
    """
    runs = tuple((Modality(modality), count) for modality, count in runs)
    for _, count in runs:
        if type(count) is not int or count < 0:
            raise ValueError(f"Each run must have a nonnegative integer row count. Got {count!r}.")
    if torch.compiler.is_compiling():
        # Dynamo traces the build into the graph: no cache, no sync, no graph break.
        return _build_tags(runs, device)
    device = indexed_device(device)
    if device.type == "cuda" and torch.cuda.current_stream(device).is_capturing():
        cached = _TAGS_CACHE.get((runs, device))
        if cached is not None:
            return cached
        # Build the same non-inference tensor kind as the cached warmup tags so compiled guards match.
        with torch.inference_mode(False):
            return _build_tags(runs, device)
    tags = _cached_tags(runs, device)
    if device.type == "cuda":
        # Keep the cached storage alive on this stream if the entry is later evicted.
        tags.record_stream(torch.cuda.current_stream(device))
    return tags


def _build_tags(runs: tuple[tuple[Modality, int], ...], device: torch.device | str) -> torch.Tensor:
    parts = [
        torch.full((count,), int(modality), dtype=torch.int32, device=device)
        for modality, count in runs
        if count
    ]
    return torch.cat(parts) if parts else torch.empty(0, dtype=torch.int32, device=device)


def _cached_tags(runs: tuple[tuple[Modality, int], ...], device: torch.device) -> torch.Tensor:
    key = (runs, device)
    tags = _TAGS_CACHE.get(key)
    if tags is not None:
        _TAGS_CACHE.move_to_end(key)
        return tags
    # The row-order cache needs a version counter. Inference tensors do not have one.
    with torch.inference_mode(False):
        tags = _build_tags(runs, device)
    if device.type == "cuda":
        # Other streams can read the cached tags.
        torch.cuda.current_stream(device).synchronize()
    _TAGS_CACHE[key] = tags
    if len(_TAGS_CACHE) > _TAGS_CACHE_MAXSIZE:
        _TAGS_CACHE.popitem(last=False)
    return tags


def validate_kernel_tags(
    token_tags: Modality | torch.Tensor | None,
    kv_token_tags: Modality | torch.Tensor | None,
    seq_len: int,
    seq_len_kv: int,
    *,
    cross_attention: bool,
) -> None:
    """Validate ``token_tags`` and ``kv_token_tags`` without allocating tag tensors."""
    if not isinstance(token_tags, (Modality, torch.Tensor)):
        raise ValueError(f"DeCo-Attention requires token_tags. Got {token_tags!r}.")
    if (cross_attention or kv_token_tags is not None) and not isinstance(
        kv_token_tags, (Modality, torch.Tensor)
    ):
        raise ValueError(
            f"DeCo-Attention requires kv_token_tags as a Modality or a tensor. Got {kv_token_tags!r}."
        )
    _check_tags("token_tags", token_tags, seq_len)
    if kv_token_tags is None:
        if not isinstance(token_tags, Modality) and seq_len != seq_len_kv:
            raise ValueError("Q and K/V of different lengths need kv_token_tags.")
        return
    _check_tags("kv_token_tags", kv_token_tags, seq_len_kv)


def kernel_tags(
    token_tags: Modality | torch.Tensor | None,
    kv_token_tags: Modality | torch.Tensor | None,
    seq_len: int,
    seq_len_kv: int,
    device: torch.device,
    *,
    cross_attention: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Validate modality tags for a DeCo-Attention call and return ``(q_tags, kv_tags)``.

    * ``(None, None)``: each side has one modality (sampled uniformly).
    * ``(tags, None)``: shared self-attention tags for equal-length Q and K/V.
    * ``(q_tags, kv_tags)``: separate Q and K/V tag tensors when at least one side is a tensor;
      a scalar ``Modality`` on the other side becomes all-``VISUAL`` (zero) tags so that side is
      sampled uniformly as a single modality.
    """
    validate_kernel_tags(
        token_tags,
        kv_token_tags,
        seq_len,
        seq_len_kv,
        cross_attention=cross_attention,
    )
    if kv_token_tags is None:
        if isinstance(token_tags, Modality):
            return None, None
        return token_tags, None
    if (
        isinstance(token_tags, Modality)
        and isinstance(kv_token_tags, Modality)
        and (cross_attention or seq_len != seq_len_kv)
    ):
        return None, None
    return _tag_tensor(token_tags, seq_len, device), _tag_tensor(kv_token_tags, seq_len_kv, device)


def _check_tags(name: str, tags: Modality | torch.Tensor, length: int) -> None:
    if tags is Modality.NONE:
        raise ValueError(f"{name} cannot be Modality.NONE.")
    if isinstance(tags, torch.Tensor) and tags.shape != (length,):
        raise ValueError(f"{name} must hold {length} tags. Got shape {tuple(tags.shape)}.")


def _tag_tensor(tags: Modality | torch.Tensor, length: int, device: torch.device) -> torch.Tensor:
    if isinstance(tags, Modality):
        return modality_tags((Modality.VISUAL, length), device=device)
    return tags


def make_noise_generator(seed: int, device: torch.device | str) -> torch.Generator:
    """Create the RNG used to sample a pipeline's initial noise.

    Defaults to an **on-device** generator (``device``), matching mainstream
    diffusion serving (vLLM-omni and SGLang-Diffusion default the noise generator
    to the compute device) and TRT-LLM's own LLM sampling path, so a fixed seed
    reproduces the same latent as before on a given GPU.

    Set ``TLLM_VISUALGEN_CPU_RNG=1`` to force a **CPU** generator instead: the
    caller samples on CPU and copies to the device (``diffusers.randn_tensor`` does
    this automatically), so a fixed seed yields an identical latent across GPU
    archs -- an on-device ``torch.randn`` keys its Philox stream to an
    SM-count-dependent thread grid, so e.g. sm_100 and sm_107 draw different noise
    for the same seed. Useful for cross-hardware validation or bit-reproducible
    serving, at the cost of one small host draw plus an H2D copy.

    If a per-request device choice is ever needed, promote this to a
    ``generator_device`` request/config field (as vLLM-omni / SGLang-Diffusion do).
    """
    gen_device = "cpu" if os.environ.get("TLLM_VISUALGEN_CPU_RNG") == "1" else device
    return torch.Generator(device=gen_device).manual_seed(seed)


@torch.compile
def postprocess_video_tensor(video: torch.Tensor) -> torch.Tensor:
    """Post-process video tensor from VAE decoder output to final format.

    This is a more efficient implementation than using VideoProcessor for single-batch cases,
    as it avoids loop overhead and processes the entire batch with vectorized operations.

    Args:
        video: Video tensor in (B, C, T, H, W) format from VAE decoder

    Returns:
        Post-processed video tensor in (B, T, H, W, C) uint8 format.

    Note:
        Assumes video values are in [-1, 1] range (standard VAE decoder output).
    """
    # Convert to (B, T, H, W, C) format
    video = video.permute(0, 2, 3, 4, 1)  # (B, C, T, H, W) -> (B, T, H, W, C)

    # Normalize to [0, 1] range
    video = (video / 2 + 0.5).clamp(0, 1)

    # Convert to uint8
    video = (video * 255).round().to(torch.uint8)

    return video


def as_tuple(x):
    return x if isinstance(x, tuple) else (x, x)


def classify_worker_error(exc: BaseException) -> str | None:
    """Failure class for the response channel: "client", "capacity", or None.

    Keyed off built-in exception types rather than a VisualGen-specific
    hierarchy: ``ValueError`` means the request's content was unusable
    (400), ``MemoryError`` means a valid request did not fit (503), and
    anything else is an unclassified runtime failure (500). Detail travels
    in the message. ``torch.cuda.OutOfMemoryError`` is spelled out because
    it derives from ``RuntimeError``, not ``MemoryError``.
    """
    if isinstance(exc, (MemoryError, torch.cuda.OutOfMemoryError)):
        return "capacity"
    if isinstance(exc, ValueError):
        return "client"
    return None


def synchronize_media_prepare_status(exc: Exception | None) -> None:
    """All-rank convergence point between media prepare and model collectives.

    Every rank decodes/prepares its media independently; a rank that failed
    while others proceed into the transformer's collectives would hang the
    job. All ranks call this with their local outcome; if any failed, the
    lowest failing rank's error class + message is broadcast, the failing
    rank(s) re-raise their own exception, and every healthy rank raises a
    reconstructed equivalent in lockstep. Runs on CPU tensors so
    the hybrid (``cpu:gloo``) process group carries it even when the failure
    was CUDA/NVDEC initialization. Converges *caught* failures only — a fatal
    process or context death is beyond its reach.
    """
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        if exc is not None:
            raise exc
        return

    healthy_sentinel = 2**31 - 1
    rank = dist.get_rank()
    flag = torch.tensor([rank if exc is not None else healthy_sentinel], dtype=torch.int64)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    failing_rank = int(flag.item())
    if failing_rank == healthy_sentinel:
        return

    payload = [None]
    if rank == failing_rank:
        payload = [(classify_worker_error(exc), str(exc))]
    dist.broadcast_object_list(payload, src=failing_rank)

    if exc is not None:
        raise exc
    kind, message = payload[0]
    message = f"[rank {failing_rank}] {message}"
    if kind == "client":
        raise ValueError(message)
    if kind == "capacity":
        raise MemoryError(message)
    raise RuntimeError(message)


class SequenceSharder:
    """Block-shard / all-gather a tensor along its sequence dimension.

    A single ``SequenceSharder`` collapses the per-model
    ``if attn2d / elif ulysses / elif ring / else`` dispatch and the hand-rolled
    shard / gather of hidden states + RoPE into one model-agnostic helper.

    Built from a :class:`VisualGenMapping` via :meth:`from_vgm`, the sharder
    uses ``vgm.seq_size / seq_rank / seq_group`` so the same call sites work
    uniformly for sequence parallelism (CP × Ulysses).

    Models call ``shard(...)`` / ``gather(...)`` / ``shard_rope(...)`` directly;
    when the sharder is inactive (``size == 1``) every
    method is a no-op pass-through so the call sites do not need an
    ``if is_active`` guard.

    The sharder is intentionally model-agnostic: dimensions are passed
    explicitly at every call site and no model-specific shape conventions
    leak in (the sole exception is :meth:`shard_rope`, which infers the
    seq axis from a ``seq_len`` argument).
    """

    # True on TokenShardedSequenceSharder (parallel/token_sharded_tp.py).
    token_sharded_tp = False

    def __init__(
        self,
        size: int,
        rank: int,
        group: Optional[ProcessGroup],
        gather_index: Optional[List[int]] = None,
    ):
        self._size = size
        self._rank = rank
        self._group = group
        # Optional shard-order permutation: gather_index[s] = the GROUP rank that
        # holds shard s. Needed when shard indices don't follow group-rank order
        # (dist.new_group sorts its rank list, so a group built from a permuted
        # rank list still numbers members by ascending global rank).
        if gather_index is not None and sorted(gather_index) != list(range(size)):
            raise ValueError(
                f"gather_index must be a permutation of range({size}), got {gather_index}"
            )
        self._gather_index = gather_index

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------
    @classmethod
    def from_vgm(
        cls,
        vgm: Optional[VisualGenMapping],
        *,
        num_attention_heads: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
    ) -> "SequenceSharder":
        """Build a sharder from a :class:`VisualGenMapping`.

        Uses ``(cp_size * ulysses_size, seq_rank, seq_group)`` so the same
        sharder works for ring, attn2d, ulysses, ring + ulysses, and attn2d + ulysses.

        Validates head divisibility only when Ulysses is part of the seq
        group — ring and attn2d shard the sequence axis and have no
        head-count constraint.
        """
        if vgm is None:
            return cls(size=1, rank=0, group=None)

        size = vgm.seq_size
        rank = vgm.seq_rank
        group = vgm.seq_group()

        if size > 1 and group is None:
            raise ValueError(
                "SequenceSharder.from_vgm requires vgm.seq_group to be set when "
                f"vgm.seq_size ({size}) > 1; otherwise gather() would call "
                "dist.all_gather(..., group=None) and use the default process group."
            )

        if size > 1 and vgm.ulysses_size > 1:
            for label, count in (
                ("num_attention_heads", num_attention_heads),
                ("num_kv_heads", num_kv_heads),
            ):
                if count is not None and count % vgm.ulysses_size != 0:
                    raise ValueError(
                        f"{label}={count} must be divisible by ulysses_size={vgm.ulysses_size}"
                    )

        return cls(size=size, rank=rank, group=group)

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    @property
    def is_active(self) -> bool:
        return self._size > 1

    @property
    def size(self) -> int:
        return self._size

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def group(self) -> Optional[ProcessGroup]:
        return self._group

    # ------------------------------------------------------------------
    # Shard
    # ------------------------------------------------------------------
    def shard(
        self,
        tensor: Optional[torch.Tensor],
        dim: int = 1,
        *,
        expected_seq_len: Optional[int] = None,
        pad_to_multiple: bool = False,
    ) -> Optional[torch.Tensor]:
        """Contiguous block-shard ``tensor`` along ``dim``.

        Returns ``tensor`` unchanged when:
          * the sharder is inactive (``size == 1``),
          * ``tensor is None``,
          * ``expected_seq_len`` is given and ``tensor.shape[dim]`` doesn't
            match — used by LTX2 to skip dataclass fields whose seq axis
            doesn't line up with the field being sharded.

        When ``pad_to_multiple`` is ``True``, the sequence dim is right-padded
        with zeros to a multiple of ``size`` before sharding.  The matching
        :meth:`gather` call must then pass ``unpad_to`` to slice the padding
        back off.
        """
        if tensor is None or not self.is_active:
            return tensor

        seq_len = tensor.shape[dim]
        if expected_seq_len is not None and seq_len != expected_seq_len:
            return tensor

        if pad_to_multiple and seq_len % self._size != 0:
            pad = self._size - (seq_len % self._size)
            pad_shape = list(tensor.shape)
            pad_shape[dim] = pad
            tensor = torch.cat([tensor, tensor.new_zeros(pad_shape)], dim=dim)
            seq_len = tensor.shape[dim]

        if seq_len % self._size != 0:
            raise ValueError(
                f"Sequence length ({seq_len}) along dim {dim} is not "
                f"divisible by SequenceSharder.size ({self._size}). "
                f"Pass pad_to_multiple=True or adjust input dimensions."
            )

        chunk = seq_len // self._size
        start = self._rank * chunk
        idx = [slice(None)] * tensor.ndim
        idx[dim] = slice(start, start + chunk)
        # A dim>=1 block slice is non-contiguous when a leading dim is >1 (e.g.
        # batched CFG B=2); fused DiT kernels need a dense buffer. No-op at B==1.
        return tensor[tuple(idx)].contiguous()

    def shard_per_sample(self, table: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Return the per-sample ``[B, ...]`` table for the local tokens.

        Unchanged here: every rank holds all ``B`` samples (token-sharded TP slices it to the
        rank's sample groups).
        """
        return table

    def shard_rope(
        self,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        seq_len: int,
        *,
        seq_dim: int,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Shard a ``(cos, sin)`` RoPE pair along its sequence axis.

        Callers must pass ``seq_dim`` explicitly based on the known RoPE
        layout at the call site.
        """
        if rope is None or not self.is_active:
            return rope

        cos, sin = rope
        d = seq_dim if seq_dim >= 0 else cos.ndim + seq_dim
        if d < 0 or d >= cos.ndim:
            raise ValueError(f"seq_dim ({seq_dim}) is out of range for RoPE ndim ({cos.ndim}).")
        if cos.shape[d] != seq_len:
            raise ValueError(
                f"RoPE seq_dim ({d}) has size {cos.shape[d]}, expected seq_len ({seq_len})."
            )
        return (self.shard(cos, dim=d), self.shard(sin, dim=d))

    # ------------------------------------------------------------------
    # Gather
    # ------------------------------------------------------------------
    def gather(
        self,
        tensor: torch.Tensor,
        dim: int = 1,
        *,
        unpad_to: Optional[int] = None,
    ) -> torch.Tensor:
        """All-gather ``tensor`` along ``dim``.

        No-op when sharder is inactive.  ``unpad_to`` slices the gathered
        tensor's ``dim`` back to the given length; pair with
        ``shard(..., pad_to_multiple=True)`` to round-trip through padding.
        """
        if not self.is_active:
            return tensor

        tensor = tensor.contiguous()
        parts = [torch.empty_like(tensor) for _ in range(self._size)]
        dist.all_gather(parts, tensor, group=self._group)
        if self._gather_index is not None:
            parts = [parts[g] for g in self._gather_index]
        out = torch.cat(parts, dim=dim)

        if unpad_to is not None:
            idx = [slice(None)] * out.ndim
            idx[dim] = slice(0, unpad_to)
            out = out[tuple(idx)]
        return out
