# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.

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

"""Sequence padding, sharding and gathering for MiniMax-H3 Ulysses."""

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from .dense_attention import PADDED_ATTENTION

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping


class H3SequenceSharder:
    """Partition packed H3 rows for the token refiner and DiT (symmetric or U2 asymmetric)."""

    def __init__(self, mapping: "VisualGenMapping | None", *, num_attention_heads: int):
        self._dynamic_token_split: tuple[int, int, int] | None = None  # (seq_len, m0, m1)
        if mapping is None:
            self.size, self.rank, self.group = 1, 0, None
            return
        self.size = mapping.ulysses_size
        self.rank = mapping.ulysses_rank
        self.group = mapping.ulysses_group if self.size > 1 else None
        if self.size > 1 and self.group is None:
            raise ValueError("H3 sequence sharding requires a sequence process group.")
        if self.size > 1 and num_attention_heads % self.size:
            raise ValueError(
                f"num_attention_heads={num_attention_heads} must divide by "
                f"ulysses_size={mapping.ulysses_size}"
            )

    def _sync_swiglu_narrow_tail_guard(self) -> None:
        """Notify ``ffn_swiglu_cute`` whether asymmetric token splitting is active."""
        active = self.size == 2 and self._dynamic_token_split is not None
        try:
            from ..kernels.ffn_swiglu_cute import set_asym_token_split_active

            set_asym_token_split_active(active)
        except Exception:  # noqa: BLE001
            pass

    def set_dynamic_token_split(self, sequence_length: int, m0: int, m1: int) -> None:
        """Override the active per-step Ulysses-2 token split for ``sequence_length``."""
        seq = int(sequence_length)
        rows0, rows1 = int(m0), int(m1)
        if self.size != 2:
            raise ValueError(f"Dynamic U2 token split requires size==2, got size={self.size}.")
        if rows0 <= 0 or rows1 <= 0 or rows0 + rows1 < seq:
            raise ValueError(
                f"Invalid dynamic token split ({rows0}, {rows1}) for sequence_length={seq}."
            )
        self._dynamic_token_split = (seq, rows0, rows1)
        self._sync_swiglu_narrow_tail_guard()

    def clear_dynamic_token_split(self) -> None:
        """Clear any per-step dynamic token split override."""
        self._dynamic_token_split = None
        self._sync_swiglu_narrow_tail_guard()

    @property
    def dynamic_token_split(self) -> tuple[int, int, int] | None:
        return self._dynamic_token_split

    def plan_dit_split(self, sequence_length: int) -> tuple[tuple[int, ...], int]:
        """Return ``(token_counts_per_rank, trailing_pad)`` for a DiT packed sequence."""
        if self.size == 1:
            return (sequence_length,), 0
        dyn = self._dynamic_token_split
        if self.size == 2 and dyn is not None and dyn[0] == sequence_length:
            m0, m1 = dyn[1], dyn[2]
            pad = max(0, (m0 + m1) - sequence_length)
            return (m0, m1), pad
        pad = _padding_to_multiple(sequence_length, self.size)
        half = (sequence_length + pad) // self.size
        return (half,) * self.size, pad

    def shard(
        self,
        tensor: torch.Tensor,
        dim: int,
        *,
        token_counts: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if self.size == 1:
            return tensor
        if token_counts is not None:
            if len(token_counts) != self.size or sum(token_counts) != tensor.size(dim):
                raise ValueError(
                    f"H3 token_counts={token_counts} does not match dim size {tensor.size(dim)}."
                )
            start = sum(token_counts[: self.rank])
            length = token_counts[self.rank]
            return tensor.narrow(dim, start, length).contiguous()
        rows, remainder = divmod(tensor.size(dim), self.size)
        if remainder:
            raise ValueError(
                f"H3 padded sequence length {tensor.size(dim)} must divide by {self.size}."
            )
        return tensor.narrow(dim, self.rank * rows, rows).contiguous()

    def shard_rope(
        self,
        rope: tuple[torch.Tensor, torch.Tensor],
        *,
        seq_len: int,
        seq_dim: int,
        token_counts: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.size == 1:
            return rope
        cos, sin = rope
        if cos.size(seq_dim) != seq_len:
            raise ValueError(f"H3 RoPE has {cos.size(seq_dim)} rows, expected {seq_len}.")
        return (
            self.shard(cos, seq_dim, token_counts=token_counts),
            self.shard(sin, seq_dim, token_counts=token_counts),
        )

    def gather(
        self,
        tensor: torch.Tensor,
        dim: int,
        *,
        unpad_to: int,
        token_counts: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if self.size == 1:
            return tensor
        tensor = tensor.contiguous()
        if token_counts is not None and len(set(token_counts)) > 1:
            max_cnt = max(token_counts)
            my_cnt = token_counts[self.rank]
            if my_cnt < max_cnt:
                send = _pad_tensor_dim(tensor, dim, max_cnt - my_cnt)
            else:
                send = tensor
            parts = [torch.empty_like(send) for _ in range(self.size)]
            dist.all_gather(parts, send, group=self.group)
            trimmed = [parts[r].narrow(dim, 0, cnt) for r, cnt in enumerate(token_counts)]
            return torch.cat(trimmed, dim=dim).narrow(dim, 0, unpad_to)
        parts = [torch.empty_like(tensor) for _ in range(self.size)]
        dist.all_gather(parts, tensor, group=self.group)
        return torch.cat(parts, dim=dim).narrow(dim, 0, unpad_to)


def _padding_to_multiple(length: int, multiple: int) -> int:
    return (-length) % multiple if multiple > 1 else 0


def _pad_tensor_dim(
    tensor: torch.Tensor, dim: int, pad: int, fill_value: int | float | bool = 0
) -> torch.Tensor:
    if pad <= 0:
        return tensor
    shape = list(tensor.shape)
    shape[dim] = pad
    suffix = torch.full(shape, fill_value, dtype=tensor.dtype, device=tensor.device)
    return torch.cat((tensor, suffix), dim=dim)


def _pad_rope(
    rope: tuple[torch.Tensor, torch.Tensor], pad: int, *, seq_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if pad <= 0:
        return rope
    cos, sin = rope
    return _pad_tensor_dim(cos, seq_dim, pad, 1.0), _pad_tensor_dim(sin, seq_dim, pad, 0.0)


def _trailing_valid_length(token_tags: torch.Tensor) -> int:
    """Count rows before the trailing -1 pad, or raise if padding sits in the middle."""
    valid = token_tags >= 0
    if valid.all():
        return int(token_tags.shape[0])
    # A trailing pad has one transition from valid to -1, so all valid rows sit in [:count].
    count = int(valid.sum().item())
    if not valid[:count].all():
        raise NotImplementedError(
            "TRTLLM attention requires trailing packed-row padding; use VANILLA or unquantized "
            "FLASHINFER for interior padding."
        )
    return count


def shard_refiner_inputs(
    hidden_states: torch.Tensor,
    sharder: H3SequenceSharder,
    backend: str,
    supports_key_padding_mask: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, int | None]:
    """Pad and shard a token-refiner prompt before its attention layers."""
    seq_len = hidden_states.shape[1]
    pad = _padding_to_multiple(seq_len, sharder.size)
    key_padding_mask = None
    if pad:
        if not supports_key_padding_mask:
            raise NotImplementedError(
                "Padded token-refiner sequences require key_padding_mask support; "
                f"use {PADDED_ATTENTION}."
            )
        if backend not in ("TRTLLM", "FA4"):
            # Attention caches use the mask version to detect changes.
            with torch.inference_mode(False):
                valid = hidden_states.new_ones((hidden_states.shape[0], seq_len), dtype=torch.bool)
                key_padding_mask = _pad_tensor_dim(valid, 1, pad, False)
        hidden_states = _pad_tensor_dim(hidden_states, 1, pad)
    hidden_states = sharder.shard(hidden_states, dim=1)
    return hidden_states, key_padding_mask, seq_len if (pad or backend == "FA4") else None


def shard_dit_inputs(
    packed_hidden_states: torch.Tensor,
    adaln_indices: torch.Tensor,
    timestep_indices: torch.Tensor,
    token_tags: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    sharder: H3SequenceSharder,
    backend: str,
    supports_key_padding_mask: bool,
    requires_trailing_padding: bool,
    *,
    has_existing_padding: bool | None = None,
    valid_seq_len_if_padded: int | None = None,
    has_interior_padding: bool | None = None,
    packed_already_sharded: bool = False,
    return_token_counts: bool = False,
) -> tuple:
    """Pad and shard the DiT inputs.

    Returns the stock 7-tuple by default, or an 8-tuple with ``token_counts`` appended
    when ``return_token_counts=True``. The returned token tags cover the whole padded
    sequence, which each attention call sees.
    """
    sequence_length = token_tags.shape[0]
    token_counts, pad = sharder.plan_dit_split(sequence_length)
    if has_existing_padding is None:
        has_existing_padding = bool((token_tags < 0).any())
    valid_seq_len = None
    if backend == "FA4" or (
        (backend == "TRTLLM" or requires_trailing_padding) and (pad or has_existing_padding)
    ):
        valid_seq_len = sequence_length
        if has_existing_padding:
            valid_seq_len = (
                valid_seq_len_if_padded
                if valid_seq_len_if_padded is not None
                else _trailing_valid_length(token_tags)
            )
    token_tags_for_mask = token_tags
    if pad:
        if not packed_already_sharded:
            packed_hidden_states = _pad_tensor_dim(packed_hidden_states, 1, pad)
        adaln_indices = _pad_tensor_dim(adaln_indices, 0, pad)
        timestep_indices = _pad_tensor_dim(timestep_indices, 0, pad)
        token_tags_for_mask = _pad_tensor_dim(token_tags, 0, pad, -1)
        rotary_emb = _pad_rope(rotary_emb, pad, seq_dim=0)

    key_padding_mask = None
    if pad or has_existing_padding:
        if not supports_key_padding_mask:
            raise NotImplementedError(
                f"Padded MiniMax-H3 sequences require key_padding_mask support; "
                f"use {PADDED_ATTENTION}."
            )
        if requires_trailing_padding and has_existing_padding:
            if has_interior_padding is None:
                valid = token_tags >= 0
                has_interior_padding = not bool(valid[: int(valid.sum().item())].all())
            if has_interior_padding:
                raise NotImplementedError(
                    f"{backend} requires trailing packed-row padding; use VANILLA or unquantized "
                    "FLASHINFER for interior padding."
                )
        if backend not in ("TRTLLM", "FA4"):
            # Attention caches use the mask version to detect changes.
            with torch.inference_mode(False):
                key_padding_mask = (
                    (token_tags_for_mask >= 0)
                    .unsqueeze(0)
                    .expand(packed_hidden_states.shape[0], -1)
                )

    padded_sequence_length = sequence_length + pad
    if packed_already_sharded:
        expected_local = token_counts[sharder.rank] if sharder.size > 1 else padded_sequence_length
        if packed_hidden_states.shape[1] != expected_local:
            raise ValueError(
                f"Pre-sharded packed_hidden_states has {packed_hidden_states.shape[1]} rows, "
                f"expected {expected_local} for rank {sharder.rank}."
            )
    else:
        packed_hidden_states = sharder.shard(packed_hidden_states, dim=1, token_counts=token_counts)
    adaln_indices = sharder.shard(adaln_indices, dim=0, token_counts=token_counts)
    timestep_indices = sharder.shard(timestep_indices, dim=0, token_counts=token_counts)
    rotary_emb = sharder.shard_rope(
        rotary_emb,
        seq_len=padded_sequence_length,
        seq_dim=0,
        token_counts=token_counts,
    )
    result = (
        packed_hidden_states,
        adaln_indices,
        timestep_indices,
        rotary_emb,
        key_padding_mask,
        valid_seq_len,
        token_tags_for_mask,
    )
    if return_token_counts:
        return (*result, token_counts)
    return result
