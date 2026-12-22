# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/utils/index.py
# Adapted from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/fla/index.py
# -*- coding: utf-8 -*-

import torch
import triton

from tensorrt_llm._utils import maybe_pin_memory

from .utils import tensor_cache


@tensor_cache
def prepare_lens(cu_seqlens: torch.LongTensor) -> torch.LongTensor:
    return cu_seqlens[1:] - cu_seqlens[:-1]


# Chunk plans built on the host from the scheduler's CPU sequence lengths (see ``seed_chunk_plan``). The plan
# of the step's ``cu_seqlens`` tensor is looked up by identity, so no device-to-host copy is needed.
_SEEDED = {}


def _chunk_indices_from_lens(lens, chunk_size: int, like: torch.Tensor) -> torch.Tensor:
    n_chunks = [-(-n // chunk_size) for n in lens]
    indices = torch.cat([torch.arange(n) for n in n_chunks])
    # Each chunk carries the index of its own sequence; an empty sequence owns no chunk but keeps its index.
    seq = torch.repeat_interleave(torch.arange(len(n_chunks)), torch.tensor(n_chunks))
    host = torch.stack([seq, indices], 1).to(torch.int64)
    if like.is_cuda:
        host = maybe_pin_memory(host)
    return host.to(like.device, non_blocking=True).to(like.dtype)


def _chunk_offsets_from_lens(lens, chunk_size: int, like: torch.Tensor) -> torch.Tensor:
    host = torch.tensor([0] + [-(-n // chunk_size) for n in lens], dtype=torch.int64).cumsum(-1)
    if like.is_cuda:
        host = maybe_pin_memory(host)
    return host.to(like.device, non_blocking=True).to(like.dtype)


def seed_chunk_plan(cu_seqlens: torch.Tensor, lens, chunk_sizes=(16, 32, 64)) -> None:
    """Precompute ``prepare_chunk_indices`` and ``prepare_chunk_offsets`` of ``cu_seqlens`` for ``bt`` in
    ``chunk_sizes`` from the host lengths ``lens`` (one int per sequence). Keeps only the latest step's plan."""
    _SEEDED.clear()
    _SEEDED[id(cu_seqlens)] = (
        cu_seqlens,
        {bt: _chunk_indices_from_lens(lens, bt, cu_seqlens) for bt in chunk_sizes},
        {bt: _chunk_offsets_from_lens(lens, bt, cu_seqlens) for bt in chunk_sizes},
    )


@tensor_cache
def prepare_chunk_indices(cu_seqlens: torch.LongTensor, chunk_size: int) -> torch.LongTensor:
    seeded = _SEEDED.get(id(cu_seqlens))
    if seeded is not None and seeded[0] is cu_seqlens and chunk_size in seeded[1]:
        return seeded[1][chunk_size]
    n_chunks = triton.cdiv(prepare_lens(cu_seqlens), chunk_size).tolist()
    indices = torch.cat([torch.arange(n) for n in n_chunks])
    seq = torch.repeat_interleave(torch.arange(len(n_chunks)), torch.tensor(n_chunks))
    return torch.stack([seq, indices], 1).to(cu_seqlens)


@tensor_cache
def prepare_chunk_offsets(cu_seqlens: torch.LongTensor, chunk_size: int) -> torch.LongTensor:
    seeded = _SEEDED.get(id(cu_seqlens))
    if seeded is not None and seeded[0] is cu_seqlens and chunk_size in seeded[2]:
        return seeded[2][chunk_size]
    return torch.cat(
        [cu_seqlens.new_tensor([0]), triton.cdiv(prepare_lens(cu_seqlens), chunk_size)]
    ).cumsum(-1)
