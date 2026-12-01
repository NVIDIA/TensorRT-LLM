# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode Engram hashes of EVERY Engram layer in one launch (czie ``dsv41.engram_hash`` "triton").

czie (cz-inference-engine 04989526, ``recipes/deepseek_v41/kernels/engram_hash.py``) hashes all
layers in one program per token (history write + every layer's n-gram hashes, the shift-0 token
from the register it just stored). This target already has the per-token design
(``modules/engram/_decode_hash.py::_decode_hash_kernel``) but launches it once per Engram layer from
``EngramHashProvider._compute_decode_hashes``. This kernel is that kernel's body looped over the
layers inside one program (layer 0 writes the history cell, as the provider's ``index == 0``
launch does), so the per-layer outputs are BITWISE the provider's (integer math only), with one
launch instead of ``len(layer_ids)``.

The hash formula is the same in both engines (DeepSeek's ``NgramHashMapping``):
``h[l, i, j] = (xor_{k <= i} tok_k * mult[l, k]) mod prime[l, i - 1, j]`` with torch's nonnegative
modulo; czie adds per-head table offsets in the hash (row-sharded tables), this target adds them in
the lookup (``ShardedFp8MultiHeadEmbedding.offsets``), so the target's semantics (no offsets, DEAD
image tokens, int32 history, aliased-row READ_CURRENT_HISTORY) are kept here.

Output: one ``[L, T_out, (NG - 1) * H]`` int64 tensor; ``out[l]`` is the contiguous
``[T_out, (NG - 1) * H]`` the provider caches for ``layer_ids[l]``.
"""

from typing import Optional, Sequence

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_tokens", "history_columns"])
def _decode_hash_all_layers_kernel(
    input_ids,
    positions,
    rows,
    token_mask,
    lookup,
    history,
    multipliers,  # [L, MAX_NGRAM] int64, contiguous
    output,  # [L, T_out, (MAX_NGRAM - 1) * N_HEAD] int64, contiguous
    num_tokens,
    history_columns,
    VOCAB_SIZE: tl.constexpr,
    PAD_ID: tl.constexpr,
    DEAD: tl.constexpr,
    MODULI: tl.constexpr,  # (L, MAX_NGRAM - 1, N_HEAD) ints
    N_LAYERS: tl.constexpr,
    N_HEAD: tl.constexpr,
    MAX_NGRAM: tl.constexpr,
    WRITE_HISTORY: tl.constexpr,
    READ_CURRENT_HISTORY: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
):
    token = tl.program_id(0)
    t_out = tl.num_programs(0)
    real = token < num_tokens
    if not READ_CURRENT_HISTORY:
        raw = tl.load(input_ids + token, real, other=0).to(tl.int64)
        compressed = tl.load(lookup + tl.minimum(tl.maximum(raw, 0), VOCAB_SIZE - 1))
        if HAS_MASK:
            text = tl.load(token_mask + token, real, other=False)
            compressed = tl.where(text, compressed, DEAD)
        # The general path scatters to int32 history before gathering into int64.
        compressed = compressed.to(tl.int32).to(tl.int64)
    position = tl.load(positions + token, real, other=0).to(tl.int64)
    row = tl.load(rows + token, real, other=0).to(tl.int64)
    if READ_CURRENT_HISTORY:
        compressed = tl.load(
            history + row * history_columns + tl.maximum(position, 0),
            real & (position < history_columns),
            other=DEAD,
        ).to(tl.int64)
    valid_position = (position >= -history_columns) & (position < history_columns)
    if WRITE_HISTORY:
        tl.device_assert((~real) | valid_position, "Engram history position out of bounds")
        write_position = tl.where(position < 0, position + history_columns, position)
        tl.store(history + row * history_columns + write_position, compressed, real & valid_position)
    heads = tl.arange(0, BLOCK_HEAD)
    for layer in tl.static_range(N_LAYERS):
        blocked = (position < 0) | (compressed == DEAD)
        source = tl.where(blocked, PAD_ID, compressed)
        mix = source * tl.load(multipliers + layer * MAX_NGRAM).to(tl.int64)
        for offset in tl.static_range(1, MAX_NGRAM):
            previous = position - offset
            source = tl.load(
                history + row * history_columns + tl.maximum(previous, 0),
                real & (previous >= 0) & (previous < history_columns),
                other=DEAD,
            ).to(tl.int64)
            blocked = blocked | (previous < 0) | (source == DEAD)
            source = tl.where(blocked, PAD_ID, source)
            mix = mix ^ (source * tl.load(multipliers + layer * MAX_NGRAM + offset).to(tl.int64))
            modulus = tl.full((BLOCK_HEAD,), 1, tl.int64)
            for head in tl.static_range(N_HEAD):
                modulus = tl.where(heads == head, MODULI[layer][offset - 1][head], modulus)
            remainder = mix % modulus
            hashed = tl.where(remainder < 0, remainder + modulus, remainder)
            output_offset = (
                (layer * t_out + token).to(tl.int64) * ((MAX_NGRAM - 1) * N_HEAD) + (offset - 1) * N_HEAD + heads
            )
            tl.store(output + output_offset, tl.where(real, hashed, 0), heads < N_HEAD)


def decode_hash_all_layers(
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    row_map: torch.Tensor,
    token_mask: Optional[torch.Tensor],
    lookup_table: torch.Tensor,
    history: torch.Tensor,
    multipliers: torch.Tensor,
    moduli: Sequence[Sequence[Sequence[int]]],
    out: torch.Tensor,
    num_tokens: int,
    pad_id: int,
    dead: int,
    aliased_rows: bool,
) -> Optional[torch.Tensor]:
    """One launch of every layer's decode hashes into ``out`` [L, T_out, (NG - 1) * H] int64, with
    the arguments ``EngramHashProvider._compute_decode_hashes`` passes to its per-layer launches:
    ``multipliers`` = ``torch.stack([provider._multipliers[l] for l in layer_ids])`` [L, NG] int64,
    ``moduli`` = ``[provider._moduli_ints[l] for l in layer_ids]``. None: inputs it does not take."""
    if multipliers.dim() != 2 or not multipliers.is_contiguous() or multipliers.dtype != torch.int64:
        return None
    n_layers, max_ngram = multipliers.shape
    if max_ngram < 2 or len(moduli) != n_layers or not out.is_contiguous() or out.dtype != torch.int64:
        return None
    n_head = len(moduli[0][0])
    if out.dim() != 3 or out.shape[0] != n_layers or out.shape[2] != (max_ngram - 1) * n_head:
        return None
    if history.dim() != 2 or not history.is_contiguous():
        return None
    t_out = out.shape[1]
    if t_out == 0:
        return out
    _decode_hash_all_layers_kernel[(t_out,)](
        input_ids,
        position_ids,
        row_map,
        None if aliased_rows else token_mask,
        lookup_table,
        history,
        multipliers,
        out,
        num_tokens,
        history.shape[1],
        VOCAB_SIZE=lookup_table.numel(),
        PAD_ID=pad_id,
        DEAD=dead,
        MODULI=tuple(tuple(tuple(int(v) for v in mo) for mo in layer) for layer in moduli),
        N_LAYERS=n_layers,
        N_HEAD=n_head,
        MAX_NGRAM=max_ngram,
        WRITE_HISTORY=not aliased_rows,
        READ_CURRENT_HISTORY=aliased_rows,
        HAS_MASK=token_mask is not None and not aliased_rows,
        BLOCK_HEAD=triton.next_power_of_2(n_head),
        num_warps=1,
    )
    return out


class AllLayersDecodeHashHook:
    """``EngramHashProvider.decode_hash_hook`` for this target: every Engram layer's decode hashes in one
    launch (:func:`decode_hash_all_layers`) instead of one launch per layer, bitwise the provider's.

    The provider caches one ``[T_out, (NG - 1) * H]`` output per layer and shape; the one-launch kernel writes one
    contiguous ``[L, T_out, (NG - 1) * H]`` tensor. On the first (eager) call for a cache entry, its per-layer
    tensors are replaced by the rows of one stacked tensor (the entry was just allocated, so no graph has baked the
    old pointers); later calls, captured or replayed, find the stacked rows in place. Returns False (the provider's
    per-layer launches run) when it cannot serve the call."""

    def __init__(self) -> None:
        self._stacked: dict = {}  # data_ptr of layer 0's output -> stacked [L, T_out, W] tensor
        self._multipliers: dict = {}  # (device, layer ids) -> [L, NG] int64

    def _stack_for(self, cached: dict, layer_ids: list) -> Optional[torch.Tensor]:
        first = cached[layer_ids[0]]
        stacked = self._stacked.get(first.data_ptr())
        if stacked is not None and all(
            stacked[i].data_ptr() == cached[lid].data_ptr() for i, lid in enumerate(layer_ids)
        ):
            return stacked
        if torch.cuda.is_current_stream_capturing():
            return None
        stacked = torch.empty((len(layer_ids), *first.shape), dtype=first.dtype, device=first.device)
        cached.update(zip(layer_ids, stacked.unbind(0)))
        self._stacked[stacked[0].data_ptr()] = stacked
        return stacked

    def __call__(self, provider, cached, input_ids, position_ids, row_map, token_mask, num_tokens,
                 aliased_rows) -> bool:
        layer_ids = list(provider.config.layer_ids)
        if len(layer_ids) < 2 or provider._history is None:
            return False
        key = (input_ids.device, tuple(layer_ids))
        mult = self._multipliers.get(key)
        if mult is None:
            if torch.cuda.is_current_stream_capturing():
                return False
            mult = torch.stack([provider._multipliers[lid].to(input_ids.device) for lid in layer_ids])
            mult = mult.to(torch.int64).contiguous()
            self._multipliers[key] = mult
        stacked = self._stack_for(cached, layer_ids)
        if stacked is None:
            return False
        out = decode_hash_all_layers(
            input_ids, position_ids, row_map, token_mask, provider._lookup_table, provider._history, mult,
            [provider._moduli_ints[lid] for lid in layer_ids], stacked, num_tokens, provider._pad_id,
            provider._DEAD, aliased_rows)
        return out is not None
