# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Soft-capped vocab-parallel token selection and RNN-Markov block chain for Mistral Large 4.

Extends the shared :class:`VocabParallelHead` with:

* Exact fused tanh soft-capping (``cap * tanh(x / cap)``) inside local shard argmax and
  Gumbel-max sampling reductions via :mod:`ops.dspark.vp_markov_ops`;
* :func:`rnn_markov_chain_tokens` — fused vocab-parallel greedy RNN-Markov block chain
  that keeps the rank-dimensional recurrence replicated across TP ranks while sharding
  ``draft_markov_output`` (``[V / tp, rank]``) and fusing soft-cap + bias add + local
  argmax on each shard.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn.functional as F
import triton

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.speculative.vocab_parallel import (
    _REDUCE_BLOCK_ROWS,
    VocabParallelHead,
    VocabShardedLogits,
    _PairExchange,
    _reduce_pairs_kernel,
    tp_pair_exchange,
)
from tensorrt_llm.logger import logger

from ..ops.dspark.vp_markov_ops import (
    local_argmax_softcap,
    local_sample_softcap,
    rnn_markov_add_local_argmax,
    rnn_markov_reduce_input,
    softcap_params,
)

__all__ = [
    "SoftcapVocabParallelHead",
    "VocabShardedLogits",
    "rnn_markov_chain_tokens",
    "shard_argmax_softcap",
    "tp_pair_exchange",
]

_softcap_params = softcap_params


def _reduce_exchanged_pairs(
    pairs: torch.Tensor,
    rows: int,
    n_slots: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    out = torch.empty((rows,), dtype=out_dtype, device=pairs.device)
    if rows > 0:
        _reduce_pairs_kernel[(triton.cdiv(rows, _REDUCE_BLOCK_ROWS),)](
            pairs,
            pairs.stride(0),
            rows,
            n_slots,
            out,
            BLOCK_ROWS=_REDUCE_BLOCK_ROWS,
            BLOCK_SLOTS=triton.next_power_of_2(n_slots),
            num_warps=4,
        )
    return out


def shard_argmax_softcap(
    local: torch.Tensor,
    col_base: int,
    exchange: _PairExchange,
    out_dtype: torch.dtype = torch.int64,
    softcap: Optional[float] = None,
) -> torch.Tensor:
    """Global argmax over vocab shard logits ``[rows, shard]`` with optional exact soft-cap."""
    assert local.dim() == 2 and local.stride(-1) == 1
    rows, n_cols = local.shape
    layout = exchange.layout(rows, n_cols, local.device)
    if rows > 0:
        local_argmax_softcap(local, col_base, layout, softcap=softcap)
    pairs, n_slots = exchange.exchange(layout)
    return _reduce_exchanged_pairs(pairs, rows, n_slots, out_dtype)


def _default_rnn_markov_gate(
    joint: torch.Tensor, state: Optional[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    gate, candidate, emitted = joint.chunk(3, dim=-1)
    if state is None:
        state = torch.zeros_like(gate)
    gate = torch.sigmoid(gate)
    return gate * state + (1 - gate) * torch.tanh(candidate), torch.tanh(emitted)


def _default_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    return F.linear(x, weight, bias)


def rnn_markov_chain_tokens(
    block_logits: torch.Tensor,
    first_prev_tokens: torch.Tensor,
    hidden_states: torch.Tensor,
    markov_embedding: torch.Tensor,
    markov_joint: torch.Tensor,
    markov_joint_bias: torch.Tensor,
    markov_output_rows: torch.Tensor,
    col_base: int,
    exchange: _PairExchange,
    *,
    softcap: Optional[float] = None,
    biased_out: Optional[torch.Tensor] = None,
    need_final_tokens: bool = True,
    linear_fn: Optional[
        Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor]
    ] = None,
    gate_fn: Optional[
        Callable[[torch.Tensor, Optional[torch.Tensor]], tuple[torch.Tensor, torch.Tensor]]
    ] = None,
) -> torch.Tensor:
    """Vocab-parallel greedy RNN-Markov block chain over shard block logits."""
    num_reqs, block_size, n_cols = block_logits.shape
    device = block_logits.device
    tokens = torch.empty((num_reqs, block_size), dtype=torch.int32, device=device)
    if num_reqs == 0 or block_size == 0:
        return tokens
    assert markov_embedding.is_contiguous() and block_logits.stride(-1) == 1
    _, rank = markov_embedding.shape
    hidden_dim = hidden_states.shape[-1]
    lin = _default_linear if linear_fn is None else linear_fn
    gate = _default_rnn_markov_gate if gate_fn is None else gate_fn

    joint_in = hidden_states.new_empty((num_reqs, 2 * rank + hidden_dim))
    layout = exchange.layout(num_reqs, n_cols, device)
    state: Optional[torch.Tensor] = None
    pairs: torch.Tensor = first_prev_tokens
    n_slots = 1
    total_steps = block_size + (1 if need_final_tokens else 0)
    for step in range(total_steps):
        build_input = step < block_size
        step_hidden = hidden_states[:, step] if build_input else hidden_states[:, 0]
        rnn_markov_reduce_input(
            pairs,
            n_slots,
            first_prev_tokens,
            markov_embedding,
            state,
            step_hidden,
            joint_in,
            tokens,
            step,
            from_anchor=step == 0,
            build_input=build_input,
        )
        if not build_input:
            break
        joint = lin(joint_in, markov_joint, markov_joint_bias)
        state, emitted = gate(joint, state)
        local_bias = lin(emitted, markov_output_rows, None)
        step_logits = block_logits[:, step]
        step_biased = None if biased_out is None else biased_out[:, step]
        rnn_markov_add_local_argmax(
            step_logits,
            local_bias,
            col_base,
            layout,
            softcap=softcap,
            biased_out=step_biased,
        )
        if step + 1 < total_steps:
            pairs, n_slots = exchange.exchange(layout)
    return tokens


class SoftcapVocabParallelHead(VocabParallelHead):
    """``VocabParallelHead`` with exact fused tanh soft-capping and RNN-Markov drafting."""

    def __init__(
        self,
        lm_head: object,
        *,
        softcap: Optional[float] = None,
        gather_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        super().__init__(lm_head)
        self.softcap: Optional[float] = float(softcap) if softcap else None
        self._gather_fn = gather_fn
        self._last_local_hidden: Optional[torch.Tensor] = None
        if self.softcap is not None:
            logger.info(
                f"Softcap vocab-parallel LM-head token selection: "
                f"tp={lm_head.mapping.tp_size}, shard={self.shard_width}, "
                f"vocab={self.vocab_size}, softcap={self.softcap}"
            )

    @property
    def exchange(self) -> _PairExchange:
        """The TP pair exchange backing this vocab-parallel head."""
        return self._exchange

    def local_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's ``[rows, shard]`` logits; remembers ``hidden_states`` for RNN-Markov."""
        self._last_local_hidden = hidden_states
        return self.lm_head.apply_linear(hidden_states, self.lm_head.bias)

    def consume_last_local_hidden(self) -> Optional[torch.Tensor]:
        """Return and clear the hidden states passed to the preceding :meth:`local_logits` call."""
        hidden = self._last_local_hidden
        self._last_local_hidden = None
        return hidden

    def shard_logits(self, hidden_states: torch.Tensor) -> VocabShardedLogits:
        """This rank's target logits of ``hidden_states``, wrapped for a spec worker."""
        local = self.lm_head.apply_linear(hidden_states, self.lm_head.bias)
        return VocabShardedLogits(self, local)

    def gather_logits(self, local: torch.Tensor) -> torch.Tensor:
        """The gathered ``[rows, vocab]`` float32 (optionally soft-capped) logits."""
        if self._gather_fn is not None:
            return self._gather_fn(local)
        logits = allgather(local, self.lm_head.mapping, dim=-1).float()
        if self.softcap is not None:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits

    def argmax(self, local: torch.Tensor, out_dtype: torch.dtype = torch.int64) -> torch.Tensor:
        """Global argmax over the vocab of shard logits ``[rows, shard]``."""
        if self.softcap is None:
            return super().argmax(local, out_dtype=out_dtype)
        return shard_argmax_softcap(
            local, self.col_base, self._exchange, out_dtype, softcap=self.softcap
        )

    def sample(
        self,
        local: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        greedy_threshold: float,
    ) -> torch.Tensor:
        """One temperature-only draw per row of shard logits ``[rows, shard]``."""
        if self.softcap is None:
            return super().sample(local, temperatures, seeds, offsets, greedy_threshold)
        assert local.dim() == 2 and local.stride(-1) == 1
        rows, n_cols = local.shape
        layout = self._exchange.layout(rows, n_cols, local.device)
        if rows > 0:
            local_sample_softcap(
                local,
                self.col_base,
                layout,
                temperatures,
                seeds,
                offsets,
                greedy_threshold,
                softcap=self.softcap,
            )
        pairs, n_slots = self._exchange.exchange(layout)
        return _reduce_exchanged_pairs(pairs, rows, n_slots, torch.int64)

    def rnn_markov_tokens(
        self,
        local_block: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        markov_embedding: torch.Tensor,
        markov_joint: torch.Tensor,
        markov_joint_bias: torch.Tensor,
        markov_output: torch.Tensor,
        *,
        linear_fn: Optional[
            Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor]
        ] = None,
        gate_fn: Optional[
            Callable[[torch.Tensor, Optional[torch.Tensor]], tuple[torch.Tensor, torch.Tensor]]
        ] = None,
    ) -> torch.Tensor:
        """Greedy DSpark RNN-Markov block draft tokens from shard block logits."""
        w_out_rows = (
            markov_output
            if markov_output.shape[0] == self.shard_width
            else markov_output[self.col_base : self.col_base + self.shard_width]
        )
        return rnn_markov_chain_tokens(
            local_block,
            first_prev_tokens,
            hidden_states,
            markov_embedding,
            markov_joint,
            markov_joint_bias,
            w_out_rows,
            self.col_base,
            self._exchange,
            softcap=self.softcap,
            linear_fn=linear_fn,
            gate_fn=gate_fn,
        )
