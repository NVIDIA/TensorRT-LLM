# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's one-launch Markov chain (`ops/dspark/dspark_markov_chain`) in this target's DSpark worker.

`S4WorkerMixin` goes before `DSparkWorker` in the target's worker. For a generation step of 1 <= requests <=
`MAX_FAST_BATCH` with no d2t map, guided decoder, DFlash 2 path or draft logit transform, and a vocab-sharded
borrowed head, the step's draft logits processor is swapped for `_ShardedDraftLogits`: the draft head computes this
rank's vocab shard of the block logits (the head's local GEMM, no gather). Then:

* greedy drafting: the shard is also copied into a padded buffer whose tail holds -inf, `_refine_block_logits` runs
  the chain over the shards in one launch and keeps the tokens, and `sample_draft_tokens` returns them. The tokens
  are bitwise the stock chain's on the gathered logits: the gathered logits are the concatenation of the same per-rank
  GEMMs, and the op reproduces the chain's bf16 bias, fp32 add and first-maximum argmax. When the op does not take a
  step after the logits were sharded, the stock sharded path runs instead, with the same tokens. The chain launch also
  applies the target's KV-length rewind after the draft forward (`_s4_chain`).
* advanced (rejection) draft sampling, when the worker draws sampled drafts ancestrally through the installed block
  override (`DSparkWorker.enable_ancestral_override`): the shard logits go to that draw as they are (the worker's
  sharded draw, or the gather then the replicated draw).

The chain runs its batch-1 kernel with the flag-in-payload (LL) exchange at one request and its batched kernel (the
position loop over the requests together) at 2 .. `MARKOV_BN_MAX_BATCH` requests, compares the unrounded fp32 sums
as the stock chain does, and takes its read-only accepted inputs from a per-shape cache.

Setup (`prebuild_s4`, from the worker's `prebuild`, outside capture, on every rank): the padded `markov_w2`
shard, one padded logits buffer per batch, the exchange workspace (collective) and the compiles. Every routing decision
is Python, so it is fixed into each decode graph when the graph is captured; the set-up decision follows from the
config and must be the same on every rank (the workspace is collective), which `prebuild_s4` checks before the
collective.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
    dspark_markov_chain as chain,
)

from .ops.gemm import m31_head_pin as _head_pin

MARKOV_RANK = 256
# capacity: fixed: the chain's batch bound (its shard padding and buffers cover batches 1..8).
MAX_FAST_BATCH = 8
# The largest batch on the chain's batched kernel; larger batches take its general kernel, which is faster there.
MARKOV_BN_MAX_BATCH = 4


class _S4State:
    def __init__(self, mapping, rows: int, shard: int, offset: int, w1: torch.Tensor, w2s: torch.Tensor,
                 block: int, ws: dict) -> None:  # fmt: skip
        self.mapping = mapping
        self.ws = ws
        self.rows = rows
        self.shard = shard
        self.offset = offset
        self.w1 = w1
        self.w2s = w2s
        self.block = block
        self.bufs: Dict[int, torch.Tensor] = {}

    def buffer(self, batch: int) -> torch.Tensor:
        return self.bufs[batch]


class _ShardedDraftLogits(nn.Module):
    """The step's draft logits processor: this rank's vocab shard of `lm_head` over the block rows (on the pinned
    head configs where they apply), copied into the padded buffer when `copy` (the greedy chain reads it); any other
    call goes to the drafter's own processor."""

    def __init__(self, inner: nn.Module, state: _S4State, batch: int, copy: bool) -> None:
        super().__init__()
        self.inner = inner
        self._state = [state]
        self.batch = batch
        self.copy = copy

    def forward(self, hidden_states, lm_head, attn_metadata, return_context_logits: bool = False):
        state = self._state[0]
        if hidden_states.dim() != 2 or hidden_states.shape[0] != self.batch * state.block:
            return self.inner(hidden_states, lm_head, attn_metadata, return_context_logits)
        logits = _head_pin.head(lm_head, hidden_states)
        if self.copy:
            buf = state.buffer(self.batch)
            buf[:, :, : state.shard].copy_(logits.view(self.batch, state.block, state.shard))
        return logits


def _head_is_sharded(lm_head: nn.Module, vocab: int, tp: int) -> bool:
    from tensorrt_llm._torch.modules.linear import TensorParallelMode

    return (
        tp > 1
        and getattr(lm_head, "tp_mode", None) == TensorParallelMode.COLUMN
        and getattr(lm_head, "padding_size", 0) == 0
        and getattr(lm_head, "bias", None) is None
        and lm_head.out_features * tp == vocab
        and lm_head.weight.dtype == torch.bfloat16
    )


class S4WorkerMixin:
    """Mixed into the target's `DSparkWorker` subclass (before it in the bases)."""

    _s4: Optional[_S4State] = None
    _s4_step: Optional[_S4State] = None
    _s4_step_mode: Optional[str] = None
    _s4_tokens: Optional[torch.Tensor] = None
    # One served step's attention metadata (the KV-length rewind's kv_lens) and whether its chain launch applied the
    # KV-length rewind.
    _s4_step_attn = None
    _s4_rewound: bool = False

    def prebuild_s4(self, lm_head: nn.Module, draft_model) -> bool:
        """Set up the one-launch chain for this worker; False (and nothing set up) when it does not apply."""
        self._s4 = None
        if not getattr(draft_model, "has_markov_head", False):
            return False
        w1 = draft_model.markov_w1
        w2 = draft_model.markov_w2
        mapping = self.mapping
        tp = mapping.tp_size
        vocab = w1.shape[0]
        if (
            w1.dtype != torch.bfloat16
            or w2.dtype != torch.bfloat16
            or w1.shape[1] != MARKOV_RANK
            or tuple(w2.shape) != tuple(w1.shape)
            or mapping.enable_attention_dp
            or not _head_is_sharded(lm_head, vocab, tp)
        ):
            return False
        block = int(self.max_draft_len)
        shard = vocab // tp
        rows = chain.padded_rows(shard, MAX_FAST_BATCH, w1.device)
        if not self._s4_ranks_agree(rows != 0 and block <= chain.MAX_BLOCK):
            return False
        offset = mapping.tp_rank * shard
        w2s = chain.pad_w2_shard(w2[offset : offset + shard].contiguous(), rows)
        state = _S4State(
            mapping, rows, shard, offset, w1, w2s, block, chain.workspace_args(mapping)
        )
        for batch in range(1, MAX_FAST_BATCH + 1):
            state.bufs[batch] = chain.pad_logits_buffer(batch, block, rows, w1.device)
        chain.enable_batch1_variant(True)
        chain.enable_ll_exchange(True)
        chain.enable_batched_variant(True, max_batch=MARKOV_BN_MAX_BATCH)
        chain.enable_cached_inputs(True)
        chain.enable_fp32_sum(True)
        chain.precompile(mapping, rows, w1, w2s, offset, blocks=(block,), max_batch=MAX_FAST_BATCH)
        self._s4 = state
        return True

    def _s4_ranks_agree(self, local: bool) -> bool:
        """`local` if every rank of the TP group decided the same; raises when they differ (a rank going on into
        the collective workspace alone would hang its peers)."""
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _mnnvl_workspace_all_succeeded,
        )

        comm = _get_mnnvl_workspace_comm(self.mapping)
        all_on = _mnnvl_workspace_all_succeeded(comm, local)
        all_off = _mnnvl_workspace_all_succeeded(comm, not local)
        if not (all_on or all_off):
            raise RuntimeError(
                "DSpark one-launch Markov chain: the TP ranks disagree on setting it up"
            )
        return all_on

    def _s4_mode(self, num_gens: int, spec_metadata, draft_model) -> Optional[str]:
        """The step's mode: "tokens" (greedy drafting: the chain's tokens are the draft), "shard" (advanced draft
        sampling drawn ancestrally through the block override: the shard logits go to that draw), or None (the stock
        head)."""
        if not (
            self._s4 is not None
            and 1 <= num_gens <= MAX_FAST_BATCH
            and getattr(self, "guided_decoder", None) is None
            and getattr(self, "_d2t", None) is None
            and getattr(draft_model, "lilicorr", None) is None
            and not getattr(draft_model, "has_candidate_selector", False)
            and getattr(draft_model, "logit_multiplier", 1.0) == 1.0
            and getattr(draft_model, "logit_softcap", None) is None
        ):
            return None
        if not getattr(spec_metadata, "wants_advanced_draft_sampling", False):
            return "tokens"
        return "shard" if getattr(self, "_ancestral_override_enabled", False) else None

    def _forward_impl(self, input_ids, position_ids, hidden_states, logits, attn_metadata, spec_metadata, draft_model,
                      resource_manager=None):  # fmt: skip
        num_gens = attn_metadata.num_seqs - attn_metadata.num_contexts
        mode = self._s4_mode(num_gens, spec_metadata, draft_model)
        if mode is None:
            return super()._forward_impl(input_ids, position_ids, hidden_states, logits, attn_metadata,
                                         spec_metadata, draft_model, resource_manager)  # fmt: skip
        inner = draft_model.logits_processor
        draft_model.logits_processor = _ShardedDraftLogits(
            inner, self._s4, num_gens, mode == "tokens"
        )
        self._s4_step = self._s4
        self._s4_step_mode = mode
        self._s4_step_attn = attn_metadata
        try:
            return super()._forward_impl(input_ids, position_ids, hidden_states, logits, attn_metadata,
                                         spec_metadata, draft_model, resource_manager)  # fmt: skip
        finally:
            draft_model.logits_processor = inner
            self._s4_step = None
            self._s4_step_mode = None
            self._s4_tokens = None
            self._s4_step_attn = None
            self._s4_rewound = False

    def _refine_block_logits(self, draft_model, gen_logits, inputs, spec_metadata):
        state = self._s4_step
        if (
            state is not None
            and self._s4_step_mode == "tokens"
            and gen_logits.dim() == 3
            and gen_logits.shape[-1] == state.shard
        ):
            base = state.buffer(gen_logits.shape[0])
            if chain.supports(base, state.w1, state.w2s):
                self._s4_tokens = self._s4_chain(
                    state, base, inputs["first_prev_tokens"].long(), spec_metadata
                )
                return gen_logits
        return super()._refine_block_logits(draft_model, gen_logits, inputs, spec_metadata)

    def _s4_chain(
        self, state: _S4State, base: torch.Tensor, first_prev: torch.Tensor, spec_metadata
    ):
        """The chain launch; it also applies the step's deferred KV-length rewind when the stock
        `_apply_kv_rewind_after_draft` would (a real step: not the eager warmup of a graph batch, whose kv_lens is
        restored wholesale), and marks it done for that method."""
        rewind = self._s4_rewind_args(base.shape[0], spec_metadata)
        if rewind is None:
            return chain.dspark_markov_chain(
                base, first_prev, state.w1, state.w2s, state.offset, **state.ws
            )
        kv_lens, amount, first = rewind
        tokens = chain.dspark_markov_chain_rewind(base, first_prev, state.w1, state.w2s, state.offset, kv_lens,
                                                  amount, first, **state.ws)  # fmt: skip
        self._s4_rewound = True
        return tokens

    def _s4_rewind_args(self, batch: int, spec_metadata):
        """(kv_lens, rewind amounts, first row) for the chain to apply, or None (the stock rewind runs)."""
        if not getattr(self, "_kv_rewind_pending", False):
            return None
        amount = getattr(self, "_kv_rewind_amount", None)
        attn = self._s4_step_attn
        if amount is None or attn is None or not hasattr(attn, "kv_lens_cuda"):
            return None
        if spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing():
            return None  # the warmup: the stock method skips the rewind (kv_lens is restored wholesale)
        nc, bs = self._kv_rewind_nc, self._kv_rewind_bs
        if bs - nc != batch or amount.numel() != batch:
            return None
        kv_lens = attn.kv_lens_cuda
        if not chain.supports_rewind(kv_lens, amount, nc):
            return None
        return kv_lens, amount, nc

    def _apply_kv_rewind_after_draft(self, attn_metadata, spec_metadata):
        if self._s4_rewound:
            # The chain launch applied it (see _s4_chain).
            self._s4_rewound = False
            self._kv_rewind_pending = False
            return
        super()._apply_kv_rewind_after_draft(attn_metadata, spec_metadata)

    def sample_draft_tokens(
        self,
        logits,
        spec_metadata,
        batch_size,
        *,
        num_contexts=0,
        draft_step=None,
        mapping_lm_head_tp=None,
        out=None,
        vocab_sharded=None,
    ):
        tokens = self._s4_tokens
        if tokens is not None and logits.dim() == 3 and tokens.shape == logits.shape[:2]:
            self._s4_tokens = None
            return tokens if tokens.dtype == torch.int32 else tokens.to(torch.int32)
        return super().sample_draft_tokens(
            logits,
            spec_metadata,
            batch_size,
            num_contexts=num_contexts,
            draft_step=draft_step,
            mapping_lm_head_tp=mapping_lm_head_tp,
            out=out,
            vocab_sharded=vocab_sharded,
        )


__all__ = ["MAX_FAST_BATCH", "S4WorkerMixin"]
