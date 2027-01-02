# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 TP8 implementation."""

from __future__ import annotations

import atexit
import weakref
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.models.modeling_speculative import dspark_markov_step_bias
from tensorrt_llm.logger import logger

from .ops.spec_decode import dspark_markov_bias as markov_bias
from .ops.spec_decode import dspark_markov_chain as chain

MARKOV_RANK = 256
MAX_FAST_BATCH = 8


class _S4State:
    def __init__(
        self,
        mapping,
        rows: int,
        shard: int,
        offset: int,
        w1: torch.Tensor,
        w2s: torch.Tensor,
        block: int,
        ws: dict,
    ) -> None:
        self.mapping = mapping
        self.ws = ws
        self.rows = rows
        self.shard = shard
        self.offset = offset
        self.w1 = w1
        self.w2s = w2s
        self.block = block
        self.bufs: Dict[Tuple[int, int], torch.Tensor] = {}

    def buffer(self, batch: int) -> torch.Tensor:
        return self.bufs[batch, self.block]


def _log_count_at_exit(method: weakref.WeakMethod) -> None:
    """The exit-time counters of a worker that is still alive; the callback does not keep the worker alive."""
    log = method()
    if log is not None:
        log()


def _biased_shard_logits(
    shard_logits: torch.Tensor,
    first_prev: torch.Tensor,
    tokens: torch.Tensor,
    w1: torch.Tensor,
    w2_shard: torch.Tensor,
    fp32: bool = True,
) -> torch.Tensor:
    """The in-tree chain's biased block logits on this rank's vocab shard, given the chain's tokens: step k adds
    bf16(w2 @ w1[prev_k]) with prev_0 = the anchor and prev_k = token k-1 (dspark_markov_step_bias). With `fp32`
    (the in-tree arithmetic: LogitsProcessor hands the chain fp32 logits) the bf16 shard logits and the bias are
    widened and added in fp32; without it, one bf16 add."""
    if fp32 and markov_bias.supports(shard_logits, first_prev, tokens, w1):
        B, K, N = shard_logits.shape
        bias = F.linear(markov_bias.prev_embeddings(first_prev, tokens, w1), w2_shard)
        return markov_bias.widen_add(shard_logits, bias.view(B, K, N))
    if fp32:
        shard_logits = shard_logits.float()
    B, K, N = shard_logits.shape
    prevs = torch.cat([first_prev.view(B, 1), tokens[:, : K - 1].long()], dim=1)
    bias = dspark_markov_step_bias(prevs.reshape(-1), w1, w2_shard).view(B, K, N)
    return shard_logits + bias.to(shard_logits.dtype)


class _ShardedDraftLogits(nn.Module):
    """The step's draft logits processor: this rank's vocab shard of `lm_head` over the gathered block rows,
    copied into the padded buffer; any other call goes to the drafter's own processor."""

    def __init__(
        self, inner: nn.Module, state: _S4State, batch: int, copy: bool = True, head=None
    ) -> None:
        super().__init__()
        self.inner = inner
        self._state = [state]
        self.batch = batch
        self.copy = copy
        # head(lm_head, hidden) -> this rank's shard logits (the worker's _head_shard), else the head's own GEMM.
        self._head = [head]

    def forward(self, hidden_states, lm_head, attn_metadata, return_context_logits: bool = False):
        state = self._state[0]
        if hidden_states.dim() != 2 or hidden_states.shape[0] != self.batch * state.block:
            return self.inner(hidden_states, lm_head, attn_metadata, return_context_logits)
        head = self._head[0]
        logits = (
            head(lm_head, hidden_states)
            if head is not None
            else lm_head.apply_linear(hidden_states, None)
        )
        if self.copy:
            buf = state.buffer(self.batch)
            buf[:, :, : state.shard].copy_(logits.view(self.batch, state.block, state.shard))
        return logits


def _head_is_sharded(lm_head: nn.Module, vocab: int, tp: int) -> bool:
    from tensorrt_llm._torch.modules.linear import TensorParallelMode

    return (
        tp > 1
        and getattr(lm_head, "tp_mode", None) == TensorParallelMode.COLUMN
        and (getattr(lm_head, "padding_size", 0) == 0)
        and (getattr(lm_head, "bias", None) is None)
        and (lm_head.out_features * tp == vocab)
        and (lm_head.weight.dtype == torch.bfloat16)
    )


class S4WorkerMixin:
    """Mixed into the target's `DSparkWorker` subclass (before it in the bases)."""

    _s4: Optional[_S4State] = None
    _s4_step: Optional[_S4State] = None
    _s4_tokens: Optional[torch.Tensor] = None
    _s4_step_meta: Optional[Tuple[int, int, object]] = None
    _s4_draft: Optional[nn.Module] = None
    _s4_served: int = 0
    _s4_gen_steps: int = 0
    _s4_ll_logged: bool = False
    _s4_step_attn = None
    _chain_rewound: bool = False
    _chain_rewind_logged: bool = False
    _glue_logged: bool = False
    _cached_inputs_logged: bool = False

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
            or (tuple(w2.shape) != tuple(w1.shape))
            or mapping.enable_attention_dp
            or (not _head_is_sharded(lm_head, vocab, tp))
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
            state.bufs[batch, block] = chain.pad_logits_buffer(batch, block, rows, w1.device)
        batch1 = chain.enable_batch1_variant(True)
        ll_exchange = chain.enable_ll_exchange(True)
        cached_inputs = chain.enable_cached_inputs(True)
        self._s4_fp32 = chain.enable_fp32_sum(True)
        self._s4_logits_on = True
        chain.precompile(mapping, rows, w1, w2s, offset, blocks=(block,), max_batch=MAX_FAST_BATCH)
        self._s4 = state
        self._s4_draft = draft_model
        atexit.register(_log_count_at_exit, weakref.WeakMethod(self._s4_log_count))
        logger.info(
            (
                "M3.1 DSpark one-launch Markov chain set up on rank "
                f"{mapping.tp_rank}"
                "/"
                f"{tp}"
                " (shard "
                f"{shard}"
                " rows padded to "
                f"{rows}"
                ", K="
                f"{block}"
                ", batches 1.."
                f"{MAX_FAST_BATCH}"
                "; batch-1 kernel "
                f"{('on' if batch1 else 'off')}"
                "; batch-1 flag-in-payload exchange "
                f"{('on' if ll_exchange and batch1 else 'off')}"
                "; cached accepted inputs "
                f"{('on' if cached_inputs else 'off')}"
                "; sharded draft logits "
                f"{('on' if self._s4_logits_on else 'off')}"
                "; fp32 sum "
                f"{('on' if self._s4_fp32 else 'off')}"
                ")"
            )
        )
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
                "m31 DSpark: the TP ranks disagree on setting up the one-launch Markov chain"
            )
        return all_on

    def _s4_serves(self, num_gens: int, spec_metadata, draft_model) -> bool:
        return self._s4_mode(num_gens, spec_metadata, draft_model) is not None

    def _s4_mode(self, num_gens: int, spec_metadata, draft_model):
        """ "tokens" (greedy drafting: the chain's tokens are the draft), "logits" (advanced draft sampling with
        sharded draft logits on: the chain's corrected logits go to the stock sampler), or None (the in-tree chain
        runs)."""
        if not self._s4_common(num_gens, draft_model):
            return None
        if not getattr(spec_metadata, "wants_advanced_draft_sampling", False):
            return "tokens"
        return "logits" if getattr(self, "_s4_logits_on", False) else None

    def _s4_common(self, num_gens: int, draft_model) -> bool:
        return (
            self._s4 is not None
            and 1 <= num_gens <= MAX_FAST_BATCH
            and (getattr(self, "guided_decoder", None) is None)
            and (getattr(self, "_d2t", None) is None)
            and (getattr(draft_model, "lilicorr", None) is None)
            and (not getattr(draft_model, "has_candidate_selector", False))
        )

    def _s4_log_count(self) -> None:
        if self._s4 is not None and self._s4_gen_steps:
            logger.info(
                (
                    "M3.1 DSpark one-launch Markov chain: served "
                    f"{self._s4_served}"
                    "/"
                    f"{self._s4_gen_steps}"
                    " generation steps on rank "
                    f"{self.mapping.tp_rank}"
                )
            )

    def _forward_impl(
        self,
        input_ids,
        position_ids,
        hidden_states,
        logits,
        attn_metadata,
        spec_metadata,
        draft_model,
        resource_manager=None,
    ):
        num_gens = attn_metadata.num_seqs - attn_metadata.num_contexts
        mode = self._s4_mode(num_gens, spec_metadata, draft_model)
        served = mode is not None
        if not served:
            return super()._forward_impl(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
                resource_manager,
            )
        inner = draft_model.logits_processor
        # The chain's padded copy of the shard logits is read only by _refine_block_logits; a target may declare a
        # step that never reaches it (s4_skips_logits_copy).
        copy = not self.s4_skips_logits_copy(mode, spec_metadata, draft_model)
        draft_model.logits_processor = _ShardedDraftLogits(
            inner, self._s4, num_gens, copy, self._head_shard
        )
        self._s4_step = self._s4
        self._s4_step_mode = mode
        self._s4_step_meta = (attn_metadata.num_contexts, attn_metadata.num_seqs, spec_metadata)
        self._s4_step_attn = attn_metadata
        try:
            return super()._forward_impl(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
                resource_manager,
            )
        finally:
            draft_model.logits_processor = inner
            self._s4_step = None
            self._s4_step_mode = None
            self._s4_tokens = None
            self._s4_step_meta = None
            self._s4_step_attn = None
            self._chain_rewound = False

    def s4_skips_logits_copy(self, mode, spec_metadata, draft_model) -> bool:
        """Whether this step's draft head skips the chain's padded logits copy (never, here)."""
        return False

    def _head_shard(self, lm_head: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's vocab shard of the head's logits (a target may compute it another way, with the same bits)."""
        return lm_head.apply_linear(hidden_states, None)

    def _refine_block_logits(self, draft_model, gen_logits, inputs, spec_metadata):
        state = self._s4_step
        if state is not None and gen_logits.dim() == 3 and (gen_logits.shape[-1] == state.shard):
            base = state.buffer(gen_logits.shape[0])
            if (
                chain.supports(base, state.w1, state.w2s)
                and getattr(self, "_s4_step_mode", None) == "logits"
            ):
                first_prev = inputs["first_prev_tokens"].long()
                tokens = self._s4_chain(state, base, first_prev, spec_metadata)
                self._s4_log_ll(base.shape[0])
                biased = _biased_shard_logits(
                    gen_logits,
                    first_prev,
                    tokens,
                    state.w1,
                    state.w2s[: state.shard],
                    self._s4_fp32,
                )
                self._glue_log(gen_logits, first_prev, tokens, state.w1)
                return biased
            if chain.supports(base, state.w1, state.w2s):
                tokens = self._s4_chain(
                    state, base, inputs["first_prev_tokens"].long(), spec_metadata
                )
                self._s4_log_ll(base.shape[0])
                self._s4_tokens = tokens
                return gen_logits
        return super()._refine_block_logits(draft_model, gen_logits, inputs, spec_metadata)

    def _s4_chain(
        self, state: _S4State, base: torch.Tensor, first_prev: torch.Tensor, spec_metadata
    ):
        """The chain launch; it also applies the step's deferred KV-length rewind when the stock
        _apply_kv_rewind_after_draft would (a real step: not the eager warmup of a graph batch, whose kv_lens is
        restored wholesale), and marks it done for that method."""
        rewind = self._chain_rewind_args(base.shape[0], spec_metadata)
        if rewind is None:
            tokens = chain.dspark_markov_chain(
                base, first_prev, state.w1, state.w2s, state.offset, **state.ws
            )
            self._cached_inputs_log()
            return tokens
        kv_lens, amount, first = rewind
        tokens = chain.dspark_markov_chain_rewind(
            base, first_prev, state.w1, state.w2s, state.offset, kv_lens, amount, first, **state.ws
        )
        self._chain_rewound = True
        self._cached_inputs_log()
        if not self._chain_rewind_logged:
            self._chain_rewind_logged = True
            logger.info(
                (
                    "[M3 dispatch] KV-length rewind in the Markov chain launch on rank "
                    f"{self.mapping.tp_rank}"
                )
            )
        return tokens

    def _cached_inputs_log(self) -> None:
        """The cached-inputs engagement line: once per rank, after the first chain call that took its accepted inputs
        from the precompile cache (host only; a captured step logs it while it is captured)."""
        if self._cached_inputs_logged or not getattr(chain, "cached_inputs_taken", lambda: False)():
            return
        self._cached_inputs_logged = True
        logger.info(
            (
                "[M3 dispatch] chain accepted inputs from the precompile cache (taken) on rank "
                f"{self.mapping.tp_rank}"
            )
        )

    def _chain_rewind_args(self, batch: int, spec_metadata):
        """(kv_lens, rewind amounts, first row) for the chain to apply, or None (the stock rewind runs)."""
        if not getattr(self, "_kv_rewind_pending", False):
            return None
        amount = getattr(self, "_kv_rewind_amount", None)
        attn = self._s4_step_attn
        if amount is None or attn is None or (not hasattr(attn, "kv_lens_cuda")):
            return None
        if spec_metadata.is_cuda_graph and (not torch.cuda.is_current_stream_capturing()):
            return None
        nc, bs = (self._kv_rewind_nc, self._kv_rewind_bs)
        if bs - nc != batch or amount.numel() != batch:
            return None
        kv_lens = attn.kv_lens_cuda
        if not chain.supports_rewind(kv_lens, amount, nc):
            return None
        return (kv_lens, amount, nc)

    def _apply_kv_rewind_after_draft(self, attn_metadata, spec_metadata):
        if self._chain_rewound:
            self._chain_rewound = False
            self._kv_rewind_pending = False
            return
        super()._apply_kv_rewind_after_draft(attn_metadata, spec_metadata)

    def _glue_log(self, shard_logits, first_prev, tokens, w1) -> None:
        """The biased-logits glue engagement line: once per rank, on the first step whose biased logits took the
        two-launch glue (host only; a captured step logs it while it is captured)."""
        if self._glue_logged or not (self._s4_fp32):
            return
        if markov_bias.supports(shard_logits, first_prev, tokens, w1):
            self._glue_logged = True
            logger.info(
                (
                    "[M3 dispatch] biased block logits glue in two launches on rank "
                    f"{self.mapping.tp_rank}"
                )
            )

    def _s4_log_ll(self, batch: int) -> None:
        """The flag-in-payload exchange engagement line: once per rank, on the first served step whose chain call took
        the batch-1 flag-in-payload exchange kernel (host only; a captured step logs it while it is captured)."""
        if not self._s4_ll_logged and chain.ll_exchange_engaged(batch):
            self._s4_ll_logged = True
            logger.info(
                (
                    "[M3 dispatch] Markov chain flag-in-payload exchange (batch 1) on rank "
                    f"{self.mapping.tp_rank}"
                )
            )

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
        if tokens is not None and logits.dim() == 3 and (tokens.shape == logits.shape[:2]):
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
