# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark worker Mistral Large 4 targets build for the checkpoint's own drafter.

Subclasses the shared :class:`DSparkWorker` to absorb all Mistral Large 4-specific
DSpark logic at family level without modifying shared ``speculative/`` modules:

* Soft-capped vocab-parallel target and draft token selection via
  :class:`SoftcapVocabParallelHead` and the drafter's
  ``vocab_parallel_markov_tokens`` hook (TP deployments), plus direct greedy
  ``apply_markov_chain_greedy`` and sharded ``markov_output_is_sharded`` paths;
* Learned position-specific block embeddings (``embed_draft_block``) integrated
  into the fused two-launch paged-latent generation prologue
  (``dflash_paged_latent_prepare`` + ``store_context_latents``);
* Asynchronous generation context projection (``project_target_hidden`` +
  ``precompute_context_kv``) overlapped on a private side stream during target
  verification using :func:`compute_gen_ctx_positions`;
* Single-launch :func:`scatter_context_latents` for paged prefill context stores
  and single-launch :func:`prepare_next_new_tokens` for overlap token assembly;
* Phase-aware draft block forward (``dflash_forward_with_metadata``).
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import nn

from tensorrt_llm._torch.distributed import AllReduceStrategy, allgather
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.speculative.dflash import (
    VocabParallelDraftTokens,
    VocabParallelSelection,
    check_draft_logits_processor,
    dflash_rebased_ctx_rows,
)
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.interface import SpecMetadata
from tensorrt_llm._torch.speculative.spec_tail_kernels import (
    DraftBlockPlacement,
    dflash_paged_latent_prepare,
    store_context_latents,
)
from tensorrt_llm._torch.speculative.vocab_parallel import (
    VocabParallelHead,
    VocabShardedLogits,
    tp_pair_exchange,
)
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

from ..ops.dspark.ctx_ops import (
    compute_gen_ctx_positions,
    prepare_next_new_tokens,
    rebase_ctx_block_tables,
    scatter_context_latents,
)
from .vp_markov import SoftcapVocabParallelHead

__all__ = ["MistralLarge4DSparkWorker"]


class MistralLarge4DSparkWorker(DSparkWorker):
    """``DSparkWorker`` for the Mistral Large 4 drafter; see the module docstring."""

    # Class-level defaults keep lightweight test instances built with ``object.__new__`` safe.
    # NOTE: Do NOT add a class-level default for `_step_draft_model` — `nn.Module.__setattr__`
    # routes `nn.Module` values into `self._modules`, so a class attribute `None` would shadow
    # `self._modules["_step_draft_model"]` on ordinary attribute lookup. Store it in a 1-slot list.
    _vocab_parallel: Optional[VocabParallelSelection] = None
    _markov_tp_exchange = None
    _d2t = None
    _ctx_batch_arange: Optional[torch.Tensor] = None
    _pending_ctx_projection: Optional[dict] = None
    _ctx_projection_stream: Optional[torch.cuda.Stream] = None
    _ctx_proj_fork_event: Optional[torch.cuda.Event] = None
    _ctx_proj_join_event: Optional[torch.cuda.Event] = None
    _step_draft_holder: Optional[list] = None
    _step_total_target_tokens: int = 0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._ctx_batch_arange = None
        self._pending_ctx_projection = None
        self._ctx_projection_stream = None
        self._ctx_proj_fork_event = None
        self._ctx_proj_join_event = None
        self._step_draft_holder = None
        self._step_total_target_tokens = 0

    # ---- vocab-parallel soft-capped target & RNN-Markov draft binding ----

    def bind_target_lm_head(
        self,
        lm_head: nn.Module,
        logits_processor: nn.Module,
        *,
        softcap: Optional[float] = None,
        gather_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        """Bind a :class:`SoftcapVocabParallelHead` over ``lm_head`` when eligible."""
        if (
            self.guided_decoder is not None
            or self.spec_config.enable_penalty
            or type(logits_processor) is not LogitsProcessor
            or not VocabParallelHead.supports(lm_head)
        ):
            self._vocab_parallel = None
            return
        resolved_softcap = float(softcap) if softcap else None
        if (
            self._vocab_parallel is not None
            and isinstance(self._vocab_parallel.head, SoftcapVocabParallelHead)
            and self._vocab_parallel.head.lm_head is lm_head
            and self._vocab_parallel.head.softcap == resolved_softcap
        ):
            self._vocab_parallel.head.maybe_upgrade_symm_exchange()
            return
        self._vocab_parallel = VocabParallelSelection(
            head=SoftcapVocabParallelHead(lm_head, softcap=resolved_softcap, gather_fn=gather_fn),
            samples=(
                not self.spec_config.use_rejection_sampling
                and self.spec_config.advanced_sampling_mode == AdvancedSamplingMode.NO_TOPK_NO_TOPP
            ),
        )

    def bind_draft_lm_head(self, draft_model) -> None:
        """Bind the draft side of vocab-parallel selection and sharded Markov TP exchange."""
        super().bind_draft_lm_head(draft_model)
        if self._vocab_parallel is not None and isinstance(
            self._vocab_parallel.head, SoftcapVocabParallelHead
        ):
            self._markov_tp_exchange = self._vocab_parallel.head.exchange
            hook = getattr(draft_model, "launch_markov_h_proj", None)
            self._vocab_parallel.head.bind_draft_h_proj(
                hook if getattr(draft_model, "has_markov_head", False) and callable(hook) else None
            )
            return
        mapping = self.mapping
        if (
            self._markov_tp_exchange is None
            and getattr(draft_model, "has_markov_head", False)
            and getattr(draft_model, "markov_output_is_sharded", False)
            and mapping is not None
            and mapping.tp_size > 1
            and not mapping.enable_attention_dp
        ):
            self._markov_tp_exchange = tp_pair_exchange(mapping, AllReduceStrategy.AUTO)

    def setup_aliases(self) -> None:
        """Post-load hook: bind soft-capped target head, then draft Markov head."""
        target_model = None if self._target_model_ref is None else self._target_model_ref()
        if target_model is not None:
            self.bind_target_lm_head(
                target_model.lm_head,
                target_model.logits_processor,
                softcap=getattr(target_model, "softcap", None),
                gather_fn=getattr(target_model, "_gather_capped_local_logits", None),
            )
        if self._draft_model_ref is not None:
            draft_model = self._draft_model_ref()
            if draft_model is not None:
                check_draft_logits_processor(draft_model)
                self.bind_draft_lm_head(draft_model)

    def _vocab_parallel_draft_tokens(self, draft_model) -> Optional[VocabParallelDraftTokens]:
        """Use vocab-parallel RNN-Markov drafting when the drafter exposes it."""
        vocab_parallel = self._vocab_parallel
        if vocab_parallel is None:
            return None
        if (
            getattr(draft_model, "lm_head", None) is not vocab_parallel.head.lm_head
            or self._d2t is not None
            or getattr(draft_model, "lilicorr", None) is not None
            or getattr(draft_model, "has_candidate_selector", False)
        ):
            return None
        if not getattr(draft_model, "has_markov_head", False):
            return self._argmax_block_tokens
        if callable(getattr(draft_model, "vocab_parallel_markov_tokens", None)):
            return self._rnn_markov_block_tokens
        return None

    def _rnn_markov_block_tokens(
        self,
        draft_model,
        local_block: torch.Tensor,
        inputs: dict,
    ) -> torch.Tensor:
        head = self._vocab_parallel.head
        assert isinstance(head, SoftcapVocabParallelHead)
        gen_hidden = head.consume_last_local_hidden()
        num_gens, block_len = local_block.shape[:2]
        assert gen_hidden is not None and gen_hidden.shape[0] == num_gens * block_len
        return draft_model.vocab_parallel_markov_tokens(
            local_block,
            inputs["first_prev_tokens"],
            gen_hidden.reshape(num_gens, block_len, -1),
            head,
        )

    # ---- fused paged-latent prologue, scatter & async context projection ----

    def _uses_fused_paged_latent_prepare(self, draft_model, kv_factor: int) -> bool:
        """Enable the fused single-latent prologue for ML4 drafters implementing its hooks."""
        return (
            kv_factor == 1
            and not getattr(draft_model, "_uses_lilicorr", False)
            and getattr(draft_model, "lilicorr", None) is None
            and callable(getattr(draft_model, "embed_draft_block", None))
            and callable(getattr(draft_model, "project_target_hidden", None))
            and callable(getattr(draft_model, "precompute_context_kv", None))
        )

    def _fused_gen_prepare_applies(self, spec_metadata) -> bool:
        return (
            super()._fused_gen_prepare_applies(spec_metadata)
            and self._ctx_kv_ptrs is not None
            and self._ctx_block_tables is not None
            and self._ctx_block_counts is not None
        )

    def _lazy_init_ctx_buffers(
        self, draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager=None
    ):
        rebinding = self._ctx_buf_inited and self._ctx_kv_manager is not draft_kv_cache_manager
        if rebinding:
            self._ctx_kv_ptrs = None
            self._ctx_batch_arange = None
        super()._lazy_init_ctx_buffers(
            draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager
        )
        if self._ctx_buf_inited and self._ctx_len is not None and self._ctx_len.is_cuda:
            num_slots = spec_metadata.num_seq_slots
            if self._ctx_batch_arange is None or self._ctx_batch_arange.shape[0] < num_slots:
                self._ctx_batch_arange = torch.arange(
                    num_slots, dtype=torch.long, device=self._ctx_len.device
                )

    def _store_context_kv_paged(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        if v is None and self._ctx_kv_ptrs is not None and k.is_cuda:
            table = (
                self._ctx_block_tables
                if self._ctx_block_tables is not None
                else self._ctx_page_table
            )
            if (
                table is not None
                and k.dim() == 4
                and k.size(2) == 1
                and k.size(1) == len(self._ctx_kv_buf)
                and k.stride(-1) == 1
                and table.stride(-1) == 1
            ):
                scatter_context_latents(
                    k[:, :, 0],
                    self._ctx_kv_buf,
                    self._ctx_kv_ptrs,
                    rows.long().contiguous(),
                    positions.long().contiguous(),
                    table,
                    self._ctx_page_size,
                )
                return
        super()._store_context_kv_paged(k, v, rows, positions)

    def _launch_gen_ctx_projection(
        self,
        draft_model: nn.Module,
        spec_metadata,
        attn_metadata,
        total_target_tokens: int,
        num_gens: int,
        K: int,
    ) -> Optional[dict]:
        """Fork generation target-feature projection onto a side CUDA stream.

        Runs ``project_target_hidden`` + ``precompute_context_kv`` in parallel with
        target verification on the main stream, joined in
        :meth:`_prepare_paged_latent_gen_inputs` before storing accepted context latents.
        """
        captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
        if (
            captured_hs is None
            or not self._ctx_buf_inited
            or self._batch_to_slot_buffer is None
            or not callable(getattr(draft_model, "project_target_hidden", None))
            or not callable(getattr(draft_model, "precompute_context_kv", None))
            or getattr(draft_model, "lilicorr", None) is not None
            or K + 1 != self._draft_tokens_per_req
            or not captured_hs.is_cuda
        ):
            return None
        cache_dtype = self._ctx_kv_buf[0].dtype if self._ctx_paged else self._ctx_k_buf.dtype
        main = torch.cuda.current_stream()
        aux = self._ctx_projection_stream
        if aux is None or aux.device != main.device:
            aux = self._ctx_projection_stream = torch.cuda.Stream(device=main.device)
            self._ctx_proj_fork_event = torch.cuda.Event()
            self._ctx_proj_join_event = torch.cuda.Event()
        fork_ev = self._ctx_proj_fork_event
        join_ev = self._ctx_proj_join_event
        width = self._draft_tokens_per_req
        # Compute pre-step context RoPE positions on main BEFORE forking so aux
        # never races with prepare_1st_drafter_inputs updating _ctx_len in place.
        slots = self._batch_to_slot_buffer.tensor[:num_gens]
        positions = compute_gen_ctx_positions(slots, self._ctx_len, width, max_ctx=self._max_ctx)
        fork_ev.record(main)
        aux.wait_event(fork_ev)
        try:
            with torch.cuda.stream(aux):
                gen_start = attn_metadata.num_ctx_tokens
                gen_hs = captured_hs[gen_start : gen_start + num_gens * width]
                projected = draft_model.project_target_hidden(gen_hs.reshape(-1, gen_hs.shape[-1]))
                projected_cast = projected.to(cache_dtype)
                k_new, v_new = draft_model.precompute_context_kv(projected_cast, positions)
                join_ev.record(aux)
            if not torch.cuda.is_current_stream_capturing():
                captured_hs.record_stream(aux)
                gen_hs.record_stream(aux)
                positions.record_stream(aux)
                projected_cast.record_stream(aux)
                for tensor in (k_new, v_new):
                    if tensor is not None:
                        tensor.record_stream(main)
            # Keep `draft_model`, `captured_hs`, `gen_hs`, `positions`, and `projected` alive
            # until after `main.wait_event(join_ev)` so CUDA-graph pool reuse on `main` cannot
            # clobber `aux` operands while in flight.
            return {
                "ev": join_ev,
                "k": k_new,
                "v": v_new,
                "keep": (draft_model, captured_hs, gen_hs, positions, projected, projected_cast),
            }
        except Exception:
            join_ev.record(aux)
            main.wait_event(join_ev)
            raise

    def _drain_pending_ctx_projection(self) -> None:
        pending = self._pending_ctx_projection
        if pending is not None:
            torch.cuda.current_stream().wait_event(pending["ev"])
            self._pending_ctx_projection = None

    def _ensure_spec_dec_state_restored(self, attn_metadata, spec_metadata):
        self._drain_pending_ctx_projection()
        super()._ensure_spec_dec_state_restored(attn_metadata, spec_metadata)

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
        K = spec_metadata.runtime_draft_len
        sharded_in = logits if isinstance(logits, VocabShardedLogits) else None
        if (
            sharded_in is not None
            and K > 0
            and not spec_metadata.is_all_greedy_sample
            and (
                self._vocab_parallel is None
                or not self._vocab_parallel.samples
                or spec_metadata.seeds is None
                or spec_metadata.offsets is None
            )
        ):
            logits = logits.gather()
            sharded_in = None
        self._step_draft_holder = [draft_model] if draft_model is not None else None
        self._step_total_target_tokens = input_ids.shape[0]
        self._pending_ctx_projection = None
        use_raw_greedy = (
            draft_model is not None
            and not spec_metadata.wants_advanced_draft_sampling
            and getattr(draft_model, "has_markov_head", False)
            and not getattr(draft_model, "markov_output_is_sharded", False)
            and getattr(draft_model, "_supports_raw_greedy_markov", False)
            and getattr(draft_model, "lilicorr", None) is None
            and not getattr(draft_model, "has_candidate_selector", False)
            and self._vocab_parallel is None
            and self.guided_decoder is None
            and (self._accept_stats is None or self._accept_stats.confidence_provider is None)
        )
        if use_raw_greedy:
            draft_model._raw_base_logits_for_greedy = True
        try:
            outputs = super()._forward_impl(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
                resource_manager=resource_manager,
            )
        finally:
            if use_raw_greedy:
                draft_model._raw_base_logits_for_greedy = False
            self._drain_pending_ctx_projection()
            self._step_draft_holder = None
            self._step_total_target_tokens = 0
            vp = self._vocab_parallel
            if vp is not None and isinstance(vp.head, SoftcapVocabParallelHead):
                vp.head.consume_last_local_hidden()
                vp.head.drain_pending_h_proj()
        # SpecWorkerBase.forward publishes target logprobs from `logits.local` after
        # `_forward_impl` returns. When `SoftcapVocabParallelHead` applies soft-capping
        # inside token selection, replace `.local` (and the returned shard tensor) with a
        # soft-capped FP32 shard on steps where `publish_target_logprobs` will score it so
        # emitted-token logprobs match the soft-capped distribution without gathering.
        if (
            sharded_in is not None
            and isinstance(sharded_in.head, SoftcapVocabParallelHead)
            and sharded_in.head.softcap is not None
            and isinstance(outputs, dict)
            and outputs.get("logits_vocab_shard")
            and spec_metadata is not None
            and spec_metadata.request_logprob_divisors is not None
            and spec_metadata.can_hold_logprob_request
            and (spec_metadata.is_cuda_graph or spec_metadata.has_logprob_request)
        ):
            cap = sharded_in.head.softcap
            capped = torch.tanh(sharded_in.local.float() / cap) * cap
            sharded_in.local = capped
            outputs["logits"] = capped
        return outputs

    def sample_and_accept_draft_tokens(self, logits, attn_metadata, spec_metadata):
        num_contexts = attn_metadata.num_contexts
        num_gens = attn_metadata.num_seqs - num_contexts
        holder = self._step_draft_holder
        draft_model = holder[0] if holder else None
        if (
            draft_model is not None
            and num_contexts == 0
            and num_gens > 0
            and self.guided_decoder is None
            and self._fused_gen_prepare_applies(spec_metadata)
        ):
            self._pending_ctx_projection = self._launch_gen_ctx_projection(
                draft_model,
                spec_metadata,
                attn_metadata,
                self._step_total_target_tokens,
                num_gens,
                spec_metadata.runtime_draft_len,
            )
        return super().sample_and_accept_draft_tokens(logits, attn_metadata, spec_metadata)

    def prepare_1st_drafter_inputs(
        self,
        input_ids,
        position_ids,
        hidden_states,
        accepted_tokens,
        num_accepted_tokens,
        attn_metadata,
        spec_metadata,
        draft_model,
        total_target_tokens: int = 0,
    ):
        num_gens = attn_metadata.num_seqs - attn_metadata.num_contexts
        if not (num_gens > 0 and self._fused_gen_prepare_applies(spec_metadata)):
            # Non-fused path does not consume the overlapped projection directly.
            self._drain_pending_ctx_projection()
        return super().prepare_1st_drafter_inputs(
            input_ids=input_ids,
            position_ids=position_ids,
            hidden_states=hidden_states,
            accepted_tokens=accepted_tokens,
            num_accepted_tokens=num_accepted_tokens,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=draft_model,
            total_target_tokens=total_target_tokens,
        )

    def _prepare_paged_latent_gen_inputs(
        self,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        attn_metadata,
        spec_metadata,
        draft_model: nn.Module,
        total_target_tokens: int,
        mask_token_id: int,
        trained_mask_embedding: Optional[torch.Tensor],
    ) -> dict:
        """Fused paged-latent generation prologue using ``embed_draft_block`` and async ctx proj."""
        pre = self._pending_ctx_projection

        num_contexts = attn_metadata.num_contexts
        num_gens = attn_metadata.num_seqs - num_contexts
        width = self._draft_tokens_per_req
        block_size = self._compute_block_size
        prep = dflash_paged_latent_prepare(
            num_accepted_tokens,
            accepted_tokens,
            self._batch_to_slot_buffer.tensor[num_contexts : num_contexts + num_gens],
            self._ctx_len,
            self._ctx_base_pages,
            self._ctx_block_counts,
            self._ctx_block_tables,
            attn_metadata._seq_lens_cuda,
            num_contexts,
            self._dummy_slot,
            self._max_ctx,
            self._ctx_page_size,
            block_size,
            width,
        )
        attn_metadata._seq_lens[num_contexts : num_contexts + num_gens] = width

        noise_embedding = self._draft_block_embedding(
            draft_model,
            prep.bonus,
            mask_token_id,
            block_size,
            trained_mask_embedding,
        )

        if pre is not None:
            torch.cuda.current_stream().wait_event(pre["ev"])
            self._pending_ctx_projection = None
            latent = pre["k"]
        else:
            gen_start = attn_metadata.num_ctx_tokens
            captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
            gen_hs = captured_hs[gen_start : gen_start + num_gens * width]
            projected = draft_model.project_target_hidden(gen_hs.reshape(-1, gen_hs.shape[-1]))
            latent, _ = draft_model.precompute_context_kv(
                projected.to(self._ctx_kv_buf[0].dtype), prep.ctx_positions
            )
        store_context_latents(
            latent[:, :, 0],
            self._ctx_kv_buf,
            self._ctx_kv_ptrs,
            prep.store_pages,
            prep.store_offsets,
            prep.store_mask,
        )
        del pre

        if (
            self._ctx_batch_arange is not None
            and num_contexts + num_gens <= self._ctx_batch_arange.shape[0]
        ):
            gen_rows = self._ctx_batch_arange[num_contexts : num_contexts + num_gens]
        else:
            gen_rows = torch.arange(
                num_contexts, num_contexts + num_gens, dtype=torch.long, device=prep.bonus.device
            )
        if (
            self._ctx_block_tables.is_cuda
            and self._ctx_block_tables_read.is_cuda
            and self._ctx_block_tables.stride(1) == 1
            and self._ctx_block_tables_read.stride(1) == 1
        ):
            rebase_ctx_block_tables(
                self._ctx_block_tables,
                self._ctx_block_tables_read,
                num_contexts,
                prep.rebase_pages,
            )
        else:
            self._ctx_block_tables_read[gen_rows] = dflash_rebased_ctx_rows(
                self._ctx_block_tables[gen_rows], prep.rebase_pages
            )
        return {
            "lilicorr_anchor": None,
            "noise_embedding": noise_embedding,
            "query_positions": prep.query_positions,
            "num_ctx_per_req": prep.num_ctx,
            "ctx_k_cache": self._ctx_k_buf,
            "ctx_v_cache": self._ctx_v_buf,
            "ctx_cache_batch_idx": gen_rows,
            "first_prev_tokens": prep.bonus,
            "ctx_kv_cache": self._ctx_kv_buf,
            "ctx_page_table": self._ctx_block_tables_read,
            "block_placement": DraftBlockPlacement(
                prep.blk_pages, prep.blk_offsets, prep.blk_seq_lens, prep.blk_kv_bounds
            ),
        }

    # ---- drafter block hooks & recurrent Markov sampling ----

    def _draft_block_embedding(
        self,
        draft_model,
        bonus: torch.Tensor,
        mask_token_id: int,
        block_size: int,
        trained_mask_embedding: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return draft_model.embed_draft_block(bonus, block_size)

    def _draft_block_forward(self, draft_model, attn_metadata, **block_inputs) -> torch.Tensor:
        return draft_model.dflash_forward_with_metadata(attn_metadata=attn_metadata, **block_inputs)

    def _sample_block_draft_tokens(
        self,
        draft_model: torch.nn.Module,
        gen_logits: torch.Tensor,
        gen_hidden_states: torch.Tensor,
        inputs: dict,
        spec_metadata: SpecMetadata,
        num_contexts: int,
        batch_size: int,
        logits_refined: bool = False,
    ) -> tuple[torch.Tensor, int]:
        # This worker has no fused draft head, so ``logits_refined`` is always False here.
        num_gens, block_len = gen_logits.shape[:2]
        draft_hidden = (
            None
            if gen_hidden_states is None
            else gen_hidden_states.reshape(num_gens, block_len, -1)
        )
        first_prev = inputs["first_prev_tokens"]
        markov_sharded = getattr(draft_model, "markov_output_is_sharded", False)

        # Direct greedy Markov chain (DEP / unsharded head): skip refined-logits buffer and argmax.
        if (
            not spec_metadata.wants_advanced_draft_sampling
            and not markov_sharded
            and callable(getattr(draft_model, "apply_markov_chain_greedy", None))
            and hasattr(draft_model, "markov_w2")
            and gen_logits.shape[-1] == draft_model.markov_w2.shape[0]
        ):
            tokens = draft_model.apply_markov_chain_greedy(
                gen_logits, first_prev, hidden_states=draft_hidden
            )
            if self._d2t is not None:
                tokens = self._d2t[tokens] + tokens
            return tokens.to(torch.int32), gen_logits.shape[-1]

        # Sharded draft_markov_output (TP rejection sampling / non-VP fallback): run the
        # recurrent Markov chain on this rank's shard and gather once when full-vocab.
        if markov_sharded:
            mapping = self.mapping
            shard_w = draft_model.markov_w2.shape[0]
            full_vocab = getattr(draft_model, "markov_vocab_size", shard_w * mapping.tp_size)
            if gen_logits.shape[-1] == full_vocab:
                col_base = mapping.tp_rank * shard_w
                local_base = gen_logits[..., col_base : col_base + shard_w].contiguous()
            elif gen_logits.shape[-1] == shard_w:
                local_base = gen_logits
            else:
                raise NotImplementedError(
                    f"DSpark Markov head: draft logits width {gen_logits.shape[-1]} "
                    f"matches neither full vocab {full_vocab} nor shard {shard_w}."
                )

            def sharded_argmax_fn(step_logits):
                return self.greedy_sample_draft_with_tp_gather(step_logits, spec_metadata).long()

            vp = self._vocab_parallel
            exchange = (
                vp.head.exchange
                if vp is not None and isinstance(vp.head, SoftcapVocabParallelHead)
                else self._markov_tp_exchange
            )
            local_refined = draft_model.apply_markov_chain_logits(
                local_base,
                first_prev,
                hidden_states=draft_hidden,
                argmax_fn=sharded_argmax_fn,
                vocab_slice=None,
                tp_exchange=exchange,
            )
            refined = (
                allgather(local_refined, mapping, dim=-1)
                if gen_logits.shape[-1] == full_vocab
                else local_refined
            )
            tokens = self.sample_draft_tokens(
                refined, spec_metadata, batch_size, num_contexts=num_contexts
            )
            return tokens, refined.shape[-1]

        gen_logits = draft_model.apply_markov_chain_logits(
            gen_logits, first_prev, hidden_states=draft_hidden
        )
        tokens = self.sample_draft_tokens(
            gen_logits, spec_metadata, batch_size, num_contexts=num_contexts
        )
        return tokens, gen_logits.shape[-1]

    def _prepare_next_new_tokens(
        self,
        accepted_tokens: torch.Tensor,
        next_draft_tokens: torch.Tensor,
        batch_indices_cuda: torch.Tensor,
        batch_size: int,
        num_accepted_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if (
            accepted_tokens.is_cuda
            and accepted_tokens.stride(-1) == 1
            and next_draft_tokens.stride(-1) == 1
        ):
            return prepare_next_new_tokens(
                accepted_tokens, next_draft_tokens, num_accepted_tokens, batch_size
            )
        return super()._prepare_next_new_tokens(
            accepted_tokens,
            next_draft_tokens,
            batch_indices_cuda,
            batch_size,
            num_accepted_tokens,
        )
