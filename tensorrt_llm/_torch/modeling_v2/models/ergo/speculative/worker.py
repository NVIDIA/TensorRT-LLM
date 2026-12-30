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
"""Standalone Ergo DSpark worker for TP proposal exchange and single-request drafting."""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Callable, Iterator, cast
from weakref import proxy

import torch
from torch import nn

from tensorrt_llm._torch.attention.backends import AttentionMetadata
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata, SideStreamResult
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.interface import SpecMetadata
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from . import DEP16_MAX_BATCH, TP_LINEAR_MAX_BATCH

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.pyexecutor.sampler.penalties import PenaltyState
    from tensorrt_llm._torch.speculative.logit_edits import LogitEditState
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig

    from .ergo_draft_projections import DraftMLPSplit
    from .filtered_markov import FilteredMarkovSampler
    from .ll_logits_ag import AttentionDPLogitsProcessor
    from .sharded_chain import ShardedSampling
    from .tray_chain import TraySampling


def _same_view(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.data_ptr() == b.data_ptr()
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.dtype == b.dtype
    )


@dataclass(frozen=True)
class _ExchangeOverlap:
    """Side streams and context-row offsets of the drafter work that does not read the acceptance:
    DEP16's ``processor`` issues it; TP8 sharded steps also check verify rows on ``check``."""

    stream: torch.cuda.ExternalStream
    offsets: torch.Tensor
    processor: AttentionDPLogitsProcessor | None = None
    check: torch.cuda.ExternalStream | None = None


@dataclass(frozen=True)
class _Tray:
    """DEP16 tray verification and drafting (enable_tray_sampling): the plan, the DEP16 logits
    processor that projects on the tray's vocabulary quarters, and the proposal lengths of owner-chain
    steps whose engine passes none."""

    plan: TraySampling
    processor: AttentionDPLogitsProcessor
    lengths: torch.Tensor


@contextmanager
def _side_fork(side: torch.cuda.ExternalStream) -> Iterator[None]:
    """Run the block on ``side`` after the current stream's work; if the block raises, the current
    stream first waits for ``side``, so that no graph capture ends with a forked stream."""
    main = torch.cuda.current_stream()
    side.wait_stream(main)
    try:
        with torch.cuda.stream(side):
            yield
    except BaseException:
        main.wait_stream(side)
        raise


def _tp_leader_rows(values: torch.Tensor, mapping: Mapping) -> torch.Tensor:
    """Take one TP rank's sampled rows without a host synchronization."""
    from tensorrt_llm._torch.distributed.ops import allgather

    gathered = allgather(values, mapping, dim=0)
    assert isinstance(gathered, torch.Tensor)
    return gathered[: values.shape[0]]


def _tp_leader_accepted(
    tokens: torch.Tensor, lengths: torch.Tensor, mapping: Mapping
) -> tuple[torch.Tensor, torch.Tensor]:
    """Share the token block and its lengths in a single collective."""
    packed = torch.cat((tokens.flatten(), lengths))
    leader = _tp_leader_rows(packed, mapping)
    return leader[: tokens.numel()].view_as(tokens), leader[tokens.numel() :]


class ErgoDSparkWorker(DSparkWorker):
    """Keep the target's sampling and page-table specializations local to the worker."""

    _prefill_host: torch.Tensor | None = None
    _prefill_ready: torch.cuda.Event | None = None
    _prefill_rows: tuple[tuple[int, ...], torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    _tp_sample_mapping: Mapping | None = None
    _linear_commit: Callable[..., bool] | None = None
    _ancestral_sampler: "FilteredMarkovSampler | None" = None
    block_mlp: "DraftMLPSplit | None" = None
    _sharded: "ShardedSampling | None" = None
    # A context worker drafts the first block of each context-only request (enable_context_blocks).
    _context_blocks: bool = False
    # TP8 and DEP16 (enable_batched_draft_inputs): the first draft layer keeps its residual in the
    # noise block.
    _reuses_draft_noise: bool = False
    # DEP16 (enable_early_context) and TP8 (enable_sharded_side_work). Not the processor itself:
    # this nn.Module would register it as a submodule, and reads would keep returning the class
    # default.
    _overlap: _ExchangeOverlap | None = None
    # DEP16 (enable_tray_sampling): temperature-only steps verify and draft on vocabulary quarters.
    _tray: _Tray | None = None

    def enable_early_context(self, processor: AttentionDPLogitsProcessor) -> None:
        """Project a decode step's captured rows and their context K/V while ``processor`` moves the
        target logits between ranks (load time).

        Neither reads the acceptance: the store masks the rejected rows afterwards.
        """
        self._bind_side_stream(processor)

    def enable_sharded_side_work(self) -> None:
        """Run a sharded TP8 step's drafter work that does not read the acceptance on side streams
        (load time, after enable_sharded_sampling)."""
        self._bind_side_stream(None, check=True)

    def _bind_side_stream(
        self, processor: AttentionDPLogitsProcessor | None, *, check: bool = False
    ) -> None:
        """Make the side streams and the context-row offsets, and take the rows projected there."""
        from tensorrt_llm._torch.modules.multi_stream_utils import private_stream

        device = torch.device("cuda", torch.cuda.current_device())
        self._overlap = _ExchangeOverlap(
            private_stream(device.index, "ergo_early_context"),
            # Made at load: a tensor first made inside a graph capture is filled only by that graph.
            torch.arange(9, dtype=torch.long, device=device),
            processor,
            private_stream(device.index, "ergo_nonfinite") if check else None,
        )
        self.enable_target_rows_projection(self._take_target_rows)

    def _fork_target_rows(
        self,
        attn_metadata: AttentionMetadata,
        spec_metadata: DFlashSpecMetadata,
        draft_model: nn.Module,
    ) -> None:
        """Project the captured rows of a generation step and their context K/V on the side stream."""
        batch = attn_metadata.num_seqs
        rows = batch * 9
        if (
            attn_metadata.num_contexts
            or not self._ctx_buf_inited
            or not self._ctx_paged
            or self._ctx_len is None
            or self._ctx_kv_buf is None
            or self._batch_to_slot_buffer is None
            or spec_metadata.runtime_draft_len != 8
            or spec_metadata.is_ragged_verify
            or self._fused_gen_prepare_applies(spec_metadata)
        ):
            return
        captured = spec_metadata.get_hidden_states(rows)
        if captured is None or captured.shape[0] != rows:
            return
        overlap = self._overlap
        assert overlap is not None
        side = overlap.stream
        with _side_fork(side):
            # The positions that the store derives from the same context lengths after verification.
            slots = self._batch_to_slot_buffer.tensor[:batch]
            positions = (self._ctx_len[slots].unsqueeze(1) + overlap.offsets).reshape(-1)
            projected = draft_model.project_target_hidden(captured)
            keys = values = None
            if projected.dtype == self._ctx_kv_buf[0].dtype:
                keys, values = draft_model.precompute_context_kv(projected, positions)
            done = torch.cuda.Event()
            done.record(side)
        spec_metadata.target_rows_ahead = SideStreamResult(
            captured, (projected, keys, values), done
        )

    def _take_target_rows(
        self, draft_model: nn.Module, rows: torch.Tensor, spec_metadata: DFlashSpecMetadata
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None] | None:
        """The projection of ``rows`` and its context K/V made on the side stream, once the current
        stream waits for them; None for other rows."""
        ahead = spec_metadata.target_rows_ahead
        if ahead is None or not _same_view(rows, ahead.source):
            return None
        spec_metadata.target_rows_ahead = None
        projected, keys, values = ahead.join()
        assert projected is not None
        if keys is None or values is None:
            return projected, None
        overlap = self._overlap
        assert overlap is not None
        if overlap.processor is None:
            logger.info_once(
                "Draft context rows were projected after the sharded verification exchanges",
                key="ergo_sharded_early_context",
            )
        else:
            logger.info_once(
                "Draft context rows were projected beside the target logits exchange",
                key="ergo_early_context",
            )
        return projected, (keys, values)

    def _nonfinite_flags(
        self,
        hidden_states: torch.Tensor | None,
        attn_metadata: AttentionMetadata | None,
        spec_metadata: DFlashSpecMetadata | None,
        mapping: Mapping | None,
    ) -> torch.Tensor | None:
        overlap = self._overlap
        if (
            overlap is None
            or overlap.check is None
            or spec_metadata is None
            or not spec_metadata.sharded_target_logits
            or not isinstance(hidden_states, torch.Tensor)
        ):
            return super()._nonfinite_flags(hidden_states, attn_metadata, spec_metadata, mapping)
        # Every rank forks its all-gather at the same point, so the collectives keep one order
        # across ranks. Its own stream: a peer that arrives late holds up no other side work.
        with _side_fork(overlap.check):
            flags = super()._nonfinite_flags(hidden_states, attn_metadata, spec_metadata, mapping)
            done = torch.cuda.Event()
            done.record(overlap.check)
        spec_metadata.nonfinite_ahead = SideStreamResult(hidden_states, (flags,), done)
        logger.info_once(
            "Verify rows were checked for non-finite values beside the sharded verification",
            key="ergo_sharded_nonfinite",
        )
        return flags

    def _refresh_step_block_tables(
        self,
        attn_metadata: TrtllmAttentionMetadata,
        spec_metadata: DFlashSpecMetadata,
        num_seqs: int,
    ) -> None:
        overlap = self._overlap
        if (
            overlap is None
            or self._sharded is None
            or not spec_metadata.sharded_target_logits
            or self._ctx_block_tables is None
        ):
            super()._refresh_step_block_tables(attn_metadata, spec_metadata, num_seqs)
            return
        # Beside the verification: on a sharded step only the drafter inputs read the table.
        with _side_fork(overlap.stream):
            self._refresh_ctx_block_tables(attn_metadata, num_seqs)
            done = torch.cuda.Event()
            done.record(overlap.stream)
        spec_metadata.draft_table_ahead = SideStreamResult(self._ctx_block_tables, (), done)

    def prepare_1st_drafter_inputs(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor,
        hidden_states: torch.Tensor,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        attn_metadata: AttentionMetadata,
        spec_metadata: DFlashSpecMetadata,
        draft_model: nn.Module,
        total_target_tokens: int = 0,
    ):
        table = spec_metadata.draft_table_ahead
        if table is not None:
            # The context store and advance read it.
            spec_metadata.draft_table_ahead = None
            table.join()
            logger.info_once(
                "The draft block table was decoded beside the sharded verification",
                key="ergo_sharded_draft_table",
            )
        inputs = super().prepare_1st_drafter_inputs(
            input_ids,
            position_ids,
            hidden_states,
            accepted_tokens,
            num_accepted_tokens,
            attn_metadata,
            spec_metadata,
            draft_model,
            total_target_tokens,
        )
        if (
            self._overlap is not None
            and self._sharded is not None
            and spec_metadata.sharded_target_logits
        ):
            self._fork_sharded_first(spec_metadata, inputs["first_prev_tokens"])
        return inputs

    def _fork_sharded_first(
        self, spec_metadata: DFlashSpecMetadata, previous: torch.Tensor
    ) -> None:
        """Make the first draft position's anchors and Markov bias on this rank's columns on the
        side stream, beside the drafter layers."""
        overlap, sharded = self._overlap, self._sharded
        assert overlap is not None and sharded is not None
        with _side_fork(overlap.stream):
            anchor, bias = sharded.first_position(previous)
            done = torch.cuda.Event()
            done.record(overlap.stream)
        spec_metadata.markov_first_ahead = SideStreamResult(previous, (anchor, bias), done)

    def _draws_markov_block(
        self, draft_model: nn.Module, spec_metadata: SpecMetadata, batch_size: int, num_gens: int
    ) -> bool:
        """Whether this step draws its draft block with the filtered Markov sampler."""
        sampler = self._ancestral_sampler
        return bool(
            sampler is not None
            and not self._ancestral_override_enabled
            and num_gens == batch_size
            and 1 <= batch_size <= sampler.max_rows
            and spec_metadata.advanced_sampling_mode.is_fused
            and not spec_metadata.is_ragged_verify
            and not spec_metadata.is_spec_dec_tree
            and not spec_metadata.is_spec_dec_dynamic_tree
            and self._samples_block_ancestrally(draft_model, spec_metadata)
        )

    def _fork_markov_first(
        self, spec_metadata: DFlashSpecMetadata, previous: torch.Tensor, draft_model: nn.Module
    ) -> None:
        """Make the first draft position's anchors and Markov bias on the side stream."""
        from .filtered_markov import first_bias

        overlap = self._overlap
        assert overlap is not None
        side = overlap.stream
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            anchor, bias = first_bias(previous, draft_model.markov_w1, draft_model.markov_w2)
            done = torch.cuda.Event()
            done.record(side)
        spec_metadata.markov_first_ahead = SideStreamResult(previous, (anchor, bias), done)

    def _take_markov_first(
        self, spec_metadata: DFlashSpecMetadata, previous: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The first Markov position made from ``previous`` on the side stream, once the current
        stream waits for it; None without one."""
        ahead = spec_metadata.markov_first_ahead
        if ahead is None:
            return None
        spec_metadata.markov_first_ahead = None
        anchor, bias = ahead.join()
        if ahead.source is not previous:
            return None
        assert anchor is not None and bias is not None
        overlap = self._overlap
        assert overlap is not None
        if overlap.processor is None:
            logger.info_once(
                "The first Markov draft position was computed beside the drafter layers",
                key="ergo_sharded_markov_first",
            )
        else:
            logger.info_once(
                "The first Markov draft position was projected beside the draft logits exchange",
                key="ergo_markov_first",
            )
        return anchor, bias

    def _draft_block_forward(
        self, draft_model: nn.Module, attn_metadata: TrtllmAttentionMetadata, **block_inputs
    ) -> torch.Tensor:
        # A decode graph fixes the same padded counts on the entire attention-DP group.
        split = self.block_mlp
        if split is not None and attn_metadata.is_cuda_graph and not attn_metadata.num_contexts:
            batch = attn_metadata.num_seqs
            rows = attn_metadata.all_rank_num_tokens
            if (
                batch in split.batches
                and rows is not None
                and self.mapping is not None
                and len(rows) == self.mapping.tp_size
                and all(n == batch * 9 for n in rows)
                and block_inputs["noise_embedding"].shape == (batch, 8, 8192)
            ):
                block_inputs["block_mlp"] = split.project
        if self._reuses_draft_noise:
            # Each step makes a fresh noise block that nothing reads after the drafter.
            block_inputs["reuse_noise"] = True
        return super()._draft_block_forward(draft_model, attn_metadata, **block_inputs)

    def can_bind_ancestral_sampler(self, draft_model: nn.Module) -> bool:
        """Check the local draft head before ranks agree to prepare the sampler."""
        spec_config = cast("DSparkDecodingConfig", self.spec_config)
        return (
            self.mapping is not None
            and (
                (
                    # The ranks of 16-rank workers and of DEP32 sample their own draft blocks.
                    (
                        self.mapping.tp_size == 16
                        or (self.mapping.tp_size == 32 and self.mapping.enable_attention_dp)
                    )
                    and self._tp_sample_mapping is None
                )
                or (self.mapping.tp_size == 8 and self._tp_sample_mapping is self.mapping)
            )
            and spec_config is not None
            and spec_config.use_ancestral_draft_sampling
            and spec_config.max_draft_len == 8
            and draft_model.has_markov_head
            and draft_model.markov_w1 is not None
            and draft_model.markov_w2 is not None
        )

    def enable_fused_ancestral_sampling(self, draft_model: nn.Module) -> bool:
        """Prepare a filtered Markov sampler after loading the draft head on all TP ranks."""
        if not self.can_bind_ancestral_sampler(draft_model):
            return False
        from .filtered_markov import FilteredMarkovSampler

        assert self.mapping is not None
        self._ancestral_sampler = FilteredMarkovSampler.prepare(
            self.mapping, draft_model.markov_w1, draft_model.markov_w2
        )
        return self._ancestral_sampler is not None

    def enable_sharded_sampling(
        self, draft_model: nn.Module, max_rows: int, eligible: bool
    ) -> bool:
        """Verify and draft temperature-only blocks of up to ``max_rows`` requests on vocabulary
        shards if every TP rank is eligible; collective."""
        from .sharded_chain import ShardedSampling

        assert self.mapping is not None
        self._sharded = ShardedSampling.create(
            self.mapping,
            draft_model.markov_w1,
            draft_model.markov_w2,
            max_rows,
            # The sharded verifier reproduces the slot verifier.
            eligible and self._slot_verifier is not None,
        )
        if self._sharded is not None:
            logger.info(
                f"Temperature-only steps of up to {max_rows} requests verify and draft on vocabulary shards"
            )
        return self._sharded is not None

    def enable_tray_sampling(
        self, draft_model: nn.Module, processor: AttentionDPLogitsProcessor, eligible: bool
    ) -> bool:
        """Verify and draft DEP16 temperature-only blocks on the tray's vocabulary quarters if every
        rank is eligible; collective (load time). Owner-chain steps draw with the Markov sampler."""
        from .tray_chain import TraySampling

        assert self.mapping is not None
        plan = TraySampling.create(
            self.mapping,
            draft_model.markov_w1,
            draft_model.markov_w2,
            processor.tray_requests,
            eligible,
        )
        if plan is None:
            return False
        lengths = torch.zeros(
            DEP16_MAX_BATCH, dtype=torch.int32, device=draft_model.markov_w1.device
        )
        self._tray = _Tray(plan, processor, lengths)
        logger.info(
            f"Temperature-only steps of up to {plan.max_rows} requests per rank verify and draft "
            "on the tray's vocabulary quarters"
        )
        return True

    @property
    def samples_from_vocab_shards(self) -> bool:
        """Temperature-only steps verify and draft on vocabulary shards; greedy steps stay replicated."""
        return self._sharded is not None or self._tray is not None

    @property
    def shard_max_bad_words(self) -> int | None:
        """Bad words a request may carry on a tray step: the tray bans their tokens on its quarters
        and applies no other logit edit. None when every step's verifier applies all edits."""
        from .tray_chain import BANS

        return None if self._tray is None else BANS

    def release_tray_slot(self, slot: int) -> None:
        """A received request takes ``slot`` with its first proposals in its owner row."""
        if self._tray is not None:
            # The flags are written in a forward: update them under inference mode, in stream order.
            with torch.inference_mode():
                self._tray.plan.released(slot)

    def _verifies_on_tray(
        self, attn_metadata: AttentionMetadata, spec_metadata: SpecMetadata
    ) -> bool:
        tray = self._tray
        batch = attn_metadata.num_seqs
        rows = attn_metadata.all_rank_num_tokens
        return bool(
            tray is not None
            # Captured steps only: every rank of the group replays the same graph variant. The vote
            # leaves temperature-only batches whose requests carry at most BANS bad words and no
            # penalty, bias, logprobs or logits post-processor.
            and attn_metadata.is_cuda_graph
            and spec_metadata.is_all_temperature_only
            and attn_metadata.num_contexts == 0
            and 1 <= batch <= tray.plan.max_rows
            and rows is not None
            and all(n == 9 * batch for n in rows)
            and spec_metadata.runtime_draft_len == 8
            and not spec_metadata.is_ragged_verify
            and not spec_metadata.is_spec_dec_tree
            and not spec_metadata.is_spec_dec_dynamic_tree
            and spec_metadata.enable_penalty
            and spec_metadata.batch_slot_ids is not None
            and spec_metadata.draft_probs is not None
            and spec_metadata.logit_edit_state is not None
            and self.guided_decoder is None
        )

    def _verifies_on_shards(
        self, attn_metadata: AttentionMetadata, spec_metadata: SpecMetadata
    ) -> bool:
        sharded = self._sharded
        return (
            sharded is not None
            # Captured steps only: an eager step could compile a kernel on one rank while its peers wait.
            and attn_metadata.is_cuda_graph
            and spec_metadata.is_all_temperature_only
            and attn_metadata.num_contexts == 0
            and 1 <= attn_metadata.num_seqs <= sharded.max_rows
            and spec_metadata.runtime_draft_len == 8
            and not spec_metadata.is_ragged_verify
            and not spec_metadata.is_spec_dec_tree
            and not spec_metadata.is_spec_dec_dynamic_tree
            and spec_metadata.enable_penalty
            and spec_metadata.batch_slot_ids is not None
            and spec_metadata.draft_probs is not None
            and spec_metadata.penalty_state is not None
            and spec_metadata.logit_edit_state is not None
        )

    def target_logits(
        self, hidden_states, lm_head, logits_processor, attn_metadata, spec_metadata, draft_model
    ) -> torch.Tensor:
        overlap = self._overlap
        if overlap is not None:
            # Set on every step: side-stream work that a failed step left is never taken or waited for.
            spec_metadata.target_rows_ahead = spec_metadata.markov_first_ahead = None
            spec_metadata.draft_table_ahead = spec_metadata.nonfinite_ahead = None
        # Set on every step: a step whose target logits are this rank's columns also drafts on them.
        spec_metadata.sharded_target_logits = self._verifies_on_shards(
            attn_metadata, spec_metadata
        ) or self._verifies_on_tray(attn_metadata, spec_metadata)
        if spec_metadata.sharded_target_logits:
            if self._tray is not None:
                # This member's FP32 columns of the rows of every tray member.
                return self._tray.processor.forward(
                    hidden_states, lm_head, attn_metadata, True, tray_quarter=True
                )
            return lm_head.local_logits(hidden_states).float()
        if (
            overlap is None
            or overlap.processor is None
            or logits_processor is not overlap.processor
        ):
            return super().target_logits(
                hidden_states, lm_head, logits_processor, attn_metadata, spec_metadata, draft_model
            )
        # The base call for this worker's unsharded head, with the drafter context beside the exchange.
        return overlap.processor.forward(
            hidden_states,
            lm_head,
            attn_metadata,
            True,
            beside_exchange=partial(
                self._fork_target_rows, attn_metadata, spec_metadata, draft_model
            ),
        )

    def sample_and_accept_draft_tokens(self, logits, attn_metadata, spec_metadata):
        tray = self._tray
        if tray is not None:
            self._bind_tray_slots(tray.plan, spec_metadata)
            if spec_metadata.sharded_target_logits:
                return self._tray_verify(tray, logits, attn_metadata, spec_metadata)
            self._owner_step_proposals(tray, attn_metadata, spec_metadata)
        if not spec_metadata.sharded_target_logits:
            return super().sample_and_accept_draft_tokens(logits, attn_metadata, spec_metadata)
        assert self._sharded is not None
        batch = attn_metadata.num_seqs
        draft_tokens = self._reshape_draft_tokens_for_accept(spec_metadata, batch, logits.device)
        seed, offset = self._rng_state_per_request(
            spec_metadata, slot=spec_metadata.rng_accept_slot, end=batch
        )
        draft_model = self._draft_model_ref() if self._overlap is not None else None
        tokens, counts = self._sharded.verify(
            logits,
            draft_tokens,
            spec_metadata,
            seed,
            offset,
            # Once no kernel waits on a peer, the projection's all-reduce holds no SMs that a peer's
            # exchange kernel needs.
            after_exchange=None
            if draft_model is None
            else partial(self._fork_target_rows, attn_metadata, spec_metadata, draft_model),
        )
        self._fill_forced_drafts(tokens, draft_tokens, spec_metadata)
        counts = self._apply_force_accepted_tokens(
            counts, 0, draft_tokens.shape[1], spec_metadata=spec_metadata
        )
        return self._commit_accepted_tokens((tokens, counts), batch, spec_metadata)

    def _bind_tray_slots(self, plan: TraySampling, spec_metadata: SpecMetadata) -> None:
        """Size the tray's per-slot tables to the engine's slot rows once, at the first eager step
        and before any CUDA graph captures them."""
        probs = spec_metadata.draft_probs
        if probs is None or plan.slot_capacity == probs.shape[0]:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("The tray's slot tables must be sized before CUDA graph capture")
        plan.bind_slots(probs.shape[0])

    def _owner_step_proposals(
        self, tray: _Tray, attn_metadata: AttentionMetadata, spec_metadata: SpecMetadata
    ) -> None:
        """An owner-chain step verifies the slots whose latest proposals are in the tray's store
        against point masses at their drafts, and its own drafts go to the owners' slot rows."""
        slots = spec_metadata.batch_slot_ids[: attn_metadata.num_seqs]
        if not spec_metadata.is_all_greedy_sample:
            # Proposal lengths are per generation row, and context rows come first.
            gens = slots[attn_metadata.num_contexts :]
            lengths = self._engine_lengths(tray, spec_metadata)
            if lengths is None:
                tray.plan.owner_full_lengths(tray.lengths, gens)
                spec_metadata.draft_prob_lens = tray.lengths
            else:
                tray.plan.owner_lengths(lengths, gens)
        tray.plan.drafted_by_owners(slots)

    @staticmethod
    def _engine_lengths(tray: _Tray, spec_metadata: SpecMetadata) -> torch.Tensor | None:
        """The engine's proposal lengths, or None when it passes none (every draft is full)."""
        lengths = spec_metadata.draft_prob_lens
        return None if lengths is tray.lengths else lengths

    def _tray_verify(
        self,
        tray: _Tray,
        logits: torch.Tensor,
        attn_metadata: AttentionMetadata,
        spec_metadata: SpecMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Verify every tray request on this member's quarter; keep and commit this member's."""
        plan = tray.plan
        batch = attn_metadata.num_seqs
        draft_tokens = self._reshape_draft_tokens_for_accept(spec_metadata, batch, logits.device)
        seed, offset = self._rng_state_per_request(
            spec_metadata, slot=spec_metadata.rng_accept_slot, end=batch
        )
        lengths = self._engine_lengths(tray, spec_metadata)
        state = plan.share(
            spec_metadata.batch_slot_ids[:batch],
            draft_tokens,
            plan.full_lengths if lengths is None else lengths,
            spec_metadata.temperatures,
            self._draft_sampling_params(spec_metadata, 0, batch)[0],
            spec_metadata.logit_edit_state,
            seed,
            offset,
        )
        draft_model = self._draft_model_ref() if self._overlap is not None else None
        tokens, counts = plan.verify(
            logits,
            state,
            # Once no kernel waits on a peer, the drafter's context projection (with its own
            # exchange) holds no SMs that a peer's exchange kernel needs.
            after_exchange=None
            if draft_model is None
            else partial(self._fork_target_rows, attn_metadata, spec_metadata, draft_model),
        )
        mine = slice(plan.member * batch, (plan.member + 1) * batch)
        tokens, counts = tokens[mine], counts[mine]
        self._fill_forced_drafts(tokens, draft_tokens, spec_metadata)
        counts = self._apply_force_accepted_tokens(
            counts, 0, draft_tokens.shape[1], spec_metadata=spec_metadata
        )
        return self._commit_accepted_tokens((tokens, counts), batch, spec_metadata)

    def _tray_draft(
        self, plan: TraySampling, logits: torch.Tensor, inputs: dict, spec_metadata, batch: int
    ) -> tuple[torch.Tensor, int]:
        """Draw every tray request's block on this member's quarter into the tray's store; this
        member's tokens."""
        from tensorrt_llm._torch.speculative.interface import _RNG_SLOT_SPAN

        from .linear_block_verify import draft_rng_offsets
        from .tray_chain import VOCAB

        state = plan.shared_state(batch)
        previous = plan.share_previous(inputs["first_prev_tokens"][:batch])
        requests = state.offsets - spec_metadata.rng_accept_slot * _RNG_SLOT_SPAN
        offsets = draft_rng_offsets(
            requests, 0, requests.numel(), 8, spec_metadata.rng_draft_slot(0), _RNG_SLOT_SPAN
        ).view(-1, 8)
        tokens = plan.draft(
            logits, previous, state.slots, state.draft_temperatures, state.seeds, offsets
        )
        plan.drafted_on_tray(spec_metadata.batch_slot_ids[:batch])
        spec_metadata.draft_probs_last_dim = VOCAB
        return tokens[plan.member * batch : (plan.member + 1) * batch], VOCAB

    def _try_fused_draft_head_and_refine(
        self, draft_model, hidden, attn_metadata, inputs, spec_metadata, num_gens, k
    ):
        if spec_metadata.sharded_target_logits and self._tray is not None:
            # [4B, 8, quarter]: this member's columns of every tray request's draft block.
            local = self._tray.processor.forward(
                hidden, draft_model.draft_lm_head, attn_metadata, True, tray_quarter=True
            )
            local = draft_model.apply_draft_logit_transform(local)
            return local.view(-1, k, local.shape[-1])
        if spec_metadata.sharded_target_logits:
            # This rank's columns without the Markov bias, which the sharded drafter adds.
            local = draft_model.draft_lm_head.local_logits(hidden).float()
            local = draft_model.apply_draft_logit_transform(local)
            return local.reshape(num_gens, k, local.shape[-1])
        overlap = self._overlap
        if (
            overlap is None
            or overlap.processor is None
            or draft_model.logits_processor is not overlap.processor
            or not self._draws_markov_block(
                draft_model, spec_metadata, attn_metadata.num_seqs, num_gens
            )
        ):
            return super()._try_fused_draft_head_and_refine(
                draft_model, hidden, attn_metadata, inputs, spec_metadata, num_gens, k
            )
        # The stock draft head, with the first Markov position beside its exchange. The logits stay
        # without the Markov bias, which the filtered Markov sampler adds.
        logits = overlap.processor.forward(
            hidden,
            draft_model.draft_lm_head,
            attn_metadata,
            True,
            beside_exchange=partial(
                self._fork_markov_first, spec_metadata, inputs["first_prev_tokens"], draft_model
            ),
        )
        logits = draft_model.apply_draft_logit_transform(logits)
        return logits.reshape(num_gens, k, logits.shape[-1])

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
            if self._overlap is not None:
                pending = (
                    spec_metadata.target_rows_ahead,
                    spec_metadata.markov_first_ahead,
                    spec_metadata.draft_table_ahead,
                    # The step's non-finite flags are read once this returns.
                    spec_metadata.nonfinite_ahead,
                )
                spec_metadata.target_rows_ahead = spec_metadata.markov_first_ahead = None
                spec_metadata.draft_table_ahead = spec_metadata.nonfinite_ahead = None
                # No graph may end with side-stream work.
                for ahead in pending:
                    if ahead is not None:
                        ahead.join()

    def enable_tp_sample_sync(self) -> None:
        """Share sampled blocks across ranks serving the same requests.

        Single-token steps and the DFlash block sampler still draw on each rank.
        """
        if (
            self.mapping is None
            or self.mapping.tp_size <= 1
            or not self.mapping.tp_group_shares_requests
        ):
            raise ValueError("Sample synchronization requires a TP group with shared requests")
        self._tp_sample_mapping = self.mapping

    def _commit_accepted_tokens(
        self,
        accepted: tuple[torch.Tensor, torch.Tensor],
        batch_size: int,
        spec_metadata: SpecMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # skip_drafting commits a single token for its side effects and returns the local sample.
        # Sharded steps reach the same decision on every rank from the same exchanged values.
        if (
            not spec_metadata.sharded_target_logits
            and self._tp_sample_mapping is not None
            and not spec_metadata.is_all_greedy_sample
            and accepted[0].shape[1] > 1
        ):
            # Seeded floating-point sampling can differ across ranks. Agree before
            # updating penalties, advancing draft KV or finishing requests.
            accepted = _tp_leader_accepted(*accepted, self._tp_sample_mapping)
        if (
            self._linear_commit is not None
            and getattr(spec_metadata, "enable_penalty", False)
            and spec_metadata.batch_slot_ids is not None
            and not spec_metadata.is_ragged_verify
            and not spec_metadata.is_spec_dec_tree
            and not spec_metadata.is_spec_dec_dynamic_tree
            and self._linear_commit(
                *accepted,
                spec_metadata.batch_slot_ids,
                spec_metadata.penalty_state,
                spec_metadata.logit_edit_state,
            )
        ):
            return accepted
        return super()._commit_accepted_tokens(accepted, batch_size, spec_metadata)

    _linear_batch_limit = TP_LINEAR_MAX_BATCH
    _linear_edit: (
        Callable[
            [
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                "PenaltyState | None",
                "LogitEditState | None",
            ],
            torch.Tensor | None,
        ]
        | None
    ) = None

    def enable_paged_verification(self) -> None:
        """Verify linear requests using their own proposal slots and the engine sampler."""
        spec = cast("DSparkDecodingConfig", self.spec_config)
        if (
            self.mapping is None
            or not (
                (self.mapping.tp_size == 8 and self._tp_sample_mapping is not None)
                or (self.mapping.tp_size in (16, 32) and self.mapping.enable_attention_dp)
            )
            or spec.max_draft_len != 8
            or not spec.enable_penalty
            or not spec.use_rejection_sampling
            or spec.rejection_sample_method != "block"
            or spec.advanced_sampling_mode is not AdvancedSamplingMode.FULL
            or torch.are_deterministic_algorithms_enabled()
            or os.environ.get("FORCE_DETERMINISTIC") == "1"
        ):
            return
        if self.mapping.enable_attention_dp:
            self._linear_batch_limit = DEP16_MAX_BATCH
        self.enable_fused_logit_edits()
        self.enable_linear_rejection_sampling(batched=True)

    def enable_fused_logit_edits(self) -> None:
        """Bind the linear verification editor for this worker at load."""
        from .fused_logit_edits import edit_linear_requests

        self._linear_edit = edit_linear_requests

    def _edit_target_logits(
        self,
        logits: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        spec_metadata: SpecMetadata,
    ) -> torch.Tensor:
        if (
            self._sharded is not None
            and batch_size > num_contexts
            and draft_tokens.ndim == 2
            and draft_tokens.shape[1] > 0
            and spec_metadata.draft_probs is not None
            and spec_metadata.batch_slot_ids is not None
            and self._can_use_rejection_sampling(spec_metadata)
        ):
            # The previous step may have drafted on shards: verification reads every column.
            assert self.mapping is not None
            self._sharded.gather_proposals(spec_metadata, num_contexts, batch_size, self.mapping)
        edit = self._linear_edit
        if (
            edit is not None
            and num_contexts == 0
            and 1 <= batch_size <= self._linear_batch_limit
            and logits.is_cuda
            and draft_tokens.shape == (batch_size, 8)
            and isinstance(spec_metadata, SpecMetadata)
            and spec_metadata.enable_penalty
            and not spec_metadata.is_ragged_verify
            and not spec_metadata.is_spec_dec_tree
            and not spec_metadata.is_spec_dec_dynamic_tree
            and spec_metadata.batch_slot_ids is not None
        ):
            slots = spec_metadata.batch_slot_ids
            state = spec_metadata.logit_edit_state
            edited = edit(logits, draft_tokens, slots, spec_metadata.penalty_state, state)
            if edited is not None:
                return edited
        return super()._edit_target_logits(
            logits, draft_tokens, num_contexts, batch_size, spec_metadata
        )

    def enable_linear_rejection_sampling(self, *, batched: bool = False) -> None:
        """Bind the slot verifier and its matching penalty update."""
        from .fused_logit_edits import commit_linear_requests
        from .linear_slot_verify import verify_linear_rejection

        self._slot_verifier = partial(
            verify_linear_rejection,
            pdl=get_env_enable_pdl(),
            worker=proxy(self) if batched else None,
            max_batch=self._linear_batch_limit,
        )
        self._linear_commit = partial(commit_linear_requests, max_batch=self._linear_batch_limit)

    _single_block_verify: (
        Callable[
            [
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                Callable[[torch.Tensor], torch.Tensor],
            ],
            tuple[torch.Tensor, torch.Tensor] | None,
        ]
        | None
    ) = None

    def enable_fused_block_verify(self) -> None:
        """Bind the verifier for single-request linear decode blocks at load."""
        from .linear_block_verify import verify_single_block

        self._single_block_verify = verify_single_block

    def _block_verify(
        self,
        spec_metadata: SpecMetadata,
        draft_tokens: torch.Tensor,
        draft_probs: torch.Tensor,
        target_probs: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        verify = self._single_block_verify
        if (
            verify is not None
            and spec_metadata.advanced_sampling_mode.is_fused
            and not spec_metadata.is_ragged_verify
            and not spec_metadata.is_spec_dec_tree
            and not spec_metadata.is_spec_dec_dynamic_tree
        ):
            sample_emitted = self._block_emission_sampler(spec_metadata, seed, offset)
            result = verify(draft_tokens, draft_probs, target_probs, seed, offset, sample_emitted)
            if result is not None:
                return result
        return super()._block_verify(
            spec_metadata, draft_tokens, draft_probs, target_probs, seed, offset
        )

    def _sample_block_draft_tokens(
        self,
        draft_model: nn.Module,
        gen_logits: torch.Tensor,
        gen_hidden_states: torch.Tensor,
        inputs: dict,
        spec_metadata: SpecMetadata,
        num_contexts: int,
        batch_size: int,
        logits_refined: bool = False,
    ) -> tuple[torch.Tensor, int]:
        if spec_metadata.sharded_target_logits and self._tray is not None:
            return self._tray_draft(self._tray.plan, gen_logits, inputs, spec_metadata, batch_size)
        first = None
        if self._overlap is not None:
            first = self._take_markov_first(spec_metadata, inputs["first_prev_tokens"])
        if spec_metadata.sharded_target_logits:
            sharded = self._sharded
            assert sharded is not None
            temperatures = self._draft_sampling_params(spec_metadata, 0, batch_size)[0]
            proposals = sharded.draft(
                gen_logits, inputs["first_prev_tokens"], spec_metadata, temperatures, first=first
            )
            spec_metadata.draft_probs_last_dim = sharded.vocab
            return proposals, sharded.vocab
        sampler = self._ancestral_sampler
        proposals = None
        if self._draws_markov_block(
            draft_model, spec_metadata, batch_size, batch_size - num_contexts
        ):
            assert sampler is not None
            gen_logits = self.maybe_gather_sharded_draft_logits(gen_logits, spec_metadata)
            proposals = sampler.sample(
                gen_logits,
                inputs["first_prev_tokens"],
                draft_model.markov_w1,
                draft_model.markov_w2,
                spec_metadata,
                self._draft_sampling_params(spec_metadata, 0, batch_size),
                first=first,
            )
        if proposals is None:
            proposals, vocab = super()._sample_block_draft_tokens(
                draft_model,
                gen_logits,
                gen_hidden_states,
                inputs,
                spec_metadata,
                num_contexts,
                batch_size,
                logits_refined=logits_refined,
            )
        else:
            vocab = gen_logits.shape[-1]
            spec_metadata.draft_probs_last_dim = vocab
        if (
            self._tp_sample_mapping is not None
            and self.spec_config.use_ancestral_draft_sampling
            and spec_metadata.advanced_sampling_mode is not AdvancedSamplingMode.NO_TOPK_NO_TOPP
            and self._samples_block_ancestrally(draft_model, spec_metadata)
        ):
            # The TP leader also verifies the proposals against its stored probabilities.
            proposals = _tp_leader_rows(proposals, self._tp_sample_mapping)
        return proposals, vocab

    def enable_ergo_kv(self, draft_model: nn.Module) -> None:
        """Install paged context and block writes for the Ergo drafter."""
        from . import ergo_ctxkv, ergo_draft_book

        self.enable_fused_ctx_store(ergo_ctxkv.store)
        self.enable_fused_ctx_advance(
            ergo_draft_book.gen_prepare_b, guards_allocation_and_updates_lengths=True
        )
        self.enable_int32_accept_counts("Ergo")
        draft_model._dflash_block_store = ergo_ctxkv.block_store

    @staticmethod
    def _supports_ergo_draft(draft_model: nn.Module, tp_size: int) -> bool:
        if not callable(getattr(draft_model, "set_draft_projection_binder", None)):
            return False
        mapping = draft_model.model_config.mapping
        if (
            mapping.tp_size != tp_size
            or mapping.enable_attention_dp
            or draft_model.model_config.torch_dtype != torch.bfloat16
            or draft_model.dflash_attention_backend != "TRTLLM"
            or draft_model.block_size != 8
            or draft_model.config.model_type != "qwen3"
            or draft_model.config.hidden_size != 8192
            or len(draft_model.model.layers) != 5
            or draft_model.is_dflash2
            or draft_model.has_block_conv
            or getattr(draft_model, "fc", None) is not None
        ):
            return False
        return True

    def prepare_tp8_draft(self, draft_model: nn.Module) -> bool:
        """Check the TP8 shape and provision the reversible fused reductions before voting."""
        return (
            not torch.are_deterministic_algorithms_enabled()
            and os.environ.get("FORCE_DETERMINISTIC") != "1"
            and self._supports_ergo_draft(draft_model, 8)
            and self.enable_fused_ar_norm(draft_model)
        )

    def bind_tp_draft(self, draft_model: nn.Module) -> None:
        """Shard the drafter's input projection before loading its weights."""
        from .ergo_draft_projections import bind_projections

        draft_model.set_draft_projection_binder(bind_projections)
        self.enable_attention_pdl(draft_model, get_env_enable_pdl())

    def enable_tp8_draft_glue(self, draft_model: nn.Module) -> None:
        """Share one page table per step over the TP8 drafter's layers and skip the copies whose
        readers take strided views (load time)."""
        from ..ops.spec.ergo_draft_decode_table import DraftDecodeTable

        self.enable_decode_table(draft_model, DraftDecodeTable())
        self.enable_lean_glue(draft_model)

    def enable_batched_draft_inputs(self, draft_model: nn.Module) -> None:
        """Build the drafter inputs and paged indices of a step of 1-16 requests in one launch each,
        and keep the first draft layer's residual in the step's noise block (load time)."""
        from ..ops.spec.ergo_draft_inputs import ergo_draft_inputs, ergo_draft_paged_indices

        self.enable_fused_drafter_inputs(ergo_draft_inputs)
        self.enable_fused_forward_indices(draft_model, ergo_draft_paged_indices)
        self._reuses_draft_noise = True

    def enable_ergo_draft(self, draft_model: nn.Module) -> bool:
        """Bind the single-request TP16 Ergo drafter's generation operations at load time."""
        if not self._supports_ergo_draft(draft_model, 16):
            return False
        from ..ops.spec.ergo_draft_decode_table import DraftDecodeTable
        from . import ergo_draft_book

        self.bind_tp_draft(draft_model)
        self.enable_decode_table(draft_model, DraftDecodeTable())
        self.enable_fused_ar_norm(draft_model)
        self.enable_lean_glue(draft_model)
        self.enable_fused_drafter_inputs(ergo_draft_book.gen_prepare_a)
        self.enable_ergo_kv(draft_model)
        self.enable_fused_forward_indices(draft_model, ergo_draft_book.dflash_paged_prelude)
        self.enable_fused_block_refresh(ergo_draft_book.refresh)
        self.supports_context_draft = True
        return True

    def release_ctx_buffers(self) -> None:
        self._prefill_rows = None
        self._prefill_host = None
        self._prefill_ready = None
        super().release_ctx_buffers()

    def prepare_managed_draft_cache(
        self,
        draft_model: nn.Module,
        spec_metadata: SpecMetadata,
        attn_metadata: TrtllmAttentionMetadata,
        resource_manager: object,
    ) -> None:
        """Decode the table once and read its allocation while the target runs."""
        self._prefill_rows = None
        if self.mapping is None:
            return
        rows = attn_metadata.num_contexts
        if rows <= 0 or rows != attn_metadata.num_seqs:
            return
        dep8 = self.mapping.tp_size == 8 and self.mapping.enable_attention_dp
        if dep8:
            if spec_metadata.is_cuda_graph:
                return
        elif (
            not self.supports_context_draft
            or rows != 1
            or self.mapping.tp_size != 16
            or self.mapping.enable_attention_dp
        ):
            return
        if (
            not attn_metadata.num_ctx_tokens
            or not spec_metadata.runtime_draft_len
            or not self._ctx_buf_inited
            or not self._ctx_unified_cache
            or self._ctx_block_counts_host is not None
            or self._ctx_counts_full_row
        ):
            return
        manager = self._ctx_kv_manager
        if (
            not isinstance(manager, KVCacheManagerV2)
            or manager is not attn_metadata.kv_cache_manager
            or (not dep8 and manager.max_batch_size != 1)
            or self._ctx_block_tables is None
            or self._ctx_block_counts is None
            or attn_metadata.kv_cache_block_offsets is None
            or attn_metadata.request_ids is None
            or len(attn_metadata.request_ids) != rows
            or not prefer_pinned()
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        if not super()._refresh_ctx_block_tables(attn_metadata, rows):
            return
        counts = self._ctx_block_counts
        if self._prefill_host is None:
            self._prefill_host = torch.empty(
                counts.numel(), dtype=counts.dtype, device="cpu", pin_memory=prefer_pinned()
            )
            self._prefill_ready = torch.cuda.Event()
        assert self._prefill_ready is not None
        self._prefill_host[:rows].copy_(counts[:rows], non_blocking=True)
        self._prefill_ready.record()
        self._prefill_rows = (
            tuple(attn_metadata.request_ids),
            attn_metadata.kv_cache_block_offsets,
            self._ctx_block_tables,
            counts,
        )

    def _has_prefill_rows(self, attn_metadata: TrtllmAttentionMetadata, rows: int) -> bool:
        if self._prefill_rows is None:
            return False
        request_ids, offsets, tables, counts = self._prefill_rows
        return (
            self._ctx_unified_cache
            and self._ctx_kv_manager is attn_metadata.kv_cache_manager
            and tables is self._ctx_block_tables
            and offsets is attn_metadata.kv_cache_block_offsets
            and counts is self._ctx_block_counts
            and attn_metadata.request_ids is not None
            and len(request_ids) == rows
            and tuple(attn_metadata.request_ids) == request_ids
        )

    def _refresh_ctx_block_tables(
        self, attn_metadata: TrtllmAttentionMetadata, num_seqs: int
    ) -> bool:
        if self._has_prefill_rows(attn_metadata, num_seqs):
            return True
        self._prefill_rows = None
        return super()._refresh_ctx_block_tables(attn_metadata, num_seqs)

    def _ctx_alloc_tokens(
        self, attn_metadata: TrtllmAttentionMetadata, num_contexts: int
    ) -> list[int]:
        if not self._has_prefill_rows(attn_metadata, num_contexts):
            self._prefill_rows = None
            return super()._ctx_alloc_tokens(attn_metadata, num_contexts)
        self._prefill_rows = None
        assert self._prefill_ready is not None and self._prefill_host is not None
        self._prefill_ready.synchronize()
        return [pages * self._ctx_page_size for pages in self._prefill_host[:num_contexts].tolist()]

    def enable_context_blocks(self) -> None:
        """Draft each context-only request's first block on its last prompt chunk (load time)."""
        self.supports_context_draft = True
        self._context_blocks = True

    def _finish_draft_proposals(
        self,
        draft_model: nn.Module,
        attn_metadata: AttentionMetadata,
        spec_metadata: DFlashSpecMetadata,
        draft_kv_cache_manager: object,
        accepted_tokens: torch.Tensor,
        gen_draft_tokens: torch.Tensor,
    ) -> torch.Tensor | None:
        if self._context_blocks:
            contexts = attn_metadata.num_contexts
            if contexts == 0 or attn_metadata.num_seqs != contexts:
                return None
            from .ergo_context_draft import draft_context_blocks

            with self.draft_kv_cache_context(attn_metadata, draft_kv_cache_manager):
                blocks = draft_context_blocks(
                    self, draft_model, attn_metadata, spec_metadata, accepted_tokens
                )
            if blocks is not None:
                # Rows without a block keep their placeholder proposals; the base
                # worker writes those only when no block is returned.
                self.write_context_onehot_draft_probs(
                    spec_metadata, contexts, 0, spec_metadata.runtime_draft_len
                )
            return blocks
        if attn_metadata.num_contexts != 1 or attn_metadata.num_seqs != 1:
            return None
        pending = spec_metadata.context_draft
        if pending is None or not pending.stored:
            return None
        from .ergo_context_draft import draft_first_block

        with self.draft_kv_cache_context(attn_metadata, draft_kv_cache_manager):
            first_block = draft_first_block(
                self, draft_model, attn_metadata, spec_metadata, accepted_tokens
            )
        if first_block is not None:
            pending.width = spec_metadata.runtime_draft_len
        return first_block

    def _prepare_next_new_tokens(
        self,
        accepted_tokens: torch.Tensor,
        next_draft_tokens: torch.Tensor,
        batch_indices_cuda: torch.Tensor,
        batch_size: int,
        num_accepted_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Build the single request's next block, starting with the last accepted token."""
        if (
            self.supports_context_draft
            and batch_size == 1
            and accepted_tokens.is_cuda
            and accepted_tokens.shape == (1, 9)
            and next_draft_tokens.shape == (1, 8)
            and accepted_tokens.dtype == next_draft_tokens.dtype == torch.int32
            and accepted_tokens.device == next_draft_tokens.device
            and all(
                t.ndim == 1
                and t.numel() >= 1
                and t.is_contiguous()
                and t.dtype in (torch.int32, torch.int64)
                and t.device == accepted_tokens.device
                for t in (batch_indices_cuda, num_accepted_tokens)
            )
        ):
            from tensorrt_llm._torch.attention.kernels.blackwell.dspark.generation_prepare import (
                dspark_next_new_tokens,
            )

            return dspark_next_new_tokens(
                accepted_tokens, next_draft_tokens, batch_indices_cuda, num_accepted_tokens
            )
        return super()._prepare_next_new_tokens(
            accepted_tokens, next_draft_tokens, batch_indices_cuda, batch_size, num_accepted_tokens
        )
