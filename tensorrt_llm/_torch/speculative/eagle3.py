# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Iterator, List, Optional, Set

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.custom_ops import inplace_slice_copy
from tensorrt_llm._torch.pyexecutor.device_copy import (CopySiteEnum,
                                                        DeviceCopyBuffer,
                                                        Direction)
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..attention.backends import AttentionMetadata
from ..attention.backends.flashinfer import FlashInferAttentionMetadata
from ..attention.backends.sparse.params import MTPIndexShareMetadata
from ..attention.metadata.core import TrtllmCoreMetadata
from ..attention.metadata.draft.base import DraftMetadata
from ..model_config import ModelConfig
from ..modules.bf16_draft_head import is_plain_mtp_shared_head
from ..modules.logits_processor import LogitsProcessor
from ..modules.multi_stream_utils import do_multi_stream
from ..pyexecutor.llm_request import LlmRequest
from ..pyexecutor.resource_manager import (BaseResourceManager, SlotManager,
                                           SpeculativeAcceptance)
from ..pyexecutor.scheduler import ScheduledRequests
from ..utils import get_model_extra_attrs
from .fused_accept import step0_epilogue
from .interface import (INVALID_PROMPT_LOOKAHEAD_TOKEN, DraftRowPick,
                        SpecMetadata, SpecWorkerBase,
                        advance_draft_runtime_kv_lens,
                        supports_sharded_target_sampling)
from .kept_rows import (DraftKeptRows, generation_only_on_every_rank,
                        kept_row_ids)
from .mtp import _select_mtp_position_ids
from .sa_enhancer import SADraftEnhancer
from .spec_tree_manager import SpecTreeManager
from .vocab_parallel import is_vocab_sharded_lm_head

if TYPE_CHECKING:
    from ...llmapi.llm_args import EagleDecodingConfig, MTPDecodingConfig


class Eagle3CopySite(CopySiteEnum):
    BATCH_INDICES = ("eagle3.batch_indices", Direction.H2D)
    SLOT_IDS = ("eagle3.slot_ids", Direction.H2D)


@contextlib.contextmanager
def _draft_loop_metadata(
        draft_hooks: DraftMetadata,
        num_accepted_tokens: torch.Tensor) -> Iterator[TrtllmCoreMetadata]:
    """Yield the metadata v2 of a draft loop, ready for its first step."""
    # The attention custom ops resolve the metadata from the model's extra
    # attributes, not from their arguments.
    extra_attrs = get_model_extra_attrs()
    target_metadata_ref = (extra_attrs.get("attention_metadata")
                           if extra_attrs is not None else None)
    draft_hooks.begin_draft_loop_all(num_accepted_tokens)
    try:
        draft_hooks.begin_draft_step_all(0)
        if extra_attrs is not None:
            extra_attrs["attention_metadata"] = weakref.ref(
                draft_hooks.draft_metadata)
        yield draft_hooks.draft_metadata
    finally:
        if extra_attrs is not None:
            extra_attrs["attention_metadata"] = target_metadata_ref
        draft_hooks.end_draft_loop_all()


def _reset_mtp_index_share(attn_metadata: MTPIndexShareMetadata) -> None:
    """Clear the draft-loop state a sparse indexer reads."""
    attn_metadata.set_skip_topk(False)
    attn_metadata.set_in_mtp_draft_loop(False)
    attn_metadata.set_mtp_num_accepted(None)


class Eagle3ResourceManager(BaseResourceManager):
    """
    Eagle3 needs to save the hidden states for the draft model. Use this class
    to manage the hidden states.
    """

    def __init__(self,
                 config: "EagleDecodingConfig",
                 dtype: torch.dtype,
                 hidden_size: int,
                 max_num_requests: int,
                 max_seq_len: int,
                 max_num_tokens: int,
                 sa_manager=None,
                 num_seq_slots: Optional[int] = None):
        self.dtype = dtype
        self.max_draft_len = config.max_draft_len
        self.hidden_size = hidden_size
        self.max_num_requests = max_num_requests
        self.max_seq_len = max_seq_len
        # Optional SA manager for EAGLE3+SA mode
        self.sa_manager = sa_manager
        self.num_seq_slots = max(num_seq_slots or 0, max_num_requests)
        # There could be dummy request for padding batch when using CUDA graph.
        # Reserve one more slot for the dummy request.
        slot_size = max(self.num_seq_slots, self.max_seq_len) + 1
        self.slot_manager = SlotManager(slot_size)
        # This class is reused by MTP_EAGLE
        from ...llmapi.llm_args import EagleDecodingConfig

        if isinstance(config, EagleDecodingConfig):
            self.max_total_draft_tokens = config.tokens_per_gen_step - 1
        else:
            self.max_total_draft_tokens = self.max_draft_len

        # empty hidden states tensor
        max_num_tokens = min(max_num_tokens, max_num_requests *
                             self.max_seq_len) + (self.max_total_draft_tokens +
                                                  1) * max_num_requests

        self.hidden_states = torch.empty(
            (max_num_tokens, self.hidden_size * config.num_capture_layers),
            dtype=self.dtype,
            device='cuda')
        self.batch_indices_cuda = torch.empty(
            [max_num_requests],
            dtype=torch.int,
            device='cuda',
        )
        # sequence length, only used for metadata preparation
        self.seq_lens = {i: 0 for i in range(slot_size)}

        # Per-request delta pool tracking whether the request is in the
        # thinking phase; mirrors MTPHiddenStatesManager.mtp_relaxed_delta_pool.
        self.use_relaxed_acceptance_for_thinking = getattr(
            config, 'use_relaxed_acceptance_for_thinking', False)
        if self.use_relaxed_acceptance_for_thinking:
            self.relaxed_delta_pool = torch.zeros((slot_size, ),
                                                  dtype=torch.float,
                                                  device='cuda')
        # start indices of each slot
        self.start_indices = {i: 0 for i in range(slot_size)}
        self.spec_tree_manager = None

        if isinstance(config, EagleDecodingConfig) and config.use_dynamic_tree:
            self.spec_tree_manager = SpecTreeManager(
                max_num_requests=self.max_num_requests,
                max_draft_len=self.max_draft_len,
                max_total_draft_tokens=self.max_total_draft_tokens,
                dynamic_tree_max_topK=config.dynamic_tree_max_topK,
                num_seq_slots=self.num_seq_slots,
            )

    def prepare_resources(self, scheduled_batch: ScheduledRequests):
        context_batch = scheduled_batch.context_requests
        # allocate hidden state tensors and update slot ids
        self.slot_ids = []
        for req in context_batch:
            if req.is_first_context_chunk:
                # A padding dummy (e.g. the attention-DP idle-rank dummy) may
                # already hold a slot from add_dummy_requests -- reuse it
                # instead of re-adding, which SlotManager.add_slot only
                # tolerates for the CUDA-graph dummy id.
                slot_id = self.slot_manager.get_slot(req.request_id)
                if slot_id is None:
                    slot_id = self.slot_manager.add_slot(req.request_id)
                self.slot_ids.append(slot_id)
                if self.use_relaxed_acceptance_for_thinking:
                    self.relaxed_delta_pool[slot_id].fill_(0)

    def update_resources(self, scheduled_batch: ScheduledRequests):
        pass

    def free_resources(self, request: LlmRequest):
        slot_id = self.slot_manager.get_slot(request.request_id)
        self.seq_lens[slot_id] = 0
        self.start_indices[slot_id] = 0
        if self.use_relaxed_acceptance_for_thinking:
            self.relaxed_delta_pool[slot_id].fill_(0)
        self.slot_manager.remove_slot(request.request_id)
        if self.sa_manager is not None:
            self.sa_manager.remove_request(request.request_id)

    def add_dummy_requests(self, request_ids: List[int]):
        for rid in request_ids:
            # A padding dummy can be registered more than once under the same
            # draft-length-derived request ID. Reserve the slot once and share
            # it; dummy outputs are discarded, so the slot contents never
            # matter (mirrors SuffixAutomatonManager).
            if self.slot_manager.get_slot(rid) is None:
                self.slot_manager.add_slot(rid)
        if self.sa_manager is not None:
            self.sa_manager.add_dummy_requests(request_ids)

    def shutdown(self):
        if self.sa_manager is not None:
            self.sa_manager.shutdown()

    def get_max_resource_count(self) -> int:
        return self.max_num_requests

    def get_needed_resource_to_completion(self, request: LlmRequest):
        return 0


class Eagle3OneModelDynamicTreeResourceManager(BaseResourceManager):
    """
    Lightweight resource manager for one-model EAGLE3 dynamic tree mode.
    Holds a SpecTreeManager so that model_engine and sampler can access it
    for tree attention setup and verification routing.
    """

    hidden_states: Optional[torch.Tensor] = None
    batch_indices_cuda: Optional[torch.Tensor] = None

    def __init__(self,
                 config: "EagleDecodingConfig",
                 max_num_requests: int,
                 num_seq_slots: Optional[int] = None):
        self.max_num_requests = max_num_requests
        self.batch_indices_cuda = torch.empty(
            [max_num_requests],
            dtype=torch.int,
            device='cuda',
        )
        self.spec_tree_manager = SpecTreeManager(
            max_num_requests=max_num_requests,
            max_draft_len=config.max_draft_len,
            max_total_draft_tokens=config.tokens_per_gen_step - 1,
            dynamic_tree_max_topK=config.dynamic_tree_max_topK,
            num_seq_slots=num_seq_slots,
        )

    def free_resources(self, request: LlmRequest):
        """Clear tree validity for the freed request slot."""
        if request.py_seq_slot is not None:
            self.spec_tree_manager.slot_storage.mark_invalid(
                request.py_seq_slot)

    def add_dummy_requests(self, request_ids: List[int]):
        """Handle CUDA graph dummy request registration.

        Dummies use _dummy_slot_id on the spec_tree_manager, so no
        per-request slot allocation is needed.
        """

    def get_max_resource_count(self) -> int:
        return self.max_num_requests

    def get_needed_resource_to_completion(self, request: LlmRequest):
        return 0


def _get_eagle3_default_capture_layers(num_layers: int):
    return (1, num_layers // 2 - 1, num_layers - 4)


@dataclass
class Eagle3OneModelSpecMetadata(SpecMetadata):
    supports_steady_prepare: ClassVar[bool] = True
    # The hidden states
    hidden_states: Optional[torch.Tensor] = None
    # The layers to be captured
    layers_to_capture: Optional[Set[int]] = None
    # The hidden size of the hidden states
    hidden_size: int = 0
    # The max number of tokens
    max_num_tokens: int = 0
    # The dtype of the hidden states
    dtype: torch.dtype = torch.bfloat16
    # The index of the batch inputs
    batch_indices_cuda: Optional[torch.Tensor] = None
    # Optional resource manager (used to access SA manager and relaxed-acceptance
    # delta pool for Eagle3+SA / Eagle3+relaxed-thinking / MTP Eagle modes)
    spec_resource_manager: Optional[Eagle3ResourceManager] = None
    # Dynamic tree flags
    use_dynamic_tree: bool = False
    # Slot IDs for each request; populated in prepare() when spec_resource_manager
    # is present (required for relaxed acceptance, mirrors MTPSpecMetadata.slot_ids).
    slot_ids: Optional[torch.Tensor] = None
    # One-model speculative decoding uses the first draft forward token counts
    # for the first loop iteration and per-sequence token counts for
    # subsequent iterations.
    subseq_all_rank_num_tokens: Optional[List[int]] = None
    # Real (unpadded) scheduled token count for the target forward. Captured in
    # prepare() before self.num_tokens is decremented to the attention-DP subseq
    # shape; maybe_capture_hidden_states must bound by this, not self.num_tokens.
    num_capture_tokens: int = 0
    # Per-generation tree links for Mamba verify in dynamic-tree one-model paths.
    retrieve_next_token: Optional[torch.Tensor] = None
    retrieve_next_sibling: Optional[torch.Tensor] = None
    retrieve_parent_token: Optional[torch.Tensor] = None
    # prepare()'s uploads into batch_indices_cuda / slot_ids, skipped when the
    # buffer already holds the values (every writer of a batch-index buffer
    # writes arange(n)).
    _batch_indices_upload: Optional[DeviceCopyBuffer] = field(default=None,
                                                              init=False,
                                                              repr=False)
    _slot_ids_upload: Optional[DeviceCopyBuffer] = field(default=None,
                                                         init=False,
                                                         repr=False)

    def __post_init__(self):
        # Every worker on this metadata drafts off the shift-by-1 context input
        # ids (draft_prompt_lookahead == 1), so the chunk tail needs a prompt token.
        self.allocate_context_prompt_lookahead()
        if self.layers_to_capture is None:
            if self.spec_dec_mode.is_mtp_eagle_one_model():
                # MTP Eagle one-model feeds the target model's hidden_states
                # directly to the MTP layer (see Eagle3OneModelWorker
                # prepare_1st_drafter_inputs / _run_draft_forward, both gated
                # on self.is_mtp_eagle). It never reads spec_metadata.hidden_states,
                # so leave layers_to_capture empty: this makes is_layer_capture()
                # return False everywhere and avoids the post-MLP/MoE fusion
                # disable side effect in modeling_deepseekv3 / glm / etc.
                self.layers_to_capture = ()
            elif self.num_layers == 1:
                self.layers_to_capture = (self.num_layers - 1, )
            else:
                if self.num_layers <= 5:
                    raise ValueError(
                        "Not enough hidden layers for default EAGLE3 capture")

                self.layers_to_capture = (1, self.num_layers // 2 - 1,
                                          self.num_layers - 4)
        else:
            self.layers_to_capture = sorted(list(self.layers_to_capture))
        self.num_capture_layers = len(self.layers_to_capture)
        if self.num_capture_layers == 0:
            # No layers to capture (MTP Eagle one-model). Skip buffer
            # allocation entirely; nothing reads self.hidden_states on this
            # path.
            self.hidden_states = None
        elif (self.spec_resource_manager is not None
              and self.spec_resource_manager.hidden_states is not None):
            self.hidden_states = self.spec_resource_manager.hidden_states
            expected_cols = self.hidden_size * len(self.layers_to_capture)
            assert self.hidden_states.shape[1] == expected_cols, (
                f"hidden_states shape mismatch: "
                f"{type(self.spec_resource_manager).__name__} has "
                f"{self.hidden_states.shape}, but metadata expects "
                f"(:, {expected_cols}) from hidden_size={self.hidden_size} "
                f"x capture_layers={list(self.layers_to_capture)}")
        else:
            self.hidden_states = torch.empty(
                (self.max_num_tokens,
                 self.hidden_size * len(self.layers_to_capture)),
                dtype=self.dtype,
                device='cuda')
        batch_indices_cuda = getattr(self.spec_resource_manager,
                                     "batch_indices_cuda", None)
        if batch_indices_cuda is not None:
            self.batch_indices_cuda = batch_indices_cuda
            assert self.batch_indices_cuda.shape[0] >= self.max_num_requests, (
                f"batch_indices_cuda shape mismatch: "
                f"{type(self.spec_resource_manager).__name__} has "
                f"{self.batch_indices_cuda.shape}, but metadata expects "
                f"at least ({self.max_num_requests},)")
        else:
            self.batch_indices_cuda = torch.empty(
                [self.max_num_requests],
                dtype=torch.int,
                device='cuda',
            )
        # Pre-allocate slot_ids; filled in prepare() when spec_resource_manager
        # is present.  Mirrors MTPSpecMetadata.slot_ids allocation pattern.
        self.slot_ids = torch.empty(
            [self.max_num_requests],
            dtype=torch.long,
            device='cuda',
        )
        self._batch_indices_upload = DeviceCopyBuffer(
            self.batch_indices_cuda,
            site=Eagle3CopySite.BATCH_INDICES,
            pin_memory=prefer_pinned())
        self._slot_ids_upload = DeviceCopyBuffer(self.slot_ids,
                                                 site=Eagle3CopySite.SLOT_IDS,
                                                 pin_memory=prefer_pinned())

        # Set tree flags based on config
        self.is_spec_dec_tree = self.use_dynamic_tree
        self.is_spec_dec_dynamic_tree = self.use_dynamic_tree

    def is_layer_capture(self, layer_id: int):
        return layer_id in self.layers_to_capture

    def dp_num_tokens(self) -> int:
        # The two modes use a different convention:
        #   - MTP Eagle: keep the 1st-iter shape (matches input_ids).
        #   - Eagle3: subtract to the subseq shape.
        if self.spec_dec_mode.is_mtp_eagle_one_model():
            return self.num_tokens
        per_seq = (self.max_total_draft_tokens
                   if self.is_spec_dec_tree else self.max_draft_len)
        return self.num_tokens - self.num_generations * per_seq

    def prepare(self):
        super().prepare()
        assert self.request_ids is not None
        # update batch indices
        num_seqs = len(self.request_ids)
        self._batch_indices_upload.update(
            torch.arange(num_seqs, dtype=torch.int))
        # Snapshot the real (unpadded) scheduled token count before the decrement
        # below. maybe_capture_hidden_states runs during the target forward and
        # must bound the capture by this count; self.num_tokens is about to be
        # rewritten to the attention-DP subseq shape and would otherwise drop the
        # draft-verification positions from the captured hidden states.
        self.num_capture_tokens = self.num_tokens
        self.num_tokens = self.dp_num_tokens()

        if getattr(self.spec_resource_manager, "slot_manager",
                   None) is not None:
            # Populate slot_ids for all requests in this batch.  Used by relaxed
            # acceptance (relaxed_delta_pool indexing), mirroring the pattern
            # in MTPSpecMetadata.prepare().
            eagle_slot_ids = [
                self.spec_resource_manager.slot_manager.get_slot(rid)
                for rid in self.request_ids
            ]
            self._slot_ids_upload.update(
                torch.tensor(eagle_slot_ids, dtype=torch.int))

        sa_manager = getattr(self.spec_resource_manager, 'sa_manager', None)
        if sa_manager is not None:
            gen_request_ids = self.request_ids[num_seqs - self.num_generations:]
            if gen_request_ids:
                sa_manager.prepare(gen_request_ids, self.runtime_draft_len)

        self.retrieve_next_token = None
        self.retrieve_next_sibling = None
        self.retrieve_parent_token = None
        spec_tree_manager = getattr(self.spec_resource_manager,
                                    'spec_tree_manager', None)
        if self.use_dynamic_tree and spec_tree_manager is not None:
            num_gens = self.num_generations
            if num_gens > 0:
                num_contexts = num_seqs - num_gens
                slot_storage = spec_tree_manager.slot_storage
                gen_slot_ids = slot_storage.all_ids_buf[
                    num_contexts:num_contexts + num_gens]
                next_token, next_sibling = slot_storage.next_links_from_slots(
                    gen_slot_ids, num_gens)
                self.retrieve_next_token = next_token
                self.retrieve_next_sibling = next_sibling

    def maybe_capture_hidden_states(
            self,
            layer_id: int,
            hidden_states: torch.Tensor,
            residual: Optional[torch.Tensor] = None) -> None:

        for i, captured_layer_id in enumerate(self.layers_to_capture):
            if captured_layer_id == layer_id:
                assert self.hidden_states is not None
                # CUDA graph padding can make hidden_states larger than the
                # scheduled token count. Capture only real tokens; otherwise
                # EAGLE one-model can overrun the preallocated capture buffer.
                # Use num_capture_tokens (the real scheduled token count), not
                # self.num_tokens which prepare() decremented to the
                # attention-DP subseq shape.
                num_tokens = self.num_capture_tokens
                if num_tokens > self.hidden_states.shape[0]:
                    raise RuntimeError(
                        "EAGLE3 hidden-state capture token count exceeds "
                        f"buffer capacity: num_tokens={num_tokens}, "
                        f"capacity={self.hidden_states.shape[0]}")
                if num_tokens > hidden_states.shape[0]:
                    raise RuntimeError(
                        "EAGLE3 hidden-state capture token count exceeds "
                        f"available hidden states: num_tokens={num_tokens}, "
                        f"hidden_states={hidden_states.shape[0]}")
                to_save = hidden_states[:num_tokens]
                if residual is not None:
                    # residual shares its leading (token) dim with hidden_states
                    # (both come from the same decoder layer), so the bound
                    # check above already guarantees num_tokens <=
                    # residual.shape[0]; no separate check is needed.
                    to_save = to_save + residual[:num_tokens]
                inplace_slice_copy(self.hidden_states, to_save,
                                   i * self.hidden_size,
                                   (i + 1) * self.hidden_size)
                break


class Eagle3OneModelWorker(SpecWorkerBase):
    """Unified one-model worker for Eagle3 and MTP Eagle speculative decoding.

    The operating mode is determined by ``spec_config.spec_dec_mode``:
      - EAGLE3_ONE_MODEL: multi-layer hidden states from Eagle3, apply_eagle3_fc
        projection, independent EAGLE draft model network.
      - MTP_EAGLE_ONE_MODEL: single last-layer hidden states, MTP layer called
        repeatedly, supports TP-aware sampling and Mamba hybrid cache.

    Where the two modes differ, ``self.is_mtp_eagle`` is used to branch.
    For dynamic tree Eagle3, use ``Eagle3OneModelDynamicTreeWorker`` from
    ``eagle3_dynamic_tree.py``.
    """

    verifies_on_target_shard = True
    # Declared by the MTP draft model (set_draft_model): pass 0 takes the kept
    # rows; the recurrent-state promotion runs beside the draft loop.
    _draft_takes_kept_rows: bool = False
    _promotion_stream: Optional[torch.cuda.Stream] = None
    _promotion_done: Optional[torch.cuda.Event] = None

    def __init__(self,
                 spec_config: "EagleDecodingConfig | MTPDecodingConfig",
                 mapping: Optional[Mapping] = None,
                 model_config: Optional[ModelConfig] = None,
                 use_separate_draft_kv_cache: bool = False,
                 key_exchange=None,
                 spec_decode_fast_paths: bool = False):
        super().__init__(use_separate_draft_kv_cache, key_exchange)
        self.spec_config = spec_config
        # The model takes the one-engine speculative fast paths
        # (SpecDecOneEngineForCausalLM.spec_decode_fast_paths).
        self.spec_decode_fast_paths = spec_decode_fast_paths
        self.mapping = mapping
        # model_config is required for MTP Eagle TP / ADP / Mamba support; the
        # Eagle3 path can leave it as None.
        self.model_config = model_config
        self.fused_sample_accept = (model_config is not None
                                    and model_config.extra_attrs.get(
                                        "spec_fused_sample_accept", False)
                                    and key_exchange is not None
                                    and key_exchange.fast_gumbel)

        # Mode flag: True = MTP Eagle one-model, False = Eagle3 one-model.
        self.is_mtp_eagle = spec_config.spec_dec_mode.is_mtp_eagle_one_model()

        # SA enhancer (common to both modes)
        self.sa_enhancer: Optional[SADraftEnhancer] = None
        sa_config = getattr(spec_config, 'sa_config', None)
        if sa_config is not None:
            self.sa_enhancer = SADraftEnhancer(sa_config.threshold)
        self.use_dynamic_tree = getattr(spec_config, 'use_dynamic_tree', False)
        self._uses_external_shared_target_kv = (
            spec_config._use_shared_kv_cache)
        self.spec_tree_manager = None

        # Workers under modeling_v2 that derive from this class cache their own
        # manager class check here.
        self._is_mamba_hybrid_cache = None

        # Worker-side saved spec-dec params; initialized so that a failure
        # inside _prepare_attn_metadata_for_spec_dec (e.g. an OOM in the
        # clone calls) cannot turn the cleanup restore into AttributeError.
        self._saved_packed_mask = None
        self._saved_position_offsets = None
        self._saved_spec_decoding_query_len = None
        self._saved_generation_lengths = None
        # Set by set_draft_model: the MTP layer applies the draft loop's
        # deferred kv_lens increment itself.
        self._draft_folds_kv_lens_increment = False
        # Whether the draft layer runs its post-attention part on step 0 only
        # on the rows the loop reads (see draft_layer_picks_rows).
        self._step0_row_pick = DraftRowPick("Draft step 0 layer")
        # MXFP8 copy of the LM head for greedy draft tokens (MTP Eagle), set
        # by the model once its weights are loaded.
        self.draft_head = None
        self._samples_sharded_temperature = (
            key_exchange is not None
            and supports_sharded_target_sampling(spec_config, mapping))
        if self._samples_sharded_temperature:
            # The target LM head is sharded over this mapping's TP group.
            self._target_head_mapping = mapping

    def set_draft_model(self, draft_model) -> None:
        super().set_draft_model(draft_model)
        # Import here to avoid a circular import.
        from ..models.modeling_speculative import MTPForCausalLM
        self._draft_folds_kv_lens_increment = (
            self.is_mtp_eagle and isinstance(draft_model, MTPForCausalLM)
            and draft_model.folds_kv_lens_increment)
        self._draft_takes_kept_rows = (self.is_mtp_eagle and isinstance(
            draft_model, MTPForCausalLM) and draft_model.takes_kept_rows)
        if (self.is_mtp_eagle and isinstance(draft_model, MTPForCausalLM)
                and draft_model.promotes_target_state_beside
                and not self._uses_external_shared_target_kv):
            self._promotion_stream = torch.cuda.Stream()
            self._promotion_done = torch.cuda.Event()

    def _step0_pick_rows(
        self,
        draft_model: nn.Module,
        inputs: dict,
        spec_metadata: Eagle3OneModelSpecMetadata,
        attn_metadata: AttentionMetadata,
        step0_seq_lens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_contexts: int,
        num_gens: int,
        use_epilogue: bool,
    ) -> Optional[torch.Tensor]:
        """Return the original row indices for a compact step-0 output."""
        if self.is_mtp_eagle:
            mtp_layers = getattr(draft_model, "mtp_layers", None)
            layer = mtp_layers[0] if mtp_layers else None
        else:
            layer = getattr(draft_model, "model", None)
        context_only = getattr(layer, "pick_rows_context_only", False)
        if context_only:
            # These layers use a separate generation-only path. The compact
            # epilogue reads the same original indices as the eager loop.
            if not num_contexts or not self._can_pick_context_rows(
                    inputs["hidden_states"], spec_metadata, num_contexts,
                    attn_metadata.num_ctx_tokens):
                return None
        decline = ("spec-decode fast paths"
                   if use_epilogue and not context_only else None)
        if not self._step0_row_pick.resolve([layer], self.mapping, decline):
            return None
        if context_only:
            return kept_row_ids(step0_seq_lens,
                                spec_metadata.batch_indices_cuda,
                                num_accepted_tokens, num_contexts, num_gens,
                                spec_metadata.runtime_draft_len,
                                attn_metadata.num_ctx_tokens)
        # set_spec_metadata_all_rank_num_tokens sets both.
        assert (spec_metadata.all_rank_num_tokens is None
                or spec_metadata.subseq_all_rank_num_tokens is not None)
        return self._step0_gather_ids(step0_seq_lens, num_accepted_tokens,
                                      spec_metadata, num_contexts, num_gens,
                                      spec_metadata.runtime_draft_len,
                                      attn_metadata.num_ctx_tokens)

    @property
    def max_draft_len(self) -> int:
        return self.spec_config.max_draft_len

    def _verifies_target_by_argmax(self) -> bool:
        # Relaxed acceptance reads the target's top-k distribution.
        return not getattr(self.spec_config,
                           "use_relaxed_acceptance_for_thinking", False)

    def _draft_head_shards(self, draft_model,
                           advanced_draft_sampling: bool) -> bool:
        """Whether an Eagle3 draft step projects only this rank's vocab shard
        of its draft LM head: greedy draft tokens (no advanced draft
        sampling, no guided decoding, which masks the full draft vocab) from
        a plain logits processor over a vocab-sharded head. Host-side and
        identical on every TP rank."""
        return (self._vocab_parallel_argmax and not advanced_draft_sampling
                and self.guided_decoder is None
                and type(draft_model.logits_processor) is LogitsProcessor
                and is_vocab_sharded_lm_head(draft_model.lm_head))

    def _fused_draft_lm_head(self, draft_model):
        # MTP Eagle projects with its MTP layer's shared head; only a plain
        # one makes the draft logits the LM head's shard of the layer output.
        # Eagle3 projects with its own (possibly reduced-vocab) head.
        if self.is_mtp_eagle:
            mtp_layers = getattr(draft_model, "mtp_layers", None)
            if not mtp_layers or not is_plain_mtp_shared_head(
                    mtp_layers[0].shared_head):
                return None
        elif type(getattr(draft_model, "logits_processor",
                          None)) is not LogitsProcessor:
            return None
        return getattr(draft_model, "lm_head", None)

    def _prepare_attn_metadata_for_spec_dec(self, attn_metadata):
        attn_metadata.prepare_for_spec_dec("_seq_lens", "_seq_lens_cuda")
        batch_size = attn_metadata.num_seqs

        # Save spec-dec params that the drafting loop will overwrite.
        # Without this, CUDA graph warmup's second iteration would run
        # the target model attention with stale draft-layer masks
        # instead of the correct target-tree masks.
        if attn_metadata.spec_decoding_packed_mask is not None:
            self._saved_packed_mask = attn_metadata.spec_decoding_packed_mask[:
                                                                              batch_size].clone(
                                                                              )
        else:
            self._saved_packed_mask = None
        if attn_metadata.spec_decoding_position_offsets is not None:
            self._saved_position_offsets = attn_metadata.spec_decoding_position_offsets.clone(
            )
            self._saved_spec_decoding_query_len = (
                attn_metadata.spec_decoding_query_len)
        else:
            self._saved_position_offsets = None
            self._saved_spec_decoding_query_len = None
        if attn_metadata.spec_decoding_generation_lengths is not None:
            self._saved_generation_lengths = attn_metadata.spec_decoding_generation_lengths[:batch_size].clone(
            )
        else:
            self._saved_generation_lengths = None

    def _restore_attn_metadata_from_spec_dec(self, attn_metadata):
        super()._restore_attn_metadata_from_spec_dec(attn_metadata)
        if self._saved_packed_mask is not None:
            batch_size = self._saved_packed_mask.shape[0]
            attn_metadata.spec_decoding_packed_mask[:batch_size].copy_(
                self._saved_packed_mask)
            self._saved_packed_mask = None
        if self._saved_position_offsets is not None:
            attn_metadata.spec_decoding_position_offsets.copy_(
                self._saved_position_offsets)
            attn_metadata.spec_decoding_query_len = (
                self._saved_spec_decoding_query_len)
            self._saved_position_offsets = None
            self._saved_spec_decoding_query_len = None
        if self._saved_generation_lengths is not None:
            batch_size = self._saved_generation_lengths.shape[0]
            attn_metadata.spec_decoding_generation_lengths[:batch_size].copy_(
                self._saved_generation_lengths)
            self._saved_generation_lengths = None

    # Skip torch.compile for now since current Torch is not compatible with Triton 3.4
    # @torch.compile(options={"max-autotune": True})

    def _forward_impl(self,
                      input_ids,
                      position_ids,
                      hidden_states,
                      logits,
                      attn_metadata,
                      spec_metadata,
                      draft_model,
                      resource_manager=None):

        # The metadata outlives the pass, so this pass's step-0
        # prompt-embedding rows come off it before any return. SpecMetadata
        # defaults them to None; duck-typed metadata may not define them.
        prompt_embeds_rows = getattr(spec_metadata, "prompt_embeds_draft_rows",
                                     None)
        if prompt_embeds_rows is not None:
            spec_metadata.prompt_embeds_draft_rows = None

        runtime_draft_len = spec_metadata.runtime_draft_len
        if runtime_draft_len == 0:
            return self._forward_without_drafting(input_ids, position_ids,
                                                  hidden_states, logits,
                                                  attn_metadata, spec_metadata,
                                                  draft_model, resource_manager)

        batch_size = attn_metadata.num_seqs
        num_contexts = attn_metadata.num_contexts
        num_gens = batch_size - num_contexts

        raw_logits = logits

        self._execute_guided_decoder_if_present(logits)

        # Sample and accept tokens. ``input_ids`` is required by the relaxed-
        # acceptance path (scans for thinking-phase tokens); ignored otherwise.
        accepted_tokens, num_accepted_tokens = self.sample_and_accept_draft_tokens(
            input_ids, logits, attn_metadata, spec_metadata)

        # The accepted token count decides which recurrent states written by
        # the verification are valid; the cache keeps those.
        acceptance = SpeculativeAcceptance(
            attn_metadata=attn_metadata,
            num_accepted_tokens=num_accepted_tokens,
            num_contexts=num_contexts,
            num_gens=num_gens)
        # Beside the draft loop (multi-stream steps), which reads no target
        # recurrent state; its inputs are not written before the join.
        beside = (num_gens > 0 and self._promotion_stream is not None
                  and do_multi_stream())
        if beside:
            self._promotion_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self._promotion_stream):
                self._commit_accepted_base_state(acceptance)
                self._promotion_done.record()
        else:
            self._commit_accepted_base_state(acceptance)

        try:
            sa_manager = getattr(spec_metadata.spec_resource_manager,
                                 'sa_manager', None)
            if self.sa_enhancer is not None and sa_manager is not None:
                self.sa_enhancer.extend_and_prepare(
                    sa_manager=sa_manager,
                    request_ids=spec_metadata.request_ids,
                    accepted_tokens=accepted_tokens,
                    num_accepted_tokens=num_accepted_tokens,
                    num_gens=num_gens,
                    num_contexts=num_contexts,
                    max_draft_len=runtime_draft_len,
                )

            if self._uses_external_shared_target_kv:
                next_new_tokens = None
                next_draft_tokens = (
                    self._forward_external_shared_target_kv_draft_loop(
                        position_ids=position_ids,
                        hidden_states=hidden_states,
                        attn_metadata=attn_metadata,
                        spec_metadata=spec_metadata,
                        draft_model=draft_model,
                        accepted_tokens=accepted_tokens,
                        num_accepted_tokens=num_accepted_tokens,
                        num_contexts=num_contexts,
                        batch_size=batch_size,
                    ))
            else:
                # The step-0 sequence lengths, before the draft loop rewrites them.
                pre_draft_seq_lens = attn_metadata._seq_lens_cuda
                # Metadata v2 gives the draft loop its own metadata.
                uses_metadata_v2 = isinstance(attn_metadata, TrtllmCoreMetadata)
                # Save the target metadata for restoration after the draft loop.
                if not uses_metadata_v2:
                    self._prepare_attn_metadata_for_spec_dec(attn_metadata)

                # Prepare inputs for the 1st draft model forward
                position_ids = position_ids.squeeze(0)
                inputs = self.prepare_1st_drafter_inputs(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    hidden_states=hidden_states,
                    accepted_tokens=accepted_tokens,
                    attn_metadata=attn_metadata,
                    spec_metadata=spec_metadata,
                    draft_model=draft_model)
                # Only a drafter with takes_prompt_embeds_rows gets any; the
                # draft loop drops them after step 0.
                if prompt_embeds_rows is not None:
                    inputs["prompt_embeds_rows"] = prompt_embeds_rows

                # Predict draft tokens. ``original_all_rank_num_tokens`` is saved here
                # so the post-loop restore (below) can put attn_metadata back into a
                # state the target model expects.
                original_all_rank_num_tokens = attn_metadata.all_rank_num_tokens

                # Get the draft KV cache manager if using separate layouts
                draft_kv_cache_manager = self.get_draft_kv_cache_manager(
                    resource_manager)

                next_draft_tokens, next_new_tokens = self._forward_draft_loop(
                    inputs, attn_metadata, spec_metadata, draft_model,
                    draft_kv_cache_manager, num_contexts, num_gens, batch_size,
                    num_accepted_tokens, original_all_rank_num_tokens,
                    resource_manager, accepted_tokens, pre_draft_seq_lens)
                # restore attn_metadata to support cuda graph
                if not uses_metadata_v2:
                    self._restore_attn_metadata_from_spec_dec(attn_metadata)
                # restore all_rank_num_tokens for attention DP
                if original_all_rank_num_tokens is not None:
                    attn_metadata.all_rank_num_tokens = original_all_rank_num_tokens
        finally:
            if beside:
                torch.cuda.current_stream().wait_event(self._promotion_done)

        # prepare next new tokens to support overlap scheduler; the draft loop
        # may have built them already as a view of its token buffer.
        if next_new_tokens is None:
            next_new_tokens = self._prepare_next_new_tokens(
                accepted_tokens, next_draft_tokens,
                spec_metadata.batch_indices_cuda, batch_size,
                num_accepted_tokens)

        if not isinstance(attn_metadata, TrtllmCoreMetadata):
            attn_metadata.use_spec_decoding = True

        # The state kept beside the declared one is committed only once draft
        # preparation has succeeded; a step that fails above leaves it staged.
        self._commit_accepted_auxiliary_state(acceptance)

        return {
            'logits': raw_logits,
            'new_tokens': accepted_tokens,
            'new_tokens_lens': num_accepted_tokens,
            'next_draft_tokens': next_draft_tokens,
            'next_new_tokens': next_new_tokens,
        }

    def _forward_without_drafting(self, input_ids, position_ids, hidden_states,
                                  logits, attn_metadata, spec_metadata,
                                  draft_model, resource_manager):
        """Run a step that the draft length schedule leaves without drafts.

        The target still commits its tokens, so the drafter's attention runs on
        them. Its KV cache then has no gap when a later step drafts again, or
        when a later request reuses these blocks.
        """
        outputs = self.skip_drafting(input_ids, position_ids, hidden_states,
                                     logits, attn_metadata, spec_metadata,
                                     draft_model)
        drafter = getattr(draft_model, "model", None)
        # Without a schedule only the acceptance rate gate gives a draft length
        # of zero. The gate is permanent, so nothing reads the drafter KV again.
        # The drafter inputs of a dynamic tree need a full tree path per request.
        if (not getattr(drafter, "supports_kv_only", False)
                or self.spec_config.draft_len_schedule is None
                or self.use_dynamic_tree):
            return outputs

        inputs = self.prepare_1st_drafter_inputs(
            input_ids=input_ids,
            position_ids=position_ids.squeeze(0),
            hidden_states=hidden_states,
            accepted_tokens=outputs["new_tokens"],
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=draft_model)
        if isinstance(attn_metadata, TrtllmCoreMetadata):
            draft_scope = _draft_loop_metadata(
                attn_metadata.get_metadata(DraftMetadata),
                outputs["new_tokens_lens"])
        else:
            draft_scope = self.draft_kv_cache_context(
                attn_metadata,
                self.get_draft_kv_cache_manager(resource_manager),
                enable_draft_locality_domain_forkjoin=True)
        with draft_scope as draft_attn_metadata:
            inputs.update(attn_metadata=draft_attn_metadata, kv_only=True)
            self._run_draft_forward(draft_model, inputs, spec_metadata, 0)
        return outputs

    def _forward_external_shared_target_kv_draft_loop(
        self,
        *,
        position_ids,
        hidden_states,
        attn_metadata,
        spec_metadata,
        draft_model,
        accepted_tokens,
        num_accepted_tokens,
        num_contexts,
        batch_size,
    ):
        """Draft with an external Q-only assistant over accepted target KV."""
        if not isinstance(attn_metadata, FlashInferAttentionMetadata):
            raise TypeError(
                "External shared-target-KV MTP requires FlashInfer attention "
                "metadata.")

        (
            draft_input_ids,
            recurrent_hidden_states,
            draft_position_ids,
        ) = self._prepare_shared_kv_draft_inputs(
            accepted_tokens=accepted_tokens,
            num_accepted_tokens=num_accepted_tokens,
            hidden_states=hidden_states,
            position_ids=position_ids,
            sequence_lengths=attn_metadata.seq_lens_cuda[:batch_size],
            num_contexts=num_contexts,
            batch_indices=spec_metadata.batch_indices_cuda[:batch_size],
            prompt_lookahead_tokens=(
                spec_metadata.context_prompt_lookahead_tokens),
        )

        draft_metadata = attn_metadata.get_draft_metadata()
        draft_metadata.update_shared_kv_draft_lengths(attn_metadata,
                                                      num_accepted_tokens,
                                                      num_contexts)
        draft_metadata.use_spec_decoding = False
        draft_metadata.padded_num_tokens = None
        draft_metadata.all_rank_num_tokens = (
            spec_metadata.subseq_all_rank_num_tokens)

        next_draft_tokens = []
        for draft_step in range(spec_metadata.runtime_draft_len):
            if self.guided_decoder is not None:
                self.guided_decoder.add_draft_batch(
                    draft_input_ids,
                    num_accepted_tokens,
                    draft_step=draft_step,
                )

            draft_logits, recurrent_hidden_states = (
                draft_model.forward_draft_step(
                    input_ids=draft_input_ids,
                    position_ids=draft_position_ids,
                    recurrent_hidden_states=recurrent_hidden_states,
                    attn_metadata=draft_metadata,
                    spec_metadata=spec_metadata,
                ))
            if self.guided_decoder is not None:
                self.guided_decoder.execute_draft_batch(
                    draft_logits,
                    draft_step=draft_step,
                )
            draft_input_ids = self.sample_draft_tokens(
                draft_logits,
                spec_metadata,
                batch_size,
                draft_step=draft_step,
            )
            next_draft_tokens.append(draft_input_ids)

        next_draft_tokens = torch.stack(next_draft_tokens, dim=1)
        if self.sa_enhancer is not None:
            gen_draft_tokens = next_draft_tokens[num_contexts:]
            gen_draft_tokens = self.sa_enhancer.maybe_override_all_draft_tokens(
                gen_draft_tokens)
            next_draft_tokens[num_contexts:] = gen_draft_tokens
        return next_draft_tokens

    def _forward_draft_loop(self, inputs, attn_metadata, spec_metadata,
                            draft_model, draft_kv_cache_manager, num_contexts,
                            num_gens, batch_size, num_accepted_tokens,
                            original_all_rank_num_tokens, resource_manager,
                            accepted_tokens, pre_draft_seq_lens):
        """Dispatch to the appropriate draft loop. Subclasses can override.

        Returns ``(next_draft_tokens, next_new_tokens)``; ``next_new_tokens``
        is None unless the loop built it.
        """
        return self._forward_linear_draft_loop(
            inputs, attn_metadata, spec_metadata, draft_model,
            draft_kv_cache_manager, num_contexts, batch_size,
            num_accepted_tokens, original_all_rank_num_tokens, accepted_tokens,
            pre_draft_seq_lens)

    @staticmethod
    def _draft_kept_rows(spec_metadata: SpecMetadata,
                         step0_seq_lens: torch.Tensor,
                         num_accepted_tokens: torch.Tensor, num_contexts: int,
                         num_gens: int, runtime_draft_len: int,
                         num_ctx_tokens: int,
                         use_epilogue: bool) -> Optional[DraftKeptRows]:
        """Pass 0's kept rows when the step is generation-only on every rank.

        Pass 0 then computes past attention only the rows the draft loop keeps
        (under attention DP, its MoE on every rank's kept-row count); with TP
        attention and the step-0 epilogue they come back compact.
        """
        kept_counts = spec_metadata.all_rank_num_seqs
        if not generation_only_on_every_rank(num_contexts, kept_counts,
                                             spec_metadata.all_rank_num_gens):
            return None
        return DraftKeptRows(kept_row_ids(step0_seq_lens,
                                          spec_metadata.batch_indices_cuda,
                                          num_accepted_tokens, num_contexts,
                                          num_gens, runtime_draft_len,
                                          num_ctx_tokens),
                             kept_counts,
                             compact=kept_counts is None and use_epilogue
                             and not spec_metadata.is_layer_capture(0))

    def _can_pick_context_rows(self, hidden: torch.Tensor,
                               spec_metadata: SpecMetadata, num_contexts: int,
                               num_ctx_tokens: int) -> bool:
        """Check that no other consumer needs the full step-0 output."""
        if self.guided_decoder is not None:
            reason = "guided decoding"
        elif self.sa_enhancer is not None:
            reason = "suffix automaton"
        elif spec_metadata.is_layer_capture(0):
            reason = "hidden-state capture"
        elif torch.compiler.is_compiling():
            reason = "draft loop compilation"
        elif torch.cuda.is_current_stream_capturing():
            reason = "draft loop CUDA graph capture"
        elif (not isinstance(hidden, torch.Tensor) or not hidden.is_cuda
              or hidden.dtype != torch.bfloat16 or hidden.ndim != 2):
            reason = "expected a 2D BF16 CUDA tensor"
        elif not num_contexts < num_ctx_tokens <= hidden.shape[0]:
            reason = "no extra prompt rows or inconsistent token count"
        else:
            return True

        logger.debug_once(f"MTP context pass 0 skips row selection: {reason}",
                          key=f"mtp_context_decline:{reason}")
        return False

    def _forward_linear_draft_loop(self,
                                   inputs,
                                   attn_metadata,
                                   spec_metadata,
                                   draft_model,
                                   draft_kv_cache_manager,
                                   num_contexts,
                                   batch_size,
                                   num_accepted_tokens,
                                   original_all_rank_num_tokens,
                                   accepted_tokens=None,
                                   pre_draft_seq_lens=None):
        """Linear draft loop, unified for Eagle3 and MTP Eagle."""
        from ..attention.backends.sparse.dsa import is_dsa_cache_manager

        runtime_draft_len = spec_metadata.runtime_draft_len
        num_gens = batch_size - num_contexts
        next_draft_tokens = []
        # MTP Eagle: step 0's gather ids, hidden rows, later positions and
        # step-0 -> 1 metadata update in one launch (the step-0 epilogue). It
        # reads the pre-loop sequence lengths, since it writes the live ones.
        # V1 updates the target metadata in place. V2 uses separate draft metadata.
        draft_hooks = (attn_metadata.get_metadata(DraftMetadata) if isinstance(
            attn_metadata, TrtllmCoreMetadata) else None)
        use_epilogue = (pre_draft_seq_lens is not None and self.is_mtp_eagle
                        and self.spec_decode_fast_paths
                        and self.guided_decoder is None and draft_hooks is None
                        and hasattr(attn_metadata, "kv_lens_cuda"))
        step0 = None
        # [k + 1, b] int32 token buffer of an epilogue step: row 0 = each
        # request's last accepted token (written by the epilogue), row 1 + i =
        # draft pass i's tokens; next_new_tokens / next_draft_tokens are its
        # views.
        token_buffer = None
        if (use_epilogue and accepted_tokens is not None
                and accepted_tokens.dim() == 2
                and accepted_tokens.stride(-1) == 1
                and accepted_tokens.shape[1] >= runtime_draft_len + 1):
            token_buffer = torch.empty((runtime_draft_len + 1, batch_size),
                                       dtype=torch.int32,
                                       device=accepted_tokens.device)
        # The step-0 sequence lengths of the target metadata (read before the
        # draft KV-cache context may hand out a separate draft view).
        step0_seq_lens = attn_metadata.seq_lens_cuda
        position_ids = inputs["position_ids"]

        # Sparse backends that can reuse one indexer selection across the draft
        # loop expose this setter; each indexer still decides whether its own
        # config turns the reuse on.
        uses_mtp_index_share = self.is_mtp_eagle and isinstance(
            attn_metadata, MTPIndexShareMetadata)
        with contextlib.ExitStack() as draft_scope:
            if uses_mtp_index_share:
                attn_metadata.set_in_mtp_draft_loop(True)
                # Accepted counts let the indexer stash each gen's last-accepted row.
                attn_metadata.set_mtp_num_accepted(num_accepted_tokens)
                # The metadata outlives this call, so clear the state even when a
                # draft step raises: a stale draft-loop flag would make the next
                # target forward reuse these selections. The loop writes
                # set_skip_topk on the metadata yielded below, which is this same
                # object: draft_kv_cache_context swaps buffers in place for every
                # TrtllmAttentionMetadata, and sparse metadata all derive from it.
                draft_scope.callback(_reset_mtp_index_share, attn_metadata)
            if draft_hooks is not None:
                draft_attn_metadata = draft_scope.enter_context(
                    _draft_loop_metadata(draft_hooks, num_accepted_tokens))
            else:
                draft_attn_metadata = draft_scope.enter_context(
                    self.draft_kv_cache_context(
                        attn_metadata,
                        draft_kv_cache_manager,
                        enable_draft_locality_domain_forkjoin=True))
            attn_metadata = draft_attn_metadata
            inputs["attn_metadata"] = draft_attn_metadata
            if (draft_hooks is None and self.is_mtp_eagle
                    and is_dsa_cache_manager(draft_kv_cache_manager)):
                # Overlap scheduling corrects kv_lens_cuda from the runtime
                # accepted-token counts inside the captured graph. The target
                # forward refreshes target slot mappings during that correction;
                # refresh once more after rebinding so the first draft forward
                # writes the separate DSA indexer cache at the same positions.
                attn_metadata.on_update_kv_lens()
            for i in range(runtime_draft_len):
                if uses_mtp_index_share:
                    attn_metadata.set_skip_topk(i > 0)
                # Attention writes every KV row. A layer that takes pick_rows
                # returns one post-attention row per request, in gather order.
                pick_rows = None
                if i == 0:
                    pick_rows = self._step0_pick_rows(
                        draft_model, inputs, spec_metadata, attn_metadata,
                        step0_seq_lens, num_accepted_tokens, num_contexts,
                        num_gens, use_epilogue)
                if pick_rows is not None:
                    inputs["pick_rows"] = pick_rows
                # Keep the generation-only layout and its rank counts.
                kept_rows = None
                if (i == 0 and self._draft_takes_kept_rows and pick_rows is None
                        and self.guided_decoder is None):
                    kept_rows = self._draft_kept_rows(
                        spec_metadata, step0_seq_lens, num_accepted_tokens,
                        num_contexts, num_gens, runtime_draft_len,
                        attn_metadata.num_ctx_tokens, use_epilogue)
                    if kept_rows is not None:
                        inputs["kept_rows"] = kept_rows
                try:
                    hidden_states, hidden_states_to_save = self._run_draft_forward(
                        draft_model, inputs, spec_metadata, i)
                finally:
                    if pick_rows is not None:
                        inputs.pop("pick_rows")
                    inputs.pop("kept_rows", None)
                    inputs.pop("prompt_embeds_rows", None)
                compact_ids = pick_rows
                if kept_rows is not None and kept_rows.compact:
                    compact_ids = kept_rows.ids

                # Compute gather_ids: on the first draft step each generation
                # request may have accepted multiple tokens, so we index into
                # the flattened token sequence to find the last accepted one.
                # From step 1 onwards the loop feeds exactly one token per
                # request, in request order, so every per-request row
                # selection is the prefix slice [0, batch_size); each
                # ``[gather_ids]`` site below takes a slice as readily as an
                # index tensor. A picked step-0 output already holds just
                # those rows, in request order.
                if i == 0 and use_epilogue:
                    step0 = step0_epilogue(pre_draft_seq_lens,
                                           num_accepted_tokens,
                                           hidden_states,
                                           inputs["position_ids"],
                                           attn_metadata._seq_lens_cuda,
                                           attn_metadata.kv_lens_cuda,
                                           num_contexts,
                                           batch_size,
                                           runtime_draft_len,
                                           attn_metadata.num_ctx_tokens,
                                           accepted_tokens=accepted_tokens if
                                           token_buffer is not None else None,
                                           last_out=token_buffer[0] if
                                           token_buffer is not None else None,
                                           hidden_compact=compact_ids
                                           is not None,
                                           kept_ids=compact_ids)
                    if step0 is None:
                        token_buffer = None  # needs the epilogue's row 0
                if pick_rows is not None:
                    logger.info_once(
                        f"Draft step 0 picks {batch_size} of "
                        f"{inputs['input_ids'].shape[0]} rows after attention "
                        f"(use_epilogue={step0 is not None})",
                        key=f"spec_draft_step0_pick_rows:{step0 is not None}")
                if i == 0 and step0 is not None:
                    gather_ids = step0.gather_ids
                elif compact_ids is not None:
                    gather_ids = compact_ids
                elif i == 0:
                    gather_ids = self._step0_gather_ids(
                        step0_seq_lens, num_accepted_tokens, spec_metadata,
                        num_contexts, num_gens, runtime_draft_len,
                        attn_metadata.num_ctx_tokens)
                else:
                    gather_ids = slice(0, batch_size)
                # The output rows of this step's requests, in request order.
                output_rows = (slice(0, batch_size)
                               if pick_rows is not None else gather_ids)
                # MTP Eagle: one row per request, the LM-head input on this
                # step and the draft input on the next.
                if i == 0 and step0 is not None:
                    request_hidden_states = step0.hidden
                elif kept_rows is not None and kept_rows.compact:
                    request_hidden_states = hidden_states
                elif self.is_mtp_eagle:
                    request_hidden_states = hidden_states[output_rows]
                else:
                    request_hidden_states = None

                if self.guided_decoder is not None:
                    new_tokens = inputs["input_ids"][gather_ids]
                    self.guided_decoder.add_draft_batch(new_tokens,
                                                        num_accepted_tokens,
                                                        draft_step=i)

                # Compute logits.
                # MTP Eagle: shared_head of the MTP layer, with optional
                #   ADP+LM-head-TP padding to ``max_num_requests`` so every TP
                #   rank produces logits of the same shape.
                # Eagle3: logits_processor of the EAGLE draft model.
                #
                # The LM-head-TP fast path (group-stacked rows, vocab-sharded
                # weight) is only usable when the consumer is an argmax: the
                # distributed greedy sampler recovers the global argmax from
                # vocab-shard maxima without materializing full distributions.
                # Advanced (rejection) sampling needs each request's full-vocab
                # distribution, so a batch headed for the advanced path
                # bypasses LM-head-TP and computes full-vocab logits locally --
                # under ADP the lm_head weight is replicated (the sliced-shard
                # trick is a runtime optimization), exactly like the target
                # head. With rejection off, non-greedy batches keep the
                # LM-head-TP argmax path unconditionally, where the per-rank
                # greedy flag never enters control flow. This branch is safe
                # to take group-uniformly because is_all_greedy_sample is
                # group-synchronized whenever rejection+ADP+LM-head-TP are
                # combined -- see SpecMetadata.group_all_greedy_sample (anchor
                # for the group-sync semantics).
                advanced_draft_sampling = (
                    spec_metadata.wants_advanced_draft_sampling)
                # enable_lm_head_tp_in_adp implies enable_attention_dp
                # (asserted in Mapping.__init__); no separate ADP check.
                lm_head_tp_in_adp_configured = (
                    self.is_mtp_eagle and self.model_config is not None
                    and self.model_config.mapping.enable_lm_head_tp_in_adp)
                use_lm_head_tp_in_adp = (lm_head_tp_in_adp_configured
                                         and not advanced_draft_sampling)
                # Greedy draft tokens straight from the MXFP8 draft head
                # (streaming GEMV + fused shard argmax + key exchange); no
                # draft logits are materialized.
                draft_head = None
                # Set where this step projects only this rank's vocab shard
                # of the draft head, for the greedy sampler.
                draft_logits_are_shard = None
                fused_draft_head = None
                if (self.is_mtp_eagle and not lm_head_tp_in_adp_configured
                        and not advanced_draft_sampling
                        and self.guided_decoder is None and self._d2t is None
                        and self.draft_head is not None
                        and self.draft_head.supports(
                            request_hidden_states.shape[0])):
                    draft_head = self.draft_head
                elif not lm_head_tp_in_adp_configured:
                    # BF16 LM-head shard GEMV + argmax + key exchange in one
                    # launch; Eagle3 applies d2t after the global argmax.
                    fused_draft_head = self._fused_draft_head_for(
                        request_hidden_states.shape[0]
                        if self.is_mtp_eagle else batch_size, spec_metadata)
                logits = None
                token_count = None
                if draft_head is not None:
                    new_draft_token = draft_head.sample(
                        request_hidden_states,
                        out=token_buffer[i + 1]
                        if token_buffer is not None else None)
                    next_draft_tokens.append(new_draft_token)
                elif fused_draft_head is not None:
                    new_draft_token = self._fused_draft_tokens(
                        fused_draft_head,
                        request_hidden_states
                        if self.is_mtp_eagle else hidden_states[output_rows],
                        out=token_buffer[i + 1]
                        if token_buffer is not None else None)
                    next_draft_tokens.append(new_draft_token)
                elif self.is_mtp_eagle:
                    if use_lm_head_tp_in_adp:
                        token_count = request_hidden_states.view(
                            -1, request_hidden_states.shape[-1]).shape[0]
                        max_num_requests = spec_metadata.max_num_requests
                        pad_len = max_num_requests - token_count
                        if pad_len > 0:
                            padded_hidden_states = F.pad(
                                request_hidden_states.view(
                                    -1, request_hidden_states.shape[-1]),
                                (0, 0, 0, pad_len),
                                mode="constant",
                                value=0)
                        elif pad_len == 0:
                            padded_hidden_states = request_hidden_states.view(
                                -1, request_hidden_states.shape[-1])
                        else:
                            raise ValueError(
                                "Eagle3OneModelWorker (MTP Eagle mode): "
                                "token_count > max_num_requests, which is not supported"
                            )
                        logits = draft_model.mtp_layers[0].shared_head(
                            padded_hidden_states, draft_model.lm_head,
                            attn_metadata, True)
                    elif lm_head_tp_in_adp_configured:
                        # Advanced-sampling bypass: the model's shared_head
                        # would re-apply the LM-head-TP stacked/sharded path
                        # from config on its own. Under ADP the LMHead weight
                        # is replicated, so project this rank's own rows to the
                        # full vocabulary. Model-specific shared heads may need
                        # preprocessing before that local projection.
                        shared_head = draft_model.mtp_layers[0].shared_head
                        local_full_vocab_forward = getattr(
                            shared_head, "forward_local_full_vocab", None)
                        if local_full_vocab_forward is None:
                            logits = draft_model.lm_head(request_hidden_states)
                        else:
                            logits = local_full_vocab_forward(
                                request_hidden_states,
                                draft_model.lm_head,
                                attn_metadata,
                                True,
                            )
                    else:
                        logits = draft_model.mtp_layers[0].shared_head(
                            request_hidden_states, draft_model.lm_head,
                            attn_metadata, True)
                elif self._draft_head_shards(draft_model,
                                             advanced_draft_sampling):
                    # This rank's vocab shard of the draft logits; the greedy
                    # sampler takes the global argmax across the TP group and
                    # then applies d2t.
                    logits = draft_model.lm_head(hidden_states[output_rows],
                                                 gather_output=False)
                    draft_logits_are_shard = True
                else:
                    logits = draft_model.logits_processor(
                        hidden_states[output_rows], draft_model.lm_head,
                        attn_metadata, True)

                if draft_head is None and fused_draft_head is None:
                    if self.guided_decoder is not None:
                        if self.is_mtp_eagle:
                            self.guided_decoder.execute_draft_batch(
                                logits, draft_step=i)
                        else:
                            self.guided_decoder.execute_draft_batch(
                                logits, self._d2t, draft_step=i)

                    # ADP+LM-head-TP logits are the LM-head-TP group's row-stacked
                    # batch (each rank's rows padded to max_num_requests, then
                    # all-gathered along dim 0) with the vocab sharded across the
                    # group. Rows [:token_count] would be group rank 0's requests,
                    # not this rank's, and a per-rank argmax would return a
                    # shard-local index -- so keep the full stacked logits and let
                    # greedy_sample_draft_with_tp_gather combine the group's vocab
                    # shards and slice this rank's own row segment; only then trim
                    # the max_num_requests padding down to token_count.
                    mapping_lm_head_tp = None
                    if use_lm_head_tp_in_adp:
                        # The MTP head built this per-forward mapping when producing
                        # the vocab-sharded logits; the sampler needs it to gather.
                        mapping_lm_head_tp = getattr(
                            draft_model.mtp_layers[0].shared_head,
                            "mapping_lm_head_tp", None)
                    # Fast paths: the sampler writes the tokens straight into
                    # the step's token buffer row.
                    token_row = (token_buffer[i + 1] if
                                 (self.spec_decode_fast_paths
                                  and token_buffer is not None
                                  and not use_lm_head_tp_in_adp) else None)
                    new_draft_token = self.sample_draft_tokens(
                        logits,
                        spec_metadata,
                        batch_size,
                        draft_step=i,
                        mapping_lm_head_tp=mapping_lm_head_tp,
                        out=token_row,
                        vocab_sharded=draft_logits_are_shard)
                    if use_lm_head_tp_in_adp:
                        assert token_count is not None
                        new_draft_token = new_draft_token[:token_count]
                    if token_buffer is not None and token_row is None:
                        token_buffer[i + 1].copy_(new_draft_token)
                    next_draft_tokens.append(new_draft_token)

                # Build the next iteration's inputs; the last iteration has
                # none to build.
                # MTP Eagle: the MTP layer returns a single tensor; the rows
                #   selected above for the LM head carry over as they are.
                # Eagle3: the EAGLE draft model returns a secondary
                #   ``hidden_states_to_save`` specifically for this purpose.
                if i + 1 < runtime_draft_len:
                    if self.is_mtp_eagle:
                        hidden_states = request_hidden_states
                    else:
                        hidden_states = hidden_states_to_save[output_rows]
                    if step0 is not None:
                        position_ids = step0.positions(i + 1)
                    else:
                        position_ids = (_select_mtp_position_ids(
                            inputs["position_ids"], gather_ids) + 1)
                    inputs = {
                        "input_ids": next_draft_tokens[-1],
                        "position_ids": position_ids,
                        "hidden_states": hidden_states,
                        "attn_metadata": attn_metadata,
                        "spec_metadata": spec_metadata,
                    }

                # Update attn_metadata for the next iteration.
                if draft_hooks is not None:
                    draft_hooks.end_draft_step_all(i)
                    if i + 1 < runtime_draft_len:
                        draft_hooks.begin_draft_step_all(i + 1)
                elif i == 0:
                    attn_metadata._seq_lens[:batch_size].fill_(1)
                    if step0 is None:  # else: done by the step-0 epilogue
                        attn_metadata._seq_lens_cuda[:batch_size].fill_(1)
                    attn_metadata.on_update()
                    has_kv_cache = inputs[
                        "attn_metadata"].kv_cache_manager is not None
                    if has_kv_cache and hasattr(attn_metadata,
                                                "host_request_types"):
                        attn_metadata.host_request_types[:attn_metadata.
                                                         num_contexts].fill_(1)
                    if has_kv_cache:
                        attn_metadata.num_contexts = 0
                    self._update_kv_lens_after_first_draft_step(
                        attn_metadata, num_accepted_tokens, num_contexts,
                        batch_size, runtime_draft_len, step0 is not None)

                    if has_kv_cache:
                        self._prepare_flash_mla_generation_layout(
                            attn_metadata, num_contexts, batch_size)
                    if hasattr(attn_metadata, 'kv_lens_cuda'):
                        attn_metadata.update_for_spec_dec()

                    # Both Eagle3 and MTP Eagle drafters take ``draft_len + 1``
                    # tokens in the first draft step (attention runs in spec-dec
                    # mode), then 1 token per step in subsequent iterations.
                    # Disable spec_decoding here so the masks/positions stay
                    # correct on subsequent iters.
                    attn_metadata.use_spec_decoding = False
                else:
                    if hasattr(attn_metadata, 'kv_lens_cuda'):
                        defer_increment = (step0 is not None
                                           and i + 1 < runtime_draft_len and
                                           self._draft_folds_kv_lens_increment)
                        if defer_increment:
                            # The next MTP pass applies it (in its fused
                            # input launch when it takes one).
                            inputs["kv_lens_increment"] = batch_size
                        self._update_kv_lens_for_chained_draft_step(
                            attn_metadata, batch_size, defer_increment)
                        attn_metadata.update_for_spec_dec()
        next_new_tokens = None
        if token_buffer is not None:
            next_draft_tokens = token_buffer[1:].t()
            next_new_tokens = token_buffer.t()
        else:
            next_draft_tokens = torch.stack(next_draft_tokens, dim=1)

        # Override with SA draft tokens after all draft layers have run,
        # so that draft layers never see SA tokens in their inputs.
        if self.sa_enhancer is not None:
            gen_draft_tokens = next_draft_tokens[num_contexts:]
            gen_draft_tokens = self.sa_enhancer.maybe_override_all_draft_tokens(
                gen_draft_tokens)
            next_draft_tokens[num_contexts:] = gen_draft_tokens

        return next_draft_tokens, next_new_tokens

    @staticmethod
    def _update_kv_lens_after_first_draft_step(
            attn_metadata, num_accepted_tokens: torch.Tensor, num_contexts: int,
            batch_size: int, runtime_draft_len: int,
            epilogue_updated_device: bool) -> None:
        """Move the KV lengths from the verification step to the first draft step.

        The step-0 epilogue applies the device update itself. Either way, every
        row's host length advances by one: a context row grows by one token, and
        a generation row whose draft tokens were all accepted grows by one as
        well, so the host length stays an upper bound for the device length.
        """
        if not hasattr(attn_metadata, 'kv_lens_cuda'):
            return
        if not epilogue_updated_device:
            attn_metadata.kv_lens_cuda[num_contexts:batch_size] -= (
                runtime_draft_len - num_accepted_tokens[num_contexts:])
            attn_metadata.kv_lens_cuda[:num_contexts] += 1
        advance_draft_runtime_kv_lens(attn_metadata, batch_size)

    @staticmethod
    def _update_kv_lens_for_chained_draft_step(
            attn_metadata, batch_size: int,
            device_increment_deferred: bool) -> None:
        """Advance the KV lengths of every row by one token after a chained step."""
        if not device_increment_deferred:
            attn_metadata.kv_lens_cuda[:batch_size] += 1
        advance_draft_runtime_kv_lens(attn_metadata, batch_size)

    @staticmethod
    def _step0_gather_ids(seq_lens: torch.Tensor,
                          num_accepted_tokens: torch.Tensor,
                          spec_metadata: Eagle3OneModelSpecMetadata,
                          num_contexts: int, num_gens: int,
                          runtime_draft_len: int,
                          num_ctx_tokens: int) -> torch.Tensor:
        """Step 0's row of each request: a context request's last prompt row,
        a generation request's last accepted row."""
        last_tokens_idx = torch.cumsum(seq_lens, dim=0, dtype=torch.long) - 1
        start_ids_gen = (spec_metadata.batch_indices_cuda[:num_gens] *
                         (runtime_draft_len + 1)).long()
        gather_ids_gen = (start_ids_gen + num_accepted_tokens[num_contexts:] -
                          1 + num_ctx_tokens)
        return torch.concat([last_tokens_idx[:num_contexts], gather_ids_gen],
                            dim=0)

    def _get_step_all_rank_num_tokens(self,
                                      spec_metadata,
                                      step_idx: int,
                                      picks_rows: bool = False):
        """Pick the right ``all_rank_num_tokens`` for this draft iteration.

        Step 0 uses ``spec_metadata.all_rank_num_tokens``; subsequent steps
        use ``spec_metadata.subseq_all_rank_num_tokens`` since every sequence
        contributes a single token per iteration. A step-0 forward that picks
        one row per request after attention (``picks_rows``) also uses the
        per-sequence counts: they are the token counts of its post-attention
        part, the only part that reads them.
        """
        return (spec_metadata.all_rank_num_tokens
                if step_idx == 0 and not picks_rows else
                spec_metadata.subseq_all_rank_num_tokens)

    def _run_draft_forward(self, draft_model, inputs, spec_metadata,
                           step_idx: int):
        """Invoke the draft model for one iteration, branching on mode.

        ``all_rank_num_tokens`` is passed as a kwarg in both modes. For MTP
        Eagle it goes directly to ``mtp_layers[0]``; for Eagle3 it goes to
        ``Eagle3DraftModel.forward`` which guards it with a try/finally so
        attn_metadata sees the original value on return. ``inputs`` carries
        ``pick_rows`` only on a step 0 whose draft layer supports it.
        """
        all_rank_num_tokens = self._get_step_all_rank_num_tokens(
            spec_metadata, step_idx, picks_rows="pick_rows" in inputs)

        if self.is_mtp_eagle:
            hidden_states = draft_model.mtp_layers[0](
                embed_tokens=draft_model.embed_tokens,
                all_rank_num_tokens=all_rank_num_tokens,
                **inputs)
            return hidden_states, None

        inputs["all_rank_num_tokens"] = all_rank_num_tokens
        hidden_states, hidden_states_to_save = draft_model.model(**inputs)
        return hidden_states, hidden_states_to_save

    def _prepare_flash_mla_generation_layout(self, attn_metadata, num_contexts,
                                             batch_size):
        """Stage the FlashMLA block table in batch order for this draft step.

        The caller has already set ``num_contexts = 0``, which makes
        ``num_generations`` the whole batch, so every row is a generation row
        and the block table must be staged in the batch's own order:
        ``kv_lens_cuda`` is updated in place (also in batch order) and
        ``_compute_flash_mla_metadata`` slices it from ``num_contexts`` -- now
        0. ``kv_block_ids_per_seq`` already holds that order, so copy it across
        unrotated. Rotating so gen rows precede context rows would pair each
        row's kv_len with another row's block pointers, corrupting the drafted
        tokens and depressing acceptance length.

        With no context rows ``prepare_flash_mla`` already staged this exact
        layout, so the early return merely skips a redundant copy.
        """
        if num_contexts <= 0 or not attn_metadata.enable_flash_mla:
            return
        attn_metadata.block_ids_per_seq[:batch_size].copy_(
            attn_metadata.kv_block_ids_per_seq[:batch_size], non_blocking=True)

    @torch.compile(options={"max-autotune": True})
    def _topk_kernel(self, gen_logprobs, num_gens, mtp_num_modules,
                     spec_metadata):
        mtp_config: "MTPDecodingConfig" = self.spec_config
        topk = mtp_config.relaxed_topk
        topk_value, topk_indices = torch.topk(gen_logprobs, k=topk, dim=-1)
        topk_indices = topk_indices.reshape(num_gens, mtp_num_modules + 1, topk)
        topk_value = topk_value.reshape(num_gens, mtp_num_modules + 1, topk)
        draft_tokens = spec_metadata.draft_tokens.reshape(
            num_gens, mtp_num_modules)
        return topk_value, topk_indices, draft_tokens

    @torch.compile(options={"max-autotune": True})
    def _process_generation_logits(self, logits, num_contexts):
        gen_logits = logits[num_contexts:]
        gen_logprobs = torch.softmax(gen_logits, dim=-1)
        return gen_logprobs

    def sample_and_accept_draft_tokens(
        self,
        input_ids: torch.IntTensor,
        logits: torch.Tensor,
        attn_metadata: AttentionMetadata,
        spec_metadata: Eagle3OneModelSpecMetadata,
    ):
        """Sample the golden token and verify previously proposed draft tokens.

        ``input_ids`` is scanned for thinking-phase tokens when relaxed
        acceptance is enabled (both Eagle3 and MTP Eagle); ignored otherwise.
        """
        batch_size = attn_metadata.num_seqs
        num_contexts = attn_metadata.num_contexts
        num_gens = batch_size - num_contexts

        runtime_draft_len = spec_metadata.runtime_draft_len

        if getattr(self.spec_config, 'use_relaxed_acceptance_for_thinking',
                   False):
            mtp_config: "MTPDecodingConfig" = self.spec_config
            # Relaxed acceptance — common path for Eagle3 and MTP Eagle.
            # Accepts draft tokens that fall within the top-K candidates of the
            # target distribution during the thinking phase.
            if logits.dim() == 1:
                logits = logits.unsqueeze(0)

            accepted_tokens = torch.ones((batch_size, runtime_draft_len + 1),
                                         dtype=torch.int,
                                         device=logits.device)
            num_accepted_tokens = torch.ones(batch_size,
                                             dtype=torch.int,
                                             device=logits.device)

            resource_manager = spec_metadata.spec_resource_manager
            relaxed_delta_pool = resource_manager.relaxed_delta_pool

            # Context phase: detect thinking tokens and update the delta pool
            con_logits = logits[:num_contexts]
            con_target_tokens = torch.argmax(con_logits, dim=-1)
            accepted_tokens[:num_contexts, 0] = con_target_tokens[:num_contexts]
            last_tokens_idx_for_thinking = torch.cumsum(
                attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
            ctx_input_ids = input_ids[:attn_metadata.num_ctx_tokens]
            ctx_is_think = (
                ctx_input_ids == mtp_config.begin_thinking_phase_token).int()
            ctx_is_think_cumsum = torch.cumsum(ctx_is_think, dim=0)
            ctx_last_cumsum = ctx_is_think_cumsum[
                last_tokens_idx_for_thinking[:num_contexts]]
            ctx_think_tokens_num = torch.diff(
                ctx_last_cumsum,
                dim=0,
                prepend=torch.zeros(1,
                                    dtype=torch.int,
                                    device=ctx_last_cumsum.device))
            ctx_delta = (ctx_think_tokens_num
                         >= 1).int() * mtp_config.relaxed_delta
            ctx_slot_ids = spec_metadata.slot_ids[:num_contexts]
            relaxed_delta_pool.index_copy_(0, ctx_slot_ids, ctx_delta)

            # Generation phase: top-k logprobs + relaxed acceptance op
            gen_logprobs = self._process_generation_logits(logits, num_contexts)
            topk_value, topk_indices, draft_tokens = self._topk_kernel(
                gen_logprobs, num_gens, runtime_draft_len, spec_metadata)

            accepted_tokens, num_accepted_tokens = torch.ops.trtllm.mtp_relaxed_acceptance_op(
                spec_metadata.slot_ids, topk_value, topk_indices, draft_tokens,
                relaxed_delta_pool, num_accepted_tokens, accepted_tokens,
                runtime_draft_len, batch_size, num_contexts,
                mtp_config.relaxed_topk, mtp_config.relaxed_delta,
                mtp_config.begin_thinking_phase_token,
                mtp_config.end_thinking_phase_token)

            num_accepted_tokens = self._apply_force_accepted_tokens(
                num_accepted_tokens,
                num_contexts,
                runtime_draft_len,
                spec_metadata=spec_metadata)

            return accepted_tokens, num_accepted_tokens

        # Strict acceptance — common path for Eagle3 and MTP Eagle. Both modes
        # use runtime_draft_len for dynamic draft length support.
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        draft_tokens = spec_metadata.draft_tokens.reshape(
            num_gens, runtime_draft_len) if num_gens > 0 else torch.empty(
                0, runtime_draft_len, dtype=torch.int, device=logits.device)
        return self._accept_draft_tokens(logits, draft_tokens, num_contexts,
                                         batch_size, spec_metadata)

    def prepare_1st_drafter_inputs(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor,
        hidden_states: torch.Tensor,
        accepted_tokens: torch.Tensor,
        attn_metadata: AttentionMetadata,
        spec_metadata: Eagle3OneModelSpecMetadata,
        draft_model: nn.Module,
    ):
        """Prepare inputs for the first draft model forward.

        Branching:
          - Eagle3: applies ``apply_eagle3_fc`` on multi-layer concatenated
            hidden states.
          - MTP Eagle: uses ``hidden_states`` directly (single last layer);
            no FC projection.
        """
        num_contexts = attn_metadata.num_contexts
        num_tokens = input_ids.shape[0]

        if not self.is_mtp_eagle:
            # Eagle3: project the multi-layer concatenated hidden states.
            hidden_size_up = spec_metadata.hidden_size * len(
                spec_metadata.layers_to_capture)
            hidden_states = spec_metadata.hidden_states[:num_tokens, :
                                                        hidden_size_up]
            hidden_states = draft_model.apply_eagle3_fc(hidden_states)

        # context
        input_ids_ctx = self._prepare_context_input_ids(
            input_ids,
            attn_metadata.num_ctx_tokens,
            spec_metadata.gather_ids,
            accepted_tokens,
            num_contexts,
            prompt_lookahead_tokens=(
                spec_metadata.context_prompt_lookahead_tokens),
        )

        # generation
        input_ids_gen = accepted_tokens[
            num_contexts:, :spec_metadata.runtime_draft_len + 1].flatten()

        # get draft inputs; on the fast paths a generation-only batch reads the
        # accepted tokens in place (the loop never writes them).
        if self.spec_decode_fast_paths and input_ids_ctx.numel() == 0:
            input_ids = input_ids_gen
        else:
            input_ids = torch.concat([input_ids_ctx, input_ids_gen], dim=0)

        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "hidden_states": hidden_states,
            "attn_metadata": attn_metadata,
            "spec_metadata": spec_metadata,
        }

    def _prepare_shared_kv_draft_inputs(
        self,
        *,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        sequence_lengths: torch.Tensor,
        num_contexts: int,
        batch_indices: torch.Tensor,
        prompt_lookahead_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select the next token, recurrent hidden row, and draft position.

        Args:
            accepted_tokens: Accepted target tokens with shape
                ``[batch_size, max_draft_len + 1]``.
            num_accepted_tokens: Accepted-token count for each request with
                shape ``[batch_size]``.
            hidden_states: Target hidden states for the current input tokens.
            position_ids: Position IDs corresponding to ``hidden_states``.
            sequence_lengths: Current input length for each request with shape
                ``[batch_size]``.
            num_contexts: Number of context requests at the front of the batch.
            batch_indices: Request row indices with shape ``[batch_size]``.
            prompt_lookahead_tokens: Immediate prompt token following each
                context chunk with shape ``[max_num_requests]``. Entries equal
                to ``INVALID_PROMPT_LOOKAHEAD_TOKEN`` have no valid lookahead.

        Returns:
            The draft input IDs, recurrent hidden states, and draft position
            IDs for the current batch.
        """
        sequence_starts = torch.cumsum(
            sequence_lengths, dim=0, dtype=torch.long) - sequence_lengths
        recurrent_indices = sequence_starts + sequence_lengths - 1
        recurrent_indices[num_contexts:].copy_(
            sequence_starts[num_contexts:] +
            num_accepted_tokens[num_contexts:] - 1)
        draft_input_ids = accepted_tokens[batch_indices,
                                          num_accepted_tokens - 1]
        context_lookahead = prompt_lookahead_tokens[:num_contexts]
        draft_input_ids[:num_contexts] = torch.where(
            context_lookahead != INVALID_PROMPT_LOOKAHEAD_TOKEN,
            context_lookahead,
            draft_input_ids[:num_contexts],
        )
        recurrent_hidden_states = hidden_states[recurrent_indices]
        draft_position_ids = (
            _select_mtp_position_ids(position_ids, recurrent_indices) + 1)
        return draft_input_ids, recurrent_hidden_states, draft_position_ids


class MTPEagleWorker(Eagle3OneModelWorker):
    """Backward-compatible alias for ``Eagle3OneModelWorker`` in MTP Eagle mode.

    The constructor matches the historical positional signature
    ``(spec_config, model_config, use_separate_draft_kv_cache)`` so callers
    that import ``MTPEagleWorker`` from ``mtp.py`` or instantiate it directly
    keep working. All logic is inherited from :class:`Eagle3OneModelWorker`.
    """

    def __init__(self,
                 spec_config,
                 model_config: Optional[ModelConfig] = None,
                 use_separate_draft_kv_cache: bool = False,
                 *,
                 mapping: Optional[Mapping] = None,
                 key_exchange=None,
                 spec_decode_fast_paths: bool = False):
        super().__init__(
            spec_config,
            mapping=mapping,
            model_config=model_config,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
            key_exchange=key_exchange,
            spec_decode_fast_paths=spec_decode_fast_paths)
