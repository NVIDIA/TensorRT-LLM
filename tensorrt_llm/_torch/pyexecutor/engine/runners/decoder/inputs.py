# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decoder input preparation state."""

import contextlib
import itertools
import math
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, fields, replace
from itertools import accumulate
from typing import Any, Literal

import numpy as np
import torch
from torch.utils._pytree import tree_flatten

from tensorrt_llm._profiler import record_workflow_scope
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionMetadata,
    AttentionRuntimeFeatures,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.metadata.batch_inputs import BatchInputs, SpecStepInputs
from tensorrt_llm._torch.attention.metadata.core import TrtllmCoreMetadata
from tensorrt_llm._torch.distributed import Distributed, allgather
from tensorrt_llm._torch.host_completion import host_completion_event
from tensorrt_llm._torch.host_staging import HostUploader
from tensorrt_llm._torch.kernels.spec_step_copies import op as spec_step_copies
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
    MultimodalModelMixin,
    _build_request_multimodal_input,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor import device_copy, numa_pinned, step_inputs
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import BreakableCUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner, DSparkCUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, DeviceCopyBuffer
from tensorrt_llm._torch.pyexecutor.guided_decoder import CapturableGuidedDecoder
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmRequest,
    get_draft_token_length,
    get_request_tokens_per_gen_step,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    KVCacheManager,
    ResourceManager,
    ResourceManagerType,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import (
    DEFAULT_RUNTIME_HOOKS,
    DecodePrologue,
    RuntimeHooks,
    runtime_hooks_of,
)
from tensorrt_llm._torch.pyexecutor.sampler import SampleStateTensors
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import RemoteTailPhase
from tensorrt_llm._torch.pyexecutor.steady_spec_prepare import (
    DynamicBatch,
    SteadyMtpPrepare,
    SteadyMtpRecord,
    steady_glue_enabled,
)
from tensorrt_llm._torch.speculative import SpecMetadata, get_num_extra_kv_tokens
from tensorrt_llm._torch.speculative.dflash import ContextDraft, DFlashSpecMetadata
from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata
from tensorrt_llm._torch.speculative.interface import (
    INVALID_PROMPT_LOOKAHEAD_TOKEN,
    SpecWorkerBase,
    get_force_num_accepted_tokens_float,
)
from tensorrt_llm._torch.speculative.ragged_helpers import ragged_gather_index_lists
from tensorrt_llm._torch.speculative.spec_sampler_base import SampleStateTensorsSpec
from tensorrt_llm._torch.speculative.utils import get_static_draft_len
from tensorrt_llm._torch.utils import (
    MOE_TRIM_GRAPH_PADDING,
    get_per_request_prefill_cuda_graph_flag,
    helix_local_len,
    set_per_request_prefill_cuda_graph_flag,
)
from tensorrt_llm._utils import (
    current_cuda_stream,
    maybe_pin_memory,
    nvtx_range,
    prefer_pinned,
    wait_event,
)
from tensorrt_llm.inputs.multimodal import (
    MultimodalParams,
    MultimodalRuntimeData,
    check_mm_embed_cumsum_if_needed,
    strip_mm_data_for_generation,
)
from tensorrt_llm.inputs.prompt_embeds import PromptEmbeds
from tensorrt_llm.llmapi.llm_args import (
    DecodingBaseConfig,
    DSparkDecodingConfig,
    PrefillCudaGraphBackend,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import CpType, Mapping

from ...input_buffers import InputBuffers
from ...lora import LoraParamBuilder
from ...multimodal import MultimodalItemScheduler, mm_encoder_disabled, slice_attached_embedding
from ..common import (
    apply_position_id_offset,
    get_adp_token_counts,
    get_all_rank_num_tokens,
    get_all_rank_num_tokens_and_contexts,
    get_position_id_offset,
    get_speculative_model,
    get_top_level_model,
    pad_input_tokens,
    prepare_multimodal_indices,
    set_adp_token_counts,
    ship_multimodal_indices,
    token_model_inputs,
)
from ..interface import PreparedInputs
from .config import DecoderRunnerConfig
from .locality_domain import (
    locality_domain_forkjoin_enabled,
    locality_domain_row_splits,
    sort_generation_requests_by_locality_domain,
)
from .metadata import set_spec_metadata_all_rank_num_tokens
from .spec_overlap_inputs import stage_spec_overlap_inputs


def resolve_runtime_draft_len(
    spec_config: DecodingBaseConfig | None, runtime_draft_len: int
) -> int:
    """Return the draft length a decoder step prepares and runs with.

    For tree decoding it matches the total tree tokens, not the tree depth;
    py_executor resets it every iteration.
    """
    if spec_config is not None and not spec_config.is_linear_tree:
        return get_static_draft_len(spec_config)
    return runtime_draft_len


def dspark_schedules_draft_len(spec_config: DecodingBaseConfig | None) -> bool:
    """Whether a DSpark draft length schedule can shorten a step's uniform verify window."""
    return (
        isinstance(spec_config, DSparkDecodingConfig) and spec_config.draft_len_schedule is not None
    )


def uses_full_generation_page_table(
    disable_overlap_scheduler: bool,
    spec_config: DecodingBaseConfig | None,
    attn_metadata,
) -> bool:
    """Return whether overlap decode needs every reserved generation page.

    ``attn_metadata`` may be an ``AttentionMetadata`` instance or its class:
    only the presence of the correction hook is read, so the executor creator
    can evaluate this before any metadata exists.
    """
    # FlashInfer metadata owns the optional device-side KV-length correction used with this
    # wider page table.
    return (
        not disable_overlap_scheduler
        and getattr(spec_config, "_use_shared_kv_cache", False)
        and hasattr(attn_metadata, "apply_spec_decode_kv_lens_offsets")
    )


def _consume_onehot_slot(request: LlmRequest, slots: list[int]) -> None:
    """Collect each request's one-hot draft probability slot once."""
    if getattr(request, "py_needs_onehot_draft_probs", False):
        if request.py_seq_slot is not None:
            slots.append(request.py_seq_slot)
        request.py_needs_onehot_draft_probs = False


def _get_context_prompt_lookahead_token(request: LlmRequest, chunk_end: int) -> int:
    """Prompt token immediately following a context chunk. Uses the live C++
    ``mPromptLen``; ``py_prompt_len`` goes stale after a non-recompute preemption.
    """
    if request.is_last_context_chunk:
        return INVALID_PROMPT_LOOKAHEAD_TOKEN
    return request.get_token(0, chunk_end)


def _chunk_reads_prefetched_tensors(multimodal_params: MultimodalParams, use_mrope: bool) -> bool:
    """Whether this chunk reads device tensors that a cross-iter prefetch stages: its
    multimodal rows or its MRoPE delta in the model forward, or its MRoPE positions during
    preparation.
    """
    if not multimodal_params.has_content():
        return False
    runtime = multimodal_params.multimodal_runtime
    if runtime is None or runtime.num_mm_tokens_in_chunk != 0:
        return True
    mrope_config = multimodal_params.multimodal_data.get("mrope_config") or {}
    return use_mrope and (
        mrope_config.get("mrope_position_ids") is not None
        or mrope_config.get("mrope_position_deltas") is not None
    )


_token_iota_cache = torch.empty(0, dtype=torch.int)


def _token_iota(count: int) -> torch.Tensor:
    """Host int32 ``[0, count)``, sliced from one cached range."""
    global _token_iota_cache
    if _token_iota_cache.numel() < count:
        _token_iota_cache = torch.arange(max(count, 2 * _token_iota_cache.numel()), dtype=torch.int)
    return _token_iota_cache[:count]


def _zero_fill_row_spans(buffer: torch.Tensor, spans: list[tuple[int, int]]) -> None:
    """Zero ``buffer`` over half-open row spans, merging adjacent spans.

    Used for the input-id rows of CUDA-graph and attention-DP padding requests,
    which neither the host nor the device input-id copies write.
    """
    if not spans:
        return
    rows = sorted(spans)
    merged_begin, merged_end = rows[0]
    for row_begin, row_end in rows[1:]:
        if row_begin <= merged_end:
            merged_end = max(merged_end, row_end)
            continue
        buffer[merged_begin:merged_end].fill_(0)
        merged_begin, merged_end = row_begin, row_end
    buffer[merged_begin:merged_end].fill_(0)


def _coalesce_device_mrope_spans(
    spans: Sequence[tuple[int, int, torch.Tensor]],
) -> Iterator[tuple[int, int, torch.Tensor]]:
    """Combine adjacent, well-formed CUDA spans without mutating request metadata."""
    index = 0
    while index < len(spans):
        start, end, tensor = spans[index]
        stop = index + 1
        if (
            tensor.is_cuda
            and tensor.ndim == 3
            and tensor.shape[:2] == (3, 1)
            and 0 < end - start <= tensor.shape[2]
        ):
            while stop < len(spans):
                next_start, next_end, next_tensor = spans[stop]
                if (
                    next_start != end
                    or next_tensor.device != tensor.device
                    or next_tensor.dtype != tensor.dtype
                    or next_tensor.ndim != 3
                    or next_tensor.shape[:2] != (3, 1)
                    or not 0 < next_end - next_start <= next_tensor.shape[2]
                ):
                    break
                end = next_end
                stop += 1
        if stop > index + 1:
            pieces = [data[:, :, : hi - lo] for lo, hi, data in spans[index:stop]]
            yield start, end, torch.cat(pieces, dim=2)
        else:
            yield spans[index]
        index = stop


@dataclass(frozen=True, kw_only=True)
class DecoderInputBuffers(InputBuffers):
    """Persistent buffers read by decoder execution.

    CUDA graphs record these addresses, so they are allocated once and only
    ever sliced or written in place.
    """

    previous_batch_indices_cuda: torch.Tensor
    ragged_verify_lens_cuda: torch.Tensor
    ragged_qo_indptr_cuda: torch.Tensor
    # Host counter of the steady-state generation prepare cache.
    steady_gen_positions_pinned: torch.Tensor
    previous_pos_indices_cuda: torch.Tensor | None = None
    previous_pos_id_offsets_cuda: torch.Tensor | None = None
    previous_kv_lens_offsets_cuda: torch.Tensor | None = None
    mrope_position_ids_cuda: torch.Tensor | None = None
    mrope_deltas: torch.Tensor | None = None

    @classmethod
    def for_config(
        cls,
        config: DecoderRunnerConfig,
        use_beam_search: bool,
        mrope_deltas: torch.Tensor | None = None,
    ) -> "DecoderInputBuffers":
        """Allocate the buffers ``config`` needs before warmup or graph capture."""
        base = InputBuffers.allocate(
            max_num_tokens=config.max_num_tokens,
            max_batch_size=config.max_batch_size,
            max_beam_width=config.max_beam_width,
            max_seq_len=config.max_seq_len,
            use_cache_indirection=use_beam_search,
            max_num_draft_tokens=(
                config.max_draft_loop_tokens * config.max_batch_size
                if config.is_spec_decode
                else None
            ),
        )
        spec = config.is_spec_decode
        return cls(
            **{f.name: getattr(base, f.name) for f in fields(InputBuffers)},
            mrope_deltas=mrope_deltas,
            previous_batch_indices_cuda=torch.empty(
                (config.max_num_tokens,), dtype=torch.int, device="cuda"
            ),
            ragged_verify_lens_cuda=torch.empty(
                (config.max_batch_size + 1,), dtype=torch.int, device="cuda"
            ),
            ragged_qo_indptr_cuda=torch.empty(
                (config.max_batch_size + 2,), dtype=torch.int, device="cuda"
            ),
            steady_gen_positions_pinned=torch.empty(
                (config.max_num_tokens,), dtype=torch.int, pin_memory=prefer_pinned()
            ),
            previous_pos_indices_cuda=(
                torch.empty((config.max_num_tokens,), dtype=torch.int, device="cuda")
                if spec
                else None
            ),
            previous_pos_id_offsets_cuda=(
                torch.zeros((config.max_num_tokens,), dtype=torch.int, device="cuda")
                if spec
                else None
            ),
            previous_kv_lens_offsets_cuda=(
                torch.zeros((config.max_batch_size,), dtype=torch.int, device="cuda")
                if spec
                else None
            ),
            mrope_position_ids_cuda=(
                torch.empty((3, 1, config.max_num_tokens), dtype=torch.int, device="cuda")
                if config.use_mrope
                else None
            ),
        )


class ExtraInputsCollector:
    """Collect per-sequence model inputs beyond the decoder's own; none by default."""

    def add_context_request(self, request: LlmRequest) -> None:
        pass

    def add_generation_request(self, request: LlmRequest, repeat: int = 1) -> None:
        pass

    def build(
        self, attn_metadata: AttentionMetadata, resource_manager: ResourceManager | None
    ) -> dict[str, Any]:
        return {}


_NO_EXTRA_INPUTS = ExtraInputsCollector()


@dataclass(frozen=True, slots=True)
class DraftChunkRows:
    """The step-0 draft input's prompt-embedding rows in one context chunk.

    The draft row at position p reads the prompt token at p + 1.
    """

    # Draft input rows the target also reads, and their indices into the
    # target's uploaded rows.
    shared: tuple[torch.Tensor, torch.Tensor] | None
    # The chunk's tail position, which the target does not read: its draft
    # input row, and the snapshot with the row it reads.
    tail: tuple[int, tuple[PromptEmbeds, int]] | None


@dataclass(frozen=True, slots=True)
class HostLists:
    """Per-sequence and per-request lists of one full prepare pass.

    Stages fill them in place; the dataclass is frozen so none can be rebound
    away from the pass.
    """

    # Host token IDs that are not already in the context slot or a device tensor.
    input_ids: list[int] = field(default_factory=list)  # per sequence
    sequence_lengths: list[int] = field(default_factory=list)  # per sequence
    prompt_lengths: list[int] = field(default_factory=list)  # per sequence
    request_ids: list[int] = field(default_factory=list)  # per request
    gather_ids: list[int] = field(default_factory=list)
    position_ids: list[int] = field(default_factory=list)  # per sequence
    num_cached_tokens_per_seq: list[int] = field(default_factory=list)  # per sequence
    draft_tokens: list[int] = field(default_factory=list)
    draft_lens: list[int] = field(default_factory=list)
    gen_request_seq_slots: list[int] = field(default_factory=list)  # per generation request
    # One-model rejection: slots of gen requests that produced 0 real draft
    # tokens this step (marked in _handle_dynamic_draft_len); their stale
    # draft_probs rows are one-hot'd after spec_metadata.prepare().
    padding_gen_slots: list[int] = field(default_factory=list)
    # Forced acceptance: whether each generation request, in batch order,
    # verifies drafts the drafter made (see _mark_real_draft_rows).
    real_draft_rows: list[bool] = field(default_factory=list)
    draft_prob_lens: list[int] = field(default_factory=list)
    multimodal_params_list: list[MultimodalParams] = field(default_factory=list)
    # Per context request with embedding rows in its chunk: input rows, and the
    # snapshot with its [lo, hi) row range.
    prompt_embeds_dst_rows: list[torch.Tensor] = field(default_factory=list)
    prompt_embeds_src_rows: list[tuple[PromptEmbeds, int, int]] = field(default_factory=list)
    # Per context chunk with step-0 draft rows.
    prompt_embeds_draft_chunks: list[DraftChunkRows] = field(default_factory=list)
    # (start_idx, end_idx, (3,1,L) mrope_pos_ids) per multimodal request
    mrope_position_ids: list[tuple[int, int, torch.Tensor]] = field(default_factory=list)
    mrope_delta_write_seq_slots: list[int] = field(default_factory=list)
    mrope_delta_read_seq_slots: list[int] = field(default_factory=list)
    # will contain previous batch indices of generation requests
    previous_batch_indices: list[int] = field(default_factory=list)
    # Half-open token-row spans of padding requests (CUDA-graph and
    # attention-DP dummies) whose input ids are not appended to the host
    # ``input_ids`` list; zero-filled after the input-id copies.
    unwritten_input_id_rows: list[tuple[int, int]] = field(default_factory=list)

    extend_requests: list[LlmRequest] = field(default_factory=list)
    extend_dummy_requests: list[LlmRequest] = field(default_factory=list)
    generation_requests: list[LlmRequest] = field(default_factory=list)
    # Collect generation request IDs during categorization to avoid
    # a separate iteration over scheduled_requests.generation_requests later.
    all_gen_request_ids: list[int] = field(default_factory=list)

    helix_is_inactive_rank: list[bool] = field(default_factory=list)
    helix_position_offsets: list[int] = field(default_factory=list)
    helix_owned_new_tokens: list[int] = field(default_factory=list)

    def has_prompt_embeds_rows(self) -> bool:
        """Whether this pass overlays prompt-embedding rows on the target or draft input."""
        # A chunk's shared draft rows are target rows, so only a tail row adds one.
        return bool(self.prompt_embeds_src_rows) or any(
            chunk.tail is not None for chunk in self.prompt_embeds_draft_chunks
        )


class _ContextSlot:
    """Reusable host storage for token IDs and positions of one text batch."""

    def __init__(
        self, capacity: int, *, device: torch.device | None = None, numa_local: bool = False
    ) -> None:
        self.ids, self.positions = numa_pinned.numa_pinned_empty(
            2, capacity, dtype=torch.int32, device=device, enabled=numa_local
        ).unbind()
        self.ids_np = self.ids.numpy()
        self.positions_np = self.positions.numpy()
        self.uploaded: torch.cuda.Event | None = None

    def acquire(self) -> "_ContextSlot":
        if self.uploaded is not None:
            self.uploaded.synchronize()
        return self

    def record(self, destination: torch.Tensor) -> None:
        # Deferred packs take a host snapshot. Only eager copies still read this slot.
        if destination.is_cuda:
            if self.uploaded is None:
                self.uploaded = host_completion_event("fence")
            self.uploaded.record(current_cuda_stream(destination.device.index))


@dataclass(slots=True)
class HostInputs:
    """Host-side inputs of one full prepare pass, built up stage by stage.

    Stages bind the fields they use to locals, since the per-request loops are
    hot, and write back only the scalars they rebind.
    """

    use_mrope: bool
    # Extra engine cache slot reserved for CUDA graph / warmup dummy
    # requests, whose outputs are discarded, and for generation requests
    # that carry no MRoPE metadata at all. The cache is zero-initialized and
    # the write path only ever targets real ``py_seq_slot``s, so this slot
    # permanently reads back a zero delta.
    mrope_dummy_seq_slot: int
    extra_inputs: ExtraInputsCollector
    context_prompt_lookahead: list[int] | None
    # Fork-join attention needs each domain's rows contiguous in the packed batch.
    locality_domain_reorder: bool = False
    lists: HostLists = field(default_factory=HostLists)

    num_ctx_requests: int = 0
    num_ctx_tokens: int = 0
    # Rows in lists.prompt_embeds_src_rows.
    prompt_embeds_num_rows: int = 0
    # Whether context chunks also record the step-0 draft input's rows.
    pack_draft_rows: bool = False
    text_token_indices_ctx: Any = None
    mm_token_indices: Any = None

    has_cp_helix: bool = False
    helix_local_len_host: Callable[[int], int] | None = None
    helix_pack_extend: Callable[[LlmRequest, int], int] | None = None

    n_gen: int = 0
    n_cuda_graph_dummy: int = 0
    has_any_multimodal_request: bool = False
    # Whether a verify group or generation request of this pass carries real
    # MRoPE metadata; without one, the delta read slots are dropped.
    has_gen_mrope_delta: bool = False
    beam_width: int = 1

    num_tokens: int = 0
    total_num_tokens: int = 0
    previous_batch_len: int = 0
    runtime_draft_len: int = 0
    previous_batch_token_start: int | None = None
    # With a slot, the input_ids and position_ids lists start at row num_ctx_tokens.
    ctx_slot: _ContextSlot | None = None
    previous_batch_tokens_per_request: list[int] | None = None
    host_position_ids: torch.Tensor | None = None
    num_cached_tokens_snapshot: list[int] | None = None
    remote_tail_modes: set[Any] = field(default_factory=set)
    spec_all_rank_counts: list[list[int]] | None = None
    virtual_num_tokens: int = 0
    # Context requests the worker drafts for in this pass (DSparkSpecMetadata.context_draft_ids).
    context_draft_ids: frozenset[int] = frozenset()


@dataclass(frozen=True, slots=True)
class _SteadyStepInputs:
    """The host inputs of a recorded steady batch that every steady step hands on unchanged."""

    draft_lens: list[int]
    gather_ids: list[int]
    mrope_dummy_seq_slot: int
    context_prompt_lookahead: bool


class DecoderInputPreparer:
    """Prepares decoder model inputs into the persistent input buffers.

    A model family with its own per-sequence inputs or a specialized whole-batch
    path overrides ``_new_extra_inputs`` and ``_prepare_inputs_fast_path``.
    """

    # Step-loop behaviour the model opted into (RuntimeHooks); all off unless it declares otherwise.
    runtime_hooks: RuntimeHooks = DEFAULT_RUNTIME_HOOKS
    # Whether the drafter reads prompt-embedding rows at draft step 0
    # (MTPForCausalLM.takes_prompt_embeds_rows).
    _drafter_takes_prompt_embeds: bool = False
    # The model's decode prologue (RuntimeHooks.decode_prologue), set by the runner.
    decode_prologue: DecodePrologue | None = None
    _spec_overlap_staging = False
    _sm103 = False
    # Whether the token count exchange also carries every rank's context requests (set by the
    # runner for an aggregated server's adaptive EPLB), and those of the step prepared last.
    gathers_step_contexts = False
    step_contexts: list[int] | None = None
    # The final one-token context requests the step prepared last runs as decode-graph rows.
    promoted_contexts = 0
    _context_draft: ContextDraft | None = None

    def __init__(
        self,
        *,
        buffers: DecoderInputBuffers,
        config: DecoderRunnerConfig,
        mapping: Mapping,
        dist: Distributed | None,
        model: torch.nn.Module,
        get_runtime_tokens_per_gen_step: Callable[[int], int],
        iter_states: dict[str, Any],
        lora: LoraParamBuilder,
        use_beam_search: bool,
        steady_gen_cache_supported: bool,
        mm_item_scheduler: MultimodalItemScheduler | None = None,
        host_uploader: HostUploader | None = None,
        attention_runtime_features: AttentionRuntimeFeatures | None = None,
        dspark_context_worker: bool = False,
        drafter_takes_prompt_embeds: bool = False,
    ) -> None:
        self._buffers = buffers
        self._attention_runtime_features = attention_runtime_features or AttentionRuntimeFeatures()
        self._pinned_host_cache = {}
        self._pinned_host_active = {}
        self._mm_item_scheduler = mm_item_scheduler
        # Mixin models gather attached embeddings chunk-aware, so they can
        # take a forward's rows unless they opt out; other models read the
        # attachment whole. Whole-model torch.compile wraps the model first.
        self._slices_attached_embeddings = isinstance(
            getattr(model, "_orig_mod", model), MultimodalModelMixin
        )
        self._config = config
        self.mapping = mapping
        self.dist = dist
        self.model = model
        self.runtime_hooks = runtime_hooks_of(model)
        ids = getattr(buffers, "input_ids_cuda", None)
        device = ids.device if isinstance(ids, torch.Tensor) and ids.is_cuda else None
        self._sm103 = device is not None and torch.cuda.get_device_capability(device) == (10, 3)
        self._ctx_device = device
        self._ctx_slots: list[_ContextSlot | None] = [None, None]
        self._next_ctx_slot = 0
        self.get_runtime_tokens_per_gen_step = get_runtime_tokens_per_gen_step
        self.iter_states = iter_states
        self._lora = lora
        self.use_beam_search = use_beam_search
        self._steady_gen_cache_supported = steady_gen_cache_supported
        self.guided_decoder: CapturableGuidedDecoder | None = None
        # Set by attach_cuda_graph_runners once the runner's CUDA graph components exist.
        self.breakable_cuda_graph_runner: BreakableCUDAGraphRunner | None = None
        self.cuda_graph_runner: CUDAGraphRunner | None = None
        # Allocate once: captured MoE kernels retain this address across batches.
        self._moe_row_is_padding_cuda: torch.Tensor | None = (
            torch.empty(
                (
                    max(
                        (
                            config.max_num_tokens,
                            *(getattr(config, "prefill_cuda_graph_num_tokens", None) or ()),
                        )
                    ),
                ),
                dtype=torch.bool,
                device="cuda",
            )
            if config is not None
            and MOE_TRIM_GRAPH_PADDING
            and getattr(config, "prefill_cuda_graph_backend", None)
            == PrefillCudaGraphBackend.BREAKABLE
            else None
        )
        self.moe_graph_padding: torch.Tensor | None = None
        self._prepare_inputs_event: torch.cuda.Event | None = None
        is_spec_decode = config is not None and config.is_spec_decode
        self._gather_ids_buffer = (
            DeviceCopyBuffer(
                buffers.gather_ids_cuda, site=CopySite.INPUT_GATHER_IDS, pin_memory=prefer_pinned()
            )
            if is_spec_decode
            else None
        )
        # Forced acceptance applies only to the generation rows that verify drafts the drafter
        # made, so each pass marks those rows while the variable is set.
        self._mark_real_drafts = is_spec_decode and get_force_num_accepted_tokens_float() != 0.0
        # Reuse device indices while the scheduled batch stays unchanged.
        self._staged_previous_batch_indices: list[int] | None = None
        self._staged_previous_pos_indices: list[int] | None = None
        self._step_input_gather: spec_step_copies.StepInputGather | None = (
            spec_step_copies.StepInputGather()
            if is_spec_decode and spec_step_copies.is_supported()
            else None
        )
        # Steady-state generation-only prepare cache (non-speculative overlap
        # decode). Holds the per-request lists that are invariant while the
        # scheduled generation batch keeps the same composition, plus a pinned
        # cached-token counter advanced by one per step (host-side bookkeeping
        # only; the device position buffer is advanced in place and this
        # buffer is never the source of an async H2D). Invalidated (set to
        # None) by every full prepare_inputs pass.
        self._steady_gen_cache: dict[str, Any] | None = None
        # Speculative counterpart of the cache above: the steady one-model MTP
        # decode prepare (steady_spec_prepare.py), built by
        # attach_cuda_graph_runners when it applies to this engine.
        self._steady_mtp: SteadyMtpPrepare | None = None
        # Log cached prefixes in model-input sequence order when enabled.
        self.log_cached_kv_tokens_per_req = (
            os.getenv("TLLM_LOG_CACHED_KV_TOKENS_PER_REQ", "0") == "1"
        )

        spec_config = self._config.spec_config if self._config is not None else None
        self._drafter_takes_prompt_embeds = drafter_takes_prompt_embeds
        self._dspark_context_worker = dspark_context_worker
        self._dspark_confidence_enabled = bool(
            not self._dspark_context_worker
            and getattr(spec_config, "enable_confidence_scheduling", False)
        )
        self._dspark_trims_submitted_tokens = self._dspark_confidence_enabled
        self._dspark_device_windows = bool(
            self._dspark_trims_submitted_tokens
            and getattr(spec_config, "enable_fused_confidence_scheduler", False)
        )
        self._dspark_sps_cost_table = None
        self._dspark_exact_candidate_cells = ()
        self._dspark_exact_identity_words = (0,) * 8
        table_path = getattr(spec_config, "confidence_cost_table_path", None)
        if self._dspark_confidence_enabled and table_path:
            from tensorrt_llm._torch.speculative.dspark_planner import (
                CostTableSetup,
                load_runtime_sps_cost_table,
            )
            from tensorrt_llm.version import __version__ as trtllm_version

            dspark_config: DSparkDecodingConfig = spec_config
            self._dspark_sps_cost_table = load_runtime_sps_cost_table(
                table_path,
                graph_batch_sizes=self._config.cuda_graph_batch_sizes,
                max_draft_len=int(dspark_config.max_draft_len),
                minimum_predicted_gain=float(dspark_config.confidence_min_predicted_gain),
                live_setup=CostTableSetup(
                    gpu=torch.cuda.get_device_name(self._buffers.input_ids_cuda.device),
                    world_size=int(self.mapping.world_size),
                    tensor_parallel_size=int(self.mapping.tp_size),
                    moe_expert_parallel_size=int(self.mapping.moe_ep_size),
                    enable_attention_dp=bool(self._config.enable_attention_dp),
                    tensorrt_llm_version=trtllm_version,
                ),
            )
            self._dspark_exact_candidate_cells = self._dspark_sps_cost_table.candidate_cells()
            self._dspark_exact_identity_words = (
                self._dspark_sps_cost_table.collective_identity_words
            )
        self.previous_request_ids = []
        self.previous_verify_lens = [] if self._dspark_trims_submitted_tokens else None
        self.has_previous_device_draft = False
        self._host_uploader = host_uploader
        # Overlap-scheduled speculative steps stage their inputs in one launch;
        # MRoPE, helix, ragged verification and a model's own step fold keep the
        # per-buffer copies.
        if self.runtime_hooks.spec_step_fold is None:
            self._spec_overlap_staging = (
                host_uploader is not None
                and config.is_spec_decode
                and not config.disable_overlap_scheduler
                and not config.use_mrope
                and not self._dspark_trims_submitted_tokens
                and not mapping.has_cp_helix()
            )

    def _new_extra_inputs(self) -> ExtraInputsCollector:
        """Return the collector of this pass's model inputs beyond the decoder's own."""
        return _NO_EXTRA_INPUTS

    def _prepare_inputs_fast_path(
        self,
        scheduled_requests: ScheduledRequests,
        kv_cache_manager: KVCacheManager | KVCacheManagerV2,
        attn_metadata: AttentionMetadata,
        new_tokens_device: torch.Tensor | None,
        next_draft_tokens_device: torch.Tensor | None,
        resource_manager: ResourceManager | None,
        *,
        promoted_context_request_ids: frozenset[int],
        enable_spec_decode: bool,
    ) -> PreparedInputs | None:
        """Return the prepared inputs when a specialized path prepares the batch."""
        return None

    def pad_batch_seed_mrope_delta_cache(self, padded_requests: ScheduledRequests) -> None:
        if not self._config.use_mrope or padded_requests.num_generation_requests == 0:
            return

        mrope_deltas = self._buffers.mrope_deltas
        if mrope_deltas is None:
            # The host builds the MRoPE positions from each delta, so marking the slot is
            # enough for the request to replay a CUDA graph.
            for request in padded_requests.generation_requests:
                if (
                    request.py_seq_slot is not None
                    and not request.is_dummy
                    and self._decode_mrope_position_delta(request) is not None
                ):
                    request.py_mrope_delta_cache_slot = request.py_seq_slot
            return

        mrope_seed_seq_slots = []
        mrope_seed_deltas = []
        mrope_seed_requests = []
        for request in padded_requests.generation_requests:
            if (
                request.py_seq_slot is None
                or request.is_dummy
                or getattr(request, "py_mrope_delta_cache_slot", None) == request.py_seq_slot
            ):
                continue
            mrope_position_delta = getattr(request, "py_mrope_position_delta", None)
            if mrope_position_delta is None and request.py_multimodal_data:
                mrope_config = request.py_multimodal_data.get("mrope_config")
                if mrope_config is not None:
                    mrope_position_delta = mrope_config.get("mrope_position_deltas")
            if mrope_position_delta is None:
                continue
            if mrope_position_delta.device.type == "cpu":
                mrope_position_delta = maybe_pin_memory(mrope_position_delta).to(
                    device="cuda", dtype=torch.int32, non_blocking=True
                )
            elif mrope_position_delta.dtype != torch.int32:
                mrope_position_delta = mrope_position_delta.to(dtype=torch.int32)
            request.py_mrope_position_delta = mrope_position_delta
            mrope_seed_seq_slots.append(request.py_seq_slot)
            mrope_seed_deltas.append(mrope_position_delta.reshape(1))
            mrope_seed_requests.append(request)

        if not mrope_seed_seq_slots:
            return

        mrope_seed_seq_slots_tensor = torch.tensor(
            mrope_seed_seq_slots, dtype=torch.long, pin_memory=prefer_pinned()
        ).to(device="cuda", non_blocking=True)
        mrope_seed_deltas_tensor = torch.cat(mrope_seed_deltas, dim=0)
        mrope_deltas.index_copy_(
            0,
            mrope_seed_seq_slots_tensor,
            mrope_seed_deltas_tensor.to(dtype=mrope_deltas.dtype),
        )
        for request in mrope_seed_requests:
            request.py_mrope_delta_cache_slot = request.py_seq_slot

    def _should_use_full_generation_page_table(
        self, spec_config: DecodingBaseConfig | None, attn_metadata: AttentionMetadata
    ) -> bool:
        """Return whether overlap decode needs every reserved generation page."""
        return uses_full_generation_page_table(
            self._config.disable_overlap_scheduler, spec_config, attn_metadata
        )

    def replays_final_windows_only(self) -> bool:
        """Whether bounded decoder replay may keep only each prompt's final window: no prefill
        graph that expects every chunk's decoder history can run a context chunk. Breakable
        prefill graphs are captured only for forwards without a replay plan."""
        backend = self._config.prefill_cuda_graph_backend
        if backend == PrefillCudaGraphBackend.DISABLED:
            return True
        runner = self.breakable_cuda_graph_runner
        return backend == PrefillCudaGraphBackend.BREAKABLE and (
            runner is None or not runner.captured_num_tokens
        )

    def _get_all_rank_num_tokens_and_spec_counts(
        self,
        attn_metadata: AttentionMetadata,
        spec_metadata: SpecMetadata,
        contexts: int | None = None,
    ) -> tuple[list[int] | None, list[list[int]] | None]:
        """Exchange the attention and speculative per-rank counts in a single
        collective instead of one collective each.

        The spec token count is derived via ``SpecMetadata.dp_num_tokens``
        because this collective runs *before* ``spec_metadata.prepare()``
        rewrites ``num_tokens`` into the same shape (the attention count it
        shares the collective with is consumed earlier, by padding selection).
        Both read the same fields, so callers must have set
        ``spec_metadata.num_tokens``, ``num_generations`` and ``seq_lens`` for
        this batch before calling this. ``num_generations`` counts every
        generation request, CUDA-graph dummies included.

        The step's draft length rides along: each rank picks it from its own
        batch, and a drafter that crosses a cross-rank barrier has to know
        whether any peer drafts this step. With ``contexts`` (this rank's
        context requests, ``_step_context_count``) one more column of the same
        exchange gives every rank's, ``step_contexts``.
        """
        if not self._config.enable_attention_dp:
            return None, None
        spec_counts = (
            spec_metadata.dp_num_tokens(),
            len(spec_metadata.seq_lens),
            spec_metadata.num_generations,
            spec_metadata.runtime_draft_len,
        )
        extra = () if contexts is None else (int(contexts),)
        if self.mapping.cp_size > 1 and not self.mapping.has_cp_helix():
            # attn counts span TP only while spec counts span TP*CP; keep the
            # two exchanges separate.
            gathered = self.dist.tp_cp_allgather_int64([*spec_counts, *extra])
            cols = gathered.T.tolist()
            if extra:
                self.step_contexts = cols.pop()
            return (
                get_all_rank_num_tokens(
                    attn_metadata,
                    enable_attention_dp=self._config.enable_attention_dp,
                    mapping=self.mapping,
                    dist=self.dist,
                ),
                cols,
            )
        counts = get_adp_token_counts(attn_metadata)
        if self.mapping.has_cp_helix():
            counts = [math.ceil(count / self.mapping.cp_size) for count in counts]
        runner = self.cuda_graph_runner
        replay_key = (
            runner.take_agreed_replay_key(attn_metadata)
            if runner is not None and self.mapping.cp_size == 1
            else None
        )
        if replay_key is None:
            gathered = self.dist.tp_cp_allgather_int64([*counts, *spec_counts, *extra])
            cols = gathered.T.tolist()
        else:
            # Every rank replays a graph of the agreed size, which fixes these counts.
            # The key uses the physical draft buffer: PARD's 2K-1 entries
            # correspond to logical draft length K and 2K tokens per step.
            if (
                counts[0] != runner.graph_num_tokens(replay_key)
                or spec_counts[1:3] != (replay_key.batch_size, replay_key.batch_size)
                or spec_metadata.runtime_tokens_per_gen_step - 1 != replay_key.draft_len
            ):
                raise RuntimeError(
                    f"Attention-DP counts {counts}, {spec_counts} do not match the agreed "
                    f"CUDA graph {replay_key}"
                )
            # No rank runs a context request in that graph, promoted or not.
            cols = [[value] * self.mapping.tp_size for value in (*counts, *spec_counts, *extra)]
        if extra:
            self.step_contexts = cols.pop()
        return (set_adp_token_counts(attn_metadata, cols[: len(counts)]), cols[len(counts) :])

    def record_cached_kv_tokens_per_req(
        self,
        num_cached_tokens_per_seq: Sequence[int],
        request_groups: Sequence[tuple[Sequence[LlmRequest], int]] = (),
    ) -> None:
        """Log post-prepare (backend-adjusted) counts in packed order, retaining
        ADP dummies to match num_scheduled_requests at beam width one and
        separating CUDA graph padding.
        """
        counts = []
        if request_groups:
            offset = 0
            for requests, rows_per_request in request_groups:
                for request in requests:
                    end = offset + rows_per_request
                    if not request.is_cuda_graph_dummy:
                        counts.extend(num_cached_tokens_per_seq[offset:end])
                    offset = end
            assert offset == len(num_cached_tokens_per_seq)
        else:
            counts = list(num_cached_tokens_per_seq)
        self.iter_states["cached_kv_tokens_per_req"] = counts
        self.iter_states["cached_kv_tokens_cuda_graph_padding"] = sum(
            num_cached_tokens_per_seq
        ) - sum(counts)

    def _publish_moe_graph_padding(self, num_tokens: int, padded_num_tokens: int) -> None:
        self.moe_graph_padding = None
        mask = getattr(self, "_moe_row_is_padding_cuda", None)
        if (
            mask is None
            or not get_per_request_prefill_cuda_graph_flag()
            or self._config.prefill_cuda_graph_backend != PrefillCudaGraphBackend.BREAKABLE
        ):
            return
        if num_tokens < 0 or num_tokens > padded_num_tokens or padded_num_tokens > mask.shape[0]:
            raise ValueError(
                f"Invalid BCG padding bounds: num_tokens={num_tokens}, "
                f"padded_num_tokens={padded_num_tokens}, mask_capacity={mask.shape[0]}"
            )
        # Exact bucket hits also publish the mask so capture records the trim.
        if num_tokens > 0:
            mask[:num_tokens].fill_(False)
        if padded_num_tokens > num_tokens:
            mask[num_tokens:padded_num_tokens].fill_(True)
        self.moe_graph_padding = mask[:padded_num_tokens]

    def pad_tokens(
        self,
        attn_metadata: AttentionMetadata,
        num_tokens: int,
        num_contexts: int,
        attn_all_rank_num_tokens: list[int] | None = None,
        *,
        allow_prefill_cuda_graph: bool = True,
    ) -> int:
        """Pad the batch to the token count its graph or attention-DP peers need.

        Zeroes the padded input rows and returns the token count the model runs on.
        """
        if attn_all_rank_num_tokens is None:
            attn_all_rank_num_tokens = self._exchange_token_counts(attn_metadata, num_contexts)
        prefill_cuda_graph_num_tokens = self._config.prefill_cuda_graph_num_tokens
        breakable_runner = self.breakable_cuda_graph_runner
        if breakable_runner is not None and not (
            breakable_runner.is_capturing or breakable_runner.is_warming_up
        ):
            # Pad only to a bucket that replays; any other batch runs eagerly
            # at its real token count. Every TP rank captures the same buckets.
            prefill_cuda_graph_num_tokens = breakable_runner.captured_num_tokens
        return pad_input_tokens(
            attn_metadata,
            num_tokens,
            num_contexts,
            attn_all_rank_num_tokens,
            input_ids=self._buffers.input_ids_cuda,
            position_ids=self._position_ids_buffer(),
            dist=self.dist,
            enable_attention_dp=self._config.enable_attention_dp,
            prefill_cuda_graph_backend=(
                self._config.prefill_cuda_graph_backend
                if allow_prefill_cuda_graph
                else PrefillCudaGraphBackend.DISABLED
            ),
            prefill_cuda_graph_num_tokens=prefill_cuda_graph_num_tokens,
        )

    def _exchange_token_counts(
        self, attn_metadata: AttentionMetadata, num_contexts: int
    ) -> list[int] | None:
        """Every attention-DP rank's token counts (None without attention DP); with
        ``gathers_step_contexts`` the same exchange gives every rank's context requests
        (``step_contexts``), ``num_contexts`` being this rank's."""
        counts, contexts = get_all_rank_num_tokens_and_contexts(
            attn_metadata,
            self._step_context_count(num_contexts),
            enable_attention_dp=self._config.enable_attention_dp,
            mapping=self.mapping,
            dist=self.dist,
        )
        if contexts is not None:
            self.step_contexts = contexts
        return counts

    def _step_context_count(self, num_contexts: int) -> int | None:
        """This rank's context requests for the exchange that gives ``step_contexts``, or None
        without it: the ``num_contexts`` of the batch the forward runs and the final one-token
        contexts promoted into its decode graph, which run as decode rows but remain context
        requests of the step."""
        if not self.gathers_step_contexts:
            return None
        return int(num_contexts) + self.promoted_contexts

    def model_inputs(
        self,
        attn_metadata: AttentionMetadata,
        resource_manager: ResourceManager | None,
        num_tokens: int,
        multimodal_params: list[MultimodalParams],
    ) -> dict[str, Any]:
        """Return the model inputs over the first ``num_tokens`` buffer rows."""
        return token_model_inputs(
            attn_metadata,
            resource_manager,
            input_ids=self._buffers.input_ids_cuda,
            position_ids=self._position_ids_buffer(),
            num_tokens=num_tokens,
            multimodal_params=multimodal_params,
        )

    def _position_ids_buffer(self) -> torch.Tensor:
        # MRoPE models always use the (3,1,N) layout.
        if self._config.use_mrope:
            return self._buffers.mrope_position_ids_cuda
        return self._buffers.position_ids_cuda

    def _can_use_steady_gen_fast_prepare(
        self,
        scheduled_requests: ScheduledRequests,
        new_tokens_device: torch.Tensor | None,
        next_draft_tokens_device: torch.Tensor | None,
        spec_metadata: SpecMetadata | None,
        is_dummy: bool,
    ) -> bool:
        """Check whether the cached steady-state generation prepare applies.

        The cache is only recorded by a full prepare_inputs pass whose
        batch consisted of generation requests that all had a previous
        overlap-scheduler tensor, optionally followed by CUDA-graph padding
        dummies (see the recording site), so the per-step check only needs
        to confirm the dynamic conditions: still a generation-only batch
        with the exact same requests (dummies included) in the same order.
        """
        cache = self._steady_gen_cache
        if cache is None or is_dummy:
            return False
        if (
            new_tokens_device is None
            or next_draft_tokens_device is not None
            or spec_metadata is not None
        ):
            return False
        if scheduled_requests.num_context_requests > 0:
            return False
        generation_requests = scheduled_requests.generation_requests
        if len(generation_requests) != cache["num_requests"]:
            return False
        return cache["request_ids"] == [request.py_request_id for request in generation_requests]

    @nvtx_range("_apply_steady_gen_fast_prepare")
    def _apply_steady_gen_fast_prepare(
        self,
        kv_cache_manager: KVCacheManager | KVCacheManagerV2,
        attn_metadata: AttentionMetadata,
        new_tensors_device: SampleStateTensors,
        resource_manager: ResourceManager | None,
    ) -> PreparedInputs:
        """Prepare inputs for an unchanged generation-only batch.

        Every real request advanced by exactly one committed token since the
        last prepare, so instead of re-walking the batch in Python this
        advances the cached positions in place (device position buffer plus a
        pinned host counter), reuses the seq-slot buffer already on device,
        and refreshes only the per-step metadata. CUDA-graph padding dummies
        (the batch tail, ``[num_real:]``) keep their positions and input rows
        untouched, exactly as the full pass leaves them. For mrope models
        (recorded only for batches with no actual mrope work) the (3,1,N)
        broadcast buffer the model reads is the one advanced.

        When ``attn_metadata`` is the very object the recording pass
        prepared, its state is advanced in place
        (``prepare_steady_gen_step``): kv lengths +1, and the KV block table
        re-staged only when a real request starts a new block this step.
        Any other metadata object gets the full field assignment and
        ``prepare()``.
        """
        cache = self._steady_gen_cache
        num_requests = cache["num_requests"]
        num_real = cache["num_real"]

        # Positions and cached-token counts are the same values in this
        # regime; advance both by one for the real requests. The device-side
        # position buffer is advanced in place: it still holds the previous
        # step's positions because only prepare_inputs writes it and the cache
        # validity invariant guarantees the previous pass wrote these same
        # rows. This avoids reusing a mutated pinned buffer as the source of
        # an async H2D whose previous-step copy may still be pending under the
        # overlap scheduler (the nvbug 6293536 hazard class; see
        # KVCacheManager._stage_block_offsets_for_copy). The pinned buffer is
        # host-side bookkeeping only.
        use_mrope = cache["use_mrope"]
        positions = self._buffers.steady_gen_positions_pinned[:num_requests]
        positions[:num_real].add_(1)
        if use_mrope:
            # Text-only batch on an mrope model: the recording pass broadcast
            # the scalar positions onto all three axes of the (3,1,N) buffer,
            # which is what the model (and any captured CUDA graph) reads, so
            # advance it in place. position_ids_cuda is reseeded by the next
            # full pass.
            self._buffers.mrope_position_ids_cuda[:, :, :num_real].add_(1)
        else:
            self._buffers.position_ids_cuda[:num_real].add_(1)
        num_cached_tokens_per_seq = positions.tolist()

        # Gather this step's input tokens from the previous iteration's device
        # sample buffer; the seq-slot indices in previous_batch_indices_cuda
        # are unchanged since the last full pass. Dummy rows keep whatever the
        # full pass left there (their outputs are discarded).
        previous_slots = self._buffers.previous_batch_indices_cuda[:num_real]
        torch.index_select(
            new_tensors_device.new_tokens[0, :, : self._config.max_beam_width],
            0,
            previous_slots,
            out=self._buffers.input_ids_cuda[: num_real * self._config.max_beam_width].view(
                num_real, self._config.max_beam_width
            ),
        )

        kv_cache_params = KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=num_cached_tokens_per_seq,
            num_extra_kv_tokens=get_num_extra_kv_tokens(None),
        )
        if attn_metadata is cache["attn_metadata"]:
            # Same object the recording pass prepared for this layout: the
            # request ids, prompt lengths, seq lens, request types and block
            # table are still in place; only the kv lengths move. A request
            # whose new position is a block multiple starts a new KV block
            # this step, so the block table must be re-staged then.
            attn_metadata.kv_cache_params = kv_cache_params
            tokens_per_block = cache["tokens_per_block"]
            refresh_block_offsets = tokens_per_block is None or any(
                pos % tokens_per_block == 0 for pos in num_cached_tokens_per_seq[:num_real]
            )
            with nvtx_range("steady_gen_metadata_prepare"):
                attn_metadata.prepare_steady_gen_step(
                    num_real, refresh_block_offsets=refresh_block_offsets
                )
        else:
            # The recorded object is now one step behind: never advance it in
            # place again; a full pass re-records.
            cache["attn_metadata"] = None
            if not attn_metadata.is_cuda_graph:
                attn_metadata.seq_lens = cache["seq_lens_ones"]
            attn_metadata.beam_width = 1
            attn_metadata.request_ids = cache["request_ids"]
            attn_metadata.prompt_lens = cache["prompt_lens"]
            attn_metadata.num_contexts = 0
            attn_metadata.num_chunked_ctx_requests = 0
            attn_metadata.kv_cache_params = kv_cache_params
            attn_metadata.kv_cache_manager = kv_cache_manager
            with nvtx_range("steady_gen_metadata_prepare"):
                attn_metadata.prepare()

        virtual_num_tokens = self.pad_tokens(attn_metadata, num_requests, 0)

        self.iter_states["num_ctx_requests"] = 0
        self.iter_states["num_ctx_tokens"] = 0
        self.iter_states["num_generation_tokens"] = num_requests
        self.iter_states["cached_kv_tokens"] = sum(num_cached_tokens_per_seq)
        if self.log_cached_kv_tokens_per_req:
            self.record_cached_kv_tokens_per_req(num_cached_tokens_per_seq)

        return PreparedInputs(
            self.model_inputs(attn_metadata, resource_manager, virtual_num_tokens, [])
        )

    def attach_cuda_graph_runners(
        self,
        cuda_graph_runner: CUDAGraphRunner | None,
        breakable_cuda_graph_runner: BreakableCUDAGraphRunner | None,
    ) -> None:
        """Take the runner's CUDA graph runners (built after this preparer, which they read).

        Also builds the steady one-model MTP decode prepare where the conditions below allow it.
        """
        self.cuda_graph_runner = cuda_graph_runner
        self.breakable_cuda_graph_runner = breakable_cuda_graph_runner
        spec_config = self._config.spec_config
        if (
            cuda_graph_runner is not None
            and cuda_graph_runner.enabled
            and spec_config is not None
            and self._config.is_spec_decode
            and (
                self._config.steady_decode_prepare
                or (self._config.spec_decode_fast_paths and not self._config.enable_attention_dp)
            )
            and spec_config.spec_dec_mode.use_one_engine()
            and spec_config.is_linear_tree
            and not self._config.disable_overlap_scheduler
            and not self.use_beam_search
            and self._config.max_beam_width == 1
            and self._steady_gen_cache_supported
            and not self.mapping.has_cp_helix()
            and not self._dspark_trims_submitted_tokens
        ):
            stage_rng = False
            if self.runtime_hooks.pack_spec_rng_uploads or self.runtime_hooks.steady_stage_rng:
                stage_rng = True
            numa_local_pinned_buffers = False
            if self.runtime_hooks.numa_local_pinned_buffers:
                numa_local_pinned_buffers = True
            slab_args = False
            if self.runtime_hooks.steady_stage_slab_args:
                slab_args = True
            admit_onehot = False
            if self.runtime_hooks.steady_onehot_admission:
                admit_onehot = True
            graph_widths = ()
            if self._config.steady_decode_prepare and spec_config.draft_len_schedule:
                mapping = cuda_graph_runner.dynamic_draft_len_mapping or {}
                graph_widths = tuple(
                    self.get_runtime_tokens_per_gen_step(k)
                    for k in sorted(set(mapping.values()))
                    if k > 0
                )
            self._steady_mtp = SteadyMtpPrepare(
                graph_tokens_per_step=graph_widths,
                max_batch_size=self._config.max_batch_size,
                max_num_tokens=self._config.max_num_tokens,
                max_tokens_per_step=self.get_runtime_tokens_per_gen_step(
                    self._config.max_draft_len
                ),
                use_mrope=self._config.use_mrope,
                has_static_inputs=True,
                graph_runner=(
                    cuda_graph_runner
                    if steady_glue_enabled(self._config.enable_attention_dp)
                    else None
                ),
                steady_decode_prepare=self._config.steady_decode_prepare,
                stage_rng=stage_rng,
                slab_args=slab_args,
                numa_local_pinned_buffers=numa_local_pinned_buffers,
                admit_onehot=admit_onehot,
            )

    @property
    def steady_decode_prepare_enabled(self) -> bool:
        """Whether this preparer built the opted-in, loads-first steady path."""
        steady = self._steady_mtp
        return steady is not None and steady.steady_decode_prepare

    def _steady_mtp_fast_prepare_mode(
        self,
        steady_mtp: SteadyMtpPrepare | None,
        scheduled_requests: ScheduledRequests,
        attn_metadata: AttentionMetadata,
        spec_metadata: SpecMetadata | None,
        new_tensors_device: SampleStateTensors | None,
        promoted_context_request_ids: frozenset[int],
        runtime_draft_len: int,
        is_dummy: bool,
    ) -> Literal["steady", "admit"] | DynamicBatch | None:
        """Check whether the recorded steady one-model MTP decode prepare applies.

        A full pass records a generation batch when all requests verify device drafts or all start on this worker.
        Return "steady" for unchanged requests and slots, or "admit" for a full admission with unchanged padding.
        Return a DynamicBatch for compatible changes in the same graph bucket. Otherwise return None.
        """
        if (
            steady_mtp is None
            or steady_mtp.record is None
            or is_dummy
            or promoted_context_request_ids
            or spec_metadata is None
            or scheduled_requests.num_context_requests
        ):
            return None
        requests = scheduled_requests.generation_requests
        if steady_mtp.matches(
            requests, attn_metadata, spec_metadata, new_tensors_device, runtime_draft_len
        ):
            return "steady"
        if self._config.steady_decode_prepare and steady_mtp.admits(
            requests, attn_metadata, spec_metadata, runtime_draft_len
        ):
            return "admit"
        return steady_mtp.matches_dynamic(
            requests, attn_metadata, spec_metadata, new_tensors_device, runtime_draft_len
        )

    @nvtx_range("_apply_steady_mtp_fast_prepare")
    def _apply_steady_mtp_fast_prepare(
        self,
        steady_mtp: SteadyMtpPrepare,
        scheduled_requests: ScheduledRequests,
        kv_cache_manager: KVCacheManager | KVCacheManagerV2,
        attn_metadata: AttentionMetadata,
        spec_metadata: SpecMetadata,
        new_tensors_device: SampleStateTensorsSpec,
        resource_manager: ResourceManager | None,
        runtime_draft_len: int,
        gather_context_logits: bool,
        admit: bool = False,
        dynamic: DynamicBatch | None = None,
    ) -> PreparedInputs:
        """Prepare a recorded MTP batch, a full admission or a dynamic update in its graph bucket.

        The speculative counterpart of _apply_steady_gen_fast_prepare: one
        kernel writes the device inputs the full pass writes (see
        steady_spec_prepare.py), the host metadata comes from the record, and
        the opted-in path reuses the full pass's padding, count exchange and
        speculative metadata steps. The existing fast path for an unchanged
        batch without attention DP can use the recorded counts directly.
        """
        record = steady_mtp.record
        requests = scheduled_requests.generation_requests
        use_full_prepare = (
            steady_mtp.steady_decode_prepare or self.breakable_cuda_graph_runner is not None
        )
        padding_gen_slots = []
        if admit:
            steady_mtp.admit(requests)
            for request in requests:
                request.py_batch_idx = request.py_seq_slot
            if steady_mtp.admit_onehot:
                # Drafts this worker did not make have no stored distribution: _build_inputs writes one-hot rows.
                for request in requests[: len(record.slots)]:
                    _consume_onehot_slot(request, padding_gen_slots)
        elif dynamic is not None:
            steady_mtp.update_dynamic(requests, dynamic)
            for request in requests[: dynamic.num_new]:
                _consume_onehot_slot(request, padding_gen_slots)
                request.py_batch_idx = request.py_seq_slot
        elif record.has_placeholder_drafts:
            # All rows now verify device drafts. Update the captured mask once per batch.
            assert spec_metadata.real_draft_rows is not None
            spec_metadata.real_draft_rows[: len(requests)].fill_(True)
            if spec_metadata.draft_prob_lens is not None:
                # Repeated graph padding rows keep the zero probability length from the full pass.
                spec_metadata.draft_prob_lens[: len(record.slots)].fill_(runtime_draft_len)
            record.has_placeholder_drafts = False
        rng_state = None
        rng_rows = steady_mtp.rng_rows()
        if rng_rows is not None:
            # Populate the sampling parameters before staging, so that the staging kernel writes this step's
            # Philox state from the host's values instead of four uploads on the stream after it.
            rng_state = spec_metadata.populate_sampling_params_for_one_model(
                scheduled_requests.all_requests(), defer_rng_rows=rng_rows
            )
        (num_cached_tokens_per_seq, kv_lens, static_inputs_staged, host_positions, glue) = (
            steady_mtp.stage(
                requests,
                new_tensors_device,
                self._buffers,
                attn_metadata,
                from_host=admit,
                dynamic=dynamic,
                copy_host_positions=use_full_prepare,
                rng_state=rng_state,
                rng_buffers=(
                    (
                        spec_metadata.request_seeds,
                        spec_metadata.request_offsets,
                        spec_metadata.seeds,
                        spec_metadata.offsets,
                    )
                    if rng_state is not None
                    else None
                ),
            )
        )
        if not admit and steady_mtp.steady_decode_prepare:
            # The kernel wrote the previous slots, which a recorded first step or an admission
            # never uploaded.
            self._staged_previous_batch_indices = None
            self._staged_previous_pos_indices = None

        attn_metadata.beam_width = 1
        attn_metadata.request_ids = (
            list(record.request_ids) if use_full_prepare else record.request_ids
        )
        attn_metadata.prompt_lens = record.prompt_lengths
        attn_metadata.num_contexts = 0
        attn_metadata.csa2_remote_tail_mode = None
        attn_metadata.csa2_remote_tail_starts = []
        attn_metadata.num_chunked_ctx_requests = 0
        attn_metadata.kv_cache_params = KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=num_cached_tokens_per_seq,
            num_extra_kv_tokens=record.num_extra_kv_tokens,
            use_full_generation_page_table=record.use_full_generation_page_table,
        )
        attn_metadata.kv_cache_manager = kv_cache_manager
        if steady_mtp.steady_decode_prepare:
            prepare_context_replay = getattr(attn_metadata, "prepare_context_replay", None)
            if prepare_context_replay is not None:
                prepare_context_replay(
                    scheduled_requests.context_requests,
                    allow_final_window=self.replays_final_windows_only(),
                )
        with nvtx_range("steady_mtp_metadata_prepare"):
            steady_mtp.prepare_attention(
                attn_metadata, kv_lens, batch_changed=admit or dynamic is not None
            )

        if not use_full_prepare:
            inputs = self._build_unchanged_mtp_inputs(
                record,
                scheduled_requests,
                attn_metadata,
                spec_metadata,
                resource_manager,
                num_cached_tokens_per_seq,
                sampling_populated=rng_rows is not None,
            )
            return PreparedInputs(
                inputs,
                runtime_draft_len=runtime_draft_len,
                static_inputs_staged=static_inputs_staged,
                pre_replay_staged=glue,
            )

        step = record.step_inputs
        host = HostInputs(
            use_mrope=self._config.use_mrope,
            mrope_dummy_seq_slot=step.mrope_dummy_seq_slot,
            extra_inputs=_NO_EXTRA_INPUTS,
            context_prompt_lookahead=[] if step.context_prompt_lookahead else None,
            lists=HostLists(
                sequence_lengths=list(record.sequence_lengths),
                request_ids=list(record.request_ids),
                draft_lens=step.draft_lens,
                padding_gen_slots=padding_gen_slots,
                gather_ids=step.gather_ids,
                num_cached_tokens_per_seq=num_cached_tokens_per_seq,
                extend_requests=requests,
            ),
        )
        if (admit or dynamic is not None) and self._mark_real_drafts:
            assert self._config.spec_config is not None
            self._mark_real_draft_rows(
                host, scheduled_requests, self._config.spec_config, runtime_draft_len
            )
            record.has_placeholder_drafts = not all(host.lists.real_draft_rows)
        host.total_num_tokens = len(requests) * record.tokens_per_step
        assert host_positions is not None
        host.host_position_ids = torch.from_numpy(host_positions)
        host.runtime_draft_len = runtime_draft_len
        self._pad_inputs(
            host,
            scheduled_requests,
            attn_metadata,
            spec_metadata,
            gather_context_logits,
            is_dummy=False,
        )
        inputs = self._build_inputs(
            host,
            scheduled_requests,
            attn_metadata,
            spec_metadata,
            resource_manager,
            {},
            None,
            runtime_draft_len,
            sampling_populated=rng_rows is not None,
        )
        self._record_iter_states(host, scheduled_requests)
        if admit or dynamic is not None:
            # Keep the same predecessor state as a full pass.
            self.previous_request_ids = list(record.request_ids)
        self.has_previous_device_draft = (
            isinstance(new_tensors_device, SampleStateTensorsSpec)
            and new_tensors_device.next_draft_tokens is not None
        )
        self._dspark_prev_covers_batch = not admit and (dynamic is None or not dynamic.num_new)
        return PreparedInputs(
            inputs,
            runtime_draft_len=runtime_draft_len,
            static_inputs_staged=static_inputs_staged,
            pre_replay_staged=glue,
        )

    def _build_unchanged_mtp_inputs(
        self,
        record: SteadyMtpRecord,
        scheduled_requests: ScheduledRequests,
        attn_metadata: AttentionMetadata,
        spec_metadata: SpecMetadata,
        resource_manager: ResourceManager | None,
        num_cached_tokens_per_seq: list[int],
        *,
        sampling_populated: bool,
    ) -> dict[str, Any]:
        # The record covers only real generation requests verifying a full row of device drafts.
        num_requests = len(record.request_ids)
        num_tokens = num_requests * record.tokens_per_step
        virtual_num_tokens = self.pad_tokens(attn_metadata, num_tokens, 0)
        spec_metadata.num_tokens = num_tokens
        spec_metadata.num_generations = scheduled_requests.num_generation_requests
        spec_metadata.seq_lens = record.sequence_lengths
        spec_metadata.draft_tokens = self._buffers.draft_tokens_cuda[: num_tokens - num_requests]
        spec_metadata.request_ids = record.request_ids
        spec_metadata.paused_in_place_ids = scheduled_requests.paused_in_place_ids
        spec_metadata.gather_ids = self._buffers.gather_ids_cuda[:num_tokens]
        spec_metadata.host_position_ids = None
        if not sampling_populated:
            spec_metadata.populate_sampling_params_for_one_model(scheduled_requests.all_requests())
        spec_metadata.prepare()

        inputs = self.model_inputs(attn_metadata, resource_manager, virtual_num_tokens, [])
        inputs["spec_metadata"] = spec_metadata
        self.iter_states["num_ctx_requests"] = 0
        self.iter_states["num_ctx_tokens"] = 0
        self.iter_states["num_generation_tokens"] = num_tokens
        self.iter_states["cached_kv_tokens"] = sum(num_cached_tokens_per_seq)
        if self.log_cached_kv_tokens_per_req:
            self.record_cached_kv_tokens_per_req(num_cached_tokens_per_seq)
        return inputs

    def _build_multimodal_data_for_llm(
        self,
        request: LlmRequest,
        runtime: MultimodalRuntimeData | None = None,
    ) -> dict[str, Any] | None:
        """Attach this forward's item outputs or rows of precomputed embeddings."""
        if self._mm_item_scheduler is not None:
            return self._mm_item_scheduler.build_multimodal_data_for_llm(request, runtime)
        if self._slices_attached_embeddings and self.model.slices_attached_embeddings:
            return slice_attached_embedding(request.py_multimodal_data, runtime)
        return request.py_multimodal_data

    @nvtx_range("_prepare_inputs")
    @record_workflow_scope("trtllm::prepare_inputs")
    def prepare_inputs(
        self,
        scheduled_requests: ScheduledRequests,
        kv_cache_manager: KVCacheManager | KVCacheManagerV2,
        attn_metadata: AttentionMetadata,
        spec_metadata: SpecMetadata | None = None,
        new_tensors_device: SampleStateTensors | None = None,
        cache_indirection_buffer: torch.Tensor | None = None,
        resource_manager: ResourceManager | None = None,
        maybe_graph: bool = False,
        promoted_context_request_ids: frozenset[int] = frozenset(),
        use_lora_graph: bool = False,
        *,
        enable_spec_decode: bool,
        runtime_draft_len: int,
        is_dummy: bool,
        trtllm_gen_jit_warmup: bool = False,
        gather_context_logits: bool = False,
    ) -> PreparedInputs:
        """Prepare decoder model inputs for one step.

        A fast path reuses earlier state when the batch allows it. Otherwise
        every request is packed on the host, copied into the persistent
        buffers, and the attention and speculative metadata are prepared.
        """
        self.step_contexts = None
        self.promoted_contexts = len(promoted_context_request_ids)
        set_per_request_prefill_cuda_graph_flag(False)
        self.moe_graph_padding = None
        if spec_metadata is not None:
            spec_metadata.is_warmup = is_dummy
        # A cp_type takes effect only with context parallelism on.
        if "cp_type" in self.mapping.cp_config and self.mapping.cp_size > 1:
            cp_type = self.mapping.cp_config["cp_type"]
            if cp_type not in (CpType.HELIX, CpType.ULYSSES):
                raise NotImplementedError(
                    f"Unsupported cp_type {getattr(cp_type, 'name', cp_type)}."
                )

        self._register_suffix_automaton_requests(scheduled_requests, resource_manager)

        # Outside capture, before any steady-input early return.
        prepare_request_inputs = getattr(self.model, "prepare_request_inputs", None)
        if prepare_request_inputs is not None:
            prepare_request_inputs(scheduled_requests, attn_metadata, promoted_context_request_ids)

        new_tokens_device, new_tokens_lens_device, next_draft_tokens_device = None, None, None
        stores_ready = None
        if new_tensors_device is not None:
            # speculative decoding cases: [batch, 1 + draft_len], others: [batch]
            new_tokens_device = new_tensors_device.new_tokens
            # When using overlap scheduler with speculative decoding, the target model's inputs
            # would be SampleStateTensorsSpec.
            if isinstance(new_tensors_device, SampleStateTensorsSpec):
                assert enable_spec_decode
                stores_ready = new_tensors_device.stores_ready
                new_tokens_lens_device = new_tensors_device.new_tokens_lens  # [batch]
                next_draft_tokens_device = (
                    new_tensors_device.next_draft_tokens
                )  # [batch, draft_len]

        # Must be before the update of py_batch_idx
        if self.guided_decoder is not None:
            # Prefill CUDA graphs capture only the decoder body; guided decoding runs after it.
            # _skip_inactive raises if a capture ever records guided work while inactive.
            if stores_ready is not None:
                # It copies the previous tokens out of the stores, which the sampler's side stream updates.
                current_cuda_stream().wait_event(stores_ready)
                stores_ready = None
            self.guided_decoder.add_batch(
                scheduled_requests,
                new_tokens=new_tokens_device,
                runtime_draft_len=runtime_draft_len,
                is_cuda_graph=maybe_graph,
            )

        spec_config = self._config.spec_config if enable_spec_decode else None
        runtime_draft_len = resolve_runtime_draft_len(spec_config, runtime_draft_len)

        # The fast paths below advance the previous step's metadata in place.
        # Metadata v2 runs prepare() on every step.
        uses_metadata_v2 = isinstance(attn_metadata, TrtllmCoreMetadata)
        steady_mtp = self._steady_mtp if enable_spec_decode and not uses_metadata_v2 else None
        if not enable_spec_decode and self._steady_mtp is not None:
            # A non-speculative step can overwrite the record's shared graph buffers.
            self._steady_mtp.invalidate()

        fast_inputs = (
            None
            if uses_metadata_v2
            else self._prepare_inputs_fast_path(
                scheduled_requests,
                kv_cache_manager,
                attn_metadata,
                new_tokens_device,
                next_draft_tokens_device,
                resource_manager,
                promoted_context_request_ids=promoted_context_request_ids,
                enable_spec_decode=enable_spec_decode,
            )
        )
        if fast_inputs is not None:
            return self._finish_prepared(
                fast_inputs, scheduled_requests, kv_cache_manager, runtime_draft_len
            )

        if (
            not uses_metadata_v2
            and not promoted_context_request_ids
            and self._can_use_steady_gen_fast_prepare(
                scheduled_requests,
                new_tokens_device,
                next_draft_tokens_device,
                spec_metadata,
                is_dummy,
            )
        ):
            return self._finish_prepared(
                self._apply_steady_gen_fast_prepare(
                    kv_cache_manager, attn_metadata, new_tensors_device, resource_manager
                ),
                scheduled_requests,
                kv_cache_manager,
                runtime_draft_len,
            )
        steady_mode = self._steady_mtp_fast_prepare_mode(
            steady_mtp,
            scheduled_requests,
            attn_metadata,
            spec_metadata,
            new_tensors_device,
            promoted_context_request_ids,
            runtime_draft_len,
            is_dummy,
        )
        if steady_mode is not None:
            return self._apply_steady_mtp_fast_prepare(
                steady_mtp,
                scheduled_requests,
                kv_cache_manager,
                attn_metadata,
                spec_metadata,
                new_tensors_device,
                resource_manager,
                runtime_draft_len,
                gather_context_logits,
                admit=steady_mode == "admit",
                dynamic=steady_mode if isinstance(steady_mode, DynamicBatch) else None,
            )
        if stores_ready is not None:
            # A full pass gathers from the stores, which the sampler's side stream updates.
            current_cuda_stream().wait_event(stores_ready)
        # Any full pass invalidates the steady-state caches; they are
        # re-recorded at the end of this pass when the batch qualifies.
        self._steady_gen_cache = None
        if steady_mtp is not None:
            steady_mtp.invalidate()

        host = HostInputs(
            use_mrope=self._config.use_mrope,
            mrope_dummy_seq_slot=self._config.num_seq_slots,
            extra_inputs=self._new_extra_inputs(),
            context_prompt_lookahead=(
                []
                if spec_metadata is not None
                and spec_metadata.context_prompt_lookahead_tokens is not None
                else None
            ),
            pack_draft_rows=self._drafter_takes_prompt_embeds and spec_metadata is not None,
        )
        host.locality_domain_reorder = locality_domain_forkjoin_enabled(kv_cache_manager)
        self._pack_context_requests(host, scheduled_requests)
        self._classify_generation_requests(
            host,
            scheduled_requests,
            promoted_context_request_ids,
            next_draft_tokens_device,
            enable_spec_decode,
        )
        if (
            self.runtime_hooks.dspark_context_draft
            and spec_config is not None
            and runtime_draft_len > 0
            and scheduled_requests.context_requests_last_chunk
        ):
            host.context_draft_ids = self._context_draft_ids(scheduled_requests)
        if self._mark_real_drafts and spec_config is not None:
            self._mark_real_draft_rows(
                host, scheduled_requests, spec_config, runtime_draft_len, host.context_draft_ids
            )
        self._prepare_helix_state(host, kv_cache_manager)

        if not self._config.disable_overlap_scheduler and spec_config is not None:
            assert spec_config.spec_dec_mode.support_overlap_scheduler(), (
                f"{spec_config.decoding_type} does not support overlap scheduler"
            )

        runtime_tokens_per_gen_step = self.get_runtime_tokens_per_gen_step(runtime_draft_len)
        self._pack_extend_requests(
            host,
            promoted_context_request_ids,
            next_draft_tokens_device,
            runtime_tokens_per_gen_step,
            spec_config,
            enable_spec_decode=enable_spec_decode,
        )
        batched_mrope_generation_updates: list[tuple[int, int, torch.Tensor]] | None = (
            [] if host.use_mrope else None
        )
        self._pack_generation_requests(
            host,
            promoted_context_request_ids,
            new_tokens_device,
            batched_mrope_generation_updates=batched_mrope_generation_updates,
        )

        self._copy_token_ids_to_device(
            host,
            scheduled_requests,
            new_tokens_device,
            new_tokens_lens_device,
            next_draft_tokens_device,
            runtime_draft_len,
            attn_metadata=attn_metadata,
            enable_spec_decode=enable_spec_decode,
        )
        self._copy_position_ids_to_device(
            host, batched_mrope_generation_updates=batched_mrope_generation_updates
        )

        if enable_spec_decode:
            gather_ids = host.lists.gather_ids
            if host.num_ctx_requests == 0:
                # Without context rows every token is gathered, in order.
                self._gather_ids_buffer.update(_token_iota(len(gather_ids)))
            else:
                self._gather_ids_buffer.update(torch.tensor(gather_ids, dtype=torch.int))

        host.runtime_draft_len = runtime_draft_len
        self._prepare_attn_metadata(
            host,
            scheduled_requests,
            kv_cache_manager,
            attn_metadata,
            cache_indirection_buffer,
            spec_config,
            enable_spec_decode=enable_spec_decode,
            is_dummy=is_dummy,
            trtllm_gen_jit_warmup=trtllm_gen_jit_warmup,
        )
        extra_model_inputs = host.extra_inputs.build(attn_metadata, resource_manager)

        peft_cache_manager = resource_manager and resource_manager.get_resource_manager(
            ResourceManagerType.PEFT_CACHE_MANAGER
        )
        lora_params = self._lora.build(
            scheduled_requests,
            attn_metadata,
            enable_spec_decode=enable_spec_decode,
            runtime_draft_len=runtime_draft_len,
            peft_cache_manager=peft_cache_manager,
            maybe_graph=maybe_graph,
            use_lora_graph=use_lora_graph,
        )

        self._pad_inputs(
            host,
            scheduled_requests,
            attn_metadata,
            spec_metadata,
            gather_context_logits,
            is_dummy=is_dummy,
        )
        inputs = self._build_inputs(
            host,
            scheduled_requests,
            attn_metadata,
            spec_metadata,
            resource_manager,
            extra_model_inputs,
            lora_params,
            runtime_draft_len,
        )
        self._record_iter_states(host, scheduled_requests)
        if not is_dummy:
            self.previous_request_ids = host.lists.all_gen_request_ids
            if self._dspark_trims_submitted_tokens:
                self.previous_verify_lens = [
                    getattr(request, "py_verify_len", None)
                    for request in scheduled_requests.generation_requests
                ]
            self.has_previous_device_draft = next_draft_tokens_device is not None
        if not is_dummy and not uses_metadata_v2:
            self._record_steady_gen_cache(
                host,
                scheduled_requests,
                kv_cache_manager,
                attn_metadata,
                spec_metadata,
                new_tokens_device,
                lora_params,
            )
            if steady_mtp is not None:
                self._record_steady_mtp(
                    steady_mtp,
                    host,
                    scheduled_requests,
                    kv_cache_manager,
                    attn_metadata,
                    spec_metadata,
                    resource_manager,
                    lora_params,
                    promoted_context_request_ids,
                    runtime_draft_len,
                )

        return self._finish_prepared(
            PreparedInputs(inputs, runtime_draft_len=runtime_draft_len),
            scheduled_requests,
            kv_cache_manager,
            runtime_draft_len,
        )

    def _finish_prepared(
        self,
        prepared: PreparedInputs,
        scheduled_requests: ScheduledRequests,
        kv_cache_manager: KVCacheManager | KVCacheManagerV2,
        runtime_draft_len: int,
    ) -> PreparedInputs:
        """Record the step's draft length, and pass the context requests to models
        that select rows or replay encoder tokens."""
        from tensorrt_llm._torch.pyexecutor.ced_replay import (
            encoder_replay_tokens,
            uses_private_decoder_cache,
        )

        if scheduled_requests.num_context_requests and (
            (
                self._config.enable_attention_dp
                and getattr(self.model, "prepare_adp_inputs", None) is not None
            )
            or uses_private_decoder_cache(getattr(self.model, "model", None), kv_cache_manager)
            or any(encoder_replay_tokens(req) for req in scheduled_requests.context_requests)
        ):
            prepared.kwargs["context_requests"] = scheduled_requests.context_requests
        if prepared.runtime_draft_len == runtime_draft_len:
            return prepared
        return replace(prepared, runtime_draft_len=runtime_draft_len)

    def _register_suffix_automaton_requests(
        self, scheduled_requests: ScheduledRequests, resource_manager: ResourceManager | None
    ) -> None:
        """Initialize SA state for new requests (MTP+SA, EAGLE3+SA, PARD+SA, etc.)."""
        has_sa_enhancer = (
            self._config.spec_config is not None
            and getattr(self._config.spec_config, "sa_config", None) is not None
        )
        if has_sa_enhancer and resource_manager is not None and self.mapping.is_last_pp_rank():
            from tensorrt_llm._torch.speculative.suffix_automaton import SuffixAutomatonManager

            spec_rm = resource_manager.get_resource_manager(
                ResourceManagerType.SPEC_RESOURCE_MANAGER
            )
            sa_manager = None
            if spec_rm is not None:
                if isinstance(spec_rm, SuffixAutomatonManager):
                    sa_manager = spec_rm
                else:
                    sa_manager = getattr(spec_rm, "sa_manager", None)
            if sa_manager is not None:
                for request in scheduled_requests.all_requests():
                    if request.py_request_id not in sa_manager._initialized_requests:
                        sa_manager.add_request(request.py_request_id, request.get_tokens(0))
                        sa_manager._initialized_requests.add(request.py_request_id)

    def _acquire_context_slot(self) -> _ContextSlot | None:
        """Advance only after allocation and the previous upload both succeed."""
        index = self._next_ctx_slot
        slot = self._ctx_slots[index]
        if slot is None:
            numa_local = False
            if self.runtime_hooks.numa_local_pinned_buffers:
                numa_local = True
            # The batch-sized list path can still fit when a full slot cannot.
            try:
                slot = _ContextSlot(
                    self._config.max_num_tokens, device=self._ctx_device, numa_local=numa_local
                )
            except (MemoryError, torch.OutOfMemoryError):
                return None
            except RuntimeError as exc:
                # CUDA host allocation can report OOM as a generic runtime error.
                if "out of memory" not in str(exc).lower():
                    raise
                return None
            self._ctx_slots[index] = slot
        slot.acquire()
        self._next_ctx_slot = 1 - index
        return slot

    def _check_token_capacity(self, total_num_tokens: int) -> None:
        limit = self._config.max_num_tokens
        assert total_num_tokens <= limit, (
            f"total_num_tokens ({total_num_tokens}) should be less than or equal to max_num_tokens ({limit})"
        )

    def _can_fast_pack_context(self, host: HostInputs, scheduled: ScheduledRequests) -> bool:
        if (
            not self._sm103
            or not scheduled.num_context_requests
            or host.use_mrope
            # Text-only deployments can retain the multimodal model wrapper.
            or (self._config.is_multimodal and not mm_encoder_disabled(self.model))
            or self.mapping.has_cp_helix()
            or scheduled.is_attention_dp_phase_idle
            or (scheduled.num_generation_requests and self._config.is_spec_decode)
            or torch.cuda.is_current_stream_capturing()
        ):
            return False

        def plain_text(req: LlmRequest) -> bool:
            return (
                getattr(req, "py_multimodal_params", None) is None
                and getattr(req, "py_multimodal_data", None) is None
                and getattr(req, "multimodal_hashes", None) is None
                and getattr(req, "multimodal_positions", None) is None
                and getattr(req, "py_mm_encoder_event", None) is None
                and getattr(req, "py_mm_encoder_state", None) is None
                and getattr(req, "py_prompt_embeds", None) is None
            )

        return all(
            callable(getattr(req, "get_tokens_view", None)) and plain_text(req)
            for req in scheduled.context_requests
        ) and not any(
            req.py_draft_tokens or req.py_multimodal_data is not None
            for req in scheduled.generation_requests
        )

    def _pack_context_requests(
        self, host: HostInputs, scheduled_requests: ScheduledRequests
    ) -> None:
        """Pack the current chunk of every context request."""
        input_ids = host.lists.input_ids
        sequence_lengths = host.lists.sequence_lengths
        prompt_lengths = host.lists.prompt_lengths
        request_ids = host.lists.request_ids
        gather_ids = host.lists.gather_ids
        position_ids = host.lists.position_ids
        num_cached_tokens_per_seq = host.lists.num_cached_tokens_per_seq
        draft_lens = host.lists.draft_lens
        multimodal_params_list = host.lists.multimodal_params_list
        extra_inputs = host.extra_inputs
        context_prompt_lookahead = host.context_prompt_lookahead

        # Chunked prefill keeps the scheduler order: MLA context then runs on
        # the single-kernel path and the context splits fall back to positional.
        if host.locality_domain_reorder and not self._attention_runtime_features.chunked_prefill:
            scheduled_requests.reset_context_requests(
                sorted(scheduled_requests.context_requests, key=lambda r: r.py_locality_domain_id)
            )

        slot = None
        offset = 0
        if self._can_fast_pack_context(host, scheduled_requests):
            slot = host.ctx_slot = self._acquire_context_slot()
            if slot is not None:
                offset = get_position_id_offset(self.model)
        num_ctx_tokens = 0
        for request in scheduled_requests.context_requests:
            request_ids.append(request.py_request_id)
            draft_lens.append(0)
            begin_compute = request.context_current_position
            end_compute = begin_compute + request.context_chunk_size
            if getattr(request, "py_ced_replay", None) is not None:
                from tensorrt_llm._torch.pyexecutor.ced_replay import encoder_replay_tokens

                begin_compute -= encoder_replay_tokens(request)
            if context_prompt_lookahead is not None:
                context_prompt_lookahead.append(
                    _get_context_prompt_lookahead_token(request, end_compute)
                )
            # Tokens this request actually pushes through the model across
            # its chunks; compared against prompt_len - cached_tokens it
            # exposes prefill work that prefix reuse did not save.
            request.py_ctx_computed_tokens = getattr(request, "py_ctx_computed_tokens", 0) + (
                end_compute - begin_compute
            )
            if getattr(request, "py_ctx_num_chunks", 0) == 0:
                request.py_ctx_first_begin = begin_compute
            request.py_ctx_num_chunks = getattr(request, "py_ctx_num_chunks", 0) + 1
            # Prompt embeddings use the first row of this chunk in the packed batch.
            context_start_idx = num_ctx_tokens
            prompt_tokens = None
            if slot is not None:
                # Consume the request's read-only view before any request mutation.
                tokens = request.get_tokens_view(0)
                check_mm_embed_cumsum_if_needed(
                    None,
                    begin_compute=begin_compute,
                    end_compute=end_compute,
                    prompt_len=len(tokens),
                )
                length = end_compute - begin_compute
                num_ctx_tokens += length
                self._check_token_capacity(num_ctx_tokens)
                start = begin_compute + offset
                slot.ids_np[context_start_idx:num_ctx_tokens] = tokens[begin_compute:end_compute]
                slot.positions_np[context_start_idx:num_ctx_tokens] = np.arange(
                    start, start + length, dtype=np.int32
                )
            else:
                # Fetch only this chunk. Boxing the full prompt on each chunk costs O(L²/chunk).
                prompt_tokens = request.get_tokens_range(0, begin_compute, end_compute)
                length = len(prompt_tokens)
                num_ctx_tokens += length
                position_ids.extend(range(begin_compute, begin_compute + length))
                input_ids.extend(prompt_tokens)
                if request.py_prompt_embeds is not None:
                    self._pack_context_prompt_embeds(
                        host, request, begin_compute, length, context_start_idx
                    )

            gather_ids.append(num_ctx_tokens - 1)
            sequence_lengths.append(length)
            prompt_lengths.append(length)
            past_seen_token_num = begin_compute
            num_cached_tokens_per_seq.append(past_seen_token_num - request.py_num_compressed_tokens)
            request.cached_tokens = request.context_current_position
            extra_inputs.add_context_request(request)

            if prompt_tokens is not None:
                self._pack_context_multimodal(
                    host,
                    request,
                    begin_compute,
                    end_compute,
                    past_seen_token_num,
                    prompt_tokens,
                    context_start_idx,
                )

            request.py_batch_idx = request.py_seq_slot

        num_ctx_requests = scheduled_requests.num_context_requests
        if len(multimodal_params_list) > 0:
            # input_ids holds only context tokens here; extend/draft tokens are
            # appended below and are by construction text, so we reuse the
            # CPU-side text_token_indices and just extend it with the
            # post-context arange instead of recomputing via a bool mask +
            # torch.where over the full range.
            text_token_indices_ctx, mm_token_indices = prepare_multimodal_indices(
                input_ids, model=self.model
            )
        else:
            text_token_indices_ctx = None
            mm_token_indices = None

        host.num_ctx_requests = num_ctx_requests
        host.num_ctx_tokens = num_ctx_tokens
        host.text_token_indices_ctx = text_token_indices_ctx
        host.mm_token_indices = mm_token_indices

    @staticmethod
    def _pack_context_prompt_embeds(
        host: HostInputs,
        request: LlmRequest,
        begin: int,
        num_tokens: int,
        context_start_idx: int,
    ) -> None:
        """Record the prompt-embedding rows that fall in this chunk.

        Staged per chunk from the request's CPU copy, so recomputed or replayed
        prefills (including CED replay rows) read them again. Only TP rank 0
        holds the rows; every rank records the same ranges. With
        ``host.pack_draft_rows``, also record the step-0 draft input's rows:
        positions ``begin + 1`` to the chunk end inclusive, each one row
        earlier. The last is the prompt position after the chunk, read on every
        chunk but the last.
        """
        lists = host.lists
        prompt_embeds = request.py_prompt_embeds
        offset = context_start_idx - begin
        lo, hi = prompt_embeds.chunk_rows(begin, begin + num_tokens)
        first_target_row = host.prompt_embeds_num_rows
        if hi > lo:
            lists.prompt_embeds_dst_rows.append(prompt_embeds.positions[lo:hi] + offset)
            lists.prompt_embeds_src_rows.append((prompt_embeds, lo, hi))
            host.prompt_embeds_num_rows += hi - lo
        if not host.pack_draft_rows:
            return
        # The draft rows are this chunk's rows without the one at ``begin``,
        # plus the tail row: [draft_lo, hi) is shipped for the target already.
        draft_lo, draft_hi = prompt_embeds.chunk_rows(begin + 1, begin + num_tokens + 1)
        shared = hi > draft_lo
        tail = draft_hi > hi
        if shared or tail:
            lists.prompt_embeds_draft_chunks.append(
                DraftChunkRows(
                    shared=(
                        (
                            prompt_embeds.positions[draft_lo:hi] + (offset - 1),
                            torch.arange(
                                first_target_row + draft_lo - lo, first_target_row + hi - lo
                            ),
                        )
                        if shared
                        else None
                    ),
                    tail=(context_start_idx + num_tokens - 1, (prompt_embeds, hi))
                    if tail
                    else None,
                )
            )

    def _pack_context_multimodal(
        self,
        host: HostInputs,
        request: LlmRequest,
        begin_compute: int,
        end_compute: int,
        past_seen_token_num: int,
        prompt_tokens: list[int],
        context_start_idx: int,
    ) -> None:
        """Attach a context request's multimodal inputs and MRoPE positions."""
        _use_mrope = host.use_mrope
        position_ids = host.lists.position_ids
        mrope_position_ids = host.lists.mrope_position_ids
        mrope_delta_write_seq_slots = host.lists.mrope_delta_write_seq_slots
        multimodal_params_list = host.lists.multimodal_params_list

        # Embed mask is required only for partial iterations (chunked
        # prefill or KV-cache reuse); full-prefill degrades gracefully.
        check_mm_embed_cumsum_if_needed(
            request.py_multimodal_data,
            begin_compute=past_seen_token_num,
            end_compute=end_compute,
            prompt_len=request.get_num_tokens(0),
        )
        mm_data = request.py_multimodal_data or {}
        cumsum = mm_data.get("multimodal_embed_mask_cumsum")
        py_multimodal_runtime = None
        if cumsum is not None:
            py_multimodal_runtime = MultimodalRuntimeData(
                embed_mask_cumsum=cumsum,
                past_seen_token_num=past_seen_token_num,
                chunk_end_pos=end_compute,
            )

        multimodal_params = MultimodalParams(
            multimodal_input=_build_request_multimodal_input(
                request, self._config.mm_encoder_cache_enabled
            ),
            multimodal_data=self._build_multimodal_data_for_llm(request, py_multimodal_runtime),
            multimodal_runtime=py_multimodal_runtime,
            input_ids_start_offset=context_start_idx,
        )
        # Transfer any cross-iter MM encoder prefetch event stamped on the request onto the
        # freshly-built MultimodalParams. The downstream consume site reads it from the wrapper,
        # not from the request.
        # The prefetch staged this request's tensors on its side stream. The first chunk that
        # reads them orders this stream after the prefetch and keeps their storage until this
        # stream is done with it; a chunk that reads none leaves the event on the request.
        mm_encoder_event = request.py_mm_encoder_event
        if mm_encoder_event is not None:
            multimodal_params.encoder_event = mm_encoder_event
            if _chunk_reads_prefetched_tensors(multimodal_params, _use_mrope):
                consumer_stream = torch.cuda.current_stream()
                consumer_stream.wait_event(mm_encoder_event)
                for leaf in tree_flatten(request.py_multimodal_data)[0]:
                    if isinstance(leaf, torch.Tensor) and leaf.is_cuda:
                        leaf.record_stream(consumer_stream)
                request.py_mm_encoder_event = None
        if multimodal_params.has_content():
            # TODO(TRTLLM-14726): Check the persistent MM encoder cache before H2D and avoid
            # transferring raw encoder inputs for full hits in both regular and
            # side-stream-prefetched paths.
            multimodal_params.to_device(
                "multimodal_data",
                "cuda",
                pin_memory=prefer_pinned(),
                target_keywords=getattr(self.model, "multimodal_data_device_paths", None),
            )
            if _use_mrope:
                # A request may carry multimodal content but no MRoPE
                # metadata (a text-only prompt whose input processor skips
                # ``mrope_config``, or a model that does not consume it).
                # Its per-axis positions are just the scalar positions,
                # which the (3,1,N) seeding further below already
                # broadcasts, so leave that span alone.
                mrope_config = multimodal_params.multimodal_data.get("mrope_config") or {}
                mrope_pos_ids = mrope_config.get("mrope_position_ids")
                if mrope_pos_ids is not None:
                    ctx_mrope_position_ids = mrope_pos_ids[
                        :, :, begin_compute : begin_compute + len(prompt_tokens)
                    ]
                    # Record as (start_idx, end_idx, (3,1,L) mrope_pos_ids)
                    mrope_position_ids.append(
                        (
                            len(position_ids) - len(prompt_tokens),
                            len(position_ids),
                            ctx_mrope_position_ids,
                        )
                    )
                mrope_position_delta = mrope_config.get("mrope_position_deltas")
                if mrope_position_delta is not None:
                    request.py_mrope_position_delta = mrope_position_delta
                if mrope_position_delta is not None and request.py_seq_slot is not None:
                    mrope_delta_write_seq_slots.append(request.py_seq_slot)
                    request.py_mrope_delta_cache_slot = request.py_seq_slot

            # A per-forward copy with this chunk's rows (item outputs or attached
            # embeddings) stays off the request, so chunked prefill does not retain
            # rows outside one forward and keeps the full payload for later chunks
            # and a restarted prefill. Legacy requests keep their generation payload.
            if request.py_mm_encoder_state is None and not (
                multimodal_params.multimodal_data or {}
            ).get("multimodal_embedding_is_chunk", False):
                request.py_multimodal_data = multimodal_params.multimodal_data
            multimodal_params_list.append(multimodal_params)

            # Re-register mrope tensors for context-only requests (EPD disaggregated serving).
            # This creates new IPC handles owned by the prefill worker, so the decode worker
            # can access them even after the encode worker's GC deallocates the original memory.
            # Without this, the decode worker would receive handles pointing to freed memory.
            if (
                request.is_context_only_request
                and _use_mrope
                and "mrope_config" in multimodal_params.multimodal_data
            ):
                mrope_config = multimodal_params.multimodal_data["mrope_config"]
                _mrope_position_ids = mrope_config.get("mrope_position_ids")
                _mrope_position_deltas = mrope_config.get("mrope_position_deltas")
                if _mrope_position_ids is not None and _mrope_position_deltas is not None:
                    # Clone to allocate new memory owned by this (prefill) worker.
                    request.py_result.set_mrope_position(
                        _mrope_position_ids.clone(), _mrope_position_deltas.clone()
                    )

    def _classify_generation_requests(
        self,
        host: HostInputs,
        scheduled_requests: ScheduledRequests,
        promoted_context_request_ids: frozenset[int],
        next_draft_tokens_device: torch.Tensor | None,
        enable_spec_decode: bool,
    ) -> None:
        """Sort generation requests into the extend and generation groups."""
        extend_requests = host.lists.extend_requests
        extend_dummy_requests = host.lists.extend_dummy_requests
        generation_requests = host.lists.generation_requests
        all_gen_request_ids = host.lists.all_gen_request_ids

        # Reordering in place keeps the sampler and spec-decode on the same
        # order as the model input, so no logit un-permutation is needed.
        if host.locality_domain_reorder and scheduled_requests.generation_requests:
            scheduled_requests.generation_requests = sort_generation_requests_by_locality_domain(
                list(scheduled_requests.generation_requests), promoted_context_request_ids
            )

        # Requests with draft tokens are treated like extend requests. Dummy extend requests should be
        # at the end of extend_requests.
        if not promoted_context_request_ids and next_draft_tokens_device is not None:
            # Every request verifies drafts.
            requests = scheduled_requests.generation_requests
            all_gen_request_ids.extend([request.py_request_id for request in requests])
            for request in requests:
                (extend_dummy_requests if request.is_dummy else extend_requests).append(request)
            extend_requests += extend_dummy_requests
            return
        for request in scheduled_requests.generation_requests:
            is_promoted_context = request.py_request_id in promoted_context_request_ids
            if is_promoted_context:
                # A promoted row is a one-token final context chunk riding
                # the decode path: this is its context-phase forward, so
                # latch the reused prefix as the context branch does.
                # Ordinary decode rows never write cached_tokens.
                request.cached_tokens = request.context_current_position
            else:
                all_gen_request_ids.append(request.py_request_id)
            # In speculative iterations, keep promoted rows ahead of existing
            # generation rows in the extend-request packing order. Although
            # their q_len is one, this category provides the "no previous
            # speculative tensor" branch needed to source their prompt token
            # without disturbing the overlap offsets of ordinary generation
            # siblings. Non-speculative promoted rows retain the established
            # ordinary generation path below.
            if is_promoted_context and enable_spec_decode:
                extend_requests.append(request)
            elif is_promoted_context:
                generation_requests.append(request)
            elif next_draft_tokens_device is not None or get_draft_token_length(request) > 0:
                if request.is_dummy:
                    extend_dummy_requests.append(request)
                else:
                    extend_requests.append(request)
            else:
                generation_requests.append(request)
        extend_requests += extend_dummy_requests

    def _context_draft_ids(self, scheduled_requests: ScheduledRequests) -> frozenset[int]:
        """IDs of the context requests whose drafts this pass's worker makes: those completing prefill
        outside disaggregated serving, when the worker drafts at context."""
        drafts = getattr(self._get_spec_worker(), "drafts_context_requests", None)
        if drafts is None or drafts() is not True:
            return frozenset()
        return frozenset(
            request.py_request_id
            for request in scheduled_requests.context_requests_last_chunk
            if not request.is_context_only_request and not request.is_generation_only_request
        )

    @staticmethod
    def _mark_real_draft_rows(
        host: HostInputs,
        scheduled_requests: ScheduledRequests,
        spec_config: DecodingBaseConfig,
        runtime_draft_len: int,
        context_draft_ids: frozenset[int] = frozenset(),
    ) -> None:
        """Force a row only when its previous draft width covers this step.

        Extend rows precede generation rows. A wider step must not force padding.
        Parallel drafters supply placeholders for context rows outside ``context_draft_ids``.
        """
        rows = host.lists.real_draft_rows
        for requests in (host.lists.extend_requests, host.lists.generation_requests):
            for request in requests:
                # Graph padding can repeat one request. Force every positive-width
                # padding row without reading or advancing shared request history.
                if getattr(request, "is_cuda_graph_dummy", False):
                    rows.append(runtime_draft_len > 0)
                    host.lists.draft_prob_lens.append(0)
                    continue
                previous = getattr(request, "py_real_draft_len", 0)
                rows.append(0 < runtime_draft_len <= previous)
                host.lists.draft_prob_lens.append(min(previous, runtime_draft_len))
                request.py_real_draft_len = runtime_draft_len
                request.py_received_draft_len = None
        drafts_all = spec_config.spec_dec_mode.drafts_context_requests()
        for request in scheduled_requests.context_requests:
            drafted = drafts_all or (
                bool(context_draft_ids) and request.py_request_id in context_draft_ids
            )
            request.py_real_draft_len = runtime_draft_len if drafted else 0

    def _prepare_helix_state(
        self, host: HostInputs, kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None
    ) -> None:
        # Helix bookkeeping is needed by BOTH the extend (speculative verify
        # group) and the plain generation packing loops below, so initialize
        # it ahead of them. Positions are global; KV ownership follows the
        # round-robin ledger (page b -> rank b % cp); the host-side
        # provisional packing values come from the one shared definition in
        # _torch.utils.helix_local_len.
        helix_is_inactive_rank = host.lists.helix_is_inactive_rank
        helix_position_offsets = host.lists.helix_position_offsets
        position_ids = host.lists.position_ids
        _has_cp_helix = self.mapping.has_cp_helix()
        if _has_cp_helix and kv_cache_manager is not None:
            _helix_phys = kv_cache_manager.tokens_per_block
            _helix_cp_size = self.mapping.cp_size
            _helix_cp_rank = self.mapping.cp_rank

            def _helix_local_len_host(global_len: int) -> int:
                return helix_local_len(global_len, _helix_phys, _helix_cp_size, _helix_cp_rank)

            def _helix_pack_extend(request, group: int) -> int:
                # On a disaggregated helix gen worker the token list is the
                # rank-LOCAL round-robin subset, so max_beam_num_tokens is not
                # a global base. Rebuilding it from the global prompt length
                # plus the rank-invariant generated count is exact in both
                # helix modes. Also repacks position_ids, which the caller
                # filled from the token-list base.
                generated_len = request.max_beam_num_tokens - request.py_prompt_len
                base = request.total_input_len_cp + generated_len - 1
                helix_position_offsets.extend(range(base, base + group))
                position_ids[-group:] = range(base, base + group)
                helix_is_inactive_rank.append(False)
                return base

            host.helix_local_len_host = _helix_local_len_host
            host.helix_pack_extend = _helix_pack_extend
        host.has_cp_helix = _has_cp_helix

    @staticmethod
    def _decode_mrope_position_delta(request: LlmRequest) -> torch.Tensor | None:
        """The MRoPE position delta of a decode-phase request, or None.

        A request that ran its context phase on this worker already holds the
        delta in ``py_mrope_position_delta``. Otherwise (for example the first
        step of a generation-only request) it is read from the request's
        ``mrope_config``, moved to the device once, and cached on the request.
        None means the request carries no MRoPE metadata (a text-only prompt),
        whose delta is zero.
        """
        mrope_position_delta = getattr(request, "py_mrope_position_delta", None)
        if mrope_position_delta is None and request.py_multimodal_data:
            mrope_config = request.py_multimodal_data.get("mrope_config") or {}
            mrope_position_delta = mrope_config.get("mrope_position_deltas")
            if mrope_position_delta is not None:
                if mrope_position_delta.device.type == "cpu":
                    mrope_position_delta = maybe_pin_memory(mrope_position_delta).to(
                        device="cuda", dtype=torch.int32, non_blocking=True
                    )
                    mrope_config["mrope_position_deltas"] = mrope_position_delta
                request.py_mrope_position_delta = mrope_position_delta
        return mrope_position_delta

    def _pack_extend_requests(
        self,
        host: HostInputs,
        promoted_context_request_ids: frozenset[int],
        next_draft_tokens_device: torch.Tensor | None,
        runtime_tokens_per_gen_step: int,
        spec_config: DecodingBaseConfig | None,
        *,
        enable_spec_decode: bool,
    ) -> None:
        """Pack requests that verify draft tokens or take a promoted context row."""
        extend_requests = host.lists.extend_requests
        padding_gen_slots = host.lists.padding_gen_slots
        request_ids = host.lists.request_ids
        input_ids = host.lists.input_ids
        draft_tokens = host.lists.draft_tokens
        draft_lens = host.lists.draft_lens
        prompt_lengths = host.lists.prompt_lengths
        sequence_lengths = host.lists.sequence_lengths
        gather_ids = host.lists.gather_ids
        position_ids = host.lists.position_ids
        num_cached_tokens_per_seq = host.lists.num_cached_tokens_per_seq
        previous_batch_indices = host.lists.previous_batch_indices
        unwritten_input_id_rows = host.lists.unwritten_input_id_rows
        helix_owned_new_tokens = host.lists.helix_owned_new_tokens
        extra_inputs = host.extra_inputs
        _has_cp_helix = host.has_cp_helix
        _helix_local_len_host = host.helix_local_len_host
        _helix_pack_extend = host.helix_pack_extend
        mrope_position_ids = host.lists.mrope_position_ids
        mrope_delta_write_seq_slots = host.lists.mrope_delta_write_seq_slots
        mrope_delta_read_seq_slots = host.lists.mrope_delta_read_seq_slots
        multimodal_params_list = host.lists.multimodal_params_list
        _use_mrope = host.use_mrope
        mrope_dummy_seq_slot = host.mrope_dummy_seq_slot
        has_gen_mrope_delta = host.has_gen_mrope_delta

        previous_batch_token_start = None
        previous_batch_tokens_per_request = [] if self._dspark_trims_submitted_tokens else None
        extend_tokens_emitted = 0
        # Under extend_ctx the attention kernel runs extend requests as chunked
        # context rows: their rotary comes from position_ids alone, and they take
        # no entry in the generation-indexed MRoPE delta read slots.
        extend_as_context = bool(
            enable_spec_decode
            and spec_config.spec_dec_mode.extend_ctx(self._config.attention_backend)
            and spec_config.is_linear_tree
        )
        extend_requests_are_context = _use_mrope and extend_as_context
        add_generation_request = (
            None if extra_inputs is _NO_EXTRA_INPUTS else extra_inputs.add_generation_request
        )
        num_packed = 0
        if (
            next_draft_tokens_device is not None
            and not promoted_context_request_ids
            and not _has_cp_helix
            and not _use_mrope
            and not self._dspark_trims_submitted_tokens
            and add_generation_request is None
        ):
            num_packed = self._pack_verifying_prefix(
                host, runtime_tokens_per_gen_step, extend_as_context
            )
            if num_packed:
                previous_batch_token_start = 0
                extend_tokens_emitted = num_packed * runtime_tokens_per_gen_step
        for request in extend_requests[num_packed:] if num_packed else extend_requests:
            is_promoted_context = request.py_request_id in promoted_context_request_ids
            _consume_onehot_slot(request, padding_gen_slots)
            request_ids.append(request.py_request_id)
            # the request has no previous tensor:
            # (1) next_draft_tokens_device is None, which means overlap scheduler is disabled; or
            # (2) a dummy request; or
            # (3) the first step in the generation server of disaggregated serving
            if (
                is_promoted_context
                or next_draft_tokens_device is None
                or request.is_dummy
                or request.py_batch_idx is None
            ):
                num_draft_tokens = get_draft_token_length(request)
                if self._dspark_trims_submitted_tokens:
                    num_draft_tokens = (
                        get_request_tokens_per_gen_step(request, 1 + num_draft_tokens) - 1
                    )
                # get token ids, including input token ids and draft token ids. For these dummy requests,
                # no need to copy the token ids.
                if not (request.is_attention_dp_dummy or request.is_cuda_graph_dummy):
                    if is_promoted_context:
                        input_ids.append(
                            request.get_token(0, request.context_current_position)
                            if isinstance(request, LlmRequest)
                            else request.get_tokens(0)[request.context_current_position]
                        )
                    else:
                        input_ids.append(request.get_last_tokens(0))
                    submitted_draft_tokens = (
                        request.py_draft_tokens[:num_draft_tokens]
                        if self._dspark_trims_submitted_tokens
                        else request.py_draft_tokens
                    )
                    input_ids.extend(submitted_draft_tokens)
                    draft_tokens.extend(submitted_draft_tokens)
                # get other ids and lengths
                past_seen_token_num = (
                    request.context_current_position
                    if is_promoted_context
                    else request.max_beam_num_tokens - 1
                )
                if self._dspark_trims_submitted_tokens:
                    request.cached_tokens = past_seen_token_num
                extend_tokens_emitted += 1 + num_draft_tokens
                draft_lens.append(num_draft_tokens)
                if extend_as_context:
                    # We're treating the prompt lengths as context requests here, so
                    # the the prompt lens should not include the cached tokens.
                    prompt_lengths.append(1 + num_draft_tokens)
                else:
                    prompt_lengths.append(request.py_prompt_len)

                sequence_lengths.append(1 + num_draft_tokens)
                gather_ids.extend(
                    range(len(position_ids), len(position_ids) + 1 + num_draft_tokens)
                )
                position_ids.extend(
                    range(past_seen_token_num, past_seen_token_num + 1 + num_draft_tokens)
                )
                if request.is_attention_dp_dummy or request.is_cuda_graph_dummy:
                    # One position per token row, in batch order, so the rows
                    # this request owns are the position_ids it just added.
                    unwritten_input_id_rows.append(
                        (len(position_ids) - (1 + num_draft_tokens), len(position_ids))
                    )
                num_cached_tokens_per_seq.append(
                    past_seen_token_num - request.py_num_compressed_tokens
                )
                if _has_cp_helix:
                    # Verify group [base, base+group) in GLOBAL positions.
                    # On a disaggregated helix gen worker the request's token
                    # list is the rank-LOCAL round-robin subset, so
                    # max_beam_num_tokens (= local_prompt + generated) must NOT
                    # be used as a global base; reconstruct it from the global
                    # prompt length plus the (rank-invariant) generated count.
                    # This branch has no in-flight predecessor, so every value
                    # is exact (no device correction needed).
                    group = 1 + num_draft_tokens
                    base = _helix_pack_extend(request, group)
                    local_cached = _helix_local_len_host(base)
                    helix_owned_new_tokens.append(
                        _helix_local_len_host(base + group) - local_cached
                    )
                    num_cached_tokens_per_seq[-1] = local_cached - request.py_num_compressed_tokens
                # update batch index
                request.py_batch_idx = request.py_seq_slot
            else:
                # update batch index
                previous_batch_idx = request.py_batch_idx
                request.py_batch_idx = request.py_seq_slot

                request_tokens_per_step = runtime_tokens_per_gen_step
                if self._dspark_trims_submitted_tokens:
                    request_tokens_per_step = get_request_tokens_per_gen_step(
                        request, runtime_tokens_per_gen_step
                    )
                if previous_batch_token_start is None:
                    previous_batch_token_start = extend_tokens_emitted
                if previous_batch_tokens_per_request is not None:
                    previous_batch_tokens_per_request.append(request_tokens_per_step)
                extend_tokens_emitted += request_tokens_per_step
                sequence_lengths.append(request_tokens_per_step)
                past_seen_token_num = request.max_beam_num_tokens - 1

                draft_lens.append(request_tokens_per_step - 1)
                gather_ids.extend(
                    range(len(position_ids), len(position_ids) + request_tokens_per_step)
                )
                position_ids.extend(
                    range(past_seen_token_num, past_seen_token_num + request_tokens_per_step)
                )
                # previous tensor
                previous_batch_indices.append(previous_batch_idx)

                num_cached_tokens_per_seq.append(
                    past_seen_token_num + request_tokens_per_step - request.py_num_compressed_tokens
                )
                if self._dspark_trims_submitted_tokens:
                    request.cached_tokens = past_seen_token_num + request_tokens_per_step
                if _has_cp_helix:
                    # In-flight predecessor: mirror the non-helix convention
                    # above -- positions are packed from the stale base (the
                    # overlap device correction adds the accepted count) and
                    # KV numbers assume full acceptance (the device recompute
                    # in recompute_helix_spec_buffers overrides them). The
                    # base is reconstructed GLOBALLY (see the no-previous
                    # branch: the token list is rank-local under helix).
                    group = request_tokens_per_step
                    base = _helix_pack_extend(request, group)
                    local_full = _helix_local_len_host(base + group)
                    helix_owned_new_tokens.append(0)
                    num_cached_tokens_per_seq[-1] = local_full - request.py_num_compressed_tokens
                if extend_as_context:
                    prompt_lengths.append(request_tokens_per_step)
                else:
                    prompt_lengths.append(request.py_prompt_len)

            if _use_mrope:
                mrope_position_delta = self._decode_mrope_position_delta(request)
                if mrope_position_delta is not None:
                    # Every row of a verify group lies past the prompt, so it is
                    # text: its three MRoPE coordinates are equal, the scalar
                    # position plus the request's delta. The overlap scheduler's
                    # accepted-token correction later adds to all three axes.
                    num_request_tokens = sequence_lengths[-1]
                    token_start = len(position_ids) - num_request_tokens
                    first_position = position_ids[token_start]
                    extend_mrope_position_ids = (
                        torch.arange(
                            first_position,
                            first_position + num_request_tokens,
                            dtype=torch.int32,
                            device=mrope_position_delta.device,
                        )
                        + mrope_position_delta.reshape(1, 1, 1)
                    ).expand(3, 1, num_request_tokens)
                    mrope_position_ids.append(
                        (token_start, len(position_ids), extend_mrope_position_ids)
                    )
                    if (
                        request.py_seq_slot is not None
                        and not request.is_dummy
                        and getattr(request, "py_mrope_delta_cache_slot", None)
                        != request.py_seq_slot
                    ):
                        multimodal_params_list.append(
                            MultimodalParams(
                                multimodal_data={
                                    "mrope_config": {"mrope_position_deltas": mrope_position_delta}
                                }
                            )
                        )
                        mrope_delta_write_seq_slots.append(request.py_seq_slot)
                        request.py_mrope_delta_cache_slot = request.py_seq_slot
                if not extend_requests_are_context:
                    # The kernel indexes deltas by generation request, so every
                    # verify group takes one read slot, in batch order; a dummy,
                    # unslotted, or text-only request reads the zero slot.
                    if mrope_position_delta is not None:
                        has_gen_mrope_delta = True
                    mrope_delta_read_seq_slots.append(
                        request.py_seq_slot
                        if mrope_position_delta is not None
                        and not request.is_dummy
                        and request.py_seq_slot is not None
                        else mrope_dummy_seq_slot
                    )

            if add_generation_request is not None:
                add_generation_request(request)

        host.has_gen_mrope_delta = has_gen_mrope_delta
        host.previous_batch_token_start = previous_batch_token_start
        host.previous_batch_tokens_per_request = previous_batch_tokens_per_request

    @staticmethod
    def _pack_verifying_prefix(
        host: HostInputs, tokens_per_step: int, extend_as_context: bool
    ) -> int:
        """Pack the leading verifying extend requests at once, exactly as the per-request loop would
        (no helix, MRoPE, ragged verify or model inputs); returns how many it packed."""
        lists = host.lists
        extend_requests = lists.extend_requests
        count = 0
        for request in extend_requests:
            if request.is_dummy or request.py_batch_idx is None:
                break
            count += 1
        if not count:
            return 0
        requests = extend_requests[:count] if count < len(extend_requests) else extend_requests
        for request in requests:
            _consume_onehot_slot(request, lists.padding_gen_slots)
        past_seen = np.fromiter(
            (request.max_beam_num_tokens for request in requests), dtype=np.int64, count=count
        )
        past_seen -= 1
        compressed = np.fromiter(
            (request.py_num_compressed_tokens for request in requests), dtype=np.int64, count=count
        )
        lists.request_ids.extend([request.py_request_id for request in requests])
        lists.previous_batch_indices.extend([request.py_batch_idx for request in requests])
        for request in requests:
            request.py_batch_idx = request.py_seq_slot
        lists.sequence_lengths.extend([tokens_per_step] * count)
        lists.draft_lens.extend([tokens_per_step - 1] * count)
        start = len(lists.position_ids)
        lists.gather_ids.extend(range(start, start + count * tokens_per_step))
        lists.position_ids.extend(
            (past_seen[:, None] + np.arange(tokens_per_step, dtype=np.int64)).ravel().tolist()
        )
        lists.num_cached_tokens_per_seq.extend((past_seen + tokens_per_step - compressed).tolist())
        if extend_as_context:
            lists.prompt_lengths.extend([tokens_per_step] * count)
        else:
            lists.prompt_lengths.extend([request.py_prompt_len for request in requests])
        return count

    def _pack_generation_requests(
        self,
        host: HostInputs,
        promoted_context_request_ids: frozenset[int],
        new_tokens_device: torch.Tensor | None,
        *,
        batched_mrope_generation_updates: list[tuple[int, int, torch.Tensor]] | None = None,
    ) -> None:
        """Pack generation tokens, collecting (row, base, delta) updates when supplied."""
        generation_requests = host.lists.generation_requests
        draft_lens = host.lists.draft_lens
        sequence_lengths = host.lists.sequence_lengths
        request_ids = host.lists.request_ids
        input_ids = host.lists.input_ids
        previous_batch_indices = host.lists.previous_batch_indices
        helix_is_inactive_rank = host.lists.helix_is_inactive_rank
        helix_position_offsets = host.lists.helix_position_offsets
        helix_owned_new_tokens = host.lists.helix_owned_new_tokens
        position_ids = host.lists.position_ids
        unwritten_input_id_rows = host.lists.unwritten_input_id_rows
        num_cached_tokens_per_seq = host.lists.num_cached_tokens_per_seq
        prompt_lengths = host.lists.prompt_lengths
        gather_ids = host.lists.gather_ids
        mrope_position_ids = host.lists.mrope_position_ids
        mrope_delta_write_seq_slots = host.lists.mrope_delta_write_seq_slots
        mrope_delta_read_seq_slots = host.lists.mrope_delta_read_seq_slots
        multimodal_params_list = host.lists.multimodal_params_list
        extra_inputs = host.extra_inputs
        gen_request_seq_slots = host.lists.gen_request_seq_slots
        _use_mrope = host.use_mrope
        _has_cp_helix = host.has_cp_helix
        mrope_dummy_seq_slot = host.mrope_dummy_seq_slot
        # Whether any generation request in this batch, verify groups included,
        # carries real MRoPE metadata; see the post-loop cleanup below.
        has_gen_mrope_delta = host.has_gen_mrope_delta

        # Pinned context positions are absent from the generation list.
        ctx_rows = host.num_ctx_tokens if host.ctx_slot is not None else 0
        _n_gen = len(generation_requests)
        # CUDA-graph padding dummies in this batch (they never carry a
        # previous overlap-scheduler tensor and append no input_ids).
        _n_cuda_graph_dummy = 0
        # One-shot batch-level flag — True iff any generation request actually
        # carries multimodal payload. Lets the strip_mm_data branch below
        # short-circuit on a LOAD_FAST rather than a per-request LOAD_ATTR
        # of py_multimodal_data for non-multimodal models (the gpt-oss-120b
        # GEN case).
        # The context slot eligibility check already ruled out generation payloads.
        _has_any_multimodal_request = host.ctx_slot is None and any(
            r.py_multimodal_data is not None for r in generation_requests
        )
        beam_width = 1
        if _n_gen > 0:
            # The whole batch is laid out with request 0's beam width: every
            # generation request contributes exactly this many rows to
            # input_ids / position_ids / sequence_lengths and to the logits the
            # model returns. The sampler, in turn, locates a request's logits by
            # accumulating the *per-request* beam widths
            # (TorchSampler._select_generated_logits ->
            # calculate_request_offsets). Both agree only while every request in
            # the batch has the same beam width.
            #
            # Mixing widths would desynchronize the two: the sampler would read
            # a request's rows at the wrong offset, and `logits.view(batch,
            # beam_width_in, vocab)` succeeds for any shape whose element count
            # divides, so the result is silently wrong rather than an error.
            # Supporting mixed widths needs the forward path to emit a fixed
            # max_beam_width stride and the sampler offsets to match; until
            # then, fail loudly.
            beam_width = generation_requests[0].py_beam_width
            # Admission pins every request to max_beam_width, but a
            # variable-beam-width request narrows or widens per iteration, so
            # the widths can still diverge mid-batch. Compare the
            # *per-iteration* width: py_beam_width is fixed at admission and
            # would be identical across those requests. Dummy requests are
            # excluded -- they carry no user request and are built at their own
            # width (CUDA-graph padding at the engine width, attention-DP and
            # warmup dummies at width one), so they would otherwise trip this
            # on an ordinary padded batch.
            real_requests = [req for req in generation_requests if not req.is_dummy]
            iter_widths = {req.get_beam_width_by_iter() for req in real_requests}
            if len(iter_widths) > 1:
                # NB: this aborts the whole batch, not just the offending
                # requests -- ModelEngine has no per-request failure channel,
                # and by this point the batch is already scheduled. Scoping the
                # failure needs the scheduler to group by beam width in the
                # first place, so that no such batch is formed; TRTLLM-14792.
                raise ValueError(
                    "Generation requests in one batch must all have the same "
                    f"beam width; got {sorted(iter_widths)}. Mixed beam widths "
                    "within a batch are not supported yet (TRTLLM-14792)."
                )

            # Pre-extend constant-value lists to avoid per-request append
            # overhead (saves ~3 append calls per request).
            draft_lens.extend([0] * (_n_gen * beam_width))
            sequence_lengths.extend([1] * (_n_gen * beam_width))

            for request in generation_requests:
                request_ids.append(request.py_request_id)
                is_promoted_context = request.py_request_id in promoted_context_request_ids
                if is_promoted_context:
                    input_ids.append(
                        request.get_token(0, request.context_current_position)
                        if isinstance(request, LlmRequest)
                        else request.get_tokens(0)[request.context_current_position]
                    )
                    past_seen_token_num = request.context_current_position
                    request_has_previous_tensor = False
                # The request has no previous tensor:
                # (1) new_tokens_device is None, which means overlap scheduler is disabled; or
                # (2) a dummy request; or
                # (3) the first step in the generation server of disaggregated serving.
                elif new_tokens_device is None or request.is_dummy or request.py_batch_idx is None:
                    if request.is_cuda_graph_dummy:
                        _n_cuda_graph_dummy += 1
                    # skip adding input_ids of CUDA graph dummy requests so that new_tokens_device
                    # can be aligned to the correct positions.
                    if not request.is_cuda_graph_dummy:
                        for beam in range(beam_width):
                            input_ids.append(request.get_last_tokens(beam))
                    past_seen_token_num = request.max_beam_num_tokens - 1
                    request_has_previous_tensor = False
                else:
                    # the request has previous tensor
                    # previous_batch_indices is per-request, not per-beam
                    previous_batch_indices.append(request.py_batch_idx)
                    past_seen_token_num = request.max_beam_num_tokens
                    request_has_previous_tensor = True

                position_id = past_seen_token_num
                if _has_cp_helix:
                    # We compute a global position_id because each helix rank has only a subset of
                    # tokens for a sequence.
                    position_id = request.total_input_len_cp + request.py_decoding_iter - 1
                    if request_has_previous_tensor:
                        # With the overlap scheduler this batch is prepared
                        # before the previous iteration's _update_requests has
                        # advanced py_decoding_iter, so the counter is one
                        # behind. Compensate exactly like the non-helix path
                        # above, which uses max_beam_num_tokens *without* the
                        # -1 in this case. Without this, the position repeats
                        # once (L, L, L+1, ...) and the new token's K is roped
                        # at the wrong position before being written to the KV
                        # cache, corrupting every later step.
                        # TODO: revisit for helix x speculative decoding -
                        # the base formula and this +1 both assume exactly
                        # one new token per step (draft-token modes are
                        # currently rejected under helix).
                        position_id += 1
                    if request.py_helix_is_inactive_rank:
                        past_seen_token_num = request.seqlen_this_rank_cp
                    else:
                        # Discount the token added to active rank in resource manager as it hasn't
                        # been previously seen.
                        past_seen_token_num = request.seqlen_this_rank_cp - 1

                    for beam in range(beam_width):
                        # Update helix-specific parameters.
                        helix_is_inactive_rank.append(request.py_helix_is_inactive_rank)
                        helix_position_offsets.append(position_id)
                        # Keep the per-seq owned-count list aligned when the
                        # spec path is active in the same batch. Whether the
                        # list arms the spec path at all is decided once, at
                        # the update_helix_param call below.
                        helix_owned_new_tokens.append(0 if request.py_helix_is_inactive_rank else 1)

                num_cached_tokens = past_seen_token_num - request.py_num_compressed_tokens
                # Bulk extend only pays off for wide beams; plain appends are
                # cheaper for the common beam_width == 1 case.
                if beam_width == 1:
                    gather_ids.append(ctx_rows + len(position_ids))
                    position_ids.append(position_id)
                    num_cached_tokens_per_seq.append(num_cached_tokens)
                    prompt_lengths.append(request.py_prompt_len)
                else:
                    first_gather_id = ctx_rows + len(position_ids)
                    position_ids.extend([position_id] * beam_width)
                    num_cached_tokens_per_seq.extend([num_cached_tokens] * beam_width)
                    prompt_lengths.extend([request.py_prompt_len] * beam_width)
                    gather_ids.extend(range(first_gather_id, first_gather_id + beam_width))

                if _use_mrope:
                    mrope_position_delta = self._decode_mrope_position_delta(request)
                    if mrope_position_delta is not None:
                        has_gen_mrope_delta = True
                        # Batch deltas that need no device or dtype conversion.
                        mrope_position_buffer = self._buffers.mrope_position_ids_cuda
                        can_batch_mrope = (
                            batched_mrope_generation_updates is not None
                            and mrope_position_delta.numel() == 1
                            and mrope_position_delta.device == mrope_position_buffer.device
                            and mrope_position_delta.dtype == mrope_position_buffer.dtype
                        )
                        gen_mrope_position_ids = None
                        if not can_batch_mrope:
                            gen_mrope_position_ids = (
                                past_seen_token_num + mrope_position_delta
                            ).expand(3, 1, 1)
                        update_mrope_delta = (
                            request.py_seq_slot is not None
                            and not request.is_dummy
                            and getattr(request, "py_mrope_delta_cache_slot", None)
                            != request.py_seq_slot
                        )
                        delta_read_seq_slot = (
                            mrope_dummy_seq_slot
                            if request.is_dummy or request.py_seq_slot is None
                            else request.py_seq_slot
                        )
                        if update_mrope_delta:
                            multimodal_params = MultimodalParams(
                                multimodal_data={
                                    "mrope_config": {"mrope_position_deltas": mrope_position_delta}
                                }
                            )
                            mrope_delta_write_seq_slots.append(request.py_seq_slot)
                            multimodal_params_list.append(multimodal_params)
                            request.py_mrope_delta_cache_slot = request.py_seq_slot
                        for beam in range(beam_width):
                            # Locate this beam's single token in the flat array.
                            token_start = len(position_ids) - beam_width + beam
                            if gen_mrope_position_ids is None:
                                assert batched_mrope_generation_updates is not None
                                batched_mrope_generation_updates.append(
                                    (token_start, past_seen_token_num, mrope_position_delta)
                                )
                            else:
                                mrope_position_ids.append(
                                    (token_start, token_start + 1, gen_mrope_position_ids)
                                )
                            mrope_delta_read_seq_slots.append(delta_read_seq_slot)
                    else:
                        # No MRoPE metadata for this request (text-only prompt
                        # on an MRoPE model): its delta is zero by construction,
                        # so read the reserved zero slot instead of skipping the
                        # append. The kernel indexes ``mrope_position_deltas``
                        # by *generation batch index*
                        # (decoderMaskedMultiheadAttentionTemplate.h), so a list
                        # that is sparse w.r.t. the generation batch would
                        # silently shift every later request onto another
                        # request's delta. No ``mrope_position_ids`` span is
                        # recorded: the broadcast scalar position is already
                        # this request's answer on all three axes.
                        for _ in range(beam_width):
                            mrope_delta_read_seq_slots.append(mrope_dummy_seq_slot)
                # Equivalent to the original `is_generation_admission and
                # request.py_multimodal_data`. The batch-level flag is checked
                # first so non-multimodal models pay one LOAD_FAST per request
                # instead of LOAD_ATTR(py_multimodal_data) + LOAD_ATTR(py_batch_idx).
                if (
                    _has_any_multimodal_request
                    and request.py_multimodal_data
                    and request.py_batch_idx is None
                ):
                    strip_mm_data_for_generation(request.py_multimodal_data)

                request.py_batch_idx = request.py_seq_slot
                extra_inputs.add_generation_request(request, repeat=beam_width)
                if request.is_cuda_graph_dummy:
                    # beam_width token rows were added without input ids.
                    unwritten_input_id_rows.append(
                        (ctx_rows + len(position_ids) - beam_width, ctx_rows + len(position_ids))
                    )
                # Do not add a gen_request_seq_slot for CUDA graph dummy requests
                # to prevent access errors due to None values
                if not request.is_cuda_graph_dummy:
                    gen_request_seq_slots.append(request.py_seq_slot)

        if _use_mrope and not has_gen_mrope_delta:
            # Every generation request in this batch resolved to the zero slot,
            # so the gathered deltas would be an all-zero vector -- identical to
            # passing no deltas at all. Dropping the list keeps the steady-state
            # generation fast path (which requires the mrope lists to be empty)
            # reachable for text-only batches on MRoPE models.
            mrope_delta_read_seq_slots.clear()

        host.n_gen = _n_gen
        host.n_cuda_graph_dummy = _n_cuda_graph_dummy
        host.has_any_multimodal_request = _has_any_multimodal_request
        if _n_gen > 0:
            host.beam_width = beam_width

    def _stage_spec_overlap_inputs(
        self,
        host: HostInputs,
        input_ids: list[int],
        new_tokens: torch.Tensor,
        new_tokens_lens: torch.Tensor,
        next_draft_tokens: torch.Tensor,
        tokens_per_step: int,
        first_previous_request: int,
    ) -> bool:
        """Write an overlap-scheduled speculative step's inputs with one upload and one launch.

        Sets ``host.host_position_ids``; returns False, having written nothing, when the
        previous step's outputs are not int32 or narrower than this step, or when the rows
        before the in-flight requests do not take ``tokens_per_step`` tokens each.
        """
        if (
            host.previous_batch_token_start != first_previous_request * tokens_per_step
            or new_tokens.dim() != 3
            or new_tokens.shape[0] < tokens_per_step
            or new_tokens.shape[2] != 1
            or next_draft_tokens.dim() != 2
            or next_draft_tokens.shape[1] < tokens_per_step - 1
            or any(
                tensor.dtype != torch.int32
                for tensor in (new_tokens, new_tokens_lens, next_draft_tokens)
            )
        ):
            return False
        position_ids = apply_position_id_offset(host.lists.position_ids, model=self.model)
        # The acceptance-count and gather-id segments stay empty: the step has no acceptance
        # counts to stage, and the gather ids keep their cached upload (_gather_ids_buffer).
        segments = (
            input_ids,
            host.lists.draft_tokens,
            (),
            host.lists.previous_batch_indices,
            position_ids,
            (),
        )
        segment_ends = list(itertools.accumulate(len(segment) for segment in segments))
        host_values = np.fromiter(
            itertools.chain.from_iterable(segments), dtype=np.int32, count=segment_ends[-1]
        )
        stage_spec_overlap_inputs(
            self._host_uploader.upload("spec_overlap_inputs", torch.from_numpy(host_values)),
            segment_ends,
            self._buffers.input_ids_cuda,
            self._buffers.draft_tokens_cuda,
            self._buffers.draft_tokens_cuda,
            self._buffers.previous_batch_indices_cuda,
            self._buffers.position_ids_cuda,
            self._buffers.gather_ids_cuda,
            self._buffers.previous_pos_id_offsets_cuda,
            self._buffers.previous_kv_lens_offsets_cuda,
            new_tokens,
            next_draft_tokens,
            new_tokens_lens,
            first_previous_request,
            tokens_per_step,
        )
        self._staged_previous_batch_indices = list(host.lists.previous_batch_indices)
        host.host_position_ids = torch.from_numpy(host_values[segment_ends[3] : segment_ends[4]])
        return True

    def _copy_token_ids_to_device(
        self,
        host: HostInputs,
        scheduled_requests: ScheduledRequests,
        new_tokens_device: torch.Tensor | None,
        new_tokens_lens_device: torch.Tensor | None,
        next_draft_tokens_device: torch.Tensor | None,
        runtime_draft_len: int,
        *,
        attn_metadata: AttentionMetadata,
        enable_spec_decode: bool,
    ) -> None:
        input_ids = host.lists.input_ids
        draft_tokens = host.lists.draft_tokens
        position_ids = host.lists.position_ids
        draft_lens = host.lists.draft_lens
        previous_batch_indices = host.lists.previous_batch_indices
        extend_requests = host.lists.extend_requests
        extend_dummy_requests = host.lists.extend_dummy_requests

        previous_batch_len = len(previous_batch_indices)
        self._dspark_prev_covers_batch = previous_batch_len > 0 and previous_batch_len == len(
            extend_requests
        ) - len(extend_dummy_requests)

        def previous_seq_slots_device() -> torch.Tensor:
            previous_slots = self._buffers.previous_batch_indices_cuda[:previous_batch_len]
            if previous_batch_indices != self._staged_previous_batch_indices:
                previous_batch_indices_host = torch.tensor(
                    previous_batch_indices, dtype=torch.int, pin_memory=prefer_pinned()
                )
                previous_slots.copy_(previous_batch_indices_host, non_blocking=True)
                self._staged_previous_batch_indices = list(previous_batch_indices)
            return previous_slots

        def previous_pos_indices_device(tokens_per_request: Sequence[int]) -> int:
            """Upload each previous-batch token's slot; returns the number of tokens."""
            previous_pos_indices = [
                slot
                for slot, tokens in zip(previous_batch_indices, tokens_per_request)
                for _ in range(tokens)
            ]
            previous_batch_tokens = len(previous_pos_indices)
            if previous_pos_indices != self._staged_previous_pos_indices:
                previous_pos_indices_host = torch.tensor(
                    previous_pos_indices, dtype=torch.int, pin_memory=prefer_pinned()
                )
                self._buffers.previous_pos_indices_cuda[0:previous_batch_tokens].copy_(
                    previous_pos_indices_host, non_blocking=True
                )
                self._staged_previous_pos_indices = previous_pos_indices
            return previous_batch_tokens

        if scheduled_requests.is_attention_dp_phase_idle:
            # Graph padding normally reuses an existing input buffer. An idle
            # rank has no real row to initialize that buffer on its first step.
            input_ids = [1] * len(position_ids)
            host.lists.unwritten_input_id_rows.clear()
        ctx_slot = host.ctx_slot
        ctx_rows = host.num_ctx_tokens if ctx_slot is not None else 0
        num_tokens = ctx_rows + len(input_ids)
        num_draft_tokens = len(draft_tokens)
        total_num_tokens = ctx_rows + len(position_ids)
        step_gather = self._step_input_gather if enable_spec_decode else None
        self._check_token_capacity(total_num_tokens)
        # An open copy-plan pack owns the step's copies: keep the per-buffer copies then.
        staged = (
            self._spec_overlap_staging
            and enable_spec_decode
            and not device_copy.is_open()
            and next_draft_tokens_device is not None
            and previous_batch_len > 0
            and self._stage_spec_overlap_inputs(
                host,
                input_ids,
                new_tokens_device,
                new_tokens_lens_device,
                next_draft_tokens_device,
                self.get_runtime_tokens_per_gen_step(runtime_draft_len),
                len(extend_requests) - len(extend_dummy_requests) - previous_batch_len,
            )
        )
        # if exist requests that do not have previous batch, copy input_ids and draft_tokens
        if num_tokens > 0 and not staged:
            if ctx_slot is not None:
                if input_ids:
                    ctx_slot.ids_np[ctx_rows:num_tokens] = input_ids
                input_ids_t = ctx_slot.ids[:num_tokens]
            else:
                input_ids_t = torch.tensor(
                    input_ids,
                    dtype=torch.int,
                    pin_memory=prefer_pinned() and not device_copy.merges_now(CopySite.INPUT_IDS),
                )
            dest = self._buffers.input_ids_cuda[:num_tokens]
            device_copy.copy(CopySite.INPUT_IDS, dest, input_ids_t)
            if ctx_slot is not None:
                ctx_slot.record(dest)

        if num_draft_tokens > 0 and not staged:
            draft_tokens_t = torch.tensor(
                draft_tokens,
                dtype=torch.int,
                pin_memory=prefer_pinned()
                and not device_copy.merges_now(CopySite.INPUT_DRAFT_TOKENS),
            )
            device_copy.copy(
                CopySite.INPUT_DRAFT_TOKENS,
                self._buffers.draft_tokens_cuda[: len(draft_tokens_t)],
                draft_tokens_t,
            )
        step_fold = (
            self.runtime_hooks.spec_step_fold
            if self._config.is_spec_decode and not self._dspark_trims_submitted_tokens
            else None
        )
        fold_rows = None
        fold_staged = False
        if step_fold is not None:
            # A decode-only step's generation rows; the model's forward may stage the next
            # step's inputs for exactly these rows (see SpecStepFold).
            fold_rows = (
                [request.py_seq_slot for request in extend_requests]
                if scheduled_requests.num_context_requests == 0
                else None
            )
            if fold_rows is not None and any(slot is None for slot in fold_rows):
                fold_rows = None
            fold_staged = step_fold.begin_step(fold_rows, len(extend_requests))
        if next_draft_tokens_device is not None and not staged:
            runtime_tokens_per_gen_step = self.get_runtime_tokens_per_gen_step(runtime_draft_len)
            runtime_draft_token_buffer_width = runtime_tokens_per_gen_step - 1
            num_extend_reqeust_wo_dummy = len(extend_requests) - len(extend_dummy_requests)
            # The previous forward already staged this step's inputs when it ran for exactly
            # these rows and this step adds nothing of its own.
            inputs_staged = (
                fold_staged
                and len(extend_dummy_requests) == 0
                and num_tokens == 0
                and num_draft_tokens == 0
                and previous_batch_len == len(extend_requests)
                and previous_batch_indices == fold_rows
            )
            if not inputs_staged and step_fold is not None and previous_batch_len > 0:
                previous_slots = previous_seq_slots_device()
                previous_pos_indices_device([runtime_tokens_per_gen_step] * previous_batch_len)
                inputs_staged = step_fold.gather(
                    new_tokens_device,
                    next_draft_tokens_device,
                    new_tokens_lens_device,
                    previous_slots,
                    self._buffers.previous_pos_indices_cuda,
                    previous_batch_len,
                    runtime_tokens_per_gen_step,
                    runtime_draft_token_buffer_width,
                    num_tokens,
                    num_draft_tokens,
                    num_extend_reqeust_wo_dummy - previous_batch_len,
                )
            # The offsets of requests without a previous batch and of dummy
            # requests must read 0. On a CUDA graph step (no token padding)
            # where every row is a request with a previous batch, the gathers
            # below overwrite all rows _preprocess_inputs reads, so the buffers
            # need no zeroing first.
            if not inputs_staged and not (
                not self._dspark_trims_submitted_tokens
                and attn_metadata.is_cuda_graph
                and previous_batch_len == num_extend_reqeust_wo_dummy
                and not extend_dummy_requests
                and not host.lists.generation_requests
                and scheduled_requests.num_context_requests == 0
            ):
                self._buffers.previous_pos_id_offsets_cuda.zero_()
                self._buffers.previous_kv_lens_offsets_cuda.zero_()

            if previous_batch_len > 0 and not inputs_staged:
                previous_slots = previous_seq_slots_device()
                is_ragged_gen = host.previous_batch_tokens_per_request is not None and any(
                    tokens != runtime_tokens_per_gen_step
                    for tokens in host.previous_batch_tokens_per_request
                )
                tokens_per_request = host.previous_batch_tokens_per_request
                if tokens_per_request is None:
                    tokens_per_request = [runtime_tokens_per_gen_step] * previous_batch_len
                previous_batch_tokens = previous_pos_indices_device(tokens_per_request)

                # The order of requests in a batch: [context requests, generation requests]
                # generation requests: ['requests that do not have previous batch', 'requests that
                # already have previous batch', 'dummy requests']
                #   1) 'requests that do not have previous batch': disable overlap scheduler or the
                #      first step in the generation server of disaggregated serving.
                #   2) 'requests that already have previous batch': previous iteration's requests.
                #   3) 'dummy requests': pad dummy requests for CUDA graph or attention dp.
                # Therefore, both of self._buffers.previous_pos_id_offsets_cuda and
                # self._buffers.previous_kv_lens_offsets_cuda are also 3 segments.
                #   For 1) 'requests that do not have previous batch': disable overlap scheduler or
                #          the first step in the generation server of disaggregated serving.
                #       Set these requests' previous_pos_id_offsets and previous_kv_lens_offsets to
                #       '0' to skip the value changes in _preprocess_inputs.
                #       Zeroed above.
                #   For 2) 'requests that already have previous batch': enable overlap scheduler.
                #       Set their previous_pos_id_offsets and previous_kv_lens_offsets according to
                #       new_tokens_lens_device.
                #   For 3) 'dummy requests': pad dummy requests for CUDA graph or attention dp.
                #       Zeroed above.
                previous_begin = num_extend_reqeust_wo_dummy - previous_batch_len
                pos_offsets_start = (
                    host.previous_batch_token_start
                    if host.previous_batch_token_start is not None
                    else previous_begin * runtime_tokens_per_gen_step
                )
                if (
                    is_ragged_gen
                    or step_gather is None
                    or not step_gather.gather(
                        new_tokens_device,
                        next_draft_tokens_device,
                        new_tokens_lens_device,
                        self._buffers.previous_batch_indices_cuda,
                        self._buffers.previous_pos_indices_cuda,
                        previous_batch_len,
                        runtime_tokens_per_gen_step,
                        runtime_draft_token_buffer_width,
                        self._buffers.input_ids_cuda,
                        num_tokens,
                        self._buffers.draft_tokens_cuda,
                        num_draft_tokens,
                        self._buffers.previous_pos_id_offsets_cuda,
                        pos_offsets_start,
                        self._buffers.previous_kv_lens_offsets_cuda,
                        previous_begin,
                    )
                ):
                    # previous input ids
                    if is_ragged_gen:
                        token_rows, token_cols = self._ragged_gather_indices(
                            previous_batch_indices, host.previous_batch_tokens_per_request
                        )
                        new_tokens = new_tokens_device.transpose(0, 1)[
                            token_rows, token_cols
                        ].flatten()
                    else:
                        new_tokens = new_tokens_device.transpose(0, 1)[
                            previous_slots, :runtime_tokens_per_gen_step
                        ].flatten()
                    self._buffers.input_ids_cuda[
                        num_tokens : num_tokens + previous_batch_tokens
                    ].copy_(new_tokens, non_blocking=True)

                    # previous draft tokens
                    if is_ragged_gen:
                        previous_batch_draft_tokens = previous_batch_tokens - previous_batch_len
                        if previous_batch_draft_tokens > 0:
                            draft_rows, draft_cols = self._ragged_gather_indices(
                                previous_batch_indices,
                                [tokens - 1 for tokens in host.previous_batch_tokens_per_request],
                            )
                            self._buffers.draft_tokens_cuda[
                                num_draft_tokens : num_draft_tokens + previous_batch_draft_tokens
                            ].copy_(
                                next_draft_tokens_device[draft_rows, draft_cols].flatten(),
                                non_blocking=True,
                            )
                    elif runtime_draft_token_buffer_width > 0:
                        previous_batch_draft_tokens = (
                            previous_batch_len * runtime_draft_token_buffer_width
                        )
                        self._buffers.draft_tokens_cuda[
                            num_draft_tokens : num_draft_tokens + previous_batch_draft_tokens
                        ].copy_(
                            next_draft_tokens_device[
                                previous_slots, :runtime_draft_token_buffer_width
                            ].flatten(),
                            non_blocking=True,
                        )
                    # prepare data for the preprocess inputs
                    if is_ragged_gen:
                        tokens_per_previous_request = torch.tensor(
                            host.previous_batch_tokens_per_request,
                            dtype=torch.long,
                            pin_memory=prefer_pinned(),
                        ).to(new_tokens_lens_device.device, non_blocking=True)
                        previous_kv_len_offsets = (
                            new_tokens_lens_device[previous_slots] - tokens_per_previous_request
                        ).clamp_(min=-(runtime_draft_len + 1), max=runtime_draft_len + 1)
                    else:
                        kv_len_offsets_device = new_tokens_lens_device - runtime_tokens_per_gen_step
                        previous_kv_len_offsets = kv_len_offsets_device[previous_slots]
                    self._buffers.previous_pos_id_offsets_cuda[
                        pos_offsets_start : pos_offsets_start + previous_batch_tokens
                    ].copy_(
                        new_tokens_lens_device[
                            self._buffers.previous_pos_indices_cuda[0:previous_batch_tokens]
                        ],
                        non_blocking=True,
                    )
                    self._buffers.previous_kv_lens_offsets_cuda[
                        previous_begin:num_extend_reqeust_wo_dummy
                    ].copy_(previous_kv_len_offsets, non_blocking=True)

        elif next_draft_tokens_device is None and new_tokens_device is not None:
            seq_slots_device = previous_seq_slots_device()
            max_draft_len = max(draft_lens)
            new_tokens = new_tokens_device[
                : max_draft_len + 1, seq_slots_device, : self._config.max_beam_width
            ]
            self._buffers.input_ids_cuda[
                num_tokens : num_tokens + previous_batch_len * self._config.max_beam_width
            ].copy_(new_tokens.flatten(), non_blocking=True)

        if (
            not self._config.disable_overlap_scheduler
            and next_draft_tokens_device is None
            and (
                len(extend_requests) > 0
                or (enable_spec_decode and len(host.lists.generation_requests) > 0)
            )
        ):
            # When no previous speculative device tensors are carried into this
            # step (warmup, or after retiring previous_batch before a context
            # step), host position_ids and kv_lens are already exact. Zero both
            # offset buffers so preprocess_inputs does not reapply stale
            # speculative offsets from an earlier step.
            self._buffers.previous_pos_id_offsets_cuda.zero_()
            self._buffers.previous_kv_lens_offsets_cuda.zero_()

        # The host copy covers input_ids_cuda[:num_tokens] and the device copies
        # cover the previous-batch rows; padding-request rows are covered by
        # neither, so without this the embedding would gather stale contents
        # of the uninitialized buffer, which may exceed the vocabulary size.
        _zero_fill_row_spans(self._buffers.input_ids_cuda, host.lists.unwritten_input_id_rows)

        host.num_tokens = num_tokens
        host.total_num_tokens = total_num_tokens
        host.previous_batch_len = previous_batch_len

    def _copy_position_ids_to_device(
        self,
        host: HostInputs,
        *,
        batched_mrope_generation_updates: Sequence[tuple[int, int, torch.Tensor]] | None = None,
    ) -> None:
        if host.host_position_ids is not None:
            # The speculative overlap staging wrote the positions with the token ids.
            return
        total_num_tokens = host.total_num_tokens
        if host.ctx_slot is not None:
            if host.lists.position_ids:
                host.ctx_slot.positions_np[host.num_ctx_tokens : total_num_tokens] = (
                    apply_position_id_offset(host.lists.position_ids, model=self.model)
                )
            host_position_ids = host.ctx_slot.positions[:total_num_tokens]
        else:
            position_ids = apply_position_id_offset(host.lists.position_ids, model=self.model)
            host_position_ids = torch.tensor(
                position_ids,
                dtype=torch.int,
                pin_memory=prefer_pinned()
                and not (
                    not self._config.use_mrope
                    and device_copy.merges_now(CopySite.INPUT_POSITION_IDS)
                ),
            )
        # Use the (3,1,N) MRoPE layout whenever the model declares MRoPE, even
        # for text-only batches: keeping position_ids rank-consistent between
        # warmup and serving keeps torch.compile guards stable, so piecewise
        # CUDA graphs captured at warmup remain usable at runtime.
        if self._config.use_mrope:
            # Mixed batches may have only some requests with multimodal MRoPE
            # data. Seed the full (3,1,N) buffer from scalar position_ids
            # (text-only tokens get the same value on all 3 axes), then
            # overwrite only the multimodal spans with their real MRoPE coords.
            self._buffers.position_ids_cuda[:total_num_tokens].copy_(
                host_position_ids, non_blocking=True
            )
            # Broadcast [N] to [3,1,N]: default for text-only tokens.
            self._buffers.mrope_position_ids_cuda[:, :, :total_num_tokens].copy_(
                self._buffers.position_ids_cuda[:total_num_tokens].view(1, 1, -1).expand(3, 1, -1),
                non_blocking=True,
            )
            # Overwrite multimodal spans with per-axis MRoPE positions.
            for start_idx, end_idx, segment in _coalesce_device_mrope_spans(
                host.lists.mrope_position_ids
            ):
                if segment.ndim != 3:
                    raise RuntimeError(
                        f"Expected 3D mrope_position_ids, got shape {tuple(segment.shape)}"
                    )
                if segment.shape[0] != 3 and segment.shape[-1] == 3:
                    logger.warning(
                        f"Transposing unexpected mrope_position_ids shape from {tuple(segment.shape)}"
                    )
                    segment = segment.transpose(0, 2).contiguous()
                if segment.shape[:2] != (3, 1):
                    raise RuntimeError(
                        f"Unexpected mrope_position_ids shape {tuple(segment.shape)} for span {start_idx}:{end_idx}"
                    )
                segment = segment.contiguous()
                if segment.device.type == "cpu":
                    segment = maybe_pin_memory(segment)
                self._buffers.mrope_position_ids_cuda[:, :, start_idx:end_idx].copy_(
                    segment[:, :, : end_idx - start_idx], non_blocking=True
                )
            if batched_mrope_generation_updates:
                rows, positions, deltas = zip(*batched_mrope_generation_updates)
                indices_and_positions = torch.tensor(
                    (rows, positions), dtype=torch.long, pin_memory=prefer_pinned()
                ).to(device=self._buffers.mrope_position_ids_cuda.device, non_blocking=True)
                generation_positions = torch.cat([delta.reshape(1) for delta in deltas])
                generation_positions.add_(indices_and_positions[1])
                self._buffers.mrope_position_ids_cuda.index_copy_(
                    2,
                    indices_and_positions[0],
                    generation_positions.view(1, 1, -1).expand(3, 1, -1),
                )
        else:
            position_ids_cuda = self._buffers.position_ids_cuda[:total_num_tokens]
            if device_copy.current() is not None:
                device_copy.copy(CopySite.INPUT_POSITION_IDS, position_ids_cuda, host_position_ids)
            else:
                step_inputs.copy_(position_ids_cuda, host_position_ids)
            if host.ctx_slot is not None:
                host.ctx_slot.record(position_ids_cuda)

        host.host_position_ids = host_position_ids

    def _prepare_attn_metadata(
        self,
        host: HostInputs,
        scheduled_requests: ScheduledRequests,
        kv_cache_manager: KVCacheManager | KVCacheManagerV2,
        attn_metadata: AttentionMetadata,
        cache_indirection_buffer: torch.Tensor | None,
        spec_config: DecodingBaseConfig | None,
        *,
        enable_spec_decode: bool,
        is_dummy: bool,
        trtllm_gen_jit_warmup: bool,
    ) -> None:
        if isinstance(attn_metadata, TrtllmCoreMetadata):
            self._prepare_metadata_v2(
                host,
                scheduled_requests,
                attn_metadata,
                spec_config,
                enable_spec_decode=enable_spec_decode,
                trtllm_gen_jit_warmup=trtllm_gen_jit_warmup,
            )
            return

        num_cached_tokens_per_seq = host.lists.num_cached_tokens_per_seq
        gen_request_seq_slots = host.lists.gen_request_seq_slots
        extend_requests = host.lists.extend_requests

        if self.mapping.has_cp_helix():
            # A non-None owned-count list is what arms
            # _helix_spec_tokens_valid, and the per-token slots/bounds that
            # flag gates are only ever filled by recompute_helix_spec_buffers,
            # which preprocess_inputs runs under enable_spec_decode. Gate the
            # hand-off here, at the single choke point, so no packing loop can
            # arm the spec path for ordinary helix generation and send its
            # consumers to uninitialized buffers.
            helix_spec_active = bool(enable_spec_decode and host.lists.helix_owned_new_tokens)
            attn_metadata.update_helix_param(
                helix_position_offsets=host.lists.helix_position_offsets,
                helix_is_inactive_rank=host.lists.helix_is_inactive_rank,
                helix_owned_new_tokens=(
                    host.lists.helix_owned_new_tokens if helix_spec_active else None
                ),
            )

        # Attention sizes its generation rows by the static draft ceiling
        # unless told the step's window, which both the confidence scheduler
        # and a draft length schedule can shorten.
        if self._dspark_trims_submitted_tokens or dspark_schedules_draft_len(spec_config):
            self._publish_gen_token_layout(
                attn_metadata,
                scheduled_requests.generation_requests,
                runtime_draft_len=host.runtime_draft_len,
            )
        refresh_seq_lens = not attn_metadata.is_cuda_graph
        if (
            not refresh_seq_lens
            and getattr(attn_metadata, "is_ragged_verify", False)
            and attn_metadata.seq_lens is not None
            and len(host.lists.sequence_lengths) == attn_metadata.seq_lens.shape[0]
        ):
            refresh_seq_lens = True
        if refresh_seq_lens:
            # Assumes seq lens do not change between CUDA graph invocations. This applies
            # to draft sequences too. This means that all draft sequences must be padded.
            attn_metadata.seq_lens = torch.tensor(
                host.lists.sequence_lengths,
                dtype=torch.int,
                pin_memory=prefer_pinned(),
            )

        num_generation_requests = len(gen_request_seq_slots)
        # Cache indirection is only used for beam search on generation requests
        if self.use_beam_search and num_generation_requests > 0:
            if cache_indirection_buffer is not None:
                # Copy cache indirection to local buffer with offsets changing:  seq_slots[i] -> i
                # Convert to GPU tensor to avoid implicit sync
                gen_request_seq_slots_tensor = torch.tensor(
                    gen_request_seq_slots, dtype=torch.long, pin_memory=prefer_pinned()
                ).to(device="cuda", non_blocking=True)
                # Gather straight into the persistent attention buffer: one
                # kernel and no temporary (the rows are [beam, max_seq_len]).
                torch.index_select(
                    cache_indirection_buffer,
                    0,
                    gen_request_seq_slots_tensor,
                    out=self._buffers.cache_indirection[:num_generation_requests],
                )
            if cache_indirection_buffer is not None or is_dummy:
                attn_metadata.beam_width = self._config.max_beam_width
        else:
            attn_metadata.beam_width = 1

        attn_metadata.request_ids = host.lists.request_ids
        attn_metadata.prompt_lens = host.lists.prompt_lengths
        attn_metadata.num_contexts = scheduled_requests.num_context_requests
        remote_tail_modes = {
            getattr(request, "py_csa2_remote_tail_mode", None)
            for request in scheduled_requests.context_requests
        }
        remote_tail_modes.discard(None)
        if remote_tail_modes:
            from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderCheckpoint, EncoderReplay

            remote_tail_mode = next(iter(remote_tail_modes))
            if len(remote_tail_modes) != 1 or (
                remote_tail_mode == "source"
                and any(
                    getattr(request, "py_csa2_remote_tail_mode", None) is None
                    for request in scheduled_requests.context_requests
                )
            ):
                raise ValueError("CSA2 remote-tail source context batches must be homogeneous")
            attn_metadata.csa2_remote_tail_mode = remote_tail_mode
            context_starts = []
            for request in scheduled_requests.context_requests:
                mode = getattr(request, "py_csa2_remote_tail_mode", None)
                if mode is not None:
                    context_starts.append(request.py_csa2_remote_tail_start)
                else:
                    recovery = getattr(request, "py_ced_replay", None)
                    if isinstance(recovery, EncoderReplay):
                        context_starts.append(recovery.start)
                    elif isinstance(recovery, EncoderCheckpoint):
                        context_starts.append(recovery.global_end)
                    else:
                        context_starts.append(0)
            attn_metadata.csa2_remote_tail_starts = context_starts
        else:
            attn_metadata.csa2_remote_tail_mode = None
            attn_metadata.csa2_remote_tail_starts = []
        # Use num_chunked_ctx_requests to record the number of extend context requests,
        # so that we can update the kv_lens_cuda correctly in preprocess_inputs.
        attn_metadata.num_chunked_ctx_requests = 0
        if (
            enable_spec_decode
            and spec_config.spec_dec_mode.extend_ctx(self._config.attention_backend)
            and spec_config.is_linear_tree
        ):
            # For the tree decoding, we want to use XQA to process the draft tokens for the target model.
            # Therefore, we do not treat them as the chunked context requests.
            attn_metadata.num_contexts += len(extend_requests)
            attn_metadata.num_chunked_ctx_requests = len(extend_requests)

        attn_metadata.kv_cache_params = KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=num_cached_tokens_per_seq,
            num_extra_kv_tokens=get_num_extra_kv_tokens(spec_config),
            use_full_generation_page_table=(
                self._should_use_full_generation_page_table(spec_config, attn_metadata)
            ),
        )
        attn_metadata.kv_cache_manager = kv_cache_manager
        if host.locality_domain_reorder:
            self._set_locality_domain_splits(
                host, scheduled_requests, kv_cache_manager, attn_metadata
            )

        # Some sparse backends (RocketKV) clamp
        # kv_cache_params.num_cached_tokens_per_seq in place during prepare(),
        # and KVCacheParams holds the list by reference. Snapshot the true
        # pre-prepare counts so the steady-gen recording below stores values
        # that the per-step prepare() can re-clamp from scratch.
        num_cached_tokens_snapshot = list(num_cached_tokens_per_seq)
        prepare_context_replay = getattr(attn_metadata, "prepare_context_replay", None)
        if prepare_context_replay is not None:
            prepare_context_replay(
                scheduled_requests.context_requests,
                allow_final_window=self.replays_final_windows_only(),
            )
        attn_metadata.prepare()
        host.num_cached_tokens_snapshot = num_cached_tokens_snapshot
        host.remote_tail_modes = remote_tail_modes

    def _set_locality_domain_splits(
        self,
        host: HostInputs,
        scheduled_requests: ScheduledRequests,
        kv_cache_manager: KVCacheManagerV2,
        attn_metadata: AttentionMetadata,
    ) -> None:
        """Record the per-domain request and token boundaries for fork-join attention.

        The single ``attn_metadata.kv_cache_manager`` is shared across domains:
        V2 addresses every domain through global block indices.
        """
        attn_metadata.locality_domain_enabled = True
        num_locality_domains = kv_cache_manager.num_locality_domains
        sequence_lengths = host.lists.sequence_lengths
        num_ctx_requests = host.num_ctx_requests

        # Context rows keep the scheduler order under chunked prefill, so the
        # split follows ownership only when the domains are contiguous.
        per_locality_domain_ctx_reqs, per_locality_domain_ctx_tokens = locality_domain_row_splits(
            scheduled_requests.context_requests,
            sequence_lengths[:num_ctx_requests],
            num_locality_domains,
            positional=False,
        )

        # Rows are packed extend then generation, which is not the domain-sorted
        # order once the categories mix, so count from the packed list.
        per_locality_domain_gen_reqs, per_locality_domain_gen_tokens = locality_domain_row_splits(
            host.lists.extend_requests + host.lists.generation_requests,
            sequence_lengths[num_ctx_requests:],
            num_locality_domains,
            positional=num_ctx_requests == 0,
        )

        attn_metadata.locality_domain_ctx_req_splits = [0] + list(
            accumulate(per_locality_domain_ctx_reqs)
        )
        attn_metadata.locality_domain_gen_req_splits = [0] + list(
            accumulate(per_locality_domain_gen_reqs)
        )
        attn_metadata.locality_domain_ctx_token_splits = [0] + list(
            accumulate(per_locality_domain_ctx_tokens)
        )
        attn_metadata.locality_domain_gen_token_splits = [0] + list(
            accumulate(per_locality_domain_gen_tokens)
        )
        attn_metadata.locality_domain_num_ctx_tokens = per_locality_domain_ctx_tokens
        attn_metadata.locality_domain_num_gen_tokens = per_locality_domain_gen_tokens

    def _backend_step_inputs(
        self, attn_metadata: TrtllmCoreMetadata, scheduled_requests: ScheduledRequests
    ) -> Any:
        """The step inputs that only the attention backend of this metadata reads, or None."""
        from tensorrt_llm._torch.attention.metadata.csa2 import CSA2Metadata, CSA2StepInputs

        if attn_metadata.get_metadata(CSA2Metadata) is None:
            return None
        assert not any(
            getattr(request, "py_csa2_remote_tail_mode", None) is not None
            for request in scheduled_requests.context_requests
        ), "CSA2 remote-tail replay is not supported with TRTLLM_ATTENTION_METADATA_VERSION=v2"
        return CSA2StepInputs(
            context_requests=tuple(scheduled_requests.context_requests),
            allow_final_window=self.replays_final_windows_only(),
        )

    def _prepare_metadata_v2(
        self,
        host: HostInputs,
        scheduled_requests: ScheduledRequests,
        attn_metadata: TrtllmCoreMetadata,
        spec_config: DecodingBaseConfig | None,
        *,
        enable_spec_decode: bool,
        trtllm_gen_jit_warmup: bool,
    ) -> None:
        """Prepare attention metadata v2 from the step inputs."""
        num_contexts = scheduled_requests.num_context_requests
        spec = None
        if enable_spec_decode:
            spec_dec_mode = spec_config.spec_dec_mode
            num_extend_ctx_requests = 0
            if (
                spec_dec_mode.extend_ctx(self._config.attention_backend)
                and spec_config.is_linear_tree
            ):
                # Verify rows that run as the step's trailing context rows.
                num_extend_ctx_requests = len(host.lists.extend_requests)
                num_contexts += num_extend_ctx_requests
            # A parallel-draft mode states its width as a total of draft tokens.
            max_total_draft_tokens = (
                self._config.original_max_total_draft_tokens
                if spec_dec_mode.is_parallel_draft()
                else self._config.spec_dec_max_total_draft_tokens
            )
            spec = SpecStepInputs(
                spec_dec_mode=spec_dec_mode,
                runtime_draft_len=host.runtime_draft_len,
                max_total_draft_tokens=max_total_draft_tokens,
                is_spec_dec_tree=not spec_config.is_linear_tree,
                is_spec_dec_dynamic_tree=bool(getattr(spec_config, "use_dynamic_tree", False)),
                tokens_per_gen_step=self.get_runtime_tokens_per_gen_step(host.runtime_draft_len),
                num_extend_ctx_requests=num_extend_ctx_requests,
            )
        num_cached_tokens_per_seq = host.lists.num_cached_tokens_per_seq
        inputs = BatchInputs(
            seq_lens=torch.tensor(
                host.lists.sequence_lengths, dtype=torch.int, pin_memory=prefer_pinned()
            ),
            num_contexts=num_contexts,
            request_ids=host.lists.request_ids,
            prompt_lens=host.lists.prompt_lengths,
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=num_cached_tokens_per_seq,
                num_extra_kv_tokens=get_num_extra_kv_tokens(spec_config),
            ),
            spec=spec,
            trtllm_gen_jit_warmup=trtllm_gen_jit_warmup,
            backend_inputs=self._backend_step_inputs(attn_metadata, scheduled_requests),
        )
        attn_metadata.padded_num_tokens = None
        attn_metadata.prepare_all(inputs)
        # Refresh FMHA per-step plans on the target core (never the draft set).
        from tensorrt_llm._torch.attention.backends.fmha.registry import (
            step_planning_fmha_lib_classes,
        )

        for fmha_cls in step_planning_fmha_lib_classes():
            fmha_cls.plan_step(attn_metadata)
        # The draft layers of a linear chain read a second set of metadata.
        if spec is not None and spec.runtime_draft_len > 0:
            draft_metadata = getattr(attn_metadata, "draft_metadata", None)
            if draft_metadata is not None:
                draft_metadata.prepare_all(inputs)
        host.num_cached_tokens_snapshot = list(num_cached_tokens_per_seq)
        host.remote_tail_modes = set()

    def _pad_inputs(
        self,
        host: HostInputs,
        scheduled_requests: ScheduledRequests,
        attn_metadata: AttentionMetadata,
        spec_metadata: SpecMetadata | None,
        gather_context_logits: bool,
        *,
        is_dummy: bool,
    ) -> None:
        total_num_tokens = host.total_num_tokens

        if spec_metadata is not None:
            # Set the per-batch counts here, before the attention-DP allgather
            # below: the allgather and prepare() must derive the DP token count
            # from the same fields (see SpecMetadata.dp_num_tokens). Use
            # scheduled_requests.num_generation_requests -- the same-named
            # local above excludes CUDA-graph dummies and would not match the
            # count prepare() uses.
            spec_metadata.num_tokens = total_num_tokens
            spec_metadata.num_generations = scheduled_requests.num_generation_requests
            spec_metadata.seq_lens = host.lists.sequence_lengths

        # Resolve row selection before the existing attention/spec count
        # exchange. Prefill graph padding is selected collectively below and
        # keeps the complete input shape on every rank.
        attn_metadata.padded_num_tokens = None
        prepare_adp_inputs = getattr(self.model, "prepare_adp_inputs", None)
        breakable_runner = self.breakable_cuda_graph_runner
        breakable_prefill = (
            self._config.prefill_cuda_graph_backend == PrefillCudaGraphBackend.BREAKABLE
            and breakable_runner is not None
        )
        if (
            self._config.enable_attention_dp or breakable_prefill
        ) and prepare_adp_inputs is not None:
            capture_context = (
                enable_breakable_cuda_graph()
                if breakable_prefill and breakable_runner.is_capturing
                else contextlib.nullcontext()
            )
            with capture_context:
                prepare_adp_inputs(
                    attn_metadata,
                    all_token_states_required=(
                        gather_context_logits
                        or (
                            spec_metadata is not None
                            and not isinstance(spec_metadata, DSparkSpecMetadata)
                        )
                    ),
                    requests=scheduled_requests.context_requests,
                )

        spec_all_rank_counts = None
        attn_all_rank_num_tokens = None
        if spec_metadata is not None and self._config.enable_attention_dp:
            (attn_all_rank_num_tokens, spec_all_rank_counts) = (
                self._get_all_rank_num_tokens_and_spec_counts(
                    attn_metadata,
                    spec_metadata,
                    self._step_context_count(host.num_ctx_requests),
                )
            )
        breakable_eligible = True
        if breakable_prefill:
            if attn_all_rank_num_tokens is None:
                attn_all_rank_num_tokens = self._exchange_token_counts(
                    attn_metadata, host.num_ctx_requests
                )
            replay_plan = getattr(attn_metadata, "decoder_replay_plan", None)
            layer_model = get_top_level_model(self.model)
            supports_mixed_breakable = getattr(
                layer_model, "disagg_remote_tail_replay", False
            ) and not getattr(layer_model, "disagg_context_only", False)
            # A wrapper that replays its text model's body (no encoder) builds the cached mRoPE
            # deltas outside that body. The Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3-VL-MoE,
            # Cosmos3 and Cosmos3 Edge bodies read them, so a replay would miss them. A decoder
            # model's position buffer already includes them.
            needs_fresh_inputs = host.lists.multimodal_params_list or (
                host.lists.mrope_delta_read_seq_slots
                and not isinstance(self.model, DecoderModelForCausalLM)
            )
            breakable_eligible = (
                replay_plan is None
                and (not needs_fresh_inputs or breakable_runner.stages_inputs)
                and not host.lists.prompt_embeds_src_rows
                and (
                    not host.remote_tail_modes
                    or (supports_mixed_breakable and host.remote_tail_modes == {"destination"})
                )
                and (
                    scheduled_requests.attention_dp_phase
                    not in (RemoteTailPhase.CONTEXT, RemoteTailPhase.MIXED)
                    or supports_mixed_breakable
                )
            )
            if replay_plan is not None and replay_plan.replays_local_tokens and not is_dummy:
                logger.debug(
                    "Breakable prefill CUDA graph is unavailable for batches that "
                    "compact decoder replay rows; using eager forward."
                )
        unpadded_all_rank_num_tokens = attn_all_rank_num_tokens
        virtual_num_tokens = self.pad_tokens(
            attn_metadata,
            total_num_tokens,
            host.num_ctx_requests,
            attn_all_rank_num_tokens,
            # Prefill graphs replay the embedding lookup from input ids. The
            # drafter runs outside them, so draft rows alone keep them.
            allow_prefill_cuda_graph=not host.lists.prompt_embeds_src_rows
            and (
                breakable_prefill
                or (
                    not host.remote_tail_modes
                    and scheduled_requests.attention_dp_phase
                    not in (RemoteTailPhase.CONTEXT, RemoteTailPhase.MIXED)
                )
            ),
        )
        if breakable_prefill and get_per_request_prefill_cuda_graph_flag():
            graph_available = breakable_eligible
            if not (breakable_runner.is_capturing or breakable_runner.is_warming_up):
                # An eager forward must receive the original token count. Warmup forwards run
                # eagerly, except those that capture the bucket graph's break graphs.
                graph_available = (
                    graph_available
                    and (not is_dummy or breakable_runner.is_capturing_break_graphs)
                    and not gather_context_logits
                    and breakable_runner.has_graph(virtual_num_tokens)
                )
            # Bucket selection is collective; combine eligibility and capture
            # availability in one vote before keeping any padding.
            if self._config.enable_attention_dp:
                graph_available = bool(
                    self.dist.tp_allgather_int64([int(graph_available)])[:, 0].all()
                )
            if not graph_available:
                set_per_request_prefill_cuda_graph_flag(False)
                attn_metadata.padded_num_tokens = None
                if self._config.enable_attention_dp:
                    attn_metadata.all_rank_num_tokens = unpadded_all_rank_num_tokens
                virtual_num_tokens = total_num_tokens

        host.spec_all_rank_counts = spec_all_rank_counts
        host.virtual_num_tokens = virtual_num_tokens
        self._publish_moe_graph_padding(total_num_tokens, virtual_num_tokens)

    def _prepare_context_draft(
        self,
        host: HostInputs,
        scheduled: ScheduledRequests,
        metadata: DFlashSpecMetadata,
        width: int,
    ) -> None:
        """Publish the final context row and consume its proposal once on the same slot."""
        pending, self._context_draft = self._context_draft, None
        metadata.context_draft = None
        if len(host.lists.request_ids) != 1 or self._config.disable_overlap_scheduler:
            return
        if scheduled.num_context_requests:
            request = scheduled.context_requests[0]
            if (
                request.is_dummy
                or not request.is_last_context_chunk
                or request.py_seq_slot is None
                or request.py_request_id != host.lists.request_ids[0]
                or not metadata.use_rejection_sampling
                or not width
            ):
                return
            worker = self._get_spec_worker()
            if isinstance(worker, SpecWorkerBase) and worker.supports_context_draft:
                self._context_draft = ContextDraft(request.py_request_id, request.py_seq_slot)
                metadata.context_draft = self._context_draft
        elif (
            pending is not None
            and pending.width == width > 0
            and host.lists.request_ids[0] == pending.request_id
            and host.lists.previous_batch_indices == [pending.slot]
            and len(scheduled.generation_requests) == 1
            and scheduled.generation_requests[0].py_seq_slot == pending.slot
        ):
            # The first verification uses its saved proposal and keeps its natural acceptance.
            if self._mark_real_drafts:
                if host.lists.draft_prob_lens:
                    host.lists.draft_prob_lens[0] = width
            elif pending.slot in host.lists.padding_gen_slots:
                host.lists.padding_gen_slots.remove(pending.slot)

    def _build_inputs(
        self,
        host: HostInputs,
        scheduled_requests: ScheduledRequests,
        attn_metadata: AttentionMetadata,
        spec_metadata: SpecMetadata | None,
        resource_manager: ResourceManager | None,
        extra_model_inputs: dict[str, Any],
        lora_params: dict[str, Any] | None,
        runtime_draft_len: int,
        *,
        sampling_populated: bool = False,
    ) -> dict[str, Any]:
        inputs = self.model_inputs(
            attn_metadata,
            resource_manager,
            host.virtual_num_tokens,
            host.lists.multimodal_params_list,
        )
        inputs.update(extra_model_inputs)

        if self._config.use_mrope:
            if host.lists.mrope_delta_write_seq_slots:
                delta_write_seq_slots = torch.tensor(
                    host.lists.mrope_delta_write_seq_slots,
                    dtype=torch.long,
                    pin_memory=prefer_pinned(),
                )
                inputs["mrope_delta_write_seq_slots"] = delta_write_seq_slots.to(
                    device="cuda", non_blocking=True
                )

            if host.lists.mrope_delta_read_seq_slots:
                delta_read_seq_slots = torch.tensor(
                    host.lists.mrope_delta_read_seq_slots,
                    dtype=torch.long,
                    pin_memory=prefer_pinned(),
                )
                inputs["mrope_delta_read_seq_slots"] = delta_read_seq_slots.to(
                    device="cuda", non_blocking=True
                )

        if bool(lora_params):
            inputs["lora_params"] = lora_params

        if spec_metadata is not None:
            total_draft_lens = sum(host.lists.draft_lens)
            spec_metadata.draft_tokens = self._buffers.draft_tokens_cuda[:total_draft_lens]
            spec_metadata.request_ids = host.lists.request_ids
            if isinstance(spec_metadata, DFlashSpecMetadata) and (
                scheduled_requests.num_context_requests or self._context_draft is not None
            ):
                self._prepare_context_draft(
                    host, scheduled_requests, spec_metadata, runtime_draft_len
                )
            spec_metadata.paused_in_place_ids = getattr(
                scheduled_requests, "paused_in_place_ids", frozenset()
            )
            if isinstance(spec_metadata, DSparkSpecMetadata):
                spec_metadata.context_chunking_ids = frozenset(
                    req.py_request_id
                    for req in scheduled_requests.context_requests_chunking
                    if not req.is_dummy
                )
                spec_metadata.context_draft_ids = host.context_draft_ids
            spec_metadata.gather_ids = self._gather_ids_buffer.tensor[: len(host.lists.gather_ids)]
            # num_generations / num_tokens / seq_lens are set above, before the
            # attention-DP allgather that must agree with prepare().
            # A context slot lends this view to the current forward. Consumers
            # retaining positions across steps must take their own snapshot.
            spec_metadata.host_position_ids = host.host_position_ids
            if host.context_prompt_lookahead is not None:
                spec_metadata.populate_context_prompt_lookahead(host.context_prompt_lookahead)
            if self._dspark_trims_submitted_tokens:
                self._attach_ragged_verify_layout(
                    spec_metadata, attn_metadata, scheduled_requests.generation_requests
                )
            if not sampling_populated:
                spec_metadata.populate_sampling_params_for_one_model(
                    scheduled_requests.all_requests()
                )
            spec_metadata.prepare()
            if self._mark_real_drafts:
                spec_metadata.write_real_draft_rows(
                    host.lists.real_draft_rows, host.lists.draft_prob_lens
                )
            else:
                spec_metadata.write_padding_onehot_draft_probs(
                    host.lists.padding_gen_slots, runtime_draft_len
                )
            inputs["spec_metadata"] = spec_metadata

            if self._config.enable_attention_dp:
                set_spec_metadata_all_rank_num_tokens(spec_metadata, *host.spec_all_rank_counts)

        self._attach_prompt_embeds(host, inputs, spec_metadata)

        if host.mm_token_indices is not None:
            ship_multimodal_indices(
                inputs,
                mm_token_indices_cpu=host.mm_token_indices,
                text_token_indices_cpu=host.text_token_indices_ctx,
                num_ctx_tokens=host.num_ctx_tokens,
                total_num_tokens=host.total_num_tokens,
            )
        return inputs

    def _attach_prompt_embeds(
        self, host: HostInputs, inputs: dict[str, Any], spec_metadata: SpecMetadata | None
    ) -> None:
        """Ship this pass's prompt-embedding rows.

        The target's rows go to ``inputs["prompt_embeds_overlay"]``, the step-0 drafter's to
        ``spec_metadata.prompt_embeds_draft_rows``. The latter is None when the pass has none,
        so rows of an earlier pass are never reused.
        """
        if self._drafter_takes_prompt_embeds and spec_metadata is not None:
            spec_metadata.prompt_embeds_draft_rows = None
        # Only the first pipeline stage applies the overlay; prompt_embeds with
        # a drafter is admitted only without pipeline parallelism.
        if host.lists.has_prompt_embeds_rows() and self.mapping.is_first_pp_rank():
            overlay, draft_rows = self._ship_prompt_embeds(host)
            if overlay is not None:
                inputs["prompt_embeds_overlay"] = overlay
            if draft_rows is not None and spec_metadata is not None:
                spec_metadata.prompt_embeds_draft_rows = draft_rows

    def _ship_prompt_embeds(
        self, host: HostInputs
    ) -> tuple[tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor] | None]:
        """Copy this pass's prompt-embedding rows and their input rows to the GPU.

        Returns the target overlay and the step-0 draft rows, each
        ``(dst [K] int64, rows [K, hidden])`` or None when it has no rows.
        TP rank 0 uploads the rows and broadcasts them to the other TP ranks,
        which schedule the same chunks but receive requests without rows
        (``RequestBroadcaster``). The rows the draft reads beyond the target's
        are uploaded after them. Rows are staged in the model dtype; their
        identity stays that of the caller's rows.
        """
        lists = host.lists
        src_rows = lists.prompt_embeds_src_rows
        num_target = host.prompt_embeds_num_rows
        # Draft input rows the target also reads, then every chunk's tail row;
        # tail rows are uploaded after the target's rows, in chunk order.
        draft_dst: list[torch.Tensor] = []
        draft_src: list[torch.Tensor] = []
        tail_dst: list[int] = []
        tail_rows: list[tuple[PromptEmbeds, int]] = []
        for chunk in lists.prompt_embeds_draft_chunks:
            if chunk.shared is not None:
                draft_dst.append(chunk.shared[0])
                draft_src.append(chunk.shared[1])
            if chunk.tail is not None:
                tail_dst.append(chunk.tail[0])
                tail_rows.append(chunk.tail[1])
        num_rows = num_target + len(tail_rows)
        draft_dst.append(torch.tensor(tail_dst, dtype=torch.long))
        draft_src.append(torch.arange(num_target, num_rows))
        hidden_size = (src_rows[0][0] if src_rows else tail_rows[0][0]).hidden_size
        # ModelConfig.torch_dtype's fallback when the checkpoint names no dtype.
        dtype = self._config.dtype or torch.bfloat16
        pin = prefer_pinned()
        # One upload of every index: target input rows, draft input rows, then
        # the shipped rows each draft input row reads.
        index_parts = [*lists.prompt_embeds_dst_rows, *draft_dst, *draft_src]
        num_draft = sum(len(rows) for rows in draft_src)
        index_host = torch.empty((num_target + 2 * num_draft,), dtype=torch.long, pin_memory=pin)
        torch.cat(index_parts, out=index_host)
        index_cuda = torch.empty_like(index_host, device="cuda")
        device_copy.copy(CopySite.PROMPT_EMBEDS_INDICES, index_cuda, index_host)
        tp_size, tp_rank = self.mapping.tp_size, self.mapping.tp_rank
        if tp_rank == 0:
            rows_host = torch.empty((num_rows, hidden_size), dtype=dtype, pin_memory=pin)
            torch.cat(
                [pe.embeds[lo:hi] for pe, lo, hi in src_rows]
                + [pe.embeds[row : row + 1] for pe, row in tail_rows],
                out=rows_host,
            )
            rows_cuda = torch.empty_like(rows_host, device="cuda")
            device_copy.copy(CopySite.PROMPT_EMBEDS_ROWS, rows_cuda, rows_host)
        else:
            rows_cuda = torch.empty((0, hidden_size), dtype=dtype, device="cuda")
        if tp_size > 1:
            # A variable-size all-gather with only rank 0 contributing is one NCCL broadcast.
            rows_cuda = allgather(
                rows_cuda, self.mapping, dim=0, sizes=[num_rows] + [0] * (tp_size - 1)
            )
            assert isinstance(rows_cuda, torch.Tensor)
        overlay = (index_cuda[:num_target], rows_cuda[:num_target]) if num_target else None
        if not num_draft:
            return overlay, None
        draft_dst_cuda, draft_src_cuda = index_cuda[num_target:].split(num_draft)
        return overlay, (draft_dst_cuda, rows_cuda.index_select(0, draft_src_cuda))

    def _record_iter_states(self, host: HostInputs, scheduled_requests: ScheduledRequests) -> None:
        num_generation_tokens = (
            len(host.lists.generation_requests)
            + len(host.lists.extend_requests)
            + sum(host.lists.draft_lens)
        )
        self.iter_states["num_ctx_requests"] = host.num_ctx_requests
        self.iter_states["num_ctx_tokens"] = host.num_ctx_tokens
        self.iter_states["num_generation_tokens"] = num_generation_tokens
        # Count the already-cached prefix for the sequences scheduled this iteration.
        self.iter_states["cached_kv_tokens"] = sum(host.lists.num_cached_tokens_per_seq)
        if self.log_cached_kv_tokens_per_req:
            self.record_cached_kv_tokens_per_req(
                host.lists.num_cached_tokens_per_seq,
                (
                    (scheduled_requests.context_requests, 1),
                    (host.lists.extend_requests, 1),
                    (host.lists.generation_requests, host.beam_width),
                ),
            )

    def record_promoted_iter_states(self, scheduled_requests: ScheduledRequests) -> None:
        """Count promoted final-context rows as the context requests they were scheduled as."""
        self.iter_states["num_ctx_requests"] = scheduled_requests.num_context_requests
        self.iter_states["num_ctx_tokens"] = sum(
            request.context_chunk_size for request in scheduled_requests.context_requests
        )
        self.iter_states["num_generation_tokens"] = scheduled_requests.num_generation_requests

    def record_input_copy(self) -> None:
        """Mark the end of this pass's host-to-device input copies.

        One event is re-recorded every pass: ``wait_for_input_copy`` waits on
        the latest record.
        """
        if self._prepare_inputs_event is None:
            self._prepare_inputs_event = host_completion_event("fence")
        self._prepare_inputs_event.record(current_cuda_stream())

    def wait_for_input_copy(self) -> None:
        if self._prepare_inputs_event is not None:
            wait_event(self._prepare_inputs_event)

    def _record_steady_gen_cache(
        self,
        host: HostInputs,
        scheduled_requests: ScheduledRequests,
        kv_cache_manager: KVCacheManager | KVCacheManagerV2,
        attn_metadata: AttentionMetadata,
        spec_metadata: SpecMetadata | None,
        new_tokens_device: torch.Tensor | None,
        lora_params: dict[str, Any] | None,
    ) -> None:
        # Record the steady-state generation cache when this pass handled
        # generation requests that all carried a previous overlap-scheduler
        # tensor, optionally followed by CUDA-graph padding dummies
        # (previous_batch_len == n_gen - n_cuda_graph_dummy and
        # num_tokens == 0 imply every real request took that branch, none
        # appended input_ids, and the dummies form the batch tail: the
        # full pass keeps them there and they never join
        # previous_batch_indices). While the batch composition holds, the
        # next passes only need to advance the real requests' positions
        # by one and refresh per-step metadata; the dummies' rows stay
        # constant.
        # MRoPE models are supported only for batches with no actual mrope
        # work (text-only requests, empty mrope lists below): the full
        # pass routes use_mrope models through the (3,1,N)
        # mrope_position_ids_cuda layout even then (to keep torch.compile
        # guards stable), with all three axes equal to the scalar
        # positions, so the fast path advances that buffer in place and
        # returns the same layout (see _apply_steady_gen_fast_prepare).
        if (
            self._config.spec_config is None
            and spec_metadata is None
            and new_tokens_device is not None
            and self.guided_decoder is None
            and not self._config.enable_attention_dp
            and not host.lists.mrope_position_ids
            and not host.lists.mrope_delta_write_seq_slots
            and not host.lists.mrope_delta_read_seq_slots
            and not self.use_beam_search
            and self._config.max_beam_width == 1
            and self._steady_gen_cache_supported
            and not host.has_cp_helix
            and host.num_ctx_requests == 0
            and not host.lists.extend_requests
            and host.n_gen > 0
            and host.previous_batch_len == host.n_gen - host.n_cuda_graph_dummy
            and host.previous_batch_len > 0
            and host.num_tokens == 0
            and (
                host.n_cuda_graph_dummy == 0
                or all(
                    r.is_cuda_graph_dummy
                    for r in scheduled_requests.generation_requests[host.previous_batch_len :]
                )
            )
            and not host.has_any_multimodal_request
            and not host.lists.multimodal_params_list
            and not lora_params
            and attn_metadata.padded_num_tokens is None
            and get_position_id_offset(self.model) == 0
            and not getattr(kv_cache_manager, "kv_compression_manages_history", False)
        ):
            self._buffers.steady_gen_positions_pinned[: host.n_gen].copy_(
                torch.as_tensor(host.num_cached_tokens_snapshot, dtype=torch.int)
            )
            incremental = attn_metadata.support_steady_gen_step()
            self._steady_gen_cache = {
                "num_requests": host.n_gen,
                "num_real": host.previous_batch_len,
                "request_ids": host.lists.all_gen_request_ids,
                "prompt_lens": host.lists.prompt_lengths,
                "seq_lens_ones": maybe_pin_memory(torch.ones(host.n_gen, dtype=torch.int)),
                "use_mrope": host.use_mrope,
                "attn_metadata": attn_metadata if incremental else None,
                "tokens_per_block": getattr(kv_cache_manager, "tokens_per_block", None),
            }

    def _record_steady_mtp(
        self,
        steady_mtp: SteadyMtpPrepare,
        host: HostInputs,
        scheduled_requests: ScheduledRequests,
        kv_cache_manager: KVCacheManager | KVCacheManagerV2,
        attn_metadata: AttentionMetadata,
        spec_metadata: SpecMetadata | None,
        resource_manager: ResourceManager | None,
        lora_params: dict[str, Any] | None,
        promoted_context_request_ids: frozenset[int],
        runtime_draft_len: int,
    ) -> None:
        """Record this pass for the steady one-model MTP decode prepare when it qualifies.

        It qualifies when every request is a non-dummy, text-only generation
        request verifying its previous step's device drafts from an unchanged
        sequence slot (previous_batch_len == the number of such requests and
        no host-side input ids or draft tokens) with all of its draft slots, on CUDA
        graph metadata without token padding, LoRA, guided decoding or position-id
        offsets. A model with ``steady_decode_prepare`` also allows a pass with no
        previous step on the device (each request's tokens and drafts from the host,
        as at a disaggregated generation request's first step), CUDA graph padding
        rows of one dummy request and the metadata's ``prepare_context_replay``.
        """
        extend_requests = host.lists.extend_requests
        padding = host.lists.extend_dummy_requests
        num_rows = len(extend_requests)
        num_requests = num_rows - len(padding)
        steady_decode_prepare = self._config.steady_decode_prepare
        tokens_per_step = self.get_runtime_tokens_per_gen_step(runtime_draft_len)
        from_host = steady_decode_prepare and host.previous_batch_len == 0
        if not (
            num_requests > 0
            and spec_metadata is not None
            and (spec_metadata.supports_steady_prepare or steady_decode_prepare)
            and self.guided_decoder is None
            and not promoted_context_request_ids
            and host.num_ctx_requests == 0
            and not host.locality_domain_reorder
            and attn_metadata.num_contexts == 0
            and scheduled_requests.num_context_requests == 0
            and (not padding or steady_decode_prepare)
            and not host.lists.generation_requests
            and host.extra_inputs is _NO_EXTRA_INPUTS
            and (
                (
                    host.num_tokens == 0
                    and not host.lists.draft_tokens
                    and host.previous_batch_len == num_requests
                )
                or (
                    from_host
                    and host.num_tokens == num_requests * tokens_per_step
                    and len(host.lists.draft_tokens) == num_requests * (tokens_per_step - 1)
                )
            )
            and attn_metadata.is_cuda_graph
            and attn_metadata.padded_num_tokens is None
            and (
                getattr(attn_metadata, "prepare_context_replay", None) is None
                or steady_decode_prepare
            )
            and not host.lists.mrope_position_ids
            and not host.lists.mrope_delta_write_seq_slots
            and not host.lists.mrope_delta_read_seq_slots
            and not host.has_any_multimodal_request
            and not host.lists.multimodal_params_list
            and not lora_params
            and resource_manager is not None
            and resource_manager.get_resource_manager(ResourceManagerType.PEFT_CACHE_MANAGER)
            is None
            and get_position_id_offset(self.model) == 0
            and not getattr(kv_cache_manager, "kv_compression_manages_history", False)
            and tokens_per_step >= 2
            and host.lists.sequence_lengths == [tokens_per_step] * num_rows
            and host.lists.draft_lens == [tokens_per_step - 1] * num_rows
        ):
            return
        # SteadyMtpPrepare.matches checks each request before a step uses the record.
        slots = [request.py_seq_slot for request in extend_requests[:num_requests]]
        if not from_host and host.lists.previous_batch_indices != slots:
            return
        if padding and not (
            padding[0].is_cuda_graph_dummy
            and not padding[0].is_attention_dp_dummy
            and all(request is padding[0] for request in padding)
        ):
            return
        spec_config = self._config.spec_config
        steady_mtp.record_batch(
            requests=list(extend_requests),
            prompt_lengths=host.lists.prompt_lengths,
            sequence_lengths=host.lists.sequence_lengths,
            tokens_per_step=tokens_per_step,
            runtime_draft_len=runtime_draft_len,
            num_extra_kv_tokens=get_num_extra_kv_tokens(spec_config),
            use_full_generation_page_table=self._should_use_full_generation_page_table(
                spec_config, attn_metadata
            ),
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            static_tensors=(
                self.cuda_graph_runner.shared_static_tensors
                if self.cuda_graph_runner is not None and self.cuda_graph_runner.enabled
                else None
            ),
            num_padding=len(padding),
            has_placeholder_drafts=not all(host.lists.real_draft_rows),
            step_inputs=_SteadyStepInputs(
                draft_lens=list(host.lists.draft_lens),
                gather_ids=list(host.lists.gather_ids),
                mrope_dummy_seq_slot=host.mrope_dummy_seq_slot,
                context_prompt_lookahead=host.context_prompt_lookahead is not None,
            ),
        )

    def _kv_lens_corrected_in_preprocess(
        self, inputs: dict[str, Any], enable_spec_decode: bool
    ) -> bool:
        """Whether preprocess_inputs applies the overlap scheduler's KV-length offsets to kv_lens_cuda and then calls
        on_update_kv_lens (the branch below)."""
        attn_meta = inputs.get("attn_metadata")
        return (
            enable_spec_decode
            and not self._config.disable_overlap_scheduler
            and attn_meta is not None
            and attn_meta.kv_cache_manager is not None
            and hasattr(attn_meta, "kv_lens_cuda")
        )

    def preprocess_inputs(
        self,
        inputs: dict[str, Any],
        *,
        enable_spec_decode: bool,
        runtime_draft_len: int,
        mark_prologue_start: Callable[[Any], None] | None = None,
    ) -> dict[str, Any]:
        """
        Make some changes to the device inputs and avoid blocking the async data transfer.
        ``mark_prologue_start(attn_metadata)`` runs behind the position correction, else at the end.
        """
        attn_meta = inputs.get("attn_metadata")
        # A model's decode prologue may replace the device work below with one
        # launch; it decides on the host before any device work and returns
        # False to keep the code below.
        prologue = self.decode_prologue
        if prologue is not None and prologue(
            self, inputs, enable_spec_decode=enable_spec_decode, runtime_draft_len=runtime_draft_len
        ):
            if self.guided_decoder is not None:
                self.guided_decoder.token_event.record()
            if mark_prologue_start is not None:
                mark_prologue_start(attn_meta)
            return inputs
        # Overlap scheduling corrects kv_lens_cuda below from the runtime
        # accepted-token counts and calls on_update_kv_lens() again after it.
        has_kv_lens_correction = self._kv_lens_corrected_in_preprocess(inputs, enable_spec_decode)
        if isinstance(attn_meta, TrtllmCoreMetadata):
            self._preprocess_metadata_v2(inputs, attn_meta, has_kv_lens_correction)
            if self.guided_decoder is not None:
                self.guided_decoder.token_event.record()
            if mark_prologue_start is not None:
                mark_prologue_start(attn_meta)
            return inputs
        # Invalidate per-forward-pass caches so they are recomputed (and captured) on every _forward_step.
        # With a correction, the call after it does this: every on_update_kv_lens rebuilds
        # from the current lengths and nothing reads its outputs in between.
        if attn_meta is not None and not has_kv_lens_correction:
            attn_meta.on_update_kv_lens()

        if enable_spec_decode and not self._config.disable_overlap_scheduler:
            # When enabling overlap scheduler, the kv cache for draft tokens will
            # be prepared in advance by using the max_total_draft_tokens. But we need to use
            # new_tokens_lens_device to get the real past kv lengths and the
            # correct position ids. And to avoid blocking the async data transfer,
            # we need to preprocess the inputs in forward to update the position_ids and
            # kv cache length.
            if inputs["attn_metadata"].kv_cache_manager is not None:
                num_seqs = inputs["attn_metadata"].num_seqs
                num_ctx_requests = inputs["attn_metadata"].num_contexts
                num_gen_requests = inputs["attn_metadata"].num_generations
                num_ctx_tokens = inputs["attn_metadata"].num_ctx_tokens
                num_chunked_ctx_requests = inputs["attn_metadata"].num_chunked_ctx_requests
                previous_batch_tokens = inputs["input_ids"].shape[0] - num_ctx_tokens
                # RuntimeHooks.spec_offsets_op: both corrections of a generation-row step in one launch.
                fused_offsets = (
                    self.runtime_hooks.spec_offsets_op is not None
                    and inputs["position_ids"].ndim != 3
                    and hasattr(inputs["attn_metadata"], "kv_lens_cuda")
                    and not (
                        num_ctx_requests >= num_chunked_ctx_requests
                        and num_chunked_ctx_requests > 0
                    )
                    and self.runtime_hooks.spec_offsets_op(
                        inputs["position_ids"][0, num_ctx_tokens:],
                        self._buffers.previous_pos_id_offsets_cuda[:previous_batch_tokens],
                        inputs["attn_metadata"].kv_lens_cuda[num_ctx_requests:num_seqs],
                        self._buffers.previous_kv_lens_offsets_cuda[:num_gen_requests],
                    )
                )
                if fused_offsets:
                    pass
                elif inputs["position_ids"].ndim == 3:  # mrope: [3, 1, N]
                    inputs["position_ids"][:, :, num_ctx_tokens:] += (
                        self._buffers.previous_pos_id_offsets_cuda[:previous_batch_tokens]
                    )
                else:
                    inputs["position_ids"][0, num_ctx_tokens:] += (
                        self._buffers.previous_pos_id_offsets_cuda[:previous_batch_tokens]
                    )
                if mark_prologue_start is not None:
                    # Behind the step's first launch, so a captured decode graph keeps a single root.
                    mark_prologue_start(attn_meta)
                    mark_prologue_start = None

                if has_kv_lens_correction:
                    if fused_offsets:
                        pass
                    elif (
                        num_ctx_requests >= num_chunked_ctx_requests
                        and num_chunked_ctx_requests > 0
                    ):
                        # The generation requests with draft_tokens are treated as chunked context
                        # requests when extend_ctx returns True.
                        inputs["attn_metadata"].kv_lens_cuda[
                            num_ctx_requests - num_chunked_ctx_requests : num_ctx_requests
                        ] += self._buffers.previous_kv_lens_offsets_cuda[:num_chunked_ctx_requests]
                    else:
                        inputs["attn_metadata"].kv_lens_cuda[num_ctx_requests:num_seqs] += (
                            self._buffers.previous_kv_lens_offsets_cuda[:num_gen_requests]
                        )
                    inputs["attn_metadata"].on_update_kv_lens()
                # TRTLLM uses `kv_lens_cuda` above; FlashInfer exposes this backend-specific
                # correction without coupling the engine to its metadata type.
                elif hasattr(inputs["attn_metadata"], "apply_spec_decode_kv_lens_offsets"):
                    inputs["attn_metadata"].apply_spec_decode_kv_lens_offsets(
                        self._buffers.previous_kv_lens_offsets_cuda,
                        num_gen_requests,
                        self.get_runtime_tokens_per_gen_step(runtime_draft_len),
                        num_chunked_contexts=num_chunked_ctx_requests,
                    )

        if enable_spec_decode and self.mapping.has_cp_helix():
            # Helix verify groups: the per-token device buffers (write slots,
            # attention bounds, rank-local kv lens) must be derived on EVERY
            # spec step, overlap or not -- the append/mask kernels consume
            # them whenever _helix_spec_tokens_valid is armed. Under overlap
            # the host packed provisional positions from a stale base, so
            # first apply the same accepted-count correction position_ids
            # got above; without overlap the host values are already exact.
            md = inputs.get("attn_metadata")
            if (
                md is not None
                and md.kv_cache_manager is not None
                and getattr(md, "_helix_spec_tokens_valid", False)
            ):
                helix_gen_tokens = inputs["input_ids"].shape[0] - md.num_ctx_tokens
                if not self._config.disable_overlap_scheduler:
                    # The kv_lens override in the recompute supersedes the
                    # generic previous_kv_lens_offsets adjustment above,
                    # which is not ownership-aware.
                    md.helix_position_offsets[:helix_gen_tokens] += (
                        self._buffers.previous_pos_id_offsets_cuda[:helix_gen_tokens]
                    )
                md.recompute_helix_spec_buffers(
                    helix_gen_tokens, self.get_runtime_tokens_per_gen_step(runtime_draft_len)
                )
                md.on_update_kv_lens()

        if self.guided_decoder is not None:
            self.guided_decoder.token_event.record()
        if mark_prologue_start is not None:
            mark_prologue_start(attn_meta)

        return inputs

    def _preprocess_metadata_v2(
        self,
        inputs: dict[str, Any],
        attn_metadata: TrtllmCoreMetadata,
        has_kv_lens_correction: bool,
    ) -> None:
        """Derive the step's device metadata inside the forward.

        The derivation binds device tensors that the layers read, so it has to
        run where a CUDA graph captures it; replay would otherwise read the
        tensors of the captured step. The host values were staged by
        ``prepare_inputs``.

        A speculative step under the overlap scheduler also applies its
        corrections here: the KV cache of the draft tokens was reserved for
        the largest draft, so the accepted-token counts of the previous step,
        still on the device, correct the position ids and the KV lengths.
        """
        kv_lens_offsets = None
        if has_kv_lens_correction:
            num_ctx_tokens = attn_metadata.num_ctx_tokens
            previous_batch_tokens = inputs["input_ids"].shape[0] - num_ctx_tokens
            position_offsets = self._buffers.previous_pos_id_offsets_cuda[:previous_batch_tokens]
            if inputs["position_ids"].ndim == 3:  # mrope: [3, 1, N]
                inputs["position_ids"][:, :, num_ctx_tokens:] += position_offsets
            else:
                inputs["position_ids"][0, num_ctx_tokens:] += position_offsets
            kv_lens_offsets = self._buffers.previous_kv_lens_offsets_cuda
        attn_metadata.prepare_all(
            replace(attn_metadata.inputs, kv_lens_offsets=kv_lens_offsets, stage_host=False)
        )

    def postprocess_inputs(
        self, inputs: dict[str, Any], *, enable_spec_decode: bool, runtime_draft_len: int
    ) -> None:
        """
        Postprocess to make sure model forward doesn't change the inputs.
        It is only used in cuda graph capture, because other cases will prepare
        new inputs before the model forward.
        """
        if enable_spec_decode and not self._config.disable_overlap_scheduler:
            if inputs["attn_metadata"].kv_cache_manager is not None:
                num_seqs = inputs["attn_metadata"].num_seqs
                num_ctx_requests = inputs["attn_metadata"].num_contexts
                num_gen_requests = inputs["attn_metadata"].num_generations
                num_ctx_tokens = inputs["attn_metadata"].num_ctx_tokens
                num_chunked_ctx_requests = inputs["attn_metadata"].num_chunked_ctx_requests
                previous_batch_tokens = inputs["input_ids"].shape[0] - num_ctx_tokens
                if inputs["position_ids"].ndim == 3:  # mrope: [3, 1, N]
                    inputs["position_ids"][:, :, num_ctx_tokens:] -= (
                        self._buffers.previous_pos_id_offsets_cuda[:previous_batch_tokens]
                    )
                else:
                    inputs["position_ids"][0, num_ctx_tokens:] -= (
                        self._buffers.previous_pos_id_offsets_cuda[:previous_batch_tokens]
                    )

                # Only TrtllmAttentionMetadata has kv_lens_cuda.
                if isinstance(inputs["attn_metadata"], TrtllmAttentionMetadata):
                    if (
                        num_ctx_requests >= num_chunked_ctx_requests
                        and num_chunked_ctx_requests > 0
                    ):
                        inputs["attn_metadata"].kv_lens_cuda[
                            num_ctx_requests - num_chunked_ctx_requests : num_ctx_requests
                        ] -= self._buffers.previous_kv_lens_offsets_cuda[:num_chunked_ctx_requests]
                    else:
                        inputs["attn_metadata"].kv_lens_cuda[num_ctx_requests:num_seqs] -= (
                            self._buffers.previous_kv_lens_offsets_cuda[:num_gen_requests]
                        )
                # Restore the FlashInfer-specific logical KV lengths through the same optional hook
                # used by `preprocess_inputs`.
                elif hasattr(inputs["attn_metadata"], "apply_spec_decode_kv_lens_offsets"):
                    inputs["attn_metadata"].apply_spec_decode_kv_lens_offsets(
                        self._buffers.previous_kv_lens_offsets_cuda,
                        num_gen_requests,
                        self.get_runtime_tokens_per_gen_step(runtime_draft_len),
                        num_chunked_contexts=num_chunked_ctx_requests,
                        restore=True,
                    )

                if self.mapping.has_cp_helix() and getattr(
                    inputs["attn_metadata"], "_helix_spec_tokens_valid", False
                ):
                    # Mirror of the helix position correction in
                    # preprocess_inputs (capture symmetry, like position_ids
                    # above). The recompute's OVERWRITES (slots/bounds/
                    # kv_lens) need no reversal: every consumer buffer is
                    # rewritten from host state at the next step's prepare.
                    inputs["attn_metadata"].helix_position_offsets[:previous_batch_tokens] -= (
                        self._buffers.previous_pos_id_offsets_cuda[:previous_batch_tokens]
                    )

    def ragged_verify_token_buckets(self, padded_bs: int) -> list[int]:
        """Measured compact ``V`` cells captured for one exact ``G``."""
        if self._config.spec_config is None:
            return []
        from tensorrt_llm._torch.speculative.dspark_planner import ExactSpsCostTable

        exact_table = getattr(self, "_dspark_sps_cost_table", None)
        if not isinstance(exact_table, ExactSpsCostTable):
            raise RuntimeError(
                "DSpark ragged verification requires an authenticated exact SPS table"
            )
        return list(exact_table.production_candidate_budgets(int(padded_bs)))

    def fit_ragged_verify_lens(
        self,
        generation_requests,
        verify_lens: list[int],
        exact_shape: tuple[int, int, int],
        peer_stats: list[list[int]] | None = None,
        exact_zero_real: bool = False,
    ) -> int | None:
        """Validate and publish a globally selected exact ``(G,V)`` shape.

        ``peer_stats`` is every attention-DP rank's ``[num_requests,
        total_tokens, all_can_graph]``, including this rank's: the bucket must
        be sized from the cross-rank maximum or ranks pick different shapes,
        and ``all_can_graph`` is the group's answer to whether that maximum
        will be taken at all.

        ``exact_shape`` is the agreed ``(G,V,pad_tokens)`` from the exact SPS
        selector. Changing V here would execute a different measured cell from
        the one the policy priced, so this method only validates the split.

        ``exact_zero_real`` means this rank contributes no logical requests
        but carries the one scheduler-owned attention-DP dummy. The dummy is
        mapped onto the high row when ``V % G != 0``; CUDA padding supplies
        the remaining low/high rows without publishing output or KV ownership
        for a real request.
        """
        runner: DSparkCUDAGraphRunner = self.cuda_graph_runner
        # Cleared on entry so every early return leaves no stale value: a
        # bucket carried over from a previous step would key into the wrong
        # graph. The padded row count follows the same rule.
        runner.agreed_ragged_bucket = None
        runner.ragged_zero_real_high_rows = 0
        self._dspark_last_padded_bs = None
        if not runner.enabled or not verify_lens:
            return None
        if len(verify_lens) != len(generation_requests):
            # A partially windowed batch would go ragged in the token layout
            # while the spec metadata stayed uniform; refuse instead.
            logger.debug(
                f"DSpark ragged: got {len(verify_lens)} verify lengths for "
                f"{len(generation_requests)} generation requests; falling back "
                f"to uniform scheduling"
            )
            return None
        max_verify_len = 1 + int(self._config.spec_config.max_draft_len)
        token_lens = [1 + int(v) for v in verify_lens]

        from tensorrt_llm._torch.speculative.ragged_helpers import resolve_ragged_pad_split

        # Resolve rows first, then tokens: the bucket grid depends on the
        # widest rank's row count. `all_can_graph` (third peer-stat element;
        # absent means single-rank) says whether _get_padded_batch will take
        # the cross-rank row maximum at all -- only when EVERY rank can graph.
        all_can_graph = bool(peer_stats[0][2]) if peer_stats and len(peer_stats[0]) > 2 else True
        if not all_can_graph:
            # No rank will replay a graph this step, and _get_padded_batch
            # pads differently than this fit assumes on such steps, so the
            # budget would go to rows that never appear. Decline (conservative:
            # an eager ragged step would still save compute).
            logger.debug(
                "DSpark ragged: some rank cannot run a CUDA graph this step, "
                "so no captured bucket applies; falling back to uniform"
            )
            return None
        widest_rows = (
            max([int(s[0]) for s in peer_stats], default=len(token_lens))
            if peer_stats
            else len(token_lens)
        )
        padded_bs = int(exact_shape[0])
        expected_padded_bs = runner._round_up_batch_size(widest_rows)
        if padded_bs != expected_padded_bs:
            logger.warning(
                "DSpark exact ragged shape disagrees with graph ladder: "
                f"selected G={padded_bs}, expected G={expected_padded_bs}"
            )
            return None
        if padded_bs == 0:
            return None
        # The fit assumes the batch will actually be padded to `padded_bs`;
        # padding may decline, and then the fitted total lands in no captured
        # bucket. Decline to go ragged rather than fit against rows that will
        # not exist (`will_pad_to` mirrors only the SIZE guards; the group's
        # graph answer is `all_can_graph` above).
        if not runner.will_pad_to(padded_bs, len(token_lens)):
            logger.debug(
                f"DSpark ragged: padding to {padded_bs} rows is not available "
                f"for {len(token_lens)} requests, so the bucket grid derived "
                f"from it would not be realised; falling back to uniform"
            )
            return None
        buckets = self.ragged_verify_token_buckets(padded_bs)
        if not buckets:
            return None
        bucket = int(exact_shape[1])
        if bucket not in buckets:
            logger.warning(f"DSpark exact V={bucket} was not captured for G={padded_bs}")
            return None

        full_bucket = int(padded_bs) * int(max_verify_len)
        if bucket == full_bucket:
            # A full verifier budget has no ragged work reduction. Preserve
            # the native static-K path and its ordinary multi-G tail handling.
            return None

        if exact_zero_real:
            if (
                len(generation_requests) != 1
                or not generation_requests[0].is_attention_dp_dummy
                or len(verify_lens) != 1
            ):
                raise RuntimeError(
                    "DSpark zero-real exact fit lost its single scheduled "
                    "attention-DP dummy invariant"
                )
            quotient, remainder = divmod(int(bucket), int(padded_bs))
            if quotient < 1 or quotient + int(remainder > 0) > max_verify_len:
                raise RuntimeError(
                    "DSpark zero-real exact bucket has no bounded low/high "
                    f"row split: G={padded_bs}, V={bucket}, "
                    f"max_tokens={max_verify_len}"
                )
            expected_scheduled_window = quotient - 1 + int(remainder > 0)
            if int(verify_lens[0]) != expected_scheduled_window:
                raise RuntimeError(
                    "DSpark zero-real scheduled dummy window differs from "
                    f"the exact quotient/remainder split: got={verify_lens[0]}, "
                    f"expected={expected_scheduled_window}"
                )
            if remainder > 1:
                draft_len = int(self._config.spec_config.max_draft_len)
                if draft_len not in runner.secondary_padding_dummy_requests:
                    raise RuntimeError(
                        "DSpark secondary padding dummy disappeared after "
                        "the all-rank exact-cell agreement"
                    )
            self._dspark_last_padded_bs = int(padded_bs)
            self._dspark_last_num_real = 0
            runner.agreed_ragged_bucket = int(bucket)
            runner.ragged_pad_verify_len = int(quotient) - 1
            runner.ragged_zero_real_high_rows = int(remainder)
            generation_requests[0].py_verify_len = expected_scheduled_window
            return int(bucket)

        # Pad rows are appended later as a *single shared dummy object*, so
        # they all carry the same window and their contribution must be
        # decided here, not left to the fill. They take the minimum (one
        # token) so real requests get the slack, growing only when the real
        # rows cannot absorb the bucket.
        n_real = len(token_lens)
        n_pad = padded_bs - n_real
        floor_tokens = sum(token_lens)
        fixed_pad_len = int(exact_shape[2])
        split = resolve_ragged_pad_split(
            bucket=int(bucket),
            num_real_requests=n_real,
            total_real_tokens=floor_tokens,
            padded_bs=int(padded_bs),
            max_verify_len=max_verify_len,
            fixed_pad_len=fixed_pad_len,
        )
        if split is None:
            logger.warning(
                f"DSpark ragged: bucket {bucket} admits no pad-row window "
                f"for {n_real} real requests and {n_pad} pad rows; falling "
                f"back to uniform scheduling"
            )
            return None
        pad_len = split.pad_len
        real_target = split.real_target
        if real_target != sum(token_lens):
            logger.warning(
                "DSpark exact layout changed between policy and fit: "
                f"real tokens={sum(token_lens)}, target={real_target}, "
                f"G={padded_bs}, V={bucket}, pad={pad_len}"
            )
            return None
        # The exact selector already returned a bounded split whose real rows
        # sum to the measured cell; repacking it cannot change a value.
        published = token_lens

        # Published only now, past the last way this fit can fail: a stale
        # published bucket on a fallback step is the state behind the ragged
        # IMA. The row count and pad window feed the fresh-confidence device
        # prologue; `ragged_pad_verify_len` is also stamped on the shared dummy
        # by _get_padded_batch.
        self._dspark_last_padded_bs = int(padded_bs)
        self._dspark_last_num_real = int(n_real)
        runner.agreed_ragged_bucket = int(bucket)
        runner.ragged_pad_verify_len = pad_len - 1

        for request, tokens in zip(generation_requests, published):
            request.py_verify_len = int(tokens) - 1
        return int(bucket)

    def _get_spec_worker(self):
        """Return the one-model speculative worker when it is initialized."""
        return getattr(get_speculative_model(self.model), "spec_worker", None)

    def _dspark_tp_rank0_rows(self):
        """Return a hook that swaps this rank's confidence rows for TP rank 0's.

        Without attention DP every TP rank runs one token layout, but confidence
        can differ in the last bits between ranks. Returns None when each rank
        owns its layout.
        """
        if self.mapping.tp_size <= 1 or self._config.enable_attention_dp:
            return None
        from tensorrt_llm._torch.distributed import allgather

        def sync_rows(rows):
            rows = rows.contiguous()
            return allgather(rows, self.mapping, dim=0)[: rows.shape[0]]

        return sync_rows

    def _apply_device_window_prologue(self, inputs, new_tensors_device) -> bool:
        """Re-rank this step's verify windows on device, with fresh confidence.

        Runs after ``_prepare_inputs`` and before the graph replay, all device
        ops on the current stream -- stream order makes every write visible to
        the replayed graph, and nothing here reads device data back to the
        host. The host has already agreed ``(padded_bs, bucket)`` and staged a
        SHAPE SPLIT of the (lagged) budget through the normal fit; this
        prologue re-distributes the same real/pad token totals by the verified
        block's OWN confidence (ranking lag zero) and overwrites the layout's
        content: verify lens, qo_indptr, the per-token row maps, the packed
        input/position/draft tokens, and the per-request kv-length delta from
        the shape split to the true windows.

        Returns True when applied; False when a precondition fails (the step
        then runs the shape split as-is, which is a valid window assignment).
        """
        from tensorrt_llm._torch.speculative.dspark_select import (
            gather_packed_draft_tokens,
            select_windows_device,
        )

        runner: DSparkCUDAGraphRunner = self.cuda_graph_runner
        budget = self._dspark_device_budget
        self._dspark_device_budget = None
        if budget is None or runner.agreed_ragged_bucket is None:
            return False
        if not getattr(self, "_dspark_prev_covers_batch", False):
            # The input gathers below address new_tokens_device by
            # previous_batch_indices in batch order; a request without a
            # previous device tensor breaks that addressing.
            return False
        worker = self._get_spec_worker()
        if worker is None:
            return False
        planner = worker.verify_planner
        if planner is None or worker.staged_confidence_buffer() is None:
            return False
        if worker.batch_slot_view(1) is None:
            return False
        spec_metadata = inputs.get("spec_metadata")
        attn_metadata = inputs.get("attn_metadata")
        if spec_metadata is None or attn_metadata is None:
            return False
        if self._config.use_mrope:
            # Host-selected ragged windows build the complete three-axis
            # MRoPE positions correctly.  The device prologue currently owns
            # only the scalar position buffer, so decline fresh reranking
            # rather than leave the 3-D positions on the stale shape split.
            return False
        apply_device_layout = getattr(attn_metadata, "apply_device_ragged_layout", None)
        if not callable(apply_device_layout):
            # Device-selected row ownership is an attention-backend
            # capability.  Decline before mutating any shared buffers when a
            # backend only supports the ordinary host-selected ragged layout.
            return False
        if int(attn_metadata.num_contexts) != 0:
            return False

        # Land any staged input / metadata copies (position_ids, kv_lens, input_ids,
        # draft_tokens, DSA tables) before reading or overwriting them on device.
        if device_copy.is_open():
            device_copy.barrier()

        bucket = int(runner.agreed_ragged_bucket)
        padded_bs = int(self._dspark_last_padded_bs)
        n_real = int(self._dspark_last_num_real)
        pad_len_tok = int(runner.ragged_pad_verify_len) + 1
        real_tokens = bucket - (padded_bs - n_real) * pad_len_tok
        cfg = planner.cfg
        # The scheduler cannot grant more than the real rows can absorb under
        # the published split; the fill tops up any shortfall.
        budget = max(0, min(int(budget), real_tokens - n_real * (cfg.min_verify_len + 1)))

        # Snapshot the shape split BEFORE overwriting: past_seen per row is
        # the staged position at each row's first token, and the kv delta
        # needs the split the host baked into kv_lens_cuda.
        lens_buf = self._buffers.ragged_verify_lens_cuda
        qo_buf = self._buffers.ragged_qo_indptr_cuda
        split_lens = lens_buf[:padded_bs].clone()
        split_qo = qo_buf[: padded_bs + 1].to(torch.long)
        past_seen = self._buffers.position_ids_cuda[split_qo[:-1]].clone()

        expected_stamp = worker.verified_draft_seq_cuda()
        stamps = worker.confidence_stamp_buffer() if expected_stamp is not None else None
        result = select_windows_device(
            confidence_logits=worker.staged_confidence_buffer(),
            slot_idx=worker.batch_slot_view(padded_bs),
            num_real=n_real,
            budget=budget,
            graph_num_tokens=bucket,
            cfg=cfg,
            apply_calibration=planner.apply_calibration,
            stamp=stamps,
            expected_stamp=expected_stamp,
            pad_len=pad_len_tok,
            sync_rows=self._dspark_tp_rank0_rows(),
        )

        lens_buf[:padded_bs].copy_(result.verify_lens)
        qo_buf[: padded_bs + 1].copy_(result.qo_indptr)
        # The host stages kv_lens as num_cached + seq_lens_kv, and BOTH terms
        # bake the per-request token window (num_cached = past + tokens;
        # seq_lens_kv = tokens), so kv_lens = past + 2*S -- the window counts
        # TWICE. Moving to the true windows therefore needs 2*(w - S), not
        # (w - S): the single-delta variant left every re-ranked request's
        # kv_len off by (w - S), which shifted the indexer K-cache slot
        # mapping (slot_mapping_fp8) and silently wrote K entries into the
        # wrong cache slots. Established empirically by an A/B tensor diff
        # against a full host restage with the same windows.
        window_delta = result.verify_lens - split_lens
        attn_metadata.kv_lens_cuda[:padded_bs] += 2 * window_delta
        # The graph adds previous_kv_lens_offsets (staged as new_tokens_lens -
        # shape_lens, per request) to kv_lens during replay; host-with-w
        # stages new_tokens_lens - w there, so the offsets move by -(w - S).
        # Combined: (past + 2S) + 2(w-S) + (new - S) - (w-S) = past + w + new,
        # exactly the host-with-w in-graph sum.
        self._buffers.previous_kv_lens_offsets_cuda[:padded_bs] -= window_delta.to(
            self._buffers.previous_kv_lens_offsets_cuda.dtype
        )

        req_idx = result.req_idx
        spec_metadata.remap_expanded_sampling_params(req_idx, bucket)
        device = req_idx.device
        flat = torch.arange(bucket, device=device)
        offset = flat - result.qo_indptr.to(torch.long)[req_idx]
        prev_slots = self._buffers.previous_batch_indices_cuda[:n_real].to(torch.long)
        slots_tok = prev_slots[req_idx.clamp(max=n_real - 1)]

        new_tokens_device = new_tensors_device.new_tokens
        new_tokens_lens_device = new_tensors_device.new_tokens_lens
        next_draft_tokens_device = new_tensors_device.next_draft_tokens

        self._buffers.input_ids_cuda[:bucket] = (
            new_tokens_device.transpose(0, 1)[slots_tok, offset]
            .flatten()
            .to(self._buffers.input_ids_cuda.dtype)
        )
        self._buffers.position_ids_cuda[:bucket] = past_seen[req_idx] + offset.to(past_seen.dtype)
        # Overlap corrections gather by each token's OWNER; rebuild both the
        # index and the per-token offset it feeds (mirrors the host staging at
        # the previous_pos_indices block).
        self._buffers.previous_pos_indices_cuda[:real_tokens] = slots_tok[:real_tokens].to(
            self._buffers.previous_pos_indices_cuda.dtype
        )
        self._buffers.previous_pos_id_offsets_cuda[:real_tokens].copy_(
            new_tokens_lens_device[slots_tok[:real_tokens]]
        )
        # Draft tokens pack compactly, omitting each request's bonus/anchor.
        # Build the draft-only row owners at the statically known real-draft
        # size.  The previous scheme parked anchors at ``real_draft``; at a
        # full K / full batch that index is exactly one past the allocation.
        real_draft = real_tokens - n_real
        if real_draft > 0:
            self._buffers.draft_tokens_cuda[:real_draft].copy_(
                gather_packed_draft_tokens(
                    next_draft_tokens=next_draft_tokens_device,
                    batch_slots=prev_slots,
                    verify_lens=result.verify_lens,
                    qo_indptr=result.qo_indptr,
                    num_real=n_real,
                    total_draft_tokens=real_draft,
                ).to(self._buffers.draft_tokens_cuda.dtype)
            )

        apply_device_layout(result.verify_lens, req_idx, result.kv_correction)
        return True

    @staticmethod
    def _ragged_token_lens(generation_requests) -> list[int] | None:
        """Each generation request's token window, or None if the batch is uniform.

        ``py_verify_len`` counts drafted positions; the token window adds the
        bonus position. None unless *every* request carries a window --
        partially windowed batches are silent token misattribution.
        """
        verify_lens = [getattr(request, "py_verify_len", None) for request in generation_requests]
        if not verify_lens or any(v is None for v in verify_lens):
            return None
        return [1 + int(v) for v in verify_lens]

    def _publish_gen_token_layout(
        self, attn_metadata, generation_requests, *, runtime_draft_len: int
    ) -> None:
        """Hand the attention metadata this step's gen-token layout, before it
        prepares.

        Split out of :meth:`_attach_ragged_verify_layout` for ordering:
        ``attn_metadata.prepare()`` is the only consumer of
        ``ragged_verify_lens`` and runs well before the spec metadata is
        assembled. The uniform stride is published here too, because
        ``max_draft_tokens`` is a static buffer-sizing ceiling that does not
        move when a shorter tier is chosen. It cannot live in
        ``update_spec_dec_param`` either: that runs against the base metadata,
        and ``prepare()`` runs against the per-key CUDA-graph copy.
        """
        if attn_metadata is None:
            return
        if hasattr(attn_metadata, "runtime_tokens_per_gen_step"):
            attn_metadata.runtime_tokens_per_gen_step = self.get_runtime_tokens_per_gen_step(
                runtime_draft_len
            )
        if hasattr(attn_metadata, "ragged_verify_lens"):
            attn_metadata.ragged_verify_lens = (
                self._ragged_token_lens(generation_requests)
                if self._dspark_trims_submitted_tokens
                else None
            )
        if hasattr(attn_metadata, "device_windows_mode"):
            # Tells the attention prepare that the host window VALUES are a
            # shape split (bounds only); the true windows land on device
            # through apply_device_ragged_layout after prepare.
            attn_metadata.device_windows_mode = (
                self._dspark_trims_submitted_tokens and self._dspark_device_windows
            )

    def _pinned_host(self, key: str, values, dtype) -> torch.Tensor:
        """A persistent pinned staging buffer holding ``values``.

        Async H2D sources must outlive the queued copy -- PyTorch does not
        extend the lifetime of an async source, so a temporary tensor can be
        reclaimed while the DMA still reads it. Buffers are keyed by name and
        grown monotonically. Two slots support the token and draft gathers
        issued under the same key in one preparation pass. The executor calls
        :meth:`wait_for_input_copy` before the next pass mutates host input, so
        no additional per-slot event or synchronization is needed.
        """
        values = list(values)
        slot = 1 - self._pinned_host_active.get(key, 1)
        bufs = self._pinned_host_cache.setdefault(key, [None, None])
        buf = bufs[slot]
        if buf is None or buf.numel() < len(values) or buf.dtype != dtype:
            buf = torch.empty(max(len(values), 1), dtype=dtype, pin_memory=prefer_pinned())
            bufs[slot] = buf
        self._pinned_host_active[key] = slot
        view = buf[: len(values)]
        if values:
            view.copy_(torch.tensor(values, dtype=dtype))
        return view

    def _attach_ragged_verify_layout(
        self, spec_metadata, attn_metadata, generation_requests
    ) -> None:
        """Publish this step's per-request verify windows to both metadatas.

        Only the DSpark confidence scheduler sets ``py_verify_len``; every
        other path leaves the fields None. Acceptance needs the windows to
        slice correctly; the DSA indexer needs them to expand kv_lens/block
        tables per query token.
        """
        if not self._dspark_trims_submitted_tokens:
            spec_metadata.verify_lens = None
            spec_metadata.qo_indptr = None
            spec_metadata.total_verify_tokens = None
            if attn_metadata is not None and hasattr(attn_metadata, "ragged_verify_lens"):
                attn_metadata.ragged_verify_lens = None
            return

        token_lens = self._ragged_token_lens(generation_requests)
        if token_lens is None:
            spec_metadata.verify_lens = None
            spec_metadata.qo_indptr = None
            spec_metadata.total_verify_tokens = None
            if attn_metadata is not None and hasattr(attn_metadata, "ragged_verify_lens"):
                attn_metadata.ragged_verify_lens = None
            return

        from tensorrt_llm._torch.speculative.ragged_helpers import build_qo_indptr

        n = len(token_lens)
        # Persistent buffers: a captured graph baked in the address it saw at
        # capture time, so a fresh tensor would be invisible to every replay.
        lens_view = self._buffers.ragged_verify_lens_cuda[:n]
        lens_view.copy_(
            self._pinned_host("ragged_verify_lens", token_lens, torch.int32), non_blocking=True
        )
        indptr_view = self._buffers.ragged_qo_indptr_cuda[: n + 1]
        indptr_view.copy_(build_qo_indptr(lens_view), non_blocking=True)
        spec_metadata.verify_lens = lens_view
        spec_metadata.qo_indptr = indptr_view
        spec_metadata.total_verify_tokens = sum(token_lens)
        if attn_metadata is not None and hasattr(attn_metadata, "ragged_verify_lens"):
            attn_metadata.ragged_verify_lens = token_lens

    def _ragged_gather_indices(
        self, slots: list[int], counts: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Row/column index pair for gathering a ragged block out of a
        [num_slots, max_width] device tensor.

        ``slots[i]`` contributes ``counts[i]`` entries taken from columns
        ``0..counts[i]-1``, concatenated in batch order. This replaces the
        ``tensor[slots, :width]`` strided gather used when every request
        verifies the same number of positions.
        """
        rows, cols = ragged_gather_index_lists(slots, counts)
        rows_dev = self._pinned_host("gather_rows", rows, torch.long).to("cuda", non_blocking=True)
        cols_dev = self._pinned_host("gather_cols", cols, torch.long).to("cuda", non_blocking=True)
        return (rows_dev, cols_dev)
