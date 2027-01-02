# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import bisect
import contextlib
import os
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import (TYPE_CHECKING, Any, Callable, Dict, Iterator, List,
                    NamedTuple, Optional, Sequence, Tuple, TypeAlias)

import torch

from tensorrt_llm._profiler import MetadataValue, record_workflow_scope
from tensorrt_llm._utils import prefer_pinned, wait_event
from tensorrt_llm.llmapi.llm_args import (BaseSparseAttentionConfig,
                                          DecodingBaseConfig,
                                          EncodeExtraInputSpec,
                                          QSASparseAttentionConfig,
                                          SeqLenAwareSparseAttentionConfig)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..attention.backends.fmha.phased import bound_capture_by_max_seq_len
from ..attention.backends.interface import GraphVariant
from ..attention.backends.trtllm import TrtllmAttentionMetadata
from ..attention.metadata.core import TrtllmCoreMetadata
from ..distributed import Distributed
from ..host_completion import host_completion_event
from ..hostfunc import HOSTFUNC_USER_DATA_HANDLES, record_hostfunc_graph_replay
from ..memory.monitor.claims import claim_attention_metadata, claim_buffer_pool
from ..memory_buffer_utils import (Buffers, get_memory_buffers, release_guard,
                                   retire_memory_buffers_for_pool)
from ..modules.multi_stream_utils import with_multi_stream
from ..moe.expert_statistic import ExpertStatistic
from ..nccl_window_graph import (abandon_nccl_window_graph_owner,
                                 nccl_window_graph_capture,
                                 release_nccl_window_graph_owner)
from ..nccl_window_tensor_scope import discard_nccl_window_tensor_outputs
from ..speculative.interface import SpecMetadata
from ..speculative.spec_sampler_base import SampleStateTensorsSpec
from ..speculative.utils import get_draft_request_manager
from ..utils import decode_stream_priority, make_weak_ref, piecewise_cuda_graph
from . import device_copy, step_inputs
from .device_copy import CopySite
from .llm_request import LlmRequest, get_draft_token_length
from .replay_inputs import stage_replay_inputs
from .resource_manager import (BaseResourceManager, NoFreeSlotsError,
                               ResourceManager, ResourceManagerType)
from .sampler import SampleStateTensors
from .sampler.sampler_common import SampleType
from .scheduler import ScheduledRequests
from .steady_graph import SteadyGraphs, SteadyStage

if TYPE_CHECKING:
    from ..attention.backends.sparse.qsa.prims_ts_core import \
        PrimsTSGraphResources
    from ..modules.engram import EngramPreReplayHook
    from .multistep_decode_graph import (DecodeGraphInputs, DecodeGraphOutputs,
                                         MultistepDecodeGraph)


# Opt-in: catches attn_metadata/spec_metadata tensors rebound between capture
# and replay. Off by default since replay() is on the per-token critical path.
def _strict_buffer_check_enabled() -> bool:
    """Whether TLLM_CUDA_GRAPH_STRICT_BUFFERS enables strict buffer checking."""
    return os.getenv("TLLM_CUDA_GRAPH_STRICT_BUFFERS", "0") == "1"


_STRICT_BUFFER_CHECK = _strict_buffer_check_enabled()

# A large prime number used for dummy request IDs to avoid collisions
CUDA_GRAPH_DUMMY_REQUEST_ID = (1 << 64) - 1


def cuda_graph_dummy_request_id(runtime_draft_len: int, *, variant: int,
                                max_draft_len: int) -> int:
    """Return the disjoint padding-dummy ID for a draft/window variant."""
    runtime_draft_len = int(runtime_draft_len)
    variant = int(variant)
    max_draft_len = int(max_draft_len)
    if (variant not in (0, 1) or max_draft_len < 0 or runtime_draft_len < 0
            or runtime_draft_len > max_draft_len):
        raise ValueError("invalid CUDA padding dummy identity: "
                         f"draft_len={runtime_draft_len}, variant={variant}, "
                         f"max_draft_len={max_draft_len}")
    return (CUDA_GRAPH_DUMMY_REQUEST_ID - variant * (max_draft_len + 1) -
            runtime_draft_len)


def _padding_dummy_draft_token_capacity(
        spec_config: Optional[DecodingBaseConfig],
        allocated_draft_tokens: int) -> int:
    """Keep DSpark's physical-K bound without restricting tree speculation."""
    if getattr(spec_config, "decoding_type", None) == "DSpark":
        return int(spec_config.max_draft_len)
    return int(allocated_draft_tokens)


# Gen dummies get prompt_len = token_num - 1. Before capturing enc-dec decode
# graphs, EncoderDecoderCudaGraphs.prepare_capture_batch temporarily runs each
# dummy generation request as a one-token context chunk to write its cross-KV
# cache, so enc-dec dummies need one prompt token plus one generated token.
ENC_DEC_CUDA_GRAPH_DUMMY_TOKEN_NUM = 2


@dataclass(frozen=True)
class ADPShapeAgreement:
    """One DSpark policy collective's queue and graph-shape agreement.

    The object is local process state, so ``batch_identity`` is intentionally
    the Python identity on this rank. The collective-derived fields are equal
    across ranks. Only a finalized exact-policy agreement may suppress the
    later graph-shape and padding collectives.
    """

    iteration: int
    batch_identity: int
    local_batch_size: int
    peer_batch_sizes: Tuple[int, ...]
    all_can_graph: bool
    widest_batch_size: int
    graph_batch_size: int
    draft_len: int
    padding_ready: bool
    ragged_bucket: Optional[int] = None
    reuse_graph_shape: bool = False

    @property
    def can_queue(self) -> bool:
        return bool(self.peer_batch_sizes) and all(self.peer_batch_sizes)

    @property
    def can_queue_this_rank(self) -> bool:
        return self.local_batch_size > 0

    def matches(self, batch: ScheduledRequests, iteration: int, *,
                padded: bool) -> bool:
        expected_size = (self.graph_batch_size
                         if padded else self.local_batch_size)
        return (self.iteration == int(iteration)
                and self.batch_identity == id(batch)
                and batch.batch_size == expected_size)


class KeyType(NamedTuple):
    batch_size: int
    draft_len: int
    short_seq_len_mode: bool = False
    is_all_greedy_sample: bool = True
    # Sampling tier captured into this graph. FULL means the graph carries no
    # sampling at all and the sampler runs eagerly after the forward, which is
    # what every graph holds unless enable_in_graph_sampling is set; FAST means the
    # sampling kernels are part of the graph. The two record different kernel
    # sequences, so they cannot share a graph.
    sample_type: SampleType = SampleType.FULL
    # Primarily used for mixed batches of encoder-decoder models.
    num_contexts: int = 0
    context_query_len: int = 0
    num_encoder_tokens: int = 0
    peft_cache_data_type: Optional[torch.dtype] = None
    use_lora_graph: bool = False
    # The one-engine temperature-only sampling variant (vocabulary-sharded
    # Gumbel-max target sampling); False unless that variant was captured, so
    # the stock keys are unchanged otherwise.
    temperature_only: bool = False
    # Total submitted verifier tokens for a ragged generation graph. ``None``
    # retains the existing uniform graph family.
    ragged_verify_bucket: Optional[int] = None
    # Values of the graph variants the decode graphs are keyed by, one per
    # registered GraphVariant in registration order; empty keeps one family.
    variants: Tuple[int, ...] = ()


def sampling_variant(spec_metadata: Optional[SpecMetadata]) -> str:
    """The one-engine sampling variant of a batch, as cuda_graph_config.sampling_variants names it."""
    if getattr(spec_metadata, "is_all_greedy_sample", True):
        return "greedy"
    # The one-engine fast paths' flag, or the vocabulary-shard sampler's.
    if (getattr(spec_metadata, "temperature_only", False)
            or spec_metadata.is_all_temperature_only):
        return "temperature_only"
    return "advanced"


def _capture_warmup_steps(runner: "CUDAGraphRunner") -> int:
    """The eager forwards ``CUDAGraphRunner.capture`` runs of a shape: before capturing it, or
    instead of capturing it in a warmup-only pass. A capture pass that skips them
    (``skip_capture_warmup``) runs none."""
    if runner.skip_capture_warmup and not runner.is_warmup_only:
        return 0
    return runner.WARMUP_STEPS


def _decoder_graph_workflow_metadata(
        runner: "CUDAGraphRunner", key: KeyType, inputs: dict[str, Any],
        operation: str) -> dict[str, MetadataValue]:
    """Observe graph specialization and physical rows, never live occupancy."""
    key = KeyType(*key)
    kv_regime = None
    packed_split = None
    for variant, value in zip(runner.graph_variants, key.variants):
        if variant.name == "kv_regime":
            kv_regime = value
        elif variant.name == "packed_split":
            packed_split = bool(value)
    fields: dict[str, MetadataValue] = {
        "workflow.graph.kind":
        "decoder",
        "workflow.graph.operation":
        operation,
        "workflow.graph.padding_enabled":
        runner.padding_enabled,
        "workflow.graph.warmup_steps":
        _capture_warmup_steps(runner) if operation != "replay" else 0,
        "workflow.graph.batch_capacity":
        key.batch_size,
        "workflow.graph.token_capacity":
        runner._get_num_tokens_for_key(key),
        "workflow.graph.max_beam_width":
        runner.max_beam_width,
        "workflow.graph.key.batch_size":
        key.batch_size,
        "workflow.graph.key.draft_len":
        key.draft_len,
        "workflow.graph.key.short_seq_len_mode":
        key.short_seq_len_mode,
        "workflow.graph.key.is_all_greedy_sample":
        key.is_all_greedy_sample,
        "workflow.graph.key.sample_type":
        key.sample_type.name,
        "workflow.graph.key.num_contexts":
        key.num_contexts,
        "workflow.graph.key.context_query_len":
        key.context_query_len,
        "workflow.graph.key.num_encoder_tokens":
        key.num_encoder_tokens,
        "workflow.graph.key.peft_cache_data_type":
        str(key.peft_cache_data_type)
        if key.peft_cache_data_type is not None else None,
        "workflow.graph.key.use_lora_graph":
        key.use_lora_graph,
        "workflow.graph.key.temperature_only":
        key.temperature_only,
        "workflow.graph.key.ragged_verify_bucket":
        key.ragged_verify_bucket,
        "workflow.graph.key.kv_regime":
        kv_regime,
        "workflow.graph.key.packed_split":
        packed_split,
    }
    for name, field_name in (("input_ids", "input_token_rows"),
                             ("encoder_hidden_states",
                              "encoder_hidden_state_rows")):
        tensor = inputs.get(name)
        if isinstance(tensor, torch.Tensor):
            fields[f"workflow.graph.{field_name}"] = tensor.shape[0]
    return fields


def _decoder_capture_workflow_metadata(
        runner: "CUDAGraphRunner",
        key: KeyType,
        forward_fn: Callable,
        initial_inputs: dict[str, Any],
        enable_spec_decode: bool = False,
        postprocess_fn: Callable | None = None,
        **_kwargs: object) -> dict[str, MetadataValue]:
    """Describe decoder capture capacity and distinguish warmup-only work."""
    return _decoder_graph_workflow_metadata(
        runner, key, initial_inputs,
        "warmup_only" if runner.is_warmup_only else "capture")


def _decoder_replay_workflow_metadata(
    runner: "CUDAGraphRunner",
    key: KeyType,
    current_inputs: dict[str, Any],
    *,
    position_id_offsets: Optional[torch.Tensor] = None,
    **_kwargs: object,
) -> dict[str, MetadataValue]:
    return _decoder_graph_workflow_metadata(runner, key, current_inputs,
                                            "replay")


def _draft_loop_advances_host_lens(
        spec_config: Optional[DecodingBaseConfig]) -> bool:
    """Whether the drafter of `spec_config` advances the host KV lengths in its draft loop."""
    mode = getattr(spec_config, "spec_dec_mode", None)
    return mode is not None and (mode.is_eagle3_one_model()
                                 or mode.is_draft_target_one_model())


def _save_spec_decode_capture_state(
    attn_metadata: Any,
    enable_spec_decode: bool,
    save_host_lens: bool = False,
) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """The device KV lengths, and the host ones if `save_host_lens`, that a capture restores."""
    if not enable_spec_decode or not hasattr(attn_metadata, 'kv_lens_cuda'):
        return None
    if isinstance(attn_metadata, TrtllmCoreMetadata):
        # Every forward derives kv_lens_cuda from the staged lengths; nothing accumulates.
        return None
    runtime = getattr(attn_metadata, 'kv_lens_runtime', None)
    if not save_host_lens or not isinstance(runtime, torch.Tensor):
        runtime = None
    return (attn_metadata.kv_lens_cuda[:attn_metadata.num_seqs].clone(),
            runtime.clone() if runtime is not None else None)


def _restore_spec_decode_capture_state(
        attn_metadata: Any,
        saved: Optional[tuple[torch.Tensor, Optional[torch.Tensor]]]) -> None:
    if saved is None:
        return
    saved_kv_lens_cuda, saved_kv_lens_runtime = saved
    # Speculative decoding updates kv_lens_cuda in-place during every forward.
    # CUDA graph warmup reuses one dummy request for multiple eager forwards, so
    # letting those updates accumulate would make later warmups/capture advertise
    # more KV tokens than the dummy request actually allocated. Restore the
    # single-step input state outside the graph after each forward instead.
    # The draft loop also advances the host lengths (kv_lens_runtime), which
    # bound the device lengths, so they are restored with them.
    batch_size = saved_kv_lens_cuda.shape[0]
    attn_metadata.kv_lens_cuda[:batch_size].copy_(saved_kv_lens_cuda)
    if saved_kv_lens_runtime is not None:
        attn_metadata.kv_lens_runtime.copy_(saved_kv_lens_runtime)
    attn_metadata.on_update_kv_lens()


@dataclass
class CUDAGraphRunnerConfig:
    """Configuration for the CUDAGraphRunner, passed from the decoder runner."""
    use_cuda_graph: bool
    """
    Master switch controlling the model's execution path.

    This flag determines one of three distinct execution paths for the
    decoder runner:

    1.  **`False` (Pure Eager Path):**
        * Forces all execution to be in eager mode.
        * The `CUDAGraphRunner` instance is mostly dormant
        * Methods like `maybe_get_cuda_graph` and `pad_batch`
            will return immediately, signaling the decoder runner to
            run in eager mode.

    2.  **`True` (Eager Fallback Path):**
        * The runner is active and checks for graph eligibility.
        * If a batch is ineligible (e.g., it's a prefill batch,
            stats collection is on, or it's an unsupported batch size),
            the runner signals a fallback to eager mode for that batch.

    3.  **`True` (CUDA Graph Path):**
        * The runner finds an eligible batch and a matching graph.
        * The graph is then captured (if new) or replayed.

    Note: As of this implementation, the decoder runner *always* calls
    `cuda_graph_runner.pad_batch` and `cuda_graph_runner.maybe_get_cuda_graph`
    even when this is `False`. This could be refactored in the future
    so that the decoder runner bypasses the `CUDAGraphRunner` entirely in Case 1.
    """
    cuda_graph_padding_enabled: bool
    cuda_graph_batch_sizes: list[int]
    max_cuda_graph_batch_size: int
    max_beam_width: int
    max_num_tokens: int
    num_seq_slots: int = field(kw_only=True)
    spec_config: Optional[DecodingBaseConfig]
    use_mrope: bool
    original_max_total_draft_tokens: int
    enable_attention_dp: bool
    is_encoder_decoder: bool
    batch_size: int
    mapping: Mapping
    dist: Optional[Distributed]
    dynamic_draft_len_mapping: Optional[Dict[int, int]] = None
    sparse_attention_config: Optional[BaseSparseAttentionConfig] = None
    # Total sequence length at or below which a generation batch replays the
    # short-sequence graph family; None captures one family. Derived from the
    # sparse attention config when it asks for the split, else from the model's
    # runtime hooks.
    short_long_seq_len_threshold: Optional[int] = None
    # Give the graph metadata a buffer pool of its own instead of the
    # process-wide one, so no other engine writes its metadata buffers (an
    # engine that skips unchanged uploads into them relies on that).
    private_metadata_buffers: bool = False
    # Capture decode graphs on a high-priority stream for a small engine
    # (RuntimeHooks.prioritize_decode_graphs).
    prioritize_decode_graphs: bool = False
    # Write a replay's input ids and positions in one launch
    # (RuntimeHooks.stage_decode_inputs).
    stage_decode_inputs: bool = False
    # Agree on a captured graph to replay in the attention-DP shape exchange
    # (RuntimeHooks.skip_adp_count_gather).
    skip_adp_count_gather: bool = False
    # Require attention-DP ranks to agree on exact CUDA graph capture keys before replay.
    agree_adp_capture_keys: bool = False
    enable_encoder_decoder_mixed_cuda_graph: bool = False
    enable_in_graph_sampling: bool = False
    # One-engine sampling variants that have graphs (cuda_graph_config.sampling_variants); None for all.
    sampling_variants: Optional[frozenset[str]] = None
    static_input_ids: Optional[torch.Tensor] = None
    """The decoder runner's own int32 input-id buffer. When given (with
    ``static_position_ids``), the graphs' static inputs are views of the
    decoder runner's buffers: every write the runner makes is already the graphs'
    input, and replay copies nothing. For runners that rewrite every token's
    input each step."""
    static_position_ids: Optional[torch.Tensor] = None


class CUDAGraphRunner:
    """
    Manages the lifecycle and execution of CUDA graphs for the decoder runner.

    This unified class handles high-level orchestration (padding, eligibility)
    and low-level execution (capturing, resource management, replaying) for
    multiple graphs, keyed by batch shape and execution-path specializations.
    """
    WARMUP_STEPS = 1
    # CUDAGraphRunnerConfig.short_long_seq_len_threshold, when the config set one.
    _configured_seq_len_threshold: Optional[int] = None
    # The variants the decode graphs are keyed by besides their shape; set by
    # the decoder's graph component once the KV cache exists, empty keeps one
    # family. A variant's value is pinned while a capture pass runs, like the
    # sampling tier: one entry per variant, None when not pinned.
    graph_variants: Tuple[GraphVariant, ...] = ()
    _capture_variants: Tuple[Optional[int], ...] = ()
    # Default for runners built without __init__ (test stubs).
    _adp_graph_batch_hint: Optional[List[Tuple[bool, int, int]]] = None
    # Whether _agree_graph_shape can agree on a replay key (config.skip_adp_count_gather).
    _agreement_carries_replay_key = True
    # Set for a capture pass whose shapes were all warmed by the warmup-only
    # pass: capture() then starts without an eager forward.
    skip_capture_warmup: bool = False
    multistep_enabled = False
    steady_program = False
    keep_steady_graphs = False
    last_multistep_replay_key: KeyType | None = None
    _multistep_chain: "MultistepDecodeGraph | None" = None
    _multistep_chain_key: KeyType | None = None
    _multistep_chain_signature: tuple | None = None
    _multistep_capture_failure: tuple[tuple, int] | None = None

    def __init__(self, config: CUDAGraphRunnerConfig):
        self.config = config

        # High-level configuration from the config object
        self.enabled = config.use_cuda_graph
        self.padding_enabled = config.cuda_graph_padding_enabled
        self.supported_batch_sizes = config.cuda_graph_batch_sizes
        self.max_supported_batch_size = config.max_cuda_graph_batch_size
        self.max_beam_width = config.max_beam_width
        self.spec_config = config.spec_config
        self.sparse_config = config.sparse_attention_config
        self._configured_seq_len_threshold = config.short_long_seq_len_threshold
        self.is_encoder_decoder = config.is_encoder_decoder
        self.enable_encoder_decoder_mixed_cuda_graph = (
            config.enable_encoder_decoder_mixed_cuda_graph)
        self.enable_in_graph_sampling = config.enable_in_graph_sampling
        # Set by DecoderCudaGraphs while capturing an in-graph sampling tier pass.
        self._capture_sample_type: Optional[SampleType] = None
        self.graph_variants = ()
        self._capture_variants = ()
        self._capture_stream: Optional[torch.cuda.Stream] = None
        # Resolves a runtime batch to its tier; registered through the decoder runner so the
        # graph runner does not need to know about the sampler.
        self._sample_type_resolver: Optional[Callable[
            [ScheduledRequests, Optional[SampleType]], SampleType]] = None
        # Called just before each replay, after the static input buffers are
        # filled. For state a model computes inside its own forward and a graph
        # therefore captures the address of: a replay runs no Python, so nothing
        # else refreshes it. Registered by the model.
        self._pre_replay_hooks: List[Callable[
            [KeyType, int, Dict[str, Any], Dict[str, Any]], None]] = []
        self._pre_replay_position_ids: Optional[torch.Tensor] = None
        # What the MRoPE delta read-slot buffer is known to hold: (buffer address, the dummy seq
        # slot, leading rows). Only replay() writes the buffer; it skips refilling rows that
        # already hold the dummy slot.
        self._mrope_dummy_rows: Optional[Tuple[int, int, int]] = None

        self.steady_graphs = SteadyGraphs()
        self.graphs: Dict[KeyType, torch.cuda.CUDAGraph] = {}
        # Graphs captured with a step-input pack's prologue, and that pack (step_inputs.capture_prologue).
        self._step_input_prologue_keys: Dict[KeyType, Any] = {}
        # Graphs captured with a copier's in-graph final flush prologue, and that copier
        # (device_copy.capture_prologue).
        self._prologue_copiers: Dict[KeyType, Any] = {}
        self.graph_outputs: Dict[KeyType,
                                 Callable[[], Optional[torch.Tensor]]] = {}
        self.graph_metadata: Dict[KeyType, Dict[str, Any]] = {}
        # Keys of the graphs that captured host functions.
        self._hostfunc_graph_keys: set[KeyType] = set()
        self.memory_pool = None
        self.padding_dummy_requests: Dict[int, LlmRequest] = {}
        # (batch, every rank's sampling mode) when the padding exchange carried one.
        self._sampling_modes: Optional[Tuple[ScheduledRequests,
                                             List[int]]] = None
        # The graph every attention-DP rank agreed to replay this step, or None.
        self._adp_replay_key: Optional[KeyType] = None
        self.dynamic_draft_len_mapping = config.dynamic_draft_len_mapping

        self.shared_static_tensors: Dict[str, torch.Tensor] = {}
        self.forward_scratch_buffers = Buffers()
        claim_buffer_pool(self.forward_scratch_buffers)
        if self.enabled:
            self._create_shared_static_tensors()
        self.cuda_graph_meta_buffers = (Buffers()
                                        if config.private_metadata_buffers else
                                        get_memory_buffers())
        if self.cuda_graph_meta_buffers is not get_memory_buffers():
            claim_buffer_pool(self.cuda_graph_meta_buffers)

        # On-the-fly capture is disabled by default to prevent workspace
        # tensor reallocation from invalidating addresses baked into existing
        # CUDA graphs.  Use allow_capture() context manager during warmup.
        self._capture_allowed = False
        self.is_warmup_only = False

        # Attention-DP padding hint: the per-rank ``(can_run_cuda_graph,
        # batch_size, sample_tier)`` rows that ``_get_padded_batch`` otherwise
        # gathers itself. The executor stashes them when its packed
        # post-schedule exchange (enable_packed_sync) already carried the
        # values; the next ``_get_padded_batch`` pops the hint instead of
        # gathering. Set and cleared only by rank-uniform executor code, so on
        # any rank the runner either has a hint or gathers -- never a mix.
        # Callers outside the executor loop (warmup, KV-cache estimation,
        # drafters) never see one and gather exactly as before.
        self._adp_graph_batch_hint: Optional[List[Tuple[bool, int, int]]] = None

    def _create_shared_static_tensors(self):
        """Allocates static tensors sized for the largest possible batch."""
        runtime_draft_token_buffer_width = (
            self.config.original_max_total_draft_tokens
            if self.config.spec_config is not None else 0)
        token_per_request = runtime_draft_token_buffer_width + 1
        max_total_tokens = (self.max_supported_batch_size *
                            self.max_beam_width * token_per_request)
        if self.enable_encoder_decoder_mixed_cuda_graph:
            # A mixed encoder-decoder batch can contain multiple decoder
            # context tokens per request, unlike a pure generation batch.
            max_total_tokens = self.config.max_num_tokens
        max_total_tokens = min(max_total_tokens, self.config.max_num_tokens)

        self._pre_replay_position_ids = None
        if self.config.static_input_ids is not None:
            input_ids = self.config.static_input_ids
            position_ids = self.config.static_position_ids
            if (self.config.use_mrope or position_ids is None
                    or input_ids.dtype != torch.int32
                    or position_ids.dtype != torch.int32 or input_ids.dim() != 1
                    or position_ids.dim() != 1 or not input_ids.is_contiguous()
                    or not position_ids.is_contiguous()
                    or min(input_ids.numel(),
                           position_ids.numel()) < max_total_tokens):
                raise ValueError(
                    "CUDA graph static inputs from the engine's buffers need "
                    "two contiguous 1-D int32 buffers of at least "
                    f"{max_total_tokens} tokens and no MRoPE.")
            self.shared_static_tensors = {
                "input_ids": input_ids[:max_total_tokens],
                "position_ids": position_ids[:max_total_tokens].unsqueeze(0),
            }
            return
        self.shared_static_tensors = {
            "input_ids":
            torch.ones((max_total_tokens, ), device="cuda", dtype=torch.int32),
            "position_ids":
            torch.zeros((1, max_total_tokens), device="cuda",
                        dtype=torch.int32),
        }
        if self.config.use_mrope:
            self.shared_static_tensors["position_ids"] = torch.zeros(
                (3, 1, max_total_tokens), device="cuda", dtype=torch.int32)
            self.shared_static_tensors[
                "mrope_delta_read_seq_slots"] = torch.zeros(
                    (max_total_tokens, ), device="cuda", dtype=torch.long)

    def _get_static_encoder_hidden_states(
        self,
        encoder_hidden_states: torch.Tensor,
        num_encoder_tokens: int,
        *,
        allow_allocate: bool,
    ) -> torch.Tensor:
        """Return the stable mixed-graph encoder input, allocating at warmup."""
        if encoder_hidden_states.ndim != 2:
            raise RuntimeError(
                "Mixed encoder-decoder CUDA graphs require rank-2 packed "
                "encoder hidden states.")

        static_encoder_hidden_states = self.shared_static_tensors.get(
            "encoder_hidden_states")
        if static_encoder_hidden_states is None:
            if not allow_allocate:
                raise RuntimeError(
                    "Mixed encoder-decoder CUDA graph replay requires the "
                    "encoder hidden-state buffer initialized during warmup.")
            if self.graphs:
                raise RuntimeError(
                    "Mixed encoder-decoder CUDA graph encoder hidden-state "
                    "buffer cannot be allocated after graph capture.")
            static_encoder_hidden_states = encoder_hidden_states.new_empty(
                (num_encoder_tokens, encoder_hidden_states.shape[1]))
            self.shared_static_tensors[
                "encoder_hidden_states"] = static_encoder_hidden_states

        if static_encoder_hidden_states.shape[0] < num_encoder_tokens:
            raise RuntimeError(
                "Mixed encoder-decoder CUDA graph encoder hidden-state buffer "
                f"has capacity {static_encoder_hidden_states.shape[0]}, but "
                f"{num_encoder_tokens} tokens were requested.")
        return static_encoder_hidden_states[:num_encoder_tokens]

    def _is_mixed_encoder_decoder_batch(self, batch: ScheduledRequests) -> bool:
        return (self.is_encoder_decoder and batch.num_context_requests > 0
                and batch.num_generation_requests > 0)

    def _can_run_cuda_graph_batch(self, batch: ScheduledRequests) -> bool:
        return (batch.can_run_cuda_graph
                or (self.enable_encoder_decoder_mixed_cuda_graph
                    and self._is_mixed_encoder_decoder_batch(batch)))

    def _gather_adp_graph_batch_info(
            self,
            batch: ScheduledRequests,
            can_run_cuda_graph: bool,
            sample_type: SampleType,
            sampling_mode: Optional[int] = None,
            variants: Optional[Sequence[Optional[int]]] = None,
            replay_tokens: Optional[int] = None,
            key_tag: Optional[int] = None):
        """Return ``[(can_run_cuda_graph, batch_size, sample_type, variants)]``
        per TP rank.

        One fixed-size exchange, entered by every rank unconditionally. The
        sampling tier rides along because it is part of the graph key: ranks
        that resolved different tiers would otherwise replay different graphs.
        So does the value of every graph variant the decode graphs are keyed
        by (-1 from a caller that does not agree them); ``variants`` of a rank
        holds one entry per variant, None for a value the rank did not send.
        A ``sampling_mode`` (every rank passes one or none) rides along too, for
        ``take_sampling_modes``. So do ``replay_tokens`` and ``key_tag`` (every
        rank passes each or none), appended to each rank's tuple in that order.
        """
        payload = [
            bool(can_run_cuda_graph), batch.batch_size, sample_type.value
        ]
        num_variants = len(self.graph_variants)
        for index in range(num_variants):
            value = None if variants is None else variants[index]
            payload.append(-1 if value is None else int(value))
        if sampling_mode is not None:
            payload.append(sampling_mode)
        if replay_tokens is not None:
            payload.append(replay_tokens)
        if key_tag is not None:
            payload.append(key_tag)
        gathered = self.config.dist.tp_allgather_int64(payload)
        flags = gathered[:, 0].astype(bool).tolist()
        sizes = gathered[:, 1].tolist()
        tiers = gathered[:, 2].tolist()
        column = 3
        # Most models key their decode graphs by no variant.
        rank_variants = [()] * len(flags)
        if num_variants:
            rank_variants = [
                tuple(None if value < 0 else int(value) for value in row)
                for row in gathered[:, column:column + num_variants].tolist()
            ]
            column += num_variants
        if sampling_mode is not None:
            self._sampling_modes = (batch, gathered[:, column].tolist())
            column += 1
        info = list(zip(flags, sizes, tiers, rank_variants))
        if replay_tokens is not None:
            replay_col = gathered[:, column].tolist()
            column += 1
            info = [(*rank_info, tokens)
                    for rank_info, tokens in zip(info, replay_col)]
        if key_tag is not None:
            tag_col = gathered[:, column].tolist()
            info = [(*rank_info, tag) for rank_info, tag in zip(info, tag_col)]
        return info

    def _max_total_seq_len(
        self,
        batch: ScheduledRequests,
        new_tensors_device: Optional[SampleStateTensors] = None,
        promoted_context_request_ids: frozenset[int] = frozenset()
    ) -> int:
        """Longest total sequence length a generation row of ``batch`` reads.

        The sequence length of the execution view: the tokens of this step
        included, ``max_draft_len`` more for speculative rows, one more for a
        row the overlap scheduler already assigned to a batch, and the context
        cursor for a promoted final-context row. Keys the sparse short/long
        graph families and the KV regime of the FP4 MLA decode dispatcher.
        """
        return max(self._total_seq_lens(batch, new_tensors_device,
                                        promoted_context_request_ids),
                   default=0)

    def _total_seq_lens(
        self,
        batch: ScheduledRequests,
        new_tensors_device: Optional[SampleStateTensors] = None,
        promoted_context_request_ids: frozenset[int] = frozenset()
    ) -> List[int]:
        """Total sequence length each generation row of ``batch`` reads, as
        ``_max_total_seq_len`` takes the longest of."""
        new_tokens_device, next_draft_tokens_device = None, None
        if new_tensors_device is not None:
            new_tokens_device = new_tensors_device.new_tokens
            if isinstance(new_tensors_device, SampleStateTensorsSpec):
                next_draft_tokens_device = new_tensors_device.next_draft_tokens
        overlap_scheduler_enabled = new_tokens_device is not None
        total_seq_lens = []
        for request in batch.generation_requests:
            is_spec_request = get_draft_token_length(
                request) > 0 or next_draft_tokens_device is not None
            num_draft_tokens = self.spec_config.max_draft_len if is_spec_request else 0
            if request.py_request_id in promoted_context_request_ids:
                # A promoted context row may retain overlap bookkeeping
                # such as py_batch_idx from an earlier context chunk. That
                # state describes the previous batch, not the sequence
                # length of the final prompt token executed by this graph.
                # Use the authoritative context cursor so graph keying
                # matches the decode-shaped input prepared for this row.
                total_seq_len = request.context_current_position + 1
            # With overlap scheduler disabled or dummy request or not assigned to a batch,
            elif not overlap_scheduler_enabled or request.is_dummy or request.py_batch_idx is None:
                total_seq_len = request.max_beam_num_tokens + num_draft_tokens
            # Other cases
            else:
                total_seq_len = request.max_beam_num_tokens + num_draft_tokens + 1
            total_seq_lens.append(total_seq_len)
        return total_seq_lens

    @property
    def short_long_seq_len_threshold(self) -> Optional[int]:
        """The total sequence length splitting the short and long graph families, or None for one family.

        The runner config's value when it set one, else the sparse attention
        config's when that asks for the split.
        """
        if self._configured_seq_len_threshold is not None:
            return self._configured_seq_len_threshold
        if (isinstance(self.sparse_config, SeqLenAwareSparseAttentionConfig)
                and self.sparse_config.needs_separate_short_long_cuda_graphs()):
            return self.sparse_config.seq_len_threshold
        return None

    @property
    def short_seq_len_limit(self) -> int | None:
        """Last total length the short graph can serve, including speculative headroom."""
        threshold = self.short_long_seq_len_threshold
        if threshold is None:
            return None
        from ..speculative import get_num_extra_kv_tokens
        return threshold - get_num_extra_kv_tokens(self.spec_config)

    def _get_seq_len_mode(
        self,
        batch: ScheduledRequests,
        new_tensors_device: Optional[SampleStateTensors] = None,
        promoted_context_request_ids: frozenset[int] = frozenset()
    ) -> bool:
        """Select the sparse-attention graph family for the execution view.

        ``promoted_context_request_ids`` contains semantic final-context rows
        that the decoder runner temporarily placed in the generation list. It is
        empty for the existing generation-only path.
        """
        limit = self.short_seq_len_limit
        short_seq_len_mode = limit is not None and self._max_total_seq_len(
            batch, new_tensors_device, promoted_context_request_ids) <= limit
        return short_seq_len_mode

    def get_graph_key(
        self,
        batch: ScheduledRequests,
        new_tensors_device: Optional[SampleStateTensors] = None,
        spec_resource_manager: Optional[BaseResourceManager] = None,
        spec_metadata: Optional[SpecMetadata] = None,
        promoted_context_request_ids: frozenset[int] = frozenset(),
        peft_cache_data_type: Optional[torch.dtype] = None,
        use_lora_graph: bool = False,
        forced_sample_type: Optional[SampleType] = None,
        forced_variants: Optional[Sequence[Optional[int]]] = None,
        resolved_graph_shape: Optional[Tuple[SampleType, Tuple[Optional[int],
                                                               ...]]] = None,
    ) -> Optional[KeyType]:
        batch_size = batch.batch_size

        # Promoted IDs correct the sequence length observed by sparse
        # short/long graph selection.
        short_seq_len_mode = self._get_seq_len_mode(
            batch, new_tensors_device, promoted_context_request_ids)

        # Spec one-engine sampler has two code paths (argmax fast-path vs
        # advanced sampling kernel). Include this in the key so we capture
        # both variants and dispatch at replay based on actual batch state.
        # Default to True (greedy fast-path) when the metadata doesn't carry
        # this field (non-one-engine paths or non-spec batches).
        # maybe_get_cuda_graph checks the same variant against the captured ones.
        variant = sampling_variant(spec_metadata)
        is_all_greedy_sample = variant == "greedy"
        # The temperature-only variant of the advanced-sampling graphs.
        temperature_only = variant == "temperature_only"

        # Sampling tier and the value of every graph variant the decode graphs
        # are keyed by may already be resolved locally or agreed across ADP
        # ranks.
        if resolved_graph_shape is None:
            resolved_graph_shape = (
                forced_sample_type if forced_sample_type is not None else
                self._resolve_sample_type(batch, promoted_context_request_ids),
                self._graph_variants_for_batch(batch, new_tensors_device,
                                               promoted_context_request_ids,
                                               forced_variants),
            )
        sample_type, variants = resolved_graph_shape

        # With dynamic spec decode, the draft length may be zero even when enable_spec_decode is True,
        # so we need to get the draft length from the batch instead of using enable_spec_decode.
        draft_lens = {
            len(request.py_draft_tokens)
            for request in batch.generation_requests
        }
        draft_len = max(draft_lens)
        assert len(draft_lens) == 1, "All draft lengths must be the same"
        context_requests = batch.context_requests
        num_contexts = len(context_requests)
        context_query_len = 0
        if num_contexts:
            context_query_len = int(context_requests[0].context_chunk_size)
            if any(
                    int(request.context_chunk_size) != context_query_len
                    for request in context_requests[1:]):
                return None
        num_encoder_tokens = sum(
            int(request.encoder_output_len) for request in context_requests
            if not request.py_skip_cross_kv_projection)
        return KeyType(batch_size=batch_size,
                       draft_len=draft_len,
                       short_seq_len_mode=short_seq_len_mode,
                       is_all_greedy_sample=is_all_greedy_sample,
                       sample_type=sample_type,
                       num_contexts=num_contexts,
                       context_query_len=context_query_len,
                       num_encoder_tokens=num_encoder_tokens,
                       peft_cache_data_type=peft_cache_data_type,
                       use_lora_graph=use_lora_graph,
                       temperature_only=temperature_only,
                       ragged_verify_bucket=self._ragged_verify_bucket(batch),
                       variants=variants)

    def set_capture_sample_type(self,
                                sample_type: Optional[SampleType]) -> None:
        """Pin the tier captured by the current pass; None restores runtime resolution."""
        self._capture_sample_type = sample_type

    def set_graph_variants(self, variants: Sequence[GraphVariant]) -> None:
        """Key the decode graphs by ``variants`` besides their shape; none restores one family."""
        self.graph_variants = tuple(variants)
        self._capture_variants = (None, ) * len(self.graph_variants)

    def set_capture_variant(self, name: str, value: Optional[int]) -> None:
        """Pin the value of variant ``name`` captured by the current pass; None restores runtime resolution."""
        index = [variant.name for variant in self.graph_variants].index(name)
        pinned = list(self._capture_variants)
        pinned[index] = value
        self._capture_variants = tuple(pinned)

    def register_sample_type_resolver(
        self,
        resolver: Optional[Callable[[ScheduledRequests, Optional[SampleType]],
                                    SampleType]]
    ) -> None:
        """Register how a runtime batch maps to its sampling tier."""
        self._sample_type_resolver = resolver

    def register_pre_replay_hook(
        self, hook: Callable[[KeyType, int, Dict[str, Any], Dict[str, Any]],
                             None]
    ) -> None:
        """Register a callback to run immediately before every graph replay.

        The hook receives ``(key, num_tokens, static_tensors, current_inputs)``. It runs
        after the static input buffers have been filled and outside any capture region, so
        it may issue device work on the current stream but must not allocate storage the
        graph reads -- writes have to be in place, into the buffers capture recorded.
        Position IDs include any speculative overlap correction, in separate storage
        so the captured preprocessing still applies that correction exactly once.
        """
        self._pre_replay_hooks.append(hook)

    def unregister_pre_replay_hook(
        self, hook: Callable[[KeyType, int, Dict[str, Any], Dict[str, Any]],
                             None]
    ) -> None:
        """Remove this observer without mutating an in-progress hook iteration."""
        self._pre_replay_hooks = [
            other for other in self._pre_replay_hooks if other != hook
        ]

    @property
    def fusible_engram_hook(self) -> "EngramPreReplayHook | None":
        """The sole Engram hook, which can run early without reordering another hook."""
        if len(self._pre_replay_hooks) != 1:
            return None
        from ..modules.engram import EngramPreReplayHook

        hook = self._pre_replay_hooks[0]
        return hook if isinstance(hook, EngramPreReplayHook) else None

    def pre_replay_hook_positions(self, num_tokens: int) -> torch.Tensor:
        """Flat storage of the hooks' corrected positions for a ``num_tokens``
        replay, for a preparation that does the hooks' work itself."""
        assert not self.config.use_mrope
        if self._pre_replay_position_ids is None:
            self._pre_replay_position_ids = torch.empty_like(
                self.shared_static_tensors["position_ids"])
        return self._pre_replay_position_ids.view(-1)[:num_tokens]

    def _resolve_sample_type(
        self,
        batch: ScheduledRequests,
        promoted_context_request_ids: frozenset[int] = frozenset()
    ) -> SampleType:
        """Sampling tier the graph for this batch must contain.

        FULL when in-graph sampling is off, so the key -- and the graphs it
        selects -- match the pre-tier engine.

        Only resolves; the buffers the in-graph step reads are staged later, by
        the decoder runner, once it has settled which batch the forward runs on. The
        tier has to be known here because it is part of the key that decides
        which graph is replayed.
        """
        if not self.config.enable_in_graph_sampling or self._sample_type_resolver is None:
            return SampleType.FULL
        # A promoted final-context row is a generation request in the execution
        # view but not in the batch the sampler is handed, so those steps are
        # staged FULL and sampled eagerly. Resolve FULL too, or the key would
        # ask for a FAST graph whose sampling kernels then never run.
        if promoted_context_request_ids:
            return SampleType.FULL
        # During a capture pass the tier is pinned, so the graph records that
        # tier's kernels rather than the one the all-dummy warmup batch would
        # resolve to on its own.
        return self._sample_type_resolver(batch, self._capture_sample_type)

    def _get_compatible_mixed_encoder_decoder_key(self,
                                                  key: KeyType) -> KeyType:
        """Round the packed encoder extent up to a captured graph key."""
        if (not self.padding_enabled or self._capture_allowed
                or key in self.graph_metadata or key.num_encoder_tokens == 0):
            return key

        key_without_encoder_extent = key._replace(num_encoder_tokens=0)
        compatible_keys = [
            captured_key for captured_key in self.graph_outputs
            if isinstance(captured_key, KeyType) and captured_key._replace(
                num_encoder_tokens=0) == key_without_encoder_extent
            and captured_key.num_encoder_tokens >= key.num_encoder_tokens
        ]
        if not compatible_keys:
            return key
        return min(compatible_keys,
                   key=lambda captured_key: captured_key.num_encoder_tokens)

    def _graph_variants_for_batch(
        self,
        batch: ScheduledRequests,
        new_tensors_device: Optional[SampleStateTensors] = None,
        promoted_context_request_ids: frozenset[int] = frozenset(),
        forced: Optional[Sequence[Optional[int]]] = None,
    ) -> Tuple[int, ...]:
        """Value of every graph variant for ``batch``; empty without variants.

        A value is the agreed one when the caller passes it in ``forced``,
        else the one pinned by a capture pass, so the graph records the
        behavior of that value. Otherwise a shape with one value takes it
        without measuring the step, and a shape with several asks the variant
        on the KV length each row reads (its sequence length plus the extra KV
        of one-engine speculation).
        """
        if not self.graph_variants:
            return ()
        # Read from the requests only for a variant that is neither agreed
        # nor pinned.
        draft_len = None
        kv_lens = None
        values = []
        for index, variant in enumerate(self.graph_variants):
            if forced is not None and forced[index] is not None:
                values.append(int(forced[index]))
                continue
            pinned = self._capture_variants[index]
            if pinned is not None:
                values.append(int(pinned))
                continue
            if draft_len is None:
                draft_len = max((len(request.py_draft_tokens)
                                 for request in batch.generation_requests),
                                default=0)
            shape_values = variant.values(batch.batch_size, draft_len)
            if len(shape_values) == 1:
                # Most shapes have one value; the step's KV cannot change it.
                values.append(int(shape_values[0]))
                continue
            if kv_lens is None:
                # One-engine speculation reads max_draft_len - 1 KV tokens
                # beyond the row's sequence length (the sparse short/long
                # split counts them too).
                from ..speculative import get_num_extra_kv_tokens
                extra_kv = get_num_extra_kv_tokens(self.spec_config)
                kv_lens = [
                    length + extra_kv for length in self._total_seq_lens(
                        batch, new_tensors_device, promoted_context_request_ids)
                ]
            values.append(
                int(variant.of_step(batch.batch_size, draft_len, kv_lens)))
        return tuple(values)

    def _get_compatible_variant_key(self, key: KeyType) -> KeyType:
        """Replay a captured graph of another variant value when the step's own was not captured.

        The variants are settled from the last to the first. Each one picks
        its value with its ``replayable`` rule among the values captured for
        the step's shape and the variants already settled, whatever the
        earlier ones are.
        """
        if self._capture_allowed or key in self.graph_metadata:
            return key
        shape = key._replace(variants=())
        for index in reversed(range(len(key.variants))):
            settled = key.variants[index + 1:]
            captured = sorted({
                captured_key.variants[index]
                for captured_key in self.graph_metadata
                if isinstance(captured_key, KeyType)
                and len(captured_key.variants) == len(key.variants)
                and captured_key.variants[index + 1:] == settled
                and captured_key._replace(variants=()) == shape
            })
            value = int(self.graph_variants[index].replayable(
                key.variants[index], captured))
            key = key._replace(variants=key.variants[:index] + (value, ) +
                               settled)
            if index and key in self.graph_metadata:
                return key
        return key

    def _ragged_verify_bucket(self, batch: ScheduledRequests) -> Optional[int]:
        """Optional token bucket supplied by a specialized graph runner."""
        return None

    @staticmethod
    def _adp_collective_key_tag(key: KeyType) -> int:
        """Pack collective-sensitive replay key fields into one non-negative int64."""
        bucket = (0 if key.ragged_verify_bucket is None else
                  (int(key.ragged_verify_bucket) + 1))
        return ((int(key.draft_len) << 34)
                | (int(key.is_all_greedy_sample) << 33)
                | (int(key.temperature_only) << 32)
                | (bucket & 0xFFFFFFFF))

    def _resolve_captured_key(
            self, key: Optional[KeyType],
            is_mixed_encoder_decoder: bool) -> Optional[KeyType]:
        """Return the captured graph key matching ``key``, or None if uncaptured."""
        if key is None:
            return None
        if is_mixed_encoder_decoder:
            key = self._get_compatible_mixed_encoder_decoder_key(key)
        if key in self.graph_metadata:
            return key
        if key.variants:
            compat = self._get_compatible_variant_key(key)
            if compat in self.graph_metadata:
                return compat
        return None

    def _agree_graph_shape(
        self,
        batch: ScheduledRequests,
        can_run_cuda_graph: bool,
        promoted_context_request_ids: frozenset[int],
        new_tensors_device: Optional[SampleStateTensors] = None,
        replay_key: Optional[KeyType] = None,
        local_graph_shape: Optional[Tuple[SampleType, Tuple[Optional[int],
                                                            ...]]] = None,
        key_tag: Optional[int] = None,
    ) -> Tuple[bool, Optional[SampleType], Optional[Tuple[Optional[int], ...]]]:
        """Agree on graph eligibility, rows, sampling tier and graph variants
        across ADP ranks.

        The agreed value of a variant is the largest one among the ranks', so
        every rank replays the same graph family and its own rows are covered
        (``GraphVariant``); the variants are None without the agreement.
        """
        if not (self.enabled and self.config.enable_attention_dp
                and self.config.mapping.tp_size > 1):
            return True, None, None
        if local_graph_shape is None:
            local_graph_shape = (
                self._resolve_sample_type(batch, promoted_context_request_ids),
                self._graph_variants_for_batch(batch, new_tensors_device,
                                               promoted_context_request_ids),
            )
        local_sample_type, local_variants = local_graph_shape
        # The flag is the same on every rank, so either every payload carries a
        # replay size (0 without a key) or none does.
        replay_tokens = None
        if self.config.skip_adp_count_gather:
            replay_tokens = (0 if replay_key is None else
                             self._get_num_tokens_for_key(replay_key))
        gather_kwargs: Dict[str, Any] = dict(variants=local_variants,
                                             replay_tokens=replay_tokens)
        if key_tag is not None:
            gather_kwargs["key_tag"] = key_tag
        graph_batch_info = self._gather_adp_graph_batch_info(
            batch, can_run_cuda_graph, local_sample_type, **gather_kwargs)
        all_can_graph = all(rank_info[0] for rank_info in graph_batch_info)
        all_batch_sizes_equal = all(rank_info[1] == graph_batch_info[0][1]
                                    for rank_info in graph_batch_info)
        if not all_can_graph or not all_batch_sizes_equal:
            return False, None, None
        if key_tag is not None:
            rank_tags = [rank_info[-1] for rank_info in graph_batch_info]
            if not all(tag == rank_tags[0] and tag >= 0 for tag in rank_tags):
                return False, None, None
        same_tier = all(rank_info[2] == graph_batch_info[0][2]
                        for rank_info in graph_batch_info)
        forced_sample_type = local_sample_type if same_tier else SampleType.FULL
        forced_variants = self._largest_variants(
            [rank_info[3] for rank_info in graph_batch_info])
        if same_tier and replay_tokens and all(
                rank_info[3] == tuple(local_variants)
                and rank_info[4] == replay_tokens
                for rank_info in graph_batch_info):
            self._adp_replay_key = replay_key
        return True, forced_sample_type, forced_variants

    @staticmethod
    def _largest_variants(
        rank_variants: Sequence[Sequence[Optional[int]]]
    ) -> Tuple[Optional[int], ...]:
        """Per variant, the largest value among the ranks' (None entries ignored); None when no rank sent one."""
        agreed = []
        for values in zip(*rank_variants):
            known = [value for value in values if value is not None]
            agreed.append(max(known) if known else None)
        return tuple(agreed)

    def _captured_replay_key(
        self,
        batch: ScheduledRequests,
        can_run_cuda_graph: bool,
        is_mixed_encoder_decoder: bool,
        new_tensors_device: Optional[SampleStateTensors],
        spec_resource_manager: Optional[BaseResourceManager],
        spec_metadata: Optional[SpecMetadata],
        promoted_context_request_ids: frozenset[int],
        peft_cache_data_type: Optional[torch.dtype],
        use_lora_graph: bool,
        local_graph_shape: Tuple[SampleType, Tuple[Optional[int], ...]],
    ) -> Optional[KeyType]:
        """This rank's captured uniform generation graph of ``batch`` at its own
        tier, or None where a rank holding it could still run eagerly."""
        if (not can_run_cuda_graph or is_mixed_encoder_decoder
                or promoted_context_request_ids or self.config.use_mrope
                or self._capture_allowed
                or batch.batch_size not in self.supported_batch_sizes):
            return None
        key = self.get_graph_key(batch,
                                 new_tensors_device,
                                 spec_resource_manager,
                                 spec_metadata,
                                 promoted_context_request_ids,
                                 peft_cache_data_type,
                                 use_lora_graph,
                                 resolved_graph_shape=local_graph_shape)
        if (key is None or key.num_contexts
                or key.ragged_verify_bucket is not None
                or key not in self.graph_metadata):
            return None
        return key

    @staticmethod
    def _get_mrope_position_delta(request: Any) -> Optional[Any]:
        mrope_position_delta = getattr(request, "py_mrope_position_delta", None)
        if mrope_position_delta is not None:
            return mrope_position_delta

        multimodal_data = getattr(request, "py_multimodal_data", None)
        if not multimodal_data:
            return None

        mrope_config = multimodal_data.get("mrope_config")
        if mrope_config is None:
            return None
        return mrope_config.get("mrope_position_deltas")

    @staticmethod
    def _needs_mrope_delta_cache_update(request: Any) -> bool:
        if request.py_seq_slot is None or request.is_dummy:
            return False

        if getattr(request, "py_mrope_delta_cache_slot",
                   None) == request.py_seq_slot:
            return False

        return CUDAGraphRunner._get_mrope_position_delta(request) is not None

    def __del__(self):
        # GC timing is not rank-symmetric, so destructor cleanup must not make
        # graph-owned NCCL windows eligible for reuse.
        self.clear(release_nccl_window_owners=False)

    def maybe_get_cuda_graph(
        self,
        batch: ScheduledRequests,
        enable_spec_decode: bool,
        attn_metadata: Any,
        spec_metadata: Optional[SpecMetadata] = None,
        draft_tokens_cuda: Optional[torch.Tensor] = None,
        new_tensors_device: Optional[SampleStateTensors] = None,
        spec_resource_manager: Optional[BaseResourceManager] = None,
        promoted_context_request_ids: frozenset[int] = frozenset(),
        peft_cache_data_type: Optional[torch.dtype] = None,
        use_lora_graph: bool = False,
    ) -> Tuple[Optional[Any], Optional[Any], Optional[KeyType]]:
        """
        Determines if the current batch can be run with a CUDA graph.

        Returns a tuple containing:
        - The attn_metadata for the graph, if applicable.
        - The spec_metadata for the graph, if applicable.
        - The key for the graph, if applicable.

        ``promoted_context_request_ids`` is execution-view metadata. It does
        not change request state or type and is used only to build a graph key
        consistent with the final-context token that will be executed.
        """
        self._adp_replay_key = None
        # disable when doing statistic
        if ExpertStatistic.should_record():
            return None, None, None

        is_mixed_encoder_decoder = self._is_mixed_encoder_decoder_batch(batch)
        # A batch of an uncaptured sampling variant runs eagerly; under attention
        # DP the agreement below then takes every rank's step eager with it.
        can_run_cuda_graph = (
            self._can_run_cuda_graph_batch(batch) and
            (spec_metadata is None or self.config.sampling_variants is None or
             sampling_variant(spec_metadata) in self.config.sampling_variants))
        if can_run_cuda_graph and getattr(
                attn_metadata, "beam_shared_prefix_enabled", False) is True:
            # A beam longer than the library's captured tail runs this step eagerly.
            from ..attention.backends.fmha.beam_shared_prefix import \
                tail_exceeds_cuda_graph
            can_run_cuda_graph = not tail_exceeds_cuda_graph(
                batch.generation_requests)
        batch_size = batch.batch_size
        local_graph_shape = None
        if self.enabled and (can_run_cuda_graph or
                             (self.config.enable_attention_dp
                              and self.config.mapping.tp_size > 1)):
            local_graph_shape = (
                self._resolve_sample_type(batch, promoted_context_request_ids),
                self._graph_variants_for_batch(batch, new_tensors_device,
                                               promoted_context_request_ids),
            )
        key_tag = None
        local_key = None
        needs_adp_key_tag = (
            getattr(self.config, "agree_adp_capture_keys", False)
            or (spec_metadata is not None and getattr(
                spec_metadata, "samples_greedy_from_vocab_shards", False)))
        if (self.enabled and self.config.enable_attention_dp
                and self.config.mapping.tp_size > 1 and needs_adp_key_tag
                and not getattr(self, "_capture_allowed", False)):
            assert local_graph_shape is not None
            local_key = (self.get_graph_key(
                batch,
                new_tensors_device,
                spec_resource_manager,
                spec_metadata,
                promoted_context_request_ids,
                peft_cache_data_type,
                use_lora_graph,
                resolved_graph_shape=local_graph_shape) if can_run_cuda_graph
                         and batch.generation_requests else None)
            if (local_key is None
                    or (not self.graph_variants and self._resolve_captured_key(
                        local_key, is_mixed_encoder_decoder) is None)):
                can_run_cuda_graph = False
                local_key = None
            key_tag = (-1 if local_key is None else
                       self._adp_collective_key_tag(local_key))
        replay_key = None
        if (self._agreement_carries_replay_key and self.enabled
                and self.config.enable_attention_dp
                and self.config.mapping.tp_size > 1
                and self.config.skip_adp_count_gather):
            assert local_graph_shape is not None
            replay_key = self._captured_replay_key(
                batch, can_run_cuda_graph, is_mixed_encoder_decoder,
                new_tensors_device, spec_resource_manager, spec_metadata,
                promoted_context_request_ids, peft_cache_data_type,
                use_lora_graph, local_graph_shape)
        if key_tag is not None:
            shapes_agree, forced_sample_type, forced_variants = (
                self._agree_graph_shape(batch,
                                        can_run_cuda_graph,
                                        promoted_context_request_ids,
                                        new_tensors_device,
                                        replay_key,
                                        local_graph_shape,
                                        key_tag=key_tag))
        else:
            shapes_agree, forced_sample_type, forced_variants = (
                self._agree_graph_shape(batch, can_run_cuda_graph,
                                        promoted_context_request_ids,
                                        new_tensors_device, replay_key,
                                        local_graph_shape))
        if not shapes_agree:
            return None, None, None
        if self._adp_replay_key is not None:
            graph_metadata = self.graph_metadata[self._adp_replay_key]
            return (graph_metadata["attn_metadata"],
                    graph_metadata["spec_metadata"], self._adp_replay_key)

        if not self.enabled or not can_run_cuda_graph:
            return None, None, None
        if self.config.use_mrope and any(
                self._needs_mrope_delta_cache_update(request)
                for request in batch.generation_requests):
            # Some MRoPE paths have no per-request delta (for example,
            # Qwen3.5 configs normalized to text-only decoding). Requests that
            # do carry a delta must first populate the engine cache for their
            # current seq slot before graph replay.
            return None, None, None
        # Propagate the execution-view identity through graph lookup. Existing
        # callers pass the empty default and retain generation-only behavior.
        assert local_graph_shape is not None
        local_sample_type, local_variants = local_graph_shape
        agreed_graph_shape = (
            forced_sample_type
            if forced_sample_type is not None else local_sample_type,
            # an agreed value of a variant replaces the local one
            local_variants if forced_variants is None else tuple(
                local if forced is None else forced
                for forced, local in zip(forced_variants, local_variants)),
        )
        if local_key is not None and agreed_graph_shape == local_graph_shape:
            key = local_key
        else:
            key = self.get_graph_key(batch,
                                     new_tensors_device,
                                     spec_resource_manager,
                                     spec_metadata,
                                     promoted_context_request_ids,
                                     peft_cache_data_type,
                                     use_lora_graph,
                                     resolved_graph_shape=agreed_graph_shape)
        if key is None:
            return None, None, None
        if is_mixed_encoder_decoder:
            key = self._get_compatible_mixed_encoder_decoder_key(key)
        graph_metadata = self.graph_metadata.get(key)
        if graph_metadata is None and key.variants and not self._capture_allowed:
            key = self._get_compatible_variant_key(key)
            graph_metadata = self.graph_metadata.get(key)
        if graph_metadata is not None:
            return graph_metadata["attn_metadata"], graph_metadata[
                "spec_metadata"], key

        # Capturing a mixed graph on a live batch would execute its KV-cache
        # writes during graph warmup/capture and could resize shared attention
        # workspace after older graph pointers have been fixed. Only shapes
        # captured by the two-pass startup warmup may replay.
        if not self._capture_allowed:
            return None, None, None

        if batch_size not in self.supported_batch_sizes:
            return None, None, None

        num_sequences_in_batch = batch_size * self.max_beam_width
        graph_attn_metadata = attn_metadata.create_cuda_graph_metadata(
            num_sequences_in_batch,
            False,
            key.draft_len,
            self.cuda_graph_meta_buffers,
            forward_scratch_buffers=self.forward_scratch_buffers)
        for variant, value in zip(self.graph_variants, key.variants):
            # The decode captured in this graph behaves as the key's value of
            # the variant says, instead of deciding on each call.
            graph_attn_metadata.set_decode_graph_variant(variant.name, value)
        if is_mixed_encoder_decoder:
            generation_query_len = key.draft_len + 1
            graph_attn_metadata.seq_lens = torch.tensor(
                (key.context_query_len, ) * key.num_contexts +
                (generation_query_len, ) *
                (num_sequences_in_batch - key.num_contexts),
                dtype=torch.int,
            )
            graph_attn_metadata.num_contexts = key.num_contexts
        assert graph_attn_metadata.is_cuda_graph
        claim_attention_metadata(graph_attn_metadata)

        if enable_spec_decode:
            graph_spec_metadata = spec_metadata.create_cuda_graph_metadata(
                num_sequences_in_batch)
            graph_spec_metadata.draft_tokens = draft_tokens_cuda
        else:
            graph_spec_metadata = None
        return graph_attn_metadata, graph_spec_metadata, key

    def take_agreed_replay_key(self, attn_metadata: Any) -> Optional[KeyType]:
        """The uniform graph all attention-DP ranks agreed to replay this step,
        or None; returned once, and it fixes every rank's input counts."""
        key, self._adp_replay_key = self._adp_replay_key, None
        if key is not None and not getattr(attn_metadata, "is_cuda_graph",
                                           False):
            raise RuntimeError(
                f"Attention-DP ranks agreed to replay {key}, but this rank "
                "prepares an eager step")
        return key

    def graph_num_tokens(self, key: KeyType) -> int:
        """Token rows the graph of ``key`` runs."""
        return self._get_num_tokens_for_key(key)

    def needs_capture(self, key: KeyType):
        return self._capture_allowed and key not in self.graph_outputs

    @contextlib.contextmanager
    def allow_capture(self):
        """Context manager that enables CUDA graph capture.

        Capture is disabled by default.  On-the-fly captures outside this
        context are prevented because they can resize the shared
        cuda_graph_workspace tensor, invalidating addresses baked into
        previously captured graphs.
        """
        self._capture_allowed = True
        try:
            yield
        finally:
            self._capture_allowed = False

    def get_graph_pool(self):
        """Returns the CUDA memory pool used by this graph runner.

        Returns:
            The CUDA memory pool associated with captured graphs, or None if
            no graphs have been captured yet.
        """
        return self.memory_pool

    def _get_capture_stream(self) -> torch.cuda.Stream:
        """Use the same cached stream for eager warmup and graph capture."""
        if self._capture_stream is None:
            priority = (decode_stream_priority(self.config.max_num_tokens)
                        if self.config.prioritize_decode_graphs else 0)
            self._capture_stream = torch.cuda.Stream(priority=priority)
        return self._capture_stream

    def _priority_capture_stream(self) -> Optional[torch.cuda.Stream]:
        """Use a high-priority stream for eligible decode graphs, else PyTorch's capture stream."""
        if not self.config.prioritize_decode_graphs:
            return None
        priority = decode_stream_priority(self.config.max_num_tokens)
        if priority == 0:
            return None
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(priority=priority)
        return self._capture_stream

    def _get_num_tokens_for_key(self, key: KeyType) -> int:
        token_per_generation = key.draft_len + 1
        return (key.num_contexts * key.context_query_len +
                (key.batch_size * self.max_beam_width - key.num_contexts) *
                token_per_generation)

    @record_workflow_scope("trtllm::cuda_graph_capture",
                           metadata_factory=_decoder_capture_workflow_metadata)
    def capture(
        self,
        key: KeyType,
        forward_fn: Callable,
        initial_inputs: Dict[str, Any],
        enable_spec_decode: bool = False,
        postprocess_fn: Optional[Callable] = None,
        capture_scope: Callable[
            [], contextlib.AbstractContextManager] = contextlib.nullcontext,
        record_tensor_ptrs: bool = False,
        allow_steady: bool = False,
    ) -> Any:
        """Warm up and/or capture the forward pass for a graph key.

        ``capture_scope`` encloses the graph capture but not the warmup
        forwards before it. It is entered before the stream capture begins, so
        it may switch the MoE communication timeouts. ``record_tensor_ptrs``
        records the graph's metadata tensor addresses for moved_graph_tensors().
        """
        batch_size = key.batch_size
        # [CUDA graph spec decode padding]
        # We pad input IDs/position IDs to the maximum draft length (token per request).
        # We're forced to do this because we cannot reallocate inputs over many graph runs.
        num_tokens_for_capture = self._get_num_tokens_for_key(key)

        sliced_static_tensors = {
            "input_ids":
            self.shared_static_tensors["input_ids"][:num_tokens_for_capture],
            "position_ids":
            self.shared_static_tensors["position_ids"]
            [:, :num_tokens_for_capture],
        }
        if self.config.use_mrope:
            sliced_static_tensors["position_ids"] = self.shared_static_tensors[
                "position_ids"][:, :, :num_tokens_for_capture]
            if "mrope_delta_read_seq_slots" in initial_inputs:
                num_slots = batch_size * self.max_beam_width
                static_slots = self.shared_static_tensors[
                    "mrope_delta_read_seq_slots"][:num_slots]
                sliced_static_tensors[
                    "mrope_delta_read_seq_slots"] = static_slots
                mrope_slots = initial_inputs["mrope_delta_read_seq_slots"]
                if mrope_slots is not None:
                    actual_slots = mrope_slots.shape[0]
                    if actual_slots > num_slots:
                        raise ValueError(
                            f"capture() got {actual_slots} "
                            f"mrope_delta_read_seq_slots for key {key}, "
                            f"exceeding capture size {num_slots}.")
                    if mrope_slots.data_ptr() != static_slots.data_ptr():
                        static_slots[:actual_slots].copy_(mrope_slots,
                                                          non_blocking=True)
                    if actual_slots < num_slots:
                        static_slots[actual_slots:].fill_(
                            self.config.num_seq_slots)
                    self._mrope_dummy_rows = None
                else:
                    self._fill_mrope_dummy_slots(
                        self.
                        shared_static_tensors["mrope_delta_read_seq_slots"],
                        num_slots, self.config.num_seq_slots)

        # Populate static token inputs from initial_inputs so capture warmup
        # reads this batch instead of stale values from an earlier replay.
        input_ids = initial_inputs.get("input_ids")
        static_input_ids = sliced_static_tensors["input_ids"]
        if input_ids is not None:
            actual_tokens = input_ids.shape[0]
            if actual_tokens > num_tokens_for_capture:
                raise ValueError(
                    f"capture() got {actual_tokens} input_ids for key {key}, "
                    f"exceeding capture size {num_tokens_for_capture}.")
            if input_ids.data_ptr() != static_input_ids.data_ptr():
                static_input_ids[:actual_tokens].copy_(input_ids,
                                                       non_blocking=True)
            if actual_tokens < num_tokens_for_capture:
                static_input_ids[actual_tokens:].fill_(1)

        position_ids = initial_inputs.get("position_ids")
        static_position_ids = sliced_static_tensors["position_ids"]
        if position_ids is not None:
            if (position_ids.ndim != static_position_ids.ndim
                    or position_ids.shape[:-1] != static_position_ids.shape[:-1]
                    or position_ids.shape[-1] > num_tokens_for_capture):
                raise ValueError(
                    f"capture() got position_ids of shape "
                    f"{tuple(position_ids.shape)} for key {key}, expected "
                    f"leading dims {tuple(static_position_ids.shape[:-1])} and "
                    f"at most {num_tokens_for_capture} tokens.")
            actual_pos = position_ids.shape[-1]
            if position_ids.data_ptr() != static_position_ids.data_ptr():
                static_position_ids[..., :actual_pos].copy_(position_ids,
                                                            non_blocking=True)
            if actual_pos < num_tokens_for_capture:
                static_position_ids[..., actual_pos:].zero_()

        capture_inputs = initial_inputs.copy()
        capture_inputs.update(sliced_static_tensors)
        num_encoder_tokens = key.num_encoder_tokens
        if num_encoder_tokens:
            encoder_hidden_states = initial_inputs.get("encoder_hidden_states")
            if encoder_hidden_states is None:
                raise RuntimeError("Mixed encoder-decoder CUDA graph capture "
                                   "requires encoder hidden states.")
            static_encoder_hidden_states = (
                self._get_static_encoder_hidden_states(
                    encoder_hidden_states,
                    num_encoder_tokens,
                    allow_allocate=True,
                ))
            actual_num_encoder_tokens = encoder_hidden_states.shape[0]
            if actual_num_encoder_tokens > num_encoder_tokens:
                raise RuntimeError(
                    "Mixed encoder-decoder CUDA graph capture received "
                    f"{actual_num_encoder_tokens} encoder tokens for a "
                    f"{num_encoder_tokens}-token graph.")
            static_encoder_hidden_states[:actual_num_encoder_tokens].copy_(
                encoder_hidden_states)
            static_encoder_hidden_states[actual_num_encoder_tokens:].zero_()
            capture_inputs[
                "encoder_hidden_states"] = static_encoder_hidden_states
        attn_metadata = capture_inputs["attn_metadata"]
        draft_loop = (enable_spec_decode
                      and _draft_loop_advances_host_lens(self.spec_config))
        saved_kv_lens = _save_spec_decode_capture_state(
            attn_metadata, enable_spec_decode, save_host_lens=draft_loop)

        self.graph_metadata[key] = {
            "attn_metadata": attn_metadata,
            "spec_metadata": initial_inputs.get("spec_metadata", None),
        }

        output = None
        with with_multi_stream(True), piecewise_cuda_graph(False), (
                bound_capture_by_max_seq_len()
                if draft_loop else contextlib.nullcontext()):
            # We have to do a warmup run to initialize PyTorch's internal
            # states according to the docs:
            # https://pytorch.org/docs/stable/notes/cuda.html#cuda-graph-semantics
            # This also lets us initialize states in the attn_metadata and
            # resize the shared attention workspace before any graph is captured.
            # With skip_capture_warmup, the warmup-only pass has already run
            # this shape's forward and its state is kept, so capture starts
            # without one.
            def run_warmup():
                result = forward_fn(capture_inputs)
                if postprocess_fn is not None:
                    postprocess_fn(capture_inputs)
                _restore_spec_decode_capture_state(attn_metadata, saved_kv_lens)
                return result

            caller_stream = torch.cuda.current_stream()
            capture_stream = None
            warmup_scope: contextlib.AbstractContextManager = contextlib.nullcontext(
            )
            if os.environ.get("TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED",
                              "0") == "1":
                # Fused GEMM/all-reduce workspaces belong to their CUDA stream.
                # Reuse it across warmup-only and capture passes.
                capture_stream = self._get_capture_stream()
                capture_stream.wait_stream(caller_stream)
                warmup_scope = torch.cuda.stream(capture_stream)
            try:
                with warmup_scope:
                    for _ in range(_capture_warmup_steps(self)):
                        if self.is_warmup_only:
                            output = run_warmup()
                        else:
                            with discard_nccl_window_tensor_outputs(
                                    capture_inputs):
                                run_warmup()
            finally:
                if capture_stream is not None:
                    caller_stream.wait_stream(capture_stream)

            if self.is_warmup_only:
                return output

            keep_steady = (allow_steady and self.keep_steady_graphs
                           and key.draft_len > 0 and not key.num_contexts
                           and key.ragged_verify_bucket is None
                           and self.fusible_engram_hook is not None and hasattr(
                               attn_metadata, "_csa2_defer_decode_outputs")
                           and hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"))
            keep_graph = keep_steady or self._multistep_key_eligible(key)
            graph = torch.cuda.CUDAGraph(
                keep_graph=True) if keep_graph else torch.cuda.CUDAGraph()
            # Do not keep the eager result live from this runner across graph
            # setup/capture; release its reference before entering.
            output = None
            created_pool = self.memory_pool is None
            graph_pool = (torch.cuda.graph_pool_handle()
                          if created_pool else self.memory_pool)
            num_hostfuncs = len(HOSTFUNC_USER_DATA_HANDLES)
            qsa_resources: "PrimsTSGraphResources" = {}
            qsa_scope: contextlib.AbstractContextManager = contextlib.nullcontext(
            )
            if isinstance(self.sparse_config, QSASparseAttentionConfig):
                from ..attention.backends.sparse.qsa import prims_ts_core

                qsa_scope = prims_ts_core.capture_prims_ts_graph_resources(
                    qsa_resources)
            with capture_scope(), nccl_window_graph_capture(
                    graph,
                    graph_pool,
                    stream=capture_stream if capture_stream is not None else
                    self._priority_capture_stream()), qsa_scope:
                # A pre-replay hook reads the static inputs before the replay, so their copies must land before it.
                prologue_pack = (None if self._pre_replay_hooks else
                                 step_inputs.capture_prologue())
                if prologue_pack is not None:
                    self._step_input_prologue_keys[key] = prologue_pack
                prologue_copier = (None if self._pre_replay_hooks else
                                   device_copy.capture_prologue())
                if prologue_copier is not None:
                    self._prologue_copiers[key] = prologue_copier
                output = forward_fn(capture_inputs)

            try:
                if keep_graph:
                    graph.instantiate()
                if len(HOSTFUNC_USER_DATA_HANDLES) > num_hostfuncs:
                    self._hostfunc_graph_keys.add(key)
                if record_tensor_ptrs or _STRICT_BUFFER_CHECK:
                    self._record_graph_tensor_ptrs(key)
                _restore_spec_decode_capture_state(attn_metadata, saved_kv_lens)
                graph_output = make_weak_ref(output)
                adopted_pool = graph.pool()
            except BaseException:
                graph.reset()
                self._hostfunc_graph_keys.discard(key)
                self._step_input_prologue_keys.pop(key, None)
                self._prologue_copiers.pop(key, None)
                if created_pool and not self.graphs:
                    abandon_nccl_window_graph_owner(graph_pool)
                raise

        self.graphs[key] = graph
        if keep_steady and key not in self._hostfunc_graph_keys:
            self.steady_graphs.captures[id(attn_metadata)] = graph
        if qsa_resources:
            self.graph_metadata[key]["qsa_prims_ts_resources"] = qsa_resources
        self.graph_outputs[key] = graph_output
        self.memory_pool = adopted_pool
        return graph_output

    @staticmethod
    def _copy_static_input(site: CopySite, dst: torch.Tensor,
                           src: torch.Tensor) -> None:
        """Copy a step input into a graph's static input: through ``site`` when the model
        declares a copy plan (an active copier), else through the step-input pack."""
        if device_copy.current() is not None:
            device_copy.copy(site, dst, src)
        else:
            step_inputs.copy_(dst, src)

    def on_engine_memory_change(self) -> None:
        """Forget cached buffer contents when the backing memory can change at the same address."""
        self._mrope_dummy_rows = None

    def _fill_mrope_dummy_slots(self, buf: torch.Tensor, num_slots: int,
                                dummy_slot: int) -> None:
        """Fill the first ``num_slots`` MRoPE delta read slots with the dummy seq slot, unless
        they already hold it: a generation-only decode step without multimodal requests
        omits the slots on every replay, and the fill is then a launch a step that rewrites
        the same values. Every other write of the buffer is replay()'s copy, which forgets
        what it held; a capture never writes it."""
        known = self._mrope_dummy_rows
        if (known is not None and known[0] == buf.data_ptr()
                and known[1] == dummy_slot and known[2] >= num_slots
                and not torch.cuda.is_current_stream_capturing()):
            return
        buf[:num_slots].fill_(dummy_slot)
        if torch.cuda.is_current_stream_capturing():
            return
        rows = num_slots
        if (known is not None and known[0] == buf.data_ptr()
                and known[1] == dummy_slot):
            rows = max(rows, known[2])
        self._mrope_dummy_rows = (buf.data_ptr(), dummy_slot, rows)

    @record_workflow_scope("trtllm::cuda_graph_replay",
                           metadata_factory=_decoder_replay_workflow_metadata)
    def replay(
        self,
        key: KeyType,
        current_inputs: Dict[str, Any],
        *,
        position_id_offsets: Optional[torch.Tensor] = None,
        static_inputs_staged: int = 0,
        pre_replay_staged: bool | SteadyStage = False,
    ) -> Optional[torch.Tensor]:
        """Replay a graph, applying optional per-generation-token offsets to hooks.

        ``position_id_offsets`` is a one-dimensional device tensor containing the
        position corrections applied inside the captured speculative preprocessing.
        ``static_inputs_staged``: the number of tokens whose static input ids and
        positions the input preparation already wrote (see PreparedInputs); the
        replay copies them only when it runs another token count.
        ``pre_replay_staged``: with those staged tokens and the offsets, the
        preparation also wrote the sole Engram hook's positions and refreshed its hashes.
        """
        stored_meta = self.graph_metadata[key]
        assert current_inputs["attn_metadata"] is stored_meta["attn_metadata"]
        if stored_meta["spec_metadata"] is not None:
            assert current_inputs.get(
                "spec_metadata") is stored_meta["spec_metadata"]
        self._check_strict_buffer_stability(stored_meta)
        self._check_graph_variant_metadata(key, stored_meta)

        static_tensors = self.shared_static_tensors

        input_ids = current_inputs["input_ids"]
        seqlen = input_ids.shape[0]
        expected_num_tokens = self._get_num_tokens_for_key(key)
        if seqlen != expected_num_tokens:
            raise ValueError(
                f"replay() got {seqlen} tokens for key {key}, but the graph "
                f"was captured for {expected_num_tokens} tokens. A shorter "
                "input_ids leaves the tail of the static input buffer stale.")
        # With the decoder runner's buffers as the static inputs (static_input_ids)
        # the source is the static view itself, and there is nothing to copy; a
        # prestaged step has already written them.
        prestaged = static_inputs_staged == seqlen
        static_input_ids = static_tensors["input_ids"][:seqlen]
        copy_input_ids = (not prestaged and input_ids.data_ptr()
                          != static_input_ids.data_ptr())
        hooks_done = (prestaged and pre_replay_staged
                      and position_id_offsets is not None
                      and self.fusible_engram_hook is not None)

        stage = pre_replay_staged if isinstance(pre_replay_staged,
                                                SteadyStage) else None
        if stage is not None and (
                not hooks_done or self.steady_graphs.captures.get(
                    id(stored_meta["attn_metadata"])) is not self.graphs[key]):
            stage.eager()
            stage = None
        position_ids = current_inputs["position_ids"]
        # Hooks get their own corrected positions: the captured preprocessing
        # corrects the static ones itself.
        hook_positions = None
        if self._pre_replay_hooks and position_id_offsets is not None:
            assert current_inputs["attn_metadata"].num_ctx_tokens == 0, (
                "Pre-replay position offsets require a generation-only batch")
            if self._pre_replay_position_ids is None:
                self._pre_replay_position_ids = torch.empty_like(
                    static_tensors["position_ids"])
            hook_positions = self._pre_replay_position_ids[..., :seqlen]
        # One launch copies the ids and positions and writes the hooks' positions,
        # unless an open step-input pack or copy-plan pack still defers copies into
        # their sources.
        staged = (self.config.stage_decode_inputs and copy_input_ids
                  and not self.config.use_mrope and not step_inputs.is_open()
                  and not device_copy.is_open()
                  and tuple(position_ids.shape) == (1, seqlen)
                  and stage_replay_inputs(
                      static_input_ids, input_ids,
                      static_tensors["position_ids"][:, :seqlen], position_ids,
                      hook_positions, None if hook_positions is None else
                      position_id_offsets[:seqlen]))
        if copy_input_ids and not staged:
            self._copy_static_input(CopySite.GRAPH_INPUT_IDS, static_input_ids,
                                    input_ids)

        if self.config.use_mrope:
            expected_position_ids_shape = (3, 1, seqlen)
            if tuple(position_ids.shape) != expected_position_ids_shape:
                raise ValueError(
                    f"replay() got position_ids of shape {tuple(position_ids.shape)} "
                    f"for key {key}, but expected {expected_position_ids_shape}. "
                    "torch.Tensor.copy_() silently broadcasts mismatched shapes, "
                    "which would corrupt the static input buffer.")
            if not prestaged:
                static_tensors["position_ids"][:, :, :seqlen].copy_(
                    position_ids)
            mrope_delta_read_seq_slots = current_inputs.get(
                'mrope_delta_read_seq_slots')
            num_slots = key.batch_size * self.max_beam_width
            if mrope_delta_read_seq_slots is not None:
                if mrope_delta_read_seq_slots.shape[0] != num_slots:
                    raise ValueError(
                        f"replay() got {mrope_delta_read_seq_slots.shape[0]} "
                        f"mrope_delta_read_seq_slots for key {key}, but the graph "
                        f"was captured for {num_slots} "
                        "mrope_delta_read_seq_slots.")
                static_tensors[
                    'mrope_delta_read_seq_slots'][:mrope_delta_read_seq_slots.
                                                  shape[0]].copy_(
                                                      mrope_delta_read_seq_slots,
                                                      non_blocking=True)
                self._mrope_dummy_rows = None
            else:
                # Omission means every slot reads the dummy seq slot's
                # permanently-zero delta (DecoderInputPreparer's mrope_dummy_seq_slot
                # fast path). Fill explicitly instead of leaving stale values.
                logger.debug(
                    "replay() got no mrope_delta_read_seq_slots for a "
                    "use_mrope graph; filling the static buffer with the "
                    "dummy seq slot instead of copying real values.")
                self._fill_mrope_dummy_slots(
                    static_tensors['mrope_delta_read_seq_slots'], num_slots,
                    self.config.num_seq_slots)
        else:
            expected_position_ids_shape = (1, seqlen)
            if tuple(position_ids.shape) != expected_position_ids_shape:
                raise ValueError(
                    f"replay() got position_ids of shape {tuple(position_ids.shape)} "
                    f"for key {key}, but expected {expected_position_ids_shape}. "
                    "torch.Tensor.copy_() silently broadcasts mismatched shapes, "
                    "which would corrupt the static input buffer.")
            static_position_ids = static_tensors["position_ids"][:, :seqlen]
            if (not prestaged and not staged and position_ids.data_ptr()
                    != static_position_ids.data_ptr()):
                self._copy_static_input(CopySite.GRAPH_POSITION_IDS,
                                        static_position_ids, position_ids)

        num_encoder_tokens = key.num_encoder_tokens
        if num_encoder_tokens:
            encoder_hidden_states = current_inputs.get("encoder_hidden_states")
            if encoder_hidden_states is None:
                raise RuntimeError("Mixed encoder-decoder CUDA graph replay "
                                   "requires encoder hidden states.")
            actual_num_encoder_tokens = encoder_hidden_states.shape[0]
            if actual_num_encoder_tokens > num_encoder_tokens:
                raise RuntimeError(
                    "Mixed encoder-decoder CUDA graph replay received "
                    f"{actual_num_encoder_tokens} encoder tokens for a "
                    f"{num_encoder_tokens}-token graph.")
            static_encoder_hidden_states = (
                self._get_static_encoder_hidden_states(
                    encoder_hidden_states,
                    num_encoder_tokens,
                    allow_allocate=False,
                ))
            static_encoder_hidden_states[:actual_num_encoder_tokens].copy_(
                encoder_hidden_states)
            static_encoder_hidden_states[actual_num_encoder_tokens:].zero_()

        # Issue the step's packed input copies (no-op without an open pack) before
        # anything below reads the static inputs on the device; a graph captured
        # with the pack's prologue issues them itself at the start of the replay.
        prologue_pack = self._step_input_prologue_keys.get(key)
        captured_pack_active = (prologue_pack is not None
                                and step_inputs.is_active(prologue_pack))
        step_inputs.flush(in_graph=captured_pack_active)
        if prologue_pack is not None and not captured_pack_active:
            # Replayed outside the pack's context: nothing filled its window.
            prologue_pack.quiesce_graph_window()
        # The same for the copy plan's merged copies (a model that declares a plan).
        prologue_copier = self._prologue_copiers.get(key)
        captured_copier_active = (prologue_copier is not None
                                  and device_copy.is_active(prologue_copier))
        device_copy.flush(in_graph=captured_copier_active)
        if prologue_copier is not None and not captured_copier_active:
            prologue_copier.quiesce_graph_window()
        if self._pre_replay_hooks and not hooks_done:
            hook_tensors = static_tensors
            if hook_positions is not None:
                if not staged:
                    torch.add(static_tensors["position_ids"][..., :seqlen],
                              position_id_offsets[:seqlen],
                              out=hook_positions)
                hook_tensors = dict(static_tensors, position_ids=hook_positions)
            for hook in self._pre_replay_hooks:
                hook(key, seqlen, hook_tensors, current_inputs)

        try:
            if stage is None:
                self.graphs[key].replay()
            else:
                self.steady_graphs.replay(self.graphs[key], stage)
        finally:
            if prologue_pack is not None:
                prologue_pack.on_graph_replay()
        if prologue_copier is not None:
            prologue_copier.on_graph_replay()
        if key in self._hostfunc_graph_keys:
            record_hostfunc_graph_replay()
        output_ref = self.graph_outputs[key]
        if self.multistep_enabled:
            self.last_multistep_replay_key = key if self._multistep_key_eligible(
                key) else None

        return output_ref

    def _multistep_key_eligible(self, key: KeyType) -> bool:
        return (self.multistep_enabled and key.batch_size == 1
                and key.draft_len > 0 and key.num_contexts == 0
                and key.is_all_greedy_sample and not key.temperature_only
                and key.ragged_verify_bucket is None and not key.use_lora_graph)

    def prepare_multistep_chain(
            self, inputs: "DecodeGraphInputs", outputs: "DecodeGraphOutputs",
            tensors: tuple[torch.Tensor, ...],
            followups: int) -> "MultistepDecodeGraph | None":
        """Prepare a bounded chain for the last replay without launching additional work."""
        from .multistep_decode_graph import MultistepDecodeGraph

        key = self.last_multistep_replay_key
        if (key is None or key not in self.graphs or self._pre_replay_hooks
                or key in self._hostfunc_graph_keys
                or key in self._step_input_prologue_keys
                or key in self._prologue_copiers):
            logger.info_once(
                "Multi-step graph requires a child without host callbacks or input copies",
                key="multistep_requires_self_contained_child")
            return None
        signature = (key, followups, *(tensor.data_ptr() for tensor in tensors))
        if signature != self._multistep_chain_signature:
            failure = self._multistep_capture_failure
            attempts = failure[
                1] if failure is not None and failure[0] == signature else 0
            if attempts >= 2:
                return None
            self._close_multistep_chain()
            try:
                self._multistep_chain = MultistepDecodeGraph(
                    self.graphs[key], inputs, outputs, followups)
                # Instantiation can fail and leave a parent that still needs cleanup.
                self._multistep_chain_key = key
                self._multistep_chain.instantiate()
            except Exception:
                self._multistep_capture_failure = (signature, attempts + 1)
                raise
            self._multistep_chain_signature = signature
            self._multistep_capture_failure = None
        return self._multistep_chain

    def _close_multistep_chain(self) -> None:
        # A partial close can destroy the executable but leave the parent.
        self._multistep_chain_signature = None
        if self._multistep_chain is not None:
            self._multistep_chain.close()
            self._multistep_chain = None
            self._multistep_chain_key = None

    def _max_padded_batch_size(self) -> int:
        """Largest padded batch size ``_get_padded_batch`` may choose.

        ``max_supported_batch_size`` bounds the captured graphs; the decoder runner's
        own ``batch_size`` bounds concurrent requests, and the padded size is
        exactly ``padding_size + batch.batch_size``, so both apply to the
        padded size itself.
        """
        return min(self.max_supported_batch_size, self.config.batch_size)

    @staticmethod
    def _snapshot_graph_tensor_ptrs(obj: Any) -> Dict[str, int]:
        """Record the data_ptr() of every CUDA tensor attribute on obj.

        These are the addresses the captured graph's kernels may have baked
        in; any of them changing before a later replay means the graph would
        read stale (or freed) memory. obj.graph_temporary_attrs are skipped,
        and an object without a __dict__ records nothing.
        """
        graph_temporary_attrs = getattr(obj, "graph_temporary_attrs", ())
        return {
            name: value.data_ptr()
            for name, value in getattr(obj, "__dict__", {}).items()
            if isinstance(value, torch.Tensor) and value.is_cuda
            and name not in graph_temporary_attrs
        }

    @staticmethod
    def _moved_graph_tensors(
            obj: Any,
            expected_ptrs: Dict[str, int]) -> Iterator[Tuple[str, Any, int]]:
        """Yield (name, live value, captured data_ptr) for each tensor captured by
        _snapshot_graph_tensor_ptrs that is no longer at its captured address.

        Attributes in obj.draft_replay_swapped_attrs are deliberately rebound
        to draft KV cache buffers for the duration of a draft replay, so their
        live value is not the captured one. The target value saved before the
        swap is checked in its place.
        """
        swapped_attrs = getattr(obj, "draft_replay_swapped_attrs", {})
        for name, expected_ptr in expected_ptrs.items():
            value = (swapped_attrs[name] if name in swapped_attrs else getattr(
                obj, name, None))
            if (not isinstance(value, torch.Tensor)
                    or value.data_ptr() != expected_ptr):
                yield name, value, expected_ptr

    @staticmethod
    def _assert_graph_tensor_ptrs_stable(obj: Any,
                                         expected_ptrs: Dict[str, int]) -> None:
        """Raise if any tensor captured by _snapshot_graph_tensor_ptrs has moved."""
        for name, value, expected_ptr in CUDAGraphRunner._moved_graph_tensors(
                obj, expected_ptrs):
            if not isinstance(value, torch.Tensor):
                raise RuntimeError(
                    f"CUDA graph metadata attribute `{type(obj).__name__}."
                    f"{name}` was a tensor at capture time but is now "
                    f"{type(value).__name__}. Graph-visible buffers must be "
                    "updated in place, not rebound.")
            raise RuntimeError(
                f"CUDA graph metadata tensor `{type(obj).__name__}."
                f"{name}` was reallocated between capture and replay "
                f"(data_ptr 0x{expected_ptr:x} -> 0x{value.data_ptr():x}). "
                "Graph-visible buffers must be updated in place; "
                "rebinding invalidates addresses baked into the captured "
                "CUDA graph.")

    def moved_graph_tensors(self) -> List[str]:
        """Name each graph-visible metadata tensor that moved since its graph was captured."""
        moved = []
        for key, stored_meta in self.graph_metadata.items():
            for owner in ("attn_metadata", "spec_metadata"):
                expected_ptrs = stored_meta.get(f"{owner}_ptrs")
                if expected_ptrs is None:
                    continue
                obj = stored_meta[owner]
                moved.extend(f"{type(obj).__name__}.{name} (graph batch size "
                             f"{key.batch_size}, draft length {key.draft_len})"
                             for name, _, _ in self._moved_graph_tensors(
                                 obj, expected_ptrs))
        return moved

    def _record_graph_tensor_ptrs(self, key: KeyType) -> None:
        """Snapshot the graph-visible tensor addresses the graph for key baked in."""
        stored_meta = self.graph_metadata[key]
        stored_meta["attn_metadata_ptrs"] = self._snapshot_graph_tensor_ptrs(
            stored_meta["attn_metadata"])
        if stored_meta["spec_metadata"] is not None:
            stored_meta[
                "spec_metadata_ptrs"] = self._snapshot_graph_tensor_ptrs(
                    stored_meta["spec_metadata"])

    def _check_strict_buffer_stability(self, stored_meta: Dict[str,
                                                               Any]) -> None:
        """Assert graph-visible tensors are unchanged since capture, if strict checking is enabled."""
        if not _STRICT_BUFFER_CHECK:
            return
        if "attn_metadata_ptrs" in stored_meta:
            self._assert_graph_tensor_ptrs_stable(
                stored_meta["attn_metadata"], stored_meta["attn_metadata_ptrs"])
        if "spec_metadata_ptrs" in stored_meta:
            self._assert_graph_tensor_ptrs_stable(
                stored_meta["spec_metadata"], stored_meta["spec_metadata_ptrs"])

    def _check_graph_variant_metadata(self, key: KeyType,
                                      stored_meta: Dict[str, Any]) -> None:
        """Assert the stored attention metadata carries the key's graph variants, if strict checking is enabled."""
        if not _STRICT_BUFFER_CHECK:
            return
        for variant, value in zip(self.graph_variants, key.variants):
            # None: the backend's decode does not depend on the variant.
            stored = stored_meta["attn_metadata"].decode_graph_variant(
                variant.name)
            assert stored in (None, value), (
                f"CUDA graph {key} replays attention metadata of "
                f"{variant.name} {stored}")

    def will_pad_to(self, padded_bs: int, num_requests: int) -> bool:
        """Whether a batch of ``num_requests`` can actually reach ``padded_bs``.

        Mirrors the SIZE guards in :meth:`_get_padded_batch` only; the
        resource-dependent bails (dummy KV capacity, encoder-decoder state)
        are deliberately not predicted. The ragged fit sizes its bucket grid
        from the padded row count, so a wrong yes strands the fitted total in
        no captured bucket.
        """
        if padded_bs <= 0 or num_requests <= 0:
            return False
        if padded_bs not in self.supported_batch_sizes:
            return False
        if padded_bs == num_requests:
            return True  # already at a captured size, nothing to add
        # _get_padded_batch bails when padding_size + batch_size exceeds the
        # configured batch size; that sum is just padded_bs.
        return padded_bs <= self.config.batch_size

    def set_adp_graph_batch_hint(self, hint: List[Tuple[bool, int,
                                                        int]]) -> None:
        """Stash the per-rank ``(can_run_cuda_graph, batch_size, tier)`` rows.

        Overwrites any previous hint. Must be called identically on every
        attention-DP rank (see ``_adp_graph_batch_hint``).
        """
        self._adp_graph_batch_hint = hint

    def clear_adp_graph_batch_hint(self) -> None:
        """Drop an unconsumed hint (no-op when none is set)."""
        self._adp_graph_batch_hint = None

    def _get_padded_batch(self,
                          batch: ScheduledRequests,
                          resource_manager: ResourceManager,
                          runtime_draft_len: int,
                          sampling_mode: Optional[int] = None) -> int:
        """Pads ``batch.generation_requests`` up to a captured graph size.

        Returns the number of appended dummy rows; the caller strips exactly
        that many entries off the *end* of the list afterwards.

        Dummy rows are deliberately tail-only.  Inserting a dummy at the front
        would mis-associate every real request with another request's output,
        because three separate consumers hard-code "the generation rows start
        at index 0":
          * ``DecoderInputPreparer.prepare_inputs`` skips the input_ids of
            CUDA-graph dummies and blits the overlap scheduler's tokens at
            ``input_ids_cuda[num_tokens:...]``, which only lines up with the
            per-row position_ids while every dummy sits after every real row;
          * ``TorchSampler`` reads generation logits as ``raw_logits_cuda[:
            len(generation_requests)]`` (and via request offsets that start at
            zero), against the batch with the padding already stripped;
          * ``DecoderRunner._execute_logit_post_processors`` walks the padded
            batch with a row offset starting at zero.
        Offsetting all three is a change to the output association, not to
        padding, so it does not belong here.
        """
        can_run_cuda_graph = self._can_run_cuda_graph_batch(batch)
        batch_size = batch.batch_size
        self._sampling_modes = None
        new_batch_size = self._get_padding_batch_size(batch, can_run_cuda_graph,
                                                      sampling_mode)

        if (not self.enabled or not self.padding_enabled
                or not can_run_cuda_graph
                or new_batch_size > self.max_supported_batch_size):
            return 0

        # Pad the batch size up to the nearest existing graph for the runtime
        # draft length. With dynamic draft length (one-model path) the runtime
        # draft length is the source of truth for which graphs are eligible;
        # otherwise this reduces to plain batch-size rounding.
        padded_batch_size = self._round_up_batch_size_with_draft_len(
            new_batch_size, runtime_draft_len)
        self._validate_padding_batch_size(batch, padded_batch_size)

        if batch_size == padded_batch_size:
            return 0

        padding_size = padded_batch_size - batch_size
        if padding_size <= 0:
            return 0
        if padding_size + batch.batch_size > self.config.batch_size:
            return 0

        # No padding if it would create too many concurrent requests.
        # This is not strictly required, but we should probably
        # respect the requirement just in case that changes in the future.
        # Use per-draft-len dummy requests for dynamic draft length support.
        padding_dummy_request = self._get_or_create_padding_dummy(
            resource_manager, runtime_draft_len)
        if padding_dummy_request is None:
            logger.warning_once(
                "Failed to allocate the CUDA graph padding dummy request "
                f"(draft_len={runtime_draft_len}) from a saturated KV cache; "
                "falling back to eager mode for padded batches.",
                key=f"cuda_graph_padding_dummy_fallback_{runtime_draft_len}")
            return 0

        return self._append_padding_requests(batch, resource_manager,
                                             runtime_draft_len,
                                             padding_dummy_request,
                                             padding_size)

    def _get_padding_batch_size(self,
                                batch: ScheduledRequests,
                                can_run_cuda_graph: bool,
                                sampling_mode: Optional[int] = None) -> int:
        new_batch_size = batch.batch_size
        if (self.enabled and self.config.enable_attention_dp
                and self.config.mapping.tp_size > 1):
            # Stash contract (enable_packed_sync): use the executor's hint if
            # present, otherwise perform the gather. The hint is popped so it
            # can never be reused by a later forward.
            graph_batch_info = self._adp_graph_batch_hint
            self._adp_graph_batch_hint = None
            if graph_batch_info is None:
                graph_batch_info = self._gather_adp_graph_batch_info(
                    batch, can_run_cuda_graph, SampleType.FULL, sampling_mode)
            if all(rank_info[0] for rank_info in graph_batch_info):
                new_batch_size = max(rank_info[1]
                                     for rank_info in graph_batch_info)
        return new_batch_size

    def _validate_padding_batch_size(self, batch: ScheduledRequests,
                                     padded_batch_size: int) -> None:
        """Validate a specialized runner's pre-agreed padding shape."""

    def _append_padding_requests(self, batch: ScheduledRequests,
                                 resource_manager: ResourceManager,
                                 runtime_draft_len: int,
                                 padding_dummy_request: LlmRequest,
                                 padding_size: int) -> int:
        batch.generation_requests.extend([padding_dummy_request] * padding_size)
        return padding_size

    def _padding_dummy_cache(self, variant: int) -> Dict[int, LlmRequest]:
        if variant != 0:
            raise ValueError(
                f"unsupported CUDA padding dummy variant {variant}")
        return self.padding_dummy_requests

    def _padding_dummy_caches(self) -> Tuple[Dict[int, LlmRequest], ...]:
        return (self.padding_dummy_requests, )

    def reset_padding_dummies(self) -> None:
        """Drop cached request objects when their resource manager changes."""
        self.padding_dummy_requests = {}

    def _on_padding_dummy_release(self) -> None:
        """Invalidate specialized padding agreements after resource release."""

    def _get_or_create_padding_dummy(self,
                                     resource_manager: ResourceManager,
                                     runtime_draft_len: int,
                                     *,
                                     variant: int = 0) -> Optional[LlmRequest]:
        """Returns the padding dummy request for the given draft length,
        allocating it from the KV cache manager on first use.

        Returns None when the KV cache manager cannot allocate the dummy
        (e.g. saturated cache); the batch cannot be padded until a retry
        succeeds.
        """
        cache = self._padding_dummy_cache(variant)
        if runtime_draft_len in cache:
            return cache[runtime_draft_len]

        kv_cache_manager = resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER)

        runtime_tokens_per_gen_step = (
            self.spec_config.get_runtime_tokens_per_gen_step(runtime_draft_len)
            if self.spec_config is not None else 1 + runtime_draft_len)
        runtime_draft_token_buffer_width = runtime_tokens_per_gen_step - 1

        dummy_encoder_output_len = None
        if self.is_encoder_decoder:
            cross_kv_cache_manager = resource_manager.get_resource_manager(
                ResourceManagerType.CROSS_KV_CACHE_MANAGER)
            if cross_kv_cache_manager is None:
                return None
            dummy_encoder_output_len = self._get_padding_dummy_encoder_output_len(
                cross_kv_cache_manager)

        # Get draft KV cache manager only for one-model speculative decoding.
        draft_kv_cache_manager = get_draft_request_manager(
            self.spec_config, resource_manager)

        max_draft_len = _padding_dummy_draft_token_capacity(
            self.spec_config, runtime_draft_token_buffer_width)
        dummy_request_id = cuda_graph_dummy_request_id(
            runtime_draft_len, variant=variant, max_draft_len=max_draft_len)
        dummy_request = kv_cache_manager.add_dummy_requests(
            [dummy_request_id],
            token_nums=[ENC_DEC_CUDA_GRAPH_DUMMY_TOKEN_NUM]
            if self.is_encoder_decoder else None,
            is_gen=True,
            max_num_draft_tokens=runtime_draft_token_buffer_width,
            use_mrope=self.config.use_mrope,
            max_beam_width=self.config.max_beam_width,
            encoder_output_lens=[dummy_encoder_output_len]
            if dummy_encoder_output_len is not None else None,
            draft_kv_cache_manager=draft_kv_cache_manager)

        if dummy_request is None:
            return None
        dummy_request = dummy_request[0]
        dummy_request.is_cuda_graph_dummy = True
        registered_managers: List[BaseResourceManager] = [kv_cache_manager]
        if (draft_kv_cache_manager is not None
                and draft_kv_cache_manager is not kv_cache_manager):
            registered_managers.append(draft_kv_cache_manager)

        def rollback() -> None:
            for manager in reversed(registered_managers):
                manager.free_resources(dummy_request)

        try:
            if self.is_encoder_decoder:
                cross_kv_cache_manager = resource_manager.get_resource_manager(
                    ResourceManagerType.CROSS_KV_CACHE_MANAGER)
                if (cross_kv_cache_manager is None
                        or not self._add_cross_dummy_request(
                            dummy_request, resource_manager,
                            dummy_encoder_output_len, draft_kv_cache_manager)):
                    rollback()
                    return None
                if not any(cross_kv_cache_manager is manager
                           for manager in registered_managers):
                    registered_managers.append(cross_kv_cache_manager)

            spec_res_mgr = resource_manager.get_resource_manager(
                ResourceManagerType.SPEC_RESOURCE_MANAGER)
            if spec_res_mgr:
                spec_res_mgr.add_dummy_requests([dummy_request_id])
                if not any(spec_res_mgr is manager
                           for manager in registered_managers):
                    registered_managers.append(spec_res_mgr)
        except NoFreeSlotsError:
            rollback()
            return None
        except Exception:
            rollback()
            raise
        cache[runtime_draft_len] = dummy_request
        return dummy_request

    def _padding_dummy_managers(
            self,
            resource_manager: ResourceManager) -> List[BaseResourceManager]:
        """The managers ``_get_or_create_padding_dummy`` registers a dummy with.

        Kept next to the creation path so the two stay in step.  Duplicates are
        dropped by identity: freeing the same manager twice for one request is
        not safe in general.
        """
        candidates = [
            resource_manager.get_resource_manager(
                ResourceManagerType.KV_CACHE_MANAGER),
            get_draft_request_manager(self.spec_config, resource_manager),
            resource_manager.get_resource_manager(
                ResourceManagerType.SPEC_RESOURCE_MANAGER),
        ]
        if self.is_encoder_decoder:
            candidates.append(
                resource_manager.get_resource_manager(
                    ResourceManagerType.CROSS_KV_CACHE_MANAGER))

        managers: List[BaseResourceManager] = []
        for manager in candidates:
            if manager is not None and not any(manager is seen
                                               for seen in managers):
                managers.append(manager)
        return managers

    def retiring_padding_ids(self, resource_manager: ResourceManager,
                             manager: BaseResourceManager) -> set[int]:
        """Request IDs release_padding_dummies will free from this manager."""
        ids = {
            req.py_request_id
            for cache in self._padding_dummy_caches()
            for req in cache.values()
        }
        if ids and any(
                owner is manager
                for owner in self._padding_dummy_managers(resource_manager)):
            return ids
        return set()

    def release_padding_dummy(self, resource_manager: ResourceManager,
                              runtime_draft_len: int) -> bool:
        """Releases the padding dummy for ``runtime_draft_len`` from every
        manager that allocated part of it, and drops it from the runner so a
        later padded step re-creates it.

        Each dummy request ID is spread across up to four managers --
        the main KV cache manager, the one-model draft KV cache manager, the
        speculative resource manager slot and the encoder-decoder cross-KV
        cache manager. Releasing only the main one leaves the others holding
        the ID; re-creation deterministically reuses the same variant ID.

        Returns True if a dummy was held for that draft length.
        """
        dummy_requests = [
            cache.pop(runtime_draft_len, None)
            for cache in self._padding_dummy_caches()
        ]
        dummy_requests = [
            request for request in dummy_requests if request is not None
        ]
        if not dummy_requests:
            return False
        self._on_padding_dummy_release()
        for dummy_request in dummy_requests:
            for manager in self._padding_dummy_managers(resource_manager):
                manager.free_resources(dummy_request)
        return True

    def _can_pad_any_batch(self, runtime_draft_len: int) -> bool:
        """Returns True when _get_padded_batch can pad at least one feasible
        batch size for the given draft length (mirrors its rounding and
        capacity guards). For example, with graph batch sizes [1, 2, 4] and
        max batch size 1, every batch already matches a graph size and no
        padding dummy is ever needed.
        """
        max_unpadded_batch_size = self._max_padded_batch_size()
        for batch_size in range(1, max_unpadded_batch_size + 1):
            padded = self._round_up_batch_size_with_draft_len(
                batch_size, runtime_draft_len)
            if batch_size < padded <= self.config.batch_size:
                return True
        return False

    def release_padding_dummies(
            self,
            resource_manager: ResourceManager) -> tuple[tuple[int, int], ...]:
        """Release internal requests without destroying captured graphs.

        Args:
            resource_manager: Owners of the drained requests. The caller must
                retire GPU readers before releasing their resources.

        Returns:
            Draft-length and variant pairs to recreate before execution resumes.
        """
        variants = tuple(
            (draft_len, variant)
            for variant, cache in enumerate(self._padding_dummy_caches())
            for draft_len in sorted(cache))
        for draft_len in sorted({draft_len for draft_len, _ in variants}):
            self.release_padding_dummy(resource_manager, draft_len)
        return variants

    def restore_padding_dummies(self, resource_manager: ResourceManager,
                                variants: tuple[tuple[int, int], ...]) -> None:
        """Recreate prior padding requests through normal model initialization.

        Args:
            resource_manager: Owners with usable native and tagged backing.
            variants: Draft-length and variant pairs returned by release.

        Raises:
            RuntimeError: A prior padding request could not be reallocated.
                The caller must keep inference admission closed.
        """
        for draft_len, variant in variants:
            if self._get_or_create_padding_dummy(resource_manager,
                                                 draft_len,
                                                 variant=variant) is None:
                raise RuntimeError(
                    "Could not restore CUDA graph padding request "
                    f"(draft_len={draft_len}, variant={variant})")

    def preallocate_padding_dummies(self,
                                    resource_manager: ResourceManager) -> None:
        """Eagerly allocates the padding dummies while the KV cache still has
        free blocks (called during DecoderWarmup, after graph
        capture).

        _get_padded_batch otherwise allocates the dummies lazily at the first
        padded step; when the KV cache is already saturated by then, the
        allocation fails on every step and padded batches permanently fall
        back to eager mode.

        Only the draft lengths of captured graphs are preallocated — those are
        exactly the ones runtime padding requests — and only when padding can
        actually occur for that draft length. Anything else would permanently
        hold KV blocks (and spec/hybrid cache slots) that the lazy path never
        consumes, regressing tightly-sized deployments.
        """
        if not (self.enabled and self.padding_enabled):
            return
        kv_cache_manager = resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER)
        if kv_cache_manager is None or getattr(kv_cache_manager,
                                               'is_estimating_kv_cache', False):
            # The estimation-phase KV cache is sized with no headroom for
            # retained dummies; holding blocks there can leave the estimation
            # requests unschedulable. That executor is discarded anyway, so
            # preallocation only matters for the final one.
            return
        for draft_len in sorted({key[1] for key in self.graphs}):
            if not self._can_pad_any_batch(draft_len):
                continue
            if self._get_or_create_padding_dummy(resource_manager,
                                                 draft_len) is None:
                logger.warning(
                    "Could not pre-allocate the CUDA graph padding dummy "
                    f"request (draft_len={draft_len}) at warmup; allocation "
                    "will be retried at the first padded step.")
            else:
                logger.info(
                    "Pre-allocated the CUDA graph padding dummy request "
                    f"(draft_len={draft_len}) at warmup.")
            self._preallocate_extra_padding_dummy(resource_manager, draft_len)

    def _preallocate_extra_padding_dummy(self,
                                         resource_manager: ResourceManager,
                                         draft_len: int) -> None:
        """Reserve any additional padding variants required by a subclass."""

    def _add_cross_dummy_request(
            self, dummy_request: LlmRequest, resource_manager: ResourceManager,
            encoder_output_len: int,
            draft_kv_cache_manager: Optional[BaseResourceManager]) -> bool:
        cross_kv_cache_manager = resource_manager.get_resource_manager(
            ResourceManagerType.CROSS_KV_CACHE_MANAGER)
        if cross_kv_cache_manager is None:
            return False

        dummy_request.py_encoder_output = None
        dummy_request.py_skip_cross_kv_projection = True

        encoder_output_lens = [encoder_output_len]
        cross_dummy_requests = cross_kv_cache_manager.add_dummy_requests(
            request_ids=[dummy_request.py_request_id],
            token_nums=encoder_output_lens,
            is_gen=True,
            max_beam_width=self.config.max_beam_width,
            encoder_output_lens=encoder_output_lens)
        if cross_dummy_requests is not None:
            return True

        return False

    @staticmethod
    def _get_padding_dummy_encoder_output_len(
            cross_kv_cache_manager: Any) -> int:
        encoder_output_len = 1
        max_seq_len = getattr(cross_kv_cache_manager, "max_seq_len", None)
        if max_seq_len is not None:
            encoder_output_len = min(encoder_output_len, int(max_seq_len))
        return encoder_output_len

    def _round_up_batch_size(self, batch_size: int) -> int:
        """Finds the smallest supported graph batch size >= the given size."""
        if not self.supported_batch_sizes:
            return 0
        idx = bisect.bisect_left(self.supported_batch_sizes, batch_size)
        if idx == len(self.supported_batch_sizes):
            return 0
        return self.supported_batch_sizes[idx]

    def _round_up_batch_size_with_draft_len(self, batch_size: int,
                                            draft_len: int) -> int:
        """Finds the smallest graph batch size >= batch_size that also matches the given draft_len.

        The dynamic draft length mapping exists exactly when the dynamic draft
        length feature is active (see compute_dynamic_draft_len_mapping);
        without it, this ignores draft_len and reduces to plain batch-size
        rounding.
        """
        if not self.dynamic_draft_len_mapping:
            return self._round_up_batch_size(batch_size)

        start_idx = bisect.bisect_left(self.supported_batch_sizes, batch_size)
        # Negate the list to make it non-decreasing for bisect
        # (draft_len decreases as batch_size increases in the schedule)
        draft_lens = [
            self.dynamic_draft_len_mapping.get(self.supported_batch_sizes[i], 0)
            for i in range(start_idx, len(self.supported_batch_sizes))
        ]
        idx = bisect.bisect_left(draft_lens, -draft_len, key=lambda x: -x)
        if idx < len(draft_lens) and draft_lens[idx] == draft_len:
            return self.supported_batch_sizes[start_idx + idx]
        # No suitable graph found
        return 0

    def take_sampling_modes(self,
                            batch: ScheduledRequests) -> Optional[List[int]]:
        """Every attention-DP rank's ``sampling_mode`` from ``batch``'s padding exchange, once; None without one."""
        shared, self._sampling_modes = self._sampling_modes, None
        if shared is None or shared[0] is not batch:
            return None
        return shared[1]

    @contextlib.contextmanager
    def pad_batch(self,
                  scheduled_requests: ScheduledRequests,
                  resource_manager: ResourceManager,
                  runtime_draft_len: int = 0,
                  sampling_mode: Optional[int] = None):
        """Context manager to pad a batch to a graph-compatible size.

        ``sampling_mode``: this rank's value for ``take_sampling_modes`` (every rank passes one or none).
        """
        padding_size = self._get_padded_batch(scheduled_requests,
                                              resource_manager,
                                              runtime_draft_len, sampling_mode)
        try:
            yield scheduled_requests
        finally:
            if padding_size > 0:
                scheduled_requests.generation_requests = scheduled_requests.generation_requests[:
                                                                                                -padding_size]

    def retire_graphs(self, matches: Callable[[KeyType], bool]) -> None:
        """Retire selected captures after their last replay has completed."""
        if self._multistep_chain_key is not None and matches(
                self._multistep_chain_key):
            self._close_multistep_chain()
        if (self._multistep_capture_failure is not None
                and matches(self._multistep_capture_failure[0][0])):
            self._multistep_capture_failure = None
        if self.last_multistep_replay_key is not None and matches(
                self.last_multistep_replay_key):
            self.last_multistep_replay_key = None
        for key in tuple(self.graphs):
            if not matches(key):
                continue
            if (steady := getattr(self, "steady_graphs", None)) is not None:
                steady.clear(self.graphs[key])
            self.graphs[key].reset()
            del self.graphs[key]
            self.graph_outputs.pop(key, None)
            metadata = self.graph_metadata.get(key)
            if metadata is not None:
                self._drop_retired_block_offset_copies({key: metadata})
            metadata = None
            with release_guard():
                self.graph_metadata.pop(key, None)
            self._step_input_prologue_keys.pop(key, None)
            self._prologue_copiers.pop(key, None)
            self._hostfunc_graph_keys.discard(key)
            if self._adp_replay_key == key:
                self._adp_replay_key = None

    @staticmethod
    def _drop_retired_block_offset_copies(
            graph_metadata: Dict[Any, Dict[str, Any]]) -> None:
        """Drop unchanged-copy entries pinning retired graph buffers."""
        for metadata in graph_metadata.values():
            attn_metadata = metadata.get("attn_metadata")
            if attn_metadata is None:
                continue
            forget_records = getattr(attn_metadata, "forget_copy_records", None)
            if callable(forget_records):
                forget_records()
            for manager_attr, offsets_attr in (
                ("kv_cache_manager", "kv_cache_block_offsets"),
                ("draft_kv_cache_manager", "draft_kv_cache_block_offsets"),
            ):
                manager = getattr(attn_metadata, manager_attr, None)
                offsets = getattr(attn_metadata, offsets_attr, None)
                forget = getattr(manager, "forget_block_offsets", None)
                if callable(forget) and isinstance(offsets, torch.Tensor):
                    forget(offsets)

    def clear(self, *, release_nccl_window_owners: bool = True):
        """Releases all captured graphs and the associated memory pool."""
        self._close_multistep_chain()
        self._multistep_capture_failure = None
        self.last_multistep_replay_key = None
        graph_pool = self.memory_pool
        # PrimTS scratch was allocated before capture and can still be in use
        # by asynchronously queued replays.
        devices = {
            workspace.device
            for metadata in self.graph_metadata.values()
            for _, workspace in metadata.get("qsa_prims_ts_resources",
                                             {}).values()
        }
        for device in devices:
            torch.cuda.synchronize(device)
        if (steady := getattr(self, "steady_graphs", None)) is not None:
            steady.clear()
        self._drop_retired_block_offset_copies(self.graph_metadata)
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self.graph_outputs.clear()
        with release_guard():
            self.graph_metadata.clear()
        self.forward_scratch_buffers.clear_all()
        meta_buffers = getattr(self, "cuda_graph_meta_buffers", None)
        if meta_buffers is not None and meta_buffers is not get_memory_buffers(
        ):
            meta_buffers.clear_all()
        self._hostfunc_graph_keys.clear()
        self._pre_replay_position_ids = None
        self._mrope_dummy_rows = None
        self._step_input_prologue_keys.clear()
        self._prologue_copiers.clear()
        self.reset_padding_dummies()
        del self.memory_pool
        self.memory_pool = None
        if graph_pool is not None:
            if release_nccl_window_owners:
                release_nccl_window_graph_owner(graph_pool)
            else:
                retire_memory_buffers_for_pool(graph_pool)
        torch.cuda.empty_cache()


class DSparkCUDAGraphRunner(CUDAGraphRunner):
    """Ragged verification graph policy for confidence-enabled DSpark."""

    _agreement_carries_replay_key = False

    def __init__(self, config: CUDAGraphRunnerConfig) -> None:
        super().__init__(config)
        # Zero-real exact cells use low/high rows to represent V=G*q+r.
        self.ragged_pad_verify_len = 0
        self.ragged_zero_real_high_rows = 0
        # The decoder publishes the fitted bucket before graph lookup.
        self.agreed_ragged_bucket: Optional[int] = None
        self.adp_shape_agreement: Optional[ADPShapeAgreement] = None
        self._policy_iteration: Optional[int] = None
        self.secondary_padding_dummy_requests: Dict[int, LlmRequest] = {}

    def set_policy_iteration(self, iteration: int) -> None:
        """Advance the executor-owned epoch before publishing this step's vote."""
        iteration = int(iteration)
        if getattr(self, "_policy_iteration", None) != iteration:
            self.adp_shape_agreement = None
        self._policy_iteration = iteration

    @contextlib.contextmanager
    def pad_batch(self,
                  scheduled_requests: ScheduledRequests,
                  resource_manager: ResourceManager,
                  runtime_draft_len: int = 0,
                  sampling_mode: Optional[int] = None):
        """Consume the shape vote once, including an exceptional forward exit."""
        try:
            with super().pad_batch(scheduled_requests, resource_manager,
                                   runtime_draft_len,
                                   sampling_mode) as padded_requests:
                yield padded_requests
        finally:
            self.adp_shape_agreement = None

    def _ragged_verify_bucket(self, batch: ScheduledRequests) -> Optional[int]:
        """Return the agreed token bucket only when every row has a window."""
        # A window-less batch must not replay stale token-major row maps.
        if any(
                getattr(request, "py_verify_len", None) is None
                for request in batch.generation_requests):
            return None
        # Use the globally fitted bucket, never a rank-local window sum.
        return self.agreed_ragged_bucket

    @staticmethod
    def _local_draft_len(batch: ScheduledRequests) -> int:
        """Report malformed batches' maximum so the shape gate declines them."""
        return max((len(request.py_draft_tokens)
                    for request in batch.generation_requests),
                   default=0)

    def _agree_graph_shape(
        self,
        batch: ScheduledRequests,
        can_run_cuda_graph: bool,
        promoted_context_request_ids: frozenset[int],
        new_tensors_device: Optional[SampleStateTensors] = None,
        replay_key: Optional[KeyType] = None,
        local_graph_shape: Optional[Tuple[SampleType, Tuple[Optional[int],
                                                            ...]]] = None,
        key_tag: Optional[int] = None,
    ) -> Tuple[bool, Optional[SampleType], Optional[Tuple[Optional[int], ...]]]:
        """Agree shape, tier and graph variants like the base runner, reusing
        the policy's shape agreement when it holds.

        A reused agreement leaves the graph variants rank-local: they only
        pick the attention kernels of the rank's own rows.
        """
        agreement = self.adp_shape_agreement
        # The policy agreement covers shape, not the in-graph sampling tier or
        # collective-sensitive capture keys.
        reuse_agreement = bool(
            agreement is not None and agreement.reuse_graph_shape
            and not self.enable_in_graph_sampling and key_tag is None
            and getattr(self, "_policy_iteration", None) is not None
            and agreement.matches(batch, self._policy_iteration, padded=True))
        if reuse_agreement:
            if (not can_run_cuda_graph
                    or batch.batch_size != agreement.graph_batch_size or
                    self._ragged_verify_bucket(batch) != agreement.ragged_bucket
                    or self._local_draft_len(batch) != agreement.draft_len):
                raise RuntimeError(
                    "DSpark cached ADP graph-shape agreement no longer "
                    "matches the local replay key")
        adp_graph_agreement = (self.enabled and self.config.enable_attention_dp
                               and self.config.mapping.tp_size > 1)
        if not adp_graph_agreement or reuse_agreement:
            return True, None, None
        local_sample_type = (local_graph_shape[0] if local_graph_shape
                             is not None else self._resolve_sample_type(
                                 batch, promoted_context_request_ids))

        # Replay freezes all_rank_num_tokens. Compare every rank-local shape
        # component before launch; -1 denotes a non-applicable field.
        local_bucket = self._ragged_verify_bucket(
            batch) if can_run_cuda_graph else None
        local_shape = [
            can_run_cuda_graph,
            batch.batch_size,
            -1 if local_bucket is None else int(local_bucket),
            self._local_draft_len(batch) if can_run_cuda_graph else -1,
            local_sample_type.value,
        ]
        # The graph variants ride along once the decode graphs are keyed by them.
        num_variants = len(self.graph_variants)
        if num_variants:
            local_shape.extend(
                local_graph_shape[1] if local_graph_shape is not None else self.
                _graph_variants_for_batch(batch, new_tensors_device,
                                          promoted_context_request_ids))
        if key_tag is not None:
            local_shape.append(key_tag)
        peer_shapes = self.config.dist.tp_allgather_int64(local_shape).tolist()
        if (not all(peer[0] for peer in peer_shapes)
                or not all(peer[1:4] == peer_shapes[0][1:4]
                           for peer in peer_shapes)):
            return False, None, None
        if key_tag is not None and not all(
                peer[-1] == peer_shapes[0][-1] and peer[-1] >= 0
                for peer in peer_shapes):
            return False, None, None
        forced_sample_type = (local_sample_type if all(
            peer[4] == peer_shapes[0][4]
            for peer in peer_shapes) else SampleType.FULL)
        forced_variants = self._largest_variants([
            tuple(None if value < 0 else int(value)
                  for value in peer[5:5 + num_variants]) for peer in peer_shapes
        ])
        return True, forced_sample_type, forced_variants

    def _get_num_tokens_for_key(self, key: KeyType) -> int:
        if key.ragged_verify_bucket is not None:
            if key.num_contexts:
                raise ValueError(
                    "Ragged verifier graphs do not support mixed context batches."
                )
            return int(key.ragged_verify_bucket)
        return super()._get_num_tokens_for_key(key)

    def _reusable_padding_agreement(
            self, batch: ScheduledRequests) -> Optional[ADPShapeAgreement]:
        agreement = self.adp_shape_agreement
        if (agreement is not None and agreement.reuse_graph_shape
                and getattr(self, "_policy_iteration", None) is not None and
                agreement.matches(batch, self._policy_iteration, padded=False)):
            return agreement
        return None

    def _get_padding_batch_size(self,
                                batch: ScheduledRequests,
                                can_run_cuda_graph: bool,
                                sampling_mode: Optional[int] = None) -> int:
        agreement = self._reusable_padding_agreement(batch)
        if agreement is None:
            return super()._get_padding_batch_size(batch, can_run_cuda_graph,
                                                   sampling_mode)
        if not can_run_cuda_graph or not agreement.padding_ready:
            raise RuntimeError(
                "DSpark cached ADP padding agreement lost a local "
                "eligibility invariant")
        return agreement.widest_batch_size

    def _validate_padding_batch_size(self, batch: ScheduledRequests,
                                     padded_batch_size: int) -> None:
        agreement = self._reusable_padding_agreement(batch)
        if (agreement is not None
                and padded_batch_size != agreement.graph_batch_size):
            raise RuntimeError(
                "DSpark cached ADP padding agreement selected a different "
                "graph batch size")

    def _append_padding_requests(self, batch: ScheduledRequests,
                                 resource_manager: ResourceManager,
                                 runtime_draft_len: int,
                                 padding_dummy_request: LlmRequest,
                                 padding_size: int) -> int:
        # The ragged fit chooses windows before cached dummies are appended.
        secondary_padding_dummy = None
        high_padding_rows = 0
        if self.ragged_zero_real_high_rows:
            if (batch.batch_size != 1
                    or not batch.generation_requests[0].is_attention_dp_dummy
                    or self.ragged_zero_real_high_rows
                    > batch.batch_size + padding_size):
                raise RuntimeError(
                    "DSpark zero-real heterogeneous padding lost its single "
                    "scheduled attention-DP dummy invariant")
            high_padding_rows = self.ragged_zero_real_high_rows - 1
            if high_padding_rows > 0:
                secondary_padding_dummy = self._get_or_create_padding_dummy(
                    resource_manager, runtime_draft_len, variant=1)
                if secondary_padding_dummy is None:
                    logger.warning_once(
                        "Failed to allocate the secondary DSpark CUDA graph "
                        "padding dummy; falling back to native verification.",
                        key=("dspark_secondary_padding_dummy_fallback_"
                             f"{runtime_draft_len}"))
                    return 0
        ragged = any(
            getattr(request, "py_verify_len", None) is not None
            for request in batch.generation_requests)
        padding_dummy_request.py_verify_len = (self.ragged_pad_verify_len
                                               if ragged else None)
        if secondary_padding_dummy is not None:
            secondary_padding_dummy.py_verify_len = (
                self.ragged_pad_verify_len + 1 if ragged else None)
        low_padding_rows = padding_size - high_padding_rows
        if low_padding_rows < 0:
            raise RuntimeError(
                "DSpark zero-real high-row count exceeds CUDA padding rows")
        if high_padding_rows:
            batch.generation_requests.extend([secondary_padding_dummy] *
                                             high_padding_rows)
        batch.generation_requests.extend([padding_dummy_request] *
                                         low_padding_rows)
        return padding_size

    def _padding_dummy_cache(self, variant: int) -> Dict[int, LlmRequest]:
        if variant == 1:
            return self.secondary_padding_dummy_requests
        return super()._padding_dummy_cache(variant)

    def _padding_dummy_caches(self) -> Tuple[Dict[int, LlmRequest], ...]:
        return super()._padding_dummy_caches() + (
            self.secondary_padding_dummy_requests, )

    def reset_padding_dummies(self) -> None:
        super().reset_padding_dummies()
        self.secondary_padding_dummy_requests = {}
        self.ragged_zero_real_high_rows = 0
        self.adp_shape_agreement = None
        self._policy_iteration = None

    def _on_padding_dummy_release(self) -> None:
        # Releasing a dummy invalidates the agreement that certified it.
        self.adp_shape_agreement = None

    def _preallocate_extra_padding_dummy(self,
                                         resource_manager: ResourceManager,
                                         draft_len: int) -> None:
        if not getattr(self.spec_config, "confidence_cost_table_path", None):
            return
        if self._get_or_create_padding_dummy(resource_manager,
                                             draft_len,
                                             variant=1) is None:
            logger.warning("Could not pre-allocate the secondary DSpark CUDA "
                           "graph padding dummy "
                           f"(draft_len={draft_len}); non-divisible zero-real "
                           "exact cells will remain native.")
        else:
            logger.info("Pre-allocated the secondary DSpark CUDA graph "
                        f"padding dummy (draft_len={draft_len}).")


EncoderKeyType: TypeAlias = Tuple[int, int, int]
_ENCODER_SOURCE_SEQ_LENS = "_encoder_source_seq_lens"
_ENCODER_SOURCE_TO_SLOT = "_encoder_source_to_slot"


@dataclass(frozen=True)
class MultiItemEncoderKey:
    """Ordered physical request widths for a packed multi-item encoder graph."""

    seq_lens: Tuple[int, ...]

    @property
    def bucket_shape(self) -> EncoderKeyType:
        """Aggregate dimensions used for buffers and profiling."""
        widths = self.seq_lens
        return len(widths), sum(widths), max(widths)


EncoderGraphKey: TypeAlias = EncoderKeyType | MultiItemEncoderKey


class MultiItemCaptureSkip(Enum):
    """Scope of eager fallback during multi-item graph startup."""

    NO_TOKEN_LOGITS = auto()
    LAYOUT = auto()


def _multi_item_output_fallback(
    key: MultiItemEncoderKey,
    output: Any,
    capture_inputs: Dict[str, Any],
) -> Optional[MultiItemCaptureSkip]:
    logits = output.get("logits") if isinstance(output, dict) else None
    if (not isinstance(logits, torch.Tensor) or logits.is_nested
            or logits.ndim == 0 or logits.shape[0] != sum(key.seq_lens)):
        logger.warning("Multi-item encoder CUDA graphs require dense "
                       "per-token logits. Run the model eagerly.")
        return MultiItemCaptureSkip.NO_TOKEN_LOGITS
    # Only logits have a defined lifetime and row mapping after replay.
    if len(output) != 1 or logits.layout != torch.strided:
        return MultiItemCaptureSkip.LAYOUT
    # A forward that returns host logits can synchronize during capture.
    if not logits.is_cuda or logits.device != capture_inputs["input_ids"].device:
        return MultiItemCaptureSkip.LAYOUT
    return None


def _encoder_graph_workflow_metadata(
        runner: "EncoderCUDAGraphRunner", key: EncoderGraphKey,
        inputs: dict[str, Any], operation: str) -> dict[str, MetadataValue]:
    """Observe encoder buckets and retained unpadded host sequence lengths."""
    if isinstance(key, MultiItemEncoderKey):
        key = key.bucket_shape
    fields: dict[str, MetadataValue] = {
        "workflow.graph.kind":
        "encoder",
        "workflow.graph.operation":
        operation,
        "workflow.graph.padding_enabled":
        runner.padding_enabled,
        "workflow.graph.warmup_steps":
        runner.WARMUP_STEPS if operation != "replay" else 0,
        "workflow.graph.key.padded_batch_size":
        key[0],
        "workflow.graph.key.padded_total_tokens":
        key[1],
        "workflow.graph.key.max_seq_len_bucket":
        key[2],
        "workflow.graph.batch_capacity":
        key[0],
        "workflow.graph.token_capacity":
        key[1],
    }
    input_ids = inputs.get("input_ids")
    if isinstance(input_ids, torch.Tensor):
        fields["workflow.graph.input_token_rows"] = input_ids.shape[0]
    features = inputs.get("input_features")
    if isinstance(features, torch.Tensor):
        fields["workflow.graph.input_feature_shape"] = list(features.shape)
    elif isinstance(features, list) and features:
        first = features[0]
        if isinstance(first, torch.Tensor) and first.ndim > 0 and all(
                isinstance(feature, torch.Tensor) and feature.ndim == first.ndim
                and all(type(extent) is int
                        for extent in feature.shape) and feature.shape[1:] ==
                first.shape[1:] and feature.dtype == first.dtype
                for feature in features):
            fields["workflow.graph.input_feature_shape"] = [
                sum(feature.shape[0] for feature in features), *first.shape[1:]
            ]
    source_lengths = inputs.get(_ENCODER_SOURCE_SEQ_LENS)
    if isinstance(source_lengths, list) and all(
            type(length) is int for length in source_lengths):
        fields["workflow.graph.source_requests"] = len(source_lengths)
        fields["workflow.graph.source_tokens"] = sum(source_lengths)
        fields["workflow.graph.padding_requests"] = key[0] - len(source_lengths)
        fields["workflow.graph.padding_tokens"] = key[1] - sum(source_lengths)
    return fields


def _encoder_capture_workflow_metadata(
        runner: "EncoderCUDAGraphRunner", key: EncoderGraphKey,
        forward_fn: Callable, inputs: dict[str, Any],
        **_kwargs: object) -> dict[str, MetadataValue]:
    """Describe encoder capture buckets and available source lengths."""
    return _encoder_graph_workflow_metadata(
        runner, key, inputs,
        "warmup_only" if runner.is_warmup_only else "capture")


def _encoder_replay_workflow_metadata(
        runner: "EncoderCUDAGraphRunner", key: EncoderGraphKey,
        inputs: dict[str, Any], **_kwargs: object) -> dict[str, MetadataValue]:
    return _encoder_graph_workflow_metadata(runner, key, inputs, "replay")


@dataclass
class EncoderCUDAGraphRunnerConfig:
    """Configuration for EncoderCUDAGraphRunner."""
    use_cuda_graph: bool
    cuda_graph_padding_enabled: bool
    cuda_graph_batch_sizes: List[int]
    cuda_graph_num_tokens: List[int]
    cuda_graph_seq_lens: List[int]
    max_cuda_graph_batch_size: int
    max_cuda_graph_num_tokens: int
    max_num_tokens: int
    max_seq_len: int
    is_encoder_decoder: bool = False
    use_fixed_sequence_slots: bool = False

    # Feature mode (encoders taking fixed-shape per-request feature tensors,
    # e.g. Whisper's [480000] fp32 waveform). When feature_shape is set, the
    # runner replaces the input_ids/position_ids static tensors with an
    # input_features buffer and the graph key degenerates to
    # (bs, bs * fixed_seq_len, fixed_seq_len).
    feature_shape: Optional[Tuple[int, ...]] = None
    feature_dtype: Optional[torch.dtype] = None
    fixed_seq_len: Optional[int] = None

    # Extra tensor inputs declared via EncodeCudaGraphConfig.extra_model_inputs.
    # Each gets a device buffer (+ pinned host staging) sized at its bucket maximum.
    cuda_graph_extra_inputs: List[EncodeExtraInputSpec] = field(
        default_factory=list)
    multi_item_seq_lens: Tuple[Tuple[int, ...], ...] = ()
    supports_token_graphs: bool = True


class EncoderCUDAGraphRunner:
    """CUDA graph runner for no-cache encoder forward passes.

    Designed for encoder inputs with `input_ids` (flat [total_tokens]) and
    `seq_lens` ([batch_size]). Encoder CUDA graphs are keyed on the 3-tuple
    (padded_batch_size, padded_total_tokens, max_seq_len_bucket) for dynamic
    encoder-decoder batches when padding is enabled.

    Restricted to `TrtllmAttentionMetadata`: FlashInfer's per-batch planner
    state is not compatible with CUDA graph capture/replay.

    Fixed-layout multi-item FlashInfer graphs are an exception. Each ordered
    layout retains its own plan and metadata.
    """

    WARMUP_STEPS = 1
    MAX_FEATURE_PADDING_RATIO = 9 / 8
    # Host-side feature mirrors. Two is enough to hide the host fill behind
    # one in-flight H2D; more would only add pinned memory.
    FEATURE_MIRROR_SLOTS = 2

    def __init__(self, config: EncoderCUDAGraphRunnerConfig):
        self.config = config

        self.enabled = config.use_cuda_graph
        self.padding_enabled = config.cuda_graph_padding_enabled
        self.supported_batch_sizes = sorted(config.cuda_graph_batch_sizes)
        self.max_supported_batch_size = config.max_cuda_graph_batch_size
        self.feature_mode = config.feature_shape is not None
        self.extra_input_specs: List[EncodeExtraInputSpec] = list(
            config.cuda_graph_extra_inputs or [])
        self.is_encoder_decoder = config.is_encoder_decoder
        if self.extra_input_specs and (self.feature_mode
                                       or self.is_encoder_decoder):
            # Neither mode prepares inputs through the encode-only path that
            # validates them and synthesizes capture stand-ins: feature mode
            # stages via its own mirrors, and the encoder-decoder runner
            # overrides _prepare_inputs/_prepare_capture_inputs. The graph would
            # capture the caller's tensor and then read it stale (or freed).
            unsupported = ("feature-mode"
                           if self.feature_mode else "encoder-decoder")
            raise ValueError(
                "EncodeCudaGraphConfig.extra_model_inputs is not supported "
                f"together with {unsupported} encoder CUDA graphs. "
                f"Declared extra inputs: "
                f"{[spec.name for spec in self.extra_input_specs]}")
        self.use_fixed_sequence_slots = config.use_fixed_sequence_slots

        if self.feature_mode:
            # A feature encoder produces a fixed number of positions per
            # request, so the configured token/seq-len buckets are not free
            # parameters: they degenerate to multiples of fixed_seq_len over
            # the batch sizes. Any user-supplied values are ignored.
            fixed = config.fixed_seq_len
            self.supported_num_tokens = sorted(
                bs * fixed for bs in self.supported_batch_sizes)
            self.max_supported_num_tokens = (self.max_supported_batch_size *
                                             fixed)
            self.supported_seq_lens = [fixed]
        else:
            self.supported_num_tokens = sorted(config.cuda_graph_num_tokens)
            self.max_supported_num_tokens = config.max_cuda_graph_num_tokens
            self.supported_seq_lens = sorted(config.cuda_graph_seq_lens)

        self.capture_keys: frozenset[EncoderKeyType] = frozenset()
        self._capture_sequence_lengths: Dict[EncoderKeyType, List[int]] = {}
        if self.feature_mode:
            # Every request contributes exactly fixed_seq_len positions, so one
            # key per batch size is the complete reachable set. Taking the
            # token path's cross product of batch sizes and token counts would
            # instead yield keys no batch can ever match, and `capture_keys`
            # also drives mixed encoder/decoder decoder-graph warmup.
            self._capture_sequence_lengths = {
                (bs, bs * config.fixed_seq_len, config.fixed_seq_len):
                [config.fixed_seq_len] * bs
                for bs in self.supported_batch_sizes
            }
            self.capture_keys = frozenset(self._capture_sequence_lengths)
        elif self.is_encoder_decoder:
            self._capture_sequence_lengths = (
                self._build_encoder_decoder_capture_layouts())
            self.capture_keys = frozenset(self._capture_sequence_lengths)
        self._capture_keys_by_batch_size: Dict[int, List[EncoderKeyType]] = {}
        for key in sorted(self.capture_keys):
            self._capture_keys_by_batch_size.setdefault(key[0], []).append(key)

        self.multi_item_bucket_widths = sorted(
            set(self.supported_seq_lens) | {
                width
                for layout in config.multi_item_seq_lens
                for width in layout
            })
        self.graphs: Dict[EncoderGraphKey, torch.cuda.CUDAGraph] = {}
        self.graph_outputs: Dict[EncoderGraphKey, Any] = {}
        self.graph_metadata: Dict[EncoderGraphKey, Dict[str, Any]] = {}
        self.memory_pool = None

        self.shared_static_tensors: Dict[str, torch.Tensor] = {}
        self.shared_static_tensors_cpu: Dict[str, torch.Tensor] = {}
        if self.enabled:
            self._create_shared_static_tensors()
        self.cuda_graph_meta_buffers = (Buffers() if self.is_encoder_decoder
                                        else get_memory_buffers())
        if self.cuda_graph_meta_buffers is not get_memory_buffers():
            claim_buffer_pool(self.cuda_graph_meta_buffers)

        self._capture_allowed = False
        self.is_warmup_only = False
        self._staging_retirement_event: Optional[torch.cuda.Event] = None

        # `torch.cuda.graph` falls back to a process-wide singleton capture
        # stream when `stream=` is omitted, so the encoder graphs would capture
        # on the same stream as the decoder graphs. Sharing it couples the two
        # graph sets through stream-keyed cuBLAS/cuBLASLt scratch: a serial
        # split-K GEMM captured into one graph spins forever in
        # cutlass::Semaphore::wait() once the other graph's matmuls leave that
        # region non-zero, because the captured graph has no node that re-zeroes
        # it. Capture on our own stream instead. The coupling is a property of
        # the shared capture stream, not of the capture mode, so this applies to
        # the token encoder path (T5/BART) as much as to feature mode.
        self._capture_stream: Optional[torch.cuda.Stream] = None

        # CUDA graph H2D memcpy nodes require pinned host sources. In CC mode
        # prefer_pinned() is false: pageable host buffers are preferred, so the
        # H2D copies must be issued before graph replay instead of captured.
        self._capture_h2d_copy = prefer_pinned()

        # Replays served from a captured feature graph. A populated `graphs`
        # only proves capture happened; both `pad_batch` and the shape checks
        # in `EncoderMixin._prepare_encoder_feature_graph_inputs` can route requests
        # to the eager encoder without emptying it, so tests need this to tell a
        # working graph path from a silent eager fallback.
        self.num_feature_replays = 0

    def _get_capture_stream(self) -> torch.cuda.Stream:
        """Return this runner's dedicated capture stream, creating it lazily."""
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream()
        return self._capture_stream

    def _create_shared_static_tensors(self) -> None:
        """Allocates static tensors sized for the largest supported num_tokens."""
        max_total_tokens = (
            self.config.max_num_tokens if self.is_encoder_decoder else min(
                self.max_supported_num_tokens, self.config.max_num_tokens))
        max_batch_size = self.max_supported_batch_size

        if self.feature_mode:
            feature_shape = (max_batch_size, *self.config.feature_shape)
            self.shared_static_tensors = {
                "input_features":
                torch.zeros(feature_shape,
                            device="cuda",
                            dtype=self.config.feature_dtype),
            }
            self.shared_static_tensors_cpu = {
                "seq_lens":
                torch.full((max_batch_size, ),
                           self.config.fixed_seq_len,
                           device="cpu",
                           dtype=torch.int32,
                           pin_memory=prefer_pinned()),
            }
            # Host mirrors are double-buffered; the device buffer is not. The
            # device buffer is captured into every graph, so its refill must
            # stay ordered behind the previous replay that reads it - that is
            # a real data dependency, not an artifact of stream choice. The
            # *host* fill has no such constraint, so filling mirror B while
            # the device still drains mirror A takes it off the critical path.
            # One event per mirror records the H2D that read it; a mirror is
            # refilled only once its own H2D has completed, which with two
            # slots is normally already true.
            self._feature_mirrors = [
                torch.zeros(feature_shape,
                            device="cpu",
                            dtype=self.config.feature_dtype,
                            pin_memory=prefer_pinned())
                for _ in range(self.FEATURE_MIRROR_SLOTS)
            ]
            self._feature_h2d_events = [
                host_completion_event("fence")
                for _ in range(self.FEATURE_MIRROR_SLOTS)
            ]
            # Record once so the first use of each slot does not block.
            for event in self._feature_h2d_events:
                event.record()
            self._feature_mirror_slot = 0
            return

        self.shared_static_tensors = {
            "input_ids":
            torch.ones((max_total_tokens, ), device="cuda", dtype=torch.int32),
            "position_ids":
            torch.zeros((1, max_total_tokens), device="cuda",
                        dtype=torch.int32),
        }
        self.shared_static_tensors_cpu = {
            "input_ids":
            torch.ones((max_total_tokens, ),
                       device="cpu",
                       dtype=torch.int32,
                       pin_memory=prefer_pinned()),
            "position_ids":
            torch.zeros((1, max_total_tokens),
                        device="cpu",
                        dtype=torch.int32,
                        pin_memory=prefer_pinned()),
            # Pinned static buffer for seq_lens. Each captured graph's attn_metadata._seq_lens
            # is reseated (in maybe_get_cuda_graph) to a stable slice of this buffer, and the
            # corresponding H2D copy into _seq_lens_cuda is captured inside the graph itself.
            "seq_lens":
            torch.ones((max_batch_size, ),
                       device="cpu",
                       dtype=torch.int32,
                       pin_memory=prefer_pinned()),
        }

        if self.extra_input_specs:
            layouts = self.config.multi_item_seq_lens
            # Default batch buckets can exist even when only fixed layouts
            # can replay, e.g. FlashInfer or an empty token bucket list.
            extra_tokens, extra_batch = max_total_tokens, max_batch_size
            if layouts and not (self.config.supports_token_graphs
                                and self.supported_batch_sizes
                                and self.supported_num_tokens
                                and self.supported_seq_lens):
                extra_tokens = extra_batch = 0
            self._extra_input_capacity = (
                max(extra_tokens, max(map(sum, layouts), default=0)),
                max(extra_batch, max(map(len, layouts), default=0)),
            )
            self._create_extra_input_buffers()

        # Cached arange used by replay() to build packed position_ids in-place via slice copies.
        self._arange_max = torch.arange(max_total_tokens, dtype=torch.int32)

    def _create_extra_input_buffers(self) -> None:
        """Allocate one static buffer per user-declared extra model input.

        The symbolic axis is sized at its bucket maximum. The pinned host
        shadow stages host-sourced inputs so their upload stays asynchronous.
        """
        max_total_tokens, max_batch_size = self._extra_input_capacity
        device = self.shared_static_tensors["input_ids"].device
        self._extra_input_h2d_events: Dict[str, torch.cuda.Event] = {}
        for spec in self.extra_input_specs:
            max_shape = spec.resolve_shape(num_tokens=max_total_tokens,
                                           batch_size=max_batch_size)
            torch_dtype = spec.torch_dtype()
            self.shared_static_tensors[spec.name] = torch.zeros(
                max_shape, device=device, dtype=torch_dtype)
            self.shared_static_tensors_cpu[spec.name] = torch.zeros(
                max_shape,
                device="cpu",
                dtype=torch_dtype,
                pin_memory=prefer_pinned())
            if (self.config.multi_item_seq_lens
                    and self.shared_static_tensors_cpu[spec.name].is_pinned()):
                self._extra_input_h2d_events[spec.name] = torch.cuda.Event()

    def release_unused_extra_inputs(self) -> None:
        """Drop capture buffers if no graph retained their addresses."""
        if self.graphs or not self.extra_input_specs or not self.shared_static_tensors:
            return
        # A rejected layout can still have a warmup forward in flight.
        torch.cuda.synchronize(self.shared_static_tensors["input_ids"].device)
        for spec in self.extra_input_specs:
            self.shared_static_tensors.pop(spec.name, None)
            self.shared_static_tensors_cpu.pop(spec.name, None)
        self._extra_input_h2d_events.clear()

    @staticmethod
    def _extra_input_symbolic(spec: EncodeExtraInputSpec) -> Tuple[str, int]:
        """``(symbolic_dim_name, axis)`` for a spec's single symbolic dim."""
        return spec.symbolic_dim()

    @staticmethod
    def _extra_input_padded_size(spec: EncodeExtraInputSpec,
                                 key: EncoderKeyType) -> int:
        """Padded bucket size for a spec's symbolic axis.

        - "num_tokens" -> padded_num_tokens (key[1])
        - "batch_size" -> padded_batch_size (key[0])
        """
        sym, _ = spec.symbolic_dim()
        if sym == "num_tokens":
            return key[1]
        if sym == "batch_size":
            return key[0]
        # Unreachable: the spec validator pins the symbolic dim to the known set.
        raise ValueError(
            f"EncodeExtraInputSpec.shape uses unknown symbolic dim {sym!r}")

    def _extra_input_views(self,
                           key: EncoderKeyType) -> Dict[str, torch.Tensor]:
        """Slice the stable extra inputs to the current graph shape."""
        views = {}
        for spec in self.extra_input_specs:
            if spec.name not in self.shared_static_tensors:
                # A previous warmup rejected every layout.
                self._create_extra_input_buffers()
            _, axis = spec.symbolic_dim()
            views[spec.name] = torch.narrow(
                self.shared_static_tensors[spec.name], axis, 0,
                self._extra_input_padded_size(spec, key))
        return views

    @staticmethod
    def _round_up(value: int, supported: List[int]) -> int:
        """Smallest element of `supported` >= value, or 0 if none exists."""
        if not supported:
            return 0
        idx = bisect.bisect_left(supported, value)
        if idx == len(supported):
            return 0
        return supported[idx]

    @staticmethod
    def build_capture_sequence_lengths(batch_size: int, num_tokens: int,
                                       max_seq_len: int) -> Optional[List[int]]:
        """Build a real sequence layout for a configured encoder bucket."""
        if (batch_size <= 0 or num_tokens < batch_size
                or num_tokens > batch_size * max_seq_len):
            return None

        if batch_size == 1:
            return [num_tokens]

        if num_tokens >= max_seq_len + batch_size - 1:
            remaining_tokens = num_tokens - max_seq_len
            base, extra = divmod(remaining_tokens, batch_size - 1)
            return ([max_seq_len] + [base + 1] * extra + [base] *
                    (batch_size - 1 - extra))

        return [num_tokens - batch_size + 1] + [1] * (batch_size - 1)

    def _build_encoder_decoder_capture_layouts(
            self) -> Dict[EncoderKeyType, List[int]]:
        """Map each reachable graph key to one physical sequence-slot layout.

        Sequence layout is deliberately not part of ``EncoderKeyType``. Multiple
        configured shapes may normalize to the same three-dimensional key, so
        the first deterministic layout becomes that graph's fixed slot
        capacities. Runtime sequences are assigned to those slots during replay.
        """
        capture_layouts: Dict[EncoderKeyType, List[int]] = {}
        for batch_size in self.supported_batch_sizes:
            for num_tokens in self.supported_num_tokens:
                for max_seq_len in self.supported_seq_lens:
                    sequence_lengths = self.build_capture_sequence_lengths(
                        batch_size, num_tokens, max_seq_len)
                    if sequence_lengths is None:
                        continue

                    key, _, is_valid = self.get_graph_key(
                        {"seq_lens": sequence_lengths})
                    if is_valid:
                        # Capture at most one graph/layout for a normalized key;
                        # alternative runtime layouts do not create more keys.
                        capture_layouts.setdefault(key, sequence_lengths)

        return capture_layouts

    def _get_dynamic_capture_key(
        self,
        sequence_lengths: List[int],
        allow_batch_padding: bool,
    ) -> Optional[EncoderKeyType]:
        """Return the smallest key whose token bucket and slots fit the batch.

        Keys are ordered from smaller to larger buckets. For fixed-slot replay,
        aggregate token and maximum-length checks are insufficient: every
        runtime sequence (including batch-padding dummies) must also fit in a
        distinct capture-time slot. An incompatible key is skipped in favor of
        a larger existing key; no new layout-specific key is created.
        """
        batch_size = len(sequence_lengths)
        max_seq_len = max(sequence_lengths) if sequence_lengths else 0
        candidate_batch_sizes = (self.supported_batch_sizes
                                 if allow_batch_padding else [batch_size])
        for padded_batch_size in candidate_batch_sizes:
            if padded_batch_size < batch_size:
                continue

            padded_sequence_lengths = (sequence_lengths + [1] *
                                       (padded_batch_size - batch_size))
            required_num_tokens = sum(padded_sequence_lengths)
            for key in self._capture_keys_by_batch_size.get(
                    padded_batch_size, []):
                _, padded_num_tokens, padded_max_seq_len = key
                if (padded_num_tokens < required_num_tokens
                        or padded_num_tokens > self.max_supported_num_tokens
                        or padded_max_seq_len < max_seq_len
                        or padded_max_seq_len not in self.supported_seq_lens
                        or padded_num_tokens
                        > padded_batch_size * padded_max_seq_len):
                    continue
                if (self.use_fixed_sequence_slots
                        and self._get_sequence_slot_mapping(
                            key, padded_sequence_lengths) is None):
                    # The batch fits the aggregate bucket but not this key's
                    # individual slot capacities. Try the next captured key.
                    continue
                return key

        return None

    def _get_sequence_slot_mapping(
        self,
        key: EncoderKeyType,
        sequence_lengths: List[int],
    ) -> Optional[List[int]]:
        """Assign each runtime sequence to one compatible physical graph slot.

        The returned list maps source request index to capture slot index. It
        changes only physical placement: source request order is retained
        separately and restored after replay.
        """
        capture_lengths = self._capture_sequence_lengths.get(key)
        if (capture_lengths is None
                or len(capture_lengths) != len(sequence_lengths)):
            return None

        # Preserve physical order when every request already fits its
        # corresponding slot, avoiding unnecessary scatter/gather permutation.
        if all(sequence_length <= capture_length
               for sequence_length, capture_length in zip(
                   sequence_lengths, capture_lengths)):
            return list(range(len(sequence_lengths)))

        # Largest-to-largest matching is sufficient for one-to-one scalar
        # capacities: if any sorted request exceeds its paired slot, no
        # permutation can make the layout fit.
        sequence_order = sorted(range(len(sequence_lengths)),
                                key=lambda index:
                                (-sequence_lengths[index], index))
        capture_order = sorted(range(len(capture_lengths)),
                               key=lambda index:
                               (-capture_lengths[index], index))
        source_to_slot = [0] * len(sequence_lengths)
        for source_index, slot_index in zip(sequence_order, capture_order):
            if sequence_lengths[source_index] > capture_lengths[slot_index]:
                return None
            source_to_slot[source_index] = slot_index
        return source_to_slot

    def get_capture_warmup_sequence_lengths(
            self, key: EncoderKeyType) -> Optional[List[int]]:
        """Return the representative sequence layout for a capture key."""
        sequence_lengths = self._capture_sequence_lengths.get(key)
        return list(sequence_lengths) if sequence_lengths is not None else None

    def _get_capture_sequence_offsets(self, key: EncoderKeyType) -> List[int]:
        """Return cumulative fixed-slot offsets for a capture layout."""
        offsets = [0]
        for sequence_length in self._capture_sequence_lengths[key]:
            offsets.append(offsets[-1] + sequence_length)
        if offsets[-1] != key[1]:
            raise ValueError(
                f"Encoder CUDA graph layout for key {key} contains "
                f"{offsets[-1]} tokens.")
        return offsets

    def _get_valid_graph_key(self, batch_size: int, num_tokens: int,
                             max_seq_len: int) -> EncoderKeyType:
        num_tokens_idx = bisect.bisect_left(self.supported_num_tokens,
                                            num_tokens)
        seq_len_idx = bisect.bisect_left(self.supported_seq_lens, max_seq_len)

        while (num_tokens_idx < len(self.supported_num_tokens)
               and seq_len_idx < len(self.supported_seq_lens)):
            padded_num_tokens = self.supported_num_tokens[num_tokens_idx]
            padded_max_seq_len = self.supported_seq_lens[seq_len_idx]

            if padded_num_tokens > batch_size * padded_max_seq_len:
                seq_len_idx += 1
            elif padded_max_seq_len > padded_num_tokens:
                num_tokens_idx += 1
            else:
                return batch_size, padded_num_tokens, padded_max_seq_len

        return batch_size, 0, 0

    def get_graph_key(
            self, inputs: Dict[str, Any]) -> Tuple[EncoderKeyType, bool, bool]:
        """Compute the (bs, padded_num_tokens, padded_max_seq_len) bucket.

        `inputs['seq_lens']` must already be padded to padded_batch_size via
        `pad_batch(...)` before calling this. Dummy entries are 1-token each
        and do not raise max_seq_len since real requests dominate.
        """
        seq_lens = inputs['seq_lens']

        num_tokens = sum(
            seq_lens
        )  # Can't use len(inputs['input_ids']) because it's not padded
        batch_size = len(seq_lens)
        max_seq_len = max(seq_lens) if batch_size > 0 else 0

        if self.is_encoder_decoder:
            if self.padding_enabled and self.capture_keys:
                padded_key = self._get_dynamic_capture_key(
                    seq_lens,
                    allow_batch_padding=False,
                )
                if padded_key is None:
                    return (batch_size, 0, 0), False, False
                is_padding_performed = (padded_key[1] != num_tokens
                                        or padded_key[2] != max_seq_len)
                return padded_key, is_padding_performed, True

            max_seq_len_bucket = self._round_up(max_seq_len,
                                                self.supported_seq_lens)
            key: EncoderKeyType = (batch_size, num_tokens, max_seq_len_bucket)
            is_valid = (num_tokens <= self.max_supported_num_tokens
                        and max_seq_len_bucket > 0)
            return key, False, is_valid

        key = self._get_valid_graph_key(batch_size, num_tokens, max_seq_len)
        padded_num_tokens = key[1]
        padded_max_seq_len = key[2]

        is_padding_performed = (padded_num_tokens != num_tokens
                                or padded_max_seq_len != max_seq_len)
        is_padding_successful = (padded_num_tokens != 0
                                 and padded_max_seq_len != 0)

        return key, is_padding_performed, is_padding_successful

    @contextlib.contextmanager
    def allow_capture(self):
        """Context manager that enables CUDA graph capture.

        All encoder graphs are captured during explicit startup warmup through
        this context. Unseen runtime keys fall back to eager execution.
        """
        self._capture_allowed = True
        try:
            yield
        finally:
            self._capture_allowed = False

    @contextlib.contextmanager
    def pad_batch(self, inputs: Dict[str, Any],
                  batch_size: int) -> Iterator[Dict[str, Any]]:
        if not self.enabled or not self.padding_enabled:
            yield inputs
            return

        if self.is_encoder_decoder and self.capture_keys:
            seq_lens = inputs['seq_lens']
            padded_key = self._get_dynamic_capture_key(
                seq_lens,
                allow_batch_padding=True,
            )
            padded_batch_size = padded_key[0] if padded_key is not None else 0
        else:
            padded_batch_size = self._round_up(batch_size,
                                               self.supported_batch_sizes)
        if padded_batch_size == 0 or padded_batch_size == batch_size:
            yield inputs
            return

        if self.feature_mode:
            # A feature pad slot is a full fixed_seq_len request of compute
            # (zero-filled input rows, outputs discarded at scatter), unlike
            # the 1-token pads of the token path. Fall back to eager across
            # large bucket gaps so graph replay cannot add more than 12.5%
            # encoder work.
            #
            # 12.5% is tight enough that consecutive power-of-two buckets never
            # clear it: the next bucket is always >= 1.33x the current batch
            # size. With the default generated bucket list, and with the
            # [1, 2] the Whisper integration test configures, `enable_padding`
            # is therefore inert and only exact batch sizes replay - which is
            # what `_waiting_encoder_requests` forms microbatches to hit.
            # Padding is reachable only when a non-bucket batch has the next
            # bucket within 12.5%, which first happens at a batch of 8 padding
            # to a configured bucket of 9.
            if (batch_size == 0 or padded_batch_size
                    > batch_size * self.MAX_FEATURE_PADDING_RATIO):
                yield inputs
                return
            padded_inputs = dict(inputs)
            padded_inputs['seq_lens'] = (list(inputs['seq_lens']) +
                                         [self.config.fixed_seq_len] *
                                         (padded_batch_size - batch_size))
            yield padded_inputs
            return

        padding_size = padded_batch_size - batch_size
        # Should not pad inputs if it would exceed the max supported number of tokens
        # maybe_get_cuda_graph will check this and fall back to eager if batch size is not in the supported list
        if len(inputs['input_ids']
               ) + padding_size > self.max_supported_num_tokens:
            yield inputs
            return

        # Only seq_lens is padded — that's all the attention metadata needs.
        # Token-shaped inputs (input_ids, position_ids, ...) are padded implicitly
        # by zero-filling the static buffer in `replay`.
        padded_inputs = dict(inputs)
        padded_inputs['seq_lens'] = list(
            inputs['seq_lens']) + [1] * padding_size

        yield padded_inputs

    def prepare_encoder_decoder_inputs(
        self,
        inputs: Dict[str, Any],
        key: EncoderKeyType,
        source_sequence_lengths: List[int],
    ) -> Dict[str, Any]:
        """Arrange runtime sequence metadata in capture-time slot order."""
        if not self.is_encoder_decoder:
            return inputs

        if not self.use_fixed_sequence_slots:
            prepared_inputs = dict(inputs)
            prepared_inputs[_ENCODER_SOURCE_SEQ_LENS] = list(
                source_sequence_lengths)
            return prepared_inputs

        sequence_lengths = inputs["seq_lens"]
        if (sequence_lengths[:len(source_sequence_lengths)]
                != source_sequence_lengths):
            raise ValueError("Encoder source sequence lengths must be the "
                             "unpadded prefix of graph sequence lengths.")

        source_to_slot = self._get_sequence_slot_mapping(key, sequence_lengths)
        if source_to_slot is None:
            raise ValueError(
                f"Encoder sequence lengths {sequence_lengths} are not "
                f"compatible with CUDA graph key {key}.")

        # Attention metadata follows physical slot order, while the packed
        # source tensors and the final returned output remain in request order.
        slot_sequence_lengths = [0] * len(sequence_lengths)
        for source_index, slot_index in enumerate(source_to_slot):
            slot_sequence_lengths[slot_index] = sequence_lengths[source_index]

        prepared_inputs = dict(inputs)
        prepared_inputs["seq_lens"] = slot_sequence_lengths
        prepared_inputs[_ENCODER_SOURCE_SEQ_LENS] = list(
            source_sequence_lengths)
        prepared_inputs[_ENCODER_SOURCE_TO_SLOT] = source_to_slot[:len(
            source_sequence_lengths)]
        return prepared_inputs

    def _resolve_graph_key(self, inputs: Dict[str,
                                              Any]) -> Optional[EncoderKeyType]:
        """The capture key `inputs` maps to, or None if no graph can serve it.

        Everything here is derived from `inputs` alone, so it is safe to ask
        before building attention metadata.
        """
        if not self.enabled or ExpertStatistic.should_record():
            return None

        if len(inputs['seq_lens']) not in self.supported_batch_sizes:
            return None

        key, is_padding_performed, is_padding_successful = self.get_graph_key(
            inputs)
        if self.is_encoder_decoder and key not in self.capture_keys:
            return None
        if (not self.padding_enabled and is_padding_performed) \
                or not is_padding_successful:
            return None
        return key

    def _captured_metadata_for_key(self, key: EncoderKeyType) -> Optional[Any]:
        """Graph-resident metadata for an already-resolved `key`, or None."""
        if key not in self.graph_metadata:
            return None
        # Token-path graph keys all alias the same host staging buffers, so
        # retire a prior graph's captured reads before the caller updates
        # them. Feature mode stages elsewhere and this is a no-op there.
        self.retire_staging()
        return self.graph_metadata[key]["attn_metadata"]

    def multi_item_graph_metadata(
        self, seq_lens: List[int]
    ) -> Tuple[Optional[Any], Optional[MultiItemEncoderKey]]:
        """Look up the captured plan for the rounded ordered request widths."""
        if not self.enabled or not self.config.multi_item_seq_lens:
            return None, None

        widths = tuple(seq_lens)
        if self.padding_enabled:
            widths = tuple(
                self._round_up(length, self.multi_item_bucket_widths)
                for length in widths)
        key = MultiItemEncoderKey(widths)
        if key not in self.graphs:
            return None, None
        return self.graph_metadata[key]["attn_metadata"], key

    def captured_graph_metadata(
        self,
        inputs: Dict[str, Any],
    ) -> Tuple[Optional[Any], Optional[EncoderKeyType]]:
        """Graph-resident metadata for `inputs`, if its key is already captured.

        Resolvable from `inputs` alone, so the runtime path can call this
        before building eager attention metadata that a graph hit would never
        read. Returns (None, None) on a miss, leaving the caller to build that
        metadata and take the full path.
        """
        key = self._resolve_graph_key(inputs)
        if key is None:
            return None, None
        graph_attn_metadata = self._captured_metadata_for_key(key)
        if graph_attn_metadata is None:
            return None, None
        return graph_attn_metadata, key

    @staticmethod
    def supports_metadata_type(metadata_cls: type) -> bool:
        """Whether encoder graphs can replay with this attention metadata type.

        Only TRTLLM attention qualifies: other backends (FlashInfer) keep
        per-batch planner state that breaks graph replay.
        """
        return issubclass(metadata_cls, TrtllmAttentionMetadata)

    def maybe_get_cuda_graph(
        self,
        inputs: Dict[str, Any],
        attn_metadata: Any,
    ) -> Tuple[Optional[Any], Optional[EncoderKeyType]]:
        """
        Decide whether the batch can use a CUDA graph.

        Returns (graph_attn_metadata, key) when a graph can be used, else
        (None, None). On graph hit, the returned `attn_metadata` is the
        graph-resident metadata whose `_seq_lens` is permanently aliased to
        a slice of the runner's pinned `seq_lens` buffer; per-replay seq_lens
        updates are pure CPU memcpys into that buffer (the H2D copy that
        feeds `_seq_lens_cuda` is captured inside the graph).
        """
        if not self.enabled:
            return None, None

        if not self.supports_metadata_type(type(attn_metadata)):
            logger.warning_once(
                "Encoder CUDA graph only supports TrtllmAttentionMetadata; "
                "falling back to eager.",
                key="encoder_cuda_graph_backend_warning")
            return None, None

        key = self._resolve_graph_key(inputs)
        if key is None:
            return None, None

        graph_attn_metadata = self._captured_metadata_for_key(key)
        if graph_attn_metadata is not None:
            return graph_attn_metadata, key

        # New key not yet captured. Only create graph metadata during explicit
        # startup warmup; unseen runtime keys fall back to eager execution.
        if not self._capture_allowed:
            return None, None

        if "multi_item_part_lens" in inputs:
            # Per-request scoring metadata cannot share captured graph state.
            logger.warning_once(
                "Encoder CUDA graph does not support multi-item scoring; "
                "falling back to eager.",
                key="encoder_cuda_graph_multi_item_scoring_warning")
            return None, None

        if attn_metadata.has_cross_sub_metadata:
            logger.warning_once(
                "Encoder CUDA graph does not support cross-attention metadata; "
                "falling back to eager.",
                key="encoder_cuda_graph_cross_attention_warning")
            return None, None

        # First sighting of this key: create graph-resident metadata and bind
        # it to stable pinned seq_lens storage for future replays.
        padded_batch_size = len(inputs['seq_lens'])
        padded_max_seq_len = key[2]
        graph_attn_metadata = attn_metadata.create_cuda_graph_metadata(
            padded_batch_size,
            False,
            0,
            self.cuda_graph_meta_buffers,
            encode_only=True,
        )
        assert graph_attn_metadata.is_cuda_graph
        claim_attention_metadata(graph_attn_metadata)

        # Lock FMHA kernel launch params to the padded max_seq_len so the
        # cubin + grid dims stay constant across replays for this key.
        graph_attn_metadata.max_context_q_len_override = padded_max_seq_len
        graph_attn_metadata.zero_fill_attention_output = (self.padding_enabled
                                                          and
                                                          not self.feature_mode)

        # Bind graph metadata to stable host seq_lens storage. The storage may
        # be pinned or pageable; only captured H2D copies require pinned memory.
        graph_attn_metadata.bind_encoder_cuda_graph_seq_lens(
            self.shared_static_tensors_cpu["seq_lens"], padded_batch_size)
        if self.use_fixed_sequence_slots:
            # CUDA graph replay keeps each request in its capture-time token
            # slot. Explicit boundaries let attention combine those fixed
            # offsets with the per-replay logical sequence lengths above.
            capture_offsets = self._get_capture_sequence_offsets(key)
            capture_offsets_cuda = torch.tensor(capture_offsets,
                                                dtype=torch.int32,
                                                device="cuda")
            graph_attn_metadata.cu_q_seqlens = capture_offsets_cuda
            graph_attn_metadata.cu_kv_seqlens = capture_offsets_cuda
        graph_attn_metadata.max_seq_len = self.config.max_seq_len
        graph_attn_metadata.request_ids = list(range(padded_batch_size))

        self.retire_staging()
        return graph_attn_metadata, key

    def _contains_nested_tensor(self, x: Any) -> bool:
        if isinstance(x, torch.Tensor):
            return x.is_nested
        if isinstance(x, dict):
            return any(self._contains_nested_tensor(v) for v in x.values())
        if isinstance(x, (list, tuple)):
            return any(self._contains_nested_tensor(v) for v in x)
        return False

    def needs_capture(self, key: EncoderGraphKey) -> bool:
        return self._capture_allowed and key not in self.graphs

    def _stage_inputs(self, key: EncoderKeyType, inputs: Dict[str,
                                                              Any]) -> None:
        """Stage input and position IDs for capture or replay."""
        padded_num_tokens = key[1]

        # Captured H2D nodes read pinned host buffers. In CC mode, where H2D
        # is not captured, stage directly into the graph-resident CUDA buffers.
        static_tensors = self.shared_static_tensors_cpu if self._capture_h2d_copy else self.shared_static_tensors

        if self.is_encoder_decoder and _ENCODER_SOURCE_TO_SLOT in inputs:
            self._stage_encoder_decoder_inputs(key, inputs, static_tensors)
            return

        input_ids = inputs["input_ids"]
        if isinstance(input_ids, list):
            actual_tokens = len(input_ids)
            static_tensors["input_ids"][:actual_tokens].copy_(
                torch.tensor(input_ids, dtype=torch.int32))
        elif isinstance(input_ids, torch.Tensor):
            actual_tokens = int(input_ids.shape[0])
            static_tensors["input_ids"][:actual_tokens].copy_(input_ids)
        else:
            raise TypeError(f"Unsupported input_ids type: {type(input_ids)}")
        static_tensors["input_ids"][actual_tokens:padded_num_tokens].fill_(0)

        # Auto-generate packed position IDs without allocating one concatenated
        # tensor, or copy caller-provided values into the stable staging buffer.
        staged_position_ids = static_tensors["position_ids"][0]
        position_ids = inputs.get("position_ids")
        if position_ids is None:
            offset = 0
            for seq_len in inputs["seq_lens"]:
                staged_position_ids[offset:offset + seq_len].copy_(
                    self._arange_max[:seq_len])
                offset += seq_len
        else:
            if isinstance(position_ids, list):
                staged_position_ids[:actual_tokens].copy_(
                    torch.tensor(position_ids, dtype=torch.int32))
            elif isinstance(position_ids, torch.Tensor):
                staged_position_ids[:actual_tokens].copy_(
                    position_ids.flatten())
            else:
                raise TypeError(
                    f"Unsupported position_ids type: {type(position_ids)}")
            offset = actual_tokens

        staged_position_ids[offset:padded_num_tokens].fill_(0)

        # Stage extra inputs for encode_only path
        self._stage_extra_inputs(key, inputs)

    def _stage_extra_inputs(self, key: EncoderKeyType,
                            inputs: Dict[str, Any]) -> None:
        """Copy user-declared extra model inputs into their device buffers.

        These copies are issued eagerly on the current stream, ahead of the
        replay, instead of being captured: callers may pass host or device
        tensors, and a captured H2D would push device tensors through a
        blocking D2H into the host shadow and back. Host sources are staged in
        the pinned shadow so the upload stays asynchronous; device sources copy
        D2D. The zero-filled tail covers the dummy requests ``pad_batch``
        appends (batch_size specs) and token padding within the bucket
        (num_tokens specs). ``encode()`` has already validated dtype/rank/shape,
        so a failure here means an internal contract break.
        """
        for spec in self.extra_input_specs:
            user_tensor = inputs[spec.name]
            sym, axis = self._extra_input_symbolic(spec)
            actual_len = int(user_tensor.shape[axis])
            padded_size = self._extra_input_padded_size(spec, key)
            if actual_len > padded_size:
                raise ValueError(
                    f"extra_model_inputs[{spec.name!r}]: tensor length "
                    f"{actual_len} along symbolic {sym!r} axis exceeds "
                    f"padded bucket size {padded_size}")
            pad_len = padded_size - actual_len
            device_buf = torch.narrow(self.shared_static_tensors[spec.name],
                                      axis, 0, padded_size)
            if user_tensor.is_cuda:
                torch.narrow(device_buf, axis, 0,
                             actual_len).copy_(user_tensor, non_blocking=True)
                if pad_len > 0:
                    torch.narrow(device_buf, axis, actual_len, pad_len).zero_()
            else:
                # Multi-item replays only need to retire this shadow's last upload.
                event = self._extra_input_h2d_events.get(spec.name)
                if event is not None:
                    wait_event(event)
                host_buf = torch.narrow(
                    self.shared_static_tensors_cpu[spec.name], axis, 0,
                    padded_size)
                torch.narrow(host_buf, axis, 0, actual_len).copy_(user_tensor)
                if pad_len > 0:
                    torch.narrow(host_buf, axis, actual_len, pad_len).zero_()
                device_buf.copy_(host_buf, non_blocking=True)
                if event is not None:
                    event.record(torch.cuda.current_stream(device_buf.device))

    def _stage_encoder_decoder_inputs(
        self,
        key: EncoderKeyType,
        inputs: Dict[str, Any],
        static_tensors: Dict[str, torch.Tensor],
    ) -> None:
        """Scatter packed request inputs into fixed capture-time slots."""
        source_sequence_lengths = inputs[_ENCODER_SOURCE_SEQ_LENS]
        source_to_slot = inputs[_ENCODER_SOURCE_TO_SLOT]

        input_ids = inputs["input_ids"]
        if isinstance(input_ids, list):
            source_input_ids = torch.tensor(input_ids, dtype=torch.int32)
        elif isinstance(input_ids, torch.Tensor):
            source_input_ids = input_ids
        else:
            raise TypeError(f"Unsupported input_ids type: {type(input_ids)}")

        actual_num_tokens = sum(source_sequence_lengths)
        if int(source_input_ids.shape[0]) != actual_num_tokens:
            raise ValueError(
                "Packed encoder input IDs must match source sequence lengths.")

        position_ids = inputs.get("position_ids")
        if isinstance(position_ids, list):
            source_position_ids = torch.tensor(position_ids, dtype=torch.int32)
        elif isinstance(position_ids, torch.Tensor):
            source_position_ids = position_ids.flatten()
        elif position_ids is None:
            source_position_ids = None
        else:
            raise TypeError(
                f"Unsupported position_ids type: {type(position_ids)}")
        if (source_position_ids is not None
                and int(source_position_ids.shape[0]) != actual_num_tokens):
            raise ValueError("Packed encoder position IDs must match source "
                             "sequence lengths.")

        static_tensors["input_ids"][:key[1]].zero_()
        static_tensors["position_ids"][:, :key[1]].zero_()

        capture_offsets = self._get_capture_sequence_offsets(key)

        source_offset = 0
        for source_index, sequence_length in enumerate(source_sequence_lengths):
            slot_index = source_to_slot[source_index]
            destination_offset = capture_offsets[slot_index]
            source_slice = slice(source_offset, source_offset + sequence_length)
            destination_slice = slice(destination_offset,
                                      destination_offset + sequence_length)
            static_tensors["input_ids"][destination_slice].copy_(
                source_input_ids[source_slice])
            if source_position_ids is None:
                static_tensors["position_ids"][0, destination_slice].copy_(
                    self._arange_max[:sequence_length])
            else:
                static_tensors["position_ids"][0, destination_slice].copy_(
                    source_position_ids[source_slice])
            source_offset += sequence_length

    def restore_encoder_decoder_output(
        self,
        key: EncoderKeyType,
        output: torch.Tensor,
        inputs: Dict[str, Any],
    ) -> torch.Tensor:
        """Compact fixed-slot graph output back into request order."""
        source_sequence_lengths = inputs[_ENCODER_SOURCE_SEQ_LENS]
        if _ENCODER_SOURCE_TO_SLOT not in inputs:
            return output[:sum(source_sequence_lengths)].clone()

        source_to_slot = inputs[_ENCODER_SOURCE_TO_SLOT]

        capture_offsets = self._get_capture_sequence_offsets(key)

        output_slices = []
        for source_index, sequence_length in enumerate(source_sequence_lengths):
            source_offset = capture_offsets[source_to_slot[source_index]]
            output_slices.append(output[source_offset:source_offset +
                                        sequence_length])
        return torch.cat(output_slices, dim=0)

    @record_workflow_scope("trtllm::cuda_graph_capture",
                           metadata_factory=_encoder_capture_workflow_metadata)
    def capture(
        self,
        key: EncoderGraphKey,
        forward_fn: Callable[[Dict[str, Any]], Any],
        inputs: Dict[str, Any],
    ) -> Any:
        """Warm up and/or capture the forward pass for a graph key."""
        if isinstance(key, MultiItemEncoderKey):
            # EncoderRunner has already staged the packed tokens and bound the
            # fixed FlashInfer sequence layout.
            capture_inputs, capture_h2d = inputs, None
            if self.extra_input_specs:
                capture_inputs = {
                    **inputs,
                    **self._extra_input_views(key.bucket_shape)
                }
        elif self.feature_mode:
            capture_inputs, capture_h2d = self._prepare_feature_capture(
                key, inputs)
        else:
            capture_inputs, capture_h2d = self._prepare_token_capture(
                key, inputs)

        output = None
        with with_multi_stream(True), piecewise_cuda_graph(False):
            # Warmup runs required by CUDA graph semantics. See
            # https://pytorch.org/docs/stable/notes/cuda.html#cuda-graph-semantics
            # Warmups initialize PyTorch and attention metadata state, and
            # resize the shared attention workspace before any graph is captured.
            # The warmup pass must not build a graph; its caller consumes the
            # eager output directly.
            for _ in range(self.WARMUP_STEPS):
                if self.is_warmup_only:
                    output = forward_fn(capture_inputs)
                else:
                    with discard_nccl_window_tensor_outputs(capture_inputs):
                        output = forward_fn(capture_inputs)

            if isinstance(key, MultiItemEncoderKey):
                fallback = _multi_item_output_fallback(key, output,
                                                       capture_inputs)
                if fallback is not None:
                    return fallback
                attn_metadata = capture_inputs["attn_metadata"]
                if not attn_metadata.can_capture_multi_item_cuda_graph():
                    return MultiItemCaptureSkip.LAYOUT

            metadata = {"attn_metadata": capture_inputs["attn_metadata"]}
            if self.is_warmup_only:
                if not isinstance(key, MultiItemEncoderKey):
                    self.graph_metadata[key] = metadata
                return output

            graph = torch.cuda.CUDAGraph()
            # Do not keep the eager result live from this runner across graph
            # setup/capture; release its reference before entering.
            output = None
            created_pool = self.memory_pool is None
            graph_pool = (torch.cuda.graph_pool_handle()
                          if created_pool else self.memory_pool)
            with nccl_window_graph_capture(graph,
                                           graph_pool,
                                           stream=self._get_capture_stream(),
                                           capture_error_mode="thread_local"):
                with discard_nccl_window_tensor_outputs(capture_inputs):
                    if capture_h2d is not None:
                        capture_h2d()
                    output = forward_fn(capture_inputs)

        retained = False
        try:
            if isinstance(key, MultiItemEncoderKey):
                if _multi_item_output_fallback(key, output,
                                               capture_inputs) is not None:
                    return MultiItemCaptureSkip.LAYOUT
            elif self._contains_nested_tensor(output):
                raise TypeError(
                    "Encoder CUDA graph does not support nested tensor outputs. "
                    "Disable encoder CUDA graphs for models with ragged outputs."
                )
            graph_output = make_weak_ref(output)
            adopted_pool = graph.pool()
            retained = True
        finally:
            # A rejected layout must release the same resources as a failed capture.
            if not retained:
                graph.reset()
                if created_pool and not self.graphs:
                    abandon_nccl_window_graph_owner(graph_pool)
        self.graph_metadata[key] = metadata
        self.graph_outputs[key] = graph_output
        self.graphs[key] = graph
        self.memory_pool = adopted_pool
        return graph_output

    def _prepare_token_capture(
        self,
        key: EncoderKeyType,
        inputs: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Optional[Callable[[], None]]]:
        """Capture setup for the packed-token mode.

        Returns the capture inputs and, in pinned mode, a callable replaying
        the input H2D inside the capture region so that graph replay re-issues
        it from the pinned static buffer without an eager driver call.
        """
        padded_num_tokens = key[1]

        sliced_static_tensors = {
            "input_ids":
            self.shared_static_tensors["input_ids"][:padded_num_tokens],
            "position_ids":
            self.shared_static_tensors["position_ids"][:, :padded_num_tokens],
        }
        sliced_static_tensors_cpu = {
            "input_ids":
            self.shared_static_tensors_cpu["input_ids"][:padded_num_tokens],
            "position_ids":
            self.shared_static_tensors_cpu["position_ids"]
            [:, :padded_num_tokens],
        }
        capture_inputs = dict(inputs)
        capture_inputs.update(sliced_static_tensors)
        capture_inputs.update(self._extra_input_views(key))
        attn_md = capture_inputs["attn_metadata"]

        def copy_inputs() -> None:
            """Refill the captured device token inputs from their host mirrors."""
            capture_inputs["input_ids"].copy_(
                sliced_static_tensors_cpu["input_ids"], non_blocking=True)
            capture_inputs["position_ids"].copy_(
                sliced_static_tensors_cpu["position_ids"], non_blocking=True)

        # Warmup must see the same runtime data as capture. In particular,
        # graph metadata initializes _seq_lens_cuda to ones, while
        # prepare_encoder_cuda_graph_replay updates its stable host buffer.
        # Populate every device input before warmup so packed-token counts and
        # sequence boundaries are consistent.
        self._stage_inputs(key, inputs)
        if self._capture_h2d_copy:
            copy_inputs()
        attn_md._seq_lens_cuda.copy_(attn_md._seq_lens, non_blocking=True)
        torch.cuda.current_stream().synchronize()

        if not self._capture_h2d_copy:
            return capture_inputs, None

        def capture_h2d() -> None:
            """Stage this replay's token inputs and sequence lengths onto the device.

            Returned to the caller so the copies are issued per replay, outside
            the captured graph, rather than being baked into it.
            """
            copy_inputs()
            attn_md._seq_lens_cuda.copy_(attn_md._seq_lens, non_blocking=True)

        return capture_inputs, capture_h2d

    def _prepare_feature_capture(
        self,
        key: EncoderKeyType,
        inputs: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Optional[Callable[[], None]]]:
        """Capture setup for the fixed-shape feature mode.

        The capture region receives the static device feature buffer sliced to
        the padded batch size, and never captures the input H2D: mirrors are
        pooled across buckets rather than owned per bucket
        (`FEATURE_MIRROR_SLOTS` of them, rotated), and consecutive encoder
        batches can be enqueued back-to-back, so a captured H2D would read a
        mirror at replay-execution time, after the host had already rotated
        back onto it. The eager H2D in `_replay_features` is stream-ordered
        and guarded by per-mirror events instead.
        """
        padded_batch_size, _, _ = key

        capture_inputs = dict(inputs)
        capture_inputs["input_features"] = (
            self.shared_static_tensors["input_features"][:padded_batch_size])

        # Feature-mode seq_lens never change for this key: populate the
        # metadata's device seq_lens once, eagerly, instead of capturing the
        # H2D like the token path does per replay.
        attn_md = capture_inputs["attn_metadata"]
        attn_md._seq_lens_cuda.copy_(attn_md._seq_lens, non_blocking=True)

        return capture_inputs, None

    def retire_staging(self) -> None:
        """Wait until a prior replay no longer reads shared staging buffers."""
        if self._staging_retirement_event is not None:
            wait_event(self._staging_retirement_event)
            self._staging_retirement_event = None

    def _replay_features(
        self,
        key: EncoderKeyType,
        inputs: Dict[str, Any],
    ) -> Any:
        """Replay path for the fixed-shape feature mode."""
        stored_meta = self.graph_metadata[key]
        assert inputs["attn_metadata"] is stored_meta["attn_metadata"]

        padded_batch_size, _, _ = key
        features = inputs["input_features"]

        slot = self._feature_mirror_slot
        self._feature_mirror_slot = (slot + 1) % self.FEATURE_MIRROR_SLOTS

        # Wait only for the H2D that last read *this* mirror. With two slots
        # that copy was issued two batches ago, so this is normally already
        # satisfied and the host proceeds straight to the fill.
        self._feature_h2d_events[slot].synchronize()

        # Per-request CPU tensors straight from the requests — one copy into
        # the host mirror, no intermediate packing.
        mirror = self._feature_mirrors[slot]
        rows = 0
        for f in features:
            n = int(f.shape[0])
            mirror[rows:rows + n].copy_(f)
            rows += n
        if rows < padded_batch_size:
            mirror[rows:padded_batch_size].zero_()

        # Eager, stream-ordered H2D: runs after any previously enqueued replay
        # on this stream, so it cannot race an in-flight graph reading the
        # single device buffer. Keeping it on this stream is load-bearing.
        self.shared_static_tensors["input_features"][:padded_batch_size].copy_(
            mirror[:padded_batch_size], non_blocking=True)
        self._feature_h2d_events[slot].record()

        self.graphs[key].replay()
        self.num_feature_replays += 1
        return self.graph_outputs[key]

    @record_workflow_scope("trtllm::cuda_graph_replay",
                           metadata_factory=_encoder_replay_workflow_metadata)
    def replay(
        self,
        key: EncoderGraphKey,
        inputs: Dict[str, Any],
    ) -> Any:
        """Replay a captured graph with current inputs."""
        if isinstance(key, MultiItemEncoderKey):
            if self.extra_input_specs:
                self._stage_extra_inputs(key.bucket_shape,
                                         inputs["model_inputs"])
            self.graphs[key].replay()
            return self.graph_outputs[key]

        if self.feature_mode:
            # Feature mode stages through its own double-buffered pinned
            # mirrors and guards them with per-mirror events; `retire_staging`
            # covers the token path's shared host staging buffers, which
            # feature mode does not touch.
            return self._replay_features(key, inputs)

        self.retire_staging()

        stored_meta = self.graph_metadata[key]
        assert inputs["attn_metadata"] is stored_meta["attn_metadata"]

        self._stage_inputs(key, inputs)

        if not self._capture_h2d_copy:
            stored_meta["attn_metadata"]._seq_lens_cuda.copy_(
                stored_meta["attn_metadata"]._seq_lens, non_blocking=True)

        return self._replay_staged(key)

    def _replay_staged(self, key: EncoderGraphKey) -> Any:
        self.graphs[key].replay()
        self._staging_retirement_event = host_completion_event("result")
        self._staging_retirement_event.record(torch.cuda.current_stream())

        return self.graph_outputs[key]

    def get_graph_pool(self):
        return self.memory_pool

    def clear(self, *, release_nccl_window_owners: bool = True):
        graph_pool = self.memory_pool
        # Device logits can return before the graph and its input uploads retire.
        if any(isinstance(key, MultiItemEncoderKey) for key in self.graphs):
            torch.cuda.synchronize(
                self.shared_static_tensors["input_ids"].device)
        CUDAGraphRunner._drop_retired_block_offset_copies(self.graph_metadata)
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self.graph_outputs.clear()
        with release_guard():
            self.graph_metadata.clear()
        meta_buffers = getattr(self, "cuda_graph_meta_buffers", None)
        if meta_buffers is not None and meta_buffers is not get_memory_buffers(
        ):
            meta_buffers.clear_all()
        del self.memory_pool
        self.memory_pool = None
        if graph_pool is not None:
            if release_nccl_window_owners:
                release_nccl_window_graph_owner(graph_pool)
            else:
                retire_memory_buffers_for_pool(graph_pool)
        torch.cuda.empty_cache()
