# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoder CUDA graph capture and replay state."""

import contextlib
import functools
import os
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Protocol

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.compilation.piecewise_optimizer import PiecewiseRunner
from tensorrt_llm._torch.compilation.utils import capture_piecewise_cuda_graph
from tensorrt_llm._torch.memory_buffer_utils import with_shared_pool
from tensorrt_llm._torch.models.modeling_utils import timing_metric
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import moe_comm_serving_timeouts
from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
    BaseMoeLoadBalancer,
    MoeLoadBalancer,
    MoeLoadBalancerIterContext,
)
from tensorrt_llm._torch.nccl_utils import NcclForwardSync
from tensorrt_llm._torch.nccl_window_tensor_scope import discard_nccl_window_tensor_outputs
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import BreakableCUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.config_utils import is_decode_only
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import (
    CUDAGraphRunner,
    DSparkCUDAGraphRunner,
    GraphVariant,
    KeyType,
    sampling_variant,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, get_draft_token_length
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    BaseResourceManager,
    KVCacheManager,
    ResourceManager,
    ResourceManagerType,
    cache_keeps_recurrent_state,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import runtime_hooks_of
from tensorrt_llm._torch.pyexecutor.sampler import SampleStateTensors
from tensorrt_llm._torch.pyexecutor.sampler.sampler_common import SampleType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import RemoteTailPhase
from tensorrt_llm._torch.pyexecutor.steady_graph import SteadyStage
from tensorrt_llm._torch.speculative import (
    SpecMetadata,
    prepare_attn_metadata_for_draft_replay,
    restore_attn_metadata_after_draft_replay,
)
from tensorrt_llm._torch.speculative.utils import get_static_draft_len
from tensorrt_llm._torch.utils import get_per_request_prefill_cuda_graph_flag
from tensorrt_llm.inputs.multimodal import _has_mm_payload_keys
from tensorrt_llm.llmapi.llm_args import BaseSparseAttentionConfig, PrefillCudaGraphBackend
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ...lora import LoraParamBuilder
from ..common import get_top_level_model, prepare_multimodal_indices
from .config import DecoderRunnerConfig
from .dummy_requests import DummyRequestFactory
from .inputs import DecoderInputPreparer
from .locality_domain import locality_domain_forkjoin_enabled
from .metadata import (
    DecoderMetadata,
    resolve_mamba_metadata_cls,
    supports_advanced_draft_sampling,
    supports_temperature_only_graphs,
)
from .warmup import WarmupAgreement

if TYPE_CHECKING:
    from tensorrt_llm._torch.modules.fla.gdn_metadata import GDNMambaMetadata
    from tensorrt_llm._torch.modules.fla.inforward_snapshot import InforwardSnapshotHost
    from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod

# Context requests per warmup batch whose breakable prefill graph breaks get
# CUDA graphs; the short prefill iterations these graphs speed up rarely
# schedule more, and their breaks run eagerly.
_BREAK_GRAPH_NUM_CONTEXTS = (1, 2)


def _steady_program(model: torch.nn.Module) -> bool:
    """Only the stock V4.1 DSpark path manages its sampling state outside Torch replay."""
    if type(model).__module__ != "tensorrt_llm._torch.models.modeling_deepseekv41":
        return False
    from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41ForCausalLM
    from tensorrt_llm._torch.models.modeling_dspark_v41 import DSv41DSparkForCausalLM
    from tensorrt_llm._torch.pyexecutor.forward_hot_reload import ADAPTER_ENV
    from tensorrt_llm._torch.speculative.dspark_v41 import DSv41DSparkWorker

    return (
        type(model) is DeepseekV41ForCausalLM
        and type(getattr(model, "draft_model", None)) is DSv41DSparkForCausalLM
        and type(getattr(model, "spec_worker", None)) is DSv41DSparkWorker
        and not os.environ.get(ADAPTER_ENV)
    )


def _has_native_forward(module: torch.nn.Module) -> bool:
    """Accept the class method, including the eager NCCL window scope around it."""
    if "forward" not in vars(module):
        return True
    from tensorrt_llm._torch import nccl_window_tensor_scope

    forward = vars(module)["forward"]
    if isinstance(forward, types.FunctionType) and forward.__globals__ is vars(
        nccl_window_tensor_scope
    ):
        forward = getattr(forward, "__wrapped__", None)
    return (
        isinstance(forward, types.MethodType)
        and forward.__self__ is module
        and forward.__func__ is type(module).forward
    )


def _allow_steady_capture(model: torch.nn.Module, metadata: AttentionMetadata) -> bool:
    # Raw graph launches bypass Torch's per-replay generator updates. A custom
    # forward or hook may use a generator even if it inherits the Engram hook.
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata

    if type(metadata) is not CSA2TrtllmMetadata or not _steady_program(model):
        return False
    hooks = torch.nn.modules.module
    if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        return False
    return all(
        _has_native_forward(module) and not module._forward_hooks and not module._forward_pre_hooks
        for module in model.modules()
    )


def _skip_warmup_pass_requested() -> bool:
    """Whether TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1 asks to capture without the warmup-only pass."""
    return os.environ.get("TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS", "0") == "1"


def _skip_capture_warmup_requested() -> bool:
    """Whether TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGER_FWD=1 asks the capture pass to capture each
    shape without an eager forward of it first.

    Raises:
        ValueError: TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1 is set as well. The two switches are
            alternatives, so at most one of them may be set.
    """
    requested = os.environ.get("TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGER_FWD", "0") == "1"
    if requested and _skip_warmup_pass_requested():
        raise ValueError(
            "TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGER_FWD=1 and TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1 "
            "cannot be set together: the first keeps the warmup-only pass and skips the eager "
            "forward before each decode CUDA graph capture, the second skips the warmup-only pass. "
            "Unset one of them."
        )
    return requested


def _qsa_plan_drops() -> int:
    """How many times the QSA PrimTS sparse core has dropped its prepared plans (``plan_drops``)."""
    from tensorrt_llm._torch.attention.backends.sparse.qsa.prims_ts_core import plan_drops

    return plan_drops()


def _make_single_token_context_graph_batch(
    scheduled_requests: ScheduledRequests,
    is_multimodal_decode_compatible: Callable[[LlmRequest], bool] | None = None,
) -> tuple[ScheduledRequests, frozenset[int]]:
    """Build a decode-shaped graph candidate for final one-token contexts.

    Multimodal rows remain fail-closed unless the engine proves that their one
    remaining prompt token is representable by the existing decode provider.
    """
    if scheduled_requests.num_context_requests == 0:
        return scheduled_requests, frozenset()

    context_requests = scheduled_requests.context_requests_last_chunk
    if scheduled_requests.encoder_requests or scheduled_requests.context_requests_chunking:
        return scheduled_requests, frozenset()

    for request in context_requests:
        if (
            request.context_chunk_size != 1
            or request.context_remaining_length != 1
            or request.context_current_position + 1 != request.py_prompt_len
            or request.py_beam_width != 1
            or get_draft_token_length(request) > 0
            or request.is_context_only_request
            or request.is_generation_only_request
            or request.py_disaggregated_params is not None
            or request.py_mm_encoder_event is not None
            # A decode row embeds the placeholder id, not the supplied row.
            or (
                request.py_prompt_embeds is not None
                and request.py_prompt_embeds.covers(request.context_current_position)
            )
            or (
                request.py_multimodal_data is not None
                and (
                    is_multimodal_decode_compatible is None
                    or not is_multimodal_decode_compatible(request)
                )
            )
        ):
            return scheduled_requests, frozenset()

    for request in scheduled_requests.generation_requests:
        if (
            request.py_beam_width != 1
            or get_draft_token_length(request) > 0
            or request.py_disaggregated_params is not None
        ):
            return scheduled_requests, frozenset()

    graph_batch = ScheduledRequests()
    graph_batch.generation_requests = list(context_requests) + list(
        scheduled_requests.generation_requests
    )
    graph_batch.paused_requests = list(scheduled_requests.paused_requests)
    promoted_context_request_ids = frozenset(request.py_request_id for request in context_requests)
    return graph_batch, promoted_context_request_ids


def _variant_capture_passes(
    max_seq_len_list: list[int],
    graph_variants: tuple[GraphVariant, ...],
    batch_size: int,
    draft_len: int,
) -> list[tuple[int, tuple[int, ...]]]:
    """(warm-up length, value of every graph variant) passes of one graph shape.

    Every value of every variant is captured at every warm-up length, except
    for a variant that ties its values to the lengths (``capture_passes``),
    which has to be the first one.
    """
    passes: list[tuple[int, tuple[int, ...]]] = [(length, ()) for length in max_seq_len_list]
    for index, variant in enumerate(graph_variants):
        values = variant.values(batch_size, draft_len)
        if variant.capture_passes is not None:
            assert index == 0, f"graph variant {variant.name} ties values to warm-up lengths"
            passes = [
                (length, (value,))
                for length, value in variant.capture_passes(max_seq_len_list, values)
            ]
        else:
            passes = [
                (length, settled + (value,)) for length, settled in passes for value in values
            ]
    return passes


def compute_dynamic_draft_len_mapping(config: DecoderRunnerConfig) -> dict[int, int] | None:
    """Compute graph_bs → draft_len mapping for dynamic draft length feature.

    Example: draft_len_schedule = {4:4, 8:2, 32:1}, cuda_graph_batch_sizes = [1,2,3,4,5,6,7,8,16,24,32,64]
    - Batch sizes 1-4:   use draft_len=4 (up to key 4)
    - Batch sizes 5-8:   use draft_len=2 (up to key 8)
    - Batch sizes 9-32:  use draft_len=1 (up to key 32)
    - Batch sizes 33+:   use draft_len=0 (implicit, speculation disabled)

    Returns: {1:4, 2:4, 3:4, 4:4, 5:2, 6:2, 7:2, 8:2, 16:1, 24:1, 32:1, 64:0}
    """
    # Dynamic draft length for CUDA graphs is only supported for one-model path
    if (
        not config.spec_config
        or not config.spec_config.draft_len_schedule
        or not config.spec_config.spec_dec_mode.support_dynamic_draft_len()
    ):
        return None

    schedule = config.spec_config.draft_len_schedule
    schedule_keys = list(schedule.keys())

    mapping = {}
    key_idx = 0
    for graph_bs in config.cuda_graph_batch_sizes:
        while key_idx < len(schedule_keys) and schedule_keys[key_idx] < graph_bs:
            key_idx += 1
        if key_idx < len(schedule_keys):
            draft_len = schedule[schedule_keys[key_idx]]
        else:
            draft_len = 0
        mapping[graph_bs] = draft_len
    return mapping


class GraphSelection(NamedTuple):
    """The graph a batch runs as, and the metadata that graph was captured with."""

    key: KeyType | None
    attn_metadata: AttentionMetadata | None
    spec_metadata: SpecMetadata | None
    use_lora_graph: bool


class ForwardWarmup(Protocol):
    """Run one dummy scheduled pass through the runner's forward.

    ``trtllm_gen_jit_warmup`` marks the pass as the TRTLLM-Gen FMHA JIT warmup.
    """

    def __call__(
        self,
        batch: ScheduledRequests,
        resource_manager: ResourceManager,
        *,
        enable_spec_decode: bool,
        runtime_draft_len: int,
        trtllm_gen_jit_warmup: bool = False,
    ) -> Any: ...


class DecoderCudaGraphs:
    """Owns the decoder's CUDA graph runners and captures their graphs.

    A model family that prepares capture batches differently, or captures
    shapes beyond the generation ones, overrides ``_prepare_capture_batch``
    and ``_capture_additional_cuda_graphs``. One whose capture relies on the
    warmup-only pass sets ``supports_single_pass_capture`` to False.
    """

    # Whether a warmup batch already ran an in-forward Mamba snapshot split (its Triton copy kernels compiled).
    _inforward_split_warmed: bool = False
    # Whether TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1 may capture these graphs in one pass.
    supports_single_pass_capture: ClassVar[bool] = True
    # Whether TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGER_FWD=1 asks both executors' capture passes
    # to skip their eager forwards; read once at construction.
    skip_capture_warmup_requested: bool = False
    # The MoE load balancer whose before_capture hook runs between the warmup's two passes
    # (warmup_and_capture); None without one.
    _moe_load_balancer: BaseMoeLoadBalancer | None = None

    def __init__(
        self,
        *,
        cuda_graph_runner: CUDAGraphRunner,
        breakable_cuda_graph_runner: BreakableCUDAGraphRunner | None,
        config: DecoderRunnerConfig,
        mapping: Mapping,
        model: torch.nn.Module,
        sparse_attention_config: BaseSparseAttentionConfig | None,
        metrics: dict[str, float],
        dummy_requests: DummyRequestFactory,
        agreement: WarmupAgreement,
        metadata: DecoderMetadata,
        get_runtime_tokens_per_gen_step: Callable[[int], int],
        dynamic_draft_len_mapping: dict[int, int] | None,
        lora: LoraParamBuilder,
        forward_warmup: ForwardWarmup,
        torch_compile_bypass: Callable[[], contextlib.AbstractContextManager[None]],
        context_promotion_supported: bool,
        warmup_inputs: torch.Tensor | None = None,
        inputs: DecoderInputPreparer | None = None,
        moe_load_balancer: BaseMoeLoadBalancer | None = None,
        on_discard_graphs: Callable[[], None] | None = None,
    ) -> None:
        self.cuda_graph_runner = cuda_graph_runner
        self._moe_load_balancer = moe_load_balancer
        self._inputs = inputs
        self._on_discard_graphs = on_discard_graphs
        self.breakable_cuda_graph_runner = breakable_cuda_graph_runner
        self._config = config
        self.mapping = mapping
        self._nccl_forward_sync = NcclForwardSync()
        self.model = model
        # Decide before the input preparer warms the optional staging variants.
        if _steady_program(model):
            cuda_graph_runner.steady_program = (
                config.steady_decode_prepare and not config.guided_decoding_enabled
            )
        self.sparse_attention_config = sparse_attention_config
        self._metrics = metrics
        self._dummy_requests = dummy_requests
        self._agreement = agreement
        self._metadata = metadata
        self.get_runtime_tokens_per_gen_step = get_runtime_tokens_per_gen_step
        self._dynamic_draft_len_mapping = dynamic_draft_len_mapping
        self._lora = lora
        # How many of this rank's tuned tactics the ranks' agreement after the warmup-only
        # pass changed.
        self._retuned_tactics = 0
        # Whether the warmup-only pass agrees on the tactics it tunes after each shape, for a
        # capture pass that may run without eager forwards.
        self._agree_tactics_per_shape = False
        self._forward_warmup = forward_warmup
        self._warmup_inputs = warmup_inputs
        self._torch_compile_bypass = torch_compile_bypass
        # Promoted context rows carry no per-sequence extra model inputs.
        self._context_promotion_supported = context_promotion_supported
        self._force_lora_graph_for_capture: bool | None = None
        self._inforward_split_warmed = False
        # The one-engine sampling variants captured when cuda_graph_config.sampling_variants lists them.
        self._sampling_variants: frozenset[str] | None = None
        self._capturing_in_one_pass = False
        self._lora_cache_handoff: Callable[[], None] | None = None
        # Raises when TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1 is set too, before any warmup runs.
        self.skip_capture_warmup_requested = _skip_capture_warmup_requested()

    def forward_discarded_warmup(
        self,
        batch: ScheduledRequests,
        resource_manager: ResourceManager,
        *,
        enable_spec_decode: bool,
        runtime_draft_len: int,
    ) -> None:
        """Release eager warmup outputs after their last consumer."""
        # Dummy requests can be host-only; the persistent input buffer opens
        # the native scope before forward creates NCCL window tensors.
        with discard_nccl_window_tensor_outputs((self._warmup_inputs, batch)):
            self._forward_warmup(
                batch,
                resource_manager,
                enable_spec_decode=enable_spec_decode,
                runtime_draft_len=runtime_draft_len,
            )
            if self._lora_cache_handoff is not None:
                self._lora_cache_handoff()

    @property
    def force_lora_graph_for_capture(self) -> bool | None:
        return self._force_lora_graph_for_capture

    @property
    def enabled(self) -> bool:
        """Return whether generation batches may run as CUDA graphs."""
        return self.cuda_graph_runner.enabled

    def register_sample_type_resolver(self, resolver: Callable | None) -> None:
        """Register how a batch maps to its sampling tier, for the graph key."""
        self.cuda_graph_runner.register_sample_type_resolver(resolver)

    def pad_batch(
        self,
        scheduled_requests: ScheduledRequests,
        resource_manager: ResourceManager,
        runtime_draft_len: int,
        sampling_mode: int | None = None,
    ) -> contextlib.AbstractContextManager[ScheduledRequests]:
        """Pad ``scheduled_requests`` with dummy rows up to a captured batch size."""
        return self.cuda_graph_runner.pad_batch(
            scheduled_requests, resource_manager, runtime_draft_len, sampling_mode
        )

    def select(
        self,
        padded_requests: ScheduledRequests,
        resource_manager: ResourceManager,
        *,
        enable_spec_decode: bool,
        attn_metadata: AttentionMetadata,
        spec_metadata: SpecMetadata | None,
        draft_tokens_cuda: torch.Tensor | None,
        new_tensors_device: SampleStateTensors | None,
        spec_resource_manager: BaseResourceManager | None,
        promoted_context_request_ids: frozenset[int],
    ) -> GraphSelection:
        """Pick the graph for ``padded_requests``; the key is None to run eagerly."""
        peft_cache_data_type = None
        if self._lora.cuda_graph_manager is not None:
            peft_cache_manager = resource_manager.get_resource_manager(
                ResourceManagerType.PEFT_CACHE_MANAGER
            )
            peft_cache_data_type = peft_cache_manager.data_type

        use_lora_graph = self.use_lora_cuda_graph(padded_requests)
        graph_attn_metadata, graph_spec_metadata, key = self.cuda_graph_runner.maybe_get_cuda_graph(
            padded_requests,
            enable_spec_decode=enable_spec_decode,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_tokens_cuda=draft_tokens_cuda,
            new_tensors_device=new_tensors_device,
            spec_resource_manager=spec_resource_manager,
            promoted_context_request_ids=promoted_context_request_ids,
            peft_cache_data_type=peft_cache_data_type,
            use_lora_graph=use_lora_graph,
        )
        return GraphSelection(key, graph_attn_metadata, graph_spec_metadata, use_lora_graph)

    def attention_dp_execution_batch(
        self, scheduled_requests: ScheduledRequests, runtime_draft_len: int = 0
    ) -> ScheduledRequests:
        """Give a phase-idle rank its retained graph row without admitting work."""
        if not scheduled_requests.is_attention_dp_phase_idle:
            return scheduled_requests
        if scheduled_requests.batch_size or scheduled_requests.encoder_requests:
            raise ValueError("An attention-DP phase-idle batch must be semantically empty")
        dummy = self.cuda_graph_runner.padding_dummy_requests.get(runtime_draft_len)
        if dummy is None:
            raise RuntimeError(
                f"The retained attention-DP execution row for draft length {runtime_draft_len} "
                "is missing"
            )
        execution_requests = ScheduledRequests()
        execution_requests.attention_dp_phase = scheduled_requests.attention_dp_phase
        execution_requests.is_attention_dp_phase_idle = True
        execution_requests.generation_requests = [dummy]
        return execution_requests

    def captures_model_body(self, key: KeyType | None) -> bool:
        """Return whether an eager pass records the model body into a breakable graph."""
        breakable_runner = self.breakable_cuda_graph_runner
        return key is None and breakable_runner is not None and breakable_runner.is_capturing

    def reset_padding_dummies(self) -> None:
        """Drop padding dummies that belong to an earlier KV cache manager."""
        self.cuda_graph_runner.reset_padding_dummies()

    def preallocate_padding_dummies(self, resource_manager: ResourceManager) -> None:
        """Allocate the padding dummies while the KV cache is still empty."""
        self.cuda_graph_runner.preallocate_padding_dummies(resource_manager)

    def warmup_and_capture(
        self,
        resource_manager: ResourceManager,
        *,
        allow_single_pass: bool = False,
        warm_up_before_capture: bool = True,
    ) -> None:
        """Warm up every graph shape, then capture them all.

        Attention kernels can switch implementations at smaller batch sizes and
        require a larger workspace, so the first pass grows the workspace to
        its maximum size. The second pass captures each shape without resizing
        the workspace. It runs one more eager forward of the shape first when
        ``warm_up_before_capture`` asks for it on any rank of the forward group,
        or when the first pass did not run every kernel the capture does. Without
        it, the first pass runs a shape again when the ranks' agreement on the
        tactics the shape tuned changed them, so it has run the tactics the capture
        will. ``allow_single_pass`` lets ``TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1`` try
        one pass first.
        """
        with self.cuda_graph_runner.allow_capture():
            if not (allow_single_pass and self._capture_in_one_pass(resource_manager)):
                self.cuda_graph_runner.is_warmup_only = True
                self._retuned_tactics = 0
                # The capture pass may run without the eager forwards only when no rank of the
                # forward group asks for them or needs them: in the AutoTuner's tuning mode
                # (LoRA CUDA graphs), the warmup-only pass selects some kernels only tuning
                # selects (CuTe DSL MLA decode below its batch floor). The ranks decide before
                # the warmup-only pass because its per-shape tactic agreement is collective, and
                # a skip needs every rank to take part in it or none.
                may_skip = self._agree_skip_capture_warmup(
                    not (warm_up_before_capture or self._autotunes_lora()), with_mxfp8_tuning=True
                )
                self._agree_tactics_per_shape = may_skip
                qsa_plan_drops = _qsa_plan_drops()
                try:
                    self.run_cuda_graph_warmup(resource_manager)
                finally:
                    self.cuda_graph_runner.is_warmup_only = False
                    self._agree_tactics_per_shape = False
                # A load balancer's work that needs every decode shape launched once and nothing
                # captured yet (adaptive EPLB's time model calibration); collective on every rank,
                # which all run the same warmup.
                before_capture = getattr(self._moe_load_balancer, "before_capture", None)
                if before_capture is not None:
                    before_capture()
                self.reset_padding_dummies()
                # A rank whose tuned tactics the ranks' agreement at the end of the warmup-only
                # pass still changed has not run them, so every rank keeps the eager forwards.
                # So does a rank whose QSA PrimTS core dropped plans that pass prepared (a shape
                # needed a larger workspace): a capture cannot prepare its shape again.
                self.cuda_graph_runner.skip_capture_warmup = may_skip and (
                    self._agree_skip_capture_warmup(
                        not self._retuned_tactics and _qsa_plan_drops() == qsa_plan_drops
                    )
                )
                try:
                    # Captured graphs keep the MoE communication timeouts that were
                    # current at capture, and serving replays them, so capture with the
                    # serving timeouts. The warmup-only pass above keeps the warmup ones.
                    with moe_comm_serving_timeouts():
                        self.run_cuda_graph_warmup(resource_manager)
                finally:
                    self.cuda_graph_runner.skip_capture_warmup = False
        self._warm_inforward_split(resource_manager)

    def _agree_skip_capture_warmup(
        self, requested: bool, *, with_mxfp8_tuning: bool = False
    ) -> bool:
        """Whether every rank of the forward group captures without the eager forward.

        The forward is collective, so a rank that keeps it keeps it on every rank, as does a
        forward group whose communicator cannot establish unanimity (such as DWDP).
        ``with_mxfp8_tuning`` adds to each rank's vote whether its warmup-only pass tunes
        FlashInfer MXFP8 decode GEMMs, and so agrees on their tactics after each shape when the
        capture may skip. That agreement is collective, and a rank without the optional
        FlashInfer op tunes none, so ranks that differ in it keep the eager forward on every rank.
        """
        if not self.cuda_graph_runner.enabled:
            return False
        if not self._agreement.is_distributed_forward():
            return requested
        allgather = self._agreement.allgather()
        if allgather is None:
            votes = None
        else:
            tunes_mxfp8 = with_mxfp8_tuning and bool(self._flashinfer_mxfp8_autotune_methods())
            votes = allgather([int(requested), int(tunes_mxfp8)])
        agreed = (
            votes is not None
            and all(rank_requested for rank_requested, _ in votes)
            and len({rank_tunes_mxfp8 for _, rank_tunes_mxfp8 in votes}) == 1
        )
        if requested and not agreed:
            logger.info(
                "Running an eager forward before each decode CUDA graph capture: not every rank "
                "of the forward group skips it, or the ranks differ in whether they tune "
                "FlashInfer MXFP8 decode GEMMs."
            )
        return agreed

    def _plans_inforward_splits(self, resource_manager: ResourceManager) -> bool:
        """Whether the KV cache manager plans in-forward Mamba snapshot splits of context chunks."""
        kv_cache_manager = resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        return (
            isinstance(kv_cache_manager, KVCacheManagerV2)
            and kv_cache_manager.inforward_snapshot_rows > 0
        )

    def _warm_inforward_split(self, resource_manager: ResourceManager) -> None:
        """Run one eager context request with an in-forward Mamba snapshot split, so that the split's kernels
        (gdn_inforward_split.py) compile before serving where no break-graph capture ran one (prefill CUDA graphs
        disabled, or no bucket with graphable breaks). Their compiled variants depend only on the model's strides
        and the persistent split-index buffer, so one batch covers every later split."""
        if (
            self._inforward_split_warmed
            or self.mapping.has_cp_helix()
            or is_decode_only(self.sparse_attention_config)
            or not self._plans_inforward_splits(resource_manager)
        ):
            return
        kv_cache_manager: InforwardSnapshotHost = resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        # Room for the longest tail after the shortest main part (GDNMambaMetadata._warmup_inforward_split_plan).
        num_tokens = (
            kv_cache_manager.inforward_snapshot_min_main
            + kv_cache_manager.inforward_snapshot_max_tail
        )
        if num_tokens > self._config.max_num_tokens:
            return
        logger.info(f"Running in-forward Mamba snapshot split warmup ({num_tokens} tokens)")
        metadata_cls: type[GDNMambaMetadata] = resolve_mamba_metadata_cls(
            self.model, kv_cache_manager
        )
        with self.no_cuda_graph(), metadata_cls.inforward_split_for_warmup():
            warmup_request = self._dummy_requests.create_warmup_request(
                resource_manager, num_tokens, 0, num_context_requests=1
            )
            with self._dummy_requests.release_batch_context(
                warmup_request, resource_manager
            ) as batch:
                self._agreement.assert_all_tp_ranks_have_warmup_batch(batch, num_tokens)
                if batch is None:
                    return
                self.forward_discarded_warmup(
                    batch,
                    resource_manager,
                    enable_spec_decode=self._config.is_spec_decode,
                    runtime_draft_len=get_static_draft_len(self._config.spec_config),
                )
                torch.cuda.synchronize()
        self._inforward_split_warmed = True

    def _capture_in_one_pass(self, resource_manager: ResourceManager) -> bool:
        """Capture the decode graphs in one pass if TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1 asks for it.

        The graphs are kept only if, on every rank, no captured graph's top-level attention or
        speculative-decoding metadata tensor moved by the last capture; buffers held elsewhere are
        not checked. On False the graphs it captured are discarded.
        """
        if not self.cuda_graph_runner.enabled:
            return False
        # Every rank joins, so a rank without the switch keeps all ranks on two passes.
        requested = _skip_warmup_pass_requested()
        blocker = self._single_pass_blocker() if requested else None
        if not self._agreement.agree_flag(requested and blocker is None):
            if requested:
                logger.warning(
                    "TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1 is ignored: "
                    f"{blocker or 'not every rank set it or can use it'}"
                )
            return False
        logger.info(
            "TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1: capturing the decode CUDA graphs in one pass, each "
            "shape's eager forward with the warmup MoE communication timeouts and its capture with "
            "the serving ones"
        )
        self._capturing_in_one_pass = True
        try:
            self.run_cuda_graph_warmup(resource_manager, capture_prefill=False)
        finally:
            self._capturing_in_one_pass = False
        moved_tensors = self.cuda_graph_runner.moved_graph_tensors()
        num_graphs = len(self.cuda_graph_runner.graphs)
        if self._agreement.agree_flag(not moved_tensors):
            logger.info(f"Captured {num_graphs} decode CUDA graphs without the warmup-only pass")
            with moe_comm_serving_timeouts():
                self._capture_prefill_cuda_graphs(resource_manager)
            return True
        logger.warning(
            f"TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1: discarding {num_graphs} decode CUDA graphs and "
            "capturing them again after a warmup-only pass, since a captured graph's metadata "
            "tensor moved on at least one rank (this rank: "
            f"{', '.join(moved_tensors[:3]) or 'none'}{', ...' if len(moved_tensors) > 3 else ''}). "
            "Unset it for this model to avoid the extra pass."
        )
        on_discard_graphs = getattr(self, "_on_discard_graphs", None)
        if on_discard_graphs is not None:
            on_discard_graphs()
        self.cuda_graph_runner.clear()
        self._release_metadata_graph_arenas()
        return False

    def _single_pass_blocker(self) -> str | None:
        """Why this rank may not try the single pass; None when nothing only the warmup-only
        pass does is needed and the ranks can agree."""
        if self.cuda_graph_runner.graphs:
            return "decode CUDA graphs were already captured"
        # A stage that skips a shape for lack of KV cache leaves its peers waiting at the line-up.
        if self.mapping.has_pp():
            return "pipeline parallelism is not supported"
        # One gate per duty of the warmup-only pass in run_cuda_graph_warmup.
        if self._lora.cuda_graph_manager is not None:
            return "LoRA CUDA graphs tune their kernels in the warmup-only pass"
        if self._flashinfer_mxfp8_autotune_methods():
            return "FlashInfer MXFP8 decode GEMMs tune their tactics in the warmup-only pass"
        from tensorrt_llm._torch.modules.linear import cuda_graph_gemm_tuning_enabled

        # cuda_graph_gemm_tuning ignores the knob on more than one rank.
        if cuda_graph_gemm_tuning_enabled() and self.mapping.world_size == 1:
            return "TLLM_CUDA_GRAPH_GEMM_TUNING tunes the GEMMs in the warmup-only pass"
        if not self.supports_single_pass_capture:
            return f"{type(self).__name__} relies on the warmup-only pass"
        if getattr(self._moe_load_balancer, "calibrates_before_capture", False):
            return "the MoE load balancer calibrates between the two passes (before_capture)"
        if self._agreement.is_distributed_forward() and self._agreement.allgather() is None:
            return "the ranks cannot agree on it through this engine's communicator"
        return None

    def _flashinfer_mxfp8_autotune_methods(self) -> list["MXFP8LinearMethod"]:
        """The FlashInfer MXFP8 decode GEMMs whose tactics the warmup-only pass tunes."""
        from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod

        return [
            quant_method
            for module in self.model.modules()
            if isinstance(
                (quant_method := getattr(module, "quant_method", None)), MXFP8LinearMethod
            )
            and quant_method.needs_flashinfer_autotune
        ]

    def _agree_tuned_tactics(self, flashinfer_methods: list["MXFP8LinearMethod"]) -> int:
        """Make the ranks hold the same tactics for the ones tuned so far, the way the end of the
        warmup-only pass does. Collective; returns how many of this rank's tactics changed."""
        changed = 0
        if runtime_hooks_of(self.model).merge_tuned_tactics_across_ranks:
            changed += AutoTuner.get().post_tune_merge_tactics()
        if any(method.tune_mxfp8_backends for method in flashinfer_methods):
            from tensorrt_llm._torch.custom_ops.mxfp8_gemm import agree_mxfp8_tactics
            from tensorrt_llm._torch.custom_ops.torch_custom_ops import _MXFP8_GEMM_AUTOTUNED_OP

            changed += agree_mxfp8_tactics(_MXFP8_GEMM_AUTOTUNED_OP)
        return changed

    def _prepare_capture_batch(
        self,
        batch: ScheduledRequests,
        resource_manager: ResourceManager,
        *,
        enable_spec_decode: bool,
        runtime_draft_len: int,
    ) -> None:
        """Prepare a dummy batch's request state before its graph is captured."""

    def _capture_additional_cuda_graphs(self, resource_manager: ResourceManager) -> None:
        """Capture graphs beyond the generation-only shapes; none by default."""

    @contextlib.contextmanager
    def no_cuda_graph(self) -> Iterator[None]:
        _run_cuda_graphs = self.cuda_graph_runner.enabled
        self.cuda_graph_runner.enabled = False
        try:
            yield
        finally:
            self.cuda_graph_runner.enabled = _run_cuda_graphs

    def _autotunes_lora(self) -> bool:
        """Whether the warmup-only pass runs in the AutoTuner's tuning mode to tune the LoRA kernels."""
        return self._config.enable_autotuner and self._lora.cuda_graph_manager is not None

    @contextmanager
    def maybe_autotune_lora(self) -> Iterator[None]:
        """Enable LoRA tuning and hand its PP cache off after each warmup forward."""
        if not self._autotunes_lora():
            yield
            return

        cache_path = os.environ.get("TLLM_AUTOTUNER_CACHE_PATH", None)
        with autotune(cache_path=cache_path):
            autotuner = AutoTuner.get()
            ran_forward = False

            def handoff_cache() -> None:
                nonlocal ran_forward
                ran_forward = True
                autotuner.cache_pp_recv()
                autotuner.cache_pp_send()
                autotuner.clean_pp_flag()

            self._lora_cache_handoff = handoff_cache
            try:
                yield
            finally:
                self._lora_cache_handoff = None
                try:
                    if not ran_forward:
                        autotuner.cache_pp_recv()
                        autotuner.cache_pp_send()
                finally:
                    autotuner.clean_pp_flag()

    def use_lora_cuda_graph(self, scheduled_requests: ScheduledRequests) -> bool:
        """
        Determines whether a non-LoRA or LoRA CUDA graph should be used, if
        both are available (cuda_graph_specialize_lora==True).
        """
        if self._lora.cuda_graph_manager is None:
            return False
        # Needed during graph capture to enforce a given mode
        if self.force_lora_graph_for_capture is not None:
            return self.force_lora_graph_for_capture
        if not self._config.cuda_graph_specialize_lora:
            return True
        return any(
            request.lora_task_id is not None for request in scheduled_requests.generation_requests
        )

    def promote_final_contexts(
        self,
        scheduled_requests: ScheduledRequests,
        kv_cache_manager: KVCacheManager | KVCacheManagerV2,
        *,
        enable_spec_decode: bool,
        runtime_draft_len: int,
        ced_enabled: bool,
    ) -> tuple[ScheduledRequests, frozenset[int]]:
        """Return the graph batch, with final one-token contexts run as decode rows."""
        # Non-linear tree decoding expands runtime_draft_len to the total
        # tree width after graph selection. Only linear-tree zero-draft
        # iterations can therefore safely reuse a zero-draft graph.
        can_promote_spec_decode = not enable_spec_decode or (
            runtime_draft_len == 0
            and self._config.spec_config is not None
            and self._config.spec_config.is_linear_tree
        )
        # TODO: Generalize these conservative gates as actual-draft, beam, and
        # context-parallel providers for decoder-only LLMs gain support for
        # promoted final-context rows. Each relaxation must preserve whole-batch
        # fallback on graph miss and prove parity with the provider's native
        # q_len=1 path. Encoder-decoder and non-LLM engines remain out of scope.
        if not (
            scheduled_requests.num_context_requests > 0
            and scheduled_requests.attention_dp_phase is not RemoteTailPhase.CONTEXT
            # A physically pruned context cache cannot become a decode
            # batch, including single-token synthetic prefill warmup rows.
            and getattr(kv_cache_manager, "context_swa_layer_limit", None) is None
            and getattr(kv_cache_manager, "promotes_final_contexts", True)
            and self.cuda_graph_runner.enabled
            and can_promote_spec_decode
            and not ced_enabled
            and self._config.max_beam_width == 1
            and self._context_promotion_supported
            # PLE owns recurrent n-gram and convolution state, and other models
            # may declare state that only their context path resets. Promoting
            # a fresh final-context row would skip its cache-slot reset.
            and not self._model_uses_ple_recurrent_state
            and not self._model_resets_recurrent_state_in_context
            # Only the context forward sets up a recurrent cache's state for a
            # final context. This also covers Modeling V2 targets without the flag.
            and not cache_keeps_recurrent_state(kv_cache_manager)
            and self.mapping.cp_size == 1
            # Promoted rows are re-sorted by domain with the generation rows,
            # while sampling still walks the semantic batch in its own order.
            and not locality_domain_forkjoin_enabled(kv_cache_manager)
        ):
            return scheduled_requests, frozenset()
        return _make_single_token_context_graph_batch(
            scheduled_requests, self._is_final_multimodal_context_decode_compatible
        )

    def _is_final_multimodal_context_decode_compatible(self, request: LlmRequest) -> bool:
        """Return whether the final prompt token uses the decode input path.

        KV reuse has already materialized every preceding prompt token. A
        multimodal final-context row therefore needs its prepared embedding
        only when the one remaining token is itself an MM placeholder. Text
        tokens can use the existing decode provider; MRoPE deltas are seeded
        into the per-sequence cache before graph lookup. An MRoPE request with
        real MM payload remains eager until its delta is available.
        """
        final_prompt_token = (
            request.get_token(0, request.context_current_position)
            if isinstance(request, LlmRequest)
            else request.get_tokens(0)[request.context_current_position]
        )
        _, mm_token_indices = prepare_multimodal_indices([final_prompt_token], model=self.model)
        if mm_token_indices.numel() != 0:
            return False

        multimodal_data = request.py_multimodal_data
        if not self._config.use_mrope or not _has_mm_payload_keys(multimodal_data):
            return True
        return CUDAGraphRunner._get_mrope_position_delta(request) is not None

    @functools.cached_property
    def _model_resets_recurrent_state_in_context(self) -> bool:
        """Whether the causal LM declares state that only its context path resets.

        Reads ``DecoderModelForCausalLM.resets_recurrent_state_in_context`` from
        the causal LM the engine holds or, for a multimodal wrapper, from its
        ``llm``.
        """
        model = getattr(self.model, "_orig_mod", self.model)
        # Check ``llm`` first: a wrapper whose ``model`` property returns the text
        # model (KimiK3ForConditionalGeneration) would unwrap past it.
        causal_lm = getattr(model, "llm", None)
        if causal_lm is None:
            causal_lm = getattr(get_top_level_model(model), "llm", model)
        return bool(getattr(causal_lm, "resets_recurrent_state_in_context", False))

    @functools.cached_property
    def _model_uses_ple_recurrent_state(self) -> bool:
        """Detect PLE on text-only and multimodal model wrappers.

        The answer is fixed once the model is loaded, and the CUDA-graph gate
        below consults it on every forward that has context requests.
        """
        top_level_model = get_top_level_model(self.model)
        if getattr(top_level_model, "has_ple", False):
            return True
        llm = getattr(top_level_model, "llm", None)
        text_model = getattr(llm, "model", llm)
        return bool(getattr(text_model, "has_ple", False))

    def _synchronize_forward_transition(self, *, graph: bool) -> None:
        """Complete prior NCCL work before changing execution mode or stream.

        NCCL graphUsageMode=1 requires graph completion to be observed by the
        host before eager NCCL work is submitted. Graphs on different streams
        also need completion ordering. Ordinary eager stream changes stay async.
        """
        if self.mapping.world_size == 1 or torch.cuda.is_current_stream_capturing():
            return
        self._nccl_forward_sync.synchronize(graph=graph)

    def run(
        self,
        key: KeyType | None,
        inputs: dict[str, Any],
        run_model: Callable[[dict[str, Any]], Any],
        postprocess_inputs: Callable[[dict[str, Any]], None],
        *,
        attn_metadata: AttentionMetadata,
        draft_kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None,
        moe_load_balancer: MoeLoadBalancer | None,
        enable_spec_decode: bool,
        gather_context_logits: bool,
        position_id_offsets: torch.Tensor | None,
        is_dummy: bool = False,
        static_inputs_staged: int = 0,
        pre_replay_staged: bool | SteadyStage = False,
    ) -> Any:
        """Run the model by replaying the graph for ``key``, capturing it first if needed.

        Without a key, record the model body while a breakable prefill graph
        captures, run through one when it covers the tokens, otherwise eagerly.
        """
        with with_shared_pool(self.cuda_graph_runner.get_graph_pool()):
            if self.captures_model_body(key):
                self._synchronize_forward_transition(graph=True)
                return self.breakable_cuda_graph_runner.capture_model_body(
                    lambda: run_model(inputs)
                )
            return self._run(
                key,
                inputs,
                run_model,
                postprocess_inputs,
                attn_metadata=attn_metadata,
                draft_kv_cache_manager=draft_kv_cache_manager,
                moe_load_balancer=moe_load_balancer,
                enable_spec_decode=enable_spec_decode,
                gather_context_logits=gather_context_logits,
                position_id_offsets=position_id_offsets,
                is_dummy=is_dummy,
                static_inputs_staged=static_inputs_staged,
                pre_replay_staged=pre_replay_staged,
            )

    def _run(
        self,
        key: KeyType | None,
        inputs: dict[str, Any],
        run_model: Callable[[dict[str, Any]], Any],
        postprocess_inputs: Callable[[dict[str, Any]], None],
        *,
        attn_metadata: AttentionMetadata,
        draft_kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None,
        moe_load_balancer: MoeLoadBalancer | None,
        enable_spec_decode: bool,
        gather_context_logits: bool,
        position_id_offsets: torch.Tensor | None,
        is_dummy: bool = False,
        static_inputs_staged: int = 0,
        pre_replay_staged: bool | SteadyStage = False,
    ) -> Any:
        breakable_runner = self.breakable_cuda_graph_runner
        needs_capture = key is not None and self.cuda_graph_runner.needs_capture(key)
        if (key is None or needs_capture) and isinstance(pre_replay_staged, SteadyStage):
            # The previously selected capture is no longer available.
            pre_replay_staged.eager()
        if key is None:
            num_tokens = inputs["input_ids"].shape[0]
            can_run_breakable_graph = (
                breakable_runner is not None
                and (not is_dummy or breakable_runner.is_capturing_break_graphs)
                and get_per_request_prefill_cuda_graph_flag()
                and not gather_context_logits
                and breakable_runner.has_graph(num_tokens)
            )
            use_breakable_graph = can_run_breakable_graph and not breakable_runner.is_warming_up
            self._synchronize_forward_transition(graph=use_breakable_graph)
            if use_breakable_graph:
                before_eager = functools.partial(self._synchronize_forward_transition, graph=False)
                outputs = breakable_runner.execute(
                    num_tokens,
                    lambda: run_model(inputs),
                    before_eager_fallback=before_eager,
                    after_graph_replay=before_eager,
                )
            else:
                # real eager or BCG warmup or PCG
                outputs = run_model(inputs)
        else:
            capture_outputs = None
            self._synchronize_forward_transition(
                graph=not needs_capture and not self.cuda_graph_runner.is_warmup_only
            )
            if needs_capture:

                def capture_model(model_inputs: dict[str, Any]) -> Any:
                    with self._torch_compile_bypass():
                        return run_model(model_inputs)

                capture_outputs = self.cuda_graph_runner.capture(
                    key,
                    capture_model,
                    inputs,
                    enable_spec_decode=enable_spec_decode,
                    postprocess_fn=postprocess_inputs,
                    # Serving replays the timeouts current at capture.
                    capture_scope=functools.partial(moe_comm_serving_timeouts, quiet=True),
                    record_tensor_ptrs=self._capturing_in_one_pass,
                    allow_steady=(
                        self._inputs is not None
                        and self.cuda_graph_runner.keep_steady_graphs is True
                        and self._inputs.guided_decoder is None
                        and _allow_steady_capture(self.model, attn_metadata)
                    ),
                )

            if self.cuda_graph_runner.is_warmup_only:
                if not needs_capture:
                    raise RuntimeError("Warmup-only execution requires graph capture")
                outputs = capture_outputs
            elif needs_capture:
                self._synchronize_forward_transition(graph=True)
                if self._capturing_in_one_pass:
                    # The replay waits on peers under serving timeouts, so line the ranks up first.
                    torch.cuda.synchronize()
                    self._agreement.agree_flag(True)
                # Refresh attention metadata for the current batch's
                # draft cache before replaying the captured graph.
                saved_draft = prepare_attn_metadata_for_draft_replay(
                    attn_metadata, draft_kv_cache_manager
                )
                try:
                    outputs = self.cuda_graph_runner.replay(
                        key,
                        inputs,
                        position_id_offsets=position_id_offsets,
                        static_inputs_staged=static_inputs_staged,
                        # Capture can update the inputs the Engram hook reads.
                        pre_replay_staged=False,
                    )
                finally:
                    restore_attn_metadata_after_draft_replay(attn_metadata, saved_draft)
            else:
                saved_draft = prepare_attn_metadata_for_draft_replay(
                    attn_metadata, draft_kv_cache_manager
                )
                try:
                    with MoeLoadBalancerIterContext(moe_load_balancer):
                        outputs = self.cuda_graph_runner.replay(
                            key,
                            inputs,
                            position_id_offsets=position_id_offsets,
                            static_inputs_staged=static_inputs_staged,
                            pre_replay_staged=pre_replay_staged,
                        )
                finally:
                    restore_attn_metadata_after_draft_replay(attn_metadata, saved_draft)
        return outputs

    def _get_graphs_to_capture(
        self, cuda_graph_batch_sizes: list[int]
    ) -> list[tuple[int, int] | tuple[int, int, int]]:
        """Determine which (batch_size, draft_len) graphs to capture.

        Returns:
            List of (batch_size, draft_len) tuples for CUDA graph capture.
        """
        # Case 1: One-model with dynamic draft length
        if (
            self._config.spec_config is not None
            and self._config.spec_config.draft_len_schedule is not None
            and self._config.spec_config.spec_dec_mode.support_dynamic_draft_len()
        ):
            graphs = [
                (graph_bs, draft_len)
                for graph_bs, draft_len in self._dynamic_draft_len_mapping.items()
            ]
            logger.info(
                f"Dynamic draft length enabled for one-model path. "
                f"Capturing {len(graphs)} graphs: {graphs}"
            )
            return graphs

        if self._inputs is not None and self._inputs._dspark_confidence_enabled:
            max_draft_len = int(self._config.spec_config.max_draft_len)
            native_graphs = [(bs, max_draft_len) for bs in cuda_graph_batch_sizes]
            if not self._inputs._dspark_trims_submitted_tokens:
                return native_graphs
            from tensorrt_llm._torch.speculative.dspark_planner import ExactSpsCostTable

            exact_table = self._inputs._dspark_sps_cost_table
            if not isinstance(exact_table, ExactSpsCostTable):
                raise RuntimeError(
                    "DSpark confidence graph capture requires an authenticated exact SPS table"
                )
            ragged_graphs = [
                (bs, max_draft_len, verifier_budget)
                for bs in cuda_graph_batch_sizes
                for verifier_budget in exact_table.production_candidate_budgets(bs)
            ]
            # Full K keeps the ordinary native graph. Compact layouts have
            # distinct keys; they cannot alias its uniform attention layout.
            graphs = native_graphs + ragged_graphs
            logger.info(
                f"DSpark ragged verification: capturing {len(graphs)} graphs "
                f"({len(native_graphs)} native static-K{max_draft_len} graphs + "
                f"{len(ragged_graphs)} exact measured (G,V) cells)."
            )
            return graphs

        # Case 2: Static draft length
        # Match the runtime_draft_len semantics enforced in resolve_runtime_draft_len:
        # logical K for linear-tree modes, total tree tokens for tree decoding.
        # spec_config is None for non-spec models — fall back to max_draft_len (= 0).
        draft_lengths = [get_static_draft_len(self._config.spec_config)]
        should_capture_no_spec = (
            self._config.max_total_draft_tokens > 0
            and not self._config.spec_config.spec_dec_mode.use_one_engine()
            # Assume speculation is always on if no max_concurrency set (saves memory)
            and self._config.spec_config.max_concurrency is not None
        )
        if should_capture_no_spec:
            draft_lengths.append(0)
        return [(bs, draft_len) for bs in cuda_graph_batch_sizes for draft_len in draft_lengths]

    def generation_graph_rows(self) -> set[int]:
        """Token rows of every pure-generation graph key this decoder captures."""
        if not self.cuda_graph_runner.enabled:
            return set()
        return {
            self.cuda_graph_runner._get_num_tokens_for_key(
                KeyType(*entry[:2], ragged_verify_bucket=entry[2] if len(entry) == 3 else None)
            )
            for entry in self._get_graphs_to_capture(self._config.cuda_graph_batch_sizes)
            if entry[0] <= self._config.max_batch_size
        }

    def run_cuda_graph_warmup(
        self, resource_manager: ResourceManager, *, capture_prefill: bool = True
    ) -> None:
        """Warm up or capture CUDA graphs for the configured graph shapes.

        ``capture_prefill=False`` leaves a capture pass's prefill graphs to the caller.
        """
        is_warmup_only = self.cuda_graph_runner.is_warmup_only
        metric_name = (
            "gen_cuda_graph_warmup_seconds" if is_warmup_only else "gen_cuda_graph_capture_seconds"
        )
        with timing_metric(metric_name, self._metrics):
            # Each is_warmup_only duty below needs a gate in _single_pass_blocker.
            # Include LoRA autotuning and its PP cache hand-off/cleanup in
            # warmup timing, including when this rank has no graph shapes.
            lora_context = (
                self.maybe_autotune_lora() if is_warmup_only else contextlib.nullcontext()
            )
            with lora_context:
                if not (
                    self.cuda_graph_runner.enabled
                    or self._config.prefill_cuda_graph_backend != PrefillCudaGraphBackend.DISABLED
                ):
                    return

                kv_cache_manager = resource_manager.get_resource_manager(
                    ResourceManagerType.KV_CACHE_MANAGER
                )
                context_only = (
                    getattr(kv_cache_manager, "context_swa_layer_limit", None) is not None
                )
                # Context-only workers only use the separate prefill capture.
                if not context_only:
                    from tensorrt_llm._torch.modules.linear import (
                        cuda_graph_gemm_tuning,
                        flashinfer_mxfp8_autotune,
                        flashinfer_mxfp8_decode_graph_capture,
                    )

                    # The automatic MiniMax-M3 MXFP8 selection is decode-graph-only.
                    # Tune every generation graph shape during the warmup-only pass.
                    # Keep piecewise context/prefill capture on the native backend.
                    flashinfer_methods = self._flashinfer_mxfp8_autotune_methods()
                    tunes_mxfp8 = is_warmup_only and bool(flashinfer_methods)
                    flashinfer_autotune_context = (
                        flashinfer_mxfp8_autotune() if tunes_mxfp8 else contextlib.nullcontext()
                    )
                    with (
                        flashinfer_autotune_context,
                        flashinfer_mxfp8_decode_graph_capture(),
                        cuda_graph_gemm_tuning(
                            tune=is_warmup_only, world_size=self.mapping.world_size
                        ),
                    ):
                        self._capture_generation_cuda_graphs(
                            resource_manager,
                            agree_tuned_tactics=(
                                functools.partial(self._agree_tuned_tactics, flashinfer_methods)
                                if tunes_mxfp8 and self._agree_tactics_per_shape
                                else None
                            ),
                        )
                    if (
                        is_warmup_only
                        and runtime_hooks_of(self.model).merge_tuned_tactics_across_ranks
                    ):
                        # Tactics tuned while warming the decode graphs agree across
                        # ranks before the capture pass reads them.
                        self._retuned_tactics += AutoTuner.get().post_tune_merge_tactics()
                    self._capture_additional_cuda_graphs(resource_manager)
                    if is_warmup_only and any(
                        method.tune_mxfp8_backends for method in flashinfer_methods
                    ):
                        from tensorrt_llm._torch.custom_ops.mxfp8_gemm import agree_mxfp8_tactics
                        from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
                            _MXFP8_GEMM_AUTOTUNED_OP,
                        )

                        # Every rank captures the same tactics: the vote settles the quantizer
                        # and the GEMM profiles only some ranks tuned (see agree_mxfp8_tactics).
                        self._retuned_tactics += agree_mxfp8_tactics(_MXFP8_GEMM_AUTOTUNED_OP)
                        cache_path = os.environ.get("TLLM_AUTOTUNER_CACHE_PATH")
                        if cache_path:
                            AutoTuner.get().profiling_cache.save_cache(
                                cache_path, self.mapping.rank
                            )
        # Piecewise graphs skip the attention workspace, so only a capture pass captures them.
        if not is_warmup_only and capture_prefill:
            # The warmup-only pass does not run this phase, so a CUDA graph that its forwards
            # capture runs its eager forwards first.
            self.cuda_graph_runner.skip_capture_warmup = False
            self._capture_prefill_cuda_graphs(resource_manager)

    @staticmethod
    def _decode_sm_count() -> int:
        """Streaming multiprocessors of the device the decode graphs replay on."""
        return int(
            torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        )

    def _decode_graph_variants(self, resource_manager: ResourceManager) -> list[GraphVariant]:
        """Graph variants the decode graphs are keyed by, besides their shape; none for most decodes.

        The attention backend declares them (``AttentionBackend.decode_graph_variants``),
        asked at capture, once the KV cache exists.
        """
        return self._config.attention_backend.decode_graph_variants(
            kv_cache_manager=resource_manager.get_resource_manager(
                ResourceManagerType.KV_CACHE_MANAGER
            ),
            model=self.model,
            mapping=self.mapping,
            sm_count_fn=self._decode_sm_count,
        )

    def _capture_generation_cuda_graphs(
        self,
        resource_manager: ResourceManager,
        *,
        agree_tuned_tactics: Callable[[], int] | None = None,
    ) -> None:
        """Warm up or capture pure-generation CUDA graph shapes.

        ``agree_tuned_tactics`` (collective; returns how many of this rank's tactics it changed)
        runs after each shape's forward, and the shape runs again while it changes the tactics of
        any rank of the forward group.
        """
        if not self.cuda_graph_runner.enabled:
            return

        operation = "warmup" if self.cuda_graph_runner.is_warmup_only else "capture"
        logger.info(
            f"Running CUDA graph {operation} for {len(self._config.cuda_graph_batch_sizes)} batch sizes."
        )

        # Reverse order so smaller graphs can reuse memory from larger ones
        cuda_graph_batch_sizes = sorted(self._config.cuda_graph_batch_sizes, reverse=True)

        # Determine which graph shapes to process.
        graphs_to_capture = self._get_graphs_to_capture(cuda_graph_batch_sizes)
        graphs_to_capture = sorted(graphs_to_capture, reverse=True)
        # Create CUDA graphs for short and long sequences separately for sparse attention.
        # V2 reserves Helix dummy requests in global tokens. With the legacy Helix manager, each
        # rank only holds max_seq_len / cp_size tokens, so scale accordingly to
        # avoid creating warmup requests whose position_ids exceed the RoPE
        # table (max_position_embeddings).
        effective_max_seq_len = self._config.max_seq_len
        kv_cache_manager = resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        if (
            self.mapping is not None
            and self.mapping.has_cp_helix()
            and not isinstance(kv_cache_manager, KVCacheManagerV2)
        ):
            effective_max_seq_len = self._config.max_seq_len // self.mapping.cp_size

        short_long_seq_len_threshold = self.cuda_graph_runner.short_long_seq_len_threshold
        if short_long_seq_len_threshold is not None:
            # For short sequences, subtract the maximum runtime tokens consumed
            # by a generation step so all current-step tokens stay within the
            # sequence length threshold. PARD uses 2K tokens here, not K+1.
            max_runtime_tokens_per_gen_step = self.get_runtime_tokens_per_gen_step(
                self._config.max_draft_len
            )
            # For long sequences, use the default maximum sequence length.
            max_seq_len = short_long_seq_len_threshold - max_runtime_tokens_per_gen_step
            if max_seq_len < effective_max_seq_len:
                max_seq_len_list = [effective_max_seq_len, max_seq_len]
            else:
                max_seq_len_list = [effective_max_seq_len]
        else:
            max_seq_len_list = [effective_max_seq_len]

        # Without variants (every decode but some FP4 MLA ones) the capture
        # leaves the graph runner's variant state alone.
        graph_variants = tuple(self._decode_graph_variants(resource_manager))
        if graph_variants:
            self.cuda_graph_runner.set_graph_variants(graph_variants)
            shapes = sorted(
                {
                    entry[:2]
                    for entry in graphs_to_capture
                    if entry[0] <= self._config.max_batch_size
                }
            )
            for variant in graph_variants:
                families = sum(len(variant.values(bs, draft_len)) for bs, draft_len in shapes)
                logger.info(
                    f"Decode graphs keyed by {variant.name}: {families} (shape, value) families "
                    f"over {len(shapes)} generation graph shapes."
                )

        def _capture_passes(bs: int, draft_len: int) -> list[tuple[int, tuple[int, ...]]]:
            """(warm-up length, value of every graph variant) passes of one graph shape."""
            return _variant_capture_passes(max_seq_len_list, graph_variants, bs, draft_len)

        def _run_capture_pass(
            force_non_greedy: bool,
            label: str,
            force_lora_graph: bool,
            sample_type: SampleType | None = None,
            temperature_only: bool = False,
        ) -> None:
            assert self._force_lora_graph_for_capture is None
            self._force_lora_graph_for_capture = force_lora_graph
            # Pin the sampling tier for this pass. maybe_get_cuda_graph reads
            # it to build the graph key, so every graph captured below records
            # the kernels of this tier and nothing else. Passes that do not name
            # a tier capture FULL graphs -- ones carrying no sampling at all --
            # which is what a batch resolving to FULL replays.
            pinned_tier = sample_type or SampleType.FULL
            self.cuda_graph_runner.set_capture_sample_type(pinned_tier)
            try:
                for entry in graphs_to_capture:
                    bs, draft_len = entry[:2]
                    verify_bucket = entry[2] if len(entry) == 3 else None
                    if bs > self._config.max_batch_size:
                        continue

                    for max_seq_len, variant_values in _capture_passes(bs, draft_len):
                        for variant, value in zip(graph_variants, variant_values):
                            self.cuda_graph_runner.set_capture_variant(variant.name, value)
                        warmup_request = self._dummy_requests.create_cuda_graph_warmup_request(
                            resource_manager,
                            bs,
                            draft_len,
                            max_seq_len,
                            force_non_greedy=force_non_greedy,
                            temperature_only=temperature_only,
                        )
                        with self._dummy_requests.release_batch_context(
                            warmup_request, resource_manager
                        ) as batch:
                            if not self._agreement.agree_capture_batch(batch, label, bs, draft_len):
                                continue
                            if verify_bucket is not None:
                                self._set_warmup_ragged_windows(batch, verify_bucket, draft_len)
                            logger.info(
                                f"Run generation-only CUDA graph {operation} ({label}) "
                                f"for batch size={bs}, draft_len={draft_len}, "
                                f"max_seq_len={max_seq_len}"
                                + "".join(
                                    f", {variant.name}={value}"
                                    for variant, value in zip(graph_variants, variant_values)
                                )
                            )
                            enable_spec_decode = draft_len > 0 or (
                                self._config.spec_config is not None
                                and self._config.spec_config.spec_dec_mode.use_one_engine()
                            )
                            self._prepare_capture_batch(
                                batch,
                                resource_manager,
                                enable_spec_decode=enable_spec_decode,
                                runtime_draft_len=draft_len,
                            )
                            forward = (
                                self.forward_discarded_warmup
                                if self.cuda_graph_runner.is_warmup_only
                                else self._forward_warmup
                            )
                            forward(
                                batch,
                                resource_manager,
                                enable_spec_decode=enable_spec_decode,
                                runtime_draft_len=draft_len,
                            )
                            torch.cuda.synchronize()
                            # The capture runs the agreed tactics, so the shape runs on them
                            # until the agreement changes none (a rerun can tune new ones).
                            while (
                                agree_tuned_tactics is not None
                                and not self._agreement.agree_flag(agree_tuned_tactics() == 0)
                            ):
                                forward(
                                    batch,
                                    resource_manager,
                                    enable_spec_decode=enable_spec_decode,
                                    runtime_draft_len=draft_len,
                                )
                                torch.cuda.synchronize()
            finally:
                self._force_lora_graph_for_capture = None
                self.cuda_graph_runner.set_capture_sample_type(None)
                for variant in graph_variants:
                    self.cuda_graph_runner.set_capture_variant(variant.name, None)
                if self._inputs is not None and self._inputs._dspark_confidence_enabled:
                    dspark_runner: DSparkCUDAGraphRunner = self.cuda_graph_runner
                    dspark_runner.agreed_ragged_bucket = None

        if self._lora.cuda_graph_manager is None:
            lora_graph_cases = [False]
        elif self._config.cuda_graph_specialize_lora:
            # Capture the larger LoRA graph first so the base-only graph can
            # reuse its CUDA graph memory-pool allocations.
            lora_graph_cases = [True, False]
        else:
            lora_graph_cases = [True]

        # Which variants to capture depends on which sampler this engine will
        # actually run, and the two are mutually exclusive: a spec-decoding mode
        # in a one-engine mode samples inside its worker and gets a dedicated
        # sampler from get_spec_decoder, so TorchSampler -- the only sampler
        # implementing in-graph sampling -- never runs. Capturing the other
        # branch's variants would spend warmup on graphs whose keys no batch can
        # ever produce.
        #
        # The predicate is use_one_engine(): the drafter-based modes (NGram,
        # user-provided) get a plain TorchSampler from get_spec_decoder, so they
        # belong on the TorchSampler branch and do need the FAST graphs.
        uses_own_spec_decoder = (
            self._config.spec_config is not None
            and self._config.spec_config.spec_dec_mode.use_one_engine()
        )
        temperature_only_graphs = uses_own_spec_decoder and (
            self._config.samples_from_vocab_shards
            or (
                self._metadata.spec_metadata is not None
                and self._metadata.spec_metadata.temperature_only_graphs
            )
        )

        def _capture_variant(
            label: str,
            force_non_greedy: bool = False,
            sample_type: SampleType | None = None,
            temperature_only: bool = False,
        ) -> None:
            for use_lora_graph in lora_graph_cases:
                variant_label = label
                if self._lora.cuda_graph_manager is not None:
                    variant_label += ", LoRA" if use_lora_graph else ", base-only"
                _run_capture_pass(
                    force_non_greedy=force_non_greedy,
                    label=variant_label,
                    force_lora_graph=use_lora_graph,
                    sample_type=sample_type,
                    temperature_only=temperature_only,
                )

        if uses_own_spec_decoder:
            # One-engine spec branch: the greedy argmax fast path plus the
            # advanced-sampling variant. The latter is needed because on-the-fly
            # capture is disabled outside warmup, so a batch containing a
            # non-greedy request would otherwise fall back to eager.
            #
            # Dummy warmup requests carry no sampling params, so the greedy pass
            # needs no override while the advanced one has to force the flag.
            variants = self._sampling_variants_to_capture(temperature_only_graphs)
            if "greedy" in variants:
                _capture_variant("greedy")
            if "advanced" in variants:
                _capture_variant("advanced sampling", force_non_greedy=True)
            if "temperature_only" in variants:
                # Temperature-only batches replay the vocabulary-sharded Gumbel-max
                # target sampling (the advanced pass records the stock sampler: its
                # params enable top-k / top-p / min-p).
                _capture_variant(
                    "temperature-only sampling", force_non_greedy=True, temperature_only=True
                )
        else:
            # TorchSampler branch: FULL carries no sampling in the graph and is
            # what every batch replays unless in-graph sampling is enabled, so it
            # is always captured. FAST adds the in-graph sampling kernels and is
            # captured only when opted in, since it costs extra warmup time and
            # memory.
            _capture_variant("full", sample_type=SampleType.FULL)
            if self._config.enable_in_graph_sampling:
                # Give the warmup requests real non-greedy sampling params:
                # dummies otherwise carry none, resolve to greedy, and the
                # capture would record argmax rather than the fast tier's
                # top-k/top-p kernels. Same substitution the advanced-sampling
                # pass relies on.
                _capture_variant("fast", force_non_greedy=True, sample_type=SampleType.FAST)

        # update_is_all_greedy_sample inside each forward call during the
        # non-greedy capture pass leaves is_all_greedy_sample=False on
        # spec_metadata. Reset it so the first real iteration starts clean;
        # update_is_all_greedy_sample will refresh it on every iteration anyway.
        # This is a defensive guard.
        if self._metadata.spec_metadata is not None:
            self._metadata.spec_metadata.is_all_greedy_sample = True
            self._metadata.spec_metadata.is_all_temperature_only = False
            self._metadata.spec_metadata.temperature_only = False

    def _sampling_variants_to_capture(self, temperature_only_graphs: bool) -> frozenset[str]:
        """One-engine sampling variants to capture; cuda_graph_config.sampling_variants narrows them."""
        listed = getattr(self._config.cuda_graph_config, "sampling_variants", None)
        if listed is not None:
            # Judged from the config: the speculative metadata may not exist before the first pass.
            temperature_only_graphs = self._config.samples_from_vocab_shards or (
                supports_temperature_only_graphs(self._config, self.mapping)
            )
        supported = {"greedy"}
        if supports_advanced_draft_sampling(self._config.spec_config):
            supported.add("advanced")
        if temperature_only_graphs:
            supported.add("temperature_only")
        if listed is None:
            return frozenset(supported)
        if not supported.issuperset(listed):
            raise ValueError(
                f"cuda_graph_config.sampling_variants lists {sorted(set(listed) - supported)}, "
                f"but this engine can capture only {sorted(supported)}"
            )
        self._sampling_variants = frozenset(listed)
        return self._sampling_variants

    def warn_uncaptured_sampling_variant(self, spec_metadata: SpecMetadata) -> None:
        """Log once per variant that a decode batch runs eagerly because its variant is not listed."""
        if self._sampling_variants is None:
            return
        variant = sampling_variant(spec_metadata)
        if variant not in self._sampling_variants:
            logger.warning_once(
                f"A decode batch with {variant} sampling runs eagerly: "
                f"cuda_graph_config.sampling_variants captured {sorted(self._sampling_variants)}",
                key=f"uncaptured_sampling_variant_{variant}",
            )

    def _capture_break_graphs(
        self,
        resource_manager: ResourceManager,
        num_tokens: int,
        *,
        enable_spec_decode: bool,
        runtime_draft_len: int,
    ) -> None:
        """Capture the CUDA graphs of a prefill bucket's graphable breaks (see
        eager_on_graph) on warmup batches of each _BREAK_GRAPH_NUM_CONTEXTS
        request count, with and without in-forward Mamba snapshot splits when
        the cache manager plans them."""
        variants = [contextlib.nullcontext]
        split_variant = None
        if self._plans_inforward_splits(resource_manager):
            kv_cache_manager = resource_manager.get_resource_manager(
                ResourceManagerType.KV_CACHE_MANAGER
            )
            metadata_cls: type[GDNMambaMetadata] = resolve_mamba_metadata_cls(
                self.model, kv_cache_manager
            )
            split_variant = metadata_cls.inforward_split_for_warmup
            variants.append(split_variant)
        for num_contexts in _BREAK_GRAPH_NUM_CONTEXTS:
            for variant in variants:
                warmup_request = self._dummy_requests.create_warmup_request(
                    resource_manager, num_tokens, 0, num_context_requests=num_contexts
                )
                with self._dummy_requests.release_batch_context(
                    warmup_request, resource_manager
                ) as batch:
                    self._agreement.assert_all_tp_ranks_have_warmup_batch(batch, num_tokens)
                    if batch is None:
                        continue
                    with variant():
                        self.breakable_cuda_graph_runner.capture_break_graphs(
                            lambda: self._forward_warmup(
                                batch,
                                resource_manager,
                                enable_spec_decode=enable_spec_decode,
                                runtime_draft_len=runtime_draft_len,
                            ),
                            self._warmup_inputs,
                        )
                    if variant is split_variant:
                        self._inforward_split_warmed = True

    def _capture_prefill_cuda_graphs(self, resource_manager: ResourceManager) -> None:
        """Warm up and capture prefill CUDA graphs, timing each phase separately.

        After capture, run prefill batches with many requests to warm up
        logits buffers outside the captured model body. This post-capture
        warmup runs for both piecewise and breakable prefill CUDA graphs.
        """
        if self._config.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED or (
            self._config.prefill_cuda_graph_backend == PrefillCudaGraphBackend.PIECEWISE
            and not self._config.torch_compile_enabled
        ):
            return
        if is_decode_only(self.sparse_attention_config):
            logger.warning(
                "Skipping prefill CUDA graph capture: this worker serves "
                "decode only and never runs a context batch."
            )
            return
        if self.breakable_cuda_graph_runner is not None and not getattr(
            self.breakable_cuda_graph_runner.layer_model, "supports_prefill_cuda_graph", True
        ):
            logger.info("Skipping prefill CUDA graph capture: no prefill replays the whole body")
            return

        logger.info("Running prefill CUDA graph warmup...")
        prefill_cuda_graph_num_tokens = sorted(
            self._config.prefill_cuda_graph_num_tokens, reverse=True
        )

        capture_context = (
            capture_piecewise_cuda_graph(True)
            if self._config.torch_compile_piecewise_cuda_graph
            else contextlib.nullcontext()
        )
        enable_spec_decode = self._config.is_spec_decode
        runtime_draft_len = get_static_draft_len(self._config.spec_config)
        break_graph_bytes = 0
        with capture_context, self.no_cuda_graph():
            for num_tokens in prefill_cuda_graph_num_tokens:
                warmup_request = self._dummy_requests.create_warmup_request(
                    resource_manager, num_tokens, 0
                )
                with self._dummy_requests.release_batch_context(
                    warmup_request, resource_manager
                ) as batch:
                    self._agreement.assert_all_tp_ranks_have_warmup_batch(batch, num_tokens)
                    if batch is None:
                        continue

                    logger.info(f"Run prefill CUDA graph capture for num tokens={num_tokens}")
                    if self.breakable_cuda_graph_runner is not None:
                        runner = self.breakable_cuda_graph_runner
                        try:
                            captured = runner.capture(
                                num_tokens,
                                lambda: self._forward_warmup(
                                    batch,
                                    resource_manager,
                                    enable_spec_decode=enable_spec_decode,
                                    runtime_draft_len=runtime_draft_len,
                                ),
                                self._warmup_inputs,
                                # All ranks keep the same buckets, so the prefill graph
                                # vote picks one bucket for all of them.
                                can_capture=lambda: self._agreement.agree_flag(
                                    getattr(
                                        self._metadata.attn_metadata, "decoder_replay_plan", None
                                    )
                                    is None
                                ),
                            )
                            if not captured:
                                logger.info(
                                    "Skipping breakable prefill graph capture for "
                                    f"{num_tokens} tokens: decoder replay changes boundary metadata"
                                )
                        finally:
                            self._metrics["ctx_cuda_graph_warmup_seconds"] += runner.metrics.get(
                                BreakableCUDAGraphRunner.CUDA_GRAPH_WARMUP_METRIC, 0.0
                            )
                            self._metrics["ctx_cuda_graph_capture_seconds"] += runner.metrics.get(
                                BreakableCUDAGraphRunner.CUDA_GRAPH_CAPTURE_METRIC, 0.0
                            )
                    else:
                        with timing_metric("ctx_cuda_graph_warmup_seconds", self._metrics):
                            for _ in range(PiecewiseRunner.WARMUP_STEPS):
                                self.forward_discarded_warmup(
                                    batch,
                                    resource_manager,
                                    enable_spec_decode=enable_spec_decode,
                                    runtime_draft_len=runtime_draft_len,
                                )
                            torch.cuda.synchronize()
                        with timing_metric("ctx_cuda_graph_capture_seconds", self._metrics):
                            self.forward_discarded_warmup(
                                batch,
                                resource_manager,
                                enable_spec_decode=enable_spec_decode,
                                runtime_draft_len=runtime_draft_len,
                            )
                            torch.cuda.synchronize()
                # Break graphs remove host time, which dominates only the
                # shorter prefill iterations. Their capture runs forwards, so
                # all ranks run it or none.
                if (
                    self.breakable_cuda_graph_runner is not None
                    and num_tokens <= self._config.max_num_tokens // 4
                    and self._agreement.agree_flag(
                        self.breakable_cuda_graph_runner.has_graphable_breaks(num_tokens)
                    )
                ):
                    free_bytes = torch.cuda.mem_get_info()[0]
                    with timing_metric("ctx_cuda_graph_capture_seconds", self._metrics):
                        self._capture_break_graphs(
                            resource_manager,
                            num_tokens,
                            enable_spec_decode=enable_spec_decode,
                            runtime_draft_len=runtime_draft_len,
                        )
                    break_graph_bytes += free_bytes - torch.cuda.mem_get_info()[0]
        if self.breakable_cuda_graph_runner is not None:
            logger.info(
                f"Captured {self.breakable_cuda_graph_runner.num_break_graphs} breakable "
                f"prefill graph break graphs, {break_graph_bytes / 2**20:.0f} MiB"
            )

        # The logits allocations grow with the number of requests and are not
        # part of the captured model body. Warm up the largest request count so
        # those allocations can be reused during stable inference.
        with timing_metric("post_ctx_cuda_graph_capture_warmup_seconds", self._metrics):
            for num_tokens in prefill_cuda_graph_num_tokens:
                warmup_request = self._dummy_requests.create_warmup_request(
                    resource_manager, num_tokens, 0, least_requests=False
                )
                with self._dummy_requests.release_batch_context(
                    warmup_request, resource_manager
                ) as batch:
                    self._agreement.assert_all_tp_ranks_have_warmup_batch(batch, num_tokens)
                    if batch is None:
                        continue
                    logger.info(
                        f"Run prefill CUDA graph warmup for num tokens={num_tokens} with most requests"
                    )
                    if self.breakable_cuda_graph_runner is not None:
                        with self.no_cuda_graph():
                            self.breakable_cuda_graph_runner.warmup(
                                lambda: self._forward_warmup(
                                    batch,
                                    resource_manager,
                                    enable_spec_decode=enable_spec_decode,
                                    runtime_draft_len=runtime_draft_len,
                                ),
                                self._warmup_inputs,
                                steps=1,
                            )
                    else:
                        self.forward_discarded_warmup(
                            batch,
                            resource_manager,
                            enable_spec_decode=enable_spec_decode,
                            runtime_draft_len=runtime_draft_len,
                        )
                    torch.cuda.synchronize()

    def _release_metadata_graph_arenas(self) -> None:
        metadata = getattr(self, "_metadata", None)
        attn_metadata = getattr(metadata, "attn_metadata", None)
        release_arenas = getattr(attn_metadata, "release_graph_arenas", None)
        if callable(release_arenas):
            release_arenas()

    def release(self, *, release_nccl_window_owners: bool = True) -> None:
        self.cuda_graph_runner.clear(release_nccl_window_owners=release_nccl_window_owners)
        if self.breakable_cuda_graph_runner is not None:
            self.breakable_cuda_graph_runner.clear(
                release_nccl_window_owners=release_nccl_window_owners
            )
            # The model's per-graph state (RuntimeHooks.prefill_graphs_released) ends with the graphs.
            model = getattr(self, "model", None)
            released = None if model is None else runtime_hooks_of(model).prefill_graphs_released
            if released is not None:
                released(model)
        self._release_metadata_graph_arenas()

    def _set_warmup_ragged_windows(self, batch, verify_bucket: int, draft_len: int) -> None:
        """Give a capture batch per-request windows summing to ``verify_bucket``.

        The warmup batch must hit the bucket total exactly, or the graph is
        keyed under a total no runtime batch produces and every ragged step
        silently falls back to eager. Any split with the right sum captures
        the right shape (the raggedness lives in the contents of qo_indptr).
        """
        requests = batch.generation_requests
        if not requests:
            return
        from tensorrt_llm._torch.speculative.ragged_helpers import RaggedVerifyLayout

        lens = torch.ones(len(requests), dtype=torch.int32)
        layout = RaggedVerifyLayout.from_verify_lens(
            lens, graph_num_tokens=int(verify_bucket), total_verify_tokens=len(requests)
        )
        filled = layout.fill_bucket(max_verify_len=1 + int(draft_len))
        for request, tokens in zip(requests, filled.verify_lens.tolist()):
            request.py_verify_len = int(tokens) - 1
        # Publish to the runner too: the graph key carries this value, and the
        # runtime fit never runs during capture.
        dspark_runner: DSparkCUDAGraphRunner = self.cuda_graph_runner
        dspark_runner.agreed_ragged_bucket = int(verify_bucket)
