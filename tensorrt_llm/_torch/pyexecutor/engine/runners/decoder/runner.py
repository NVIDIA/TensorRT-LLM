# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoder execution moved out of ``ModelEngine``."""

import contextlib
import inspect
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.multistep_decode_graph import MultistepDecodeGraph

from tensorrt_llm._profiler import MetadataValue, record_workflow_scope
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionMetadata,
    AttentionRuntimeFeatures,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.distributed import Distributed
from tensorrt_llm._torch.host_staging import HostUploader
from tensorrt_llm._torch.hostfunc import drain_captured_hostfuncs
from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin
from tensorrt_llm._torch.models.modeling_multimodal_utils import needs_multimodal_encoder
from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
from tensorrt_llm._torch.modules.context_logits import context_logits_heads, context_logits_scope
from tensorrt_llm._torch.moe.fused_moe import moe_warmup_placement
from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
    MoeLoadBalancer,
    MoeLoadBalancerIterContext,
)
from tensorrt_llm._torch.moe.live_rows import ALL_ROWS, engine_word, forward_word
from tensorrt_llm._torch.moe.workspace import CutlassWorkspaceReclaimer
from tensorrt_llm._torch.peft.lora.config import LoraConfig
from tensorrt_llm._torch.peft.lora.manager import LoraModelConfig
from tensorrt_llm._torch.pyexecutor import device_copy, h2d_cache, step_inputs
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import BreakableCUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.context_logits_plan import (
    FULL_CONTEXT_LOGITS_KEY,
    ContextLogitsPlan,
    context_logits_rows,
    sampling_rows_from_full_rows,
)
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import (
    CUDAGraphRunner,
    CUDAGraphRunnerConfig,
    DSparkCUDAGraphRunner,
    KeyType,
)
from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, DeviceCopier, copy_plan_of
from tensorrt_llm._torch.pyexecutor.guided_decoder import CapturableGuidedDecoder
from tensorrt_llm._torch.pyexecutor.h2d_cache import H2DSkipCache
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    KVCacheManager,
    ResourceManager,
    ResourceManagerType,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import (
    DEFAULT_RUNTIME_HOOKS,
    RuntimeHooks,
    runtime_hooks_of,
)
from tensorrt_llm._torch.pyexecutor.sampler.beam_search import PendingBeamHistories
from tensorrt_llm._torch.pyexecutor.sampler.sampler import (
    GREEDY_HIDDEN_STATES_KEY,
    GREEDY_TOKENS_KEY,
    greedy_tokens_usable,
)
from tensorrt_llm._torch.pyexecutor.sampler.sampler_common import SampleType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.step_inputs import StepInputPack
from tensorrt_llm._torch.pyexecutor.warmup_timer import _WarmupTimer
from tensorrt_llm._torch.pyexecutor.workspace import EagerWorkspaceReclaimer
from tensorrt_llm._torch.speculative import SpecMetadata, get_draft_kv_cache_manager
from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata
from tensorrt_llm._torch.speculative.interface import (
    NONFINITE_REQUEST_FLAGS_KEY,
    one_model_sampling_mode,
)
from tensorrt_llm._torch.utils import (
    get_per_request_prefill_cuda_graph_flag,
    with_model_extra_attrs,
)
from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.llmapi.llm_args import (
    BaseSparseAttentionConfig,
    MiniMaxM3SparseAttentionConfig,
    PrefillCudaGraphBackend,
    SeqLenAwareSparseAttentionConfig,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ...lora import LoraParamBuilder, make_cuda_graph_lora_manager
from ...model_call import ModelCaller
from ...multimodal import MultimodalItemScheduler, keeps_text_prefill_body
from ..common import get_speculative_model, make_scheduled_inputs
from ..interface import ScheduledInputs, ScheduledModelRunner
from .config import DecoderRunnerConfig
from .dummy_requests import DummyRequestFactory
from .graphs import DecoderCudaGraphs, compute_dynamic_draft_len_mapping
from .inputs import DecoderInputBuffers, DecoderInputPreparer
from .metadata import (
    DecoderMetadata,
    get_spec_managers,
    samples_from_adp_head_shards,
    sync_group_all_greedy_sample,
    update_spec_metadata,
    validate_dspark_draft_sampling,
)
from .warmup import DecoderWarmup, WarmupAgreement


def _model_forward_workflow_metadata(
    runner: "DecoderRunner", *, is_dummy: bool, **kwargs: Any
) -> dict[str, MetadataValue]:
    """Observe physical input rows at the model call, including padded rows."""
    fields: dict[str, MetadataValue] = {
        "workflow.executor.is_warmup": is_dummy,
    }
    input_ids = kwargs.get("input_ids")
    if isinstance(input_ids, torch.Tensor):
        fields["workflow.model.input_token_rows"] = input_ids.shape[0]
    return fields


class PrefillCompiledModel(torch.nn.Module):
    """Share weights between eligible prefill/mixed and original eager paths.

    The prefill flag includes the all-rank attention-DP decision and capture
    ceiling. A decode-only rank must still compile when another rank prefills.
    """

    def __init__(self, eager_model: torch.nn.Module, compiled_model: torch.nn.Module) -> None:
        """Keep eager and compiled entry points sharing the same model weights."""
        super().__init__()
        self.eager_model = eager_model
        self._bypass_active = False
        # The compiled callable references the same weights. Register only the
        # eager tree so state_dict(), children() and _apply() visit it once.
        object.__setattr__(self, "compiled_model", compiled_model)

    def named_modules(
        self,
        memo: set[torch.nn.Module] | None = None,
        prefix: str = "",
        remove_duplicate: bool = True,
    ) -> Iterator[tuple[str, torch.nn.Module]]:
        """Expose checkpoint-compatible module names for partial weight reloads."""
        # Weight reloads match checkpoint prefixes against this traversal.
        # Hide the eager_model prefix even with remove_duplicate=False.
        yield from self.eager_model.named_modules(memo, prefix, remove_duplicate)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Use the compiled path only for globally eligible prefill batches."""
        model = self.compiled_model if self.use_compiled_forward() else self.eager_model
        return model(*args, **kwargs)

    def use_compiled_forward(self) -> bool:
        """Return whether the current forward should use torch.compile."""
        return not self._bypass_active and get_per_request_prefill_cuda_graph_flag()

    @contextmanager
    def bypass(self) -> Iterator[None]:
        """Temporarily force eager execution regardless of graph eligibility."""
        previous = self._bypass_active
        self._bypass_active = True
        try:
            yield
        finally:
            self._bypass_active = previous

    def __getattr__(self, name: str) -> Any:
        """Delegate model-specific attributes to the original eager model."""
        # Epilogues can access transformer attributes after forward returns.
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("eager_model"), name)


def check_one_copy_path(model: object, plan: CopyPlan, hooks: RuntimeHooks) -> None:
    """Refuse a model that declares a copy plan and also turns on the step-input pack or the skip cache.

    The two paths coexist across models, not within one: a model moves its step's copies to the copy plan as a whole.
    """
    if plan and (hooks.pack_step_inputs or hooks.skip_unchanged_h2d):
        raise ValueError(
            f"{type(model).__name__} declares a copy plan and also turns on the step-input pack or the skip cache "
            "(RuntimeHooks.pack_step_inputs / skip_unchanged_h2d); a model moves its step's copies to the copy plan "
            "as a whole"
        )


def _holds_token_rows(logits: object) -> bool:
    """Whether ``logits`` is a plain ``[tokens, vocab]`` tensor.

    Models that do not generate text, such as process reward models, return
    other shapes, which the sampler handles as they are.
    """
    return isinstance(logits, torch.Tensor) and not logits.is_nested and logits.dim() == 2


def _needs_sampling_row_copy(scheduled_requests: ScheduledRequests) -> bool:
    """Whether the sampling rows must be copied out of every-token logits before post-processing.

    The every-token rows can stay for the sampler only when every row is a
    requested context row (no other context request, whose single sampling row
    the sampler expects) and nothing edits a row before the sampler: no logits
    post-processor (per-request or batched), and no guided decoding, whose
    mask reads one row per request. A processor edits the row in place, so
    without the copy its edits would also land in the returned context logits.
    """
    return any(
        not request.py_return_context_logits for request in scheduled_requests.context_requests
    ) or any(
        getattr(request, "py_logits_post_processors", None)
        or getattr(request, "py_apply_batched_logits_processor", False)
        or getattr(request, "py_guided_decoding_params", None) is not None
        for request in scheduled_requests.all_requests()
    )


class DecoderRunner(ScheduledModelRunner):
    """Run scheduled decoder generation with its own buffers, graphs and metadata."""

    # Step-loop behaviour the model opted into (RuntimeHooks); all off unless it declares otherwise.
    runtime_hooks: RuntimeHooks = DEFAULT_RUNTIME_HOOKS
    # This engine's skip cache and step-input pack (None: the hook is off), active only during its own forward.
    _h2d_cache: H2DSkipCache | None = None
    _step_pack: StepInputPack | None = None
    # The copy plan the model declares (device_copy); empty by default, and then the engine has no copier.
    copy_plan: CopyPlan = CopyPlan()
    # This engine's copier (None: an empty plan), active only during its own forward.
    _copier: DeviceCopier | None = None
    # Whether a batch may keep the greedy tokens a forward sampled in place of the logits. False when the executor
    # runs a guided decoder, which reads the logits of every batch.
    keep_greedy_only_outputs = True
    # LLM(batched_logits_processor=...), from DecoderRunnerConfig. Called once
    # per step with the logits of every scheduled request that set
    # SamplingParams.apply_batched_logits_processor, before those requests' own
    # processors (see _execute_logit_post_processors).
    batched_logits_processor: Callable | None = None

    # Optional execution paths that a subclass can turn off.
    _context_warmups_supported = True
    _context_graph_promotion_supported = True
    _steady_gen_cache_supported = True
    _eager_workspace_reclaim_supported = True
    _deferred_decode_outputs_supported = True

    def __init__(
        self,
        model: torch.nn.Module,
        config: DecoderRunnerConfig,
        *,
        model_caller: ModelCaller,
        mapping: Mapping,
        dist: Distributed | None,
        moe_load_balancer: MoeLoadBalancer | None,
        sparse_attention_config: BaseSparseAttentionConfig | None,
        attention_runtime_features: AttentionRuntimeFeatures,
        get_runtime_tokens_per_gen_step: Callable[[int], int],
        warmup_timer: _WarmupTimer,
        iter_states: dict[str, Any],
        metrics: dict[str, float],
        mm_item_scheduler: MultimodalItemScheduler | None = None,
    ) -> None:
        self._model = model
        if config.compile_only_piecewise_graphs:
            assert isinstance(model, DecoderModelForCausalLM), (
                "compile_only_piecewise_graphs requires DecoderModelForCausalLM"
            )
            assert isinstance(model.model, PrefillCompiledModel), (
                "compile_only_piecewise_graphs requires a PrefillCompiledModel decoder body"
            )
        self._model_caller = model_caller
        self._mapping = mapping
        self._dist = dist
        self._agreement = WarmupAgreement(dist, mapping)
        self._moe_load_balancer = moe_load_balancer
        self._sparse_attention_config = sparse_attention_config
        self._attention_runtime_features = attention_runtime_features
        self._get_runtime_tokens_per_gen_step = get_runtime_tokens_per_gen_step
        self._warmup_timer = warmup_timer
        self._iter_states = iter_states
        self._metrics = metrics

        self._config = config
        self.runtime_hooks = runtime_hooks_of(model)
        self._h2d_cache = (
            H2DSkipCache(changed_span=self.runtime_hooks.h2d_changed_span)
            if self.runtime_hooks.skip_unchanged_h2d
            else None
        )
        if not self.runtime_hooks.pack_step_inputs:
            self._step_pack = None
        else:
            pack_device = torch.device("cuda", torch.cuda.current_device())
            pack_factory = self.runtime_hooks.step_input_pack_factory
            if pack_factory is not None:
                self._step_pack = pack_factory(pack_device)
            else:
                self._step_pack = StepInputPack(
                    pack_device,
                    parallel_scatter=self.runtime_hooks.pack_parallel_scatter,
                    in_graph=self.runtime_hooks.pack_in_graph,
                    early_copy=self.runtime_hooks.pack_early_copy,
                    step_epoch=self.runtime_hooks.pack_step_epoch,
                    prologue_op=self.runtime_hooks.pack_prologue_op,
                    numa_local_pinned_buffers=self.runtime_hooks.numa_local_pinned_buffers,
                )
        if self._step_pack is not None and self._step_pack.parallel_scatter:
            logger.info("[M3 host] step-input pack: parallel scatter for non-overlapping copies")
        if self._step_pack is not None and self._step_pack.in_graph:
            logger.info("[M3 host] step-input pack issued by the decode graph's prologue")
        if self._step_pack is not None and self._step_pack.early_copy:
            logger.info(
                "[M3 host] step-input pack: window uploaded ahead of the replay on a side copy stream"
            )
        if self._step_pack is not None and self._step_pack.epoch is not None:
            logger.info(
                "[M3 host] step epoch: one device counter bumped by the decode graph's prologue"
            )
        if self._step_pack is not None and self._step_pack.prologue_op is not None:
            logger.info(
                "[M3 host] step-input pack: the decode graph's prologue is one launch (scatter, header, epoch)"
            )
        if self._h2d_cache is not None and self._h2d_cache.changed_span:
            logger.info("[M3 host] changed metadata uploads stage only each row's changed span")
        self.copy_plan = copy_plan_of(model)
        check_one_copy_path(model, self.copy_plan, self.runtime_hooks)
        self._copier = (
            DeviceCopier(
                self.copy_plan,
                torch.device("cuda", torch.cuda.current_device()),
                numa_local_pinned_buffers=self.runtime_hooks.numa_local_pinned_buffers,
            )
            if self.copy_plan
            else None
        )
        if self._copier is not None:
            final = self.copy_plan.final_flush
            logger.info(
                f"[device copy] {len(self.copy_plan.merge)} merged sites, "
                f"{len(self.copy_plan.flush_after)} barriers, "
                f"parallel scatter {self.copy_plan.parallel_scatter}, final flush "
                + (
                    "eager"
                    if final is None
                    else f"in graph (early copy {final.early_copy}, "
                    f"one-launch prologue {final.prologue_op is not None}, step epoch {final.step_epoch})"
                )
            )
        # Heads that can project context logits eagerly; the model is fixed.
        self._context_logits_heads = context_logits_heads(
            model, mapping, is_spec_decode=config.is_spec_decode
        )

        self.forward_pass_callable = None
        # Optional in-graph sampling hook, registered by PyExecutor. Called at
        # the tail of _forward_step -- i.e. right after the LM head, and inside
        # capture_forward_fn -- so that for graph-capturable sampling tiers the
        # sampling lands at the end of the captured forward graph instead of
        # costing a separate launch. Left None when the sampler does not opt in.
        self.sample_in_graph_callable = None
        # Starts rebuilding each live beam's generated tokens for beam-search
        # requests, registered by PyExecutor from the sampler. Logits
        # post-processors read the result instead of the per-slot token lists
        # (see _start_beam_histories). Left None when the sampler has none.
        self.start_beam_histories_callable = None
        self.batched_logits_processor = config.batched_logits_processor
        # Stages (or clears) in-graph sampling state once the batch is settled.
        self._stage_in_graph_sampling = None
        # Set by warmup: whether a forward is the TRTLLM-Gen FMHA JIT warmup,
        # and the eager workspace reclaimer that serving forwards run under.
        self._trtllm_gen_jit_warmup = False
        self._eager_workspace_reclaimer: EagerWorkspaceReclaimer | None = None
        self._moe_workspace_reclaimer: CutlassWorkspaceReclaimer | None = None

        self._buffers = DecoderInputBuffers.for_config(self._config, self._use_beam_search)
        # Uploads the per-step metadata between decode replays (RuntimeHooks.stage_decode_inputs).
        self._host_uploader = HostUploader() if self.runtime_hooks.stage_decode_inputs else None
        if self._config.is_spec_decode and self.runtime_hooks.spec_step_fold is not None:
            self.runtime_hooks.spec_step_fold.bind_engine_buffers(
                self._buffers.input_ids_cuda,
                self._buffers.draft_tokens_cuda,
                self._buffers.previous_pos_id_offsets_cuda,
                self._buffers.previous_kv_lens_offsets_cuda,
                self._config.max_batch_size,
            )
        self._metadata = DecoderMetadata(
            config=self._config,
            mapping=mapping,
            model=model,
            buffers=self._buffers,
            attention_runtime_features=attention_runtime_features,
            host_uploader=self._host_uploader,
        )
        self._dummy_requests = self._make_dummy_requests()
        self._init_decoder_state()
        self._inputs = self._make_input_preparer(mm_item_scheduler)
        # An aggregated server's adaptive EPLB counts no step with context tokens on any rank, so
        # the token count exchange also carries every rank's context requests.
        self._inputs.gathers_step_contexts = bool(
            getattr(moe_load_balancer, "generation_steps_only", False)
        )
        self._inputs.decode_prologue = self.runtime_hooks.decode_prologue
        self._graphs = self._make_cuda_graphs()
        self._inputs.attach_cuda_graph_runners(
            self._graphs.cuda_graph_runner, self._graphs.breakable_cuda_graph_runner
        )
        self._metadata.keep_steady_growth_blocks = self._inputs.steady_decode_prepare_enabled
        self._initialize_moe_workspace_reclaimer()
        # Read through the model's extra attrs by the MegaMoE route staging, which drops padding rows.
        self._live_row_word = engine_word(model, mapping)
        self._warmup = DecoderWarmup(
            config=self._config,
            mapping=mapping,
            dist=dist,
            model=model,
            sparse_attention_config=sparse_attention_config,
            warmup_timer=warmup_timer,
            metrics=metrics,
            agreement=self._agreement,
            metadata=self._metadata,
            dummy_requests=self._dummy_requests,
            graphs=self._graphs,
            inputs=self._inputs,
            forward_warmup=self._forward_warmup,
            torch_compile_bypass=self._bypass_torch_compile,
            context_warmups_supported=self._context_warmups_supported,
            eager_workspace_reclaimable=self._eager_workspace_reclaim_supported,
            warmup_inputs=self._buffers.input_ids_cuda,
            context_logits_heads=self._context_logits_heads,
        )

    def _make_dummy_requests(self) -> DummyRequestFactory:
        """Build the factory of warmup and capture dummy requests."""
        return DummyRequestFactory(**self._dummy_requests_kwargs())

    def _make_input_preparer(
        self, mm_item_scheduler: MultimodalItemScheduler | None
    ) -> DecoderInputPreparer:
        """Build the input preparer over this runner's buffers."""
        return DecoderInputPreparer(
            **self._input_preparer_kwargs(mm_item_scheduler),
            attention_runtime_features=self._attention_runtime_features,
        )

    def _make_cuda_graphs(self) -> DecoderCudaGraphs:
        """Build the CUDA graph component; call after the input preparer."""
        return DecoderCudaGraphs(**self._cuda_graphs_kwargs(), inputs=self._inputs)

    def _dummy_requests_kwargs(self) -> dict[str, Any]:
        return dict(
            config=self._config,
            model=self._model,
            get_runtime_tokens_per_gen_step=self._get_runtime_tokens_per_gen_step,
            release_request_state=getattr(self._model, "release_request_state", None),
        )

    def _input_preparer_kwargs(
        self, mm_item_scheduler: MultimodalItemScheduler | None
    ) -> dict[str, Any]:
        draft_model = getattr(get_speculative_model(self._model), "draft_model", None)
        return dict(
            buffers=self._buffers,
            config=self._config,
            mapping=self._mapping,
            dist=self._dist,
            model=self._model,
            get_runtime_tokens_per_gen_step=self._get_runtime_tokens_per_gen_step,
            iter_states=self._iter_states,
            lora=self._lora,
            use_beam_search=self._use_beam_search,
            steady_gen_cache_supported=self._steady_gen_cache_supported,
            mm_item_scheduler=mm_item_scheduler,
            host_uploader=self._host_uploader,
            dspark_context_worker=getattr(draft_model, "is_dspark_context_worker", False) is True,
            drafter_takes_prompt_embeds=getattr(draft_model, "takes_prompt_embeds_rows", False)
            is True,
        )

    def _cuda_graphs_kwargs(self) -> dict[str, Any]:
        cuda_graph_runner = self._initialize_cuda_graph_runner()
        return dict(
            cuda_graph_runner=cuda_graph_runner,
            breakable_cuda_graph_runner=self._initialize_breakable_cuda_graph_runner(),
            config=self._config,
            mapping=self._mapping,
            model=self._model,
            sparse_attention_config=self._sparse_attention_config,
            metrics=self._metrics,
            dummy_requests=self._dummy_requests,
            agreement=self._agreement,
            metadata=self._metadata,
            get_runtime_tokens_per_gen_step=self._get_runtime_tokens_per_gen_step,
            dynamic_draft_len_mapping=self._dynamic_draft_len_mapping,
            lora=self._lora,
            forward_warmup=self._forward_warmup,
            torch_compile_bypass=self._bypass_torch_compile,
            context_promotion_supported=self._context_graph_promotion_supported,
            warmup_inputs=self._buffers.input_ids_cuda,
            moe_load_balancer=self._moe_load_balancer,
            on_discard_graphs=self._h2d_cache.clear if self._h2d_cache is not None else None,
        )

    @property
    def attn_metadata(self) -> AttentionMetadata | None:
        return self._metadata.attn_metadata

    @attn_metadata.setter
    def attn_metadata(self, value: AttentionMetadata | None) -> None:
        self._metadata.attn_metadata = value

    @property
    def spec_metadata(self) -> SpecMetadata | None:
        return self._metadata.spec_metadata

    @spec_metadata.setter
    def spec_metadata(self, value: SpecMetadata | None) -> None:
        self._metadata.spec_metadata = value

    @property
    def guided_decoder(self) -> CapturableGuidedDecoder | None:
        return self._inputs.guided_decoder

    @guided_decoder.setter
    def guided_decoder(self, value: CapturableGuidedDecoder | None) -> None:
        self._inputs.guided_decoder = value

    @property
    def cuda_graph_runner(self) -> CUDAGraphRunner:
        return self._graphs.cuda_graph_runner

    def replays_final_windows_only(self) -> bool:
        """See ``DecoderInputPreparer.replays_final_windows_only``."""
        return self._inputs.replays_final_windows_only()

    @torch.inference_mode()
    @with_model_extra_attrs(lambda self: self._model.extra_attrs)
    def forward(
        self,
        inputs: ScheduledInputs,
        *,
        resource_manager: ResourceManager,
        is_dummy: bool = False,
    ) -> Any:
        with (
            h2d_cache.active(self._h2d_cache),
            step_inputs.active(self._step_pack),
            device_copy.active(self._copier),
        ):
            try:
                return self._forward_decoder(inputs, resource_manager, is_dummy=is_dummy)
            except BaseException:
                # A failed step issues none of its packed copies, so forget the shadows recorded for them too.
                step_inputs.discard()
                if self._h2d_cache is not None:
                    self._h2d_cache.clear()
                # The copy plan's pack likewise: discarding it runs the staged copies' on_drop callbacks, so the
                # buffer owners forget the records they made for them.
                device_copy.discard()
                raise

    def _initialize_moe_workspace_reclaimer(self) -> None:
        """Create the native workspace owner for this runner's lifetime."""
        self._moe_workspace_reclaimer = None
        if (
            os.environ.get("TRTLLM_RECLAIM_WORKSPACE", "1") != "0"
            and not self._config.is_spec_decode
            and self._mapping.cp_size == 1
            and self._eager_workspace_reclaim_supported
            and not self._config.torch_compile_enabled
            and self._graphs.breakable_cuda_graph_runner is None
        ):
            self._moe_workspace_reclaimer = CutlassWorkspaceReclaimer()

    def warmup(self, resource_manager: ResourceManager) -> None:
        self._eager_workspace_reclaimer = None
        self._eager_workspace_reclaimer = self._warmup.run(resource_manager)
        if self._h2d_cache is not None:
            # Drop warmup shadows (including any from a discarded single-pass retry)
            # so they do not pin cleared private metadata buffers.
            self._h2d_cache.clear()

    def release_graphs(self, *, release_nccl_window_owners: bool = True) -> None:
        if self._host_uploader is not None:
            self._host_uploader.clear()
        if self._h2d_cache is not None:
            # Its shadows keep destinations' storages alive; clear before the
            # graphs' private metadata buffers are released below.
            self._h2d_cache.clear()
        self._graphs.release(release_nccl_window_owners=release_nccl_window_owners)

    def wait_for_input_copy(self) -> None:
        self._inputs.wait_for_input_copy()

    def register_sample_type_resolver(
        self, resolver: Callable | None, stage: Callable | None = None
    ) -> None:
        """Register how a batch maps to its sampling tier, for the graph key."""
        self._graphs.register_sample_type_resolver(resolver)
        self._stage_in_graph_sampling = stage

    def init_cuda_graph_lora_manager(
        self, lora_config: LoraConfig, lora_model: torch.nn.Module
    ) -> None:
        """Build LoRA preparation state for the current executor resources."""
        cuda_graph_manager = None
        if self._graphs.enabled:
            # For spec decode, each generation request contributes
            # max_draft_len + 1 tokens per forward pass.
            max_tokens_per_seq = (
                (self._config.original_max_draft_len + 1) if self._config.is_spec_decode else 1
            )
            cuda_graph_manager = make_cuda_graph_lora_manager(
                lora_model,
                lora_config,
                self.lora_model_config,
                self._config.max_batch_size,
                max_tokens_per_seq,
                self._config.max_num_tokens,
            )
        # Resource creation runs again after capacity estimation, once the old
        # executor has released its graphs, and replaces the graph manager.
        self._lora.cuda_graph_manager = cuda_graph_manager

    @property
    def lora_model_config(self) -> LoraModelConfig | None:
        return self._lora.model_config

    @lora_model_config.setter
    def lora_model_config(self, lora_model_config: LoraModelConfig | None) -> None:
        self._lora.model_config = lora_model_config

    def _init_decoder_state(self) -> None:
        """Initialize the mutable state read only by engine decoder execution."""
        self._lora = LoraParamBuilder(
            spec_config=self._config.spec_config,
            attn_backend=self._config.attention_backend,
            cuda_graph_manager=None,
        )
        self._dynamic_draft_len_mapping = compute_dynamic_draft_len_mapping(self._config)

    def _initialize_cuda_graph_runner(self) -> CUDAGraphRunner:
        runner_type = DSparkCUDAGraphRunner if self._dspark_confidence_enabled else CUDAGraphRunner
        cuda_graph_runner = runner_type(self._cuda_graph_runner_config())
        register_hooks = getattr(self._model, "register_cuda_graph_pre_replay_hooks", None)
        if register_hooks is not None:
            register_hooks(cuda_graph_runner)
        return cuda_graph_runner

    def _cuda_graph_runner_config(self) -> CUDAGraphRunnerConfig:
        sampling_variants = getattr(self._config.cuda_graph_config, "sampling_variants", None)
        return CUDAGraphRunnerConfig(
            use_cuda_graph=self._config.cuda_graph_config is not None,
            cuda_graph_padding_enabled=self._config.cuda_graph_padding_enabled,
            cuda_graph_batch_sizes=self._config.cuda_graph_batch_sizes,
            max_cuda_graph_batch_size=self._config.max_cuda_graph_batch_size,
            max_beam_width=self._config.max_beam_width,
            spec_config=self._config.spec_config,
            dynamic_draft_len_mapping=self._dynamic_draft_len_mapping,
            max_num_tokens=self._config.max_num_tokens,
            use_mrope=self._config.use_mrope,
            original_max_total_draft_tokens=self._config.original_max_total_draft_tokens,
            enable_attention_dp=self._config.enable_attention_dp,
            is_encoder_decoder=False,
            batch_size=self._config.max_batch_size,
            mapping=self._mapping,
            dist=self._dist,
            sparse_attention_config=self._sparse_attention_config,
            short_long_seq_len_threshold=self._short_long_seq_len_threshold(),
            private_metadata_buffers=self.runtime_hooks.skips_unchanged_metadata_uploads,
            prioritize_decode_graphs=self.runtime_hooks.prioritize_decode_graphs,
            stage_decode_inputs=self.runtime_hooks.stage_decode_inputs,
            skip_adp_count_gather=self.runtime_hooks.skip_adp_count_gather,
            enable_in_graph_sampling=self._config.enable_in_graph_sampling,
            sampling_variants=None if sampling_variants is None else frozenset(sampling_variants),
            # Speculative steps rewrite every input token and position, so
            # captured graphs can read the persistent buffers directly.
            static_input_ids=(
                self._buffers.input_ids_cuda
                if self._config.is_spec_decode and not self._config.use_mrope
                else None
            ),
            static_position_ids=(
                self._buffers.position_ids_cuda
                if self._config.is_spec_decode and not self._config.use_mrope
                else None
            ),
        )

    def _short_long_seq_len_threshold(self) -> int | None:
        """The total sequence length that splits the short and long decode graph families, or None for one family.

        Set by a sparse attention config that asks for the split, or by a model whose MSA
        policy stages identity selections for short sequences: a sequence within the
        top-k blocks attends every valid block. The short family runs the identity selection,
        so every token it attends must fit in the top-k blocks. The graph key estimates a
        sequence's length from host token counts, which under the overlap scheduler miss up to
        the in-flight step's accepted tokens; the identity threshold leaves one generation
        step's tokens of headroom for that.
        """
        sparse_config = self._sparse_attention_config
        if (
            isinstance(sparse_config, SeqLenAwareSparseAttentionConfig)
            and sparse_config.needs_separate_short_long_cuda_graphs()
        ):
            return sparse_config.seq_len_threshold
        if self.runtime_hooks.msa.short_sequence_identity:
            if not isinstance(sparse_config, MiniMaxM3SparseAttentionConfig):
                raise ValueError(
                    "MsaRuntimePolicy.short_sequence_identity requires a MiniMax-M3 sparse "
                    f"attention config, got {type(sparse_config).__name__}"
                )
            topk_span = sparse_config.sparse_topk_blocks * sparse_config.sparse_block_size
            return topk_span - self._get_runtime_tokens_per_gen_step(self._config.max_draft_len)
        return None

    def _initialize_breakable_cuda_graph_runner(self) -> BreakableCUDAGraphRunner | None:
        if self._config.prefill_cuda_graph_backend != PrefillCudaGraphBackend.BREAKABLE:
            return None

        prepare_inputs = input_buffers = None
        if isinstance(self._model, MultimodalModelMixin) and not keeps_text_prefill_body(
            self._model
        ):
            # Fused embeddings are new tensors every step, so replay must refresh them.
            decoder_model = self._model.language_model
            prepare_inputs = self._model.prepare_breakable_cuda_graph_inputs
            input_buffers = self._model.breakable_cuda_graph_input_buffers
        else:
            decoder_model = (
                self._model
                if isinstance(self._model, DecoderModelForCausalLM)
                else getattr(self._model, "llm", None)
            )
        if not isinstance(decoder_model, DecoderModelForCausalLM):
            raise ValueError("breakable prefill CUDA graph requires a decoder model body")
        # A load balancer whose layers join the captured graph says which deployments it supports.
        validate_parent_graph = getattr(
            self._moe_load_balancer, "validate_breakable_prefill_graph", None
        )
        if validate_parent_graph is not None:
            validate_parent_graph(decoder_model, self._config.prefill_cuda_graph_num_tokens)
        logger.info(
            f"Breakable prefill CUDA graphs on {type(decoder_model.model).__name__} "
            f"for num_tokens={self._config.prefill_cuda_graph_num_tokens}"
        )
        return BreakableCUDAGraphRunner(
            decoder_model.model,
            getattr(decoder_model, "prepare_breakable_cuda_graph_replay", None),
            prepare_inputs,
            self._all_ranks_replay
            if prepare_inputs is not None
            and self._config.enable_attention_dp
            and self._mapping.tp_size > 1
            else None,
            input_buffers,
            **({} if validate_parent_graph is None else {"capture_on_current_stream": True}),
        )

    def _all_ranks_replay(self, replayable: bool) -> bool:
        """Agree on a staged-input check across attention DP ranks, as the prefill graph vote does.

        Each rank checks its staged inputs during the forward, after that vote
        (DecoderInputPreparer), so every rank replays or every rank runs eagerly.
        With one TP rank there is nothing to agree on, as in the decode graph
        agreement (CUDAGraphRunner._agree_graph_shape).
        """
        return bool(self._dist.tp_allgather_int64([int(replayable)])[:, 0].all())

    @property
    def _use_beam_search(self) -> bool:
        return self._config.max_beam_width > 1

    def _forward_warmup(
        self,
        batch: ScheduledRequests,
        resource_manager: ResourceManager,
        *,
        enable_spec_decode: bool,
        runtime_draft_len: int,
        trtllm_gen_jit_warmup: bool = False,
    ) -> Any:
        """Run a dummy scheduled pass with this call's speculation values."""
        inputs = make_scheduled_inputs(
            batch,
            None,
            None,
            enable_spec_decode=enable_spec_decode,
            runtime_draft_len=runtime_draft_len,
        )
        previous = self._trtllm_gen_jit_warmup
        self._trtllm_gen_jit_warmup = trtllm_gen_jit_warmup
        try:
            return self.forward(inputs, resource_manager=resource_manager, is_dummy=True)
        finally:
            self._trtllm_gen_jit_warmup = previous

    def _forward_decoder(
        self,
        forward_inputs: ScheduledInputs,
        resource_manager: ResourceManager,
        *,
        is_dummy: bool,
    ) -> Any:
        scheduled_requests = forward_inputs.batch
        if self.cuda_graph_runner is not None and self.cuda_graph_runner.multistep_enabled:
            self.cuda_graph_runner.last_multistep_replay_key = None
        if (
            getattr(self._inputs, "_dspark_context_worker", False)
            and not is_dummy
            and any(not request.is_dummy for request in scheduled_requests.generation_requests)
        ):
            raise RuntimeError("A V4.1 DSpark context worker cannot serve generation requests")
        new_tensors_device = forward_inputs.new_tensors_device
        cache_indirection_buffer = forward_inputs.cache_indirection_buffer
        gather_context_logits = forward_inputs.gather_context_logits
        enable_spec_decode = forward_inputs.enable_spec_decode
        runtime_draft_len = forward_inputs.runtime_draft_len
        kv_cache_manager = resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        assert kv_cache_manager is not None, "the legacy runner requires a KV cache manager"
        semantic_requests = scheduled_requests
        output_plan = (
            ContextLogitsPlan.for_batch(
                self._context_logits_heads,
                semantic_requests,
                is_spec_decode=self._config.is_spec_decode or enable_spec_decode,
                returns_full_context_logits=getattr(
                    self._model, "returns_full_context_logits", False
                ),
            )
            if gather_context_logits and self._mapping.is_last_pp_rank()
            else None
        )
        context_plan = (
            output_plan if output_plan is not None and output_plan.project_in_forward else None
        )
        scheduled_requests = self._graphs.attention_dp_execution_batch(
            scheduled_requests, runtime_draft_len
        )
        draft_kv_cache_manager = get_draft_kv_cache_manager(
            self._config.spec_config, resource_manager
        )

        attn_metadata = self._metadata.setup_attention(kv_cache_manager, draft_kv_cache_manager)
        if isinstance(attn_metadata, TrtllmAttentionMetadata):
            attn_metadata.trtllm_gen_jit_warmup = self._trtllm_gen_jit_warmup
        if enable_spec_decode:
            spec_resource_manager, spec_tree_manager = get_spec_managers(resource_manager)
            spec_metadata = self._metadata.setup_speculative(spec_resource_manager)
            assert spec_metadata is not None
            update_spec_metadata(
                spec_metadata,
                self._config,
                scheduled_requests,
                attn_metadata,
                spec_tree_manager=spec_tree_manager,
                runtime_draft_len=runtime_draft_len,
            )
        else:
            spec_resource_manager = None
            spec_metadata = None

        moe_load_balancer = self._moe_load_balancer
        from tensorrt_llm._torch.pyexecutor.ced_replay import uses_private_decoder_cache

        ced_enabled = uses_private_decoder_cache(
            getattr(self._model, "model", None), kv_cache_manager
        )
        graph_requests, promoted_context_request_ids = self.make_graph_batch(
            scheduled_requests,
            kv_cache_manager,
            enable_spec_decode=enable_spec_decode,
            runtime_draft_len=runtime_draft_len,
        )

        # Attention-DP ranks sampling from shards of a shared head agree on the sampling variant
        # through the padding exchange (sync_group_all_greedy_sample).
        sampling_mode = None
        if samples_from_adp_head_shards(spec_metadata, self._mapping):
            sampling_mode = one_model_sampling_mode(graph_requests.all_requests(), spec_metadata)
        with self._graphs.pad_batch(
            graph_requests, resource_manager, runtime_draft_len, sampling_mode=sampling_mode
        ) as padded_graph_requests:
            # Callee already no-ops when use_mrope=False, but the Python call /
            # frame setup itself is non-trivial under high concurrency. Gating
            # at the caller avoids that overhead for non-mrope models.
            if self._config.use_mrope:
                self._inputs.pad_batch_seed_mrope_delta_cache(padded_graph_requests)

            # Refresh is_all_greedy_sample for the *current* batch BEFORE the
            # CUDA graph key is built below. The key includes this flag to pick
            # the argmax vs advanced-sampling graph variant; populate (inside
            # _prepare_inputs) runs later and fills the matching GPU buffers.
            # Without this pre-scan the key would use the previous iteration's
            # stale value and could replay the advanced graph against
            # unpopulated (greedy) buffers, hanging the run (e.g. MTP nextn>=2).
            if spec_metadata is not None:
                spec_metadata.update_is_all_greedy_sample(padded_graph_requests.all_requests())
                sync_group_all_greedy_sample(
                    spec_metadata,
                    self._mapping,
                    self._dist,
                    cuda_graph_runner=self.cuda_graph_runner,
                    batch=padded_graph_requests,
                    confidence_enabled=self._dspark_confidence_enabled,
                )
                validate_dspark_draft_sampling(
                    spec_metadata,
                    confidence_enabled=self._dspark_confidence_enabled,
                )

            selection = self._graphs.select(
                padded_graph_requests,
                resource_manager,
                enable_spec_decode=enable_spec_decode,
                attn_metadata=attn_metadata,
                spec_metadata=spec_metadata,
                draft_tokens_cuda=self._buffers.draft_tokens_cuda
                if self._config.is_spec_decode
                else None,
                new_tensors_device=new_tensors_device,
                spec_resource_manager=spec_resource_manager,
                promoted_context_request_ids=promoted_context_request_ids,
            )
            key = selection.key
            use_lora_graph = selection.use_lora_graph

            if context_plan is not None and key is not None and promoted_context_request_ids:
                # Every context is a promoted one-row final chunk, so its logits
                # are decode-sized and need no bounded projection; replay the graph.
                context_plan = None
            can_run_graph = (
                key is not None
                and context_plan is None
                and not (ced_enabled and scheduled_requests.num_context_requests > 0)
            )
            if (
                key is None
                and not is_dummy
                and spec_metadata is not None
                and scheduled_requests.num_context_requests == 0
            ):
                self._graphs.warn_uncaptured_sampling_variant(spec_metadata)
            if can_run_graph:
                attn_metadata = selection.attn_metadata
                spec_metadata = selection.spec_metadata
                execution_requests = padded_graph_requests
                execution_promoted_context_ids = promoted_context_request_ids
            else:
                attn_metadata = self._metadata.attn_metadata
                if enable_spec_decode:
                    spec_metadata = self._metadata.spec_metadata
                else:
                    spec_metadata = None
                execution_requests = scheduled_requests
                execution_promoted_context_ids = frozenset()

            # Stage in-graph sampling now that the batch is settled: the staged
            # scatter width has to match the batch the forward actually runs on,
            # which differs between the graph (padded) and eager (unpadded)
            # branches above. Falling back to eager also means no graph replays,
            # so the tier is dropped and the sampler runs after the forward.
            #
            # Promoted one-token contexts join the graph batch's generation
            # requests, but sample_async is handed the original scheduled batch,
            # which excludes them. Staging a tier here would sample rows that
            # are then discarded and advance those requests' Philox streams an
            # extra time, so keep those steps on the eager path.
            if self._stage_in_graph_sampling is not None:
                staged_sample_type = (
                    key.sample_type
                    if can_run_graph and not execution_promoted_context_ids
                    else SampleType.FULL
                )
                self._stage_in_graph_sampling(execution_requests, staged_sample_type)

            # Fill slot-ID buffer for scatter inside draft loop
            if enable_spec_decode and spec_tree_manager is not None:
                spec_tree_manager.slot_storage.fill_all_slot_ids(
                    execution_requests.context_requests,
                    execution_requests.generation_requests,
                )

            # Open the pack only for an already captured graph. It is issued
            # after input preparation or on the replay path.
            if (
                self.runtime_hooks.pack_step_inputs
                and can_run_graph
                and not self.cuda_graph_runner.is_warmup_only
                and not self.cuda_graph_runner.needs_capture(key)
            ):
                step_inputs.begin()
            # The copy plan's pack, under the same condition, for a model that declares a plan.
            if (
                self._copier is not None
                and self._copier.merges
                and can_run_graph
                and not self.cuda_graph_runner.is_warmup_only
                and not self.cuda_graph_runner.needs_capture(key)
            ):
                device_copy.begin()
            with self._cuda_graph_metadata_prepare_scope(
                attn_metadata,
                key,
                execution_requests,
                execution_promoted_context_ids,
                enable_spec_decode=enable_spec_decode,
            ):
                prepared = self._inputs.prepare_inputs(
                    execution_requests,
                    kv_cache_manager,
                    attn_metadata,
                    spec_metadata,
                    new_tensors_device,
                    cache_indirection_buffer,
                    resource_manager,
                    can_run_graph,
                    execution_promoted_context_ids,
                    use_lora_graph=use_lora_graph,
                    enable_spec_decode=enable_spec_decode,
                    runtime_draft_len=runtime_draft_len,
                    is_dummy=is_dummy,
                    gather_context_logits=gather_context_logits,
                )
            observe_step_contexts = getattr(moe_load_balancer, "observe_step_contexts", None)
            if observe_step_contexts is not None:
                # Every rank's context requests from this forward's count exchange (promoted final
                # contexts included), this rank's promoted ones and every rank's tokens as the MoE
                # launch takes them, before the balancer's iteration begins and before any MoE
                # layer runs.
                observe_step_contexts(
                    self._inputs.step_contexts,
                    promoted=len(execution_promoted_context_ids),
                    tokens=getattr(attn_metadata, "all_rank_num_tokens", None),
                    execution_tokens=prepared.kwargs["input_ids"].size(dim=0),
                )
            if self._step_pack is not None and self._step_pack.issue_after_prepare:
                # The model's pack is issued here, before the input-copy event below (no-op when it is not open).
                step_inputs.flush()
            inputs = prepared.kwargs
            runtime_draft_len = prepared.runtime_draft_len
            if moe_warmup_placement.active() and not torch.cuda.is_current_stream_capturing():
                # The warmup expert placement counts only the live rows (no attention-DP
                # dummies or graph padding) and, with min_pos, rows far into their response.
                moe_warmup_placement.set_live_rows(execution_requests, runtime_draft_len)
            # A drafter that keeps its context KV in the target's KV cache manager binds this step's
            # requests to their draft pages from host state, so outside CUDA graphs.
            spec_worker = None
            if spec_metadata is not None:
                speculative_model = get_speculative_model(self._model)
                spec_worker = getattr(speculative_model, "spec_worker", None)
                if spec_worker is not None:
                    draft_model = getattr(speculative_model, "draft_model", None)
                    spec_worker.prepare_capture(draft_model, spec_metadata)
                    spec_worker.prepare_managed_draft_cache(
                        draft_model,
                        spec_metadata,
                        attn_metadata,
                        resource_manager,
                    )
            if execution_promoted_context_ids:
                self._inputs.record_promoted_iter_states(scheduled_requests)
            self._inputs.record_input_copy()

            if (
                can_run_graph
                and not is_dummy
                and getattr(self._inputs, "_dspark_device_budget", None) is not None
            ):
                self._inputs._apply_device_window_prologue(inputs, new_tensors_device)

            def run_model(model_inputs: dict[str, Any]) -> Any:
                with MoeLoadBalancerIterContext(moe_load_balancer):
                    return self._forward_step(
                        model_inputs,
                        enable_spec_decode=enable_spec_decode,
                        runtime_draft_len=runtime_draft_len,
                        is_dummy=is_dummy,
                        gather_context_logits=gather_context_logits,
                    )

            def postprocess_inputs(model_inputs: dict[str, Any]) -> None:
                self._inputs.postprocess_inputs(
                    model_inputs,
                    enable_spec_decode=enable_spec_decode,
                    runtime_draft_len=runtime_draft_len,
                )

            pending_beam_histories = self._start_beam_histories(semantic_requests)

            graph_key = key if can_run_graph else None
            # Only for a model whose kernels read the word. Warmup and capture keep every row;
            # otherwise the attention metadata says whether the requests own equal rows.
            if self._live_row_word.read_by_kernels:
                self._live_row_word.write(
                    ALL_ROWS
                    if is_dummy
                    else forward_word(
                        execution_requests.all_requests(),
                        num_contexts=attn_metadata.num_contexts,
                        seq_lens=attn_metadata.seq_lens,
                    )
                )
            captures_model_body = self._graphs.captures_model_body(graph_key)
            # The encoder can hold the GIL while it waits on the device, so the host functions of
            # the previous graph replay must run first.
            if needs_multimodal_encoder(inputs.get("multimodal_params")):
                drain_captured_hostfuncs()
            with (
                self._maybe_bypass_torch_compile(bypass=context_plan is not None),
                context_logits_scope(context_plan),
            ):
                outputs = self._graphs.run(
                    graph_key,
                    inputs,
                    run_model,
                    postprocess_inputs,
                    attn_metadata=attn_metadata,
                    draft_kv_cache_manager=draft_kv_cache_manager,
                    moe_load_balancer=moe_load_balancer,
                    enable_spec_decode=enable_spec_decode,
                    gather_context_logits=gather_context_logits,
                    static_inputs_staged=prepared.static_inputs_staged,
                    pre_replay_staged=prepared.pre_replay_staged,
                    position_id_offsets=(
                        self._buffers.previous_pos_id_offsets_cuda
                        if enable_spec_decode
                        and not self._config.disable_overlap_scheduler
                        and attn_metadata.kv_cache_manager is not None
                        else None
                    ),
                    is_dummy=is_dummy,
                )
            # No-op unless a pack was opened above and the replay did not issue it.
            step_inputs.flush()
            device_copy.flush()
            if context_plan is not None and context_plan.handled:
                outputs = dict(outputs) if isinstance(outputs, dict) else {"logits": outputs}
                outputs["context_logits_handled"] = True
            if captures_model_body:
                return outputs

            # The worker's post-forward hook: it queues this step's draft histories on the KV cache
            # manager, which publishes them once the forward is done (for the KV rewind and the next
            # step's binding). Warmup and dummy forwards are skipped.
            if spec_worker is not None and not is_dummy:
                graph_runner = self._graphs.cuda_graph_runner
                if graph_runner is None or not graph_runner.is_warmup_only:
                    spec_worker.snapshot_managed_draft_history()

            if self.forward_pass_callable is not None:
                self.forward_pass_callable()

            # The plan stores and shortens every-token logits itself, below,
            # when it did not project in the forward (the model returns every
            # prompt row) or the step holds encoder replay rows, which sit ahead
            # of some requests' prompt rows.
            plan_stores_full_rows = (
                output_plan is not None
                and not output_plan.handled
                and (not output_plan.project_in_forward or bool(output_plan.replay_rows))
            )
            if (
                gather_context_logits
                and not plan_stores_full_rows
                # Earlier pipeline stages hold placeholder logits; the last
                # stage's context logits reach them as a result diff.
                and self._mapping.is_last_pp_rank()
                and not (self._config.is_spec_decode or enable_spec_decode)
                and isinstance(outputs, dict)
                and _holds_token_rows(outputs.get("logits"))
                and not outputs.get("context_logits_handled", False)
                and _needs_sampling_row_copy(semantic_requests)
            ):
                # Without the plan the LM head projected every context token of
                # every context request. Post-processors and guided-decoding
                # masks edit a copy in the plan's layout, one sampling row per
                # context request; the every-token rows stay unedited and
                # HandleLogits stores their context logits when the step is
                # sampled, after the previous batch is harvested.
                outputs = {
                    **outputs,
                    "logits": sampling_rows_from_full_rows(
                        semantic_requests.context_requests, outputs["logits"]
                    ),
                    FULL_CONTEXT_LOGITS_KEY: outputs["logits"],
                    "context_logits_handled": True,
                }
            if isinstance(outputs, dict) and outputs.get(GREEDY_TOKENS_KEY) is not None:
                outputs = self._logits_for_greedy_tokens(semantic_requests, outputs)
            if plan_stores_full_rows:
                # A custom LM head can return all physical rows. Normalize them
                # before post-processors, HandleLogits and sampling share the result.
                logits = outputs.get("logits") if isinstance(outputs, dict) else None
                if isinstance(logits, torch.Tensor) and not logits.is_nested and logits.ndim == 2:
                    outputs = {
                        **outputs,
                        "logits": output_plan.store_full_logits(logits),
                        "context_logits_handled": True,
                    }
            self._execute_logit_post_processors(semantic_requests, outputs, pending_beam_histories)

            if not isinstance(outputs, dict):
                return outputs
            outputs = self._restore_attention_dp_semantic_outputs(semantic_requests, outputs)
            return {**outputs, "runtime_draft_len": runtime_draft_len}

    @contextmanager
    def _maybe_bypass_torch_compile(self, bypass: bool = False) -> Iterator[None]:
        """Force eager execution for auxiliary work and ordinary CUDA graphs."""
        if not self._config.compile_only_piecewise_graphs or not bypass:
            yield
            return
        with self._model.model.bypass():
            yield

    def _bypass_torch_compile(self) -> contextlib.AbstractContextManager[None]:
        """Run auxiliary warmups and ordinary CUDA graph capture eagerly."""
        return self._maybe_bypass_torch_compile(bypass=True)

    @record_workflow_scope(
        "trtllm::model_forward", metadata_factory=_model_forward_workflow_metadata
    )
    def _model_forward(self, *, is_dummy: bool, **kwargs: Any) -> Any:
        """Invoke the model within the configured workspace reclamation scopes."""
        assert self._model_caller is not None
        reclaimer = self._eager_workspace_reclaimer
        metadata = kwargs["attn_metadata"]
        reclaim_scope = (
            reclaimer.forward(metadata)
            if reclaimer is not None
            and not is_dummy
            and isinstance(metadata, TrtllmAttentionMetadata)
            else contextlib.nullcontext()
        )
        moe_reclaimer = self._moe_workspace_reclaimer
        moe_scope = contextlib.nullcontext()
        if moe_reclaimer is not None:
            moe_scope = moe_reclaimer.forward(warmup=is_dummy, num_tokens=metadata.num_tokens)
        with reclaim_scope, moe_scope:
            return self._model_caller(moe_graph_padding=self._inputs.moe_graph_padding, **kwargs)

    @nvtx_range("_apply_prompt_embeds_overlay")
    def _apply_prompt_embeds_overlay(
        self, inputs: dict[str, Any], dst_rows: torch.Tensor, src_rows: torch.Tensor
    ) -> dict[str, Any]:
        """Overwrite ``input_ids`` rows ``dst_rows`` ([K] int64) with ``src_rows`` ([K, H]).

        Runs after ``preprocess_inputs`` so overlap-scheduler tokens are already in
        ``input_ids``.
        """
        if getattr(self._model, "fuses_prompt_embeds", False):
            # Multimodal wrappers write the rows after fusing image rows.
            return {**inputs, "prompt_embeds_overlay": (dst_rows, src_rows)}
        input_ids = inputs["input_ids"]
        embeds = self._model.embed_prompt_tokens(input_ids)
        embeds.index_copy_(0, dst_rows, src_rows.to(embeds.dtype))
        return {
            **inputs,
            **self._model.prompt_embeds_model_inputs(input_ids, dst_rows),
            "input_ids": None,
            "inputs_embeds": embeds,
        }

    @nvtx_range("_forward_step")
    def _forward_step(
        self,
        inputs: dict[str, Any],
        *,
        enable_spec_decode: bool,
        runtime_draft_len: int,
        is_dummy: bool,
        gather_context_logits: bool = False,
    ) -> dict[str, Any]:
        # Lets a model start work that reads only graph inputs beside the input corrections.
        inputs = self._inputs.preprocess_inputs(
            inputs,
            enable_spec_decode=enable_spec_decode,
            runtime_draft_len=runtime_draft_len,
            mark_prologue_start=getattr(
                getattr(self._model, "model", None), "mark_prologue_start", None
            ),
        )
        prompt_embeds_overlay = inputs.pop("prompt_embeds_overlay", None)
        # Later pipeline stages receive hidden states, not embeddings.
        if prompt_embeds_overlay is not None and self._mapping.is_first_pp_rank():
            inputs = self._apply_prompt_embeds_overlay(inputs, *prompt_embeds_overlay)
        spec_metadata = inputs.get("spec_metadata")
        gather_ids = spec_metadata.gather_ids if spec_metadata is not None else None

        # For simplicity, just return all the the logits if we have special gather_ids
        # from speculative decoding.
        dspark_metadata = inputs.get("spec_metadata")
        if isinstance(dspark_metadata, DSparkSpecMetadata):
            # CED retains the final context row and all verification rows.
            # Distinguish that sparse gather from a real all-context request.
            dspark_metadata._requires_all_context_logits = bool(gather_context_logits)
        try:
            outputs = self._model_forward(
                **inputs,
                is_dummy=is_dummy,
                return_context_logits=gather_ids is not None or gather_context_logits,
            )
        finally:
            if isinstance(dspark_metadata, DSparkSpecMetadata):
                # Do not let a later direct caller inherit engine-only proof
                # that dropping non-final context rows is safe.
                dspark_metadata._requires_all_context_logits = None

        if self._config.without_logits:
            return outputs

        if isinstance(outputs, dict):
            # If the model returns a dict, get the logits from it. All other keys are kept.
            logits = outputs.get("logits", None)
            # If the logits are not found, no further processing is needed.
            if logits is None:
                return outputs
        else:
            # If the model returns a single tensor, assume it is the logits and wrap it in a dict.
            logits = outputs
            outputs = {"logits": logits}

        # If we have special gather_ids, gather the logits
        if gather_ids is not None:
            outputs["logits"] = logits[gather_ids]

        # Sample at the tail of the forward pass, so that under CUDA graph
        # capture the sampling kernels are recorded as part of this graph. The
        # hook is a no-op unless the sampler staged a graph-capturable tier for
        # this batch.
        #
        # Only the last PP rank runs the LM head. The others get a placeholder
        # that is the right shape but never filled, so a shape check waves it
        # through and they would sample garbage every step -- discarded, but
        # not free. _execute_logit_post_processors skips them for this reason.
        if self.sample_in_graph_callable is not None and self._mapping.is_last_pp_rank():
            self.sample_in_graph_callable(outputs)

        return outputs

    @staticmethod
    def _apply_logits_processors(
        request: LlmRequest,
        logits_processors: list[Callable],
        logits_rows: torch.Tensor,
        token_ids: list[list[int]],
    ) -> None:
        """Run a request's own processors on its rows.

        logits_rows is the request's rows as [beams, 1, vocab], one per entry of
        token_ids; the processors edit it in place.
        """
        for lp in logits_processors:
            lp_params = inspect.signature(lp).parameters

            assert 4 <= len(lp_params) <= 5, (
                "Logit post processor signature must match the `LogitsProcessor` interface "
                "defined in `tensorrtllm.sampling_params`."
            )
            lp(request.py_request_id, logits_rows, token_ids, None, None)

    def _logits_for_greedy_tokens(
        self, scheduled_requests: ScheduledRequests, outputs: dict
    ) -> dict:
        """Replace greedy tokens sampled by the forward with logits when a request needs logits.

        A forward that samples greedily in place of the LM head returns the head's input
        alongside the tokens. When any generation request needs more than its greedy token,
        the logits come from that input eagerly, followed by the in-graph sampling and the
        logits post-processing the forward skipped. Returns the outputs to use: ``outputs``
        itself, or a new dict (a replayed graph's outputs dict is reused by later replays).
        """
        if (
            self.keep_greedy_only_outputs
            and self._config.max_beam_width == 1
            and scheduled_requests.num_context_requests == 0
            # An idle attention-DP rank runs a dummy row for an empty batch, whose outputs are restored from logits.
            and len(scheduled_requests.generation_requests) > 0
            and all(
                greedy_tokens_usable(request) for request in scheduled_requests.generation_requests
            )
        ):
            return outputs
        outputs = dict(outputs)
        outputs.pop(GREEDY_TOKENS_KEY)
        hidden_states = outputs.pop(GREEDY_HIDDEN_STATES_KEY)
        # One row per generation request: every row is a last token.
        outputs["logits"] = self._model.logits_processor.forward(
            hidden_states, self._model.lm_head, None, True
        )
        if self.sample_in_graph_callable is not None and self._mapping.is_last_pp_rank():
            self.sample_in_graph_callable(outputs)
        return outputs

    def _apply_batched_logits_processor(
        self, requests: list[tuple[LlmRequest, torch.Tensor, list[list[int]]]]
    ) -> None:
        """Call the batched processor once, then each collected request's own processors.

        requests holds (request, rows, token_ids) for every request the walk
        collected, in scheduling order. Each rows entry is the request's rows as
        [beams, 1, vocab], the rows its own processors see, which the callback
        edits in place. The stream is the one the logits live on, for processors that
        synchronize on it as the interface documents.

        A request's own processors run after the batched one, so the ones the LLM
        adds to the end of that list (the thinking budget, Whisper's suppressed
        tokens) keep the last word on its rows.
        """
        stream_ptr = torch.cuda.current_stream(requests[0][1].device).cuda_stream
        self.batched_logits_processor(
            [request.py_request_id for request, _, _ in requests],
            [rows for _, rows, _ in requests],
            [token_ids for _, _, token_ids in requests],
            stream_ptr,
            [request.py_client_id for request, _, _ in requests],
        )
        for request, rows, token_ids in requests:
            logits_processors = getattr(request, "py_logits_post_processors", None)
            if logits_processors:
                self._apply_logits_processors(request, logits_processors, rows, token_ids)

    def _start_beam_histories(
        self, scheduled_requests: ScheduledRequests
    ) -> tuple[list[LlmRequest], PendingBeamHistories] | None:
        """Start copying the live beam histories that logits post-processors will read.

        Under beam search, request.get_tokens(beam_idx) is the list of tokens
        appended to slot beam_idx, which stops matching the hypothesis that slot
        holds as soon as the search reorders its beams; the corrected paths are
        only written back when the request finishes. Processors get each live
        beam's real history instead, gathered for all such requests in one pass.
        The gather and its copy are queued before the forward pass, so the
        processors wait for the copy rather than for the forward pass.
        """
        if self.start_beam_histories_callable is None or not self._mapping.is_last_pp_rank():
            return None
        batched = self.batched_logits_processor is not None
        beam_requests = [
            request
            for request in scheduled_requests.generation_requests
            if (
                getattr(request, "py_logits_post_processors", None)
                or (batched and getattr(request, "py_apply_batched_logits_processor", False))
            )
            and request.get_beam_width_by_iter(for_next_iteration=False) > 1
        ]
        if not beam_requests:
            return None
        return beam_requests, self.start_beam_histories_callable(beam_requests)

    def _execute_logit_post_processors(
        self,
        scheduled_requests: ScheduledRequests,
        outputs: dict,
        pending_beam_histories: tuple[list[LlmRequest], PendingBeamHistories] | None = None,
    ) -> None:
        """Apply logit post processors (in-place modify outputs Tensors) if any.

        A request's own processors run as the walk reaches it, except for the
        requests that asked for the LLM's batched processor: those are collected
        on the way and handed to it in one call once the walk is done, so it
        sees every such request of the step at once, and their own processors
        run after it (see _apply_batched_logits_processor).

        pending_beam_histories is what _start_beam_histories returned for this
        step.
        """

        if not (self._mapping.is_last_pp_rank()):
            return

        if not isinstance(outputs, dict) or "logits" not in outputs:
            # TODO: support models that don't return outputs as dict
            return

        logits_tensor = outputs["logits"]
        if logits_tensor is None:
            # Greedy tokens sampled by the forward; _logits_for_greedy_tokens supplied
            # logits instead whenever a request needed them.
            return

        batched = self.batched_logits_processor is not None
        # Written inline: both scans run for every scheduled request each step.
        if not any(
            getattr(request, "py_logits_post_processors", None)
            or (batched and getattr(request, "py_apply_batched_logits_processor", False))
            for request in scheduled_requests.all_requests()
        ):
            return

        vocab_shard = outputs.get("logits_vocab_shard", False)
        gather_mapping = self._mapping
        if vocab_shard and gather_mapping.enable_attention_dp:
            if gather_mapping.has_cp_helix():
                gather_mapping = gather_mapping.repurpose_helix_cp_to_tp()
            if not gather_mapping.tp_group_shares_requests:
                raise RuntimeError(
                    "vocabulary-sharded spec-worker logits require a TP group that shares "
                    "requests under attention DP"
                )

        if vocab_shard:
            # The spec worker kept the logits vocabulary-sharded (this TP
            # rank's columns). A post-processor sees the whole vocabulary, so
            # gather them only for requests with processors. The ranks in
            # gather_mapping's TP group schedule the same requests.
            from tensorrt_llm._torch.distributed import allgather

            gathered = allgather(logits_tensor, gather_mapping, dim=-1)
            assert isinstance(gathered, torch.Tensor)
            logits_tensor = gathered.float()
            # Drop the vocabulary's TP padding, as the LM head's own gather
            # does.
            vocab_size = getattr(getattr(self._model, "lm_head", None), "num_embeddings", None)
            if vocab_size is not None:
                logits_tensor = logits_tensor[..., :vocab_size]

        # Per request: each beam's history, and whether that beam already finished.
        beam_histories: dict[int, tuple[list[list[int]], list[bool]]] = {}
        if pending_beam_histories is not None:
            beam_requests, pending = pending_beam_histories
            beam_histories = {
                id(request): entry
                for request, entry in zip(
                    beam_requests, zip(pending.wait(), pending.finished_beams())
                )
            }

        context_logits_handled = outputs.get("context_logits_handled", False)
        logits_row_offset = 0
        # (request, rows, token_ids) of each request that uses the batched processor.
        batched_requests: list[tuple[LlmRequest, torch.Tensor, list[list[int]]]] = []
        # (step rows, live beam indices, processed copy) for the requests whose
        # finished beams were left out; copied back once the batched call is done.
        batched_write_backs: list[tuple[torch.Tensor, list[int], torch.Tensor]] = []
        request_groups = (
            (scheduled_requests.context_requests, True),
            (scheduled_requests.generation_requests, False),
        )

        for requests, is_context_request in request_groups:
            for request in requests:
                if is_context_request:
                    beam_width = 1
                    row_stride = context_logits_rows(
                        request, context_logits_handled=context_logits_handled
                    )
                else:
                    # Verification packs the sampled row followed by its draft rows.
                    # Beam search reserves the full admission width even when fewer
                    # beams are live. Only the leading live rows are processed.
                    beam_width = request.get_beam_width_by_iter(for_next_iteration=False)
                    draft_tokens = getattr(request, "py_draft_tokens", None)
                    row_stride = 1 + len(draft_tokens) if draft_tokens else request.py_beam_width

                logits_processors = getattr(request, "py_logits_post_processors", None)
                apply_batched = batched and getattr(
                    request, "py_apply_batched_logits_processor", False
                )
                if logits_processors or apply_batched:
                    if (
                        not is_context_request
                        and getattr(request, "py_verify_len", None) is not None
                    ):
                        raise RuntimeError(
                            "logits post-processors (per-request or batched) are not supported "
                            "with DSpark ragged verification: the processor interface assumes one "
                            "uniform row stride and would modify another request's packed logits "
                            "after a short verify window"
                        )
                    # The beams whose rows the processors get; a finished beam's row
                    # is discarded when the search harvests it this step.
                    live_beams = None
                    if is_context_request:
                        token_ids = [request.get_tokens(0)]
                    elif (entry := beam_histories.get(id(request))) is not None:
                        histories, finished = entry
                        prompt = request.get_tokens(0)[: request.py_prompt_len]
                        if any(finished):
                            live_beams = [b for b in range(beam_width) if not finished[b]]
                        token_ids = [
                            prompt + histories[b] for b in (live_beams or range(beam_width))
                        ]
                    else:
                        token_ids = [request.get_tokens(beam_idx) for beam_idx in range(beam_width)]
                    if is_context_request and (
                        not request.is_last_context_chunk
                        # A remote-tail source hands its prompt off before the
                        # decoder layers: its rows are placeholders, and the
                        # generation worker samples the first real token.
                        or getattr(request, "py_csa2_remote_tail_mode", None) == "source"
                    ):
                        # Only the last chunk's row is sampled from. get_tokens(0)
                        # is the whole prompt during chunked prefill, and after a
                        # pause the prompt also holds the tokens generated so far,
                        # so the token count does not tell the chunks apart.
                        logits_row_offset += row_stride
                        continue

                    # A context request is sampled from the last of its rows.
                    sampled_row = (
                        logits_row_offset + row_stride - 1
                        if is_context_request
                        else logits_row_offset
                    )
                    # The request's rows as [beam_width, 1, vocab]; a view, so
                    # edits land in the step's logits.
                    logits_rows = logits_tensor[sampled_row : sampled_row + beam_width].view(
                        beam_width, 1, -1
                    )
                    write_back = None
                    if live_beams is not None:
                        if not live_beams:
                            logits_row_offset += row_stride
                            continue
                        # The live beams' rows, in beam order; a copy, written
                        # back to their own rows once the processors ran.
                        step_rows = logits_rows
                        logits_rows = step_rows[live_beams]
                        write_back = (step_rows, live_beams, logits_rows)
                    if apply_batched:
                        batched_requests.append((request, logits_rows, token_ids))
                        if write_back is not None:
                            batched_write_backs.append(write_back)
                    elif logits_processors:
                        self._apply_logits_processors(
                            request, logits_processors, logits_rows, token_ids
                        )
                        if write_back is not None:
                            step_rows[live_beams] = logits_rows
                logits_row_offset += row_stride

        if batched_requests:
            self._apply_batched_logits_processor(batched_requests)
            for rows, beams, processed in batched_write_backs:
                rows[beams] = processed

        if vocab_shard:
            # Graph replay reuses the output buffers. Preserve the shard and its
            # padding, copying back only this rank's processed vocabulary columns.
            shard = outputs["logits"]
            start = gather_mapping.tp_rank * shard.shape[-1]
            local = logits_tensor[..., start : start + shard.shape[-1]]
            shard[..., : local.shape[-1]].copy_(local)

    def _cuda_graph_metadata_prepare_scope(
        self,
        attn_metadata: AttentionMetadata,
        key: KeyType | None,
        scheduled_requests: ScheduledRequests,
        promoted_context_request_ids: frozenset[int],
        *,
        enable_spec_decode: bool,
    ) -> contextlib.AbstractContextManager[Any]:
        """Allow derived outputs only when this forward owns a decode graph.

        Both capture/warmup and replay execute _preprocess_inputs before model
        consumers, and it recomputes the kv-lens metadata. A speculative graph
        qualifies unless a separate draft KV manager is swapped in around it.
        """
        defer = getattr(attn_metadata, "defer_cuda_graph_decode_outputs", None)
        if (
            defer is not None
            and isinstance(key, KeyType)
            and attn_metadata.is_cuda_graph is True
            and key.num_contexts == 0
            and (
                attn_metadata.draft_kv_cache_manager is None
                if enable_spec_decode
                else key.draft_len == 0
            )
            and scheduled_requests.num_context_requests == 0
            and scheduled_requests.num_generation_requests > 0
            and not promoted_context_request_ids
            and not self._use_beam_search
            and self._deferred_decode_outputs_supported
            and self._mapping.cp_size == 1
        ):
            return defer()
        return contextlib.nullcontext()

    def make_graph_batch(
        self,
        scheduled_requests: ScheduledRequests,
        kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None,
        *,
        enable_spec_decode: bool,
        runtime_draft_len: int,
    ) -> tuple[ScheduledRequests, frozenset[int]]:
        """The batch ``forward`` hands to the CUDA-graph runner.

        Final one-token context requests are promoted into a decode-shaped
        graph candidate when the engine configuration allows it; otherwise the
        scheduled batch is returned as is with no promoted ids. The executor
        evaluates it right after scheduling (enable_packed_sync packs the
        runner's attention-DP padding vector into its post-schedule exchange,
        see ``PyTorchModelEngine.make_graph_batch``) and obtains exactly the
        rows the runner would gather in the forward.
        """
        from tensorrt_llm._torch.pyexecutor.ced_replay import uses_private_decoder_cache

        return self._graphs.promote_final_contexts(
            scheduled_requests,
            kv_cache_manager,
            enable_spec_decode=enable_spec_decode,
            runtime_draft_len=runtime_draft_len,
            ced_enabled=uses_private_decoder_cache(
                getattr(self._model, "model", None), kv_cache_manager
            ),
        )

    @staticmethod
    def _restore_attention_dp_semantic_outputs(
        scheduled_requests: ScheduledRequests, outputs: dict[str, Any]
    ) -> dict[str, Any]:
        if not scheduled_requests.is_attention_dp_phase_idle:
            return outputs
        # The sampler sees the original empty batch, never the execution row.
        # Copy the map because CUDA graph outputs are retained across replays.
        return {**outputs, "logits": outputs["logits"][:0]}

    # Scheduler-facing state stays on the input owner that stages each layout.

    @property
    def _dspark_context_worker(self) -> bool:
        return getattr(self._inputs, "_dspark_context_worker", False) is True

    @property
    def _dspark_confidence_enabled(self):
        return self._inputs._dspark_confidence_enabled

    @property
    def _dspark_trims_submitted_tokens(self):
        return self._inputs._dspark_trims_submitted_tokens

    @property
    def _dspark_sps_cost_table(self):
        return self._inputs._dspark_sps_cost_table

    @property
    def _dspark_exact_candidate_cells(self):
        return self._inputs._dspark_exact_candidate_cells

    @property
    def _dspark_exact_identity_words(self):
        return self._inputs._dspark_exact_identity_words

    @property
    def _dspark_device_budget(self):
        return getattr(self._inputs, "_dspark_device_budget", None)

    @_dspark_device_budget.setter
    def _dspark_device_budget(self, value) -> None:
        self._inputs._dspark_device_budget = value

    @property
    def steady_mtp_reads_output_rows(self) -> bool:
        """Whether steady MTP graph prepare can read the previous step's output rows."""
        return self._graphs.enabled and self._inputs.steady_decode_prepare_enabled

    def prepare_multistep_decode(
        self, request: LlmRequest, outputs: dict[str, Any], followups: int
    ) -> "MultistepDecodeGraph | None":
        """Prepare a single-request CUDA graph chain from this iteration's replay."""
        from tensorrt_llm._torch.pyexecutor.multistep_decode_graph import (
            DecodeGraphInputs,
            DecodeGraphOutputs,
        )

        graphs = self.cuda_graph_runner
        key = graphs.last_multistep_replay_key if graphs is not None else None
        if key is None or outputs.get("verify_lens") is not None:
            logger.info_once(
                "Multi-step graph requires a full decode replay",
                key="multistep_requires_full_replay",
            )
            return None
        if tuple(graphs.graph_metadata[key]["attn_metadata"].request_ids) != (
            request.py_request_id,
        ):
            logger.info_once(
                "Multi-step graph requires metadata for the current request",
                key="multistep_requires_current_request",
            )
            return None
        width = key.draft_len + 1
        result = DecodeGraphOutputs(
            tokens=outputs["new_tokens"].view(-1),
            next_tokens=outputs["next_new_tokens"].view(-1),
            draft_tokens=outputs["next_draft_tokens"].view(-1),
            accepted=outputs["new_tokens_lens"].view(-1),
            nonfinite=outputs.get(NONFINITE_REQUEST_FLAGS_KEY),
        )
        if (
            result.tokens.numel() != width
            or result.next_tokens.numel() != width
            or result.draft_tokens.numel() != width - 1
            or result.accepted.numel() != 1
        ):
            logger.info_once(
                "Multi-step graph requires fixed-width sampler outputs",
                key="multistep_requires_uniform_outputs",
            )
            return None
        bindings = DecodeGraphInputs(
            input_ids=graphs.shared_static_tensors["input_ids"][:width],
            draft_tokens=self._buffers.draft_tokens_cuda.view(-1)[: width - 1],
            position_offsets=self._buffers.previous_pos_id_offsets_cuda[:width],
            kv_offsets=self._buffers.previous_kv_lens_offsets_cuda[:1],
        )
        # Modeling V2 updates the Engram lookback inside the decode child.
        tensors = (
            bindings.input_ids,
            bindings.draft_tokens,
            bindings.position_offsets,
            bindings.kv_offsets,
            result.tokens,
            result.next_tokens,
            result.draft_tokens,
            result.accepted,
        )
        if result.nonfinite is not None:
            tensors += (result.nonfinite,)
        return graphs.prepare_multistep_chain(bindings, result, tensors, followups)

    @property
    def previous_request_ids(self):
        return self._inputs.previous_request_ids

    @property
    def previous_verify_lens(self):
        return self._inputs.previous_verify_lens

    @property
    def has_previous_device_draft(self):
        return self._inputs.has_previous_device_draft

    def ragged_verify_token_buckets(self, padded_bs: int):
        return self._inputs.ragged_verify_token_buckets(padded_bs)

    def fit_ragged_verify_lens(self, *args, **kwargs):
        return self._inputs.fit_ragged_verify_lens(*args, **kwargs)

    def _get_spec_worker(self):
        """Return the initialized speculative worker, including on a wrapped model."""
        return getattr(get_speculative_model(self._model), "spec_worker", None)
