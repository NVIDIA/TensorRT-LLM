# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model setup shared by every executor: process setup, loading, capacity and compilation."""

import math
import os
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch._dynamo.config

import tensorrt_llm.bindings.internal.userbuffers as ub
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionBackend,
    AttentionRuntimeFeatures,
)
from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
from tensorrt_llm._torch.autotuner import AutoTuner, NvMMHConfig
from tensorrt_llm._torch.compilation.backend import Backend
from tensorrt_llm._torch.distributed import Distributed
from tensorrt_llm._torch.distributed.communicator import init_pp_comm
from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.base_checkpoint_loader import BaseCheckpointLoader
from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
from tensorrt_llm._torch.moe.expert_statistic import ExpertStatistic
from tensorrt_llm._torch.moe.fused_moe.configurable_moe import ConfigurableMoE
from tensorrt_llm._torch.nccl_graph_policy import configure_nccl_graph_policy
from tensorrt_llm._torch.nccl_window_tensor_scope import install_eager_nccl_window_tensor_scopes
from tensorrt_llm._torch.pyexecutor.engine.cuda_graph import plan_cuda_graphs
from tensorrt_llm._torch.pyexecutor.engine.model_call import ModelCaller
from tensorrt_llm._torch.pyexecutor.engine.multimodal import (
    setup_mm_encoder_attn_metadata,
    setup_mm_encoder_cuda_graphs,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import PrefillCompiledModel
from tensorrt_llm._torch.pyexecutor.engine.runners.encoder import EncoderRunner
from tensorrt_llm._torch.pyexecutor.engine.runners.mm_encoder import MultimodalEncoderRunner
from tensorrt_llm._torch.pyexecutor.layerwise_nvtx_marker import LayerwiseNvtxMarker
from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
from tensorrt_llm._torch.pyexecutor.runtime_hooks import runtime_hooks_of
from tensorrt_llm._torch.utils import set_torch_compiling
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.inputs.registry import InputProcessor, create_input_processor
from tensorrt_llm.llmapi.llm_args import (
    DecodingBaseConfig,
    PrefillCudaGraphBackend,
    TorchCompileConfig,
    TorchLlmArgs,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping


def _infer_max_seq_len_from_config(model: torch.nn.Module) -> int:
    if hasattr(model, "model_config") and model.model_config:
        model_config = model.model_config.pretrained_config
        rope_scaling = getattr(model_config, "rope_scaling", None)
        rope_factor = 1
        if rope_scaling is not None:
            rope_type = rope_scaling.get("type", rope_scaling.get("rope_type"))
            if rope_type not in ("su", "longrope", "llama3", "yarn"):
                rope_factor = rope_scaling.get("factor", 1.0)

        # Step 1: Find the upper bound of max_seq_len
        inferred_max_seq_len = 2048
        max_position_embeddings = getattr(model_config, "max_position_embeddings", None)
        if max_position_embeddings is None and hasattr(model_config, "text_config"):
            max_position_embeddings = getattr(
                model_config.text_config, "max_position_embeddings", None
            )
        if max_position_embeddings is not None:
            inferred_max_seq_len = max_position_embeddings

        # Step 2: Scale max_seq_len with rotary scaling
        if rope_factor != 1:
            inferred_max_seq_len = int(math.ceil(inferred_max_seq_len * rope_factor))
            logger.warning(
                f"max_seq_len is scaled to {inferred_max_seq_len} by rope scaling {rope_factor}"
            )

        return inferred_max_seq_len

    default_max_seq_len = 8192
    logger.warning(
        f"Could not infer max_seq_len from model config, using default value: {default_max_seq_len}"
    )
    return default_max_seq_len


def infer_max_seq_len(model: torch.nn.Module) -> int:
    """The longest sequence the loaded model supports."""
    # Vision encoders may expose their own sequence-length inference.
    if hasattr(model, "infer_max_seq_len"):
        return model.infer_max_seq_len()
    return _infer_max_seq_len_from_config(model)


def resolve_max_seq_len(model: torch.nn.Module, max_seq_len: int | None) -> int:
    """Clamp the requested max_seq_len to what the loaded model supports."""
    # Allow user to override the inferred max_seq_len with a warning.
    allow_long_max_model_len = os.getenv("TLLM_ALLOW_LONG_MAX_MODEL_LEN", "0").lower() in [
        "1",
        "true",
        "yes",
        "y",
    ]
    inferred_max_seq_len = infer_max_seq_len(model)

    if max_seq_len is None:
        logger.info(f"max_seq_len is not specified, using inferred value {inferred_max_seq_len}")
        return inferred_max_seq_len
    if inferred_max_seq_len < max_seq_len:
        if allow_long_max_model_len:
            logger.warning(
                f"User specified max_seq_len is larger than the config in the model config file "
                f"({inferred_max_seq_len}). Setting max_seq_len to user's specified value {max_seq_len}. "
            )
        else:
            # NOTE: py_executor_creator makes sure that the executor uses this
            # smaller value as its max_seq_len too.
            logger.warning(
                f"Specified {max_seq_len=} is larger than what the model can support "
                f"({inferred_max_seq_len}). Setting max_seq_len to {inferred_max_seq_len}. "
            )
            return inferred_max_seq_len
    return max_seq_len


def resolve_max_num_tokens(
    max_num_tokens: int | None, *, max_seq_len: int, max_batch_size: int
) -> int:
    """Clamp the requested max_num_tokens to max_seq_len * max_batch_size."""
    # Modified from tensorrt_llm/_bootstrap.py check_max_num_tokens
    if max_num_tokens is None:
        max_num_tokens = max_seq_len * max_batch_size
    if max_num_tokens > max_seq_len * max_batch_size:
        logger.warning(
            f"max_num_tokens ({max_num_tokens}) shouldn't be greater than "
            f"max_seq_len * max_batch_size ({max_seq_len * max_batch_size}), "
            f"specifying to max_seq_len * max_batch_size ({max_seq_len * max_batch_size})."
        )
        max_num_tokens = max_seq_len * max_batch_size
    return max_num_tokens


@dataclass
class CompiledModel:
    """A model after compilation, and the caller that runs it."""

    model: torch.nn.Module
    caller: ModelCaller
    backend: Backend | None
    prefill_only: bool
    nccl_window_tensor_scope_hooks: list


def _eager_decoder_scope(model: torch.nn.Module) -> torch.nn.Module:
    """Return the eager decoder scope under any compile or prefill wrapper."""
    scope = model.model
    if isinstance(scope, PrefillCompiledModel):
        scope = scope.eager_model
    return getattr(scope, "_orig_mod", scope)


def apply_torch_compile(
    model: torch.nn.Module, backend: Backend, *, llm_args: TorchLlmArgs, fullgraph: bool
) -> tuple[torch.nn.Module, bool]:
    """Compile the eager model scope; return the model and whether only prefill is compiled."""
    prefill_only = False
    apply_llm_torch_compile = getattr(model, "apply_llm_torch_compile", None)
    if isinstance(model, DecoderModelForCausalLM):
        eager_model = _eager_decoder_scope(model)
        compiled_model = torch.compile(eager_model, backend=backend, fullgraph=fullgraph)
        prefill_only = (
            llm_args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.PIECEWISE
            and (
                llm_args.torch_compile_config.compile_only_piecewise_graphs
                or not model.use_fx_for_pcg_fallback
            )
        )
        model.model = (
            PrefillCompiledModel(eager_model, compiled_model) if prefill_only else compiled_model
        )
    elif callable(apply_llm_torch_compile):
        # Avoid nesting a new wrapper around the previous compile.
        llm = getattr(model, "llm", None)
        compiled_model = getattr(llm, "model", None)
        if hasattr(compiled_model, "_orig_mod"):
            llm.model = compiled_model._orig_mod
        # TODO: Move this contract to MultimodalModelMixin once
        # multimodal models consistently expose their LLM compile scope.
        apply_llm_torch_compile(backend=backend, fullgraph=fullgraph)
    else:
        eager_model = getattr(model, "_orig_mod", model)
        model = torch.compile(eager_model, backend=backend, fullgraph=fullgraph)
    return model, prefill_only


def remove_torch_compile(model: torch.nn.Module) -> torch.nn.Module:
    """Restore the eager model scope; return the model."""
    if isinstance(model, DecoderModelForCausalLM):
        model.model = _eager_decoder_scope(model)
        return model
    apply_llm_torch_compile = getattr(model, "apply_llm_torch_compile", None)
    if callable(apply_llm_torch_compile):
        llm = getattr(model, "llm", None)
        compiled_model = getattr(llm, "model", None)
        if hasattr(compiled_model, "_orig_mod"):
            llm.model = compiled_model._orig_mod
        return model
    return getattr(model, "_orig_mod", model)


def _init_userbuffers(
    mapping: Mapping, llm_args: TorchLlmArgs, *, hidden_size: int, max_num_tokens: int
) -> bool:
    """Initialize UserBuffers for torch.compile fusion.

    Returns True when UserBuffers is initialized with multicast active. Returns
    False otherwise; after a multicast fallback, a unicast communicator may
    remain initialized for non-fused callers.
    """
    if mapping.tp_size <= 1 or mapping.pp_size > 1:
        return False

    # The userbuffers bootstrap exchanges CUDA memory handles over raw
    # MPI_COMM_WORLD collectives (userbuffers-host.cpp). Under non-MPI
    # orchestrators (Ray sets TLLM_DISABLE_MPI) every worker holds a
    # 1-rank MPI world, so importer ranks would receive uninitialized
    # bytes instead of peer handles and crash in
    # cuMemImportFromShareableHandle with 'operation not supported'.
    if mpi_disabled():
        logger.info(
            "Disabling userbuffers: its bootstrap requires MPI, which is "
            "disabled under this orchestrator."
        )
        return False

    # Disable UB for unsupported platforms
    if not ub.ub_supported():
        return False
    if os.environ.get("UB_SKIPMC") is not None:
        logger.info(
            "Disabling userbuffers: UB_SKIPMC is set, and the fused "
            "UserBuffers allreduce kernels require multicast."
        )
        return False
    # NCCL_SYMMETRIC strategy no longer requires UserBuffer allocator initialization.
    # It uses NCCLWindowAllocator from ncclUtils directly.
    if llm_args.allreduce_strategy == "NCCL_SYMMETRIC":
        # Skip UB initialization for NCCL_SYMMETRIC - it uses NCCLWindowAllocator directly
        return False
    buffer_size = hidden_size * max_num_tokens * 2
    ub.initialize_userbuffers_manager(
        mapping.tp_size,
        mapping.pp_size,
        mapping.cp_size,
        mapping.rank,
        mapping.gpus_per_node,
        buffer_size,
    )
    if not ub.ub_mc_supported():
        logger.warning(
            "Disabling userbuffers: multicast is unavailable after "
            "UserBuffers initialization; fused UserBuffers allreduce "
            "kernels require multicast."
        )
        return False

    return True


def compile_model(
    model: torch.nn.Module,
    *,
    llm_args: TorchLlmArgs,
    mapping: Mapping,
    dist: Distributed | None,
    max_num_tokens: int,
    prefill_capture_num_tokens: list[int],
) -> CompiledModel:
    """Compile the model, or install the eager NCCL window tensor scopes, and
    wrap the result in a model caller."""
    torch_compile_config = llm_args.torch_compile_config
    prefill_cuda_graph_backend = llm_args.prefill_cuda_graph_backend
    torch_compile_enabled = bool(torch_compile_config is not None)
    torch_compile_fullgraph = (
        torch_compile_config.enable_fullgraph
        if torch_compile_config is not None
        else TorchCompileConfig.model_fields["enable_fullgraph"].default
    )
    compile_only_piecewise_graphs = (
        torch_compile_config.compile_only_piecewise_graphs
        if torch_compile_config is not None
        else TorchCompileConfig.model_fields["compile_only_piecewise_graphs"].default
    )
    torch_compile_inductor_enabled = (
        torch_compile_config.enable_inductor
        if torch_compile_config is not None
        else TorchCompileConfig.model_fields["enable_inductor"].default
    )
    torch_compile_piecewise_cuda_graph = (
        prefill_cuda_graph_backend == PrefillCudaGraphBackend.PIECEWISE
    )
    torch_compile_enable_userbuffers = (
        torch_compile_config.enable_userbuffers
        if torch_compile_config is not None
        else TorchCompileConfig.model_fields["enable_userbuffers"].default
    )
    torch_compile_max_num_streams = (
        torch_compile_config.max_num_streams
        if torch_compile_config is not None
        else TorchCompileConfig.model_fields["max_num_streams"].default
    )

    backend = None
    prefill_only = False
    nccl_window_tensor_scope_hooks = []
    # A forward without peers cannot allocate NCCL window leases. DWDP
    # peers are separate from the model-parallel communicator's world size.
    window_scopes_enabled = dist is not None and (dist.world_size > 1 or mapping.dwdp_enabled)

    backend_num_streams = None
    try:
        if torch_compile_enabled:
            # Validate model-owned combines before changing the compile policy.
            for module in model.modules():
                if (
                    isinstance(module, ConfigurableMoE)
                    and module.unfinalized_combine_fn is not None
                ):
                    module.backend.validate_compiled_unfinalized_output()
            set_torch_compiling(True)
            if mpi_disabled() and mapping.world_size > 1:
                # Resolve the device-mesh dims the compiled forward reads
                # (mapping.tp_group & friends) while still eager: the
                # DeviceMesh resolver is compiler-disabled and must never
                # run under tracing; once memoized these reads trace as
                # constants.
                _ = mapping.tp_group
                _ = mapping.pp_group
                _ = mapping.cp_group
                if mapping.moe_ep_size > 1:
                    _ = mapping.moe_tp_group
                    _ = mapping.moe_ep_group
            # torch.compile traces AllReduce.forward, whose lazy MNNVL
            # workspace rescale cannot allocate inside the traced region -
            # grow the workspaces to the engine maximum up front.
            num_mnnvl_allreduces = 0
            for module in model.modules():
                if isinstance(module, MNNVLAllReduce):
                    module.prescale_workspace(max_num_tokens, model.config.hidden_size)
                    num_mnnvl_allreduces += 1
            if num_mnnvl_allreduces:
                logger.info(
                    f"Pre-scaled the MNNVL allreduce workspace for "
                    f"{num_mnnvl_allreduces} modules to cover "
                    f"max_num_tokens={max_num_tokens} before "
                    "torch.compile."
                )
            use_ub = torch_compile_enable_userbuffers and _init_userbuffers(
                mapping,
                llm_args,
                hidden_size=model.config.hidden_size,
                max_num_tokens=max_num_tokens,
            )
            backend_num_streams = Backend.Streams(
                [torch.cuda.Stream() for _ in range(torch_compile_max_num_streams - 1)]
            )
            backend = Backend(
                torch_compile_inductor_enabled,
                enable_userbuffers=use_ub,
                enable_piecewise_cuda_graph=(torch_compile_piecewise_cuda_graph),
                capture_num_tokens=prefill_capture_num_tokens,
                max_num_streams=torch_compile_max_num_streams,
                mapping=mapping,
            )
            if compile_only_piecewise_graphs and not isinstance(model, DecoderModelForCausalLM):
                raise ValueError(
                    "TorchCompileConfig."
                    "compile_only_piecewise_graphs=True is "
                    "only supported for DecoderModelForCausalLM models."
                )

            model, prefill_only = apply_torch_compile(
                model, backend, llm_args=llm_args, fullgraph=torch_compile_fullgraph
            )
            torch._dynamo.config.cache_size_limit = DYNAMO_RECOMPILE_LIMIT
        else:
            set_torch_compiling(False)
            if window_scopes_enabled:
                nccl_window_tensor_scope_hooks = install_eager_nccl_window_tensor_scopes(model)
    except Exception as e:
        traceback.print_exception(Exception, e, e.__traceback__)
        raise e
    caller = ModelCaller(
        model,
        compile_backend=backend,
        aux_streams=backend_num_streams,
        prefill_compile_only=prefill_only,
        nccl_window_scopes_enabled=window_scopes_enabled,
    )
    return CompiledModel(
        model=model,
        caller=caller,
        backend=backend,
        prefill_only=prefill_only,
        nccl_window_tensor_scope_hooks=nccl_window_tensor_scope_hooks,
    )


_DEEP_GEMM_PDL_CONFIGURED = False
# Dynamo recompile limit of a compiled model; PyExecutor applies it again on its
# worker thread, since torch keeps each Dynamo config value per thread.
DYNAMO_RECOMPILE_LIMIT = 16


def _configure_deep_gemm_pdl() -> None:
    global _DEEP_GEMM_PDL_CONFIGURED
    if _DEEP_GEMM_PDL_CONFIGURED:
        return

    from tensorrt_llm import deep_gemm

    deep_gemm.set_pdl(os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1")
    _DEEP_GEMM_PDL_CONFIGURED = True


def init_process_setup(mapping: Mapping, dist: Distributed | None) -> None:
    """Configure the process-wide state a model executor needs before loading."""
    configure_nccl_graph_policy(dist)
    _configure_deep_gemm_pdl()
    if mapping.has_pp():
        init_pp_comm(mapping)
    if dist is not None:
        ExpertStatistic.create(dist.rank)


def configure_autotuner_nvmmh(llm_args: TorchLlmArgs) -> None:
    """Install the engine's nvMatmulHeuristics policy on the process AutoTuner.

    Runs before model construction because CuTe DSL runners may enumerate
    tactics while modules are built. The policy is process-wide, so engines
    that share a process should use the same config; target and draft engines
    share the LLM args and therefore the policy.
    """
    # Partial test doubles of TorchLlmArgs may omit the field.
    config = getattr(llm_args, "autotuner_nvmmh_config", None)
    if config is None and AutoTuner._instance is None:
        return
    if config is not None:
        from tensorrt_llm._torch.custom_ops import cutedsl_matmul_heuristics

        if not cutedsl_matmul_heuristics.IS_NVMMH_AVAILABLE:
            logger.warning_once(
                "autotuner_nvmmh_config is set but nvMatmulHeuristics cannot "
                "be imported; CuTe DSL GEMM/BMM runners tune their full "
                "tactic space.",
                key="autotuner_nvmmh_unavailable",
            )
    AutoTuner.get().nvmmh_config = (
        None if config is None else NvMMHConfig(max_tactics=config.max_tactics)
    )


def create_model_loader(
    llm_args: TorchLlmArgs,
    mapping: Mapping,
    *,
    spec_config: DecodingBaseConfig | None,
    max_num_tokens: int,
    max_seq_len: int | None,
    model_weights_memory_tag: str | None = None,
    model_weights_restore_mode=None,
) -> ModelLoader:
    """Create the loader that opens the checkpoint and can reload weights later."""
    return ModelLoader(
        llm_args=llm_args,
        mapping=mapping,
        spec_config=spec_config,
        sparse_attention_config=llm_args.sparse_attention_config,
        max_num_tokens=max_num_tokens,
        max_seq_len=max_seq_len,
        lora_config=llm_args.lora_config,
        model_weights_memory_tag=model_weights_memory_tag,
        model_weights_restore_mode=model_weights_restore_mode,
    )


def create_engine_input_processor(model_path: str, llm_args: TorchLlmArgs) -> InputProcessor:
    """Create the checkpoint's input processor with the multimodal options the engine applies."""
    input_processor_kwargs = {}
    video_pruning_rate = llm_args.multimodal_config.video_pruning_rate
    if video_pruning_rate is not None:
        input_processor_kwargs["video_pruning_rate"] = video_pruning_rate
    if llm_args.multimodal_config.vision_gpu_normalize:
        input_processor_kwargs["vision_gpu_normalize"] = True
    return create_input_processor(
        model_path,
        tokenizer=None,
        checkpoint_format=llm_args.checkpoint_format,
        trust_remote_code=llm_args.trust_remote_code,
        **input_processor_kwargs,
    )


def prepare_loaded_model(model: torch.nn.Module, llm_args: TorchLlmArgs) -> None:
    """Give the model its extra attributes and the requested NVTX markers."""
    # AutoModelForCausalLM sets extra_attrs; a model passed in through
    # `model=`, such as a test stub, may not have it.
    if not hasattr(model, "extra_attrs"):
        model.extra_attrs = {}
    if llm_args.enable_layerwise_nvtx_marker:
        layerwise_nvtx_marker = LayerwiseNvtxMarker()
        module_prefix = "Model"
        if (
            model.model_config
            and model.model_config.pretrained_config
            and model.model_config.pretrained_config.architectures
        ):
            module_prefix = "|".join(model.model_config.pretrained_config.architectures)
        layerwise_nvtx_marker.register_hooks(model, module_prefix)


def resolve_attention_backend(
    model: torch.nn.Module, llm_args: TorchLlmArgs
) -> type[AttentionBackend]:
    """Select the attention backend, with the model's sparse attention parameters."""
    sparse_attention_config = model.model_config.sparse_attention_config
    sparse_params = (
        sparse_attention_config.to_sparse_params(
            pretrained_config=model.model_config.pretrained_config
        )
        if sparse_attention_config is not None
        else None
    )
    backend = get_attention_backend(llm_args.attn_backend, sparse_params=sparse_params)
    # A model may declare a subclass of that backend, and with it the subclass's metadata class
    # (RuntimeHooks.attention_backend_cls); any other declared class is rejected.
    declared = runtime_hooks_of(model).attention_backend_cls
    if declared is None:
        return backend
    if not (isinstance(declared, type) and issubclass(declared, backend)):
        declared_name = declared.__qualname__ if isinstance(declared, type) else repr(declared)
        raise ValueError(
            f"{type(model).__name__} declares the attention backend {declared_name} "
            "(RuntimeHooks.attention_backend_cls), which is not a subclass of "
            f"{backend.__qualname__}, the backend the engine resolved for this model and configuration."
        )
    logger.info_once(
        f"Using the model-declared attention backend {declared.__qualname__} (a subclass of "
        f"{backend.__qualname__})",
        key=f"model_declared_attention_backend_{declared.__qualname__}",
    )
    return declared


@dataclass(frozen=True)
class EncoderBuild:
    """An encoder runner built from a checkpoint, with the loader that owns its weights."""

    runner: EncoderRunner | MultimodalEncoderRunner
    model_loader: ModelLoader
    model_config: ModelConfig
    max_batch_size: int
    max_num_tokens: int
    max_seq_len: int


@dataclass(frozen=True)
class _LoadedEncoder:
    model: torch.nn.Module
    model_loader: ModelLoader
    max_beam_width: int
    max_batch_size: int
    max_num_tokens: int
    max_seq_len: int
    prefill_capture_num_tokens: list[int]


@contextmanager
def _load_encoder(
    llm_args: TorchLlmArgs,
    *,
    model_path: str,
    checkpoint_loader: BaseCheckpointLoader,
    mapping: Mapping,
    dist: Distributed,
) -> Iterator[_LoadedEncoder]:
    """Load the checkpoint's model and resolve its capacity; the loader is cleaned up on a raise."""
    init_process_setup(mapping, dist)
    configure_autotuner_nvmmh(llm_args)
    max_beam_width, max_num_tokens, max_seq_len, max_batch_size = llm_args.get_runtime_sizes()
    model_loader = create_model_loader(
        llm_args,
        mapping,
        spec_config=None,
        max_num_tokens=max_num_tokens,
        max_seq_len=max_seq_len,
    )
    try:
        # Encoder executors run without a MoE load balancer: encode_only has one rank,
        # and scheduled encoders reject the setting.
        model, _ = model_loader.load(checkpoint_dir=model_path, checkpoint_loader=checkpoint_loader)
        prepare_loaded_model(model, llm_args)
        max_seq_len = resolve_max_seq_len(model, max_seq_len)
        max_num_tokens = resolve_max_num_tokens(
            max_num_tokens, max_seq_len=max_seq_len, max_batch_size=max_batch_size
        )
        plan = plan_cuda_graphs(
            llm_args.cuda_graph_config,
            llm_args.prefill_capture_num_tokens,
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            max_seq_len=max_seq_len,
            decode_tokens_per_request=1,
        )
        yield _LoadedEncoder(
            model=model,
            model_loader=model_loader,
            max_beam_width=max_beam_width,
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            max_seq_len=max_seq_len,
            prefill_capture_num_tokens=plan.prefill_num_tokens,
        )
    except BaseException:
        model_loader.cleanup()
        raise


@contextmanager
def build_encoder_runner(
    llm_args: TorchLlmArgs,
    *,
    model_path: str,
    checkpoint_loader: BaseCheckpointLoader,
    mapping: Mapping,
    dist: Distributed,
) -> Iterator[EncoderBuild]:
    """Load and compile the checkpoint's model and build an encoder runner for it.

    The loader is cleaned up when building or the ``with`` body raises, so the executor
    constructed in the body takes the loader over only once it exists.

    Args:
        llm_args: The resolved arguments.
        model_path: The checkpoint directory.
        checkpoint_loader: The loader for the checkpoint's format.
        mapping: The parallel mapping of this rank.
        dist: The communicator across the model's ranks.

    Yields:
        The runner with its loader, model config and resolved capacity.
    """
    with _load_encoder(
        llm_args,
        model_path=model_path,
        checkpoint_loader=checkpoint_loader,
        mapping=mapping,
        dist=dist,
    ) as loaded:
        compiled = compile_model(
            loaded.model,
            llm_args=llm_args,
            mapping=mapping,
            dist=dist,
            max_num_tokens=loaded.max_num_tokens,
            prefill_capture_num_tokens=loaded.prefill_capture_num_tokens,
        )
        runner = EncoderRunner.create(
            compiled.model,
            llm_args=llm_args,
            mapping=mapping,
            dist=dist,
            max_batch_size=loaded.max_batch_size,
            max_num_tokens=loaded.max_num_tokens,
            max_seq_len=loaded.max_seq_len,
            max_beam_width=loaded.max_beam_width,
            model_caller=compiled.caller,
            attention_backend=resolve_attention_backend(compiled.model, llm_args),
            attention_runtime_features=AttentionRuntimeFeatures(),
        )
        yield EncoderBuild(
            runner=runner,
            model_loader=loaded.model_loader,
            model_config=loaded.model.model_config,
            max_batch_size=loaded.max_batch_size,
            max_num_tokens=loaded.max_num_tokens,
            max_seq_len=loaded.max_seq_len,
        )


@contextmanager
def build_mm_encoder_runner(
    llm_args: TorchLlmArgs,
    *,
    model_path: str,
    checkpoint_loader: BaseCheckpointLoader,
    mapping: Mapping,
    dist: Distributed,
) -> Iterator[EncoderBuild]:
    """Load the checkpoint's vision encoder, set up its towers and build a multimodal encoder runner.

    The towers size their attention metadata, then capture their block CUDA graphs after
    compilation. The loader is cleaned up as in ``build_encoder_runner``.

    Args:
        llm_args: The resolved arguments, with ``mm_encoder_only`` set.
        model_path: The checkpoint directory.
        checkpoint_loader: The loader for the checkpoint's format.
        mapping: The parallel mapping of this rank.
        dist: The communicator across the model's ranks.

    Yields:
        The runner with its loader, model config and resolved capacity.
    """
    with _load_encoder(
        llm_args,
        model_path=model_path,
        checkpoint_loader=checkpoint_loader,
        mapping=mapping,
        dist=dist,
    ) as loaded:
        # The towers count patches, which a merged item needs more of than prompt tokens,
        # so they keep the configured budget rather than the clamped one.
        encoder_max_num_tokens = next(
            budget
            for budget in (
                llm_args.encoder_max_num_tokens,
                llm_args.max_num_tokens,
                loaded.max_num_tokens,
            )
            if budget is not None
        )
        input_processor = create_engine_input_processor(model_path, llm_args)
        setup_mm_encoder_attn_metadata(
            loaded.model,
            input_processor,
            encoder_max_num_tokens,
            None,
            encoder_batch_size=llm_args.encoder_max_batch_size or loaded.max_batch_size,
        )
        compiled = compile_model(
            loaded.model,
            llm_args=llm_args,
            mapping=mapping,
            dist=dist,
            max_num_tokens=loaded.max_num_tokens,
            prefill_capture_num_tokens=loaded.prefill_capture_num_tokens,
        )
        mm_config = llm_args.multimodal_config
        setup_mm_encoder_cuda_graphs(
            compiled.model,
            mm_config.encoder_cuda_graph if mm_config is not None else None,
            max_num_tokens=encoder_max_num_tokens,
        )
        yield EncoderBuild(
            runner=MultimodalEncoderRunner.create(compiled.model),
            model_loader=loaded.model_loader,
            model_config=loaded.model.model_config,
            max_batch_size=loaded.max_batch_size,
            max_num_tokens=loaded.max_num_tokens,
            max_seq_len=loaded.max_seq_len,
        )
