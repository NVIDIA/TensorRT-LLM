# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import functools
import gc
import importlib
import os
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from typing import Optional, Tuple

import torch
from strenum import StrEnum

import tensorrt_llm
from tensorrt_llm._torch.modules.dwdp import (dense_dwdp_requested,
                                              dwdp_global_rank)
from tensorrt_llm._torch.modules.dwdp.dense.gate import validate_dense_gate
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi.llm_args import (CapacitySchedulerPolicy,
                                          ContextChunkingPolicy,
                                          ExecutorMemoryType,
                                          GuidedDecodingConfig, KvCacheConfig,
                                          LoadFormat, SpeculativeConfig,
                                          TorchLlmArgs)
from tensorrt_llm.llmapi.tokenizer import (TokenizerBase,
                                           _llguidance_tokenizer_info,
                                           _xgrammar_tokenizer_info)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization import QuantAlgo
from tensorrt_llm.tools.layer_wise_benchmarks import get_calibrator

from ..attention_backend.interface import AttentionRuntimeFeatures
from ..attention_backend.trtllm import TrtllmAttention
from ..distributed import Distributed
from ..speculative import (get_num_extra_kv_tokens, get_spec_drafter,
                           get_spec_resource_manager)
from ..virtual_memory import scope as virtual_memory_scope
from ._util import (KvCacheCreator, _adjust_torch_mem_fraction,
                    create_py_executor_instance, instantiate_sampler, is_mla,
                    validate_feature_combination)
from .config_utils import (is_hybrid_linear, is_minimax_m3,
                           uses_vswa_kv_cache_layout)
from .connectors.kv_cache_connector import KvCacheConnectorManager
from .dwdp import DwdpManager, get_global_dwdp_manager
from .guided_decoder import CapturableGuidedDecoder, GuidedDecoder
from .model_engine import PyTorchModelEngine
from .model_loader import ModelLoader, _construct_checkpoint_loader
from .py_executor import PyExecutor

_MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS = (90, 100, 103, 107, 120, 121)
_MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS = (90, 100, 103, 107, 120)
_MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS_STR = "/".join(
    f"SM{sm_version}"
    for sm_version in _MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS)
_MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS_STR = "/".join(
    f"SM{sm_version}"
    for sm_version in _MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS)
FLASH_MLA_TOKENS_PER_BLOCK = 64
FP4_MLA_TOKENS_PER_BLOCK = 128


class _ExecutorMemoryMonitor:
    """Currently this focuses on tracking memory usage and related errors."""

    @dataclass(frozen=True)
    class _GpuMemoryUsageSample:
        creation_stage: ExecutorMemoryType
        free_gpu_memory_bytes_pre: int
        free_gpu_memory_bytes_post: int

    def __init__(self):
        self._total_gpu_memory_bytes = torch.cuda.mem_get_info()[1]
        self._samples: list["_ExecutorMemoryMonitor._GpuMemoryUsageSample"] = []

    @staticmethod
    def _bytes_to_gib(bytes: int) -> float:
        return bytes / (1024)**3

    memory_type_friendly_names = {
        ExecutorMemoryType.SAMPLER:
        "Sampler",
        ExecutorMemoryType.DRAFTER:
        "Drafter",
        ExecutorMemoryType.GUIDED_DECODER:
        "Guided Decoder",
        ExecutorMemoryType.SPEC_RESOURCES:
        "Speculative decoding resources",
        ExecutorMemoryType.INIT_KV_CACHE:
        "Initial KV Cache (temporary for KV cache size estimation)",
        ExecutorMemoryType.INIT_EXTRA_RESOURCES:
        "Additional executor resources (temporary for KV cache size estimation)",
        ExecutorMemoryType.MODEL_EXTRA:
        "Model resources created during usage",
        ExecutorMemoryType.EXTRA_RESOURCES:
        "Additional executor resources",
        ExecutorMemoryType.KV_CACHE:
        "KV cache",
        ExecutorMemoryType.MODEL_ENGINE_MAIN:
        "Model",
        ExecutorMemoryType.MODEL_ENGINE_DRAFT:
        "Draft model for speculative decoding",
    }

    # Suggestion to reduce component memory usage
    memory_type_tuning_suggestion = {
        ExecutorMemoryType.SAMPLER:
        "reduce max_seq_len and/or max_attention_window_size",
        ExecutorMemoryType.DRAFTER:
        "reduce max_seq_len and/or max_draft_len",
        ExecutorMemoryType.SPEC_RESOURCES:
        "reduce max_seq_len and/or max_batch_size",
        ExecutorMemoryType.KV_CACHE:
        "reduce free_gpu_memory_fraction",
        ExecutorMemoryType.INIT_KV_CACHE:
        "reduce max_num_tokens",
        ExecutorMemoryType.MODEL_ENGINE_MAIN:
        ("reduce max_num_tokens and/or shard the model weights across GPUs by enabling "
         "pipeline and/or tensor parallelism"),
        ExecutorMemoryType.MODEL_ENGINE_DRAFT:
        ("reduce max_num_tokens and/or shard the model weights across GPUs by enabling "
         "pipeline and/or tensor parallelism"),
        ExecutorMemoryType.INIT_EXTRA_RESOURCES:
        "reduce max_num_tokens",
        ExecutorMemoryType.EXTRA_RESOURCES:
        "reduce max_num_tokens",
        ExecutorMemoryType.MODEL_EXTRA:
        "reduce max_num_tokens",
    }

    def _maybe_explain_if_oom(self, e: Exception, *,
                              current_stage: ExecutorMemoryType,
                              free_gpu_memory_bytes_pre: int) -> Optional[str]:
        if isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e):
            msg = "Executor creation failed due to insufficient GPU memory."
        elif (isinstance(e, RuntimeError) and "Failed, NCCL error" in str(e)
              and "unhandled cuda error (run with NCCL_DEBUG=INFO for details)"
              in str(e)):
            msg = f"Executor creation failed with NCCL error: {str(e)}"
            return msg
        else:
            return None

        msg = "\n".join([
            msg,
            "",
            f"The following component could not be created: {self.memory_type_friendly_names[current_stage]}",
            f"Total GPU memory (GiB): {self._bytes_to_gib(self._total_gpu_memory_bytes):.2f}",
            f"Free GPU memory before component creation attempt (GiB): {self._bytes_to_gib(free_gpu_memory_bytes_pre):.2f}",
            "",
            "Previously created components and free GPU memory before/after creation (GiB):",
            *((f"{sample.creation_stage.value}: "
               f"{self._bytes_to_gib(sample.free_gpu_memory_bytes_pre):.2f} / {self._bytes_to_gib(sample.free_gpu_memory_bytes_post):.2f}"
               ) for sample in self._samples),
            "",
            ("Please refer to the TensorRT LLM documentation for information on how "
             "to control the memory usage through TensorRT LLM configuration options. "
             "Possible options include:"),
            *(f"  {stage.value}: {self.memory_type_tuning_suggestion[stage]}"
              for stage in chain((sample.creation_stage
                                  for sample in self._samples), [current_stage])
              if stage in self.memory_type_tuning_suggestion),
        ])
        return msg

    @contextmanager
    def observe_creation_stage(self, current_stage: ExecutorMemoryType):
        """Catches OOM and prints instructive message."""

        free_gpu_memory_bytes_pre = torch.cuda.mem_get_info()[0]

        try:
            yield
        except Exception as e:
            explanation = self._maybe_explain_if_oom(
                e,
                current_stage=current_stage,
                free_gpu_memory_bytes_pre=free_gpu_memory_bytes_pre)
            if explanation is None:
                raise  # not an OOM
            raise RuntimeError(explanation) from e
        else:
            free_gpu_memory_bytes_post = torch.cuda.mem_get_info()[0]
            self._samples.append(
                self._GpuMemoryUsageSample(
                    creation_stage=current_stage,
                    free_gpu_memory_bytes_pre=free_gpu_memory_bytes_pre,
                    free_gpu_memory_bytes_post=free_gpu_memory_bytes_post,
                ))


def _check_dense_dwdp_launch(llm_args: TorchLlmArgs, mapping: Mapping) -> None:
    """Run the dense DWDP launch gate if ``TRTLLM_DWDP_DENSE`` asks for it.

    It runs before the DWDP manager and the model are built, so a launch that
    dense DWDP cannot serve fails before the weights load.

    Raises:
        ValueError: Dense DWDP is requested and the launch violates one of its
            requirements (see ``validate_dense_gate``).
    """
    if dense_dwdp_requested():
        validate_dense_gate(llm_args, mapping)


def _mla_chunked_prefill_buffer_batch(value: Optional[str]) -> Optional[int]:
    """Parse ``TRTLLM_MLA_CHUNKED_PREFILL_BUFFER_BATCH``.

    MLA chunked prefill walks the cached prefix of a context batch in loops of
    ``max_num_tokens * n`` tokens, so a larger ``n`` means fewer loops per
    iteration.

    Args:
        value: The raw environment value, or None when the variable is unset.

    Returns:
        None when the value is unset or blank, which keeps the default of
        ``AttentionRuntimeFeatures.chunked_prefill_buffer_batch_size`` (4).
        Otherwise the integer value; values below 1 become 1, with a warning.

    Raises:
        ValueError: The value is not a base-10 integer.
    """
    if value is None or not value.strip():
        return None
    try:
        buffer_batch = int(value)
    except ValueError:
        raise ValueError(
            "TRTLLM_MLA_CHUNKED_PREFILL_BUFFER_BATCH must be an integer, "
            f"got {value!r}") from None
    if buffer_batch < 1:
        logger.warning(
            f"TRTLLM_MLA_CHUNKED_PREFILL_BUFFER_BATCH={buffer_batch} is below 1; "
            "using 1")
        return 1
    return buffer_batch


def _set_model_engines_cache_reuse(model_engines, cache_reuse: bool):
    for engine in model_engines:
        if engine is None:
            continue
        engine.attn_runtime_features.cache_reuse = cache_reuse


def _has_fp4_kv_cache(model_config, kv_cache_config) -> bool:
    kv_cache_quant_algo = getattr(getattr(model_config, "quant_config", None),
                                  "kv_cache_quant_algo", None)
    fp4_quant_values = {
        QuantAlgo.NVFP4,
        getattr(QuantAlgo.NVFP4, "value", None),
        "NVFP4",
    }
    kv_cache_dtype = getattr(kv_cache_config, "dtype", None)
    return ((isinstance(kv_cache_dtype, str)
             and kv_cache_dtype.lower() == "nvfp4")
            or (isinstance(kv_cache_quant_algo, str)
                and kv_cache_quant_algo.upper() == "NVFP4")
            or kv_cache_quant_algo in fp4_quant_values)


def _uses_fp4_mla_attention(model_config, kv_cache_config) -> bool:
    sparse_attention_config = getattr(model_config, "sparse_attention_config",
                                      None)
    return (_has_fp4_kv_cache(model_config, kv_cache_config)
            and getattr(model_config, "attn_backend", None) == "TRTLLM"
            and sparse_attention_config is None)


def _supports_mla_kv_cache_reuse_quantization(model_config,
                                              kv_cache_config) -> bool:
    kv_cache_quant_algo = getattr(getattr(model_config, "quant_config", None),
                                  "kv_cache_quant_algo", None)
    return (kv_cache_quant_algo is None
            or kv_cache_quant_algo == QuantAlgo.NO_QUANT
            or kv_cache_quant_algo == QuantAlgo.FP8
            or _has_fp4_kv_cache(model_config, kv_cache_config))


def _select_mla_tokens_per_block(config, model_config, kv_cache_config,
                                 tokens_per_block: int) -> int:
    if not is_mla(config):
        return tokens_per_block

    if _uses_fp4_mla_attention(model_config, kv_cache_config):
        tokens_per_block = FP4_MLA_TOKENS_PER_BLOCK
        logger.info(
            f"Change tokens_per_block to: {tokens_per_block} for using FP4 MLA attention"
        )
        kv_cache_config.tokens_per_block = tokens_per_block
        return tokens_per_block

    if model_config.enable_flash_mla:
        tokens_per_block = FLASH_MLA_TOKENS_PER_BLOCK
        logger.info(
            f"Change tokens_per_block to: {tokens_per_block} for using FlashMLA"
        )
        kv_cache_config.tokens_per_block = tokens_per_block

    return tokens_per_block


def _get_mapping(_mapping: Mapping) -> Mapping:
    if _mapping is None:
        mapping = Mapping(world_size=tensorrt_llm.mpi_world_size(),
                          tp_size=tensorrt_llm.mpi_world_size(),
                          gpus_per_node=tensorrt_llm.default_gpus_per_node(),
                          rank=tensorrt_llm.mpi_rank())
    else:
        mapping = copy.deepcopy(_mapping)
        mapping.rank = tensorrt_llm.mpi_rank()
    return mapping


def update_sampler_max_seq_len(max_seq_len, sampler):
    # Originally, TRTLLMSampler is constructed with executor_config, but
    # _create_kv_cache_manager (via build_managers) may later overwrite executor_config.max_seq_len.
    # Because TRTLLMSampler.sample_async still needs the updated limit and executor_config is
    # deprecated inside TRTLLMSampler, keep TRTLLMSampler.max_seq_len updated with
    # with executor_config.max_seq_len.
    from .sampler import TRTLLMSampler

    if isinstance(sampler, TRTLLMSampler):
        assert hasattr(sampler, "max_seq_len")
        sampler.max_seq_len = max_seq_len


def _extend_full_attention_windows_for_spec_decode(
    kv_cache_config: KvCacheConfig,
    spec_config: Optional[SpeculativeConfig],
    net_max_seq_len: int,
    model_engine_max_seq_len: int,
) -> None:
    max_attention_window = kv_cache_config.max_attention_window
    if spec_config is None or max_attention_window is None:
        return
    if model_engine_max_seq_len <= net_max_seq_len:
        return

    adjusted_max_attention_window = [
        model_engine_max_seq_len if window >= net_max_seq_len else window
        for window in max_attention_window
    ]
    if adjusted_max_attention_window == max_attention_window:
        return

    logger.info("Extending full-attention max_attention_window entries for "
                f"speculative decoding from {max_attention_window} to "
                f"{adjusted_max_attention_window}.")
    kv_cache_config.max_attention_window = adjusted_max_attention_window


def get_guided_decoding_config(guided_decoding_backend: str,
                               tokenizer: Optional[TokenizerBase] = None):
    guided_decoding_config = None
    if guided_decoding_backend == 'xgrammar':
        assert tokenizer is not None
        guided_decoding_config = GuidedDecodingConfig(
            backend=GuidedDecodingConfig.GuidedDecodingBackend.XGRAMMAR,
            **_xgrammar_tokenizer_info(tokenizer))
    elif guided_decoding_backend == 'llguidance':
        assert tokenizer is not None
        guided_decoding_config = GuidedDecodingConfig(
            backend=GuidedDecodingConfig.GuidedDecodingBackend.LLGUIDANCE,
            **_llguidance_tokenizer_info(tokenizer))
    elif guided_decoding_backend is not None:
        raise ValueError(
            f"Unsupported guided decoding backend {guided_decoding_backend}")
    return guided_decoding_config


def _load_config_and_create_checkpoint_loader(
        llm_args: TorchLlmArgs, checkpoint_dir: Optional[str] = None):
    torch.cuda.set_per_process_memory_fraction(1.0)
    checkpoint_loader = _construct_checkpoint_loader(
        llm_args.backend,
        llm_args.checkpoint_loader,
        llm_args.checkpoint_format,
        mx_config=llm_args.mx_config,
        mx_model_name=llm_args.model,
    )
    llm_args = ModelLoader.load_config_and_apply_defaults(
        checkpoint_dir, llm_args, checkpoint_loader)
    return llm_args, checkpoint_loader


def create_encoder_executor(
    llm_args: TorchLlmArgs,
    checkpoint_dir: Optional[str] = None,
):
    """Create an EncoderExecutor for models using the encode-only path.

    Handles model loading and model_engine creation, then wraps in a
    lightweight EncoderExecutor. Skips all decoder infrastructure
    (KV cache, scheduler, sampler, drafter, speculative decoding).

    Args:
        llm_args: Configuration arguments.
        checkpoint_dir: Path to model checkpoint.

    Returns:
        An EncoderExecutor instance ready for batch_forward() calls.
    """
    from .encoder_executor import EncoderExecutor

    llm_args, checkpoint_loader = _load_config_and_create_checkpoint_loader(
        llm_args, checkpoint_dir)

    mapping = _get_mapping(llm_args.parallel_config.to_mapping())
    dist = Distributed.get(mapping)

    model_engine = PyTorchModelEngine(
        model_path=checkpoint_dir,
        llm_args=llm_args,
        mapping=mapping,
        dist=dist,
        spec_config=None,
        checkpoint_loader=checkpoint_loader,
    )

    return EncoderExecutor(
        model_engine=model_engine,
        dist=dist,
    )


def log_memory_usage(stage: str):
    GB = 1 << 30
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    end, total_gpu_memory = torch.cuda.mem_get_info()
    total_used_bytes = total_gpu_memory - end
    model_bytes = torch.cuda.memory_stats()["allocated_bytes.all.current"]
    logger.info(
        f"Memory used at {stage} (inside torch) in memory usage profiling: {model_bytes / (GB):.2f} GiB"
    )
    logger.info(
        f"Memory used at {stage} (outside torch) in memory usage profiling: {((total_used_bytes - model_bytes) if total_used_bytes > model_bytes else 0) / (GB):.2f} GiB"
    )


def _create_py_executor_impl(
    llm_args: TorchLlmArgs,
    checkpoint_dir: Optional[str] = None,
    tokenizer: Optional[TokenizerBase] = None,
    profiling_stage_data: Optional[dict] = None,
    resource_governor_queue=None,
) -> PyExecutor:
    """Create and initialize a PyExecutor instance from the given LLM arguments.

    Loads model configuration, applies model-specific defaults, constructs the
    resource manager, model engine, scheduler, and decoder, then returns a fully
    initialized PyExecutor ready for inference.

    Args:
        llm_args: Configuration arguments for the PyTorch-based LLM executor.
        checkpoint_dir: Path to the model checkpoint directory. If None, uses
            the path specified in llm_args.
        tokenizer: Optional tokenizer instance. If None, loaded from checkpoint.
        profiling_stage_data: Optional dict for collecting per-stage memory
            profiling data during executor construction.
        resource_governor_queue: Optional queue for resource governor
            requests. When provided, it is installed before the worker thread
            starts so all ranks observe the same collective sequence.

    Returns:
        A fully initialized PyExecutor instance.
    """

    skip_est = os.environ.get("TRTLLM_SKIP_KV_CACHE_ESTIMATION", '0') == '1'
    llm_args, checkpoint_loader = _load_config_and_create_checkpoint_loader(
        llm_args, checkpoint_dir)

    garbage_collection_gen0_threshold = llm_args.garbage_collection_gen0_threshold
    lora_config = llm_args.lora_config
    kv_connector_config = llm_args.kv_connector_config

    scheduler_config = llm_args.scheduler_config

    # Since peft_cache_config may be subject to change, avoid these changes propagate back
    # to llm_args.peft_cache_config
    peft_cache_config = copy.deepcopy(llm_args.peft_cache_config)

    assert llm_args.kv_cache_config, "Expect llm_args.kv_cache_config is not None"
    kv_cache_config = llm_args.kv_cache_config
    if os.getenv("FORCE_DETERMINISTIC", "0") == "1":
        # Disable KV cache reuse for deterministic mode
        kv_cache_config.enable_block_reuse = False
        kv_cache_config.enable_partial_reuse = False

    decoding_config = llm_args.decoding_config

    # The tokenizer is stripped from MPI kwargs in proxy.py to avoid pickle
    # failures with trust_remote_code models.  Reload it from the checkpoint
    # when guided decoding needs it.
    if (tokenizer is None and llm_args.guided_decoding_backend is not None
            and checkpoint_dir is not None):
        logger.info(
            "Tokenizer not provided; loading from checkpoint for guided decoding"
        )
        if llm_args.custom_tokenizer:
            from tensorrt_llm.tokenizer import load_custom_tokenizer
            tokenizer = load_custom_tokenizer(
                llm_args.custom_tokenizer,
                checkpoint_dir,
                trust_remote_code=llm_args.trust_remote_code)
        else:
            from tensorrt_llm.tokenizer import TransformersTokenizer
            tokenizer = TransformersTokenizer.from_pretrained(
                checkpoint_dir, trust_remote_code=llm_args.trust_remote_code)

    guided_decoding_config = get_guided_decoding_config(
        llm_args.guided_decoding_backend, tokenizer)

    mm_encoder_only = llm_args.mm_encoder_only
    enable_chunked_context = llm_args.enable_chunked_prefill

    (
        max_beam_width,
        max_num_tokens,
        max_seq_len,
        max_batch_size,
    ) = llm_args.get_runtime_sizes()

    tokens_per_block = kv_cache_config.tokens_per_block

    # RocketKV's Vanilla path keeps its landmark (KT) cache in a single block per
    # sequence: RocketVanillaAttention writes the whole sequence into
    # kt_cache_block_offsets[0], and kt_tokens_per_block is derived from
    # tokens_per_block. It does not support a paged KT cache, so force one block
    # per sequence for it. Plain Vanilla attention supports paged KV cache and is
    # left untouched.
    sparse_config = llm_args.sparse_attention_config
    if (llm_args.attn_backend == "VANILLA" and sparse_config is not None
            and getattr(sparse_config, "algorithm", None) == "rocket"):
        tokens_per_block = max_num_tokens
        kv_cache_config.tokens_per_block = tokens_per_block

    # The MSA kernels require a page size of 128; the Triton reference uses TRT-LLM's default
    # of 32.
    m3_sparse_config = llm_args.sparse_attention_config
    if is_minimax_m3(m3_sparse_config):
        tokens_per_block = 128 if m3_sparse_config.implementation == "msa" else 32
        kv_cache_config.tokens_per_block = tokens_per_block

    if llm_args.attn_backend == "FLASHINFER_STAR_ATTENTION":
        # Star attention still derives its page table from every allocated block,
        # which is incompatible with blocks allocated ahead for reuse.
        if kv_cache_config.enable_block_reuse:
            logger.warning(
                f"Disabling block reuse for {llm_args.attn_backend} backend")
            kv_cache_config.enable_block_reuse = False

    if llm_args.attn_backend == "FLASHINFER_STAR_ATTENTION" and enable_chunked_context:
        logger.warning(
            f"Disabling chunked context for {llm_args.attn_backend} backend")
        enable_chunked_context = False

    spec_config = llm_args.speculative_config
    if spec_config is not None and spec_config.decoding_type == "AUTO":
        from tensorrt_llm._torch.speculative import suggest_spec_config
        spec_config = suggest_spec_config(max_batch_size)

    if not llm_args.disable_overlap_scheduler and spec_config is not None:
        if not spec_config.spec_dec_mode.support_overlap_scheduler():
            logger.warning(
                f"Disable overlap scheduler for speculation mode {spec_config.spec_dec_mode.name}"
            )
            llm_args.disable_overlap_scheduler = True

    if (spec_config is not None and llm_args.attn_backend == "FLASHINFER"
            and spec_config.spec_dec_mode.use_one_engine()
            and not spec_config._use_shared_kv_cache):
        raise ValueError(
            "FLASHINFER attention backend supports one-engine speculative "
            "decoding only when the draft model shares the target KV cache.")

    if mm_encoder_only:
        llm_args.mm_encoder_only = True
        llm_args.disable_overlap_scheduler = True

        # Disable overlap scheduler for multimodal encoder-only mode
        logger.warning(
            "Disabling overlap scheduler for multimodal encoder-only mode. "
            "The overlap scheduler is designed for generation models and is not needed "
            "when only processing vision encoder inputs.")

    mapping = _get_mapping(llm_args.parallel_config.to_mapping())

    # Bridge DwdpConfig -> Mapping: ParallelConfig.to_mapping() doesn't know
    # about dwdp_size/dwdp_rank, so inject them here (before anything reads
    # mapping.dwdp_enabled / moe_ep_rank).
    #
    # dwdp_rank comes from dwdp_global_rank() (MPI rank, or TRTLLM_DWDP_RANK
    # under plain trtllm-serve), never mapping.rank: disagg context workers
    # are TP=1 with mapping.rank=0 and would all self-import as DWDP rank 0.
    if llm_args.dwdp_config is not None and llm_args.dwdp_config.dwdp_size > 1:
        dwdp_size = llm_args.dwdp_config.dwdp_size
        dwdp_rank = dwdp_global_rank() % dwdp_size
        mapping = Mapping(**{
            **mapping.to_dict(), "dwdp_size": dwdp_size,
            "dwdp_rank": dwdp_rank
        })

    dist = Distributed.get(mapping)

    vm_pools = {}
    sleep_config = llm_args.sleep_config
    enable_sleep = sleep_config is not None

    cache_transceiver_config = llm_args.cache_transceiver_config

    has_draft_model_engine = False
    has_spec_drafter = False
    if spec_config is not None:
        has_draft_model_engine = spec_config.spec_dec_mode.has_draft_model()
        has_spec_drafter = spec_config.spec_dec_mode.has_spec_drafter()

        # Eagle3DecodingConfig._max_batch_size is internally managed: the
        # dynamic-tree worker pre-allocates batch-indexed CUDA buffers sized
        # by this value, and runtime indexes them with no bounds check. It
        # MUST equal the global max_batch_size to avoid OOB; we populate it
        # here as the single source of truth.
        if hasattr(spec_config, '_max_batch_size'):
            spec_config._max_batch_size = max_batch_size

        # WAR for https://nvbugs/5807902: Eagle3 crashes in disaggregated mode
        # when the draft layers get their own KV cache manager (RMSNorm invalid
        # argument). The root cause was never found and the bug closed
        # will-not-fix, so the workaround stands -- but only for the mode it was
        # reported on. It was originally a blanket disable, which also stranded
        # external drafters on their private context arena; that arena is dense
        # in max_seq_len and, with KV heads unsharded under attention DP, is
        # what makes long-ISL disaggregated serving unservable.
        is_eagle3 = (spec_config.spec_dec_mode.is_eagle3()
                     or spec_config.spec_dec_mode.is_eagle3_one_model())
        if cache_transceiver_config is not None and is_eagle3:
            spec_config._allow_separate_draft_kv_cache = False

    # chunk_unit_size may be changed to 64 when using flash mla
    attn_runtime_features = AttentionRuntimeFeatures(
        chunked_prefill=enable_chunked_context,
        cache_reuse=kv_cache_config.enable_block_reuse,
        has_speculative_draft_tokens=has_draft_model_engine or has_spec_drafter,
        chunk_size=max_num_tokens,
    )
    # TRTLLM_MLA_CHUNKED_PREFILL_BUFFER_BATCH=<n> (default unset = 4): MLA chunked prefill walks the cached
    # prefix of the batch in loops of max_num_tokens * n tokens; a larger n means fewer loops per iteration.
    buffer_batch = _mla_chunked_prefill_buffer_batch(
        os.environ.get("TRTLLM_MLA_CHUNKED_PREFILL_BUFFER_BATCH"))
    if buffer_batch is not None:
        attn_runtime_features.chunked_prefill_buffer_batch_size = buffer_batch
    logger.info("ATTENTION RUNTIME FEATURES: ", attn_runtime_features)

    # Initialize DWDP Manager (only for context workers in disaggregated serving)
    #
    # The dense DWDP gate runs outside the block below, so that it also rejects
    # a dense DWDP launch without dwdp_config.
    _check_dense_dwdp_launch(llm_args, mapping)
    dwdp_manager: Optional[DwdpManager] = None
    if llm_args.dwdp_config is not None:
        assert mapping.tp_size == 1 and llm_args.dwdp_config.dwdp_size > 1, "DWDP requires TP=1 and dwdp_size > 1"
        dwdp_manager = DwdpManager(config=llm_args.dwdp_config,
                                   dist=dist,
                                   mapping=mapping)
        dwdp_manager.__enter__()
        logger.info(f"Dwdp Manager initialized. Config: {llm_args.dwdp_config}")

    mem_monitor = _ExecutorMemoryMonitor()

    @contextmanager
    def allocation_scope(current_stage: ExecutorMemoryType):
        with mem_monitor.observe_creation_stage(current_stage):
            stage = current_stage.value
            if not enable_sleep or stage.startswith("_no_capture"):
                yield
            else:
                restore_mode = sleep_config.restore_modes[current_stage]
                with virtual_memory_scope(stage, restore_mode) as memory_pool:
                    vm_pools[stage] = memory_pool
                    yield

    with allocation_scope(ExecutorMemoryType.MODEL_ENGINE_MAIN):
        model_weights_memory_tag = None
        model_weights_restore_mode = None
        if enable_sleep:
            model_weights_memory_tag = ExecutorMemoryType.MODEL_WEIGHTS_MAIN
            model_weights_restore_mode = sleep_config.restore_modes[
                ExecutorMemoryType.MODEL_WEIGHTS_MAIN]

        model_engine = PyTorchModelEngine(
            model_path=checkpoint_dir,
            llm_args=llm_args,
            mapping=mapping,
            attn_runtime_features=attn_runtime_features,
            dist=dist,
            spec_config=spec_config,
            checkpoint_loader=checkpoint_loader,
            model_weights_memory_tag=model_weights_memory_tag,
            model_weights_restore_mode=model_weights_restore_mode,
        )

    validate_feature_combination(llm_args, model_engine, llm_args.sampler_type)

    calibrator = get_calibrator()
    layer_wise_benchmarks_config = llm_args.layer_wise_benchmarks_config
    calibrator.init(layer_wise_benchmarks_config.calibration_mode,
                    layer_wise_benchmarks_config.calibration_file_path,
                    layer_wise_benchmarks_config.calibration_layer_indices,
                    mapping=mapping,
                    dist=dist)
    model_engine.model = calibrator.maybe_wrap_model(model_engine.model)

    if has_draft_model_engine:
        with allocation_scope(ExecutorMemoryType.MODEL_ENGINE_DRAFT):
            draft_spec_config = copy.copy(spec_config)

            use_chain_drafter = (
                guided_decoding_config is None
                and draft_spec_config._allow_chain_drafter
                and draft_spec_config._allow_greedy_draft_tokens
                and llm_args.attn_backend == "TRTLLM"
                and draft_spec_config.draft_len_schedule is None)

            logger.debug(f"USE CHAIN DRAFTER: {use_chain_drafter}")
            if use_chain_drafter:

                def drafting_loop_wrapper(model):
                    from tensorrt_llm._torch.speculative.drafting_loops import (
                        LinearDraftingLoopWrapper,
                        StaticTreeDraftingLoopWrapper)
                    from tensorrt_llm.llmapi import EagleDecodingConfig

                    static_tree_drafter = isinstance(
                        draft_spec_config, EagleDecodingConfig
                    ) and draft_spec_config.eagle_choices is not None

                    if static_tree_drafter:
                        return StaticTreeDraftingLoopWrapper(
                            spec_config.max_draft_len,
                            spec_config.tokens_per_gen_step - 1, max_batch_size,
                            model)
                    else:
                        return LinearDraftingLoopWrapper(
                            spec_config.max_draft_len,
                            spec_config.tokens_per_gen_step - 1, model)
            else:
                drafting_loop_wrapper = None

            draft_llm_args = copy.copy(llm_args)
            if spec_config.load_format == "dummy":
                draft_llm_args.load_format = LoadFormat.DUMMY

            model_weights_memory_tag = None
            model_weights_restore_mode = None
            if enable_sleep:
                model_weights_memory_tag = ExecutorMemoryType.MODEL_WEIGHTS_DRAFT
                model_weights_restore_mode = sleep_config.restore_modes[
                    ExecutorMemoryType.MODEL_WEIGHTS_DRAFT]

            draft_model_engine = PyTorchModelEngine(
                model_path=spec_config.speculative_model,
                llm_args=draft_llm_args,
                mapping=mapping,
                attn_runtime_features=attn_runtime_features,
                dist=dist,
                spec_config=draft_spec_config,
                is_draft_model=True,
                drafting_loop_wrapper=drafting_loop_wrapper,
                model_weights_memory_tag=model_weights_memory_tag,
                model_weights_restore_mode=model_weights_restore_mode,
            )
            # For DeepseekV3 MTP, we need to set the num_hidden_layers to 1 for the draft model
            if spec_config.spec_dec_mode.is_mtp_eagle():
                draft_model_engine.model.model_config.pretrained_config.num_hidden_layers = 1
            draft_model_engine.load_weights_from_target_model(
                model_engine.model)
    else:
        draft_model_engine = None

    # TODO: Overlap scheduler is not supported for below cases:
    # 1. non-CDL is used
    # 2. non-TrtllmAttention attention backend is used
    if has_draft_model_engine and (not use_chain_drafter or not issubclass(
            draft_model_engine.attn_backend, TrtllmAttention)):
        logger.warning(
            "Overlap scheduler is not supported for non-CDL or non-TrtllmAttention backend."
        )
        llm_args.disable_overlap_scheduler = True

    # PyTorchModelEngine modifies these fields, update them
    model_engine_max_seq_len = model_engine.max_seq_len
    net_max_seq_len = model_engine_max_seq_len
    if not llm_args.disable_overlap_scheduler and spec_config is not None:
        model_engine_max_seq_len += spec_config.tokens_per_gen_step - 1

    if spec_config is not None:
        model_engine_max_seq_len += get_num_extra_kv_tokens(spec_config)
        model_engine_max_seq_len += spec_config.tokens_per_gen_step - 1

    _extend_full_attention_windows_for_spec_decode(
        kv_cache_config=kv_cache_config,
        spec_config=spec_config,
        net_max_seq_len=net_max_seq_len,
        model_engine_max_seq_len=model_engine_max_seq_len,
    )

    if has_draft_model_engine and not llm_args.disable_overlap_scheduler:
        logger.warning(
            "Overlap scheduler is enabled for two-model speculative decoding. Rejection sampling will fallback to greedy sampling."
        )

    max_seq_len = model_engine_max_seq_len
    max_num_tokens = model_engine.max_num_tokens
    sparse_attention_config = model_engine.sparse_attention_config

    config = model_engine.model.model_config.pretrained_config
    max_num_seq_slots = getattr(model_engine, "max_num_seq_slots",
                                max_batch_size * getattr(mapping, "pp_size", 1))
    tokens_per_block = _select_mla_tokens_per_block(
        config, model_engine.model.model_config, kv_cache_config,
        tokens_per_block)
    if is_mla(config):
        sm_version = get_sm_version()
        if (kv_cache_config.enable_block_reuse and sm_version
                not in _MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS):
            logger.warning("KV cache reuse for MLA can only be enabled on "
                           f"{_MLA_KV_CACHE_REUSE_SUPPORTED_SM_VERSIONS_STR}, "
                           f"disable enable_block_reuse for SM{sm_version}")
            kv_cache_config.enable_block_reuse = False
            _set_model_engines_cache_reuse([model_engine, draft_model_engine],
                                           False)

        model_config = model_engine.model.model_config
        kv_cache_quant_algo = model_config.quant_config.kv_cache_quant_algo
        if (kv_cache_config.enable_block_reuse
                and not _supports_mla_kv_cache_reuse_quantization(
                    model_config, kv_cache_config)):
            logger.warning(
                f"KV cache reuse for MLA can only be enabled without KV cache quantization or with FP8/NVFP4 quantization, "
                f"disable enable_block_reuse for KV cache quant algorithm: {kv_cache_quant_algo}"
            )
            kv_cache_config.enable_block_reuse = False
            _set_model_engines_cache_reuse([model_engine, draft_model_engine],
                                           False)
        if (enable_chunked_context and sm_version
                not in _MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS):
            logger.warning("Chunked Prefill for MLA can only be enabled on "
                           f"{_MLA_CHUNKED_PREFILL_SUPPORTED_SM_VERSIONS_STR}, "
                           f"disable enable_chunked_context for SM{sm_version}")
            enable_chunked_context = False
            model_engine.attn_runtime_features.chunked_prefill = False
            if draft_model_engine is not None:
                draft_model_engine.attn_runtime_features.chunked_prefill = False

    # Set default value for cache_transceiver_config.max_tokens_in_buffer.
    # Placed after the FlashMLA tokens_per_block override and rounded up to a
    # tokens_per_block multiple: CacheTransBufferManager requires
    # max_tokens_in_buffer % tokens_per_block == 0 (cacheTransBuffer.cpp),
    # and net_max_seq_len is in general not aligned (e.g. max_seq_len plus a
    # non-power-of-two seq_len offset).
    if cache_transceiver_config and cache_transceiver_config.max_tokens_in_buffer is None:
        cache_transceiver_config.max_tokens_in_buffer = (
            (net_max_seq_len + tokens_per_block - 1) // tokens_per_block *
            tokens_per_block)

    if enable_chunked_context:
        chunk_unit_size = tokens_per_block
        max_attention_window = kv_cache_config.max_attention_window
        if max_attention_window and model_engine_max_seq_len > min(
                max_attention_window):
            # maxKvStepSizeInFmha = 256
            chunk_unit_size = max(256, chunk_unit_size)
            logger.info(
                f"ChunkUnitSize is set to {chunk_unit_size} as sliding window attention is used."
            )
        chunking_policy = (scheduler_config.context_chunking_policy if
                           scheduler_config.context_chunking_policy is not None
                           else ContextChunkingPolicy.FIRST_COME_FIRST_SERVED)
        assert chunk_unit_size is not None, "chunk_unit_size must be set"
        ctx_chunk_config: Tuple[StrEnum,
                                int] = (chunking_policy, chunk_unit_size)
    else:
        ctx_chunk_config = None

    if kv_cache_config.enable_block_reuse and is_hybrid_linear(config):
        # Snapshot boundaries come from expect_snapshot_points.  The unit is
        # only used to align chunks shortened by the scheduling budget.
        ctx_chunk_config = (ContextChunkingPolicy.FORCE_CHUNK, tokens_per_block)

    guided_decoder: Optional[GuidedDecoder] = None
    if guided_decoding_config is not None:
        with allocation_scope(ExecutorMemoryType.GUIDED_DECODER):
            if mapping.is_last_pp_rank():
                guided_decoder_slots = (max_num_seq_slots if getattr(
                    model_engine, "_enable_disagg_adp_overlap_headroom", False)
                                        else max_batch_size)
                kwargs = {
                    "guided_decoding_config": guided_decoding_config,
                    # The disaggregated attention-DP overlap path follows the
                    # expanded slot pool. Other configurations retain
                    # max_batch_size.
                    "max_num_sequences": guided_decoder_slots,
                    "vocab_size_padded": model_engine.model.vocab_size_padded,
                    "rank": mapping.rank,
                }
                if spec_config is not None:
                    kwargs[
                        "max_num_draft_tokens"] = spec_config.tokens_per_gen_step - 1

                if spec_config is None or spec_config.spec_dec_mode.support_guided_decoder(
                ):
                    # GuidedDecoder is applicable to non-speculative decoding and two-model speculative decoding.
                    guided_decoder = GuidedDecoder(**kwargs)
                elif spec_config.spec_dec_mode.support_capturable_guided_decoder(
                ):
                    # CapturableGuidedDecoder is applicable to one-model speculative decoding.
                    success = model_engine.set_guided_decoder(
                        CapturableGuidedDecoder(**kwargs))
                    if not success:
                        raise ValueError(
                            f"Failed to set guided decoder for speculative decoding mode: {spec_config.spec_dec_mode.name}."
                        )
                else:
                    raise ValueError(
                        f"Guided decoding is not supported for speculative decoding mode: {spec_config.spec_dec_mode.name}."
                    )

    with allocation_scope(ExecutorMemoryType.SAMPLER):
        sampler = instantiate_sampler(
            model_engine,
            llm_args,
            mapping,
            max_batch_size=max_batch_size,
            max_beam_width=max_beam_width,
            max_seq_len=max_seq_len,
            mm_encoder_only=mm_encoder_only,
            speculative_config=spec_config,
            decoding_config=decoding_config,
            kv_cache_config=kv_cache_config,
            max_num_sequences=max_num_seq_slots,
        )
        logger.info(f"Using Sampler: {type(sampler).__name__}")

    if kv_connector_config is not None:
        logger.info(
            f"Initializing kv connector with config: {kv_connector_config}")

        if scheduler_config.capacity_scheduler_policy != CapacitySchedulerPolicy.GUARANTEED_NO_EVICT:
            raise NotImplementedError(
                "KV connector is only supported with guaranteed no evict scheduler policy."
            )

        max_attention_window = kv_cache_config.max_attention_window
        if uses_vswa_kv_cache_layout(max_attention_window):
            raise NotImplementedError(
                "KV connector is not supported with VSWA (Variable Sliding Window Attention)."
            )

        if mapping.enable_attention_dp:
            raise NotImplementedError(
                "KV connector is not supported with attention data parallelism (enable_attention_dp=True)."
            )

        try:
            module = importlib.import_module(
                kv_connector_config.connector_module)
            worker_cls = getattr(module,
                                 kv_connector_config.connector_worker_class)
            scheduler_cls = getattr(
                module, kv_connector_config.connector_scheduler_class)

            rank = tensorrt_llm.mpi_rank()
            # Some connector API implementations may need to establish out-of-band communication between the scheduler and workers.
            # In this case, the worker may be dependent on the scheduler, or vice-versa.
            # To deal with cases like this, we instantiate them both concurrently.
            with ThreadPoolExecutor(max_workers=2) as executor:
                connector_worker_task = executor.submit(worker_cls, llm_args)

                if scheduler_cls is not None and rank == 0:
                    connector_scheduler_task = executor.submit(
                        scheduler_cls, llm_args)
                    connector_scheduler = connector_scheduler_task.result()
                else:
                    connector_scheduler = None

                connector_worker = connector_worker_task.result()

            forward_pass_callable = connector_worker.register_forward_pass_callable(
            )
            if forward_pass_callable:
                model_engine.register_forward_pass_callable(
                    forward_pass_callable)

            kv_connector_manager = KvCacheConnectorManager(
                connector_worker, connector_scheduler)

        except Exception as e:
            logger.error(f"Error instantiating connector: {e}")
            raise e
    else:
        kv_connector_manager = None

    resources = {}
    estimating_kv_cache = False
    kv_cache_creator = None

    execution_stream = torch.cuda.Stream()

    if model_engine.model.model_config.is_generation:
        #NOTE: non-generation models do not have kv cache

        is_disagg = (cache_transceiver_config is not None
                     and cache_transceiver_config.backend is not None)
        is_hybrid = is_hybrid_linear(
            model_engine.model.model_config.pretrained_config)

        if is_disagg and is_hybrid:
            # NOTE: TRTLLM_USE_PY_MAMBA is an agg-mode-only override and has
            # no effect in disagg. The disagg manager choice is driven by
            # get_kv_cache_manager_cls and cache_transceiver_config.
            if os.environ.get("TRTLLM_USE_PY_MAMBA", "0") == "1":
                logger.warning(
                    "TRTLLM_USE_PY_MAMBA is ignored in disaggregated serving; "
                    "configure transceiver_runtime='PYTHON' with backend='NIXL' "
                    "to select MixedMambaHybridCacheManager.")
            else:
                logger.info("Disaggregated serving with hybrid model detected. "
                            "Using the configured Mamba cache manager.")

        # Get draft config for one-engine speculative decoding if available
        draft_config = getattr(model_engine.model, 'draft_config', None)

        kv_cache_creator = KvCacheCreator(
            model_engine=model_engine,
            draft_model_engine=draft_model_engine,
            mapping=mapping,
            net_max_seq_len=net_max_seq_len,
            kv_connector_manager=kv_connector_manager,
            max_num_tokens=max_num_tokens,
            max_beam_width=max_beam_width,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            llm_args=llm_args,
            speculative_config=spec_config,
            profiling_stage_data=profiling_stage_data,
            sparse_attention_config=sparse_attention_config,
            execution_stream=execution_stream,
            draft_config=draft_config,
            skip_est=skip_est,
            is_disagg=is_disagg,
        )

        if not skip_est:
            log_memory_usage("after loading weights")

        estimating_kv_cache = kv_cache_creator.try_prepare_estimation()

        with allocation_scope(
                ExecutorMemoryType.INIT_KV_CACHE
                if estimating_kv_cache else ExecutorMemoryType.KV_CACHE):
            kv_cache_creator.build_managers(resources, estimating_kv_cache)
            # Originally, max_seq_len might be mutated inside build_managers as field of executor config.
            # Since now, we are changing kv_cache_creator._max_seq_len instead. Restore max_seq_len here.
            max_seq_len = kv_cache_creator._max_seq_len
            update_sampler_max_seq_len(max_seq_len, sampler)

    # DWDP setup: MNNVL handle exchange + composite VA weight buffer +
    # weight manager + MoE backend fixup (single entry point).
    if dwdp_manager is not None:
        dwdp_manager.setup(model_engine.model)

    # Resource managers for speculative decoding
    # For user-specified drafters, use extra_resource_managers in PyTorchBackend config
    # to provide a resource manager if required.

    with allocation_scope(ExecutorMemoryType.SPEC_RESOURCES):
        spec_resource_manager = get_spec_resource_manager(
            model_engine, draft_model_engine)
    if spec_resource_manager is not None:
        resources[
            ResourceManagerType.SPEC_RESOURCE_MANAGER] = spec_resource_manager

    # Drafter for speculative decoding
    with allocation_scope(ExecutorMemoryType.DRAFTER):
        drafter = get_spec_drafter(model_engine,
                                   draft_model_engine,
                                   sampler,
                                   spec_resource_manager=spec_resource_manager,
                                   guided_decoder=guided_decoder)

    with allocation_scope(
            ExecutorMemoryType.INIT_EXTRA_RESOURCES
            if estimating_kv_cache else ExecutorMemoryType.EXTRA_RESOURCES):
        # run gc.collect() to free memory of the previous py_executor, avoid cudaFree overlap with cuda graph capture
        gc.collect()
        py_executor = create_py_executor_instance(
            dist=dist,
            resources=resources,
            mapping=mapping,
            llm_args=llm_args,
            ctx_chunk_config=ctx_chunk_config,
            model_engine=model_engine,
            start_worker=False,
            sampler=sampler,
            drafter=drafter,
            guided_decoder=guided_decoder,
            lora_config=lora_config,
            garbage_collection_gen0_threshold=garbage_collection_gen0_threshold,
            kv_connector_manager=kv_connector_manager
            if not estimating_kv_cache else None,
            resource_governor_queue=resource_governor_queue,
            max_seq_len=net_max_seq_len,
            max_batch_size=max_batch_size,
            max_beam_width=max_beam_width,
            max_num_tokens=max_num_tokens,
            peft_cache_config=peft_cache_config,
            scheduler_config=scheduler_config,
            cache_transceiver_config=cache_transceiver_config,
            virtual_memory_pools=vm_pools if not estimating_kv_cache else None,
            execution_stream=execution_stream,
            max_num_sequences=max_num_seq_slots,
        )

        # Originally, peft_cache_config might be mutated inside
        # create_py_executor_instance. Restore it here.
        peft_cache_config = py_executor.peft_cache_config

    if estimating_kv_cache:
        assert kv_cache_creator is not None
        with allocation_scope(ExecutorMemoryType.MODEL_EXTRA):
            kv_cache_creator.configure_kv_cache_capacity(py_executor)

        # Shut down the transceiver before tearing down KV cache managers so
        # that NIXL-registered (pinned) GPU memory is deregistered first;
        # otherwise the old KV cache memory stays pinned and the subsequent
        # KV cache allocation will OOM.
        try:
            if hasattr(py_executor, 'kv_cache_transceiver'
                       ) and py_executor.kv_cache_transceiver is not None:
                py_executor.kv_cache_transceiver.shutdown()
        finally:
            kv_cache_creator.teardown_managers(resources)

        # configure_kv_cache_capacity shuts down the Phase-1 executor, which
        # releases its CUDA graphs before its resource managers. Only the
        # profiling attention metadata remains to be discarded here.
        for eng in [model_engine, draft_model_engine]:
            if eng is not None:
                eng.attn_metadata = None

        del py_executor  # free before constructing new
        gc.collect()
        torch.cuda.empty_cache()

        with allocation_scope(ExecutorMemoryType.KV_CACHE):
            # Before estimating KV cache size, a minimal KV cache has been allocated using
            # create_kv_cache_manager above, which caps kv_cache_creator.max_seq_len. Restoring
            # the original value before creating the final KV cache.
            kv_cache_creator._max_seq_len = model_engine_max_seq_len
            kv_cache_creator.build_managers(resources, False)
            # Originally, max_seq_len might be mutated inside build_managers as field of executor config.
            # Since now, we are changing kv_cache_creator._max_seq_len instead. Restore max_seq_len here.
            max_seq_len = kv_cache_creator._max_seq_len
            update_sampler_max_seq_len(max_seq_len, sampler)

        with allocation_scope(ExecutorMemoryType.EXTRA_RESOURCES):

            # run gc.collect() to free memory of the previous py_executor, avoid cudaFree overlap with cuda graph capture
            gc.collect()
            py_executor = create_py_executor_instance(
                dist=dist,
                resources=resources,
                mapping=mapping,
                llm_args=llm_args,
                ctx_chunk_config=ctx_chunk_config,
                model_engine=model_engine,
                start_worker=False,
                sampler=sampler,
                drafter=drafter,
                guided_decoder=guided_decoder,
                lora_config=lora_config,
                garbage_collection_gen0_threshold=
                garbage_collection_gen0_threshold,
                kv_connector_manager=kv_connector_manager,
                resource_governor_queue=resource_governor_queue,
                max_seq_len=net_max_seq_len,
                max_batch_size=max_batch_size,
                max_beam_width=max_beam_width,
                max_num_tokens=max_num_tokens,
                peft_cache_config=peft_cache_config,
                scheduler_config=scheduler_config,
                cache_transceiver_config=cache_transceiver_config,
                virtual_memory_pools=vm_pools,
                execution_stream=execution_stream,
                dwdp_manager=dwdp_manager,
                max_num_sequences=max_num_seq_slots,
            )

    _adjust_torch_mem_fraction()

    if mapping.rank == 0:
        logger.info(f"LLM Args:\n{llm_args}")

    py_executor.start_worker()

    return py_executor


@functools.wraps(_create_py_executor_impl)
def create_py_executor(
    llm_args: TorchLlmArgs,
    checkpoint_dir: Optional[str] = None,
    tokenizer: Optional[TokenizerBase] = None,
    profiling_stage_data: Optional[dict] = None,
    resource_governor_queue=None,
) -> PyExecutor:
    """Create a PyExecutor and roll back a partially initialized DWDP runtime."""
    previous_dwdp_manager = get_global_dwdp_manager()
    try:
        return _create_py_executor_impl(
            llm_args=llm_args,
            checkpoint_dir=checkpoint_dir,
            tokenizer=tokenizer,
            profiling_stage_data=profiling_stage_data,
            resource_governor_queue=resource_governor_queue,
        )
    except BaseException:
        current_dwdp_manager = get_global_dwdp_manager()
        if (current_dwdp_manager is not None
                and current_dwdp_manager is not previous_dwdp_manager):
            try:
                current_dwdp_manager.__exit__(None, None, None)
            except BaseException:
                logger.error(
                    "Failed to roll back DWDP after PyExecutor construction error\n"
                    f"{traceback.format_exc()}")
        raise
