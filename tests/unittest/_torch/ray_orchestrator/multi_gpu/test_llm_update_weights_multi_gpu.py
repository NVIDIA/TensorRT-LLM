# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import gc
import os
import re
import time
from typing import Callable, List, Optional

import pytest
import torch
from _torch.ray_orchestrator.single_gpu.test_llm_update_weights import (
    RefHFModelWithIPCHandles,
    compare_logits,
    run_generate,
)
from test_common.moe_tactics import sm100f_moe_tactic_or_cutlass
from transformers import AutoConfig, AutoTokenizer, Qwen3_5MoeForConditionalGeneration
from utils.llm_data import llm_models_root
from utils.torch_ref import RefHFModel
from utils.util import skip_pre_blackwell

from tensorrt_llm import LLM
from tensorrt_llm._torch.utils import get_device_uuid
from tensorrt_llm.llmapi import (
    CudaGraphConfig,
    KvCacheConfig,
    MoeConfig,
    SamplingParams,
    TorchCompileConfig,
)

# Ray-backed LLM teardown only fires from RayExecutor.shutdown(), which runs
# after pytest-threadleak's per-test snapshot — see the matching docstring in
# tests/unittest/_torch/ray_orchestrator/single_gpu/test_llm_update_weights.py
# (the parent test module this file imports from).
pytestmark = pytest.mark.threadleak(enabled=False)

# Tokens generated per prompt before comparing logits against the HF reference. The
# top-k overlap check does not need long generations, and the HF eager reference
# pass scales linearly with this value.


@pytest.fixture(autouse=True)
def release_shared_cuda_memory():
    """Reclaim producer-side CUDA IPC memory between parametrize IDs."""
    yield
    # Break reference cycles so the test-local hf_model actually dies now.
    gc.collect()
    # Free sent IPC storages whose consumers have already closed them.
    torch.cuda.ipc_collect()
    # Return freed cached segments to the driver so other processes
    # (the next test's Ray workers) can allocate them.
    torch.cuda.empty_cache()


def _decoder_weight_group(name: str) -> str:
    """Group the same parameter across repeated decoder layers."""
    return re.sub(r"^model\.layers\.\d+\.", "", name)


def _run_multi_gpu_update_weights(
    *,
    model_dir: str,
    hf_model: RefHFModelWithIPCHandles,
    device_ids: List[int],
    llm_kwargs: dict,
    sampling_params: SamplingParams,
    partial: bool,
    full_after_partial: bool = False,
    weight_group: Callable[[str], str] = _decoder_weight_group,
    prompts_texts: Optional[List[str]] = None,
    tokenizer_dir: Optional[str] = None,
    warm_before_update: bool = False,
    generate_fn: Callable = run_generate,
    threshold: float = 0.9,
) -> None:
    """Run the shared warm/update/finalize/reference-comparison workflow.

    With ``full_after_partial`` the engine is first refit in buckets and checked against the
    reference, then refit once more in one shot and checked again. Both paths are covered by one
    LLM start-up, which dominates the run time. ``partial`` is ignored in that mode.
    """
    if prompts_texts is None:
        prompts_texts = [
            "Hello, my name is",
            "The president of the United States is",
            "The capital of France is",
            "The future of AI is",
        ]

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir or model_dir)
    prompts = [tokenizer.encode(prompt) for prompt in prompts_texts]
    del tokenizer

    with LLM(
        model=model_dir,
        ray_worker_extension_cls="tensorrt_llm.llmapi.rlhf_utils.WorkerExtension",
        tensor_parallel_size=len(device_ids),
        load_format="dummy",
        pipeline_parallel_size=1,
        **llm_kwargs,
    ) as llm:
        if warm_before_update:
            llm.generate(prompts, sampling_params)

        for update_in_buckets in (True, False) if full_after_partial else (partial,):
            if update_in_buckets:
                groups = sorted(
                    {weight_group(name) for name, _ in hf_model.all_weights[hf_model.device_id]}
                )
                for group in groups:
                    ipc_handles = hf_model.get_weight_ipc_handles_serialized(
                        device_ids,
                        weight_filter=lambda name, group=group: (weight_group(name) == group),
                    )
                    llm._collective_rpc("update_weights", (ipc_handles,))
            else:
                ipc_handles = hf_model.get_weight_ipc_handles_serialized(device_ids)
                llm._collective_rpc("update_weights", (ipc_handles,))

            llm._collective_rpc("update_weights", (None,))
            llm_logits, ref_logits = generate_fn(llm, hf_model, prompts, sampling_params)
            compare_logits(llm_logits, ref_logits, threshold=threshold)


_QWEN35_35B_REDUCED_LAYERS = 4
_QWEN35_35B_LAYER_TYPES = [
    "linear_attention",
    "linear_attention",
    "linear_attention",
    "full_attention",
]


def _qwen35_35b_bf16_model_dir() -> str:
    """Resolve the real BF16 checkpoint, with a local override for bring-up."""
    model_dir = os.environ.get("QWEN35_35B_BF16_MODEL_DIR")
    if model_dir:
        return model_dir
    return str(llm_models_root() / "Qwen3.5-35B-A3B")


def _qwen35_35b_test_config(model_dir: str):
    """Keep the exact 35B width while reducing depth for refit-test memory."""
    config = AutoConfig.from_pretrained(model_dir)
    text_config = config.text_config

    text_config.num_hidden_layers = _QWEN35_35B_REDUCED_LAYERS
    text_config.layer_types = _QWEN35_35B_LAYER_TYPES

    # MTP refit is independent of the rollout-model refit under test.
    if hasattr(text_config, "mtp_num_hidden_layers"):
        text_config.mtp_num_hidden_layers = 0

    # Transformers eagerly evaluates this fallback even when
    # moe_intermediate_size is present.
    if not hasattr(text_config, "intermediate_size"):
        text_config.intermediate_size = text_config.moe_intermediate_size

    # Text-only generation still constructs the VLM wrapper.
    config.vision_config.depth = 1
    return config


def _qwen35_35b_model_kwargs() -> dict:
    """Apply the same depth, MTP, and vision reductions to TRT-LLM."""
    return {
        "text_config": {
            "num_hidden_layers": _QWEN35_35B_REDUCED_LAYERS,
            "layer_types": _QWEN35_35B_LAYER_TYPES,
            "mtp_num_hidden_layers": 0,
        },
        "vision_config": {"depth": 1},
    }


def _qwen35_35b_bf16_moe_config(tp_size: int) -> MoeConfig:
    """``MoeConfig`` for the BF16 experts split over ``tp_size`` ranks.

    TRTLLM-Gen's BF16 cubins need a multiple of 128 intermediate columns per
    rank, and the experts are 512 wide, so TP8 (64 per rank) runs CUTLASS.
    """
    if 512 // tp_size % 128 != 0:
        return MoeConfig(tactic="cutlass")
    return MoeConfig(tactic=sm100f_moe_tactic_or_cutlass("trtllm_gen"))


def _qwen35_35b_sampling_params() -> SamplingParams:
    """Sample enough positions to resolve GDN recurrent-state drift.

    compare_logits averages a top-k overlap ratio over the generated positions,
    so at max_tokens=8 it only resolves 1/(8 * topk) steps — too coarse to tell
    real state drift from one arbitrary top-k tie-break. 32 positions also let
    the state accumulate long enough to diverge. Matches _nemotron_h_body.
    """
    return SamplingParams(temperature=0, return_generation_logits=True, max_tokens=32)


class RefQwen35_35BModelWithIPCHandles(RefHFModelWithIPCHandles):
    """Production-width BF16 35B reference model for exact-logit comparison.

    Unlike the generic helper, the source-device IPC entries alias the HF
    parameters instead of cloning them. update_weights only reads these
    allocations, saving one complete model copy on cuda:0 while keeping the
    reference model available for logits comparison.
    """

    def __init__(
        self,
        model_dir: str,
        device_id: int = 0,
        device_ids: Optional[List[int]] = None,
    ):
        self.device_id = device_id
        config = _qwen35_35b_test_config(model_dir)
        self.model = (
            Qwen3_5MoeForConditionalGeneration.from_pretrained(
                model_dir,
                config=config,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager",
                low_cpu_mem_usage=True,
            )
            .eval()
            .to(f"cuda:{device_id}")
        )
        self.all_weights = {}
        self.device_uuid = [get_device_uuid(i) for i in range(torch.cuda.device_count())]
        self._replicate_weights_to_devices(
            list(range(torch.cuda.device_count())) if device_ids is None else device_ids
        )

    def _replicate_weights_to_devices(self, device_ids: List[int]) -> None:
        source_weights = [
            (name, parameter.detach()) for name, parameter in self.model.named_parameters()
        ]
        self.all_weights[self.device_id] = source_weights
        for device_id in device_ids:
            if device_id == self.device_id:
                continue
            self.all_weights[device_id] = [
                (name, parameter.to(f"cuda:{device_id}")) for name, parameter in source_weights
            ]


def _qwen35_35b_weight_group(name: str) -> str:
    """Group repeated layers/experts while separating projection families.

    This produces a practical number of update RPCs and deliberately places
    QKV, Z, B, A, gate-up, and down projections in separate invocations. It
    therefore exercises mapper state across incremental calls rather than
    relying on checkpoint or dictionary order to keep fusion groups together.
    """
    name = re.sub(r"(\.layers\.)\d+\.", r"\1*.", name)
    name = re.sub(r"(\.blocks\.)\d+\.", r"\1*.", name)
    name = re.sub(r"(\.experts\.)\d+\.", r"\1*.", name)
    return name


def _run_generate_qwen35_35b(llm, hf_model, prompts, sampling_params):
    """Compare short generations without allocating 2K-token 248K-vocab logits."""
    llm_responses = []
    llm_logits = []
    for output in llm.generate(prompts, sampling_params):
        llm_logits.append(output.outputs[0].generation_logits)
        llm_responses.append(output.outputs[0].token_ids)

    prompt_max_len = max(len(prompt) for prompt in prompts)
    response_max_len = max(len(response) for response in llm_responses)
    input_ids, attention_mask, position_ids = RefHFModel.pad_data(
        prompts,
        llm_responses,
        prompt_max_len=prompt_max_len,
        response_max_len=response_max_len,
    )
    ref_logits = hf_model.generate_batch_with_padding(
        input_ids,
        attention_mask,
        position_ids,
        llm_responses,
        prompt_max_len=prompt_max_len,
        micro_batch_size=1,
        return_logits=True,
    )
    return llm_logits, ref_logits


def _prefetch_flashinfer_trtllm_gen_artifacts(attempts: int = 3) -> None:
    """Download FlashInfer's TRT-LLM-Gen artifacts once, before the Ray workers start."""
    try:
        from flashinfer.jit.fused_moe import gen_trtllm_gen_fused_moe_sm100_module
    except ImportError:
        return
    enable_rubin = torch.cuda.get_device_capability() == (10, 7)
    for attempt in range(1, attempts + 1):
        try:
            gen_trtllm_gen_fused_moe_sm100_module(enable_rubin=enable_rubin)
            return
        except AssertionError:
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)


def _run_qwen35_35b_update(
    model_dir: str,
    partial: bool,
    tp_size: int = 4,
    explicit_cuda_graph: bool = False,
    full_after_partial: bool = False,
    piecewise_cuda_graph: bool = False,
) -> None:
    if not os.path.isdir(model_dir):
        pytest.skip(f"Model directory {model_dir} does not exist")

    _prefetch_flashinfer_trtllm_gen_artifacts()
    device_ids = list(range(tp_size))
    hf_model = RefQwen35_35BModelWithIPCHandles(model_dir, device_ids=device_ids)
    cuda_graph_config = (
        CudaGraphConfig(batch_sizes=[1, 2], max_batch_size=2) if explicit_cuda_graph else None
    )
    _run_multi_gpu_update_weights(
        model_dir=model_dir,
        hf_model=hf_model,
        device_ids=device_ids,
        llm_kwargs={
            "max_batch_size": 2,
            "max_seq_len": 256,
            "max_num_tokens": 256,
            # The HF reference always carries the GDN state in fp32, so only
            # the engine accumulates rounding with a bf16 state cache. Serving
            # keeps bf16 for throughput (see resolve_ssm_cache_dtype), so a
            # test comparing against HF has to opt in explicitly.
            "kv_cache_config": KvCacheConfig(
                enable_block_reuse=True,
                free_gpu_memory_fraction=0.05,
                mamba_ssm_cache_dtype="float32",
            ),
            **({"cuda_graph_config": cuda_graph_config} if cuda_graph_config is not None else {}),
            **(
                {"torch_compile_config": TorchCompileConfig(enable_piecewise_cuda_graph=True)}
                if piecewise_cuda_graph
                else {}
            ),
            "model_kwargs": _qwen35_35b_model_kwargs(),
            "moe_config": _qwen35_35b_bf16_moe_config(tp_size),
        },
        sampling_params=_qwen35_35b_sampling_params(),
        partial=partial,
        full_after_partial=full_after_partial,
        weight_group=_qwen35_35b_weight_group,
        prompts_texts=["Hello, my name is", "The future of AI is"],
        warm_before_update=True,
        generate_fn=_run_generate_qwen35_35b,
    )


def _run_qwen35_35b_bf16_update(
    partial: bool,
    tp_size: int = 4,
    explicit_cuda_graph: bool = False,
    full_after_partial: bool = False,
    piecewise_cuda_graph: bool = False,
) -> None:
    _run_qwen35_35b_update(
        _qwen35_35b_bf16_model_dir(),
        partial,
        tp_size,
        explicit_cuda_graph,
        full_after_partial,
        piecewise_cuda_graph,
    )


@pytest.mark.gpu4
@pytest.mark.high_cuda_memory
@skip_pre_blackwell
def test_llm_update_weights_qwen35_35b_bf16():
    """Incremental, then one-shot, BF16 refit of the production-width 35B model.

    The incremental refit splits the GDN and MoE fusion groups across RPCs. The engine runs with
    torch.compile and piecewise CUDA graphs, so the prefill graphs captured with the dummy weights
    are replayed after each refit.
    """
    _run_qwen35_35b_bf16_update(partial=False, full_after_partial=True, piecewise_cuda_graph=True)
