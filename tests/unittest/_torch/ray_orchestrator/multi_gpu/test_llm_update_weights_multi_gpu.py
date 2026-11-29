# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import gc
import json
import os
import re
import time
from typing import Callable, List, Optional, Tuple

import pytest
import torch
from _torch.ray_orchestrator.single_gpu.test_llm_update_weights import (
    RefHFModelWithIPCHandles,
    compare_logits,
    run_generate,
)
from safetensors import safe_open
from test_common.moe_tactics import sm100f_moe_tactic_or_cutlass
from transformers import AutoConfig, AutoTokenizer, Qwen3_5MoeForConditionalGeneration
from utils.llm_data import llm_models_root
from utils.torch_ref import RefHFModel
from utils.util import skip_pre_blackwell, skip_pre_rubin

from tensorrt_llm import LLM
from tensorrt_llm._torch.modules.mxfp8_utils import dequant_mxfp8_weight, quant_bf16_to_mxfp8
from tensorrt_llm._torch.utils import get_device_uuid
from tensorrt_llm.executor.ray.utils import control_action_decorator
from tensorrt_llm.llmapi import (
    CudaGraphConfig,
    KvCacheConfig,
    MoeConfig,
    SamplingParams,
    TorchCompileConfig,
)
from tensorrt_llm.llmapi.rlhf_utils import WorkerExtension

# Ray-backed LLM teardown only fires from RayExecutor.shutdown(), which runs
# after pytest-threadleak's per-test snapshot — see the matching docstring in
# tests/unittest/_torch/ray_orchestrator/single_gpu/test_llm_update_weights.py
# (the parent test module this file imports from).
pytestmark = pytest.mark.threadleak(enabled=False)

# Tokens generated per prompt before comparing logits against the HF reference. The
# top-k overlap check does not need long generations, and the HF eager reference
# pass scales linearly with this value.
NUM_COMPARE_TOKENS = 32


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


_QWEN35_35B_TP8 = 8
_QWEN35_35B_REDUCED_LAYERS = 4
_QWEN35_35B_LAYER_TYPES = [
    "linear_attention",
    "linear_attention",
    "linear_attention",
    "full_attention",
]
_QWEN35_35B_TP8_EXTENSION = (
    "_torch.ray_orchestrator.multi_gpu.test_llm_update_weights_multi_gpu."
    "Qwen35_35BTP8WorkerExtension"
)


def _mxfp8_397b_model_dir() -> str:
    """BF16 397B checkpoint, for reproducing the 397B MXFP8 shapes cheaply.

    Same architecture family and layer_types pattern as the 35B model, so the
    reduced-depth config applies unchanged; what differs is the width and
    expert count (hidden 4096 vs 2048, moe_intermediate 1024 vs 512, 512
    experts vs 256) and the TP8/MEP8 split the 397B recipe runs. Four layers of
    it fit on two nodes, which is the point: the full e2e needs sixteen.
    """
    model_dir = os.environ.get("MXFP8_397B_MODEL_DIR")
    if model_dir:
        return model_dir
    return str(llm_models_root() / "Qwen3.5-397B-A17B")


def _mxfp8_base_model_dir() -> str:
    """BF16 base checkpoint the MXFP8 reference quantizes on the fly.

    No MXFP8 checkpoint is needed (none is published for Qwen3 / Qwen3.5): the
    test runs a single layer with load_format="dummy" and pushes quantized
    weights in through update_weights.

    The reference builds Qwen3_5MoeForConditionalGeneration directly (via
    RefQwen35_35BModelWithIPCHandles), so the nested text_config is handled and
    no flat-config model is required.
    """
    model_dir = os.environ.get("MXFP8_BASE_MODEL_DIR")
    if model_dir:
        return model_dir
    return str(llm_models_root() / "Qwen3.5-35B-A3B")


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


def _qwen35_35b_is_test_weight(name: str) -> bool:
    """Select checkpoint weights used by the reduced-depth text model."""
    if name.startswith("model.visual.") or ".mtp." in name:
        return False
    layer_match = re.search(r"\.layers\.(\d+)\.", name)
    return not (layer_match and int(layer_match.group(1)) >= _QWEN35_35B_REDUCED_LAYERS)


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


def _qwen35_35b_selected_checkpoint_names(model_dir: str) -> List[str]:
    """Return the production-width text weights used by the reduced-depth test."""
    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]

    return sorted(name for name in weight_map if _qwen35_35b_is_test_weight(name))


def _qwen35_35b_load_checkpoint_group(
    model_dir: str, weight_group: str, device: torch.device
) -> List[Tuple[str, torch.Tensor]]:
    """Load one incremental update group onto a Ray worker's local GPU."""
    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]

    selected_by_shard = {}
    for name in _qwen35_35b_selected_checkpoint_names(model_dir):
        if _qwen35_35b_weight_group(name) == weight_group:
            selected_by_shard.setdefault(weight_map[name], []).append(name)

    weights = []
    for shard, names in sorted(selected_by_shard.items()):
        with safe_open(os.path.join(model_dir, shard), framework="pt", device="cpu") as checkpoint:
            weights.extend((name, checkpoint.get_tensor(name).to(device)) for name in sorted(names))
    return weights


def _return_local_weight(tensor: torch.Tensor, *_: object) -> torch.Tensor:
    """Return a worker-local tensor through the refit handle interface."""
    return tensor


class Qwen35_35BTP8WorkerExtension(WorkerExtension):
    """Refit helpers that also work when TP8 spans two Ray nodes."""

    def get_test_device_name(self) -> str:
        return torch.cuda.get_device_name(self.device_id)

    @control_action_decorator
    def update_weights_from_local_checkpoint(
        self, model_dir: str, weight_group: Optional[str] = None
    ) -> None:
        """Load a bucket beside each worker, avoiding cross-node CUDA IPC."""
        if weight_group is None:
            WorkerExtension.update_weights.__wrapped__(self, None)
            return

        local_weights = _qwen35_35b_load_checkpoint_group(
            model_dir,
            weight_group,
            torch.device("cuda", self.device_id),
        )
        device_uuid = get_device_uuid(self.device_id)
        handles = {
            device_uuid: [
                (
                    name,
                    (
                        _return_local_weight,
                        (weight, None, None, None, None, None, None),
                    ),
                )
                for name, weight in local_weights
            ]
        }
        WorkerExtension.update_weights.__wrapped__(self, handles)

    @control_action_decorator
    def update_mxfp8_weights_from_local_checkpoint(
        self, model_dir: str, weight_group: Optional[str] = None
    ) -> None:
        """Load and quantize a worker-local MXFP8 bucket."""
        if weight_group is None:
            WorkerExtension.update_weights.__wrapped__(self, None)
            return

        checkpoint_weights = _qwen35_35b_load_checkpoint_group(
            model_dir,
            weight_group,
            torch.device("cuda", self.device_id),
        )
        local_weights = []
        for name, weight in checkpoint_weights:
            match = re.fullmatch(
                r"(?P<prefix>.*\.mlp\.experts)\.(?P<projection>gate_up_proj|down_proj)",
                name,
            )
            if match is None:
                local_weights.append((name, weight))
                continue

            prefix = match.group("prefix")
            projection = match.group("projection")
            for start in range(0, weight.shape[0], 8):
                end = min(start + 8, weight.shape[0])
                if projection == "gate_up_proj":
                    intermediate_size = weight.shape[1] // 2
                    projections = (
                        ("gate_proj", weight[start:end, :intermediate_size]),
                        ("up_proj", weight[start:end, intermediate_size:]),
                    )
                else:
                    projections = (("down_proj", weight[start:end]),)

                for projection_name, projection_weight in projections:
                    data, scale = RefQwen35MXFP8ModelWithIPCHandles._quantize_2d(projection_weight)
                    for offset, expert_id in enumerate(range(start, end)):
                        weight_name = f"{prefix}.{expert_id}.{projection_name}.weight"
                        local_weights.append((weight_name, data[offset]))
                        local_weights.append(
                            (
                                weight_name.removesuffix(".weight") + ".weight_scale_inv",
                                scale[offset],
                            )
                        )

        device_uuid = get_device_uuid(self.device_id)
        handles = {
            device_uuid: [
                (
                    name,
                    (
                        _return_local_weight,
                        (weight, None, None, None, None, None, None),
                    ),
                )
                for name, weight in local_weights
            ]
        }
        WorkerExtension.update_weights.__wrapped__(self, handles)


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


def _attach_to_tp8_ray_cluster(monkeypatch) -> None:
    """Attach to a cluster with eight GPUs when the driver has only four."""
    test_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    python_path = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH",
        f"{test_root}{os.pathsep}{python_path}" if python_path else test_root,
    )
    monkeypatch.setenv("TLLM_RAY_FORCE_LOCAL_CLUSTER", "0")

    import ray

    if not ray.is_initialized():
        try:
            ray.init(address="auto", ignore_reinit_error=True)
        except ConnectionError:
            pytest.skip(
                "TP8 requires either eight local B200s or an attached Ray cluster with eight B200s"
            )

    available_gpus = int(ray.cluster_resources().get("GPU", 0))
    if available_gpus < _QWEN35_35B_TP8:
        pytest.skip(f"TP8 requires eight cluster GPUs, found {available_gpus}")


def _run_qwen35_35b_tp8_multinode_update() -> None:
    """Run the TP8 CUDA Graph test with checkpoint buckets local to each worker."""
    model_dir = _qwen35_35b_bf16_model_dir()
    if not os.path.isdir(model_dir):
        pytest.skip(f"Model directory {model_dir} does not exist")

    groups = sorted(
        {
            _qwen35_35b_weight_group(name)
            for name in _qwen35_35b_selected_checkpoint_names(model_dir)
        }
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    prompts = [tokenizer.encode(prompt) for prompt in ["Hello, my name is", "The future of AI is"]]
    del tokenizer
    sampling_params = _qwen35_35b_sampling_params()

    def generate_logits(llm):
        return [
            output.outputs[0].generation_logits for output in llm.generate(prompts, sampling_params)
        ]

    def update(llm) -> None:
        for group in groups:
            llm._collective_rpc("update_weights_from_local_checkpoint", (model_dir, group))
        llm._collective_rpc("update_weights_from_local_checkpoint", (model_dir, None))

    with LLM(
        model=model_dir,
        ray_worker_extension_cls=_QWEN35_35B_TP8_EXTENSION,
        orchestrator_type="ray",
        tensor_parallel_size=_QWEN35_35B_TP8,
        load_format="dummy",
        pipeline_parallel_size=1,
        max_batch_size=2,
        max_seq_len=256,
        max_num_tokens=256,
        cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 2], max_batch_size=2),
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=True,
            free_gpu_memory_fraction=0.05,
            mamba_ssm_cache_dtype="bfloat16",
        ),
        model_kwargs=_qwen35_35b_model_kwargs(),
        moe_config=_qwen35_35b_bf16_moe_config(_QWEN35_35B_TP8),
    ) as llm:
        device_names = llm._collective_rpc("get_test_device_name")
        assert all("B200" in name.upper() for name in device_names), (
            f"TP8 alignment coverage requires B200 GPUs, got {device_names}"
        )

        # Capture before refit, then replay the same graph after two identical
        # cross-bucket updates. The 35B TP8 layout executes the alignment clone.
        llm.generate(prompts, sampling_params)
        update(llm)
        reference_logits = generate_logits(llm)
        update(llm)
        updated_logits = generate_logits(llm)
        compare_logits(updated_logits, reference_logits)


@pytest.mark.high_cuda_memory
@skip_pre_blackwell
def test_llm_partial_update_weights_qwen35_35b_bf16_tp8_cuda_graph(
    monkeypatch,
):
    """Exercise TP8's BF16 alignment clone through CUDA Graph replay."""
    if torch.cuda.device_count() >= _QWEN35_35B_TP8:
        device_names = [
            torch.cuda.get_device_name(device_id) for device_id in range(_QWEN35_35B_TP8)
        ]
        assert all("B200" in name.upper() for name in device_names), (
            f"TP8 alignment coverage requires B200 GPUs, got {device_names}"
        )
        _run_qwen35_35b_bf16_update(
            partial=True,
            tp_size=_QWEN35_35B_TP8,
            explicit_cuda_graph=True,
        )
        return

    _attach_to_tp8_ray_cluster(monkeypatch)
    _run_qwen35_35b_tp8_multinode_update()


@pytest.mark.part5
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


class RefQwen35MXFP8ModelWithIPCHandles(RefQwen35_35BModelWithIPCHandles):
    """Qwen3.5 MoE reference whose weights are quantized to MXFP8 in place.

    Built on the Qwen3.5 reference rather than the NVFP4 one because the
    checkpoint is a Qwen3_5MoeForConditionalGeneration: its vocab_size and
    num_hidden_layers live under `text_config`, so the generic
    AutoModelForCausalLM path fails with "no attribute 'vocab_size'".

    Routed MoE experts only, matching the production contract
    (FP8_BLOCK_QUANT_KWARGS.modules_to_not_convert in NeMo-RL): attention,
    shared experts, routers, GDN, embeddings, lm_head and the vision tower
    stay BF16. `_qwen35_mxfp8_model_kwargs` passes the matching
    `ignored_layers`, since a module the engine quantizes but the reference
    does not would be fed BF16 bytes as if they were e4m3.

    Deliberately not "quantize everything": a fused QKV Linear under MXFP8
    hits a separate, unrelated limitation. With an attention output gate the
    fused 'q' slot spans 2*q_size rows while the checkpoint's q_proj scale
    has q_size, so the scale cannot be sliced to match the weight ("scale
    has 128 rows but the shard spans 256"). No NeMo-RL recipe quantizes
    attention, so that path is out of scope here; MXFP8LinearMethod now
    asserts the mismatch instead of failing deep inside a tensor copy.
    """

    MXFP8_BLOCK_SIZE = 32

    EXCLUDE_PATTERNS = [
        "embed_tokens",
        "lm_head",
        "layernorm",
        "norm",
        "ln_",
        "embeddings",
        "mlp.gate.weight",  # MoE router stays BF16
        "visual",
        "vision",
    ]
    # Routed experts only. "mlp.experts." is what separates them from the
    # shared expert, whose projections carry the same leaf names.
    INCLUDE_PATTERNS = [
        "mlp.experts.",
    ]

    @classmethod
    def _should_quantize(cls, name: str, param: torch.Tensor) -> bool:
        name_lower = name.lower()
        if any(pattern in name_lower for pattern in cls.EXCLUDE_PATTERNS):
            return False
        if not any(pattern in name_lower for pattern in cls.INCLUDE_PATTERNS):
            return False
        # 1x32 blocks run along K; anything whose last dim is not a multiple of
        # the block size (or that is not at least 2D) cannot be MXFP8.
        return param.dim() >= 2 and param.shape[-1] % cls.MXFP8_BLOCK_SIZE == 0

    @classmethod
    def _quantize_2d(cls, w: torch.Tensor):
        """MXFP8-quantize a [..., K] tensor; blocks run along the last dim."""
        flat = w.reshape(-1, w.shape[-1]).to(torch.bfloat16)
        q, s = quant_bf16_to_mxfp8(flat, cls.MXFP8_BLOCK_SIZE)
        return (q.reshape(w.shape), s.reshape(*w.shape[:-1], w.shape[-1] // cls.MXFP8_BLOCK_SIZE))

    def _emit_expert_projection(self, out, prefix, expert_id, leaf, tensor):
        """Emit one per-expert projection in NeMo-RL refit naming.

        Returns the dequantized tensor so the caller can restore it into the
        reference model.
        """
        q, s = self._quantize_2d(tensor)
        name = f"{prefix}.{expert_id}.{leaf}.weight"
        out.append((name, q))
        out.append((name.removesuffix(".weight") + ".weight_scale_inv", s))
        return dequant_mxfp8_weight(q, s, self.MXFP8_BLOCK_SIZE).to(torch.bfloat16)

    def _replicate_weights_to_devices(self, device_ids: List[int]) -> None:
        """Mirror what NeMo-RL sends at refit time.

        nemo_rl's fp8._convert_fused_expert_weight expands the stacked expert
        tensors into per-expert gate_proj/up_proj/down_proj names and quantizes
        each one, so TRT-LLM never sees a fused expert tensor from a refit.
        This test guards that contract, not the raw-checkpoint layout: loading a
        Qwen3.5 BF16 checkpoint directly puts the MoE in FUSED_GATE_UP_PROJ
        mode, a path no NeMo-RL recipe takes.

        Layout, read from the checkpoint rather than assumed: gate_up_proj is
        [E, 2I, H] and down_proj is [E, H, I] -- i.e. [E, out, in], so the
        contraction dim is already last and no transpose is needed. MXFP8
        blocks run along that dim. This matches what
        fp8._convert_fused_expert_weight slices (`tensor[start:end,
        :intermediate_size, :]`).
        """
        source_weights = []
        quantized = 0
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                lowered = name.lower()
                is_expert = (
                    ".mlp.experts." in lowered
                    and parameter.dim() == 3
                    and not any(p in lowered for p in self.EXCLUDE_PATTERNS)
                )
                if not is_expert:
                    source_weights.append((name, parameter.detach()))
                    continue

                prefix, leaf = name.rsplit(".", 1)
                stacked = parameter.detach()
                rebuilt = []
                for expert_id in range(stacked.shape[0]):
                    per_expert = stacked[expert_id]
                    if leaf == "gate_up_proj":
                        half = per_expert.shape[0] // 2
                        gate = self._emit_expert_projection(
                            source_weights, prefix, expert_id, "gate_proj", per_expert[:half]
                        )
                        up = self._emit_expert_projection(
                            source_weights, prefix, expert_id, "up_proj", per_expert[half:]
                        )
                        rebuilt.append(torch.cat((gate, up), dim=0))
                    else:
                        rebuilt.append(
                            self._emit_expert_projection(
                                source_weights, prefix, expert_id, "down_proj", per_expert
                            )
                        )
                # Put the dequantized values back so the reference logits carry
                # the same MXFP8 rounding as the engine's.
                parameter.copy_(torch.stack(rebuilt, dim=0).to(parameter.dtype))
                quantized += 1
        assert quantized > 0, "no stacked expert tensor matched the filter"

        self.all_weights[self.device_id] = source_weights
        for device_id in device_ids:
            if device_id == self.device_id:
                continue
            self.all_weights[device_id] = [
                (n, t.to(f"cuda:{device_id}")) for n, t in source_weights
            ]


def _qwen35_mxfp8_model_kwargs() -> dict:
    """Qwen3.5 test-shape kwargs plus the MXFP8 quantization config.

    model_config.py maps quant_method="mxfp8" to QuantAlgo.MXFP8 and asserts
    the block size is exactly [1, 32].
    """
    kwargs = _qwen35_35b_model_kwargs()
    kwargs["quantization_config"] = {
        "quant_method": "mxfp8",
        "weight_block_size": [1, 32],
        # Must mirror RefQwen35MXFP8ModelWithIPCHandles' filter exactly: a
        # module the engine quantizes but the reference does not would be fed
        # BF16 bytes as if they were e4m3, and vice versa.
        #
        # linear_attn is not merely a convention here -- the GDN mixer's
        # in_proj_ba projects to N=16, and the MXFP8 GEMM requires N % 32 == 0
        # ("RuntimeError: N (16) must be divisible by 32"), so those layers
        # cannot be MXFP8 at all. The production recipe keeps them BF16 for the
        # same reason (see modules_to_not_convert in the 397B fp8 recipe).
        # Mirror of the reference filter: everything except routed experts,
        # the same scope as NeMo-RL's FP8_BLOCK_QUANT_KWARGS.
        "ignored_layers": [
            "*self_attn*",
            "*linear_attn*",
            "*mlp.gate",
            "*mlp.shared_expert*",
            "*visual*",
            "*vision*",
            "*embed_tokens*",
            "lm_head",
        ],
    }
    return kwargs


def _run_qwen35_mxfp8_update(
    partial: bool,
    tp_size: int = 4,
    model_dir: Optional[str] = None,
) -> None:
    """MXFP8 refit of the Qwen3.5 MoE test shape against a BF16 reference."""
    model_dir = model_dir or _mxfp8_base_model_dir()
    if not os.path.isdir(model_dir):
        pytest.skip(f"Model directory {model_dir} does not exist")

    device_ids = list(range(tp_size))
    hf_model = RefQwen35MXFP8ModelWithIPCHandles(model_dir, device_ids=device_ids)
    _run_multi_gpu_update_weights(
        model_dir=model_dir,
        hf_model=hf_model,
        device_ids=device_ids,
        llm_kwargs={
            "max_batch_size": 2,
            "max_seq_len": 256,
            "max_num_tokens": 256,
            # load_format="dummy" is set by _run_multi_gpu_update_weights.
            # Block reuse off: warm_before_update runs a generate against the
            # load_format="dummy" engine, whose MXFP8 scale buffer is
            # uninitialised. A garbage UE8M0 exponent denormalises to inf, so
            # the warmup writes NaN KV blocks; a refit replaces the weights but
            # does not invalidate the cache, and a prompt that hits those blocks
            # then produces NaN logits while a prompt that misses is exact.
            # (Observed as 397B prompt0 cosine=nan while prompt1 cosine=0.9997.)
            "kv_cache_config": KvCacheConfig(
                enable_block_reuse=False,
                free_gpu_memory_fraction=0.05,
                mamba_ssm_cache_dtype="bfloat16",
            ),
            "model_kwargs": _qwen35_mxfp8_model_kwargs(),
            "moe_config": MoeConfig(tactic="cutlass"),
            "torch_compile_config": TorchCompileConfig(enable_piecewise_cuda_graph=True),
            "disable_mm_encoder": True,
        },
        sampling_params=SamplingParams(temperature=0, return_generation_logits=True, max_tokens=8),
        partial=partial,
        weight_group=_qwen35_35b_weight_group,
        # NaN follows the text, not the batch slot: swapping these two showed
        # "Hello, my name is" NaN in either position while "The future of AI
        # is" stayed at cosine 0.9997. Content-dependence points at routing.
        prompts_texts=["Hello, my name is", "The future of AI is"],
        warm_before_update=True,
        generate_fn=_mxfp8_generate_with_stats,
        # The engine also quantizes activations to MXFP8; the BF16 reference does not.
        threshold=0.85,
    )


def _mxfp8_generate_with_stats(llm, hf_model, prompts, sampling_params):
    """Wrap the shared generate step to report how far the logits actually are.

    Token overlap alone cannot separate "the refit loaded garbage" from "MXFP8
    is coarse enough to flip a greedy argmax": both show up as 0% overlap. The
    engine quantizes activations to MXFP8 as well (use_mxfp8_act_scaling), while
    the reference only carries the dequantized weights, so some divergence is
    expected by construction. A high cosine with flipped argmax means precision;
    a low cosine means the weights themselves are wrong.
    """
    llm_logits, ref_logits = _run_generate_qwen35_35b(llm, hf_model, prompts, sampling_params)
    for i, (a, b) in enumerate(zip(llm_logits, ref_logits)):
        x = a.float().flatten()
        y = b.float().to(x.device).flatten()
        n = min(x.numel(), y.numel())
        x, y = x[:n], y[:n]
        cos = torch.nn.functional.cosine_similarity(x, y, dim=0).item()
        rel = ((x - y).norm() / y.norm().clamp_min(1e-6)).item()
        top1 = (
            (x.reshape(a.shape[0], -1).argmax(-1) == y.reshape(a.shape[0], -1).argmax(-1))
            .float()
            .mean()
            .item()
        )
        print(
            f"[MXFP8DBG] logits prompt{i}: cosine={cos:.4f} rel_err={rel:.4f} "
            f"top1_match={top1:.2%} finite={bool(torch.isfinite(x).all())}",
            flush=True,
        )
    return llm_logits, ref_logits


def _run_qwen35_397b_mxfp8_tp8_multinode(
    torch_compile_config: Optional[TorchCompileConfig],
) -> List[torch.Tensor]:
    """Refit TP8 and return short generation logits."""
    model_dir = _mxfp8_397b_model_dir()
    if not os.path.isdir(model_dir):
        pytest.skip(f"Model directory {model_dir} does not exist")

    groups = sorted(
        {
            _qwen35_35b_weight_group(name)
            for name in _qwen35_35b_selected_checkpoint_names(model_dir)
        }
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    prompts = [tokenizer.encode(prompt) for prompt in ["Hello, my name is", "The future of AI is"]]
    del tokenizer
    sampling_params = SamplingParams(
        temperature=0,
        return_generation_logits=True,
        max_tokens=4,
    )

    llm_kwargs = {}
    if torch_compile_config is not None:
        llm_kwargs["torch_compile_config"] = torch_compile_config
    # Temporary isolation control: distinguish torch.compile/MXFP8 refit from any CUDA-graph recapture.
    if os.environ.get("TLLM_TEST_DISABLE_CUDA_GRAPHS"):
        llm_kwargs["cuda_graph_config"] = None
    # Diagnostic override for the Rubin TP8 PCG regression: retain AUTO as the
    # production default, but permit an isolated NCCL control run without
    # changing the model/refit/capture lifecycle under test.
    allreduce_strategy = os.environ.get("TLLM_TEST_ALLREDUCE_STRATEGY")
    if allreduce_strategy:
        llm_kwargs["allreduce_strategy"] = allreduce_strategy

    with LLM(
        model=model_dir,
        ray_worker_extension_cls=_QWEN35_35B_TP8_EXTENSION,
        tensor_parallel_size=_QWEN35_35B_TP8,
        load_format="dummy",
        pipeline_parallel_size=1,
        max_batch_size=2,
        max_seq_len=256,
        max_num_tokens=256,
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False,
            free_gpu_memory_fraction=0.05,
            mamba_ssm_cache_dtype="float32",
        ),
        model_kwargs=_qwen35_mxfp8_model_kwargs(),
        moe_config=MoeConfig(tactic="cutlass"),
        enable_chunked_prefill=True,
        disable_mm_encoder=True,
        **llm_kwargs,
    ) as llm:
        # Match RL by capturing the dummy model before refit.  The opt-out is
        # an isolation control for the Rubin PCG regression: it leaves the
        # real MXFP8 refit and final PCG capture intact, but removes only the
        # initial capture -> release -> recapture lifecycle.
        if not os.environ.get("TLLM_TEST_SKIP_PREFIT_PCG_CAPTURE"):
            llm.generate(prompts, sampling_params)
        for group in groups:
            llm._collective_rpc(
                "update_mxfp8_weights_from_local_checkpoint",
                (model_dir, group),
            )
        llm._collective_rpc(
            "update_mxfp8_weights_from_local_checkpoint",
            (model_dir, None),
        )
        return [
            output.outputs[0].generation_logits.detach().cpu()
            for output in llm.generate(prompts, sampling_params)
        ]


@pytest.mark.high_cuda_memory
@skip_pre_blackwell
def _run_qwen35_397b_bf16_tp8_multinode(
    torch_compile_config: Optional[TorchCompileConfig],
) -> List[torch.Tensor]:
    """TP8 BF16 refit control matching the 397B MXFP8 repro topology."""
    model_dir = _mxfp8_397b_model_dir()
    if not os.path.isdir(model_dir):
        pytest.skip(f"Model directory {model_dir} does not exist")

    groups = sorted(
        {
            _qwen35_35b_weight_group(name)
            for name in _qwen35_35b_selected_checkpoint_names(model_dir)
        }
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    prompts = [tokenizer.encode(prompt) for prompt in ["Hello, my name is", "The future of AI is"]]
    del tokenizer
    sampling_params = SamplingParams(temperature=0, return_generation_logits=True, max_tokens=4)
    llm_kwargs = {}
    if torch_compile_config is not None:
        llm_kwargs["torch_compile_config"] = torch_compile_config
    # Temporary isolation control: disable normal CUDA graphs while retaining torch.compile.
    if os.environ.get("TLLM_TEST_DISABLE_CUDA_GRAPHS"):
        llm_kwargs["cuda_graph_config"] = None

    with LLM(
        model=model_dir,
        ray_worker_extension_cls=_QWEN35_35B_TP8_EXTENSION,
        orchestrator_type="ray",
        tensor_parallel_size=_QWEN35_35B_TP8,
        load_format="dummy",
        pipeline_parallel_size=1,
        max_batch_size=2,
        max_seq_len=256,
        max_num_tokens=256,
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False, free_gpu_memory_fraction=0.05, mamba_ssm_cache_dtype="float32"
        ),
        model_kwargs=_qwen35_35b_model_kwargs(),
        moe_config=MoeConfig(tactic="cutlass"),
        enable_chunked_prefill=True,
        disable_mm_encoder=True,
        **llm_kwargs,
    ) as llm:
        llm.generate(prompts, sampling_params)
        for group in groups:
            llm._collective_rpc("update_weights_from_local_checkpoint", (model_dir, group))
        llm._collective_rpc("update_weights_from_local_checkpoint", (model_dir, None))
        return [
            output.outputs[0].generation_logits.detach().cpu()
            for output in llm.generate(prompts, sampling_params)
        ]


@pytest.mark.high_cuda_memory
@skip_pre_rubin
def test_llm_update_weights_qwen35_397b_bf16_tp8_compiled_no_pcg(monkeypatch):
    """BF16 control: eager and torch.compile TP8 refits must agree without PCG."""
    _attach_to_tp8_ray_cluster(monkeypatch)
    eager_logits = _run_qwen35_397b_bf16_tp8_multinode(None)
    compiled_logits = _run_qwen35_397b_bf16_tp8_multinode(TorchCompileConfig())
    assert all(torch.isfinite(logits).all() for logits in eager_logits)
    assert all(torch.isfinite(logits).all() for logits in compiled_logits)
    compare_logits(compiled_logits, eager_logits)


@pytest.mark.high_cuda_memory
@skip_pre_rubin
def test_llm_update_weights_qwen35_397b_mxfp8_tp8_piecewise_cuda_graph(
    monkeypatch,
):
    """Compare TP8 refit logits with and without PWCG."""
    _attach_to_tp8_ray_cluster(monkeypatch)
    eager_logits = _run_qwen35_397b_mxfp8_tp8_multinode(None)
    piecewise_logits = _run_qwen35_397b_mxfp8_tp8_multinode(
        TorchCompileConfig(enable_piecewise_cuda_graph=True)
    )
    assert all(torch.isfinite(logits).all() for logits in eager_logits)
    assert all(torch.isfinite(logits).all() for logits in piecewise_logits)
    compare_logits(piecewise_logits, eager_logits)


@pytest.mark.high_cuda_memory
@skip_pre_rubin
def test_llm_update_weights_qwen35_397b_mxfp8_tp8_eager_repeat(
    monkeypatch,
):
    """Control: two independent TP8 MXFP8 refits without PCG must agree."""
    _attach_to_tp8_ray_cluster(monkeypatch)
    first_eager_logits = _run_qwen35_397b_mxfp8_tp8_multinode(None)
    second_eager_logits = _run_qwen35_397b_mxfp8_tp8_multinode(None)
    assert all(torch.isfinite(logits).all() for logits in first_eager_logits)
    assert all(torch.isfinite(logits).all() for logits in second_eager_logits)
    compare_logits(second_eager_logits, first_eager_logits)


@pytest.mark.high_cuda_memory
@skip_pre_blackwell
def test_llm_update_weights_qwen35_397b_mxfp8_tp8_compiled_no_pcg(
    monkeypatch,
):
    """Control: torch.compile without piecewise CUDA graphs must agree with eager."""
    _attach_to_tp8_ray_cluster(monkeypatch)
    eager_logits = _run_qwen35_397b_mxfp8_tp8_multinode(None)
    compiled_logits = _run_qwen35_397b_mxfp8_tp8_multinode(TorchCompileConfig())
    assert all(torch.isfinite(logits).all() for logits in eager_logits)
    assert all(torch.isfinite(logits).all() for logits in compiled_logits)
    compare_logits(compiled_logits, eager_logits)


@pytest.mark.high_cuda_memory
@skip_pre_blackwell
def test_llm_update_weights_qwen35_397b_mxfp8_tp1():
    """397B shapes on a single GPU: isolates TP sharding as a variable.

    The isolated MoE probe (no TP) is numerically correct at these shapes and
    the same full-model test passes at 35B/TP4, so TP sharding of the MXFP8
    routed experts is the remaining difference. If this passes, TP is the
    trigger; if it fails, the trigger is elsewhere in the full-model path.
    """
    _run_qwen35_mxfp8_update(partial=False, tp_size=1, model_dir=_mxfp8_397b_model_dir())


@pytest.mark.gpu4
@pytest.mark.high_cuda_memory
@skip_pre_blackwell
def test_llm_update_weights_qwen35_397b_mxfp8():
    """397B width and expert count at TP4, i.e. on a single 4-GPU node.

    Isolates the width/expert-count half of the 397B configuration from the
    TP8/MEP8 half: the reference model is replicated onto every device in one
    process, so TP8 needs eight *local* GPUs, which a 4-GPU node cannot give.
    If the MXFP8 refit fails here, the trigger is the shape; if it passes, the
    trigger is the 8-way split.
    """
    _run_qwen35_mxfp8_update(partial=False, tp_size=4, model_dir=_mxfp8_397b_model_dir())


@pytest.mark.gpu4
@pytest.mark.high_cuda_memory
@skip_pre_blackwell
def test_llm_partial_update_weights_qwen35_397b_mxfp8():
    """Bucketed variant of the 397B-shape refit at TP4."""
    _run_qwen35_mxfp8_update(partial=True, tp_size=4, model_dir=_mxfp8_397b_model_dir())


@pytest.mark.gpu8
@pytest.mark.high_cuda_memory
@skip_pre_blackwell
def test_llm_update_weights_qwen35_397b_mxfp8_tp8():
    """397B shapes at TP8: reproduces the width, expert count and MoE EP split
    of the 16-node recipe on two nodes, so an MXFP8 refit failure that only
    appears at 397B scale can be chased without an e2e allocation."""
    _run_qwen35_mxfp8_update(partial=False, tp_size=8, model_dir=_mxfp8_397b_model_dir())


@pytest.mark.gpu8
@pytest.mark.high_cuda_memory
@skip_pre_blackwell
def test_llm_partial_update_weights_qwen35_397b_mxfp8_tp8():
    """Bucketed variant of the 397B-shape refit."""
    _run_qwen35_mxfp8_update(partial=True, tp_size=8, model_dir=_mxfp8_397b_model_dir())
