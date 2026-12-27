# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import gc
import os
import re
import weakref
from typing import Any, Callable, Iterator

import pytest
import torch
from _torch.ray_orchestrator.single_gpu.test_llm_update_weights import (
    RefHFModelWithIPCHandles,
    compare_logits,
)
from transformers import (
    AutoConfig,
    AutoTokenizer,
    PretrainedConfig,
    Qwen3_5MoeForConditionalGeneration,
)
from utils.llm_data import llm_models_root
from utils.torch_ref import RefHFModel
from utils.util import skip_pre_blackwell

from tensorrt_llm import LLM
from tensorrt_llm._torch.modules.mxfp8_utils import dequant_mxfp8_weight, quant_bf16_to_mxfp8
from tensorrt_llm._torch.utils import get_device_uuid
from tensorrt_llm.llmapi import (
    KvCacheConfig,
    MambaStateConfig,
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


@pytest.fixture(autouse=True)
def release_shared_cuda_memory() -> Iterator[None]:
    """Reclaim producer-side CUDA IPC memory between parametrize IDs."""
    yield
    # Break reference cycles so the test-local hf_model actually dies now.
    gc.collect()
    # Free sent IPC storages whose consumers have already closed them.
    torch.cuda.ipc_collect()
    # Return freed cached segments to the driver so other processes
    # (the next test's Ray workers) can allocate them.
    torch.cuda.empty_cache()


class PiecewiseReplayProbeExtension(WorkerExtension):
    """A ``WorkerExtension`` that counts the replays of the piecewise CUDA graphs captured when the
    probe is installed. Graphs captured later, and the decode CUDA graphs, are not counted."""

    engine: Any  # set by the Ray worker that hosts the extension
    _original_replay: Callable | None = None

    def install_piecewise_replay_probe(self) -> None:
        assert self._original_replay is None, "the replay probe is already installed"
        backend = self.engine.model_engine._torch_compile_backend
        # Weak keys: a graph a refit drops must not lend its identity to a new one.
        counts: weakref.WeakKeyDictionary[torch.cuda.CUDAGraph, int] = weakref.WeakKeyDictionary(
            {
                entry.cuda_graph: 0
                for runner in backend._piecewise_runners
                for entry in runner.entries.values()
                if entry.cuda_graph is not None
            }
        )
        assert counts, "no piecewise graph has been captured"
        replay = torch.cuda.CUDAGraph.replay

        def counting_replay(graph: torch.cuda.CUDAGraph, *args: Any, **kwargs: Any) -> None:
            if graph in counts:
                counts[graph] += 1
            return replay(graph, *args, **kwargs)

        torch.cuda.CUDAGraph.replay = counting_replay
        self._original_replay = replay
        self._replay_counts = counts

    def reset_piecewise_replays(self) -> None:
        for graph in list(self._replay_counts):
            self._replay_counts[graph] = 0

    def piecewise_replays(self) -> int:
        """The replays counted so far; the probe is removed."""
        assert self._original_replay is not None, "the replay probe is not installed"
        torch.cuda.CUDAGraph.replay = self._original_replay
        self._original_replay = None
        return sum(self._replay_counts.values())


_PIECEWISE_REPLAY_PROBE_EXTENSION = (
    "_torch.ray_orchestrator.multi_gpu.test_llm_update_weights_multi_gpu."
    "PiecewiseReplayProbeExtension"
)


def _run_multi_gpu_update_weights(
    *,
    model_dir: str,
    hf_model: RefHFModelWithIPCHandles,
    device_ids: list[int],
    llm_kwargs: dict,
    sampling_params: SamplingParams,
    weight_group: Callable[[str], str],
    prompts_texts: list[str],
    generate_fn: Callable[
        [LLM, RefHFModelWithIPCHandles, list[list[int]], SamplingParams],
        tuple[list[torch.Tensor], list[torch.Tensor]],
    ],
    threshold: float,
) -> None:
    """Refit an engine started with dummy weights in one bucket per ``weight_group``, and compare
    it with the reference.

    The prompts must span a whole KV block. They are sent twice before the refit, to prove that the
    engine reuses them, and a lone request after it must find nothing to reuse. Every rank must
    replay a piecewise CUDA graph while serving the requests that are compared.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    prompts = [tokenizer.encode(prompt) for prompt in prompts_texts]
    del tokenizer

    with LLM(
        model=model_dir,
        ray_worker_extension_cls=_PIECEWISE_REPLAY_PROBE_EXTENSION,
        tensor_parallel_size=len(device_ids),
        load_format="dummy",
        pipeline_parallel_size=1,
        **llm_kwargs,
    ) as llm:
        llm.generate(prompts, sampling_params)
        reused = [out.cached_tokens for out in llm.generate(prompts, sampling_params)]
        assert all(reused), f"the warm-up prompts are not reused: {reused}"
        llm._collective_rpc("install_piecewise_replay_probe")

        groups = sorted(
            {weight_group(name) for name, _ in hf_model.all_weights[hf_model.device_id]}
        )
        for group in groups:
            ipc_handles = hf_model.get_weight_ipc_handles_serialized(
                device_ids, weight_filter=lambda name, group=group: (weight_group(name) == group)
            )
            llm._collective_rpc("update_weights", (ipc_handles,))
        llm._collective_rpc("update_weights", (None,))

        # One request: prompts that share a prefix reuse each other's fresh blocks.
        (out,) = llm.generate(prompts[:1], sampling_params)
        assert out.cached_tokens == 0, f"a refit left {out.cached_tokens} cached tokens reusable"
        # The lone request cached the shared prefix; the compared prefill should run in full.
        llm._collective_rpc("reset_prefix_cache")

        llm._collective_rpc("reset_piecewise_replays")
        llm_logits, ref_logits = generate_fn(llm, hf_model, prompts, sampling_params)
        compare_logits(llm_logits, ref_logits, threshold=threshold)
        replays = llm._collective_rpc("piecewise_replays")
        assert all(n > 0 for n in replays), (
            f"no piecewise graph replayed after the refit: {replays}"
        )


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


def _qwen35_35b_test_config(model_dir: str) -> PretrainedConfig:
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


def _run_generate_qwen35_35b(
    llm: LLM,
    hf_model: RefHFModel,
    prompts: list[list[int]],
    sampling_params: SamplingParams,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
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


class RefQwen35MXFP8ModelWithIPCHandles(RefHFModelWithIPCHandles):
    """Production-width Qwen3.5 MoE reference whose routed experts are quantized to MXFP8 in place.

    The checkpoint is a Qwen3_5MoeForConditionalGeneration: its vocab_size and
    num_hidden_layers live under `text_config`, so the generic
    AutoModelForCausalLM path fails with "no attribute 'vocab_size'". The
    source-device IPC entries alias the HF parameters instead of cloning them:
    update_weights only reads these allocations, which saves one complete model
    copy on cuda:0 while the reference model stays available for the logits
    comparison.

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

    def __init__(
        self,
        model_dir: str,
        device_id: int = 0,
        device_ids: list[int] | None = None,
    ) -> None:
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
    def _quantize_2d(cls, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """MXFP8-quantize a [..., K] tensor; blocks run along the last dim."""
        flat = w.reshape(-1, w.shape[-1]).to(torch.bfloat16)
        q, s = quant_bf16_to_mxfp8(flat, cls.MXFP8_BLOCK_SIZE)
        return (q.reshape(w.shape), s.reshape(*w.shape[:-1], w.shape[-1] // cls.MXFP8_BLOCK_SIZE))

    def _emit_expert_projection(
        self,
        out: list[tuple[str, torch.Tensor]],
        prefix: str,
        expert_id: int,
        leaf: str,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        """Emit one per-expert projection in NeMo-RL refit naming.

        Returns the dequantized tensor so the caller can restore it into the
        reference model.
        """
        q, s = self._quantize_2d(tensor)
        name = f"{prefix}.{expert_id}.{leaf}.weight"
        out.append((name, q))
        out.append((name.removesuffix(".weight") + ".weight_scale_inv", s))
        return dequant_mxfp8_weight(q, s, self.MXFP8_BLOCK_SIZE).to(torch.bfloat16)

    def _replicate_weights_to_devices(self, device_ids: list[int]) -> None:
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


# About 90 tokens, i.e. two full KV blocks of 32.
_LONG_PREFIX = "The quick brown fox jumps over the lazy dog. " * 8


def _run_qwen35_mxfp8_update(
    tp_size: int = 4,
) -> None:
    """MXFP8 refit of the Qwen3.5 MoE test shape against a BF16 reference."""
    model_dir = _qwen35_35b_bf16_model_dir()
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
            "kv_cache_config": KvCacheConfig(
                enable_block_reuse=True,
                free_gpu_memory_fraction=0.05,
                mamba_ssm_cache_dtype="bfloat16",
                # A recurrent-state snapshot at every KV block, which a request needs to reuse a
                # prefix of a hybrid model.
                mamba_state_config=MambaStateConfig(periodic_snapshot_interval=32),
            ),
            "model_kwargs": _qwen35_mxfp8_model_kwargs(),
            "moe_config": MoeConfig(tactic="cutlass"),
            "torch_compile_config": TorchCompileConfig(enable_piecewise_cuda_graph=True),
            "disable_mm_encoder": True,
        },
        sampling_params=SamplingParams(temperature=0, return_generation_logits=True, max_tokens=8),
        weight_group=_qwen35_35b_weight_group,
        # A shared prefix several KV blocks long: prefix reuse works on whole blocks only.
        prompts_texts=[
            _LONG_PREFIX + "Hello, my name is",
            _LONG_PREFIX + "The future of AI is",
        ],
        generate_fn=_run_generate_qwen35_35b,
        # The engine also quantizes activations to MXFP8; the BF16 reference does not.
        threshold=0.85,
    )


@pytest.mark.gpu4
@pytest.mark.high_cuda_memory
@skip_pre_blackwell
def test_llm_update_weights_qwen35_35b_mxfp8_pcg() -> None:
    """Incremental MXFP8 refit of the production-width 35B model.

    The routed experts are quantized to MXFP8 and the rest stays BF16. The incremental refit splits
    the GDN and MoE fusion groups across RPCs. The engine runs with torch.compile and piecewise CUDA
    graphs, so the prefill graphs captured with the dummy weights are replayed after the refit; the
    test checks on every rank that they are.
    Prefix-cache reuse is on: the warm-up generate runs on dummy weights, and no request after the
    refit may reuse the KV blocks it cached.
    """
    _run_qwen35_mxfp8_update()
