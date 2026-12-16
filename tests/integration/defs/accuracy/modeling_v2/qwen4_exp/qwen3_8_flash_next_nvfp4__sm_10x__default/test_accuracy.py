# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Whole-model gates for the qwen4_exp modeling_v2 target qwen3_8_flash_next_nvfp4__sm_10x__default.

``TestModelingV2Qwen38FlashNextNvfp4Sm10xDefault``: Qwen3.8-Flash-Next-NVFP4 on the GPUs the
family serves (``archs.SERVED``), consolidated into minimal single-load deployments across
pre-merge (tp1 MTP3 + IndexShare: GSM8K + MMMU + video + pass keys), post-merge (tp1 CuTeDSL MoE
+ FP8 KV + BF16 state), and QA (dep4 FP8 KV, tp1 disaggregated AgentX, and two-node dep8).
"""

import random
import re

import pytest
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoTokenizer

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.executor.utils import RequestError, get_spawn_proxy_process_env
from tensorrt_llm.inputs import VideoData
from tensorrt_llm.inputs.utils import (
    ConversationMessage,
    MultimodalDataTracker,
    apply_chat_template,
    apply_mm_placeholders,
)
from tensorrt_llm.llmapi import (
    CudaGraphConfig,
    KvCacheConfig,
    MoeConfig,
    MTPDecodingConfig,
    QSASparseAttentionConfig,
    SamplingParams,
)
from tensorrt_llm.quantization import QuantAlgo

from .....conftest import llm_models_root
from ....accuracy_core import (
    GSM8K,
    MMMU,
    LlmapiAccuracyTestHarness,
    assert_acceptance_length,
    compute_acceptance_length,
)
from ....test_disaggregated_serving import launch_disaggregated_llm, run_accuracy_test
from ..._env import scoped_env_overrides

_GPU = divmod(get_sm_version(), 10) if __import__("torch").cuda.is_available() else None

skip_unserved_gpu = pytest.mark.skipif(
    _GPU is None or not archs.served(_GPU),
    reason=f"the qwen4_exp targets serve {archs.served_names()}",
)
skip_without_cute_dsl_moe = pytest.mark.skipif(
    _GPU is None or not archs.fast_path("cute_dsl_moe", _GPU),
    reason="the CuTe DSL MoE does not run on this GPU",
)
skip_not_in_a_world_across_nodes = pytest.mark.skipif(
    not get_spawn_proxy_process_env(), reason="runs inside an MPI world of launched ranks"
)

_VALIDATE = {MODELING_V2_VALIDATE_ENV: "1"}

_DISAGG_WORKER_ENV = {
    **_VALIDATE,
    "PRTE_ALLOW_RUN_AS_ROOT": "1",
    "PRTE_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
}


def _disagg_server_config(ctx_router=None, gen_router=None) -> dict:
    """One context and one generation server on this host, with optional router types."""

    def servers(port, router):
        config = {"num_instances": 1, "urls": [f"localhost:{port}"]}
        if router is not None:
            config["router"] = {"type": router}
        return config

    return {
        "hostname": "localhost",
        "port": 8000,
        "backend": "pytorch",
        "context_servers": servers(8001, ctx_router),
        "generation_servers": servers(8002, gen_router),
    }


def _acceptance_length_from_requests(outputs, draft_len: int) -> float:
    """Mean acceptance length from the requests' own speculative-decoding metrics."""
    accepted = drafted = 0
    for output in outputs:
        spec = output.outputs[0].request_perf_metrics.speculative_decoding
        accepted += spec.total_accepted_draft_tokens
        drafted += spec.total_draft_tokens
    assert drafted > 0, "no request drafted a token"
    return 1.0 + accepted * draft_len / drafted


# ---------------------------------------------------------------- long prompts ---

_PASSKEY_LENGTHS = (3000, 4000, 5000, 6000)
_PASSKEY_DEPTHS = (0.15, 0.5, 0.85)
_PASSKEY_MAX_TOKENS = 160

_COMPONENTS = (
    "scheduler",
    "allocator",
    "tokenizer",
    "router",
    "profiler",
    "exporter",
    "planner",
    "balancer",
    "resolver",
    "dispatcher",
)
_ACTIONS = (
    "reads",
    "rewrites",
    "caches",
    "validates",
    "forwards",
    "compacts",
    "audits",
    "replays",
    "indexes",
    "batches",
)
_OBJECTS = (
    "pending requests",
    "block tables",
    "shard manifests",
    "routing hints",
    "retry budgets",
    "lease records",
    "checkpoint deltas",
    "quota counters",
)
_CLAUSES = (
    "before the next flush",
    "whenever the queue drains",
    "after every shard reports",
    "once the lease expires",
    "while the window is open",
    "until the barrier clears",
)
_STATES = ("consistent", "bounded", "ordered", "reproducible", "idle")
_TOPICS = ("rules", "limits", "guarantees", "hooks", "settings")


def _section(rng: random.Random, number: int) -> str:
    heading = f"## Section {number}: {rng.choice(_COMPONENTS).capitalize()} {rng.choice(_TOPICS)}"
    sentences = [
        f"The {rng.choice(_COMPONENTS)} {rng.choice(_ACTIONS)} the {rng.choice(_OBJECTS)} "
        f"{rng.choice(_CLAUSES)}, so the {rng.choice(_OBJECTS)} stay {rng.choice(_STATES)}."
        for _ in range(6)
    ]
    return heading + "\n\n" + " ".join(sentences)


def _passkey_prompts(tokenizer, lengths=_PASSKEY_LENGTHS) -> list[tuple[str, str]]:
    """``(chat prompt, passkey)`` pairs over ``lengths`` x ``_PASSKEY_DEPTHS``."""
    rng = random.Random(20261014)
    question = (
        "Based on the document above, first state the secret pass key on a line of its own "
        "in the form 'Pass key: <number>'. Then list, one per line, the section headings "
        "that appear in the document, in order."
    )
    prompts = []
    for length in lengths:
        for depth in _PASSKEY_DEPTHS:
            key = str(rng.randint(100000, 999999))
            sections, tokens = [], 0
            while tokens < length - 150:
                sections.append(_section(rng, len(sections) + 1))
                tokens += len(tokenizer.encode(sections[-1]))
            needle = (
                f"IMPORTANT NOTE FOR THE READER: the secret pass key of this document is {key}. "
                f"Remember the pass key {key} exactly."
            )
            position = max(1, min(len(sections) - 1, round(depth * len(sections))))
            body = sections[:position] + [needle] + sections[position:]
            text = "Document:\n\n" + "\n\n".join(body) + "\n\n" + question
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompts.append((prompt, key))
    return prompts


# ---------------------------------------------------------------- media inputs ---

_MODEL_TYPE = "qwen4_exp"
_RED, _BLUE, _GREEN = (220, 30, 30), (30, 60, 220), (30, 170, 60)
_VIDEOS = {
    "red_rightward": (_RED, "right", "red", ("left to right", "to the right", "rightward")),
    "blue_leftward": (_BLUE, "left", "blue", ("right to left", "to the left", "leftward")),
    "green_downward": (_GREEN, "down", "green", ("top to bottom", "downward", "down")),
}
_VIDEO_QUESTION = (
    "What colour is the moving square, and in which direction does it move across the frame? "
    "Answer in one short sentence."
)
_MIXED_QUESTION = (
    "The image shows a square and the video shows a moving square. Answer in exactly this "
    "format: 'Image: <colour of its square>. Video: <colour of its square>.'"
)


def _synthetic_video(name: str, num_frames: int = 16, size: int = 256) -> VideoData:
    """A square of the named colour crossing a plain background in the named direction."""
    color, direction, _, _ = _VIDEOS[name]
    side, margin = 48, 8
    frames = []
    for i in range(num_frames):
        t = i / (num_frames - 1)
        travel = margin + t * (size - side - 2 * margin)
        centre = (size - side) // 2
        x, y = {
            "right": (travel, centre),
            "left": (size - side - travel, centre),
            "down": (centre, travel),
        }[direction]
        frame = Image.new("RGB", (size, size), (235, 235, 235))
        ImageDraw.Draw(frame).rectangle((x, y, x + side, y + side), fill=color)
        frames.append(frame)
    return VideoData(
        frames=frames,
        metadata=dict(
            total_num_frames=num_frames,
            fps=2.0,
            duration=num_frames / 2.0,
            frames_indices=list(range(num_frames)),
        ),
    )


def _synthetic_image(color: tuple, size: int = 256) -> Image.Image:
    """A square of ``color`` on a plain background."""
    image = Image.new("RGB", (size, size), (235, 235, 235))
    quarter = size // 4
    ImageDraw.Draw(image).rectangle((quarter, quarter, size - quarter, size - quarter), fill=color)
    return image


def _mmmu(llm, model_name: str) -> None:
    """MMMU on ``llm`` against the reference row the engine resolves."""
    sampling_params = SamplingParams(
        max_tokens=MMMU.MAX_OUTPUT_LEN,
        truncate_prompt_tokens=MMMU.MAX_INPUT_LEN,
        stop="<|endoftext|>",
    )
    MMMU(model_name).evaluate(
        llm,
        sampling_params=sampling_params,
        extra_evaluator_kwargs=dict(chat_template_kwargs=dict(enable_thinking=False)),
    )


def _media_request(tokenizer, processor, text: str, items: list[tuple[str, object]]) -> dict:
    """One request carrying ``items``, ``(modality, data)`` pairs in prompt order."""
    tracker = MultimodalDataTracker(_MODEL_TYPE)
    for modality, data in items:
        tracker.add_data(modality, data)
    counts = tracker.placeholder_counts()
    message = ConversationMessage(role="user", content=text, media=[])
    apply_mm_placeholders(_MODEL_TYPE, message, counts, tracker)
    prompt = apply_chat_template(
        model_type=_MODEL_TYPE,
        tokenizer=tokenizer,
        processor=processor,
        conversation=[message],
        add_generation_prompt=True,
        mm_placeholder_counts=[counts],
        chat_template_kwargs=dict(enable_thinking=False),
    )
    media, _ = tracker.retrieve_all_sync()
    return dict(prompt=prompt, multi_modal_data=media, mm_item_order=tracker.item_order())


_DEP4 = dict(tensor_parallel_size=4, moe_expert_parallel_size=4, enable_attention_dp=True)

_QUANTIZED_KV = [
    pytest.param(_DEP4, "fp8", {}, id="dep4_fp8_kv"),
]

_MTP3_LAYOUTS = [
    pytest.param(
        dict(
            tensor_parallel_size=8,
            moe_expert_parallel_size=8,
            enable_attention_dp=True,
            gpus_per_node=4,
        ),
        id="dep8",
        marks=[skip_not_in_a_world_across_nodes, pytest.mark.skip_less_mpi_world_size(8)],
    ),
]


class TestModelingV2Qwen38FlashNextNvfp4Sm10xDefault(LlmapiAccuracyTestHarness):
    """qwen3.8-flash-next-nvfp4 / sm_10x / default: minimal consolidated deployments."""

    MODEL_NAME = "Qwen/Qwen3.8-Flash-Next"
    MODEL_PATH = f"{llm_models_root()}/Qwen3.8-Flash-Next-NVFP4"

    EXTRA_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        chat_template_kwargs=dict(enable_thinking=False),
    )
    GSM8K_MAX_OUTPUT_LEN = 512

    KV_CACHE = KvCacheConfig(
        free_gpu_memory_fraction=0.6,
        enable_block_reuse=False,
        mamba_ssm_cache_dtype="bfloat16",
    )
    MOE = MoeConfig(backend="TRTLLM")

    ENGINE_MTP = dict(
        max_seq_len=16384,
        max_batch_size=128,
        max_num_tokens=8192,
        enable_chunked_prefill=False,
        kv_cache_config=KV_CACHE,
        cuda_graph_config=CudaGraphConfig(enable_padding=True, max_batch_size=128),
        moe_config=MOE,
    )
    MTP3 = MTPDecodingConfig(max_draft_len=3)

    ACCEPTANCE_KEY_MTP3 = "ModelingV2Qwen38FlashNextNvfp4Sm10xDefault::mtp3"

    TP1_KV_CACHE_FP8_BF16_STATE = KvCacheConfig(
        dtype="fp8",
        free_gpu_memory_fraction=0.6,
        enable_block_reuse=True,
        mamba_ssm_cache_dtype="bfloat16",
    )
    TP1_KV_CACHE_MULTIMODAL = KvCacheConfig(
        free_gpu_memory_fraction=0.6,
        enable_block_reuse=False,
        mamba_ssm_cache_dtype="float32",
    )

    TP1_ENGINE = dict(
        max_seq_len=16384,
        max_batch_size=32,
        enable_chunked_prefill=True,
        kv_cache_config=TP1_KV_CACHE_MULTIMODAL,
        cuda_graph_config=CudaGraphConfig(),
        moe_config=MOE,
    )

    TP1_ACCEPTANCE_KEY_LONG_CONTEXT = (
        "ModelingV2Qwen38FlashNextNvfp4Sm10xDefault::tp1_mtp3_long_context"
    )
    TP1_ACCEPTANCE_KEY_OPT_IN = (
        "ModelingV2Qwen38FlashNextNvfp4Sm10xDefault::tp1_mtp3_cutedsl_fp8_kv_bf16_state"
    )
    TP1_ACCEPTANCE_KEY_OPT_IN_LONG_CONTEXT = (
        "ModelingV2Qwen38FlashNextNvfp4Sm10xDefault::"
        "tp1_mtp3_cutedsl_fp8_kv_bf16_state_long_context"
    )

    def _gsm8k(self, mocker, llm, label: str, key: str) -> None:
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", self.GSM8K_MAX_OUTPUT_LEN)
        GSM8K(self.MODEL_NAME).evaluate(llm, extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
        acceptance_length = compute_acceptance_length(llm)
        print(f"[AL] {label} acceptance_length = {acceptance_length:.3f}")
        assert_acceptance_length(key, acceptance_length)

    def _passkeys(self, llm, lengths, draft_len, key, label) -> None:
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        prompts = _passkey_prompts(tokenizer, lengths)
        assert_acceptance_length(key, self._passkey_acceptance(llm, prompts, label, draft_len))

    def _passkey_acceptance(self, llm, prompts, label, draft_len: int = 3) -> float:
        texts = [prompt for prompt, _ in prompts] + [prompts[len(prompts) // 2][0]]
        outputs = llm.generate(
            texts,
            SamplingParams(max_tokens=_PASSKEY_MAX_TOKENS, temperature=0, return_perf_metrics=True),
            use_tqdm=False,
        )
        missed = [
            key
            for (_, key), output in zip(prompts, outputs)
            if key not in output.outputs[0].text[:_PASSKEY_MAX_TOKENS]
        ]
        assert not missed, (
            f"{label}: pass keys not stated back: {missed} of {[key for _, key in prompts]}"
        )
        twins = outputs[len(prompts) // 2], outputs[-1]
        assert twins[0].outputs[0].token_ids == twins[1].outputs[0].token_ids, (
            f"{label}: the same prompt in two slots gave different tokens"
        )
        acceptance_length = _acceptance_length_from_requests(outputs, draft_len)
        print(f"[AL] {label} acceptance_length = {acceptance_length:.3f}")
        return acceptance_length

    def _video_checks(self, llm):
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        processor = AutoProcessor.from_pretrained(
            self.MODEL_PATH, use_fast=True, trust_remote_code=True
        )
        greedy = SamplingParams(max_tokens=96, temperature=0)

        def ask(text, items):
            request = _media_request(tokenizer, processor, text, items)
            return llm.generate_async(request, sampling_params=greedy).result().outputs[0].text

        for name, (_, _, colour, directions) in _VIDEOS.items():
            answer = ask(_VIDEO_QUESTION, [("video", _synthetic_video(name))]).lower()
            assert colour in answer and any(d in answer for d in directions), (name, answer)

        image = _synthetic_image((250, 200, 0))
        for items, video_colour in (
            ([("video", _synthetic_video("blue_leftward")), ("image", image)], "blue"),
            ([("image", image), ("video", _synthetic_video("red_rightward"))], "red"),
        ):
            answer = ask(_MIXED_QUESTION, items).lower()
            assert re.search(r"image:\W*yellow", answer), answer
            assert re.search(rf"video:\W*{video_colour}", answer), answer

        with pytest.raises(RequestError, match="frames of 192x192 = 36864 patches"):
            ask(
                "What shape and colour is in the image?",
                [("image", _synthetic_image(_RED, 3072))],
            )
        answer = ask(_VIDEO_QUESTION, [("video", _synthetic_video("red_rightward"))]).lower()
        assert "red" in answer and "right" in answer, answer

    @skip_unserved_gpu
    def test_tp1_mtp3_gsm8k_mmmu_video_long_context(self, mocker):
        """One GPU at tp1: MTP3, IndexShare, chunked prefill, fp32 state; GSM8K + MMMU + video + pass keys."""
        engine = dict(
            self.TP1_ENGINE,
            sparse_attention_config=QSASparseAttentionConfig(index_share_for_mtp_iteration=True),
        )
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                speculative_config=self.MTP3,
                enable_iter_perf_stats=True,
                max_stats_len=-1,
                **engine,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            self._gsm8k(mocker, llm, "tp1 mtp3", self.ACCEPTANCE_KEY_MTP3)
            _mmmu(llm, self.MODEL_NAME)
            self._video_checks(llm)
            self._passkeys(
                llm,
                _PASSKEY_LENGTHS,
                self.MTP3.max_draft_len,
                self.TP1_ACCEPTANCE_KEY_LONG_CONTEXT,
                "tp1 mtp3 long context",
            )

    @skip_unserved_gpu
    @skip_without_cute_dsl_moe
    def test_tp1_mtp3_cutedsl_fp8_kv_bf16_state(self, mocker):
        """One GPU at tp1: CuTeDSL MoE, FP8 KV, BF16 state, IndexShare off; GSM8K + pass keys."""
        engine = dict(
            self.TP1_ENGINE,
            max_seq_len=8192,
            moe_config=MoeConfig(backend="CUTEDSL"),
            kv_cache_config=self.TP1_KV_CACHE_FP8_BF16_STATE,
            sparse_attention_config=QSASparseAttentionConfig(index_share_for_mtp_iteration=False),
        )
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                speculative_config=self.MTP3,
                enable_iter_perf_stats=True,
                max_stats_len=-1,
                **engine,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            self._gsm8k(mocker, llm, "tp1 mtp3 opt-in", self.TP1_ACCEPTANCE_KEY_OPT_IN)
            self._passkeys(
                llm,
                _PASSKEY_LENGTHS,
                self.MTP3.max_draft_len,
                self.TP1_ACCEPTANCE_KEY_OPT_IN_LONG_CONTEXT,
                "tp1 mtp3 opt-in long context",
            )

    @skip_unserved_gpu
    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize("parallel, kv_dtype, variant", _QUANTIZED_KV)
    def test_mtp3_gsm8k_quantized_kv(self, mocker, parallel, kv_dtype, variant):
        """Four GPUs at dep4: attention DP + EP4, FP8 KV, MTP3; GSM8K + 3k-6k pass keys."""
        paged_context = variant.get("paged_context", True)
        kv_cache_config = KvCacheConfig(
            dtype=kv_dtype,
            free_gpu_memory_fraction=0.6,
            enable_block_reuse=paged_context,
            mamba_ssm_cache_dtype="bfloat16",
        )
        engine = dict(
            self.ENGINE_MTP, enable_chunked_prefill=paged_context, kv_cache_config=kv_cache_config
        )
        key = f"{self.ACCEPTANCE_KEY_MTP3}_{kv_dtype}_kv"
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                speculative_config=self.MTP3,
                enable_iter_perf_stats=True,
                max_stats_len=-1,
                **engine,
                **parallel,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            self._gsm8k(mocker, llm, f"mtp3 {kv_dtype} kv", key)
            self._passkeys(
                llm, _PASSKEY_LENGTHS, 3, f"{key}_long_context", f"mtp3 {kv_dtype} kv long context"
            )

    @skip_unserved_gpu
    @pytest.mark.parametrize("parallel", _MTP3_LAYOUTS)
    def test_mtp3_gsm8k(self, mocker, request, parallel):
        """Two-node dep8: GSM8K with three drafts over bf16 KV."""
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                speculative_config=self.MTP3,
                enable_iter_perf_stats=True,
                max_stats_len=-1,
                **self.ENGINE_MTP,
                **parallel,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            label = f"{request.node.callspec.id} mtp3 gsm8k"
            self._gsm8k(mocker, llm, label, self.ACCEPTANCE_KEY_MTP3)

    AGENTX_ENV = {
        "TRTLLM_ENABLE_PDL": "1",
        "TRTLLM_KV_TRANSFER_NUM_THREADS": "8",
        "TRTLLM_MODELING_V2_DENSE_FP8": "1",
        "TRTLLM_MODELING_V2_GDN_INPROJ_NVFP4": "1",
        "TRTLLM_MODELING_V2_MTP_MOE_NVFP4": "1",
        "TRTLLM_MODELING_V2_MTP_HEAD_NVFP4": "1",
        "TRTLLM_MODELING_V2_TARGET_HEAD_NVFP4": "1",
        "TRTLLM_MODELING_V2_MTP_DENSE_FP8": "1",
    }

    @skip_unserved_gpu
    @pytest.mark.timeout(5400)
    @pytest.mark.skip_less_device(2)
    @pytest.mark.skip_less_device_memory(145000)
    @pytest.mark.skip_less_host_memory(204800)
    def test_tp1_disaggregated_mtp2(self, mocker):
        """One context and one generation GPU at tp1: AgentX NVFP4 KV + MTP2 + NIXL transceiver."""
        common_config = {
            "modeling_v2": "require",
            "max_seq_len": 262144,
            "max_num_tokens": 8192,
            "enable_chunked_prefill": True,
            "disable_mm_encoder": True,
            "moe_config": {"backend": "TRTLLM"},
            "scheduler_config": {"capacity_scheduler_policy": "MAX_UTILIZATION"},
            "cache_transceiver_config": {"backend": "NIXL", "transceiver_runtime": "PYTHON"},
        }
        kv_cache_config = {
            "dtype": "nvfp4",
            "free_gpu_memory_fraction": 0.85,
            "mamba_ssm_cache_dtype": "bfloat16",
            "use_kv_cache_manager_v2": True,
            "tokens_per_block": 32,
        }
        prefill_capture_num_tokens = (
            [2**i for i in range(10)] + list(range(768, 3328, 256)) + [4096, 6144, 8192]
        )
        ctx_server_config = {
            **common_config,
            "max_batch_size": 32,
            "kv_cache_config": {
                **kv_cache_config,
                "enable_block_reuse": True,
                "block_reuse_config": {"policy": "per_conversation", "max_num_turns": 3},
                "mamba_state_config": {
                    "periodic_snapshot_interval": 0,
                    "additional_snapshot_offsets_from_end": [2],
                },
            },
            "cuda_graph_config": {"enable_padding": True, "max_batch_size": 32},
            "prefill_cuda_graph_backend": "breakable",
            "prefill_capture_num_tokens": prefill_capture_num_tokens,
            "speculative_config": {"decoding_type": "MTP", "max_draft_len": 2},
        }
        gen_server_config = {
            **common_config,
            "max_batch_size": 128,
            "kv_cache_config": {**kv_cache_config, "enable_block_reuse": False},
            "cuda_graph_config": {
                "enable_padding": True,
                "batch_sizes": list(range(1, 17)) + list(range(24, 129, 8)),
            },
            "speculative_config": {
                "decoding_type": "MTP",
                "max_draft_len": 2,
                "use_rejection_sampling": True,
            },
        }

        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", self.GSM8K_MAX_OUTPUT_LEN)
        with launch_disaggregated_llm(
            _disagg_server_config(ctx_router="conversation", gen_router="load_balancing"),
            ctx_server_config,
            gen_server_config,
            self.MODEL_PATH,
            max_workers=128,
            extra_env={**_DISAGG_WORKER_ENV, **self.AGENTX_ENV},
            assert_worker_log_contains="target head NVFP4",
        ) as llm:
            llm.args.quant_config.quant_algo = QuantAlgo.MIXED_PRECISION
            llm.args.quant_config.kv_cache_quant_algo = QuantAlgo.NVFP4
            llm.args.speculative_config = MTPDecodingConfig(max_draft_len=2)
            run_accuracy_test(
                llm,
                self.MODEL_NAME,
                ["GSM8K"],
                extra_evaluator_kwargs={GSM8K: self.EXTRA_EVALUATOR_KWARGS},
                timeout=3000,
            )
