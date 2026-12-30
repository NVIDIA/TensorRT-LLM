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
family serves (``archs.SERVED``): one rank (tp1, the ``test_tp1_*`` cases), two (tp2, dep2),
four (tp4, tep4, dep4) and eight over two nodes (dep8).

Each test runs one engine (two for the breakable-graph comparison) and checks every feature
that engine carries, so a feature is covered without a test of its own. Every test passes
``modeling_v2="require"``: under ``"auto"`` a configuration that missed the target's routing
would fall back to the built-in model, pass, and report the built-in's numbers as the
target's. The checkpoint is also served disaggregated, the target on both sides of the hop:
one rank per engine with the AgentX engines, and dep2 on both.
"""

import random
import re
import time

import pytest
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoTokenizer

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as target_modeling,
)
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import BreakableCUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._utils import get_sm_version, is_flashinfer_gdn_decode_supported_arch
from tensorrt_llm.executor.base_worker import BaseWorker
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
    MambaStateConfig,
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

_GPU = divmod(get_sm_version(), 10)

skip_unserved_gpu = pytest.mark.skipif(
    not archs.served(_GPU), reason=f"the qwen4_exp targets serve {archs.served_names()}"
)
skip_without_cute_dsl_moe = pytest.mark.skipif(
    not archs.fast_path("cute_dsl_moe", _GPU), reason="the CuTe DSL MoE does not run on this GPU"
)
skip_without_flashinfer_ring = pytest.mark.skipif(
    not is_flashinfer_gdn_decode_supported_arch(),
    reason="FlashInfer ships no GDN decode / verify kernels for this GPU",
)
# A world across nodes is launched from outside (`trtllm-llmapi-launch` under an MPI launcher);
# the case names its node size (`gpus_per_node`), and `skip_less_mpi_world_size` its ranks.
skip_not_in_a_world_across_nodes = pytest.mark.skipif(
    not get_spawn_proxy_process_env(), reason="runs inside an MPI world of launched ranks"
)

# Check the target's step contract on the first forward, against metadata the
# engine prepared; the flag has to reach the worker rank.
_VALIDATE = {MODELING_V2_VALIDATE_ENV: "1"}

# Every worker of a disaggregated test: the step-contract check, and what a worker spawning
# its second rank over MPI needs in a container running as root (docker/Dockerfile.multi).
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


def _target_core(llm: LLM):
    """The target's core module.

    Reachable only with the executor in this process (``TLLM_WORKER_USE_SINGLE_PROCESS=1``),
    where the iteration stats that ``compute_acceptance_length`` reads are not collected.
    """
    worker = llm._executor
    assert isinstance(worker, BaseWorker)
    assert worker.engine is not None
    model = worker.engine.model_engine.model
    assert isinstance(
        model, target_modeling.Qwen38FlashNextNvfp4Sm10xDefaultForConditionalGenerationV2
    )
    return model.language_model.model


def _count_prefill_graph_replays(monkeypatch: pytest.MonkeyPatch) -> dict[int, int]:
    """Replays of the breakable prefill graph by bucket, filled as the engine runs.

    Needs the executor in this process. Without it a case that sets
    ``prefill_cuda_graph_backend="breakable"`` could pass on the eager path.
    """
    replays: dict[int, int] = {}
    replay = BreakableCUDAGraphRunner.replay

    def counting_replay(self, num_tokens):
        replays[num_tokens] = replays.get(num_tokens, 0) + 1
        return replay(self, num_tokens)

    monkeypatch.setattr(BreakableCUDAGraphRunner, "replay", counting_replay)
    return replays


def _acceptance_length_from_requests(outputs, draft_len: int) -> float:
    """Mean acceptance length from the requests' own speculative-decoding metrics.

    Needs ``SamplingParams(return_perf_metrics=True)``. A draft loop yields one target token
    plus the drafts it accepted.
    """
    accepted = drafted = 0
    for output in outputs:
        spec = output.outputs[0].request_perf_metrics.speculative_decoding
        accepted += spec.total_accepted_draft_tokens
        drafted += spec.total_draft_tokens
    assert drafted > 0, "no request drafted a token"
    return 1.0 + accepted * draft_len / drafted


# ---------------------------------------------------------------- long prompts ---
# Prompts past the QSA indexer's 2048-token budget, so every decode step of the
# target and of its MTP draft layer takes the sparse attention path.

_PASSKEY_LENGTHS = (3000, 4000, 5000, 6000)
_PASSKEY_LENGTHS_LONG = (3000, 6000, 9000, 12000)
# 33 prompts, each past the indexer's budget, 32 of which one batch carries.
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
    """``(chat prompt, passkey)`` pairs over ``lengths`` x ``_PASSKEY_DEPTHS``.

    Each prompt is a generated document of about that many tokens with one pass key sentence
    at that relative depth, the same bytes in every run.
    """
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


# ------------------------------------------------------------------ word problems ---

_WORD_PROBLEM_SUFFIX = "Solve it step by step and finish with 'The answer is <number>.'"
_WORD_PROBLEMS = (
    (
        "A bakery bakes 7 trays of 12 muffins and sells all but 9. How many muffins did it sell?",
        "75",
    ),
    (
        "Tom has 3 boxes of 24 pencils and gives away 19 pencils. How many pencils does he "
        "have left?",
        "53",
    ),
    (
        "A train travels 60 miles per hour for 2.5 hours, then 40 miles per hour for 3 hours. "
        "How many miles does it travel in total?",
        "270",
    ),
    (
        "Sara buys 5 notebooks at $3 each and 4 pens at $2 each and pays with a $50 bill. "
        "How many dollars of change does she get?",
        "27",
    ),
    ("A rectangle is 14 cm long and 9 cm wide. What is its perimeter in cm?", "46"),
    (
        "125 students attend; 40% play soccer and one fifth of the others play tennis. "
        "How many students play tennis?",
        "15",
    ),
)


# ---------------------------------------------------------------- media inputs ---

_MODEL_TYPE = "qwen4_exp"
_RED, _BLUE, _GREEN = (220, 30, 30), (30, 60, 220), (30, 170, 60)
# name -> (square colour, direction, colour word, direction phrases an answer may use)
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
    """A square of the named colour crossing a plain background in the named direction.

    The frames are built in memory, so no video decoder is involved.
    """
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
    # MMMU adds <|endoftext|> to the stop token, as the built-in model's MMMU test does.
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
    """One request carrying ``items``, ``(modality, data)`` pairs in prompt order.

    It holds the chat prompt with its placeholders, the media and the ``mm_item_order``
    manifest that splices several modalities back in prompt order.
    """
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


# The layouts routing admits, as LLM API parallel arguments. Each cuts the weights
# differently and crosses ranks differently, and a wrong cut still produces fluent text, so
# every layout runs one gsm8k against an anchor: tep4, tp4 and dep4 below, dep2 in the
# disaggregated case.
# Attention split by head over four ranks, the routed experts by expert.
_TEP4 = dict(tensor_parallel_size=4, moe_expert_parallel_size=4, enable_attention_dp=False)
# Attention split by head, every expert split by intermediate (160 of 640 rows a rank).
_TP4 = dict(
    tensor_parallel_size=4,
    moe_tensor_parallel_size=4,
    moe_expert_parallel_size=1,
    enable_attention_dp=False,
)
# Attention replicated, each rank serving its own requests; the routed experts by expert.
_DEP4 = dict(tensor_parallel_size=4, moe_expert_parallel_size=4, enable_attention_dp=True)
# The same over two nodes of four GPUs.
_DEP8 = dict(
    tensor_parallel_size=8,
    moe_expert_parallel_size=8,
    enable_attention_dp=True,
    gpus_per_node=4,
)

# The quantized KV pools: NVFP4 at tp4 with the breakable prefill graph (routed at attention
# TP only); FP8 at dep4 (MTP under attention DP, each rank drafting for its own requests); FP8
# at tep4 over FlashInfer's ring replay (`TRTLLM_USE_GDN_FLASHINFER_REPLAY=force`, which fails
# the build if the ring cannot run); NVFP4 at tep4 with chunked prefill and block reuse off, so
# the engine leaves its paged-context attention off and the target takes it for the NVFP4 pool.
# The attention-TP cases run 6 query heads a KV head on each rank. FP8 at dep4 once more with the
# MoE round trip on the Lamport transport (`TRTLLM_QWEN4_EXP_DP_MOE_COMM=lamport`, SM103 only),
# once more with host-indexed slots and the router front (`lamport_step` and
# `TRTLLM_QWEN4_EXP_DP_ROUTER_FRONT=1`, class S: the bf16 trunk router at 48-112 gathered rows),
# and FP8 at tep4 once more with each decode MoE block's finalize and all-reduce in one Lamport
# launch (`TRTLLM_QWEN4_EXP_TEP_FINAR=early`, SM103 only), and once with every opt-in tep4 form on
# (the draft layer on the one-rank form, the router GEMM in the route front's launch, the split-K
# projections past the low-M table, the fused finalize all-reduce with the shared-expert quarter
# at 3-4 requests, the verify index keys read before the PDL wait at 1-2 requests, the decode GQA
# on the half-height e4m3 entry; SM103 only).
# FP8 at dep4 once
# more with both output projections on the bf16 mid-rows GEMM
# (`TRTLLM_QWEN4_EXP_DP_OUT_PROJ_BF16=all`, opt-in, another K split; SM103 only), and once more
# with the two opt-in attention-DP row ranges: the grouped sparse GQA from 2 requests a rank
# (`TRTLLM_QWEN4_EXP_DP_GQA_MIN_REQUESTS=2`, another summation order than split-K) and the
# cluster top-k up to 256 rows (`TRTLLM_QWEN4_EXP_DP_TOPK_CLUSTER_ROWS=256`), and once with
# those row ranges on the trunk's bitmap-union verify kernel (`TRTLLM_QWEN4_EXP_DP_GQA_BITMAP=1`,
# class S, SM103 only), the draft's one-row passes on it too
# (`TRTLLM_QWEN4_EXP_DP_DRAFT_GQA_GROUPED1=1`). FP8 at dep4 once more with the e4m3 QSA index anchors
# (`TRTLLM_QWEN4_EXP_INDEX_KEY_FP8=1`, opt-in and lossy against the bf16 keys: every anchor and
# the index query rounded to e4m3), which only the pass keys reach (gsm8k stays dense). FP8 at
# dep4 once more with every opt-in attention-DP decode form of the dep follow-ups on (the heads
# over vocabulary slices, the draft attention input in the one-rank form, the two-tile hc first
# kernel, both output projections and the draft one on the bf16 mid-rows GEMM from 5 rows; over
# the host-indexed Lamport round trip; SM103 only). Then the whole attention-DP stack the AgentX
# front points run, every opt-in form together on top of the default ones (host-indexed Lamport
# slots, the router front, both output projections on the bf16 GEMM, both row ranges at their
# widest on the bitmap-union verify kernel, the e4m3 index anchors, the dep follow-ups' forms
# above, and the draft runner's own routing (`TRTLLM_QWEN4_EXP_DP_DRAFTPACK=all`; the fused
# reduce-scatter with the finalize folded in and the draft combine are on by default over the
# Lamport transport); SM103 only), at dep4 and at dep8 (two nodes of one rack; there with the
# heads' group over the NVLink domain, the low-row floors at 2 requests a rank, the packed MoE
# gather with the owner's router on the bf16 mid-rows GEMM, and the dep8 front's decode fusions:
# the MoE-side site folded into the output projection at every row count with the 6-way plan at
# MMA N 32, and the trunk verify's index scores launched early behind a PDL anchor convert; as
# the dep8 front ran them). FP8 at dep4 once more with those fusions alone on top of the bf16
# output projections, the e4m3 index anchors and the host-indexed Lamport slots (SM103 only).
_DP_FRONT_STACK = dict(
    lamport="lamport_step",
    router_front=True,
    out_proj_bf16="all",
    dp_rows=True,
    dp_bitmap=True,
    dp_opt_in=True,
    index_key_fp8=True,
    draftpack="all",
    topk_cowrite=True,
)
_DP8_FRONT_STACK = dict(_DP_FRONT_STACK, dp8_domain=True, pack=True, dp_fuse=True)
_QUANTIZED_KV = [
    pytest.param(_TP4, "nvfp4", dict(breakable=True), id="tp4_nvfp4_kv_breakable"),
    pytest.param(_DEP4, "fp8", {}, id="dep4_fp8_kv"),
    pytest.param(
        _DEP4,
        "fp8",
        dict(lamport="lamport"),
        id="dep4_fp8_kv_lamport",
        marks=pytest.mark.skipif(
            get_sm_version() != 103, reason="the Lamport MoE round trip is certified on SM103"
        ),
    ),
    pytest.param(
        _DEP4,
        "fp8",
        dict(lamport="lamport_step", router_front=True),
        id="dep4_fp8_kv_lamport_step_router_front",
        marks=pytest.mark.skipif(
            get_sm_version() != 103, reason="the Lamport MoE round trip is certified on SM103"
        ),
    ),
    pytest.param(
        _DEP4,
        "fp8",
        dict(out_proj_bf16="all"),
        id="dep4_fp8_kv_out_proj_bf16",
        marks=pytest.mark.skipif(
            get_sm_version() != 103,
            reason="the bf16 mid-rows output projections are measured on SM103",
        ),
    ),
    pytest.param(
        _DEP4,
        "fp8",
        dict(lamport="lamport_step", dp_opt_in=True),
        id="dep4_fp8_kv_dp_opt_in",
        marks=pytest.mark.skipif(
            get_sm_version() != 103,
            reason="the opt-in attention-DP decode forms are measured on SM103",
        ),
    ),
    pytest.param(
        _DEP4,
        "fp8",
        dict(lamport="lamport_step", out_proj_bf16="all", index_key_fp8=True, dp_fuse=True),
        id="dep4_fp8_kv_dp_fuse",
        marks=pytest.mark.skipif(
            get_sm_version() != 103,
            reason="the attention-DP decode fusions are measured on SM103",
        ),
    ),
    pytest.param(
        _DEP4,
        "fp8",
        dict(dp_rows=True),
        id="dep4_fp8_kv_dp_rows",
        marks=pytest.mark.skipif(
            get_sm_version() not in (103, 107),
            reason="the grouped sparse GQA serves an e4m3 pool on SM103/SM107",
        ),
    ),
    pytest.param(
        _DEP4,
        "fp8",
        _DP_FRONT_STACK,
        id="dep4_fp8_kv_front_stack",
        marks=pytest.mark.skipif(
            get_sm_version() != 103, reason="the Lamport MoE round trip is certified on SM103"
        ),
    ),
    pytest.param(
        _DEP8,
        "fp8",
        _DP8_FRONT_STACK,
        id="dep8_fp8_kv_front_stack",
        marks=[
            skip_not_in_a_world_across_nodes,
            pytest.mark.skip_less_mpi_world_size(8),
            pytest.mark.skipif(
                get_sm_version() != 103, reason="the Lamport MoE round trip runs on SM103"
            ),
        ],
    ),
    pytest.param(
        _DEP4,
        "fp8",
        dict(dp_rows=True, dp_bitmap=True),
        id="dep4_fp8_kv_dp_bitmap",
        marks=pytest.mark.skipif(
            get_sm_version() != 103, reason="the bitmap-union verify kernel serves SM103"
        ),
    ),
    pytest.param(
        _DEP4,
        "fp8",
        dict(index_key_fp8=True),
        id="dep4_fp8_kv_index_key_fp8",
        marks=pytest.mark.skipif(
            get_sm_version() not in (103, 107),
            reason="the e4m3 index-score kernels serve SM103/SM107",
        ),
    ),
    pytest.param(
        _TEP4,
        "fp8",
        dict(flashinfer_ring=True),
        id="tep4_fp8_kv_flashinfer_ring",
        marks=skip_without_flashinfer_ring,
    ),
    pytest.param(_TEP4, "nvfp4", dict(paged_context=False), id="tep4_nvfp4_kv_no_reuse"),
    pytest.param(
        _TEP4,
        "fp8",
        dict(finar="early"),
        id="tep4_fp8_kv_finar",
        marks=pytest.mark.skipif(
            get_sm_version() != 103,
            reason="the fused MoE finalize all-reduce is certified on SM103",
        ),
    ),
    pytest.param(
        _TEP4,
        "fp8",
        dict(finar="early", tep_opt_in=True),
        id="tep4_fp8_kv_opt_in",
        marks=pytest.mark.skipif(
            get_sm_version() != 103,
            reason="the decode front and the fused MoE finalize all-reduce are certified on SM103",
        ),
    ),
]


# tp2 (attention TP2, every expert split by intermediate), dep2 (attention DP, experts EP2) and
# dep8 (attention DP over two nodes of four GPUs), the last once more with the MoE round trip on
# the Lamport transport with host-indexed slots (`TRTLLM_QWEN4_EXP_DP_MOE_COMM=lamport_step`,
# SM103 only; MNNVL peer memory, so both nodes in one rack). Each case: (layout, extra env).
_MTP3_LAYOUTS = [
    pytest.param(
        dict(
            tensor_parallel_size=2,
            moe_tensor_parallel_size=2,
            moe_expert_parallel_size=1,
            enable_attention_dp=False,
        ),
        {},
        id="tp2",
        marks=pytest.mark.skip_less_device(2),
    ),
    pytest.param(
        dict(tensor_parallel_size=2, moe_expert_parallel_size=2, enable_attention_dp=True),
        {},
        id="dep2",
        marks=pytest.mark.skip_less_device(2),
    ),
    pytest.param(
        _DEP8,
        {},
        id="dep8",
        marks=[skip_not_in_a_world_across_nodes, pytest.mark.skip_less_mpi_world_size(8)],
    ),
    pytest.param(
        _DEP8,
        {"TRTLLM_QWEN4_EXP_DP_MOE_COMM": "lamport_step"},
        id="dep8_lamport_step",
        marks=[
            skip_not_in_a_world_across_nodes,
            pytest.mark.skip_less_mpi_world_size(8),
            pytest.mark.skipif(
                get_sm_version() != 103, reason="the Lamport MoE round trip runs on SM103"
            ),
        ],
    ),
]


class TestModelingV2Qwen38FlashNextNvfp4Sm10xDefault(LlmapiAccuracyTestHarness):
    """qwen3.8-flash-next-nvfp4 / sm_10x / default: every layout routing admits."""

    # References are keyed by model name plus the quantization the engine
    # resolves for this checkpoint (MIXED_PRECISION), and the MTP row by the
    # speculative mode as well.
    MODEL_NAME = "Qwen/Qwen3.8-Flash-Next"
    MODEL_PATH = f"{llm_models_root()}/Qwen3.8-Flash-Next-NVFP4"

    # The gsm8k anchors were measured under this protocol. `enable_thinking:
    # false` is required: with thinking on, the answer does not finish inside
    # GSM8K_MAX_OUTPUT_LEN.
    EXTRA_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        chat_template_kwargs=dict(enable_thinking=False),
    )

    # The anchor's `max_tokens`; the class default (256) truncates this checkpoint's answers.
    GSM8K_MAX_OUTPUT_LEN = 512

    # The checkpoint's bf16 K/V, a bf16 recurrent state (the one the target serves), no
    # block reuse.
    KV_CACHE = KvCacheConfig(
        free_gpu_memory_fraction=0.6,
        enable_block_reuse=False,
        mamba_ssm_cache_dtype="bfloat16",
    )

    # The routed experts run on trtllm-gen, the MoE backend the target implements at every
    # layout (CuteDSL is opt-in at tp1). It is also what the draft layer's FP8 block-scale
    # experts need: the default CUTLASS MoE does not support them on sm_103.
    MOE = MoeConfig(backend="TRTLLM")

    ENGINE = dict(
        max_seq_len=9216,
        max_batch_size=128,
        max_num_tokens=8192,
        enable_chunked_prefill=False,
        kv_cache_config=KV_CACHE,
        cuda_graph_config=CudaGraphConfig(enable_padding=True, max_batch_size=128),
        moe_config=MOE,
    )

    # One-model MTP-Eagle with the checkpoint's single MTP module replayed three times, on
    # the engine the MTP configuration is served with (a 16384-token sequence bound).
    MTP3 = MTPDecodingConfig(max_draft_len=3)
    ENGINE_MTP = dict(ENGINE, max_seq_len=16384)

    # The breakable prefill CUDA graph, up to max_num_tokens.
    BREAKABLE_PREFILL = dict(
        prefill_cuda_graph_backend="breakable",
        prefill_capture_num_tokens=[512, 1024, 2048, 4096, 8192],
    )

    # The pass keys' acceptance-length floor in references/acceptance_length.yaml.
    ACCEPTANCE_KEY_LONG_CONTEXT = "ModelingV2Qwen38FlashNextNvfp4Sm10xDefault::mtp3_long_context"
    # The four-GPU gsm8k cases' floors there: tep4 over bf16 KV, and per quantized KV dtype
    # (`mtp3_{kv_dtype}_kv`), each 95% of its GB300 reading.
    ACCEPTANCE_KEY_MTP3 = "ModelingV2Qwen38FlashNextNvfp4Sm10xDefault::mtp3"

    # ---- one rank (tp1) ----------------------------------------------------------------
    # At tp1 `mamba_ssm_cache_dtype` is float32 because the checkpoint declares
    # `mamba_ssm_dtype: float32` (the engine default is bfloat16); the NVFP4- and fp8-KV cases
    # set it to bfloat16, what `auto` resolves to for this checkpoint. `dtype` is left at the
    # checkpoint's bf16 KV, which is what the anchors were measured at; only the fp8 and NVFP4
    # KV cases set it.
    TP1_KV_CACHE = KvCacheConfig(
        free_gpu_memory_fraction=0.6,
        enable_block_reuse=True,
        mamba_ssm_cache_dtype="float32",
    )
    TP1_KV_CACHE_FP8_BF16_STATE = KvCacheConfig(
        dtype="fp8",
        free_gpu_memory_fraction=0.6,
        enable_block_reuse=True,
        mamba_ssm_cache_dtype="bfloat16",
    )
    # Block reuse is on, which (with chunked prefill and the MTP drafts) is what lets the
    # attention op read an NVFP4 pool: its kernels exist for the paged-context path only.
    TP1_KV_CACHE_NVFP4_BF16_STATE = KvCacheConfig(
        dtype="nvfp4",
        free_gpu_memory_fraction=0.6,
        enable_block_reuse=True,
        mamba_ssm_cache_dtype="bfloat16",
    )
    # Block reuse is off for the vision path, which requires it.
    TP1_KV_CACHE_MULTIMODAL = KvCacheConfig(
        free_gpu_memory_fraction=0.6,
        enable_block_reuse=False,
        mamba_ssm_cache_dtype="float32",
    )

    # One rank: chunked prefill over an 8192-token sequence bound, 32 requests.
    TP1_ENGINE = dict(
        max_seq_len=8192,
        max_batch_size=32,
        enable_chunked_prefill=True,
        kv_cache_config=TP1_KV_CACHE,
        cuda_graph_config=CudaGraphConfig(),
        moe_config=MOE,
    )

    # The same engine with block reuse off: no snapshots, so no in-forward split.
    TP1_ENGINE_NO_REUSE = dict(
        TP1_ENGINE,
        kv_cache_config=KvCacheConfig(
            free_gpu_memory_fraction=0.6,
            enable_block_reuse=False,
            mamba_ssm_cache_dtype="float32",
        ),
    )

    # These buckets cover the prompts of `test_tp1_breakable_prefill_matches_eager`.
    TP1_BREAKABLE_PREFILL = dict(
        prefill_cuda_graph_backend="breakable",
        prefill_capture_num_tokens=[128, 256, 512, 1024, 2048, 3072],
    )

    # One draft, and the longest the target runs.
    MTP1 = MTPDecodingConfig(max_draft_len=1)
    MTP7 = MTPDecodingConfig(max_draft_len=7)

    # The tp1 cases' acceptance-length anchors in references/acceptance_length.yaml.
    TP1_ACCEPTANCE_KEY = "ModelingV2Qwen38FlashNextNvfp4Sm10xDefault::tp1_mtp1"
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
    TP1_ACCEPTANCE_KEY_MTP7_LONG_CONTEXT = (
        "ModelingV2Qwen38FlashNextNvfp4Sm10xDefault::tp1_mtp7_nvfp4_kv_bf16_state_long_context"
    )

    def _gsm8k(self, mocker, llm, label: str, key: str) -> None:
        """gsm8k against the engine's reference row, then its acceptance length.

        The acceptance length is held to the floor under `key` in
        references/acceptance_length.yaml. Rejection sampling holds the emitted distribution to the target model's, so
        a miscomputed draft layer leaves the score in place and only slows generation; the
        acceptance length is what sees it. It comes from the engine's iteration statistics,
        so the engine needs ``enable_iter_perf_stats``.
        """
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", self.GSM8K_MAX_OUTPUT_LEN)
        GSM8K(self.MODEL_NAME).evaluate(llm, extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
        acceptance_length = compute_acceptance_length(llm)
        print(f"[AL] {label} acceptance_length = {acceptance_length:.3f}")
        assert_acceptance_length(key, acceptance_length)

    def _passkeys(self, llm, lengths, draft_len, key, label) -> None:
        """Pass keys over prompts of `lengths` tokens, the acceptance length held to `key`."""
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        prompts = _passkey_prompts(tokenizer, lengths)
        assert_acceptance_length(key, self._passkey_acceptance(llm, prompts, label, draft_len))

    def _video_checks(self, llm):
        """Synthetic videos through ``llm``.

        Three videos of a moving square (frames built in memory, since the container has no video
        decoder) must each be answered with the right colour and direction. A request mixing an
        image and a video, in either order, must reach the forward: its ``mm_item_order``
        manifest has to survive the input processor, the request and the admission check, which
        refuses a mixed request without a usable one. A frame past the vision tower's patch
        bound (a 3072x3072 image is 192x192 = 36864 patches) must fail as that request's own
        error, and the request after it must still complete; ``max_seq_len`` is raised so that
        image reaches the admission check rather than the sequence length check. The order of
        the splice itself is pinned by the target's ``test_vision``.
        """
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

        # Each label carries its own item's colour.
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

    def _long_context_passkey(
        self, monkeypatch, speculative_config, engine, index_share, lengths, key, label, mocker=None
    ):
        """`_passkeys` with the executor in this process, checking the op calls too.

        With ``mocker``, gsm8k runs first on the same engine. The draft layer's IndexShare
        reuse op must run exactly when IndexShare is on, and no prefill graph may replay.
        """
        monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        reuse_calls = []
        reuse = target_modeling.qsa_mtp_reuse_topk

        def counting_reuse(*args, **kwargs):
            reuse_calls.append(1)
            return reuse(*args, **kwargs)

        monkeypatch.setattr(target_modeling, "qsa_mtp_reuse_topk", counting_reuse)
        replays = _count_prefill_graph_replays(monkeypatch)
        kv_cache_config: KvCacheConfig = engine["kv_cache_config"]
        engine = dict(
            engine,
            sparse_attention_config=QSASparseAttentionConfig(
                index_share_for_mtp_iteration=index_share
            ),
        )
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                speculative_config=speculative_config,
                **engine,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            core = _target_core(llm)
            assert core.mtp_index_share == index_share
            if kv_cache_config.dtype == "nvfp4":
                assert core.quant_mode == target_modeling.QM_NVFP4_KV_CACHE, (
                    "the engine did not keep the NVFP4 KV pool the case asks for"
                )
            # Not held past the engine: `LLM.__exit__` frees the core, and with it the PLE host
            # table's broker threads, only if nothing else references it.
            del core
            if mocker is not None:
                mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", self.GSM8K_MAX_OUTPUT_LEN)
                GSM8K(self.MODEL_NAME).evaluate(
                    llm, extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS
                )
            self._passkeys(llm, lengths, speculative_config.max_draft_len, key, label)
        assert not replays, replays
        if index_share:
            assert reuse_calls, "IndexShare is on and the reuse op never ran"
        else:
            assert not reuse_calls, "IndexShare is off and the reuse op ran"

    def _passkey_acceptance(self, llm, prompts, label, draft_len: int = 3) -> float:
        """Pass-key retrieval on ``llm`` and the requests' mean acceptance length.

        Every key must be stated back, and two identical requests far apart in one batch
        (different slots) must give the same tokens, which fails if a request's selection
        leaks into another slot.
        """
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

    @skip_unserved_gpu
    @pytest.mark.skip_less_device(4)
    def test_mtp3_gsm8k_and_long_context(self, mocker):
        """tep4 with three drafts and IndexShare: gsm8k, then pass keys over 3k-6k tokens.

        gsm8k reads the MTP row of references/gsm8k.yaml, its acceptance length held to the
        `mtp3` floor in references/acceptance_length.yaml. The pass keys are past the QSA
        indexer's 2048-token budget, so the target's decode steps and its draft layer's take the
        sparse attention path, which gsm8k never leaves, and IndexShare makes the draft loop
        reuse the selection of its first step. A miscomputed draft path keeps the text correct
        and only lowers the acceptance length, which is held to its floor in
        references/acceptance_length.yaml.
        """
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        prompts = _passkey_prompts(tokenizer, _PASSKEY_LENGTHS)
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                speculative_config=self.MTP3,
                enable_iter_perf_stats=True,
                sparse_attention_config=QSASparseAttentionConfig(
                    index_share_for_mtp_iteration=True
                ),
                **self.ENGINE_MTP,
                **_TEP4,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            self._gsm8k(mocker, llm, "tep4 mtp3 gsm8k", self.ACCEPTANCE_KEY_MTP3)
            acceptance_length = self._passkey_acceptance(llm, prompts, "tep4 mtp3 long context")
        assert_acceptance_length(self.ACCEPTANCE_KEY_LONG_CONTEXT, acceptance_length)

    @skip_unserved_gpu
    @pytest.mark.parametrize("parallel, env", _MTP3_LAYOUTS)
    def test_mtp3_gsm8k(self, mocker, request, parallel, env):
        """gsm8k with three drafts over bf16 KV: the tep4 case's engine at tp2, dep2 and dep8."""
        with (
            scoped_env_overrides({**_VALIDATE, **env}) as rank_env,
            LLM(
                self.MODEL_PATH,
                speculative_config=self.MTP3,
                enable_iter_perf_stats=True,
                **self.ENGINE_MTP,
                **parallel,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            label = f"{request.node.callspec.id} mtp3 gsm8k"
            self._gsm8k(mocker, llm, label, self.ACCEPTANCE_KEY_MTP3)

    @skip_unserved_gpu
    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize("parallel, kv_dtype, variant", _QUANTIZED_KV)
    def test_mtp3_gsm8k_quantized_kv(self, mocker, parallel, kv_dtype, variant):
        """gsm8k, then pass keys over 3k-6k tokens, with three drafts over a quantized KV pool.

        Block reuse and chunked prefill are on unless the case turns them off. gsm8k reads the
        MTP row of references/gsm8k.yaml for that KV dtype; the pass keys are past the QSA
        indexer's 2048-token budget, so they take the sparse attention path over the quantized
        pool, which gsm8k never leaves. Both acceptance lengths are held to that dtype's floors
        in references/acceptance_length.yaml.
        """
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
        if variant.get("breakable"):
            engine.update(self.BREAKABLE_PREFILL)
        env = dict(_VALIDATE)
        if variant.get("flashinfer_ring"):
            env["TRTLLM_USE_GDN_FLASHINFER_REPLAY"] = "force"
        if variant.get("lamport"):
            env["TRTLLM_QWEN4_EXP_DP_MOE_COMM"] = variant["lamport"]
        if variant.get("router_front"):
            env["TRTLLM_QWEN4_EXP_DP_ROUTER_FRONT"] = "1"
        if variant.get("finar"):
            env["TRTLLM_QWEN4_EXP_TEP_FINAR"] = variant["finar"]
        if variant.get("out_proj_bf16"):
            env["TRTLLM_QWEN4_EXP_DP_OUT_PROJ_BF16"] = variant["out_proj_bf16"]
        if variant.get("dp_opt_in"):
            for name, value in (
                ("HEAD_SHARD", "1"),
                ("MTP_ATTN_PACK", "1"),
                ("HC_FIRST_X2", "1"),
                ("OUT_PROJ_BF16", "all"),
                ("OUT_PROJ_BF16_ROWSLO", "5"),
                ("DRAFT_O_MID", "1"),
            ):
                env[f"TRTLLM_QWEN4_EXP_DP_{name}"] = value
        if variant.get("dp_fuse"):
            env["TRTLLM_QWEN4_EXP_DP_OUT_PROJ_INJECT"] = "all"
            env["TRTLLM_QWEN4_EXP_DP_SITEB_PLAN32"] = "1"
            env["TRTLLM_QWEN4_EXP_DP_SCORES_EARLY"] = "1"
        if variant.get("dp8_domain"):
            env["TRTLLM_QWEN4_EXP_DP_HEAD_SHARD_GROUP"] = "domain"
            env["TRTLLM_QWEN4_EXP_DP_LOWROWS"] = "2"
        if variant.get("dp_rows"):
            env["TRTLLM_QWEN4_EXP_DP_GQA_MIN_REQUESTS"] = "2"
            env["TRTLLM_QWEN4_EXP_DP_TOPK_CLUSTER_ROWS"] = "256"
            if not variant.get("dp_bitmap"):
                # Keep dep4_fp8_kv_dp_rows distinct from dep4_fp8_kv_dp_bitmap so grouped_cute is covered.
                env["TRTLLM_QWEN4_EXP_DP_GQA_BITMAP"] = "0"
                env["TRTLLM_QWEN4_EXP_DP_DRAFT_GQA_GROUPED1"] = "0"
        if variant.get("dp_bitmap"):
            env["TRTLLM_QWEN4_EXP_DP_GQA_BITMAP"] = "1"
            env["TRTLLM_QWEN4_EXP_DP_DRAFT_GQA_GROUPED1"] = "1"
        if variant.get("index_key_fp8"):
            env["TRTLLM_QWEN4_EXP_INDEX_KEY_FP8"] = "1"
        if variant.get("topk_cowrite"):
            # the generation cluster top-k's coalesced write (opt-in, the same selection)
            env["TRTLLM_QWEN4_EXP_DP_TOPK_NARROW"] = "1"
        if variant.get("pack"):
            env["TRTLLM_QWEN4_EXP_DP_MOE_PACK_GATHER"] = "1"
            env["TRTLLM_QWEN4_EXP_DP_MOE_PACK_ROUTER"] = "mid"
            # the owner top-k at every packed row count past the lean routing front
            env["TRTLLM_QWEN4_EXP_DP_MOE_OWNK"] = "all"
        if variant.get("draftpack"):
            env["TRTLLM_QWEN4_EXP_DP_DRAFTPACK"] = variant["draftpack"]
        if variant.get("tep_opt_in"):
            for name in (
                "DRAFT_LAYER",
                "MOE_FRONT",
                "PROJ_SPLITK",
                "FINAR_SHARED",
                "INDEX_PREFETCH",
                "GQA_E4M3",
                "TOPK_NARROW",
            ):
                env[f"TRTLLM_QWEN4_EXP_TEP_{name}"] = "1"
        key = f"{self.ACCEPTANCE_KEY_MTP3}_{kv_dtype}_kv"
        with (
            scoped_env_overrides(env) as rank_env,
            LLM(
                self.MODEL_PATH,
                speculative_config=self.MTP3,
                enable_iter_perf_stats=True,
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
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skipif(
        get_sm_version() != 103, reason="the lean GDN verify forms serve dep4 / dep8 on SM103"
    )
    def test_dep4_gdn_lean_replay_matches_stock(self):
        """Greedy tokens with the lean GDN verify forms and without, under decode-graph replay.

        dep4 over an FP8 pool, three drafts unforced, decode graphs [1..16] with padding, the
        overlap scheduler on, and the same 64 word problems through three engines: the lean conv,
        the conv in the input projection and the norm in the replay at their defaults (twice), then
        all three off. The op tests hold the lean conv and its promotion bitwise to the stock pair;
        only an engine runs the promotion on the speculative worker's side, after replayed steps
        with every accepted count. Every request's tokens must be identical across the three.

        Arrival is pinned so the engines run the same steps: `max_batch_size` is the prompt count
        and `batch_wait_timeout_ms` lets rank 0 take every prompt in its first fetch, so each rank
        serves the same 16 requests. The answers' lengths differ, so a rank's request count walks
        from 16 down to 1 across every row range of the three forms.
        """
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        rng = random.Random(17)
        items = ("apples", "books", "coins", "marbles", "stamps", "tickets", "pencils", "cards")
        prompts, params = [], []
        for i in range(64):
            a, b, c, d = (
                rng.randint(3, 40),
                rng.randint(2, 30),
                rng.randint(1, 99),
                rng.randint(2, 9),
            )
            thing = items[i % len(items)]
            question = (
                f"A shop has {a} boxes of {b} {thing} each. It sells {c} {thing} and then "
                f"receives {d} more boxes. How many {thing} does it have now?"
            )
            if i % 3 == 0:
                question += " Explain every step in detail."
            prompts.append(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": f"{question} {_WORD_PROBLEM_SUFFIX}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
            params.append(SamplingParams(max_tokens=40 + (i * 37) % 200, temperature=0))
        engine = dict(
            max_seq_len=4096,
            max_batch_size=len(prompts),
            max_num_tokens=8192,
            enable_chunked_prefill=False,
            kv_cache_config=KvCacheConfig(
                dtype="fp8",
                free_gpu_memory_fraction=0.6,
                enable_block_reuse=False,
                mamba_ssm_cache_dtype="bfloat16",
            ),
            cuda_graph_config=CudaGraphConfig(enable_padding=True, batch_sizes=list(range(1, 17))),
            moe_config=self.MOE,
            disable_overlap_scheduler=False,
            batch_wait_timeout_ms=2000,
        )
        base = dict(_VALIDATE, TRTLLM_QWEN4_EXP_DP_MOE_COMM="lamport_step")
        off = {
            f"TRTLLM_QWEN4_EXP_DP_GDN_{name}": "0"
            for name in ("CONV_LEAN", "INPROJ_CONV_BF16", "REPLAY_NORM_BF16")
        }

        def run(extra):
            with (
                scoped_env_overrides({**base, **extra}) as rank_env,
                LLM(
                    self.MODEL_PATH,
                    speculative_config=self.MTP3,
                    **engine,
                    **_DEP4,
                    modeling_v2="require",
                    env_overrides=rank_env,
                ) as llm,
            ):
                outputs = llm.generate(prompts, params, use_tqdm=False)
            return [list(output.outputs[0].token_ids) for output in outputs]

        def differing(x, y):
            return [i for i, (p, q) in enumerate(zip(x, y)) if p != q]

        lean, again, stock = run({}), run({}), run(off)
        assert not differing(lean, again), "the engine did not repeat itself"
        assert not differing(lean, stock), "the lean GDN forms changed greedy tokens"

    @skip_unserved_gpu
    @pytest.mark.skip_less_device(4)
    def test_mtp3_mmmu(self):
        """MMMU at tep4 with three drafts, against the MTP row of references/mmmu.yaml.

        It runs the vision tower, replicated on every rank, and the mrope path.
        """
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                speculative_config=self.MTP3,
                **self.ENGINE_MTP,
                **_TEP4,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            _mmmu(llm, self.MODEL_NAME)

    @skip_unserved_gpu
    @pytest.mark.timeout(5400)
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(145000)
    @pytest.mark.skip_less_host_memory(204800)
    def test_disaggregated_dep2(self, mocker):
        """dep2 on both engines, one context and one generation server of two GPUs each.

        Attention DP over two ranks, the routed experts in two 256-expert windows; both
        engines run one layout, so each rank's K/V, QSA index, Gated-DeltaNet and PLE pools
        have one layout on both sides of the Python NIXL transceiver.
        """
        # The core configuration on both engines: the checkpoint's bf16 K/V, a bf16
        # recurrent state, no block reuse, no chunked prefill, the trtllm-gen experts.
        common_config = {
            "modeling_v2": "require",
            "tensor_parallel_size": 2,
            "moe_expert_parallel_size": 2,
            "enable_attention_dp": True,
            "max_seq_len": 9216,
            "max_batch_size": 128,
            "max_num_tokens": 8192,
            "enable_chunked_prefill": False,
            "moe_config": {"backend": "TRTLLM"},
            "kv_cache_config": {
                "enable_block_reuse": False,
                "mamba_ssm_cache_dtype": "bfloat16",
                "free_gpu_memory_fraction": 0.6,
            },
            # The V2 hybrid manager's pools travel over the Python transceiver.
            "cache_transceiver_config": {"backend": "NIXL", "transceiver_runtime": "PYTHON"},
        }
        ctx_server_config = {
            **common_config,
            "disable_overlap_scheduler": True,
            "cuda_graph_config": None,
        }
        gen_server_config = {
            **common_config,
            "disable_overlap_scheduler": False,
            "cuda_graph_config": {"enable_padding": True, "max_batch_size": 128},
        }

        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", self.GSM8K_MAX_OUTPUT_LEN)
        with launch_disaggregated_llm(
            _disagg_server_config(),
            ctx_server_config,
            gen_server_config,
            self.MODEL_PATH,
            max_workers=128,
            extra_env=_DISAGG_WORKER_ENV,
            # What every rank of both engines prints once it has bound the manager's pools.
            assert_worker_log_contains="modeling_v2 qwen4_exp default target: rank",
        ) as llm:
            # The served quantization the reference is keyed by; the launcher reads NVFP4
            # off the checkpoint's name.
            llm.args.quant_config.quant_algo = QuantAlgo.MIXED_PRECISION
            run_accuracy_test(
                llm,
                self.MODEL_NAME,
                ["GSM8K"],
                extra_evaluator_kwargs={GSM8K: self.EXTRA_EVALUATOR_KWARGS},
                timeout=3000,
            )

    @skip_unserved_gpu
    def test_tp1_gsm8k(self, mocker):
        """The text model without speculation, against the gsm8k anchor."""
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", self.GSM8K_MAX_OUTPUT_LEN)

        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                **self.TP1_ENGINE,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm, extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_unserved_gpu
    def test_tp1_mtp1_gsm8k_mmmu_and_video(self, mocker):
        """gsm8k with its acceptance-length floor, MMMU and synthetic videos on one MTP engine.

        - gsm8k against the MTP row of references/gsm8k.yaml. A miscomputed draft layer only
          makes generation slower (every draft rejected, the text still correct), so the
          acceptance length of the same run is the only detector; its floor is a collapse
          tripwire.
        - MMMU against the MTP row of references/mmmu.yaml: the vision tower and the mrope path.
        - Videos (`_video_checks`): the only case that sends a video.

        Block reuse is off, as the vision path requires; it does not change the text numerics.
        ``max_seq_len`` is raised for the video checks' oversized image.
        """
        engine = dict(
            self.TP1_ENGINE, kv_cache_config=self.TP1_KV_CACHE_MULTIMODAL, max_seq_len=16384
        )
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                speculative_config=self.MTP1,
                enable_iter_perf_stats=True,
                **engine,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            self._gsm8k(mocker, llm, "tp1 mtp1", self.TP1_ACCEPTANCE_KEY)
            _mmmu(llm, self.MODEL_NAME)
            self._video_checks(llm)

    @skip_unserved_gpu
    def test_tp1_mtp3_gsm8k_mmmu_video_long_context(self, mocker):
        """One GPU at tp1: MTP3, IndexShare, chunked prefill, fp32 state; GSM8K + MMMU + video + pass keys."""
        engine = dict(
            self.TP1_ENGINE,
            kv_cache_config=self.TP1_KV_CACHE_MULTIMODAL,
            max_seq_len=16384,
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
        """gsm8k and 3k-6k-token pass keys with three drafts over the opt-in choices.

        One engine runs gsm8k with an acceptance-length floor, then the pass keys. The trunk's
        routed experts run on CuteDSL next to the draft layer's FP8 block-scale experts; the
        KV cache is FP8 (unit scales) and the recurrent state bf16 (what ``auto``
        resolves to for this checkpoint), rounded at every decode token, prefill call and
        cached-replay commit. gsm8k reads the FP8-KV MTP row of references/gsm8k.yaml; its
        prompts stay on the dense attention path. The pass keys run the FP8 sparse store and
        GQA kernels of the target and of the draft layer (IndexShare off, so the draft layer
        selects on every step). Three drafts give the verify step four rows per request.
        Acceptance length detects a trunk hidden state or a drifted state the draft layer
        cannot use, which accuracy does not.
        """
        engine = dict(
            self.TP1_ENGINE,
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
    def test_tp1_mtp3_gsm8k_and_long_context(self, mocker, monkeypatch):
        """gsm8k, then 3k-6k-token pass keys, with three drafts and IndexShare on one engine.

        The KV cache is bf16, the recurrent state fp32, with block reuse and chunked prefill.
        gsm8k reads the MTP row of references/gsm8k.yaml; its prompts stay on the dense
        attention path (they are under the indexer's 2048-token budget). The pass keys are
        past it, so they run the target's QSA selection and the draft layer's end to end; a
        pass key stated back correctly needs the right blocks selected at every depth.
        IndexShare makes the draft loop reuse the selection of its first step: the pass keys'
        acceptance length must not fall below the floor taken from the same prompts with the
        draft layer selecting on every step, and the reuse op must have run.
        """
        self._long_context_passkey(
            monkeypatch,
            self.MTP3,
            self.TP1_ENGINE,
            True,
            _PASSKEY_LENGTHS,
            self.TP1_ACCEPTANCE_KEY_LONG_CONTEXT,
            "tp1 mtp3 long context",
            mocker=mocker,
        )

    @skip_unserved_gpu
    def test_tp1_breakable_prefill_matches_eager(self, monkeypatch):
        """Greedy continuations of the same prompts, with the breakable prefill graph and without.

        MTP with three drafts, a 3072-token chunk budget, and prompts of a natural document
        cut at the edges of the buckets 128 and 1024 (one token under, at, one over), at the
        top bucket 3072 and one past it, and a 5000-token prompt prefilled in two chunks. A
        batch of word problems and a 5000-token prompt then prefills while the earlier ones
        decode, so replayed steps carry generation rows beside the context rows.

        A prompt that fills its bucket runs the same kernels on the same shapes as the eager
        step, so its tokens must be identical. A padded prompt changes the row count every
        GEMM sees, which moves the logits by what a different batch size does (about 0.2 nats
        at most here); it must still agree on its first four tokens. The same engine given
        the same prompts twice must repeat itself exactly. Replays are counted, since a
        replay that never happens passes everything above.
        """
        monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        replays = _count_prefill_graph_replays(monkeypatch)
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        processor = AutoProcessor.from_pretrained(
            self.MODEL_PATH, use_fast=True, trust_remote_code=True
        )
        # This image and question fill the 128-token bucket, so eager and replay use identical shapes.
        image = _media_request(
            tokenizer,
            processor,
            "Look carefully. What color is the square? Answer in one word.",
            [("image", _synthetic_image(_RED, size=320))],
        )
        document = tokenizer.encode(_passkey_prompts(tokenizer, (6000,))[0][0])
        lengths = (127, 128, 129, 1023, 1024, 1025, 3072, 3073, 5000)
        filled = (128, 1024, 3072)
        # Word problems, answered in full, and one prompt of five thousand tokens prefilled in
        # chunks while they decode. A word problem's first token can be a near tie between two
        # openings, so its answer is checked, not its tokens.
        problems = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": f"{question} {_WORD_PROBLEM_SUFFIX}"}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for question, _ in _WORD_PROBLEMS
        ]
        greedy = SamplingParams(max_tokens=24, temperature=0)
        answering = SamplingParams(max_tokens=384, temperature=0)

        def run(engine):
            with (
                scoped_env_overrides(_VALIDATE) as rank_env,
                LLM(
                    self.MODEL_PATH,
                    speculative_config=self.MTP3,
                    **engine,
                    modeling_v2="require",
                    env_overrides=rank_env,
                ) as llm,
            ):
                replays.clear()
                single = [
                    llm.generate({"prompt_token_ids": document[:n]}, greedy, use_tqdm=False)
                    .outputs[0]
                    .token_ids
                    for n in lengths
                ]
                again = [
                    llm.generate({"prompt_token_ids": document[:n]}, greedy, use_tqdm=False)
                    .outputs[0]
                    .token_ids
                    for n in lengths
                ]
                before_image = replays.get(128, 0)
                image_tokens = (
                    llm.generate(image, SamplingParams(max_tokens=4, temperature=0), use_tqdm=False)
                    .outputs[0]
                    .token_ids
                )
                if engine.get("prefill_cuda_graph_backend") == "breakable":
                    assert before_image > 0, "text prefill did not replay"
                    assert replays.get(128, 0) > before_image, "image prefill did not replay"
                # The word problems are decoding when the long prompt arrives: their short
                # prefills are done well inside the pause, and a step-by-step answer is
                # still being written after it.
                futures = [llm.generate_async(prompt, answering) for prompt in problems]
                time.sleep(0.2)
                assert not all(future.finished for future in futures), (
                    "every word problem finished before the long prompt arrived"
                )
                long_future = llm.generate_async({"prompt_token_ids": document[:5000]}, greedy)
                answers = [future.result().outputs[0].text for future in futures]
                long_tokens = long_future.result().outputs[0].token_ids
            return single, again, answers, long_tokens, image_tokens

        single, again, answers, long_tokens, image_tokens = run(
            dict(dict(self.TP1_ENGINE, **self.TP1_BREAKABLE_PREFILL), max_num_tokens=3072)
        )
        assert {128, 256, 1024, 2048, 3072} <= set(replays), replays
        assert single == again, "the same engine repeated itself with a different answer"

        replays.clear()
        eager_single, _, eager_answers, eager_long_tokens, eager_image_tokens = run(
            dict(self.TP1_ENGINE, max_num_tokens=3072)
        )
        assert not replays, replays
        assert image_tokens and image_tokens == eager_image_tokens

        for n, got, want in zip(lengths, single, eager_single):
            head = len(want) if n in filled else 4
            assert got[:head] == want[:head], (n, got, want)
        for texts in (answers, eager_answers):
            wrong = [
                (question, answer, text[-120:])
                for (question, answer), text in zip(_WORD_PROBLEMS, texts)
                if f"answer is {answer}" not in text.replace("**", "")
            ]
            assert not wrong, f"wrong or missing answers: {wrong}"
        assert long_tokens[:4] == eager_long_tokens[:4], (long_tokens, eager_long_tokens)

    @skip_unserved_gpu
    def test_tp1_mtp7_long_context_passkey(self, monkeypatch):
        """Pass key retrieval over 3k-12k-token prompts with seven drafts and IndexShare.

        The KV cache is NVFP4 and the recurrent state bf16. Seven drafts run the sparse path
        with eight rows per request in the verify step, the cached replay kernel's ceiling
        (``T = 8``), and draft decode steps that reuse the first step's selection up to six
        positions past it, where the groups completed since the capture displace two of its
        ids. The NVFP4 pool runs the target's and the draft layer's NVFP4 sparse store and GQA
        kernels, and the context rows' dequantized scratch. The bf16 state is rounded at every
        cached-replay checkpoint commit and once per prefill chunk, so the rounding adds up
        with the length of the prompt and of the answer; pass keys stated back over 3k-12k
        tokens bound that drift. 12k tokens past the 8k default needs ``max_seq_len`` 16384.
        """
        engine = dict(
            self.TP1_ENGINE, max_seq_len=16384, kv_cache_config=self.TP1_KV_CACHE_NVFP4_BF16_STATE
        )
        self._long_context_passkey(
            monkeypatch,
            self.MTP7,
            engine,
            True,
            _PASSKEY_LENGTHS_LONG,
            self.TP1_ACCEPTANCE_KEY_MTP7_LONG_CONTEXT,
            "tp1 mtp7 nvfp4 kv bf16 state long context",
        )

    @skip_unserved_gpu
    def test_tp1_inforward_snapshot_turn2_restore(self, monkeypatch):
        """A second turn restored from an in-forward Mamba snapshot answers as a cold prefill.

        Turn one prefills a 3000-token pass key document in one chunk that reaches the prompt
        end L, with a recurrent-state snapshot two tokens before it: the GDN and PLE layers split
        their state at P = L - 2 inside that forward (`PrefillTarget._gdn_inforward`,
        `_ple_block`), and the manager commits the state at P and restores the one at L after
        it. Turn two is turn one's tokens, its answer and a new question: its prefix comes from
        that snapshot (`cached_tokens`), so a state left wrong at P or at L shows in its answer.
        It must name the pass key and agree on its first four tokens with the same prompt
        prefilled cold on an engine without block reuse (another chunking moves the logits as a
        different batch shape does). The split must have run on the first engine only.
        """
        monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        splits = []
        split = target_modeling.flashinfer_chunk_gdn_inforward_split

        def counting_split(*args, **kwargs):
            splits.append(1)
            return split(*args, **kwargs)

        monkeypatch.setattr(target_modeling, "flashinfer_chunk_gdn_inforward_split", counting_split)
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        prompt, key = _passkey_prompts(tokenizer, (3000,))[0]
        turn1 = tokenizer.encode(prompt)
        greedy = SamplingParams(max_tokens=48, temperature=0)
        end_of_turn = tokenizer.convert_tokens_to_ids("<|im_end|>")
        follow_up = tokenizer.encode(
            "<|im_end|>\n<|im_start|>user\nRepeat the secret pass key once more, digits only."
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        snapshot = KvCacheConfig(
            free_gpu_memory_fraction=0.6,
            enable_block_reuse=True,
            mamba_ssm_cache_dtype="float32",
            mamba_state_config=MambaStateConfig(
                periodic_snapshot_interval=0, additional_snapshot_offsets_from_end=[2]
            ),
        )
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                **dict(self.TP1_ENGINE, kv_cache_config=snapshot),
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            # The executor's warmup runs a split of its own (`_warm_inforward_split`): count
            # turn one's only.
            splits.clear()
            first = llm.generate({"prompt_token_ids": turn1}, greedy, use_tqdm=False)
            assert splits, "turn one took no in-forward snapshot split"
            answer = list(first.outputs[0].token_ids)
            if answer and answer[-1] == end_of_turn:
                answer.pop()
            turn2 = turn1 + answer + follow_up
            second = llm.generate({"prompt_token_ids": turn2}, greedy, use_tqdm=False)
        assert 0 < second.cached_tokens <= len(turn1) - 2, (second.cached_tokens, len(turn1))

        splits.clear()
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                **self.TP1_ENGINE_NO_REUSE,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            cold = llm.generate({"prompt_token_ids": turn2}, greedy, use_tqdm=False)
        assert not splits, "an engine without block reuse took an in-forward snapshot split"

        assert key in first.outputs[0].text, first.outputs[0].text
        assert key in second.outputs[0].text, second.outputs[0].text
        assert key in cold.outputs[0].text, cold.outputs[0].text
        restored, fresh = second.outputs[0].token_ids, cold.outputs[0].token_ids
        assert restored[:4] == fresh[:4], (restored, fresh)

    @skip_unserved_gpu
    @pytest.mark.parametrize("offsets", [[0, 128], [128]], ids=["end_and_128", "128"])
    def test_tp1_long_snapshot_tail_keeps_two_iterations(self, monkeypatch, offsets):
        """A snapshot tail past the in-forward split's keeps the two-iteration path.

        The split runs a tail of at most `inforward_snapshot_max_tail` tokens (FlashInfer's
        in-place path); a longer one no longer fails the bind. With `[0, 128]` the final
        snapshot is at the prompt end, and with `[128]` the tail is twice the split's: neither
        prompt is split in its forward. Turn one's prefill takes two context steps, one that
        ends at the snapshot L - 128 and one over the 128-token tail. A second turn restores
        its prefix from the last snapshot the first committed (L with `[0, 128]`, L - 128 with
        `[128]`) and names the pass key.
        """
        monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        splits = []
        split = target_modeling.flashinfer_chunk_gdn_inforward_split

        def counting_split(*args, **kwargs):
            splits.append(1)
            return split(*args, **kwargs)

        monkeypatch.setattr(target_modeling, "flashinfer_chunk_gdn_inforward_split", counting_split)
        # Each context step of every request, as (prompt length, first position, end).
        steps = []
        move = LlmRequest.move_to_next_context_chunk

        def recording_move(request):
            begin = request.context_current_position
            steps.append((request.prompt_len, begin, begin + request.context_chunk_size))
            return move(request)

        monkeypatch.setattr(LlmRequest, "move_to_next_context_chunk", recording_move)
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        prompt, key = _passkey_prompts(tokenizer, (3000,))[0]
        turn1 = tokenizer.encode(prompt)
        greedy = SamplingParams(max_tokens=48, temperature=0)
        end_of_turn = tokenizer.convert_tokens_to_ids("<|im_end|>")
        follow_up = tokenizer.encode(
            "<|im_end|>\n<|im_start|>user\nRepeat the secret pass key once more, digits only."
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        snapshot = KvCacheConfig(
            free_gpu_memory_fraction=0.6,
            enable_block_reuse=True,
            mamba_ssm_cache_dtype="float32",
            mamba_state_config=MambaStateConfig(
                periodic_snapshot_interval=0, additional_snapshot_offsets_from_end=offsets
            ),
        )
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                **dict(self.TP1_ENGINE, kv_cache_config=snapshot),
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            # The executor's warmup runs requests of its own: record turn one's steps only.
            splits.clear()
            steps.clear()
            first = llm.generate({"prompt_token_ids": turn1}, greedy, use_tqdm=False)
            assert not splits, "a tail past the split's took the in-forward split"
            n = len(turn1)
            turn1_steps = [(begin, end) for length, begin, end in steps if length == n]
            assert turn1_steps == [(0, n - 128), (n - 128, n)], (turn1_steps, n)
            answer = list(first.outputs[0].token_ids)
            if answer and answer[-1] == end_of_turn:
                answer.pop()
            second = llm.generate(
                {"prompt_token_ids": turn1 + answer + follow_up}, greedy, use_tqdm=False
            )
        # The last snapshot turn one committed: the prompt end with `[0, 128]`, else L - 128.
        restored = n if 0 in offsets else n - 128
        assert second.cached_tokens == restored, (second.cached_tokens, restored, n)
        assert key in first.outputs[0].text, first.outputs[0].text
        assert key in second.outputs[0].text, second.outputs[0].text

    # The target's AgentX deployment environment at tp1 on both engines: PDL, eight K/V
    # transfer threads and every opt-in projection of the target.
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
        """One context and one generation GPU, the engines of the target's AgentX deployment.

        One rank each, so each runs the target at tp1.

        NVFP4 K/V, a bf16 recurrent state, MTP with two drafts, per-conversation block reuse
        on the context engine and rejection sampling on the generation engine, over the
        Python NIXL transceiver. Acceptance is real.
        """
        common_config = {
            "modeling_v2": "require",
            "max_seq_len": 262144,
            "max_num_tokens": 8192,
            "enable_chunked_prefill": True,
            "disable_mm_encoder": True,
            "moe_config": {"backend": "TRTLLM"},
            # What KV cache manager v2 runs; it overrides any other policy with a warning.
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
        # The context engine's breakable prefill graphs, up to max_num_tokens.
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
                # One recurrent-state snapshot two tokens before each prompt's end.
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
            # What the target prints once it has packed the target head for decode rows.
            assert_worker_log_contains="target head NVFP4",
        ) as llm:
            # The served quantization and draft the reference is keyed by; the launcher
            # reads NVFP4 off the checkpoint's name.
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
