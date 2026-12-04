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
"""Accuracy tests of the qwen4_exp ModelCore qwen4_35b_a3b_fp8__sm_103__default.

``TestModelingV2Qwen435bA3bFp8Sm103Default``: Qwen4-35B-A3B FP8 (block-scaled routed experts)
on sm_103 GPUs. Each test is one deployment, mostly a curated configuration's engine, and runs
every check that deployment carries on it (``.._qwen4_35b_a3b``).
"""

import re
from pathlib import Path

import pytest

from tensorrt_llm.conversation_params import ConversationParams
from tensorrt_llm.inputs import load_video
from tensorrt_llm.llmapi import MTPDecodingConfig, SamplingParams
from tensorrt_llm.quantization import QuantAlgo

from .....conftest import llm_models_root
from ....accuracy_core import LlmapiAccuracyTestHarness
from ....test_disaggregated_serving import launch_disaggregated_llm, run_accuracy_test
from .._qwen4_35b_a3b import (
    FP8_PATH,
    MODEL_NAME,
    curated_config,
    curated_engine,
    deferred_checks,
    gsm8k,
    launch,
    mmmu,
    passkeys,
    skip_unless_sm_103,
)
from ..qwen3_8_flash_next_fp8__sm_10x__default.test_accuracy import (
    _DISAGG_WORKER_ENV,
    _disagg_server_config,
)
from ..qwen3_8_flash_next_nvfp4__sm_10x__default.test_accuracy import (
    _PASSKEY_MAX_TOKENS,
    _media_request,
    _passkey_prompts,
)

# What every rank of both disaggregated engines prints once it has bound its pools.
_RANK_LOG = "modeling_v2 qwen4_exp qwen4_35b_a3b_fp8__sm_103__default: rank"


# The Sora "Tokyo walk" clip the repository's video tests use: a woman walking down a neon-lit
# Tokyo street at night. Four frames (two temporal patches) keep the request at about 4k tokens.
_VIDEO = "multimodals/test_data/OAI-sora-tokyo-walk.mp4"
_VIDEO_FRAMES = 4
_VIDEO_QUESTION = "Describe what you see in the video in one sentence."
# An answer that names the clip's content mentions a person and the street scene. Scene words
# match as prefixes, so "streets", "nighttime" and "sidewalks" count too.
_VIDEO_PERSON = re.compile(r"\b(woman|women|lady|ladies|person|girls?|she)\b")
_VIDEO_SCENE = re.compile(r"\b(street|city|cities|tokyo|neon|night|urban|sidewalk)")


def _assert_video_is_described(llm) -> None:
    """A video request, as the LLM API sends one, answered greedily with thinking off.

    The frames are decoded by the loader `trtllm-serve` uses and passed with their count, so the
    processor keeps them as decoded. The answer must name a person and the street scene.
    """
    path = Path(llm_models_root()) / _VIDEO
    assert path.is_file(), f"the video fixture is missing: {path}"
    request = _media_request(
        llm.tokenizer,
        llm.input_processor.processor,
        _VIDEO_QUESTION,
        [("video", load_video(str(path), num_frames=_VIDEO_FRAMES))],
    )
    request["mm_processor_kwargs"] = {"num_frames": _VIDEO_FRAMES}
    greedy = SamplingParams(max_tokens=96, temperature=0)
    output = llm.generate([request], greedy, use_tqdm=False)[0]
    answer = output.outputs[0].text.lower()
    print(f"[VIDEO] {len(output.prompt_token_ids)} prompt tokens: {answer!r}")
    assert _VIDEO_PERSON.search(answer) and _VIDEO_SCENE.search(answer), (
        f"the answer names no person or no street scene: {answer!r}"
    )


def _assert_resend_reuses_the_conversation(llm) -> None:
    """One pass-key prompt of about 6k tokens sent twice as two turns of one conversation.

    The second turn must reuse the first turn's KV blocks, from the recurrent-state snapshot two
    tokens before the prompt's end, and still state the pass key.
    """
    prompt, key = _passkey_prompts(llm.tokenizer, (6000,))[1]
    params = SamplingParams(max_tokens=_PASSKEY_MAX_TOKENS, temperature=0, return_perf_metrics=True)
    conversation = ConversationParams(conversation_id="qwen4-high-throughput")
    turns = [
        llm.generate([prompt], params, conversation_params=conversation, use_tqdm=False)[0]
        for _ in range(2)
    ]
    texts = [turn.outputs[0].text for turn in turns]
    assert all(key in text[:_PASSKEY_MAX_TOKENS] for text in texts), (key, texts)
    reused = turns[1].outputs[0].request_perf_metrics.kv_cache_metrics.num_reused_blocks
    assert reused > 0, "the second turn reused no KV block of the first"


@skip_unless_sm_103
class TestModelingV2Qwen435bA3bFp8Sm103Default(LlmapiAccuracyTestHarness):
    """qwen4_35b_a3b_fp8 / sm_103 / default: tp1, dep2, tp4 and disaggregated tp1 deployments."""

    MODEL_NAME = MODEL_NAME
    MODEL_PATH = FP8_PATH

    # The acceptance-length floors in references/acceptance_length.yaml, by deployment and
    # workload: GSM8K, the pass keys (`_long_context`) and GSM8K over an NVFP4 KV cache.
    ACCEPTANCE_TP1 = "ModelingV2Qwen435bA3bFp8Sm103Default::tp1_mtp3"
    ACCEPTANCE_TP1_LONG_CONTEXT = "ModelingV2Qwen435bA3bFp8Sm103Default::tp1_mtp3_long_context"
    ACCEPTANCE_TP4 = "ModelingV2Qwen435bA3bFp8Sm103Default::tp4_mtp3"
    ACCEPTANCE_TP4_LONG_CONTEXT = "ModelingV2Qwen435bA3bFp8Sm103Default::tp4_mtp3_long_context"
    ACCEPTANCE_TP1_NVFP4_KV = "ModelingV2Qwen435bA3bFp8Sm103Default::tp1_mtp3_nvfp4_kv"
    ACCEPTANCE_DEP2 = "ModelingV2Qwen435bA3bFp8Sm103Default::dep2_mtp3"

    # Attention DP over two ranks, the routed experts in two 128-expert windows.
    DEP2 = dict(tensor_parallel_size=2, moe_expert_parallel_size=2, enable_attention_dp=True)

    def test_tp1_mtp3_gsm8k_mmmu_long_context(self):
        """The general deployment, qwen4-35b-a3b-fp8.yaml, on one GPU.

        Three MTP drafts, chunked prefill, block reuse with a recurrent-state snapshot every
        256 tokens, bf16 K/V and recurrent state. GSM8K with its acceptance length; MMMU and one
        video request (the vision tower on images and on video frames); then pass keys over
        3k-30k-token prompts on the sparse attention path, prefilled in chunks, with their
        acceptance length.
        """
        engine = curated_engine("qwen4-35b-a3b-fp8.yaml")
        with deferred_checks("fp8 tp1 mtp3") as check, launch(self.MODEL_PATH, engine) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            gsm8k(check, llm, "fp8 tp1 mtp3", self.ACCEPTANCE_TP1)
            mmmu(check, llm, "fp8 tp1 mtp3")
            check("fp8 tp1 mtp3 video", _assert_video_is_described, llm)
            passkeys(check, llm, "fp8 tp1 mtp3", self.ACCEPTANCE_TP1_LONG_CONTEXT)

    @pytest.mark.skip_less_device(4)
    def test_tp4_low_latency_gsm8k_long_context(self):
        """The low-latency deployment, qwen4-35b-a3b-fp8-tp4-low-latency.yaml, on four GPUs.

        Attention and experts split by TP4, up to four requests of three MTP drafts, so a decode
        step has at most 16 rows and the ModelCore builds its block-major decode MoE; chunked
        prefill and block reuse. GSM8K with its acceptance length, then the pass keys with
        theirs, at the TP4 head share of the sparse attention path.
        """
        engine = curated_engine("qwen4-35b-a3b-fp8-tp4-low-latency.yaml")
        with deferred_checks("fp8 tp4 mtp3") as check, launch(self.MODEL_PATH, engine) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            gsm8k(check, llm, "fp8 tp4 mtp3", self.ACCEPTANCE_TP4)
            passkeys(check, llm, "fp8 tp4 mtp3", self.ACCEPTANCE_TP4_LONG_CONTEXT)

    def test_tp1_high_throughput_gsm8k(self):
        """The high-throughput deployment, qwen4-35b-a3b-fp8-high-throughput.yaml, on one GPU.

        An NVFP4 KV cache, per-conversation block reuse with a recurrent-state snapshot two
        tokens before each prompt's end, the breakable prefill CUDA graph, IndexShare over three
        MTP drafts and a host KV tier, here 8 GiB of pinned host memory instead of 128 GiB.
        GSM8K with its acceptance length; then a 6k-token pass-key prompt sent twice in one
        conversation, whose second turn must reuse the first's blocks and still state the key
        (the sparse attention path over the NVFP4 pool, with IndexShare).
        """
        engine = curated_engine(
            "qwen4-35b-a3b-fp8-high-throughput.yaml", kv_cache_config={"host_cache_size": 8 << 30}
        )
        with (
            deferred_checks("fp8 tp1 high throughput") as check,
            launch(self.MODEL_PATH, engine) as llm,
        ):
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            assert llm.args.quant_config.kv_cache_quant_algo == QuantAlgo.NVFP4
            gsm8k(check, llm, "fp8 tp1 nvfp4 kv", self.ACCEPTANCE_TP1_NVFP4_KV)
            check(
                "fp8 tp1 nvfp4 kv conversation reuse", _assert_resend_reuses_the_conversation, llm
            )

    @pytest.mark.skip_less_device(2)
    def test_dep2_gsm8k(self):
        """The general deployment's engine, qwen4-35b-a3b-fp8.yaml, at dep2 on two GPUs.

        Each rank runs attention for its own requests and drafts for them; the MoE round trip
        between the ranks is the default one. GSM8K with its acceptance length.
        """
        engine = curated_engine("qwen4-35b-a3b-fp8.yaml", **self.DEP2)
        with deferred_checks("fp8 dep2 mtp3") as check, launch(self.MODEL_PATH, engine) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            gsm8k(check, llm, "fp8 dep2 mtp3", self.ACCEPTANCE_DEP2)

    @pytest.mark.timeout(5400)
    @pytest.mark.skip_less_device(2)
    def test_disaggregated_tp1(self):
        """qwen4-35b-a3b-fp8-disagg-ctx.yaml and -gen.yaml: one context and one generation GPU.

        MTP with three drafts on the generation engine only; the K/V, QSA index, recurrent and
        PLE state travel over the Python NIXL transceiver. GSM8K against the MTP row.
        """
        ctx_server_config = {
            **curated_config("qwen4-35b-a3b-fp8-disagg-ctx.yaml"),
            "modeling_v2": "require",
        }
        gen_server_config = {
            **curated_config("qwen4-35b-a3b-fp8-disagg-gen.yaml"),
            "modeling_v2": "require",
        }
        with launch_disaggregated_llm(
            _disagg_server_config(),
            ctx_server_config,
            gen_server_config,
            self.MODEL_PATH,
            max_workers=128,
            extra_env=_DISAGG_WORKER_ENV,
            assert_worker_log_contains=_RANK_LOG,
        ) as llm:
            # The quantization and draft the reference is keyed by; the launcher reads neither
            # off the checkpoint.
            llm.args.quant_config.quant_algo = QuantAlgo.FP8_BLOCK_SCALES
            llm.args.speculative_config = MTPDecodingConfig(max_draft_len=3)
            run_accuracy_test(llm, MODEL_NAME, ["GSM8K"], timeout=3000)
