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
"""GSM8K accuracy for Muse Spark Open (NVFP4, TP4/EP4) on its documented serving recipe.

The tests use the engine settings of `examples/configs/curated/musespark-open.yaml` with
two changes that GSM8K does not need: a shorter `max_seq_len`, and no guided decoding
(the recipe sets `guided_decoding_backend: xgrammar`). The eager case also turns off CUDA
graphs and the overlap scheduler. Thresholds live in `references/gsm8k.yaml` under
`MODEL_NAME`.

The DFlash2 case adds the drafter of `examples/musespark_open/spec_dflash.yaml` and checks
its mean acceptance length against `references/acceptance_length.yaml`. The DFlash2 and
breakable-prefill cases also send one image: GSM8K prompts are text only, and only a step
with media hands the language model fused `inputs_embeds` instead of `input_ids`.
"""

import re

import pytest
from PIL import Image

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import (
    CudaGraphConfig,
    DFlashDecodingConfig,
    KvCacheConfig,
    MoeConfig,
    SADecodingConfig,
)
from tensorrt_llm.llmapi.reasoning.musespark import MuseSparkReasoningParser

from ..conftest import llm_models_root, skip_pre_blackwell
from .accuracy_core import GSM8K, LlmapiAccuracyTestHarness, assert_acceptance_length_for_llm


@pytest.mark.timeout(7200)
class TestMuseSparkOpen(LlmapiAccuracyTestHarness):
    MODEL_NAME = "meta-models/Muse-Spark-Open-816B-A42B-NVFP4"
    MODEL_PATH = f"{llm_models_root()}/Muse-Spark-Open-816B-A42B-NVFP4"
    # The deployment guide's drafter, `nvidia/Muse-Spark-Open-816B-A42B-DFlash2`. The model
    # store's `Muse-Spark-Open-816B-A42B-DFlash2` is a different drafter.
    DFLASH2_MODEL_PATH = f"{llm_models_root()}/nvidia-Muse-Spark-Open-816B-A42B-DFlash2"

    @staticmethod
    def _llm_kwargs(cuda_graph: bool) -> dict:
        return dict(
            tensor_parallel_size=4,
            moe_expert_parallel_size=4,
            max_batch_size=256,
            max_num_tokens=8192,
            max_seq_len=8192,
            attn_backend="TRTLLM",
            moe_config=MoeConfig(backend="TRTLLM"),
            allreduce_strategy="NCCL",
            enable_chunked_prefill=True,
            # On SM103 the fused paged-context FMHA kernel for head dimension 64 exists only for an
            # FP8 KV cache, and chunked prefill and block reuse both run through it.
            kv_cache_config=KvCacheConfig(
                dtype="fp8",
                enable_block_reuse=True,
                enable_partial_reuse=True,
                free_gpu_memory_fraction=0.8,
            ),
            cuda_graph_config=CudaGraphConfig(max_batch_size=256, enable_padding=True)
            if cuda_graph
            else None,
            disable_overlap_scheduler=not cuda_graph,
        )

    @staticmethod
    def _assert_image_answer(llm: LLM) -> None:
        """Ask for the color of a red square on a white image; the final answer has to name it."""
        image = Image.new("RGB", (448, 448), (255, 255, 255))
        image.paste((220, 20, 20), (112, 112, 336, 336))
        question = "What color is the square in the middle? Answer with one word."
        prompt = llm.tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
            tokenize=False,
            add_generation_prompt=True,
            # Short reasoning, and a fixed date in place of the template's current one, so the
            # greedy output does not change from day to day.
            reasoning_effort="low",
            current_date="2026-10-26",
        )
        output = llm.generate(
            [{"prompt": prompt, "multi_modal_data": {"image": [image]}}],
            SamplingParams(max_tokens=768, temperature=0.0),
        )[0]
        completion = output.outputs[0]
        assert completion.finish_reason == "stop", f"the reply was cut off: {completion.text!r}"
        # The LLM API runs no reasoning parser, so the text also holds the private reasoning.
        answer = MuseSparkReasoningParser().parse(completion.text).content
        assert re.search(r"\bred\b", answer, re.IGNORECASE), (
            f"the answer does not name the square's color: {completion.text!r}"
        )

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(180000)
    @pytest.mark.parametrize("cuda_graph", [False, True], ids=["eager", "cuda_graph"])
    def test_nvfp4_4gpus(self, cuda_graph: bool):
        with LLM(self.MODEL_PATH, **self._llm_kwargs(cuda_graph)) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(180000)
    @pytest.mark.parametrize("max_draft_len", [2, 4], ids=["sa2", "sa4"])
    def test_nvfp4_4gpus_sa_spec(self, max_draft_len: int):
        """Suffix-automaton speculative decoding keeps the baseline score."""
        llm_kwargs = self._llm_kwargs(cuda_graph=True)
        llm_kwargs["speculative_config"] = SADecodingConfig(
            max_draft_len=max_draft_len, max_matching_ngram_size=-1
        )
        with LLM(self.MODEL_PATH, **llm_kwargs) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(180000)
    def test_nvfp4_4gpus_dflash2(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """DFlash2 speculative decoding: GSM8K, the acceptance length, then an image."""
        # The evaluation also logs the acceptance length and rate over all requests.
        monkeypatch.setenv("TLLM_EVAL_SPEC_STATS", "1")
        llm_kwargs = self._llm_kwargs(cuda_graph=True)
        llm_kwargs.update(
            speculative_config=DFlashDecodingConfig(
                max_draft_len=7,
                speculative_model=self.DFLASH2_MODEL_PATH,
                attention_backend="TRTLLM",
            ),
            enable_iter_perf_stats=True,
            max_stats_len=-1,
        )
        with LLM(self.MODEL_PATH, **llm_kwargs) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)
            assert_acceptance_length_for_llm("TestMuseSparkOpen::test_nvfp4_4gpus_dflash2", llm)
            self._assert_image_answer(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(180000)
    def test_nvfp4_4gpus_breakable_prefill(self) -> None:
        """Prefill steps replay breakable CUDA graphs: GSM8K, then an image."""
        llm_kwargs = self._llm_kwargs(cuda_graph=True)
        llm_kwargs.update(
            prefill_cuda_graph_backend="breakable",
            prefill_capture_num_tokens=[64, 128, 256, 512, 1024, 2048, 4096, 8192],
        )
        with LLM(self.MODEL_PATH, **llm_kwargs) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)
            self._assert_image_answer(llm)
