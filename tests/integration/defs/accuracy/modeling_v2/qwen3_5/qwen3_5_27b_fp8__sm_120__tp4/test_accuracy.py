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
"""Whole-model gates for the qwen3_5 modeling_v2 target qwen3_5_27b_fp8__sm_120__tp4.

Qwen3.6-27B-FP8 on sm_120, four ranks (tp4), without speculative decoding and with MTP or DFlash.

Hardware scope: the target is tuned and measured on RTX PRO 4500. CI runs these tests on
RTX PRO 6000, which has the same architecture.

Every test passes ``modeling_v2="require"``: under ``"auto"`` a configuration that missed
the target's routing would fall back to the built-in model, pass, and report the
built-in's numbers as the target's.
"""

import random

import pytest
from transformers import AutoTokenizer

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi import (
    CudaGraphConfig,
    DFlashDecodingConfig,
    KvCacheConfig,
    MTPDecodingConfig,
    SamplingParams,
)

from .....conftest import llm_models_root
from ....accuracy_core import (
    GSM8K,
    LlmapiAccuracyTestHarness,
    assert_acceptance_length,
    compute_acceptance_length,
)
from ..._env import scoped_env_overrides

skip_not_sm120 = pytest.mark.skipif(
    get_sm_version() != 120,
    reason="the qwen3_5 fp8 tp4 target runs on sm_120 only (RTX PRO 4500 is the supported GPU)",
)

# Check the target's step contract on the first forward; the flag has to reach the worker.
_VALIDATE = {MODELING_V2_VALIDATE_ENV: "1"}


# ------------------------------------------------------- long shared prefix ---
# One document of about 32K tokens shared by every request (served from the KV-cache
# block reuse and the recurrent-state snapshot at its end), each request asking for a
# different fact planted at a different depth: the shape of the serving workload this
# target is tuned for, through the cached-prefix restore of both state kinds.
_PREFIX_TOKENS = 32768
_DOCUMENT_TOKENS = 34000
_FACTS = 48
_ANSWER_TOKENS = 24
_ADJECTIVES = ("amber", "brisk", "cobalt", "dusky", "ember", "frosty", "gilded", "hazel")
_NOUNS = ("falcon", "harbor", "lantern", "meadow", "orchid", "quarry", "summit", "willow")
_FILLER = (
    "The archive keeps every ledger in the order it arrived, and the clerks copy each page "
    "twice before the evening bell. "
)


def _shared_prefix_prompts(tokenizer) -> list[tuple[str, str]]:
    """``(prompt, code)`` pairs over one shared document with ``_FACTS`` planted codes."""
    rng = random.Random(20261026)
    facts = []
    for n in range(_FACTS):
        name = f"{_ADJECTIVES[n % len(_ADJECTIVES)]} {_NOUNS[(n // len(_ADJECTIVES)) % len(_NOUNS)]} {n}"
        facts.append((name, str(rng.randrange(10000, 99999))))
    filler_tokens = len(tokenizer.encode(_FILLER, add_special_tokens=False))
    per_gap = (_DOCUMENT_TOKENS // filler_tokens) // (_FACTS + 1)
    parts = []
    for name, code in facts:
        parts.append(_FILLER * per_gap)
        parts.append(f"The registry code of the {name} is {code}. ")
    parts.append(_FILLER * per_gap)
    document = "".join(parts)
    prompts = []
    for name, code in facts:
        messages = [
            {
                "role": "user",
                "content": f"{document}\n\nWhat is the registry code of the {name}? "
                "Answer with the number only.",
            }
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompts.append((prompt, code))
    return prompts


@skip_not_sm120
@pytest.mark.skip_less_device(4)
class TestModelingV2Qwen3527BFp8Sm120Tp4(LlmapiAccuracyTestHarness):
    """qwen3.6-27b-fp8 / sm_120 / tp4, text: no speculation, MTP-3 and DFlash."""

    # References are keyed by model name plus the quantization the engine resolves for this
    # checkpoint (FP8_BLOCK_SCALES, bf16 KV) and the speculative algorithm.
    MODEL_NAME = "Qwen/Qwen3.6-27B"
    MODEL_PATH = f"{llm_models_root()}/Qwen3.6-27B-FP8"
    DFLASH_MODEL_PATH = f"{llm_models_root()}/Qwen3.6-27B-DFlash"

    # The topology the path's tp4 segment declares; routing derives the target from it.
    TP4 = dict(tensor_parallel_size=4, pipeline_parallel_size=1, enable_attention_dp=False)

    # The gsm8k anchor was measured under this protocol; with thinking on, the answer does
    # not finish inside GSM8K.MAX_OUTPUT_LEN.
    EXTRA_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        chat_template_kwargs=dict(enable_thinking=False),
    )

    # The engine settings the target serves; `_engine` adds the KV pool.
    ENGINE = dict(
        max_batch_size=8,
        max_num_tokens=8192,
        max_seq_len=36864,
        enable_chunked_prefill=True,
        enable_tokenization_cache=True,
        cuda_graph_config=CudaGraphConfig(max_batch_size=8),
    )

    MTP3 = MTPDecodingConfig(max_draft_len=3)

    # The acceptance anchors name the target and variant, not a test function. The comment of
    # each entry in acceptance_length.yaml says what its value was measured on.
    MTP3_ACCEPTANCE_KEY = "ModelingV2Qwen3527BFp8Sm120Tp4::mtp3"
    DFLASH7_ACCEPTANCE_KEY = "ModelingV2Qwen3527BFp8Sm120Tp4::dflash7"

    def _engine(self, offsets_from_end: list[int], memory_fraction: float = 0.8) -> dict:
        """The served engine with its KV pool.

        A bf16 KV pool and the fp32 recurrent state, with block reuse and a recurrent-state
        snapshot where the shared prefix ends and, optionally, ``offsets_from_end`` tokens
        before each prompt's end.
        """
        kv = KvCacheConfig(
            mamba_ssm_cache_dtype="float32",
            enable_block_reuse=True,
            free_gpu_memory_fraction=memory_fraction,
            mamba_state_config=dict(
                additional_snapshot_offsets_from_start=[_PREFIX_TOKENS],
                additional_snapshot_offsets_from_end=offsets_from_end,
            ),
        )
        return dict(self.ENGINE, kv_cache_config=kv)

    def _shared_prefix_retrieval(self, llm) -> list[str]:
        """Every planted code is retrieved from one ~32K-token document; the failures."""
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        prompts = _shared_prefix_prompts(tokenizer)
        params = SamplingParams(max_tokens=_ANSWER_TOKENS, temperature=0)
        # Prime the shared prefix, then send every question at once.
        llm.generate([prompts[0][0]], params)
        outputs = llm.generate([prompt for prompt, _ in prompts], params)
        failures = []
        # The questions reuse the cached document: a hybrid model reuses KV blocks only
        # where it can restore the Gated-DeltaNet state, so a reuse or snapshot-restore
        # regression shows as no cached tokens; allow one request of the batch to miss.
        reused = sorted(o.cached_tokens for o in outputs)
        if reused[1] < _PREFIX_TOKENS - 768:
            failures.append(
                f"cached tokens per request {reused[:8]}...; expected the {_PREFIX_TOKENS}-token "
                "shared document reused by every request but at most one"
            )
        missed = [
            (code, output.outputs[0].text)
            for (_, code), output in zip(prompts, outputs)
            if code not in output.outputs[0].text
        ]
        if missed:
            failures.append(f"{len(missed)} of {len(prompts)} codes not retrieved: {missed[:4]}")
        return failures

    def test_gsm8k_and_shared_prefix_retrieval(self, mocker):
        """GSM8K, then shared-prefix retrieval, in one load of the served engine.

        The engine takes a recurrent-state snapshot where the shared prefix ends, which no
        GSM8K prompt reaches. Every failure is reported at the end.
        """
        # The references are flexible-extract scores; the default would average it with strict-match.
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS, {"scores_filter": "exact_match,flexible-extract"})
        failures = []
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                **self._engine([]),
                **self.TP4,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            try:
                GSM8K(self.MODEL_NAME).evaluate(
                    llm, extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS
                )
            except AssertionError as e:
                failures.append(f"GSM8K: {e}")
            failures += self._shared_prefix_retrieval(llm)
        assert not failures, "\n".join(failures)

    def test_mtp3_gsm8k_and_acceptance(self, mocker):
        """GSM8K and acceptance length at three drafts.

        Each step runs the one MTP layer three times, every pass reading the hidden state
        and cache the previous one wrote. A pass that reads stale state is the failure only
        the acceptance length shows: the drafts are rejected, the text stays correct and
        GSM8K stays green, so the acceptance anchor is the gate for it.
        """
        # The references are flexible-extract scores; the default would average it with strict-match.
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS, {"scores_filter": "exact_match,flexible-extract"})
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                speculative_config=self.MTP3,
                enable_iter_perf_stats=True,
                **self._engine([], memory_fraction=0.6),
                **self.TP4,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            GSM8K(self.MODEL_NAME).evaluate(llm, extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            acceptance_length = compute_acceptance_length(llm)
        print(f"[AL] mtp3 acceptance_length = {acceptance_length:.3f}")
        assert_acceptance_length(self.MTP3_ACCEPTANCE_KEY, acceptance_length)

    def test_dflash7_gsm8k_and_acceptance(self, mocker):
        """GSM8K and acceptance length with the DFlash drafter at seven drafts.

        DFlash is lossless, so the GSM8K reference is the one of the run without it; the
        acceptance anchor is the gate on the drafter and on the target's hidden-state
        capture.
        """
        # The references are flexible-extract scores; the default would average it with strict-match.
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS, {"scores_filter": "exact_match,flexible-extract"})
        speculative_config = DFlashDecodingConfig(
            max_draft_len=7,
            speculative_model=self.DFLASH_MODEL_PATH,
            attention_backend="VANILLA",
        )
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                speculative_config=speculative_config,
                enable_iter_perf_stats=True,
                **self._engine([], memory_fraction=0.6),
                **self.TP4,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            GSM8K(self.MODEL_NAME).evaluate(llm, extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            acceptance_length = compute_acceptance_length(llm)
        print(f"[AL] dflash7 acceptance_length = {acceptance_length:.3f}")
        assert_acceptance_length(self.DFLASH7_ACCEPTANCE_KEY, acceptance_length)
