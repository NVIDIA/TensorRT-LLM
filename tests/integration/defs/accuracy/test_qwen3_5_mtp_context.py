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

"""Opt-in TP1 GSM8K regression for Qwen3.5-27B MTP context row selection."""

import json
import os
from collections import Counter
from functools import wraps
from pathlib import Path

import pytest

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig, MTPDecodingConfig
from tensorrt_llm.quantization import QuantAlgo

from .accuracy_core import GSM8K, HypothesisTestingParams, compute_acceptance_length


def _observe_context_rows(patch: pytest.MonkeyPatch) -> Counter[str]:
    """Observe actual step-zero MTP inputs and outputs, excluding pure generation."""
    from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker

    counts: Counter[str] = Counter()
    forward = Eagle3OneModelWorker._run_draft_forward

    @wraps(forward)
    def observed(self, draft_model, inputs, spec_metadata, step_idx):
        output, saved = forward(self, draft_model, inputs, spec_metadata, step_idx)
        metadata = inputs["attn_metadata"]
        if step_idx == 0 and metadata.num_ctx_tokens > metadata.num_contexts > 0:
            assert self.is_mtp_eagle
            rows = inputs["hidden_states"].shape[0]
            kept = inputs.get("kept_rows")
            if kept is None:
                assert output.shape[0] == rows
            else:
                assert kept.compact and kept.ids.numel() == metadata.num_seqs
                assert output.shape[0] == metadata.num_seqs
            counts["input"] += rows
            counts["output"] += output.shape[0]
        return output, saved

    patch.setattr(Eagle3OneModelWorker, "_run_draft_forward", observed)
    return counts


def _score(model: str, *, compact: bool) -> tuple[float, float]:
    evaluator = GSM8K.EVALUATOR_CLS(
        **GSM8K.EVALUATOR_KWARGS,
        num_samples=GSM8K.NUM_SAMPLES,
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        chat_template_kwargs={"enable_thinking": False},
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TLLM_SPEC_DISABLE_DRAFT_ROW_PICK", "0" if compact else "1")
        with LLM(
            model=model,
            modeling_v2="off",
            tensor_parallel_size=1,
            speculative_config=MTPDecodingConfig(max_draft_len=3),
            max_num_tokens=8192,
            max_batch_size=8,
            max_seq_len=8192,
            enable_chunked_prefill=True,
            enable_iter_perf_stats=True,
            max_stats_len=-1,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False, free_gpu_memory_fraction=0.6),
        ) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            counts = _observe_context_rows(patch)
            score = evaluator.evaluate(
                llm,
                SamplingParams(
                    max_tokens=GSM8K.MAX_OUTPUT_LEN,
                    truncate_prompt_tokens=GSM8K.MAX_INPUT_LEN,
                    temperature=0.0,
                ),
                sampling_override=True,
                scores_filter="exact_match,flexible-extract",
            )
            assert evaluator.evaluated_samples == GSM8K.NUM_SAMPLES
            assert 0 < score <= 100
            acceptance = compute_acceptance_length(llm)
            print(f"{compact=} GSM8K={score:.3f} AL={acceptance:.3f} rows={dict(counts)}")
            assert counts["input"] > 0
            if compact:
                assert 0 < counts["output"] < counts["input"]
            else:
                assert counts["output"] == counts["input"]
            return score, acceptance


def test_qwen35_mtp_context_gsm8k(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep MTP-3 enabled on both sides and compare against the full-row path."""
    model = os.getenv("QWEN3_5_27B_FP8_MODEL")
    if not model:
        pytest.skip("Set QWEN3_5_27B_FP8_MODEL to a local block-FP8 checkpoint with MTP")
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    config = json.loads((Path(model) / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    assert config["model_type"] in ("qwen3_5", "qwen3_5_text")
    assert (text["hidden_size"], text["intermediate_size"]) == (5120, 17408)
    full, full_al = _score(model, compact=False)
    compact, compact_al = _score(model, compact=True)
    print(f"GSM8K change {compact - full:+.3f} pp, AL change {compact_al - full_al:+.3f}")
    HypothesisTestingParams(full, GSM8K.NUM_SAMPLES).assert_passing(compact)
