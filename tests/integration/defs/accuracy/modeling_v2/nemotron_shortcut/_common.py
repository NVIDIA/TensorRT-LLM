# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from pathlib import Path

from tensorrt_llm import SamplingParams
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig, MTPDecodingConfig
from tensorrt_llm.llmapi.engine_client.result import CompletionOutput

from ....conftest import llm_models_root
from ...accuracy_core import (
    GSM8K,
    LlmapiAccuracyTestHarness,
    assert_acceptance_length,
    compute_acceptance_length,
)
from ._engine import shortcut_text_engine


class ShortcutTextAccuracy(LlmapiAccuracyTestHarness):
    def evaluate_gsm8k(self, *, tp: int | None = None):
        with shortcut_text_engine(
            Path(llm_models_root()) / self.MODEL_NAME,
            tp=tp,
            enable_chunked_prefill=False,
            max_seq_len=4352,
            max_num_tokens=8192,
            max_batch_size=64,
            cuda_graph_config=CudaGraphConfig(enable_padding=True, max_batch_size=64),
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True, enable_block_reuse=False),
        ) as llm:
            GSM8K(self.MODEL_NAME).evaluate(
                llm,
                extra_evaluator_kwargs={"num_fewshot": 5, "apply_chat_template": False},
                sampling_params=SamplingParams(
                    temperature=0, max_tokens=256, truncate_prompt_tokens=4096
                ),
            )


def assert_mtp_greedy_matches_ordinary_decode(
    model_root: Path,
    record_property: Callable[[str, object], None],
    *,
    tp: int | None = None,
) -> None:
    # With two draft tokens, each step verifies three rows.
    prompt = "Answer with the name of the city. The capital of France is"
    window = 2176

    def generate(speculative_config: MTPDecodingConfig | None = None) -> CompletionOutput:
        with shortcut_text_engine(
            model_root / "nvfp4",
            tp=tp,
            max_batch_size=1,
            max_seq_len=window,
            max_num_tokens=window,
            enable_iter_perf_stats=True,
            speculative_config=speculative_config,
            kv_cache_config=KvCacheConfig(
                enable_block_reuse=False, avg_seq_len=window, free_gpu_memory_fraction=0.5
            ),
        ) as llm:
            tokens = llm.tokenizer.encode(prompt, add_special_tokens=False)
            assert len(tokens) == 13
            sampling = SamplingParams(
                temperature=0,
                top_k=1,
                max_tokens=12,
                return_perf_metrics=speculative_config is not None,
            )
            output = llm.generate(tokens, sampling).outputs[0]
            if speculative_config is not None:
                # Token parity alone does not protect the accepted draft length.
                acceptance_length = compute_acceptance_length(llm)
                record_property("acceptance_length", acceptance_length)
                assert_acceptance_length(
                    "ModelingV2NemotronShortcutNvfp4::mtp2_greedy", acceptance_length
                )
            return output

    ordinary = generate()
    mtp = generate(MTPDecodingConfig(max_draft_len=2))
    assert mtp.request_perf_metrics is not None
    assert mtp.request_perf_metrics.speculative_decoding.total_accepted_draft_tokens > 0
    assert len(ordinary.token_ids) >= 8
    assert mtp.token_ids == ordinary.token_ids
