# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from pathlib import Path

import pytest

from tensorrt_llm import SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig, MTPDecodingConfig
from tensorrt_llm.llmapi.engine_client.result import CompletionOutput

from ....accuracy_core import assert_acceptance_length, compute_acceptance_length
from .._common import ShortcutTextAccuracy
from .._engine import shortcut_text_engine


class TestShortcutNvfp4(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/nvfp4"

    def test_gsm8k(self):
        self.evaluate_gsm8k()

    @pytest.mark.skip_device_not_contain(["GB200", "GB300"])
    def test_gsm8k_online_eplb(self) -> None:
        # One load verifies NVFP4 online migration, attention DP (dep4), and MTP2 draft migration.
        self.evaluate_gsm8k_online_eplb(
            attention_dp=True,
            speculative_config=MTPDecodingConfig(max_draft_len=2),
            enable_iter_perf_stats=True,
            acceptance_key="ModelingV2NemotronShortcutNvfp4::dep4_mtp2_gsm8k",
        )


@pytest.mark.skip_less_device(4)
def test_mtp_greedy_matches_ordinary_decode(
    model_root: Path, record_property: Callable[[str, object], None]
) -> None:
    # With two draft tokens, each step verifies three rows.
    prompt = "Continue this sequence: one, two, three,"
    window = 2176

    def generate(speculative_config: MTPDecodingConfig | None = None) -> CompletionOutput:
        with shortcut_text_engine(
            model_root / "nvfp4",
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
            assert len(tokens) == 10
            sampling = SamplingParams(
                temperature=0,
                top_k=1,
                max_tokens=48,
                ignore_eos=True,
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
    assert len(ordinary.token_ids) == 48
    assert mtp.token_ids == ordinary.token_ids
