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

import gc
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from transformers import LlamaConfig

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.speculative.speculation_gate import SpeculationGate
from tensorrt_llm.llmapi import CudaGraphConfig, Eagle3DecodingConfig, KvCacheConfig
from tensorrt_llm.logger import logger


def _build_tiny_eagle3_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Create tiny 4-layer Llama target + 1-layer Eagle3 draft configs for dummy-weight runs."""
    target_dir = tmp_path / "target"
    draft_dir = tmp_path / "draft"
    config = LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=256,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        torch_dtype="bfloat16",
    )
    config.save_pretrained(target_dir)
    config.architectures = ["LlamaForCausalLMEagle3"]
    config.num_hidden_layers = 1
    config.draft_vocab_size = 256
    config.save_pretrained(draft_dir)
    return target_dir, draft_dir


@pytest.fixture(scope="function")
def enforce_single_worker(monkeypatch: pytest.MonkeyPatch):
    """Mock functions don't work with multiple processes, so we enforce single worker."""
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    yield


# Tests that the SpeculationGate correctly disables speculative decoding
# when the average acceptance rate drops below the threshold.
# This test uses a mock to simulate low acceptance rates and verifies
# that the spec gate triggers and disables speculation.
def test_spec_gate_e2e(enforce_single_worker, tmp_path: Path):
    target_model_dir, eagle_model_dir = _build_tiny_eagle3_dirs(tmp_path)

    max_batch_size = 3
    max_draft_len = 4
    acceptance_rate_window_size = 3
    acceptance_rate_threshold = 0.6
    kv_cache_config = KvCacheConfig(
        enable_block_reuse=False,
        max_tokens=1024,
    )
    cuda_graph_config = CudaGraphConfig(batch_sizes=[1])

    llm_common_config = dict(
        model=target_model_dir,
        attn_backend="TRTLLM",
        disable_overlap_scheduler=False,
        max_batch_size=max_batch_size,
        kv_cache_config=kv_cache_config,
        cuda_graph_config=cuda_graph_config,
        enable_chunked_prefill=False,
        max_seq_len=128,
        max_num_tokens=128,
        load_format="dummy",
        skip_tokenizer_init=True,
    )

    spec_config = Eagle3DecodingConfig(
        max_draft_len=max_draft_len,
        speculative_model=eagle_model_dir,
        acceptance_rate_window_size=acceptance_rate_window_size,
        acceptance_rate_threshold=acceptance_rate_threshold,
        load_format="dummy",
        eagle3_layers_to_capture={0, 1, 2},
    )

    prompts = [
        [1, 3, 5, 7],
        [1, 4, 6, 8],
        [1, 2, 9, 11],
    ]
    sampling_params = SamplingParams(max_tokens=16, temperature=0, end_id=-1)

    # Track calls to record_acceptance_rate and the disabled state.
    gate_state = {"record_calls": [], "gate_disabled": False}

    original_record_acceptance_rate = SpeculationGate.record_acceptance_rate

    def mock_record_acceptance_rate(self, acceptance_rate, sample_id=None):
        """
        Mock that simulates a low true acceptance rate.
        This is below the threshold of 0.6, so the gate should trigger after
        the window fills.
        """
        simulated_low_rate = 0.2
        disabled_now, avg = original_record_acceptance_rate(self, simulated_low_rate, sample_id)

        gate_state["record_calls"].append(
            {
                "original_rate": acceptance_rate,
                "simulated_rate": simulated_low_rate,
                "disabled_now": disabled_now,
                "avg_acceptance_rate": avg,
                "sample_id": sample_id,
            }
        )
        if disabled_now:
            gate_state["gate_disabled"] = True

        return disabled_now, avg

    llm_spec = LLM(**llm_common_config, speculative_config=spec_config)

    try:
        with patch.object(SpeculationGate, "record_acceptance_rate", mock_record_acceptance_rate):
            llm_spec.generate(prompts, sampling_params)

        # Verify the mock was called (requests completed)
        assert len(gate_state["record_calls"]) > 0, "record_acceptance_rate should have been called"

        # Verify the gate was disabled after enough requests with low acceptance
        assert gate_state["gate_disabled"], (
            f"Gate should have been disabled with simulated low acceptance. Calls: {gate_state['record_calls']}"
        )

        # Verify the gate triggered at the right time (after the window is filled).
        # The gate should trigger on the `acceptance_rate_window_size`-th call
        # (index = window - 1).
        disable_indices = [
            i for i, call in enumerate(gate_state["record_calls"]) if call["disabled_now"]
        ]
        assert len(disable_indices) == 1, (
            f"Gate should have triggered exactly once, but triggered at indices: {disable_indices}"
        )
        assert disable_indices[0] >= acceptance_rate_window_size - 1, (
            f"Gate should trigger after window ({acceptance_rate_window_size}) "
            f"is filled, but triggered at index {disable_indices[0]}"
        )

        # Verify the average acceptance rate was below threshold when disabled.
        disable_call = gate_state["record_calls"][disable_indices[0]]
        assert disable_call["avg_acceptance_rate"] is not None
        assert disable_call["avg_acceptance_rate"] < acceptance_rate_threshold, (
            f"Avg acceptance rate ({disable_call['avg_acceptance_rate']}) "
            f"should be below threshold ({acceptance_rate_threshold})"
        )

        logger.debug(f"Gate correctly triggered after {disable_indices[0] + 1} requests")
        logger.debug(
            f"Final avg acceptance rate: {disable_call['avg_acceptance_rate']:.3f} "
            f"< threshold {acceptance_rate_threshold}"
        )
    finally:
        llm_spec.shutdown()
        del llm_spec
        gc.collect(2)
        torch.cuda.empty_cache()


@pytest.mark.cpu_only
def test_returns_none_until_window_and_enabled_when_above_threshold():
    gate = SpeculationGate(window=3, threshold=0.5)

    disabled, avg = gate.record_acceptance_rate(0.8, sample_id=1)
    assert disabled is False and avg is None
    assert gate.disabled is False

    disabled, avg = gate.record_acceptance_rate(0.8, sample_id=2)
    assert disabled is False and avg is None
    assert gate.disabled is False

    disabled, avg = gate.record_acceptance_rate(0.8, sample_id=3)
    assert disabled is False
    assert avg == pytest.approx(0.8, rel=1e-6)
    assert gate.disabled is False


@pytest.mark.cpu_only
def test_disables_when_avg_below_threshold_and_stays_disabled():
    gate = SpeculationGate(window=3, threshold=0.3)

    gate.record_acceptance_rate(0.1)
    gate.record_acceptance_rate(0.2)

    disabled, avg = gate.record_acceptance_rate(0.3)
    assert disabled is True
    assert avg == pytest.approx(0.2, rel=1e-6)
    assert gate.disabled is True

    # Once disabled, subsequent calls do nothing and return (False, None)
    disabled, avg = gate.record_acceptance_rate(1.0)
    assert disabled is False and avg is None
    assert gate.disabled is True

    disabled, avg = gate.record_acceptance_rate(1.0)
    assert disabled is False and avg is None
    assert gate.disabled is True


@pytest.mark.cpu_only
def test_rolling_window_and_disable_on_drop():
    gate = SpeculationGate(window=3, threshold=0.7)

    # First three high-acceptance requests keep it enabled
    gate.record_acceptance_rate(0.9)
    gate.record_acceptance_rate(0.9)
    disabled, avg = gate.record_acceptance_rate(0.9)
    assert disabled is False
    assert avg == pytest.approx(0.9, rel=1e-6)
    assert gate.disabled is False

    # Fourth lower value enters window -> average drops below threshold -> disable
    disabled, avg = gate.record_acceptance_rate(0.2)
    assert disabled is True
    assert avg == pytest.approx((0.9 + 0.9 + 0.2) / 3.0, rel=1e-6)
    assert gate.disabled is True


@pytest.mark.cpu_only
def test_zero_threshold_is_noop_despite_floating_point_drift():
    gate = SpeculationGate(window=1, threshold=0.0)

    for rate in (6 / 6, 2 / 6, 0 / 6):
        disabled, avg = gate.record_acceptance_rate(rate)
        assert disabled is False
        assert avg is None
        assert gate.disabled is False


if __name__ == "__main__":
    unittest.main()
