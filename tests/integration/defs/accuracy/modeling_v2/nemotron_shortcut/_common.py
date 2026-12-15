# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from typing import Any

import pytest

from tensorrt_llm import SamplingParams
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig, MoeConfig
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

from ....conftest import llm_models_root
from ...accuracy_core import GSM8K, LlmapiAccuracyTestHarness, assert_acceptance_length_for_llm
from ._engine import shortcut_text_engine


def online_placement(
    checkpoint: Path, ep_size: int, *, mtp_enabled: bool = False
) -> MoeLoadBalancerConfig:
    """Start every MoE layer reversed, with one extra replica slot per EP rank."""
    cfg = json.loads((checkpoint / "config.json").read_text())["text_config"]
    experts = list(reversed(range(cfg["n_routed_experts"])))
    per_rank = len(experts) // ep_size
    placement = [
        expert
        for r in range(ep_size)
        for expert in (*experts[r * per_rank : (r + 1) * per_rank], experts[r])
    ]
    layers = [i for i, kind in enumerate(cfg["layer_types"]) if kind.startswith("shortcut_moe")]
    if mtp_enabled:
        layers.append(len(cfg["layer_types"]))
    return MoeLoadBalancerConfig(
        num_slots=len(placement),
        initial_global_assignments=dict.fromkeys(layers, placement),
        layer_updates_per_iter=2,
    )


@pytest.mark.skip_less_device(4)
class ShortcutTextAccuracy(LlmapiAccuracyTestHarness):
    def evaluate_gsm8k(self, *, acceptance_key: str | None = None, **engine_options: Any) -> None:
        with shortcut_text_engine(
            Path(llm_models_root()) / self.MODEL_NAME,
            enable_chunked_prefill=False,
            max_seq_len=4352,
            max_num_tokens=8192,
            max_batch_size=64,
            cuda_graph_config=CudaGraphConfig(enable_padding=True, max_batch_size=64),
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True, enable_block_reuse=False),
            **engine_options,
        ) as llm:
            GSM8K(self.MODEL_NAME).evaluate(
                llm,
                extra_evaluator_kwargs={"num_fewshot": 5, "apply_chat_template": False},
                sampling_params=SamplingParams(
                    temperature=0, max_tokens=256, truncate_prompt_tokens=4096
                ),
            )
            if acceptance_key is not None:
                assert_acceptance_length_for_llm(acceptance_key, llm)

    def evaluate_gsm8k_online_eplb(
        self,
        *,
        attention_dp: bool,
        acceptance_key: str | None = None,
        **engine_options: Any,
    ) -> None:
        checkpoint = Path(llm_models_root()) / self.MODEL_NAME
        if not checkpoint.is_dir():
            pytest.skip(f"Checkpoint unavailable: {checkpoint}")
        mtp_enabled = engine_options.get("speculative_config") is not None
        self.evaluate_gsm8k(
            acceptance_key=acceptance_key,
            tensor_parallel_size=4,
            moe_tensor_parallel_size=1,
            moe_expert_parallel_size=4,
            enable_attention_dp=attention_dp,
            moe_config=MoeConfig(
                load_balancer=online_placement(checkpoint, 4, mtp_enabled=mtp_enabled)
            ),
            **engine_options,
        )
