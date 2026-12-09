# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest

from tensorrt_llm import SamplingParams
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig, MoeConfig
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

from ....conftest import llm_models_root
from ...accuracy_core import GSM8K, LlmapiAccuracyTestHarness
from ._engine import shortcut_text_engine

# (ranks, attention DP, MoE TP, MoE EP) of every layout at which the quantized targets admit
# online expert placement.
ONLINE_EPLB_LAYOUTS = {
    "tp4_ep4": (4, False, 1, 4),
    "dep4": (4, True, 1, 4),
    "tp2_ep2": (2, False, 1, 2),
    "dep2": (2, True, 1, 2),
}


def online_placement(checkpoint: Path, ep_size: int) -> MoeLoadBalancerConfig:
    """Online placement that starts every MoE layer reversed, with a replica on each rank."""
    cfg = json.loads((checkpoint / "config.json").read_text())["text_config"]
    placement = list(reversed(range(cfg["n_routed_experts"]))) + list(range(ep_size))
    assignments = {
        i: placement for i, kind in enumerate(cfg["layer_types"]) if kind.startswith("shortcut_moe")
    }
    return MoeLoadBalancerConfig(
        num_slots=len(placement),
        initial_global_assignments=assignments,
        layer_updates_per_iter=2,
    )


@pytest.mark.skip_less_device(4)
class ShortcutTextAccuracy(LlmapiAccuracyTestHarness):
    def evaluate_gsm8k(self, **engine_options):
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

    def evaluate_gsm8k_online_eplb(self, layout: str):
        ranks, attention_dp, moe_tp, moe_ep = ONLINE_EPLB_LAYOUTS[layout]
        checkpoint = Path(llm_models_root()) / self.MODEL_NAME
        if not checkpoint.is_dir():
            pytest.skip(f"Checkpoint unavailable: {checkpoint}")
        self.evaluate_gsm8k(
            tensor_parallel_size=ranks,
            moe_tensor_parallel_size=moe_tp,
            moe_expert_parallel_size=moe_ep,
            enable_attention_dp=attention_dp,
            moe_config=MoeConfig(load_balancer=online_placement(checkpoint, moe_ep)),
        )
