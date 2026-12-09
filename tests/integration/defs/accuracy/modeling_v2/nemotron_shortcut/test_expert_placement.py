# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise static and online logical-to-physical expert routing with real weight banks."""

import json

import pytest

from tensorrt_llm import SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig
from tensorrt_llm.llmapi.llm_args import MoeConfig, MoeLoadBalancerConfig, MTPDecodingConfig

from ._engine import shortcut_text_engine

_PROMPTS = ("The capital of France is", "Continue this sequence: one, two, three,")


def _engine(checkpoint, **options):
    return shortcut_text_engine(
        checkpoint,
        max_batch_size=1,
        max_num_tokens=256,
        max_seq_len=256,
        kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True, enable_block_reuse=False),
        **options,
    )


def _generate(llm, prompt, *, max_tokens=16):
    sampling = SamplingParams(temperature=0, top_k=1, max_tokens=max_tokens)
    return list(llm.generate(prompt, sampling).outputs[0].token_ids)


@pytest.fixture(scope="module")
def baseline_tokens():
    """Greedy tokens with the default placement, generated once per checkpoint."""
    cache = {}

    def tokens(checkpoint):
        if checkpoint not in cache:
            with _engine(checkpoint) as llm:
                cache[checkpoint] = [_generate(llm, prompt) for prompt in _PROMPTS]
        return cache[checkpoint]

    return tokens


@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize(
    "checkpoint",
    ["bf16", "mxfp8", "nvfp4"],
    indirect=True,
    ids=["bf16-static", "mxfp8-static", "nvfp4-static"],
)
def test_expert_placement_preserves_generation(checkpoint, baseline_tokens):
    if not checkpoint.is_dir():
        pytest.skip(f"Checkpoint unavailable: {checkpoint}")
    cfg = json.loads((checkpoint / "config.json").read_text())["text_config"]
    experts = cfg["n_routed_experts"]
    # Reverse the rank ownership and give each rank a replicated slot.
    placement = list(reversed(range(experts))) + [0, 1]
    assignments = {
        i: placement for i, kind in enumerate(cfg["layer_types"]) if kind.startswith("shortcut_moe")
    }
    config = MoeLoadBalancerConfig(
        num_slots=len(placement),
        initial_global_assignments=assignments,
        layer_updates_per_iter=0,
    )
    expected = baseline_tokens(checkpoint)
    assert all(expected)
    with _engine(checkpoint, moe_config=MoeConfig(load_balancer=config)) as llm:
        for prompt, tokens in zip(_PROMPTS, expected, strict=True):
            assert _generate(llm, prompt) == tokens


# Online placement runs at MoE TP 1, so it is compared with that layout without a balancer.
_ONLINE_LAYOUT = {"moe_tensor_parallel_size": 1, "moe_expert_parallel_size": 4}


@pytest.mark.skip_less_device(4)
@pytest.mark.parametrize(
    ("checkpoint", "mtp", "attention_dp"),
    [("mxfp8", False, False), ("nvfp4", False, True), ("nvfp4", True, True)],
    indirect=["checkpoint"],
    ids=["mxfp8-online", "nvfp4-online", "nvfp4-online-mtp"],
)
def test_online_expert_placement_preserves_generation(checkpoint, mtp, attention_dp):
    if not checkpoint.is_dir():
        pytest.skip(f"Checkpoint unavailable: {checkpoint}")
    cfg = json.loads((checkpoint / "config.json").read_text())["text_config"]
    ep_size = _ONLINE_LAYOUT["moe_expert_parallel_size"]
    # Reverse the rank ownership and give each rank a replicated slot.
    placement = list(reversed(range(cfg["n_routed_experts"]))) + list(range(ep_size))
    layers = [i for i, kind in enumerate(cfg["layer_types"]) if kind.startswith("shortcut_moe")]
    if mtp:
        layers.append(len(cfg["layer_types"]))
    config = MoeLoadBalancerConfig(
        num_slots=len(placement),
        initial_global_assignments=dict.fromkeys(layers, placement),
        layer_updates_per_iter=2,
    )
    options = {**_ONLINE_LAYOUT, "enable_attention_dp": attention_dp}
    if mtp:
        options["speculative_config"] = MTPDecodingConfig(max_draft_len=2)
    with _engine(checkpoint, **options) as llm:
        expected = [_generate(llm, prompt) for prompt in _PROMPTS]
    assert all(expected)
    with _engine(checkpoint, moe_config=MoeConfig(load_balancer=config), **options) as llm:
        for prompt, tokens in zip(_PROMPTS, expected, strict=True):
            assert _generate(llm, prompt) == tokens
