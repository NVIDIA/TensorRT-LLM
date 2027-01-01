# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tensorrt_llm import SamplingParams
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig, MoeConfig, MTPDecodingConfig
from tensorrt_llm.llmapi.engine_client.result import CompletionOutput
from tensorrt_llm.llmapi.llm import RequestOutput
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig
from tensorrt_llm.logger import logger

from ....conftest import llm_models_root
from ...accuracy_core import (
    GSM8K,
    LlmapiAccuracyTestHarness,
    assert_acceptance_length,
    assert_acceptance_length_for_llm,
    compute_acceptance_length,
)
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


_PASSKEY = "74926"
_PASSKEY_FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n"
)


def passkey_prompt(tokenizer: Any, min_tokens: int = 4096) -> str:
    prefix = (
        "There is an important info hidden inside a lot of irrelevant text. "
        "Find it and memorize it. I will quiz you about the important information there.\n\n"
    )
    needle = f"The pass key is {_PASSKEY}. Remember it. {_PASSKEY} is the pass key.\n"
    suffix = "\nWhat is the pass key? The pass key is"
    body = prefix + (_PASSKEY_FILLER * 8) + needle
    while len(tokenizer.encode(body + suffix, add_special_tokens=False)) < min_tokens:
        body += _PASSKEY_FILLER * 16
    return body + suffix


def assert_long_context_passkey(llm: Any, *, min_tokens: int = 4096) -> None:
    """Verify sparse top-k attention retrieves an early passkey beyond index_topk=2048."""
    prompt = passkey_prompt(llm.tokenizer, min_tokens=min_tokens)
    assert len(llm.tokenizer.encode(prompt, add_special_tokens=False)) > 2048
    output = llm.generate(prompt, SamplingParams(temperature=0, top_k=1, max_tokens=16))
    assert _PASSKEY in output.outputs[0].text


@contextmanager
def _check_third_draft(llm: Any) -> Iterator[None]:
    """Read each final request once. Iteration statistics do not include counts by position."""
    outputs: list[RequestOutput] = []
    submit = llm.generate_async

    def track(*args: Any, **kwargs: Any) -> RequestOutput:
        output = submit(*args, **kwargs)
        outputs.append(output)
        return output

    with patch.object(llm, "generate_async", track):
        yield
    assert len(outputs) == GSM8K.NUM_SAMPLES, "Expected a full GSM8K evaluation"
    third = 0
    for output in outputs:
        assert output.finished and not output.error
        counts = output.per_pos_accepted
        if counts and len(counts) >= 3:
            third += counts[2]
    logger.info("GSM8K completed requests: %d, accepted third drafts: %d", len(outputs), third)
    assert third > 0, "No GSM8K request accepted the third MTP draft token"


class ShortcutTextAccuracy(LlmapiAccuracyTestHarness):
    def evaluate_gsm8k(
        self,
        *,
        tp: int | None = None,
        acceptance_key: str | None = None,
        check_third_draft: bool = False,
        check_long_context: bool = False,
        **engine_options: Any,
    ) -> None:
        max_seq_len = engine_options.pop("max_seq_len", 5120 if check_long_context else 4352)
        with shortcut_text_engine(
            Path(llm_models_root()) / self.MODEL_NAME,
            tp=tp,
            enable_chunked_prefill=False,
            max_seq_len=max_seq_len,
            max_num_tokens=8192,
            max_batch_size=64,
            cuda_graph_config=CudaGraphConfig(enable_padding=True, max_batch_size=64),
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True, enable_block_reuse=False),
            **engine_options,
        ) as llm:
            full_run = os.getenv("INTEGRATION_TEST") != "1"
            with _check_third_draft(llm) if check_third_draft and full_run else nullcontext():
                GSM8K(self.MODEL_NAME).evaluate(
                    llm,
                    extra_evaluator_kwargs={"num_fewshot": 5, "apply_chat_template": False},
                    sampling_params=SamplingParams(
                        temperature=0, max_tokens=256, truncate_prompt_tokens=4096
                    ),
                )
            if acceptance_key is not None:
                assert_acceptance_length_for_llm(acceptance_key, llm)
            if check_long_context:
                assert_long_context_passkey(llm)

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


def assert_mtp_greedy_matches_ordinary_decode(
    model_root: Path,
    record_property: Callable[[str, object], None],
    *,
    tp: int | None = None,
) -> None:
    # With two draft tokens, each step verifies three rows.
    prompt = "Continue this sequence: one, two, three,"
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
