# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole-model prefill and incremental decoding with the public EKA-1 weights."""

import torch
import torch.nn.functional as F

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig

from .....conftest import llm_models_root, skip_no_hopper
from ..._env import scoped_env_overrides

_MODEL = "EKA-1-f343b6eb2a921471ea4af90c1e8946bc6705c7d8"
_PROMPT = [1, 35, 119484, 741, 70987, 747, 6372, 60, 4978, 821, 4193, 816, 3829, 928, 61, 26]


def _generate(llm, prefix, steps):
    params = SamplingParams(
        temperature=0,
        top_k=1,
        max_tokens=steps,
        ignore_eos=True,
        return_generation_logits=True,
    )
    result = llm.generate(prefix, params)
    assert list(result.prompt_token_ids) == prefix
    sequence = result.outputs[0]
    ids = list(sequence.token_ids)
    scores = sequence.generation_logits.float().cpu()
    assert len(ids) == steps and scores.shape == (steps, 256000)
    assert torch.isfinite(scores).all()
    return ids, scores


@skip_no_hopper
def test_prefill_and_cached_logits():
    """Recompute identical prefixes, without comparing two diverging histories."""
    with (
        scoped_env_overrides({"TLLM_WORKER_USE_SINGLE_PROCESS": "1"}) as rank_env,
        LLM(
            model=f"{llm_models_root()}/{_MODEL}",
            modeling_v2="require",
            trust_remote_code=False,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_batch_size=1,
            max_input_len=2048,
            max_seq_len=2048,
            max_num_tokens=2048,
            max_beam_width=1,
            gather_generation_logits=True,
            disable_overlap_scheduler=True,
            cuda_graph_config=None,
            enable_chunked_prefill=False,
            env_overrides=rank_env,
            kv_cache_config=KvCacheConfig(
                enable_block_reuse=False,
                use_kv_cache_manager_v2=True,
                max_tokens=2048,
                tokens_per_block=32,
                mamba_ssm_cache_dtype="bfloat16",
            ),
        ) as llm,
    ):
        model = llm._executor.engine.model_engine.model
        assert type(model).__name__ == "ModelingV2Eka1Bf16Sm90Tp1"
        assert len(model.model.layers) == 52
        ids, cached = _generate(llm, _PROMPT, 5)
        # The pinned HF checkpoint gives margins of 5.75 and 13.875 at these positions.
        assert ids[:2] == [46767, 748]
        for step, row in enumerate(cached):
            fresh_ids, fresh = _generate(llm, _PROMPT + ids[:step], 1)
            assert F.cosine_similarity(row.double(), fresh[0].double(), dim=0) >= 0.999, step
            first, second = fresh[0].topk(2).values
            if first - second > 0.1:
                assert ids[step] == fresh_ids[0], step
