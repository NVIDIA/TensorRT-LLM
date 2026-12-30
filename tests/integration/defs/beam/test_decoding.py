# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Manual Beam checks for guided decoding and per-request logits processors."""

from pathlib import Path

import pytest

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig

from ..accuracy.accuracy_core import ForceTokenLogitsProcessor, assert_guided_decoding_regex
from ..conftest import llm_models_root


@pytest.mark.skip_less_device(4)
@pytest.mark.skip_device_not_contain(["GB300"])
def test_beam_decoding():
    target = Path(llm_models_root()) / "beam/nvfp4-dflash2-fp8kv/target"
    with LLM(
        model=str(target),
        modeling_v2="require",
        tensor_parallel_size=4,
        max_batch_size=3,
        max_seq_len=8192,
        kv_cache_config=KvCacheConfig(dtype="fp8", max_tokens=32768, enable_partial_reuse=False),
        cuda_graph_config=None,
        disable_overlap_scheduler=True,
        guided_decoding_backend="xgrammar",
    ) as llm:
        assert_guided_decoding_regex(llm)
        params = [
            SamplingParams(
                temperature=0,
                max_tokens=4,
                end_id=-1,
                logits_processor=ForceTokenLogitsProcessor(token) if token is not None else None,
            )
            for token in (22, None, 33)
        ]
        outputs = llm.generate(
            [[1, 42, 43] for _ in params], sampling_params=params, use_tqdm=False
        )
        left, middle, right = [output.outputs[0].token_ids for output in outputs]
        assert left == [22] * 4 and right == [33] * 4
        # Greedy text can vary with batch composition. Check for leakage at each position.
        assert len(middle) == 4 and set(middle).isdisjoint((22, 33))
