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
"""Whole-model gate for the deepseek_v41 modeling_v2 target flash_nvfp4__sm_103__cep2.

The shared configuration constants live in ``../_common.py``. One model load verifies GSM8K and a
split long-context + prefix-reuse + Encoder-recovery needle sequence.
"""

import pytest

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm.llmapi import KvCacheConfig, MoeConfig

from .....conftest import llm_models_root
from ....accuracy_core import GSM8K
from ..._env import scoped_env_overrides
from .._common import _SCORES_FILTER, _DeepseekV41Gate, skip_not_sm103

_FILLER = (
    "The archive room keeps bound ledgers in cedar cabinets along the north wall. "
    "Each ledger lists delivery dates, parcel weights and warehouse shelf numbers. "
    "Clerks inspect the labels every Tuesday morning and note missing pages in pencil. "
    "Volunteers transcribe handwritten letters so that readers can search them.\n"
)


def _check_split_long_context(llm: LLM) -> None:
    """Verify split context (> 1024 tokens), prefix reuse and Encoder recovery on the loaded engine."""
    first, second = "31337", "52711"
    head = (
        f"Ledger 47 was filed under archive reference number {first}. "
        f"Ledger 91 was filed under archive reference number {second}. "
        "Keep both numbers in mind; you will be asked for them at the end of this text.\n\n"
    )
    # ~3200 tokens: exceeds cep2's 1024-token split threshold so the prompt splits across both ranks.
    body = head + _FILLER * 55
    sp = SamplingParams(max_tokens=16, temperature=0.0)

    # Turn 0: fresh chunked split prefill (> max_num_tokens=2048 forces multi-step continuation + CP split).
    p0 = (
        body
        + "\nQuestion: what is the archive reference number for Ledger 47? Reply with the digits only.\nAnswer:"
    )
    o0 = llm.generate([p0], sp)[0]
    assert len(o0.prompt_token_ids) > 2048, len(o0.prompt_token_ids)
    assert first in o0.outputs[0].text, f"turn 0 expected {first!r}, got {o0.outputs[0].text!r}"

    # Turn 1: extends Turn 0 past the decoder replay window (verifies prefix reuse).
    p1 = (
        p0
        + f" {first}\n"
        + _FILLER * 8
        + "\nQuestion: what is the archive reference number for Ledger 91? Reply with the digits only.\nAnswer:"
    )
    o1 = llm.generate([p1], sp)[0]
    assert o1.cached_tokens >= 2048, (
        f"turn 1 expected prefix reuse, got cached_tokens={o1.cached_tokens}"
    )
    assert second in o1.outputs[0].text, f"turn 1 expected {second!r}, got {o1.outputs[0].text!r}"

    # Turn 2: compacted prefix ending inside Turn 0's cached prompt (verifies prefix reuse + Encoder recovery).
    p2 = (
        head
        + _FILLER * 27
        + "\nQuestion: what is the archive reference number for Ledger 91? Reply with the digits only.\nAnswer:"
    )
    o2 = llm.generate([p2], sp)[0]
    assert o2.cached_tokens >= 1024, (
        f"turn 2 expected prefix reuse, got cached_tokens={o2.cached_tokens}"
    )
    assert second in o2.outputs[0].text, f"turn 2 expected {second!r}, got {o2.outputs[0].text!r}"


class TestModelingV2DeepseekV41FlashNvfp4Sm103Cep2(_DeepseekV41Gate):
    """deepseek-v4.1-flash-nvfp4 / sm_103 / cep2: TP2-scheduled attention CP + MoE EP2 (ctx role)."""

    # This gate loads the NVFP4 export with FP8 Engram tables. On the 1017 export (MXFP4 Engram
    # tables), its GSM8K score is below the floor.
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4.1-Flash-NVFP4"

    @skip_not_sm103
    @pytest.mark.skip_less_device(2)
    @pytest.mark.timeout(7200)
    def test_gsm8k_and_long_context(self, mocker):
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 4096)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS, _SCORES_FILTER)
        with (
            scoped_env_overrides({MODELING_V2_VALIDATE_ENV: "1"}) as rank_env,
            LLM(
                self.MODEL_PATH,
                modeling_v2="require",
                trust_remote_code=True,
                disable_mm_encoder=True,
                enable_chunked_prefill=True,
                sparse_attention_config={"algorithm": "csa2", "enable_heuristic_topk": True},
                env_overrides=rank_env,
                tensor_parallel_size=2,
                moe_expert_parallel_size=2,
                enable_attention_dp=False,
                moe_config=MoeConfig(backend="CUTEDSL"),
                disable_overlap_scheduler=True,
                max_batch_size=16,
                max_num_tokens=2048,
                max_seq_len=8192,
                kv_cache_config=KvCacheConfig(
                    dtype="fp8_ds_mla",
                    tokens_per_block=128,
                    enable_block_reuse=True,
                    free_gpu_memory_fraction=0.8,
                ),
            ) as llm,
        ):
            GSM8K(self.MODEL_NAME).evaluate(
                llm, sampling_params=SamplingParams(max_tokens=4096, temperature=0)
            )
            _check_split_long_context(llm)
