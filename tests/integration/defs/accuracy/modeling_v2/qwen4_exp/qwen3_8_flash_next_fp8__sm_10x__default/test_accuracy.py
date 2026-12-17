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
"""Whole-model gates for the qwen3_8_flash_next_fp8__sm_10x__default target.

One pre-merge deployment at tp1 (MTP3, chunked prefill, block reuse, IndexShare, GSM8K + pass keys)
and one post-merge 4-GPU deployment at tep4 (FP8 KV, breakable prefill graph, IndexShare,
GSM8K + pass keys).
"""

import pytest
from transformers import AutoTokenizer

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm.llmapi import (
    CudaGraphConfig,
    KvCacheConfig,
    MambaStateConfig,
    MoeConfig,
    MTPDecodingConfig,
    QSASparseAttentionConfig,
    SamplingParams,
)
from tensorrt_llm.quantization import QuantAlgo

from .....conftest import llm_models_root
from ....accuracy_core import (
    GSM8K,
    LlmapiAccuracyTestHarness,
    assert_acceptance_length,
    compute_acceptance_length,
)
from ..._env import scoped_env_overrides
from ..qwen3_8_flash_next_nvfp4__sm_10x__default.test_accuracy import (
    _PASSKEY_LENGTHS,
    _PASSKEY_MAX_TOKENS,
    _acceptance_length_from_requests,
    _passkey_prompts,
    skip_unserved_gpu,
)

# Check the step contract on the first forward; the flag has to reach the worker ranks.
_VALIDATE = {MODELING_V2_VALIDATE_ENV: "1"}

# Workers spawn their second rank over MPI in a root container (docker/Dockerfile.multi);
# imported by Qwen4-35B-A3B FP8 disaggregated test as well.
_DISAGG_WORKER_ENV = {
    **_VALIDATE,
    "PRTE_ALLOW_RUN_AS_ROOT": "1",
    "PRTE_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
}


def _disagg_server_config() -> dict:
    """One context and one generation server on this host."""
    return {
        "hostname": "localhost",
        "port": 8000,
        "backend": "pytorch",
        "context_servers": {"num_instances": 1, "urls": ["localhost:8001"]},
        "generation_servers": {"num_instances": 1, "urls": ["localhost:8002"]},
    }


def _passkey_acceptance(llm, prompts, label: str, draft_len: int) -> float:
    """Pass-key retrieval on ``llm`` and the requests' mean acceptance length."""
    texts = [prompt for prompt, _ in prompts] + [prompts[len(prompts) // 2][0]]
    outputs = llm.generate(
        texts,
        SamplingParams(max_tokens=_PASSKEY_MAX_TOKENS, temperature=0, return_perf_metrics=True),
        use_tqdm=False,
    )
    missed = [
        key
        for (_, key), output in zip(prompts, outputs)
        if key not in output.outputs[0].text[:_PASSKEY_MAX_TOKENS]
    ]
    assert not missed, (
        f"{label}: pass keys not stated back: {missed} of {[key for _, key in prompts]}"
    )
    twins = outputs[len(prompts) // 2], outputs[-1]
    assert twins[0].outputs[0].token_ids == twins[1].outputs[0].token_ids, (
        f"{label}: the same prompt in two slots gave different tokens"
    )
    acceptance_length = _acceptance_length_from_requests(outputs, draft_len)
    print(f"[AL] {label} acceptance_length = {acceptance_length:.3f}")
    return acceptance_length


_TEP4 = dict(tensor_parallel_size=4, moe_expert_parallel_size=4, enable_attention_dp=False)


@pytest.fixture
def require_tp_sum_multicast(request):
    """Mirror _tp_sum_op: attention DP bypasses the sum, and IPC needs no multicast."""
    parallel = request.getfixturevalue("parallel") if "parallel" in request.fixturenames else _TEP4
    if parallel["enable_attention_dp"]:
        return

    import torch

    from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce
    from tensorrt_llm.mapping import Mapping

    tp = parallel["tensor_parallel_size"]
    if MNNVLAllReduce.is_mnnvl(
        Mapping(world_size=tp, tp_size=tp), torch.bfloat16, explicitly_requested=True
    ):
        request.getfixturevalue("require_multicast")


class TestModelingV2Qwen38FlashNextFp8Sm10xDefault(LlmapiAccuracyTestHarness):
    """Every test requires modeling_v2, so a missed route fails rather than scoring the built-in."""

    MODEL_NAME = "Qwen/Qwen3.8-Flash-Next"
    MODEL_PATH = f"{llm_models_root()}/Qwen3.8-Flash-Next-FP8"

    EXTRA_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        system_prompt=(
            "Use at most three short reasoning sentences, then end with `#### NUMBER`. "
            "Do not restate the problem."
        ),
        chat_template_kwargs=dict(enable_thinking=True, reasoning_effort="xhigh"),
    )
    GSM8K_MAX_OUTPUT_LEN = 512

    MOE = MoeConfig(backend="TRTLLM")
    MTP3 = MTPDecodingConfig(max_draft_len=3)

    ACCEPTANCE_KEY_MTP3 = "ModelingV2Qwen38FlashNextFp8Sm10xDefault::mtp3"
    ACCEPTANCE_KEY_FP8_KV = "ModelingV2Qwen38FlashNextFp8Sm10xDefault::mtp3_fp8_kv"
    ACCEPTANCE_KEY_LONG_CONTEXT = "ModelingV2Qwen38FlashNextFp8Sm10xDefault::mtp3_long_context"

    BREAKABLE_PREFILL = dict(
        prefill_cuda_graph_backend="breakable",
        prefill_capture_num_tokens=[512, 1024, 2048, 4096, 8192],
    )

    def _run_gsm8k_and_passkeys(
        self, mocker, kv_dtype: str, parallel: dict, breakable: bool, gsm8k_al_key: str, label: str
    ) -> None:
        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        prompts = _passkey_prompts(tokenizer, _PASSKEY_LENGTHS)
        kv_cache_config = KvCacheConfig(
            dtype=kv_dtype,
            free_gpu_memory_fraction=0.6,
            enable_block_reuse=True,
            mamba_ssm_cache_dtype="bfloat16",
            mamba_state_config=MambaStateConfig(periodic_snapshot_interval=256),
        )
        engine = dict(
            max_seq_len=9216,
            max_batch_size=128,
            max_num_tokens=8192,
            enable_chunked_prefill=True,
            kv_cache_config=kv_cache_config,
            cuda_graph_config=CudaGraphConfig(enable_padding=True, max_batch_size=128),
            moe_config=self.MOE,
            sparse_attention_config=QSASparseAttentionConfig(index_share_for_mtp_iteration=True),
        )
        if breakable:
            engine.update(self.BREAKABLE_PREFILL)
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                speculative_config=self.MTP3,
                enable_iter_perf_stats=True,
                max_stats_len=-1,
                **engine,
                **parallel,
                modeling_v2="require",
                env_overrides=rank_env,
            ) as llm,
        ):
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            if kv_dtype != "auto":
                assert llm.args.quant_config.kv_cache_quant_algo == QuantAlgo(kv_dtype.upper())
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", self.GSM8K_MAX_OUTPUT_LEN)
            GSM8K(self.MODEL_NAME).evaluate(llm, extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            al = compute_acceptance_length(llm)
            print(f"[AL] {label} gsm8k acceptance_length = {al:.3f}")
            assert_acceptance_length(gsm8k_al_key, al)
            passkey_al = _passkey_acceptance(
                llm, prompts, f"{label} long context", self.MTP3.max_draft_len
            )
            assert_acceptance_length(self.ACCEPTANCE_KEY_LONG_CONTEXT, passkey_al)

    @skip_unserved_gpu
    @pytest.mark.skip_less_device_memory(145000)
    def test_tp1_mtp3_gsm8k_long_context(self, mocker):
        """One GPU at tp1: MTP3, chunked prefill, block reuse, IndexShare, GSM8K + 3k-6k pass keys."""
        self._run_gsm8k_and_passkeys(mocker, "auto", {}, False, self.ACCEPTANCE_KEY_MTP3, "tp1")

    @skip_unserved_gpu
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(145000)
    @pytest.mark.usefixtures("require_tp_sum_multicast")
    def test_tep4_fp8_kv_breakable_gsm8k_long_context(self, mocker):
        """Four GPUs at tep4: FP8 KV, breakable prefill graph, IndexShare, GSM8K + 3k-6k pass keys."""
        self._run_gsm8k_and_passkeys(
            mocker, "fp8", _TEP4, True, self.ACCEPTANCE_KEY_FP8_KV, "tep4 fp8 kv breakable"
        )
