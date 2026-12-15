# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full GSM8K, MTP acceptance and DEP4 cache reuse for Nemotron Ultra NVFP4."""

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm.llmapi import (
    KvCacheConfig,
    MambaStateConfig,
    MoeConfig,
    MTPDecodingConfig,
    SchedulingParams,
)

from ....conftest import llm_models_root
from ...accuracy_core import (
    GSM8K,
    LlmapiAccuracyTestHarness,
    assert_kv_cache_reuse_for_llm,
    compute_acceptance_length,
)
from .._env import scoped_env_overrides


class UltraGsm8k(LlmapiAccuracyTestHarness):
    MODEL_NAME = "nvidia/Nemotron-Ultra-V3"
    MODEL_PATH = f"{llm_models_root()}/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4"

    def run_gsm8k(self, *, attention_dp: bool) -> None:
        with (
            scoped_env_overrides({MODELING_V2_VALIDATE_ENV: "1"}) as rank_env,
            LLM(
                self.MODEL_PATH,
                env_overrides=rank_env,
                modeling_v2="require",
                tensor_parallel_size=4,
                moe_expert_parallel_size=4,
                enable_attention_dp=attention_dp,
                moe_config=MoeConfig(backend="CUTEDSL" if attention_dp else "TRTLLM"),
                speculative_config=MTPDecodingConfig(
                    max_draft_len=5, use_rejection_sampling=True, moe_backend="CUTLASS"
                ),
                kv_cache_config=KvCacheConfig(
                    dtype="fp8",
                    use_kv_cache_manager_v2=True,
                    free_gpu_memory_fraction=0.6,
                    enable_block_reuse=attention_dp,
                    mamba_state_config=MambaStateConfig(
                        additional_snapshot_offsets_from_start=[512] if attention_dp else []
                    ),
                    mamba_ssm_cache_dtype="float16",
                    mamba_ssm_stochastic_rounding=True,
                    mamba_ssm_philox_rounds=5,
                ),
                enable_iter_perf_stats=True,
                enable_chunked_prefill=attention_dp,
                prefill_cuda_graph_backend="breakable" if attention_dp else "disabled",
                prefill_capture_num_tokens=[512, 1024] if attention_dp else None,
                max_seq_len=8192,
                max_batch_size=40,
                max_num_tokens=4096,
                trust_remote_code=True,
            ) as llm,
        ):
            GSM8K(self.MODEL_NAME).evaluate(
                llm, extra_evaluator_kwargs=dict(chat_template_kwargs=dict(enable_thinking=False))
            )
            # Acceptance length counts one target token per verification step.
            acceptance = compute_acceptance_length(llm)
            print(f"Ultra MTP5 acceptance length = {acceptance:.6f}")
            assert acceptance > 1.0, "MTP5 did not accept any draft tokens on GSM8K"

            if attention_dp:
                # Pin both requests to the same rank so the second can reuse the Mamba snapshot.
                text = " ".join(str(i) for i in range(1024))
                prompt = llm.tokenizer.encode(text, add_special_tokens=False)[:1024]
                assert len(prompt) == 1024
                assert_kv_cache_reuse_for_llm(
                    llm,
                    prompt,
                    scheduling_params=[
                        SchedulingParams(attention_dp_rank=0, attention_dp_relax=False)
                    ],
                )
