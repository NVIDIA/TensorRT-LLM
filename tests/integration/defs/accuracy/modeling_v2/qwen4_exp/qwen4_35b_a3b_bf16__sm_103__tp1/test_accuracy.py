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
"""Whole-model gates for the qwen4_exp modeling_v2 target qwen4_35b_a3b_bf16__sm_103__tp1.

``TestModelingV2Qwen435bA3bBf16Sm103Tp1``: Qwen4-35B-A3B, the checkpoint's BF16 weights as
stored, on one sm_103 GPU (GB300 or B300): GSM8K without speculation, and with one-model MTP
at draft depth 1 and 3 over the checkpoint's one MTP layer.

Every test passes ``modeling_v2="require"``: under ``"auto"`` a configuration that missed the
target's routing would fall back to the built-in model, pass, and report the built-in's
numbers as the target's.
"""

import pytest
import torch

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig, MTPDecodingConfig

from .....conftest import llm_models_root
from ....accuracy_core import GSM8K, LlmapiAccuracyTestHarness

# Read only where a GPU is present, so the module collects on a CPU-only node.
_GPU = divmod(get_sm_version(), 10) if torch.cuda.is_available() else None

skip_unless_sm_103 = pytest.mark.skipif(
    _GPU != archs.SM_103, reason="the target runs Qwen4-35B-A3B (BF16) on sm_103 only"
)


@skip_unless_sm_103
class TestModelingV2Qwen435bA3bBf16Sm103Tp1(LlmapiAccuracyTestHarness):
    """qwen4_35b_a3b_bf16 / sm_103 / tp1: one rank, without speculation and with MTP."""

    # References are keyed by the model name; the checkpoint carries no quantization, and the
    # MTP row by the speculative mode as well.
    MODEL_NAME = "Qwen/Qwen4-35B-A3B"
    MODEL_PATH = f"{llm_models_root()}/qwen4_35b_a3b_bf16"

    # The engine the GSM8K references were measured with (trtllm-eval's default few-shot
    # protocol, so the harness's GSM8K defaults). Block reuse and chunked prefill are off: the
    # target runs neither (its `check_deployment` declines both). KV cache manager V2 otherwise
    # sizes a host tier from the node's free memory; 8 GiB bounds it. CUDA graphs are padded up
    # to the batch bound. The recurrent-state cache dtype is left at `auto`, which resolves to
    # the bf16 state the target keeps; the tokenizer is the checkpoint's own code.
    KV_CACHE = KvCacheConfig(enable_block_reuse=False, host_cache_size=8 << 30)

    ENGINE = dict(
        max_seq_len=5120,
        max_batch_size=64,
        enable_chunked_prefill=False,
        kv_cache_config=KV_CACHE,
        cuda_graph_config=CudaGraphConfig(enable_padding=True, max_batch_size=64),
        trust_remote_code=True,
    )

    # One-model MTP-Eagle over the checkpoint's one MTP layer: one draft, and the layer
    # replayed for three; the draft depths the target runs.
    MTP1 = MTPDecodingConfig(max_draft_len=1)
    MTP3 = MTPDecodingConfig(max_draft_len=3)

    def _gsm8k(self, speculative_config=None) -> None:
        with LLM(
            self.MODEL_PATH,
            **self.ENGINE,
            speculative_config=speculative_config,
            modeling_v2="require",
        ) as llm:
            GSM8K(self.MODEL_NAME).evaluate(llm)

    def test_tp1_gsm8k(self):
        """The text model without speculation, against the gsm8k anchor."""
        self._gsm8k()

    def test_tp1_mtp1_gsm8k(self):
        """One draft per step, against the MTP row of references/gsm8k.yaml."""
        self._gsm8k(self.MTP1)

    def test_tp1_mtp3_gsm8k(self):
        """Three drafts per step (the verify step's four rows per request), against the MTP row.

        The row was measured at one draft; greedy verification keeps the emitted tokens the
        target model's, so the draft depth does not move the score.
        """
        self._gsm8k(self.MTP3)
