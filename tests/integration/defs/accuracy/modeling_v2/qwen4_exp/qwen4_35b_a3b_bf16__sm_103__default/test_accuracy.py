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
"""Accuracy test of the qwen4_exp ModelCore qwen4_35b_a3b_bf16__sm_103__default.

``TestModelingV2Qwen435bA3bBf16Sm103Default``: Qwen4-35B-A3B with the checkpoint's BF16
weights as stored, on sm_103 GPUs. One deployment runs GSM8K with its acceptance length,
MMMU, and video on the curated BF16 configuration's engine (``.._qwen4_35b_a3b``).
"""

from ....accuracy_core import LlmapiAccuracyTestHarness
from .._qwen4_35b_a3b import (
    BF16_PATH,
    MODEL_NAME,
    curated_engine,
    deferred_checks,
    gsm8k,
    launch,
    mmmu,
    skip_unless_sm_103,
    video,
)


@skip_unless_sm_103
class TestModelingV2Qwen435bA3bBf16Sm103Default(LlmapiAccuracyTestHarness):
    """qwen4_35b_a3b_bf16 / sm_103 / default: tp1 deployment."""

    MODEL_NAME = MODEL_NAME
    MODEL_PATH = BF16_PATH
    ACCEPTANCE_TP1 = "ModelingV2Qwen435bA3bBf16Sm103Default::tp1_mtp3"

    def test_tp1_mtp3_gsm8k_mmmu(self):
        """The BF16 deployment, qwen4-35b-a3b-bf16.yaml, on one GPU.

        Three MTP drafts; each prompt prefilled whole (up to 32768 tokens a step) without block
        reuse; bf16 K/V and recurrent state. GSM8K with its acceptance length, then MMMU and one
        video request (the vision tower on images and on video frames).
        """
        engine = curated_engine("qwen4-35b-a3b-bf16.yaml")
        with deferred_checks("bf16 tp1 mtp3") as check, launch(self.MODEL_PATH, engine) as llm:
            assert llm.args.quant_config.quant_algo is None
            gsm8k(check, llm, "bf16 tp1 mtp3", self.ACCEPTANCE_TP1)
            mmmu(check, llm, "bf16 tp1 mtp3")
            video(check, llm, "bf16 tp1 mtp3")
