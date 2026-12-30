# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole-model tests of the modeling_v2 target mistral_large_4_nvfp4__sm_10x__default.

Generated and maintained by the trtllm_modeling_v2 agent flow from its spec (`verification`)
during a run, with e2e_cases.yaml beside it. Once delivered into the tree, maintain as ordinary
test data.
"""

import pytest

from ....accuracy_core import LlmapiAccuracyTestHarness
from ..._e2e import load_cases, run_case


class TestModelingV2MistralLarge4Nvfp4Sm10xDefault(LlmapiAccuracyTestHarness):
    @pytest.mark.parametrize("case", load_cases(__file__))
    def test_e2e(self, case):
        run_case(case)
