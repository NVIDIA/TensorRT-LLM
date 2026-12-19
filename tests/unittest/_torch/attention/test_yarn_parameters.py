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

import math
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.attention.qk_norm_attention import compute_yarn_parameters


@pytest.mark.cpu_only
@pytest.mark.parametrize("factor, expected", [(4.0, 4.0), (None, 2.0)])
def test_yarn_factor_precedence(factor, expected):
    config = SimpleNamespace(rope_theta=10000.0,
                             hidden_size=4096,
                             num_attention_heads=32,
                             max_position_embeddings=65536,
                             rope_scaling={
                                 "rope_type": "yarn",
                                 "original_max_position_embeddings": 32768,
                                 "factor": factor,
                             })

    actual, _, _, attention_factor = compute_yarn_parameters(config)

    assert actual == expected
    assert attention_factor == pytest.approx(1.0 + 0.1 * math.log(expected))
