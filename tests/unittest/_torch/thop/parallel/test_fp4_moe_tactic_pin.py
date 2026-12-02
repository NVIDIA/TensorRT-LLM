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

import pytest

from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import \
    _parse_fp4_moe_tactic_pin


def test_parse_pin_spec():
    assert _parse_fp4_moe_tactic_pin("1024-2047=128,4;4096-6655=128,5") == (
        (1024, 2047, 128, 4), (4096, 6655, 128, 5))
    assert _parse_fp4_moe_tactic_pin("") == ()


@pytest.mark.parametrize("spec", ["1-2", "5-1=128,4", "1-9=128,4;5-12=128,5"])
def test_parse_pin_spec_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        _parse_fp4_moe_tactic_pin(spec)
