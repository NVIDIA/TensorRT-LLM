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

"""Architecture dispatch of the ``trtllm::fp8_quantize_1x128`` fake.

The real op (cpp/tensorrt_llm/thop/fp8Quantize.cpp) returns the activation scale as a flat, 128-byte
aligned buffer and reshapes it to a ``(ceil(n / 128), m)`` matrix only on the SM100 family
(SM100-SM109). The fake has to return the same layout on every architecture, otherwise the scale
shape seen by ``torch.compile`` and by piecewise CUDA graph capture differs from the one the kernel
produces at run time.
"""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import tensorrt_llm  # noqa: F401
import tensorrt_llm._torch.custom_ops.cpp_custom_ops as cpp_custom_ops
from tensorrt_llm._utils import is_sm_100f

pytestmark = pytest.mark.cpu_only


def _pad_up(x: int, y: int) -> int:
    return (x + y - 1) // y * y


@pytest.mark.parametrize(
    "sm_version, scale_is_matrix",
    [
        (90, False),
        (100, True),
        (103, True),
        (107, True),
        (109, True),
        (110, False),
        (120, False),
        (121, False),
    ],
)
def test_fp8_quantize_1x128_fake_scale_layout(monkeypatch, sm_version, scale_is_matrix):
    # m is not a multiple of 4 and n not a multiple of 128, so the padding is observable.
    m, n = 37, 576
    # is_sm_100f is cached for the device of the machine: evaluate it for the SM version under test.
    monkeypatch.setattr(cpp_custom_ops, "is_sm_100f", lambda: is_sm_100f.__wrapped__(sm_version))

    with FakeTensorMode():
        act_fp8, act_sf = torch.ops.trtllm.fp8_quantize_1x128(
            torch.empty(m, n, dtype=torch.bfloat16)
        )

    num_n_blocks = (n + 127) // 128
    assert act_fp8.shape == (m, n)
    assert act_fp8.dtype == torch.float8_e4m3fn
    assert act_sf.dtype == torch.float32
    if scale_is_matrix:
        assert act_sf.shape == (num_n_blocks, m)
    else:
        assert act_sf.shape == (_pad_up(_pad_up(m, 4) * num_n_blocks * 4, 128) // 4,)
