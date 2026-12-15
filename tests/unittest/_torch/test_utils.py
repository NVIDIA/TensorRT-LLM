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

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm import _utils
from tensorrt_llm._torch.utils import is_torch_compiling, torch_compiling

pytestmark = pytest.mark.cpu_only


def test_alltoall_helix_fake_preserves_each_group_shape() -> None:
    first = torch.empty(2, 3, device="meta")
    second = torch.empty(4, device="meta", dtype=torch.int32)
    outputs = torch.ops.trtllm.alltoall_helix([first, first, second, second], [0, 1], 2)
    assert [(t.shape, t.dtype) for t in outputs] == [
        ((2, 2, 3), first.dtype),
        ((2, 4), second.dtype),
    ]


@pytest.mark.parametrize(
    "torch_c, expected",
    [
        (
            SimpleNamespace(
                _PYBIND11_COMPILER_TYPE="_gcc",
                _PYBIND11_STDLIB="_libstdcpp",
                _PYBIND11_BUILD_ABI="_cxxabi1011",
            ),
            "_gcc_libstdcpp_cxxabi1011",
        ),
        (
            SimpleNamespace(_PYBIND11_COMPILER_TYPE="_gcc"),
            "system_libstdcpp_gxx_abi_1xxx_use_cxx11_abi_1",
        ),
        (SimpleNamespace(), "system_libstdcpp_gxx_abi_1xxx_use_cxx11_abi_1"),
    ],
)
def test_torch_pybind11_abi(monkeypatch, torch_c, expected):
    monkeypatch.setattr(_utils, "TORCH_PYBIND11_ABI", None)
    monkeypatch.setattr(
        _utils, "torch", SimpleNamespace(_C=torch_c, compiled_with_cxx11_abi=lambda: True)
    )
    assert _utils.torch_pybind11_abi() == expected


def test_torch_compiling_restores_flag_after_exception() -> None:
    with torch_compiling(False):
        with pytest.raises(RuntimeError), torch_compiling(True):
            raise RuntimeError
        assert not is_torch_compiling()
