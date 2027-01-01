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
"""Single-GPU checks of every source-count specialization of the reduction kernel."""

import pytest
import torch

from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_reduce_scatter import (
    fixed_order_reduce_bf16,
    reference_fixed_order_reduce,
)


@pytest.mark.parametrize("tp", [2, 3, 4, 8])
def test_reduce_kernel(tp: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    torch.manual_seed(tp)
    partials = torch.randn((tp, 5, 8), device="cuda", dtype=torch.bfloat16)[:, :3]
    bias = torch.randn(16, device="cuda", dtype=torch.bfloat16)[::2]
    out = torch.empty((3, 8), device="cuda", dtype=torch.bfloat16)
    for value in (None, bias):
        expected = reference_fixed_order_reduce(partials, value)
        fixed_order_reduce_bf16(partials, value, out)
        assert torch.equal(out, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fixed_order_reduce_bf16(partials, value, out)
        out.zero_()
        graph.replay()
        assert torch.equal(out, expected)
