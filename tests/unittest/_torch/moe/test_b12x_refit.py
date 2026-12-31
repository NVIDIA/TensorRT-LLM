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
"""In-place refit of the FlashInfer b12x wrapper, with the real kernels."""

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe.b12x_refit import can_refit_in_place, refit_in_place
from tensorrt_llm._utils import is_sm_120f

NUM_EXPERTS, TOP_K, HIDDEN, NUM_TOKENS = 4, 2, 256, 8


def _weights(quant_mode: str, intermediate: int, seed: int) -> dict[str, torch.Tensor | None]:
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

    gen = torch.Generator(device="cuda").manual_seed(seed)

    def fp4(rows: int, cols: int) -> torch.Tensor:
        shape = (NUM_EXPERTS, rows, cols // 2)
        return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=gen)

    def block_scale(rows: int, cols: int) -> torch.Tensor:
        scale = torch.rand(NUM_EXPERTS, rows, cols // 16, device="cuda", generator=gen) + 0.25
        return convert_sf_to_mma_layout(
            scale.to(torch.float8_e4m3fn), m=rows, k=cols, num_groups=NUM_EXPERTS
        )

    def alpha() -> torch.Tensor:
        base = 0.01 if quant_mode == "w4a16" else 32.0
        return base * (1 + torch.rand(NUM_EXPERTS, device="cuda", generator=gen))

    w2_alpha = alpha()
    return dict(
        w1_weight=fp4(2 * intermediate, HIDDEN),
        w1_weight_sf=block_scale(2 * intermediate, HIDDEN),
        w1_alpha=alpha(),
        w2_weight=fp4(HIDDEN, intermediate),
        w2_weight_sf=block_scale(HIDDEN, intermediate),
        w2_alpha=w2_alpha,
        fc2_input_scale=None if quant_mode == "w4a16" else w2_alpha.clone(),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_120f(), reason="The b12x kernels need SM120 or SM121"
)
@pytest.mark.parametrize(
    "quant_mode,intermediate",
    [
        ("w4a16", 256),
        # FlashInfer pads these sizes and keeps the padded copies. It makes the
        # copies for 192 only at the first run.
        ("nvfp4", 128),
        ("nvfp4", 192),
    ],
)
@torch.inference_mode()
def test_captured_graph_uses_the_refitted_weights(quant_mode: str, intermediate: int) -> None:
    from flashinfer import B12xMoEWrapper

    gen = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(NUM_TOKENS, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
    experts = torch.arange(NUM_TOKENS * TOP_K, device="cuda", dtype=torch.int32) % NUM_EXPERTS
    inputs = dict(
        x=x,
        token_selected_experts=experts.view(NUM_TOKENS, TOP_K),
        token_final_scales=torch.full((NUM_TOKENS, TOP_K), 0.5, device="cuda"),
    )

    def wrapper() -> B12xMoEWrapper:
        return B12xMoEWrapper(
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            hidden_size=HIDDEN,
            intermediate_size=intermediate,
            use_cuda_graph=True,
            max_num_tokens=NUM_TOKENS,
            activation="silu",
            quant_mode=quant_mode,
        )

    new = _weights(quant_mode, intermediate, seed=1)
    expected = wrapper().run(**inputs, **new).clone()

    layer, live = wrapper(), _weights(quant_mode, intermediate, seed=0)
    old_output = layer.run(**inputs, **live).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = layer.run(**inputs, **live)

    assert not can_refit_in_place(live, new)
    # A refit writes the FP4 weights into the module parameters.
    for name in ("w1_weight", "w2_weight"):
        live[name].copy_(new[name])
        new[name] = live[name]
    assert can_refit_in_place(live, new)
    refit_in_place(layer, live, new)
    graph.replay()

    assert torch.isfinite(expected).all() and not torch.equal(old_output, expected)
    assert torch.equal(graph_output, expected)
    assert torch.equal(layer.run(**inputs, **live), expected)
