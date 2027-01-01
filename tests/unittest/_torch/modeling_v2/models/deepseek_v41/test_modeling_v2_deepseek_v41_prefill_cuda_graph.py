# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No deepseek_v41 target lets the engine capture a context step as a whole-body prefill CUDA graph.

The engine's prefill graph capture (`prefill_cuda_graph_backend`) reads `supports_prefill_cuda_graph` of the model
body and captures context warm-up steps through its forward when it is true. Every target's context path
(`PrefillTarget`) runs eagerly and asserts it is not captured, so the flag must be false in every layout, also where
stock's rule (decline under attention DP with a decoder replay plan) would allow a capture: attention DP off (tep8), or
bounded replay off. Before, those layouts reported true and a capture would fail engine start.
"""

import importlib

import pytest

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "mod_path",
    [
        "flash_nvfp4__sm_103__dep2.modeling",
        "flash_nvfp4__sm_107__dep2.modeling",
        "flash_nvfp4__sm_103__cep2.modeling",
        "flash_nvfp4__sm_103__dep.modeling",
        "flash_nvfp4__sm_107__dep16.modeling",
        "flash_nvfp4__sm_103__tep8_moe_tp4_ep2.modeling",
        "flash_nvfp4__sm_107__tep16_moe_tp4_ep4.modeling",
        "flash_nvfp4__sm_103__default.attention_dp.core",
        "flash_nvfp4__sm_103__default.attention_tp.core",
        "flash_mxfp4__sm_120__tp4_moe_tp2_ep2.modeling",
    ],
)
def test_no_whole_body_prefill_graph(mod_path):
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

    try:
        module = importlib.import_module(
            f"tensorrt_llm._torch.modeling_v2.models.deepseek_v41.{mod_path}"
        )
    except (
        NoTarget
    ) as error:  # a build without this target's native library; a broken one still fails
        pytest.skip(str(error))
    assert module.ModelingV2Core.supports_prefill_cuda_graph is False
