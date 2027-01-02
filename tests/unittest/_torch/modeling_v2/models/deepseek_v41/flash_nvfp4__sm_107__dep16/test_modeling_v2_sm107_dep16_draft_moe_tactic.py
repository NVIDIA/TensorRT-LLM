# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The draft MoE tactics the SM107 dep16 target honors, on CPU: the one that pins the MegaMoE CuteDSL kernels on the
DSpark draft's MXFP4 experts as loaded; any other draft tactic is declined before weights load."""

import importlib
from types import SimpleNamespace as NS

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, _refuse_unhonored_moe_tactics

pytestmark = pytest.mark.cpu_only

_ARCH = "DeepseekV41ForCausalLM"


def _target():
    return importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_107__dep16.modeling"
    ).ModelingV2DeepseekV41FlashNvfp4Sm107Dep16


def _config(draft_moe_tactic):
    return NS(
        moe_tactic=None,
        spec_config=NS(moe_tactic=draft_moe_tactic),
        quant_config=None,
        quant_config_dict=None,
    )


@pytest.mark.parametrize(
    "tactic",
    [None, "mega_moe_mxf8f6f4", "trtllm.cutedsl.mega_moe_mxf8f6f4.w4a8_mxfp4_mxfp8"],
)
def test_the_mxfp4_megamoe_draft_tactic_is_honored(tactic):
    _refuse_unhonored_moe_tactics(_config(tactic), _target(), _ARCH)


@pytest.mark.parametrize("tactic", ["deepgemm.mega_moe", "cutedsl.mega_moe", "trtllm_gen"])
def test_other_draft_tactics_are_declined(tactic):
    with pytest.raises(NoTarget, match="speculative_config.moe_tactic"):
        _refuse_unhonored_moe_tactics(_config(tactic), _target(), _ARCH)
