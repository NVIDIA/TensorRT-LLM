# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A construction of the MiniMax-M3.1-Flash sm_103 DEP ModelCore that fails after preparing its MegaMoE kernel class
puts the stock class back only when it set that class, and raises the original error. CPU only."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        modeling,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


class _BaseConstructionFailed(Exception):
    pass


class _MegaMoeArea:
    """The MegaMoE area's process-wide kernel class: prepared or stock."""

    def __init__(self, prepared: bool):
        self.installed = prepared
        self.prepare_calls = 0

    def prepared(self) -> bool:
        return self.installed

    def prepare(self, plan) -> None:
        self.prepare_calls += 1
        self.installed = True

    def release(self) -> None:
        self.installed = False


@pytest.mark.parametrize("prepared_before", [False, True], ids=["set-here", "set-earlier"])
def test_failed_construction_releases_only_the_kernel_class_it_set(monkeypatch, prepared_before):
    area = _MegaMoeArea(prepared_before)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 3))
    monkeypatch.setattr(modeling, "deployment_mismatch", lambda *args: None)
    monkeypatch.setattr(modeling, "megamoe_cap_refusal", lambda *args: None)
    plan = SimpleNamespace(megamoe_per_rank_cap=64)
    monkeypatch.setattr(modeling, "DepPlan", SimpleNamespace(from_model_config=lambda config: plan))
    monkeypatch.setattr(
        modeling, "get_text_config", lambda config: SimpleNamespace(num_experts_per_tok=8)
    )
    monkeypatch.setattr(modeling, "_megamoe", area)
    monkeypatch.setattr(modeling, "_AREAS", (("megamoe", area),))

    def base_init(self, model_config):
        raise _BaseConstructionFailed

    monkeypatch.setattr(modeling.MiniMaxM3VLForConditionalGeneration, "__init__", base_init)
    model_config = SimpleNamespace(
        mapping=None,
        moe_backend=None,
        spec_config=None,
        quant_config=None,
        sparse_attention_config=None,
        pretrained_config=None,
    )
    with pytest.raises(_BaseConstructionFailed):
        modeling.ModelingV2MiniMaxM31FlashNvfp4Sm103Dep(model_config)
    assert area.prepare_calls == 1
    # Set by this construction: released. Set by an earlier one: kept for it.
    assert area.installed is prepared_before
