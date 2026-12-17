# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""kimi_k3_mxfp4__sm_107__dep16: the FGS switch routing passes at load, and the class contract (opt-in under
``modeling_v2``, one Target per kind of step, no model defaults)."""

from __future__ import annotations

import dataclasses
import importlib
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_only

_MODULE = "tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.modeling"


@pytest.fixture(scope="module")
def modeling():
    return importlib.import_module(_MODULE)


@pytest.mark.parametrize("routed, fgs", [(None, True), (True, True), (False, False)])
def test_the_fgs_switch_comes_from_routing(modeling, routed, fgs):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl import routing

    extra_attrs = {} if routed is None else {routing.KIMI_K3_FGS_EXTRA_ATTR: routed}
    constants = modeling.resolve_constants(SimpleNamespace(extra_attrs=extra_attrs))
    assert constants == dataclasses.replace(modeling.CONSTANTS, fgs=fgs)


def test_class_contract(modeling):
    from tensorrt_llm._torch.modeling_v2._router_index import _V2_DISABLED_BY_DEFAULT

    cls = modeling.ModelingV2KimiK3Mxfp4Sm107Dep16
    assert cls in _V2_DISABLED_BY_DEFAULT
    assert cls.step_targets == (modeling.PrefillTarget, modeling.DecodeTarget)
    # The loader applies the built-in class's model defaults before it routes, so a ModelCore's would never run.
    assert not hasattr(cls, "get_model_defaults")
