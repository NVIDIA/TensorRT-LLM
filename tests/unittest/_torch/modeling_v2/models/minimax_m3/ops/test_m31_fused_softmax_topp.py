# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused softmax/top-p op in a build without the family library."""

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m31_fused_softmax_topp as fused

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def no_family_library(monkeypatch):
    def missing():
        raise NoTarget("no family library in this build")

    monkeypatch.setattr(fused, "family_ops", missing)
    monkeypatch.setattr(fused, "_STATE", {})
    return fused


def test_a_build_without_the_family_library_has_no_op(no_family_library):
    assert no_family_library.fused_softmax_topp_op() is None
    assert no_family_library.prebuild() is None
