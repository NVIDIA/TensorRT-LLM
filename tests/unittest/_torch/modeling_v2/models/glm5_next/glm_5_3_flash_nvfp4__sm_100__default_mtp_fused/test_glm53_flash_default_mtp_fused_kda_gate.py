# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM100 MTP-fused target's KDA adapter resolves GLM's effective gate_lower_bound."""

import pytest

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_nvfp4__sm_100__default_mtp_fused.modeling import (  # noqa: E501
    Glm5NextLinearAttention,
)

__extra_import_path__ = [".."]
from _glm5_next_kda_gate import assert_glm5_next_adapter_resolves_gate_lower_bound  # noqa: E402

pytestmark = pytest.mark.cpu_only


def test_mtp_fused_target_adapter_resolves_gate_lower_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_glm5_next_adapter_resolves_gate_lower_bound(Glm5NextLinearAttention, monkeypatch)
