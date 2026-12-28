# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM100 MTP-fused target's schedule accepts a layer prefix whose index lists remain full-checkpoint."""

import pytest

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_nvfp4__sm_100__default_mtp_fused.modeling import (  # noqa: E501
    resolve_glm5_next_schedule,
)

__extra_import_path__ = [".."]
from _glm5_next_layer_prefix import (  # noqa: E402
    LAYERS,
    assert_disagreeing_prefix_raises,
    assert_schedule_resolves,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("num_layers", [LAYERS, 4])
def test_the_schedule_of_a_layer_prefix_resolves(num_layers):
    assert_schedule_resolves(resolve_glm5_next_schedule, num_layers)


def test_an_index_list_that_disagrees_below_the_prefix_still_raises():
    assert_disagreeing_prefix_raises(resolve_glm5_next_schedule)
