# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.3-Flash targets build a config that lists fewer layers than the checkpoint.

A layer-wise benchmark cuts ``num_hidden_layers`` and the per-layer lists but leaves the index
lists of ``linear_attn_config`` (``kda_layers``, ``full_attn_layers``) as the checkpoint states
them; the schedule checks compare only the indices below ``num_hidden_layers``.
"""

import pytest
from transformers import PretrainedConfig

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.schedule import (  # noqa: E501
    LayerSchedule,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_nvfp4__sm_100__default import (
    modeling as sm100_default,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_nvfp4__sm_100__default_mtp_fused import (  # noqa: E501
    modeling as sm100_mtp_fused,
)

pytestmark = pytest.mark.cpu_only

# GLM-5.3-Flash: 45 layers, a sparse-attention layer every fourth (3, 7, ..., 43), dense MLP in 0-2.
_LAYERS = 45
_SPARSE = tuple(range(3, _LAYERS, 4))
_KDA = tuple(i for i in range(_LAYERS) if i not in _SPARSE)


def _text(num_layers: int, kda_layers=_KDA, full_attn_layers=_SPARSE) -> PretrainedConfig:
    """The text config cut to its first ``num_layers``, the index lists left as the checkpoint has them."""
    return PretrainedConfig(
        model_type="glm5_next_text",
        num_hidden_layers=num_layers,
        layer_types=[
            "deepseek_sparse_attention" if i in _SPARSE else "linear_attention"
            for i in range(num_layers)
        ],
        mlp_layer_types=["dense" if i < 3 else "sparse" for i in range(num_layers)],
        first_k_dense_replace=3,
        linear_attn_config={
            "kda_layers": list(kda_layers),
            "full_attn_layers": list(full_attn_layers),
        },
    )


_RESOLVERS = {
    "sm100_default": sm100_default.resolve_glm5_next_schedule,
    "sm100_mtp_fused": sm100_mtp_fused.resolve_glm5_next_schedule,
    "fp8_tp4": LayerSchedule.from_text_config,
}


@pytest.mark.parametrize("resolve", _RESOLVERS.values(), ids=_RESOLVERS.keys())
@pytest.mark.parametrize("num_layers", [_LAYERS, 4])
def test_the_schedule_of_a_layer_prefix_resolves(resolve, num_layers):
    schedule = resolve(_text(num_layers))
    assert len(schedule.attention) == num_layers


@pytest.mark.parametrize("resolve", _RESOLVERS.values(), ids=_RESOLVERS.keys())
def test_an_index_list_that_disagrees_below_the_prefix_still_raises(resolve):
    # Layer 2 listed as sparse attention, layer 3 as KDA: wrong within the 4 layers built.
    kda = [0, 1, 3, *(i for i in _KDA if i > 3)]
    with pytest.raises(ValueError, match="kda_layers disagrees with layer_types"):
        resolve(_text(4, kda_layers=kda))
