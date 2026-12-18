# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

import pytest

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels.moe import (
    dep_nvfp4_megamoe as mega,
)

_PAIR = ((2, 1), 16)
_QUAD = ((4, 1), 6)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("pairs", "quads", "reserve"), [(76, 36, 6), (75, 36, None), (76, 30, None)]
)
def test_four_cta_prefill_preserves_active_sms(
    monkeypatch: pytest.MonkeyPatch, pairs: int, quads: int, reserve: int | None
) -> None:
    monkeypatch.delenv("TRTLLM_K31_NV_CTX_MOE_TACTIC", raising=False)
    monkeypatch.setattr(
        mega,
        "_launch_cluster_configuration",
        lambda shape, *_: ({2: pairs, 4: quads}[shape[0]], None, None, None),
    )
    base = replace(mega.select_tactic(8192, 8, 112), shared_expert_clusters=16)
    tactic = mega._four_cta_prefill_tactic(base)
    if reserve is None:
        assert tactic is base
    else:
        assert tactic == replace(base, cluster_shape_mn=(4, 1), shared_expert_clusters=reserve)
        assert 4 * (quads - reserve) == 2 * (pairs - base.shared_expert_clusters)
