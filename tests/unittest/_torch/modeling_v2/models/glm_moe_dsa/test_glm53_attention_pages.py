# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_3.attention import _pool_rows


@pytest.mark.cpu_only
@pytest.mark.parametrize("index_scale", [1, 5])
def test_tp_draft_uses_reserved_latent_page(index_scale):
    # Positions 63 and 64 straddle the prefix page and the reserved draft page.
    md = SimpleNamespace(
        in_mtp_draft_loop=True,
        kv_cache_manager=SimpleNamespace(indexer_k_cache_page_scale=index_scale),
        block_table=torch.tensor([[7, -1]]),
        indexer_k_cache_block_offsets=torch.tensor([[7, 4]]) * index_scale,
    )
    positions = torch.tensor([63, 64])
    assert _pool_rows(md, positions, 3, 2).tolist() == [1535, 896]
    assert _pool_rows(md, positions[None, :], 3, 2).tolist() == [[1535, 896]]
    md.in_mtp_draft_loop = False
    assert _pool_rows(md, positions[:1], 3, 2).tolist() == [1535]
