# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's KDA verify reads the cache manager's replay mode the way the other K3.1 targets do.

The cache manager reports the verify mode through ``kda_verify_mode`` (``KDAVerifyMode.FUSED_REPLAY`` for the
replay layer caches). A check on the removed ``has_kda_replay_caches`` property is always false, so the first KDA
layer of a DFlash2 generation step would assert and the replay convolution windows would never be reseeded.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

# Stand-in modules on CPU tensors: no GPU runs it.
pytestmark = pytest.mark.cpu_only

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    modeling,
)
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (  # noqa: E402
    KDAReplayLayerCache,
    KDAVerifyMode,
)


def _replay_cache() -> KDAReplayLayerCache:
    q, k, v = torch.empty(0), torch.empty(0), torch.empty(0)
    return KDAReplayLayerCache(
        conv=torch.empty(0), temporal=torch.empty(0), kda_conv_q=q, kda_conv_k=k, kda_conv_v=v
    )


def test_replay_layer_cache_is_fused_replay() -> None:
    assert _replay_cache().kda_verify_mode is KDAVerifyMode.FUSED_REPLAY


def test_verify_rows_accepts_the_replay_cache() -> None:
    layer = SimpleNamespace(_qkvg_proj_weight=torch.empty(1))
    num_generations, view, total = modeling.K31KDALinearAttention._verify_rows(
        layer, torch.zeros(6, 8), 3, _replay_cache()
    )
    assert num_generations == 2
    assert tuple(view.shape) == (2, 3, 8)
    assert total == 6


@pytest.mark.parametrize(
    "cache", [None, SimpleNamespace(kda_verify_mode=KDAVerifyMode.INTERMEDIATE)]
)
def test_verify_rows_refuses_a_cache_without_replay(cache) -> None:
    layer = SimpleNamespace(_qkvg_proj_weight=torch.empty(1))
    with pytest.raises(AssertionError, match="replay caches"):
        modeling.K31KDALinearAttention._verify_rows(layer, torch.zeros(6, 8), 3, cache)


def test_sync_reseeds_the_replay_conv_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    monkeypatch.setattr(modeling, "copy_kda_replay_conv_window", lambda *args: seen.append(args))
    cache = _replay_cache()
    pool, slots = object(), torch.tensor([3, 5])
    modeling.K31KDALinearAttention._sync_kda_replay_conv_window(
        SimpleNamespace(), cache, slots, pool
    )
    assert len(seen) == 1
    got_pool, q, k, v, got_slots = seen[0]
    assert got_pool is pool and got_slots is slots
    assert (q, k, v) == (cache.kda_conv_q, cache.kda_conv_k, cache.kda_conv_v)


def test_sync_skips_a_cache_without_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    monkeypatch.setattr(modeling, "copy_kda_replay_conv_window", lambda *args: seen.append(args))
    plain = SimpleNamespace(kda_verify_mode=KDAVerifyMode.INTERMEDIATE)
    modeling.K31KDALinearAttention._sync_kda_replay_conv_window(
        SimpleNamespace(), plain, None, None
    )
    modeling.K31KDALinearAttention._sync_kda_replay_conv_window(SimpleNamespace(), None, None, None)
    assert seen == []
