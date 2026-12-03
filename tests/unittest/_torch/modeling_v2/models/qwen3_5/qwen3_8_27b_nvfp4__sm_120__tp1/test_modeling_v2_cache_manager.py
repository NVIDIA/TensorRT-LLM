# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8-27B-NVFP4 target's KV cache manager (`cache_manager.py`), on the CPU."""

import pytest
import torch
from _torch.modeling_v2.models.qwen3_5._qwen38_configs import (
    _llm_args,
    _model_config,
    _qwen38_config,
)

from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _on_sm120(monkeypatch):
    """Route as if this were an RTX PRO 6000 Blackwell, wherever the test runs."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 0))


def test_claimed_target_declares_a_manager_without_inforward_snapshots():
    """The target's prefill writes only each chunk's final state, so its cache manager must
    not plan in-forward snapshots (the scheduler then cuts a prompt at the snapshot)."""
    from tensorrt_llm._torch.modules.fla.cache_manager import Qwen35HybridCacheManager

    target = modeling_v2_resolve(_model_config(_qwen38_config()), _llm_args("require"))
    manager_cls = target.runtime_hooks.fget(None).kv_cache_manager_cls
    assert issubclass(manager_cls, Qwen35HybridCacheManager)
    assert manager_cls._supports_inforward_snapshot is False
