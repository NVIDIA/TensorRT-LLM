# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""`_create_kv_cache_manager` passes `is_disagg` once to every V2 manager it builds.

It is one of the keyword arguments every branch gives a V2 manager, so it also reaches
a `MambaHybridCacheManagerV2` subclass that a model declares
(`RuntimeHooks.kv_cache_manager_cls`) for a configuration the family predicates do not
mark as hybrid, which the attention-only or MLA branch then builds. V1 managers do not
read it and are not given it.

Each case also checks which branch built the manager, from the shape of the call, so a
predicate patch that stops applying cannot silently test another branch.
"""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse import glm_kpool
from tensorrt_llm._torch.pyexecutor import _util
from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
    CppMambaHybridCacheManager,
    MambaHybridCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, KVCacheManager
from tensorrt_llm.llmapi.llm_args import KvCacheConfig

pytestmark = pytest.mark.cpu_only

#: The predicate of `_util` that selects each branch of `_create_kv_cache_manager`.
_BRANCH_PREDICATES = {
    "kda": "is_kimi_linear",
    "glm5_next": None,  # `config_utils.is_glm5_next`, in the KDA branch
    "mla": "is_mla",
    "mamba2": "is_nemotron_hybrid",
    "gdn": "is_qwen3_hybrid",
    "attention": None,
}
_HYBRID_BRANCHES = ("kda", "mamba2", "gdn")
_ATTENTION_BRANCHES = ("attention", "mla")
#: A hybrid branch's family, from the conv-state layout (V2) or model type (V1) it passes.
_HYBRID_FAMILY = {"x_b_c": "mamba2", "nemotron_hybrid": "mamba2", "qwen3_next": "gdn"}


def _capturing(manager_cls: type) -> type:
    """A subclass of `manager_cls` that records its arguments instead of building a cache."""

    class Capturing(manager_cls):
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.args = args
            self.kwargs = kwargs

    Capturing.__name__ = Capturing.__qualname__ = f"Capturing{manager_cls.__name__}"
    return Capturing


def _branch_of(manager: Any) -> str:
    """The branch that built `manager`, from its call.

    The hybrid branches pass the recurrent-state geometry positionally before the cache
    config and type, the others only the config and type. The KDA and MLA branches build a
    key-only cache.
    """
    key_only = manager.args[-1] == CacheTypeCpp.SELFKONLY
    if len(manager.args) == 2:
        return "mla" if key_only else "attention"
    if key_only:
        return "glm5_next" if "index_state_dim" in manager.kwargs else "kda"
    return _HYBRID_FAMILY.get(
        manager.kwargs.get("model_type") or manager.kwargs.get("conv_state_layout"), "gdn"
    )


def _build(monkeypatch: pytest.MonkeyPatch, branch: str, manager_cls: type, is_disagg: bool) -> Any:
    """Build `manager_cls` through the branch of `_create_kv_cache_manager` named `branch`."""
    predicates = (
        "is_kimi_linear",
        "is_mla",
        "is_nemotron_hybrid",
        "is_qwen3_hybrid",
        "is_qwen4_exp",
    )
    for name in predicates:
        monkeypatch.setattr(_util, name, lambda config: False)
    monkeypatch.setattr(_util.config_utils, "is_glm5_next", lambda config: branch == "glm5_next")
    if branch == "glm5_next":
        monkeypatch.setattr(_util.config_utils, "unwrap_glm5_next_text_config", lambda c: c)
        monkeypatch.setattr(glm_kpool, "glm_kpool_index_state_dim", lambda model_config: 16)
    if _BRANCH_PREDICATES[branch] is not None:
        monkeypatch.setattr(_util, _BRANCH_PREDICATES[branch], lambda config: True)
    mamba_params = MambaKVCacheParams(
        state_size=16,
        conv_kernel=4,
        num_heads=4,
        n_groups=1,
        head_dim=8,
        mamba_layer_mask=[True, False],
        target_full_attention_layer_mask=[False, True],
        num_mamba_layers=1,
        num_draft_layers=0,
        dtype=torch.bfloat16,
        mamba_ssm_cache_dtype=torch.bfloat16,
    )
    monkeypatch.setattr(
        _util, "extract_mamba_kv_cache_params", lambda *args, **kwargs: mamba_params
    )
    pretrained_config = SimpleNamespace(
        vocab_size=1024,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=2,
        kv_lora_rank=32,
        qk_rope_head_dim=16,
    )
    manager = _util._create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=manager_cls,
        mapping=SimpleNamespace(enable_attention_dp=False),
        kv_cache_config=KvCacheConfig(),
        tokens_per_block=32,
        max_seq_len=256,
        max_batch_size=2,
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=256,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=SimpleNamespace(pretrained_config=pretrained_config, quant_config=None),
        dtype=torch.bfloat16,
        is_draft=False,
        is_disagg=is_disagg,
    )
    assert _branch_of(manager) == branch
    return manager


@pytest.mark.parametrize("is_disagg", [True, False])
@pytest.mark.parametrize("branch", list(_BRANCH_PREDICATES))
def test_a_hybrid_v2_manager_gets_is_disagg_once(
    monkeypatch: pytest.MonkeyPatch, branch: str, is_disagg: bool
) -> None:
    manager = _build(monkeypatch, branch, _capturing(MambaHybridCacheManagerV2), is_disagg)
    assert manager.kwargs["is_disagg"] is is_disagg


@pytest.mark.parametrize("branch", _ATTENTION_BRANCHES)
def test_an_attention_v2_manager_gets_is_disagg(
    monkeypatch: pytest.MonkeyPatch, branch: str
) -> None:
    manager = _build(monkeypatch, branch, _capturing(KVCacheManagerV2), True)
    assert manager.kwargs["is_disagg"] is True


@pytest.mark.parametrize(
    "branch, manager_cls",
    [(branch, CppMambaHybridCacheManager) for branch in _HYBRID_BRANCHES]
    + [(branch, KVCacheManager) for branch in _ATTENTION_BRANCHES],
)
def test_a_v1_manager_gets_no_is_disagg(
    monkeypatch: pytest.MonkeyPatch, branch: str, manager_cls: type
) -> None:
    manager = _build(monkeypatch, branch, _capturing(manager_cls), True)
    assert "is_disagg" not in manager.kwargs
