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
(`RuntimeHooks.kv_cache_manager_cls`) while its model class declares no recurrent
state, which the attention-only or MLA branch then builds. V1 managers do not read it
and are not given it.

Each case also checks which branch built the manager, from the shape of the call, so a
patch that stops applying cannot silently test another branch.
"""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

import tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.legacy as legacy
from tensorrt_llm._torch.pyexecutor import _util
from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
    CppMambaHybridCacheManager,
    MambaHybridCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import MambaStateLayout
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, KVCacheManager
from tensorrt_llm._torch.recurrent_state_spec import recurrent_state_spec_from_mamba_params
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

#: The branches of `_create_kv_cache_manager`: the one for a model class that declares
#: recurrent state, the MLA one and the attention-only one.
_BRANCHES = ("recurrent", "mla", "attention")
_ATTENTION_BRANCHES = ("mla", "attention")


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

    The recurrent branch passes keyword arguments alone, with the recurrent-state geometry:
    `state_layout` for a V2 manager, `mamba_d_state` and its siblings for a V1 one. The
    other branches pass the cache config and type positionally; the MLA branch builds a
    key-only cache.
    """
    if not manager.args:
        if isinstance(manager, MambaHybridCacheManagerV2):
            assert isinstance(manager.kwargs.get("state_layout"), MambaStateLayout)
        else:
            assert "mamba_d_state" in manager.kwargs
        return "recurrent"
    assert len(manager.args) == 2
    return "mla" if manager.args[1] == CacheTypeCpp.SELFKONLY else "attention"


def _legacy_arguments(
    manager_cls: type,
    config: object,
    quant_config: object,
    mamba_params: MambaKVCacheParams,
    model: object,
    *,
    num_kv_heads: int,
    head_dim: int,
) -> tuple:
    """A V1 hybrid manager's attention geometry, with no family arguments."""
    return CacheTypeCpp.SELF, num_kv_heads, head_dim, {}


def _build(monkeypatch: pytest.MonkeyPatch, branch: str, manager_cls: type, is_disagg: bool) -> Any:
    """Build `manager_cls` through the branch of `_create_kv_cache_manager` named `branch`."""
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
    # The recurrent branch is taken for a model class that declares recurrent state.
    declaration = (
        recurrent_state_spec_from_mamba_params(mamba_params, conv_sections="x_b_c")
        if branch == "recurrent"
        else None
    )
    monkeypatch.setattr(
        _util, "get_model_config_recurrent_state_spec", lambda config, **kwargs: declaration
    )
    monkeypatch.setattr(_util, "is_mla", lambda config: branch == "mla")
    monkeypatch.setattr(
        _util, "extract_mamba_kv_cache_params", lambda *args, **kwargs: mamba_params
    )
    # `legacy.py` takes a V1 hybrid manager's family arguments from the family predicates.
    monkeypatch.setattr(legacy, "legacy_recurrent_manager_arguments", _legacy_arguments)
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
        mapping=Mapping(),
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
@pytest.mark.parametrize("branch", _BRANCHES)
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


@pytest.mark.post_merge
@pytest.mark.parametrize(
    "branch, manager_cls",
    [("recurrent", CppMambaHybridCacheManager)]
    + [(branch, KVCacheManager) for branch in _ATTENTION_BRANCHES],
)
def test_a_v1_manager_gets_no_is_disagg(
    monkeypatch: pytest.MonkeyPatch, branch: str, manager_cls: type
) -> None:
    manager = _build(monkeypatch, branch, _capturing(manager_cls), True)
    assert "is_disagg" not in manager.kwargs
