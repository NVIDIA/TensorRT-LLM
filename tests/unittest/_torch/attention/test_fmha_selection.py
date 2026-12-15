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

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from fmha_test_utils import FakeAttention, FakeFmha, FakePhasedFmha

from tensorrt_llm._torch.attention.backends.fmha import manager as fmha_manager
from tensorrt_llm._torch.attention.backends.fmha import registry as fmha_registry
from tensorrt_llm._torch.attention.backends.fmha.combined import CombinedFmha
from tensorrt_llm._torch.attention.backends.fmha.interface import FmhaPhase
from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager
from tensorrt_llm._torch.attention.backends.fmha.selection import (
    FmhaRuleCondition,
    FmhaSelectionContext,
    FmhaSelectionPolicy,
    FmhaSelectionRule,
    FmhaSelector,
)
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
from tensorrt_llm._torch.modeling_v2._fmha_selection import load_target_fmha_config

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]
_EXAMPLE_RULES = _REPO_ROOT / "scripts/fmha_selection/examples/deepseek_r1_sm10x_fmha_rules.json"


def _make_metadata(
    *,
    num_contexts: int,
    num_generations: int,
    num_ctx_tokens: int = 0,
    use_spec_decoding: bool = False,
    tokens_per_block: int = 32,
    beam_width: int = 1,
) -> SimpleNamespace:
    return SimpleNamespace(
        num_contexts=num_contexts,
        num_generations=num_generations,
        num_ctx_tokens=num_ctx_tokens,
        use_spec_decoding=use_spec_decoding,
        tokens_per_block=tokens_per_block,
        beam_width=beam_width,
        fmha_plan_caches={},
    )


def _make_named_phased_cls(
    cls_name: str,
    supported_phases: set[FmhaPhase | None],
    events: list[tuple],
    support_predicate=None,
) -> type[FakePhasedFmha]:
    def __init__(self, attn: FakeAttention) -> None:
        FakePhasedFmha.__init__(
            self,
            attn,
            supported_phases,
            cls_name,
            events,
            support_predicate=support_predicate,
        )

    return type(cls_name, (FakePhasedFmha,), {"__init__": __init__})


def test_policy_json_roundtrip_and_strict_schema(tmp_path: Path) -> None:
    policy = FmhaSelectionPolicy(
        name="unit_policy",
        model_target="demo/target",
        fmha_libs=("lib_a", "lib_b", "lib_c"),
        rules=(
            FmhaSelectionRule(
                id="gen_large_batch",
                phase=FmhaPhase.GENERATION,
                priority=200,
                when=FmhaRuleCondition(
                    sm_versions=(100, 103),
                    is_mla=True,
                    min_generation_batch_size=24,
                    max_generation_seq_len_q=2,
                    q_dtypes=("bfloat16",),
                ),
                prefer=("lib_b", "lib_c"),
                exclude=("lib_a",),
                rationale="Prefer lib_b at large decode batch.",
                derived_from=("tensorrt_llm/_torch/attention/backends/fmha/cute_dsl_mla.py",),
            ),
        ),
        tracked_sources={
            "tensorrt_llm/_torch/attention/backends/fmha/registry.py": {"sha256": "abc"}
        },
    )
    out = tmp_path / "fmha_rules.json"
    policy.to_file(out)
    loaded = FmhaSelectionPolicy.from_file(out)
    assert loaded == policy
    assert loaded.validate(known_libs=("lib_a", "lib_b", "lib_c")) == []

    with pytest.raises(ValueError, match="Unknown FmhaRuleCondition field"):
        FmhaRuleCondition.from_dict({"not_a_real_field": 1})

    with pytest.raises(ValueError, match="Unknown FmhaSelectionRule field"):
        FmhaSelectionRule.from_dict({"id": "bad", "bogus": True})

    with pytest.raises(ValueError, match="Unknown FmhaSelectionPolicy field"):
        FmhaSelectionPolicy.from_dict({"schema_version": 1, "extra": 42})


def test_policy_with_updated_rules_preserves_untouched_rules() -> None:
    r1 = FmhaSelectionRule(id="r1", priority=100, prefer=("lib_a",))
    r2 = FmhaSelectionRule(id="r2", priority=90, prefer=("lib_b",))
    r3 = FmhaSelectionRule(id="r3", priority=80, prefer=("lib_c",))
    policy = FmhaSelectionPolicy(fmha_libs=("lib_a", "lib_b", "lib_c"), rules=(r1, r2, r3))

    r2_updated = FmhaSelectionRule(
        id="r2",
        priority=150,
        when=FmhaRuleCondition(min_generation_batch_size=32),
        prefer=("lib_c",),
    )
    r4_new = FmhaSelectionRule(id="r4", priority=70, prefer=("lib_a",))
    updated = policy.with_updated_rules((r2_updated, r4_new), remove_ids=("r3",))

    assert [r.id for r in updated.rules] == ["r1", "r2", "r4"]
    assert updated.rules[0] == r1
    assert updated.rules[1] == r2_updated
    assert updated.rules[2] == r4_new


def test_manager_uses_policy_fmha_libs_and_selects_with_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple] = []
    lib_a = _make_named_phased_cls(
        "LibA",
        {FmhaPhase.CONTEXT, FmhaPhase.GENERATION},
        events,
        support_predicate=lambda meta, phase: meta.num_generations < 64,
    )
    lib_b = _make_named_phased_cls("LibB", {FmhaPhase.CONTEXT, FmhaPhase.GENERATION}, events)
    lib_c = _make_named_phased_cls("LibC", {FmhaPhase.CONTEXT, FmhaPhase.GENERATION}, events)
    monkeypatch.setattr(
        fmha_registry, "FMHA_LIBS", {"lib_a": lib_a, "lib_b": lib_b, "lib_c": lib_c}
    )
    monkeypatch.setattr(fmha_registry, "INITIALIZED_FMHA_LIBS", set())

    policy = FmhaSelectionPolicy(
        fmha_libs=("lib_a", "lib_b", "lib_c"),
        rules=(
            FmhaSelectionRule(
                id="prefer_a_then_c_on_large_gen",
                phase=FmhaPhase.GENERATION,
                priority=200,
                when=FmhaRuleCondition(is_mla=True, min_generation_batch_size=32),
                prefer=("lib_a", "lib_c"),
            ),
            FmhaSelectionRule(
                id="prefer_b_on_ctx",
                phase=FmhaPhase.CONTEXT,
                priority=150,
                when=FmhaRuleCondition(is_mla=True),
                prefer=("lib_b",),
            ),
        ),
    )

    attn = FakeAttention()
    attn.is_mla_enable = True
    manager = FmhaManager(attn, use_fmha_libs_env=False, fmha_selector=policy)
    assert [type(lib) for lib in manager.fmha_libs] == [lib_a, lib_b, lib_c]

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        # Context -> rule selects lib_b even though lib_a is first in base order.
        ctx_meta = _make_metadata(num_contexts=2, num_generations=0)
        ctx_fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)
        assert isinstance(
            manager.select(attn, torch.empty((8, 4)), None, None, ctx_meta, ctx_fwd), lib_b
        )

        # Generation batch=32 -> rule prefers lib_a (supported since < 64).
        gen32_meta = _make_metadata(num_contexts=0, num_generations=32)
        gen_fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
        assert isinstance(
            manager.select(attn, torch.empty((32, 4)), None, None, gen32_meta, gen_fwd), lib_a
        )

        # Generation batch=64 -> rule prefers lib_a, which declines is_supported -> falls back to lib_c!
        gen64_meta = _make_metadata(num_contexts=0, num_generations=64)
        selected = manager.select(attn, torch.empty((64, 4)), None, None, gen64_meta, gen_fwd)
        assert isinstance(selected, lib_c)

        trace = manager.explain_selection(
            attn, torch.empty((64, 4)), None, None, gen64_meta, gen_fwd
        )
        assert trace.matched_rule_ids == ("prefer_a_then_c_on_large_gen",)
        assert trace.candidate_order == ("lib_a", "lib_c", "lib_b")
        assert trace.rejected == (("lib_a", "unsupported"),)
        assert trace.selected == "lib_c"


def test_manager_cache_grid_aligns_with_custom_rule_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom rule boundaries not in the default warmup grid must not alias in the cache."""
    events: list[tuple] = []
    lib_small = _make_named_phased_cls("LibSmall", {FmhaPhase.GENERATION}, events)
    lib_large = _make_named_phased_cls("LibLarge", {FmhaPhase.GENERATION}, events)
    monkeypatch.setattr(fmha_registry, "FMHA_LIBS", {"small": lib_small, "large": lib_large})
    monkeypatch.setattr(fmha_registry, "INITIALIZED_FMHA_LIBS", set())

    # 25 is NOT in _FMHA_CACHE_BATCH_SIZE_CANDIDATES (which jumps 24 -> 26).
    # 3 is NOT in _FMHA_CACHE_SEQ_LEN_Q_CANDIDATES (which jumps 2 -> 4).
    policy = FmhaSelectionPolicy(
        fmha_libs=("small", "large"),
        rules=(
            FmhaSelectionRule(
                id="large_b25_q3",
                phase=FmhaPhase.GENERATION,
                priority=200,
                when=FmhaRuleCondition(
                    min_generation_batch_size=25,
                    min_generation_seq_len_q=3,
                ),
                prefer=("large",),
            ),
        ),
    )

    attn = FakeAttention()
    attn.is_mla_enable = True
    manager = FmhaManager(attn, use_fmha_libs_env=False, fmha_selector=policy)
    manager._cache_sanity_check_enabled = True
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        # B=24, Q=3 -> below batch threshold -> small
        m24 = _make_metadata(num_contexts=0, num_generations=24)
        assert isinstance(
            manager.select(attn, torch.empty((24 * 3, 4)), None, None, m24, fwd), lib_small
        )

        # B=25, Q=2 -> below Q threshold -> small
        m25 = _make_metadata(num_contexts=0, num_generations=25)
        assert isinstance(
            manager.select(attn, torch.empty((25 * 2, 4)), None, None, m25, fwd), lib_small
        )

        # B=25, Q=3 -> hits both thresholds -> large
        assert isinstance(
            manager.select(attn, torch.empty((25 * 3, 4)), None, None, m25, fwd), lib_large
        )

        # B=26, Q=3 -> same cell above threshold -> large (sanity check verifies agreement!)
        m26 = _make_metadata(num_contexts=0, num_generations=26)
        assert isinstance(
            manager.select(attn, torch.empty((26 * 3, 4)), None, None, m26, fwd), lib_large
        )


def test_manager_mixed_non_mla_per_phase_rules_build_combined_fmha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple] = []
    lib_ctx = _make_named_phased_cls(
        "LibCtx", {None, FmhaPhase.CONTEXT, FmhaPhase.GENERATION}, events
    )
    lib_gen = _make_named_phased_cls(
        "LibGen", {None, FmhaPhase.CONTEXT, FmhaPhase.GENERATION}, events
    )
    monkeypatch.setattr(fmha_registry, "FMHA_LIBS", {"ctx_lib": lib_ctx, "gen_lib": lib_gen})
    monkeypatch.setattr(fmha_registry, "INITIALIZED_FMHA_LIBS", set())

    policy = FmhaSelectionPolicy(
        fmha_libs=("ctx_lib", "gen_lib"),
        rules=(
            FmhaSelectionRule(
                id="route_context",
                phase=FmhaPhase.CONTEXT,
                priority=150,
                prefer=("ctx_lib",),
            ),
            FmhaSelectionRule(
                id="route_generation",
                phase=FmhaPhase.GENERATION,
                priority=150,
                when=FmhaRuleCondition(min_generation_batch_size=4),
                prefer=("gen_lib",),
            ),
        ),
    )

    attn = FakeAttention()
    manager = FmhaManager(attn, use_fmha_libs_env=False, fmha_selector=policy)
    meta = _make_metadata(num_contexts=1, num_generations=4, num_ctx_tokens=8)
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.mixed)
    q = torch.empty((12, 4))

    selected = manager.select(attn, q, None, None, meta, fwd)
    assert isinstance(selected, CombinedFmha)
    assert isinstance(selected._get_context_impl(), lib_ctx)
    assert isinstance(selected._get_generation_impl(), lib_gen)

    # Explicit select_for_phase API matches per-phase rules.
    assert isinstance(
        manager.select_for_phase(attn, q, None, None, meta, fwd, FmhaPhase.CONTEXT), lib_ctx
    )
    assert isinstance(
        manager.select_for_phase(attn, q, None, None, meta, fwd, FmhaPhase.GENERATION), lib_gen
    )

    trace = manager.explain_selection(attn, q, None, None, meta, fwd)
    assert trace.phase_traces["context"].selected == "ctx_lib"
    assert trace.phase_traces["generation"].selected == "gen_lib"


def test_custom_selector_protocol_and_set_selector_clears_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple] = []
    lib_a = _make_named_phased_cls("LibA", {FmhaPhase.GENERATION}, events)
    lib_b = _make_named_phased_cls("LibB", {FmhaPhase.GENERATION}, events)
    monkeypatch.setattr(fmha_registry, "FMHA_LIBS", {"lib_a": lib_a, "lib_b": lib_b})
    monkeypatch.setattr(fmha_registry, "INITIALIZED_FMHA_LIBS", set())

    class _ReverseSelector:
        def rank_candidates(self, context: FmhaSelectionContext, candidates):
            return list(reversed(candidates))

    selector = _ReverseSelector()
    assert isinstance(selector, FmhaSelector)

    attn = FakeAttention()
    attn.is_mla_enable = True
    manager = FmhaManager(attn, fmha_libs=["lib_a", "lib_b"], use_fmha_libs_env=False)
    meta = _make_metadata(num_contexts=0, num_generations=2)
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    q = torch.empty((2, 4))

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        assert isinstance(manager.select(attn, q, None, None, meta, fwd), lib_a)
        assert len(manager._cache) == 1

        manager.set_selector(selector)
        assert manager._cache == {}
        assert isinstance(manager.select(attn, q, None, None, meta, fwd), lib_b)


def test_update_quant_config_preserves_fmha_selector(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple] = []

    class _LibA(FakeFmha):
        def __init__(self, attn: TrtllmAttention) -> None:
            super().__init__(attn, "a", events)

    class _LibB(FakeFmha):
        def __init__(self, attn: TrtllmAttention) -> None:
            super().__init__(attn, "b", events)

    monkeypatch.setattr(fmha_registry, "FMHA_LIBS", {"a": _LibA, "b": _LibB})
    monkeypatch.setattr(fmha_registry, "INITIALIZED_FMHA_LIBS", set())

    policy = FmhaSelectionPolicy(
        fmha_libs=("a", "b"),
        rules=(FmhaSelectionRule(id="pick_b", prefer=("b",)),),
    )
    attn = TrtllmAttention.__new__(TrtllmAttention)
    attn._fmha_libs = None
    attn._use_fmha_libs_env = False
    attn._fmha_selector = policy
    attn.is_mla_enable = False
    attn.skip_correction_threshold = 0.0
    attn.cache_context_plan = False

    attn.update_quant_config(None)
    assert attn._fmha_manager is not None
    assert attn._fmha_manager.selector is policy
    assert [type(lib) for lib in attn._fmha_manager.fmha_libs] == [_LibA, _LibB]


def test_modeling_v2_load_target_fmha_config_loads_example_and_extra_libs() -> None:
    class _TargetLocalFmha(FakeFmha):
        pass

    cfg = load_target_fmha_config(
        _EXAMPLE_RULES,
        extra_libs=(_TargetLocalFmha,),
        use_fmha_libs_env=False,
    )
    assert isinstance(cfg.fmha_selector, FmhaSelectionPolicy)
    assert cfg.fmha_libs is not None
    assert cfg.fmha_libs[0] is _TargetLocalFmha
    assert "prims_ts" in cfg.fmha_libs
    assert "cute_dsl_mla" in cfg.fmha_libs
    kwargs = cfg.attention_kwargs()
    assert kwargs["use_fmha_libs_env"] is False
    assert kwargs["fmha_selector"] is cfg.fmha_selector
    assert kwargs["fmha_libs"][0] is _TargetLocalFmha
