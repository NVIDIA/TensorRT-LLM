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

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from fmha_test_utils import FakeAttention, FakeFmha, FakePhasedFmha

from tensorrt_llm._torch.attention.backends.fmha import manager as fmha_manager
from tensorrt_llm._torch.attention.backends.fmha import registry as fmha_registry
from tensorrt_llm._torch.attention.backends.fmha.combined import CombinedFmha
from tensorrt_llm._torch.attention.backends.fmha.global_selector import (
    BUILTIN_FMHA_PERF_TABLES_DIR,
    FMHA_GLOBAL_SELECTOR_ENV,
    FMHA_PERF_TABLE_PATH_ENV,
    BackendPerfTable,
    FmhaLatencyCache,
    FmhaPerfTableStore,
    FmhaProfileKey,
    FmhaStaticSignature,
    GlobalFmhaSelector,
    default_perf_tables_dir,
    normalize_batch_size_bucket,
    resolve_perf_table_path,
)
from tensorrt_llm._torch.attention.backends.fmha.interface import FmhaCompileCost, FmhaPhase
from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager
from tensorrt_llm._torch.attention.backends.fmha.selection import (
    FmhaRuleCondition,
    FmhaSelectionContext,
    FmhaSelectionPolicy,
    FmhaSelectionRule,
    FmhaSelector,
    expand_fmha_lib_names,
    is_fmha_perf_gate_bypassed,
)
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
from tensorrt_llm._torch.modeling_v2._fmha_selection import load_target_fmha_config

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]
_EXAMPLE_RULES = (
    _REPO_ROOT
    / "tensorrt_llm/_torch/modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/fmha_rules.json"
)


def _make_metadata(
    *,
    num_contexts: int,
    num_generations: int,
    num_ctx_tokens: int = 0,
    use_spec_decoding: bool = False,
    tokens_per_block: int = 32,
    beam_width: int = 1,
    kv_lens: torch.Tensor | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        num_contexts=num_contexts,
        num_generations=num_generations,
        num_ctx_tokens=num_ctx_tokens,
        use_spec_decoding=use_spec_decoding,
        tokens_per_block=tokens_per_block,
        beam_width=beam_width,
        kv_lens=kv_lens,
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


def test_bypass_fmha_perf_gates_context_env_and_cache_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.attention.backends.fmha import (
        FMHA_BYPASS_PERF_GATE_ENV,
        bypass_fmha_perf_gates,
        is_fmha_perf_gate_bypassed,
    )

    monkeypatch.delenv(FMHA_BYPASS_PERF_GATE_ENV, raising=False)
    assert is_fmha_perf_gate_bypassed() is False

    with bypass_fmha_perf_gates():
        assert is_fmha_perf_gate_bypassed() is True
        assert fmha_manager._is_fmha_cache_enabled() is False
        with bypass_fmha_perf_gates():
            assert is_fmha_perf_gate_bypassed() is True
        assert is_fmha_perf_gate_bypassed() is True
    assert is_fmha_perf_gate_bypassed() is False

    with bypass_fmha_perf_gates(False):
        assert is_fmha_perf_gate_bypassed() is False

    monkeypatch.setenv(FMHA_BYPASS_PERF_GATE_ENV, "1")
    assert is_fmha_perf_gate_bypassed() is True
    assert fmha_manager._is_fmha_cache_enabled() is False


def test_prims_ts_perf_gate_bypass_preserves_correctness_gate() -> None:
    from tensorrt_llm._torch.attention.backends.fmha import PrimsTSFmha, bypass_fmha_perf_gates
    from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha

    attn = FakeAttention()
    attn.is_mla_enable = False
    fmha = PrimsTSFmha.__new__(PrimsTSFmha)
    Fmha.__init__(fmha, attn)
    fmha._explicitly_enabled = False

    meta = _make_metadata(num_contexts=0, num_generations=4)
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    q = torch.empty((4, 4))

    perf_calls: list[bool] = []
    correctness_calls: list[bool] = []

    def _fake_perf(_fwd: AttentionForwardArgs) -> tuple[bool, str]:
        perf_calls.append(True)
        return False, "blocked by perf gate"

    def _fake_correctness(*_args: object, **_kwargs: object) -> tuple[bool, str]:
        correctness_calls.append(True)
        return True, ""

    with (
        patch.object(fmha, "_is_perf_favorable", side_effect=_fake_perf),
        patch.object(fmha, "_is_supported_with_reason", side_effect=_fake_correctness),
    ):
        assert fmha._is_supported(q, None, None, meta, fwd) is False
        assert len(perf_calls) == 1
        assert len(correctness_calls) == 0

        with bypass_fmha_perf_gates():
            assert fmha._is_supported(q, None, None, meta, fwd) is True
        assert len(perf_calls) == 1
        assert len(correctness_calls) == 1

    # Correctness rejection still blocks even when perf gate is bypassed.
    with (
        patch.object(fmha, "_is_perf_favorable", side_effect=_fake_perf),
        patch.object(
            fmha, "_is_supported_with_reason", return_value=(False, "correctness failure")
        ),
        bypass_fmha_perf_gates(),
    ):
        assert fmha._is_supported(q, None, None, meta, fwd) is False


def test_cute_dsl_mla_perf_gate_bypass_skips_perf_table_but_keeps_can_implement() -> None:
    from tensorrt_llm._torch.attention.backends.fmha import CuteDslMlaFmha, bypass_fmha_perf_gates
    from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha
    from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask

    attn = FakeAttention()
    attn.is_mla_enable = True
    attn.num_heads = 128
    attn.has_fp8_kv_cache = True
    attn.kv_lora_rank = 512
    attn.qk_rope_head_dim = 64
    attn.layer_idx = 0

    fmha = CuteDslMlaFmha.__new__(CuteDslMlaFmha)
    Fmha.__init__(fmha, attn)

    q = torch.empty((16, 128 * 576), dtype=torch.float8_e4m3fn)
    out = torch.empty((16, 128 * 512), dtype=torch.bfloat16)
    meta = SimpleNamespace(
        num_contexts=0,
        num_generations=16,
        num_ctx_tokens=0,
        is_cross=False,
        beam_width=1,
        tokens_per_block=64,
        kv_cache_manager=object(),
        helix_position_offsets=None,
        helix_is_inactive_rank=None,
        is_spec_dec_tree=False,
        is_spec_dec_dynamic_tree=False,
        use_spec_decoding=False,
        _is_generation_mla_paged=True,
        host_seq_lens=torch.ones(16, dtype=torch.int32),
    )
    fwd = AttentionForwardArgs(
        attention_input_type=AttentionInputType.generation_only,
        attention_mask=PredefinedAttentionMask.CAUSAL,
        output=out,
    )

    with (
        patch.object(fmha, "_kernel_can_implement", return_value=(True, "")) as can_impl,
        patch(
            "tensorrt_llm._torch.attention.backends.fmha.cute_dsl_mla.get_sm_version",
            return_value=100,
        ),
        patch(
            "tensorrt_llm._torch.autotuner.AutoTuner.get",
            return_value=SimpleNamespace(is_tuning_mode=False),
        ),
    ):
        # Batch 16 < 64 fails the hardcoded FP8 perf table in normal serving mode.
        supported_normal, reason = fmha._is_supported_with_reason(q, attn, meta, fwd)
        assert supported_normal is False
        assert "batch" in reason.lower() or "min_batch" in reason.lower() or "64" in reason
        assert can_impl.call_count == 0

        # Under benchmark perf-gate bypass, perf table is skipped and _kernel_can_implement runs.
        with bypass_fmha_perf_gates():
            supported_bypass, _ = fmha._is_supported_with_reason(q, attn, meta, fwd)
        assert supported_bypass is True
        assert can_impl.call_count == 1

    # Kernel correctness rejection still returns False under bypass.
    with (
        patch.object(fmha, "_kernel_can_implement", return_value=(False, "unsupported head_dim")),
        patch(
            "tensorrt_llm._torch.attention.backends.fmha.cute_dsl_mla.get_sm_version",
            return_value=100,
        ),
        patch(
            "tensorrt_llm._torch.autotuner.AutoTuner.get",
            return_value=SimpleNamespace(is_tuning_mode=False),
        ),
        bypass_fmha_perf_gates(),
    ):
        supported_bad, reason_bad = fmha._is_supported_with_reason(q, attn, meta, fwd)
        assert supported_bad is False
        assert "unsupported head_dim" in reason_bad


def test_minimax_m3_sm103_tp4_target_fmha_rules_loading_and_ranking():
    repo_root = Path(__file__).resolve().parents[4]
    target_dir = (
        repo_root
        / "tensorrt_llm"
        / "_torch"
        / "modeling_v2"
        / "models"
        / "minimax_m3"
        / "minimax_m3_nvfp4__sm_103__tp4"
    )
    cfg = load_target_fmha_config(target_dir)
    assert cfg.fmha_selector is not None
    assert cfg.fmha_libs is not None
    assert {"msa_prefill", "msa_decode", "trtllm_gen", "prims_ts"} <= set(cfg.fmha_libs)
    expanded = list(expand_fmha_lib_names(cfg.fmha_libs))

    # Main trunk MSA context -> msa_prefill first.
    msa_ctx = FmhaSelectionContext(
        phase="context",
        sm_version=103,
        is_mla=False,
        num_heads=16,
        num_kv_heads=1,
        head_dim=128,
        sparse_algorithm="minimax_m3",
    )
    ranked, matched = cfg.fmha_selector.rank_library_names(msa_ctx, expanded)
    assert ranked[0] == "msa_prefill"
    assert matched == ("sm103_msa_context_prefer_msa_prefill",)

    # Main trunk MSA generation -> msa_decode first.
    msa_gen = FmhaSelectionContext(
        phase="generation",
        sm_version=103,
        is_mla=False,
        num_heads=16,
        num_kv_heads=1,
        head_dim=128,
        sparse_algorithm="minimax_m3",
    )
    ranked, matched = cfg.fmha_selector.rank_library_names(msa_gen, expanded)
    assert ranked[0] == "msa_decode"
    assert matched == ("sm103_msa_generation_prefer_msa_decode",)

    # Eagle3 drafter dense GQA context -> prims_ts > trtllm_gen.
    draft_ctx = FmhaSelectionContext(
        phase="context",
        sm_version=103,
        is_mla=False,
        num_heads=16,
        num_kv_heads=1,
        head_dim=128,
        sparse_algorithm=None,
    )
    ranked, matched = cfg.fmha_selector.rank_library_names(draft_ctx, expanded)
    assert ranked[:2] == ["prims_ts", "trtllm_gen"]
    assert matched == ("sm103_drafter_gqa_context_prefer_prims_ts_trtllm_gen",)

    # Eagle3 drafter FP8 GQA generation -> trtllm_gen > prims_ts.
    draft_fp8 = FmhaSelectionContext(
        phase="generation",
        sm_version=103,
        is_mla=False,
        num_heads=16,
        num_kv_heads=1,
        head_dim=128,
        has_fp8_kv_cache=True,
        sparse_algorithm=None,
    )
    ranked, matched = cfg.fmha_selector.rank_library_names(draft_fp8, expanded)
    assert ranked[:2] == ["trtllm_gen", "prims_ts"]
    assert matched == ("sm103_drafter_gqa_generation_fp8_prefer_trtllm_gen",)

    # Eagle3 drafter BF16 GQA generation -> trtllm_gen > prims_ts.
    draft_bf16 = FmhaSelectionContext(
        phase="generation",
        sm_version=103,
        is_mla=False,
        num_heads=16,
        num_kv_heads=1,
        head_dim=128,
        has_fp8_kv_cache=False,
        sparse_algorithm=None,
    )
    ranked, matched = cfg.fmha_selector.rank_library_names(draft_bf16, expanded)
    assert ranked[:2] == ["trtllm_gen", "prims_ts"]
    assert matched == ("sm103_drafter_gqa_generation_bf16_prefer_trtllm_gen",)


def test_cute_dsl_mla_sm103_vs_sm100_perf_thresholds() -> None:
    from tensorrt_llm._torch.attention.backends.fmha import CuteDslMlaFmha

    with patch(
        "tensorrt_llm._torch.attention.backends.fmha.cute_dsl_mla.get_sm_version",
        return_value=103,
    ):
        for seq_len_q in (1, 2, 4):
            ok, _ = CuteDslMlaFmha._is_perf_favorable(128, 1, seq_len_q, torch.float8_e4m3fn)
            assert ok is True
        ok_16_64, _ = CuteDslMlaFmha._is_perf_favorable(16, 64, 1, torch.float8_e4m3fn)
        assert ok_16_64 is True
        ok_16_32, _ = CuteDslMlaFmha._is_perf_favorable(16, 32, 1, torch.float8_e4m3fn)
        assert ok_16_32 is False
        ok_128_8, _ = CuteDslMlaFmha._is_perf_favorable(128, 4, 8, torch.float8_e4m3fn)
        assert ok_128_8 is False

    with patch(
        "tensorrt_llm._torch.attention.backends.fmha.cute_dsl_mla.get_sm_version",
        return_value=100,
    ):
        ok_sm100_b16, _ = CuteDslMlaFmha._is_perf_favorable(128, 16, 1, torch.float8_e4m3fn)
        assert ok_sm100_b16 is False
        ok_sm100_b64, _ = CuteDslMlaFmha._is_perf_favorable(128, 64, 1, torch.float8_e4m3fn)
        assert ok_sm100_b64 is True
        ok_sm100_q4, _ = CuteDslMlaFmha._is_perf_favorable(128, 16, 4, torch.float8_e4m3fn)
        assert ok_sm100_q4 is False
        ok_sm100_16_q1, _ = CuteDslMlaFmha._is_perf_favorable(16, 64, 1, torch.float8_e4m3fn)
        assert ok_sm100_16_q1 is False


def test_deepseek_r1_example_rules_split_sm103_and_sm100_ranking() -> None:
    cfg = load_target_fmha_config(_EXAMPLE_RULES, use_fmha_libs_env=False)
    assert cfg.fmha_selector is not None
    assert cfg.fmha_libs is not None
    expanded = list(expand_fmha_lib_names(cfg.fmha_libs))

    # SM103 (GB300): H=128 FP8 decode at B=1, q in {1, 2, 4} routes to cute_dsl_mla.
    for q_len, expected_rule in (
        (1, "sm103_fp8_mla_decode_128h_q1_q2_cute_dsl"),
        (2, "sm103_fp8_mla_decode_128h_q1_q2_cute_dsl"),
        (4, "sm103_fp8_mla_decode_128h_q4_spec_cute_dsl"),
    ):
        ctx = FmhaSelectionContext(
            phase="generation",
            sm_version=103,
            is_mla=True,
            has_fp8_kv_cache=True,
            num_heads=128,
            generation_batch_size=1,
            generation_seq_len_q=q_len,
        )
        ranked, matched = cfg.fmha_selector.rank_library_names(ctx, expanded)
        assert ranked[0] == "cute_dsl_mla"
        assert "prims_ts" not in ranked
        assert matched[0] == expected_rule

    # SM103 TP8 H=16: B=64 routes to cute_dsl_mla, B=16 falls back to trtllm_gen.
    ctx_16_64 = FmhaSelectionContext(
        phase="generation",
        sm_version=103,
        is_mla=True,
        has_fp8_kv_cache=True,
        num_heads=16,
        generation_batch_size=64,
        generation_seq_len_q=1,
    )
    ranked_16_64, matched_16_64 = cfg.fmha_selector.rank_library_names(ctx_16_64, expanded)
    assert ranked_16_64[0] == "cute_dsl_mla"
    assert matched_16_64[0] == "sm103_fp8_mla_decode_16h_q1_large_batch_cute_dsl"

    ctx_16_16 = FmhaSelectionContext(
        phase="generation",
        sm_version=103,
        is_mla=True,
        has_fp8_kv_cache=True,
        num_heads=16,
        generation_batch_size=16,
        generation_seq_len_q=1,
    )
    ranked_16_16, matched_16_16 = cfg.fmha_selector.rank_library_names(ctx_16_16, expanded)
    assert ranked_16_16[0] == "trtllm_gen"
    assert matched_16_16 == ("sm103_fp8_mla_decode_other_trtllm_gen",)

    # SM100 (B100/B200): preserves B<64 -> trtllm_gen and B>=64 -> cute_dsl_mla.
    ctx_sm100_16 = FmhaSelectionContext(
        phase="generation",
        sm_version=100,
        is_mla=True,
        has_fp8_kv_cache=True,
        num_heads=128,
        generation_batch_size=16,
        generation_seq_len_q=1,
    )
    ranked_sm100_16, _ = cfg.fmha_selector.rank_library_names(ctx_sm100_16, expanded)
    assert ranked_sm100_16[0] == "trtllm_gen"

    ctx_sm100_64 = FmhaSelectionContext(
        phase="generation",
        sm_version=100,
        is_mla=True,
        has_fp8_kv_cache=True,
        num_heads=128,
        generation_batch_size=64,
        generation_seq_len_q=1,
    )
    ranked_sm100_64, _ = cfg.fmha_selector.rank_library_names(ctx_sm100_64, expanded)
    assert ranked_sm100_64[0] == "cute_dsl_mla"


def _make_perf_gated_phased_cls(
    cls_name: str,
    supported_phases: set[FmhaPhase | None],
    events: list[tuple],
    *,
    capable: bool = True,
    perf_favorable: bool = True,
    compile_cost: FmhaCompileCost = FmhaCompileCost.PREBUILT,
) -> type[FakePhasedFmha]:
    def _predicate(metadata, phase):
        if not capable:
            return False
        if not perf_favorable and not is_fmha_perf_gate_bypassed():
            return False
        return True

    def __init__(self, attn: FakeAttention) -> None:
        FakePhasedFmha.__init__(
            self,
            attn,
            supported_phases,
            cls_name,
            events,
            support_predicate=_predicate,
        )

    return type(
        cls_name,
        (FakePhasedFmha,),
        {"__init__": __init__, "compile_cost": compile_cost},
    )


def _patch_registry(monkeypatch: pytest.MonkeyPatch, registry: dict[str, type]) -> None:
    monkeypatch.setattr(fmha_registry, "FMHA_LIBS", registry)
    monkeypatch.setattr(fmha_registry, "INITIALIZED_FMHA_LIBS", set())
    monkeypatch.setattr(fmha_manager, "_is_fmha_cache_enabled", lambda: True)
    monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 103)


def test_can_support_decouples_perf_gates_and_compile_cost_tiers() -> None:
    from tensorrt_llm._torch.attention.backends.fmha.cute_dsl_mla import CuteDslMlaFmha
    from tensorrt_llm._torch.attention.backends.fmha.prims_ts import PrimsTSFmha
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha

    assert FmhaCompileCost.PREBUILT.rank < FmhaCompileCost.FAST_JIT.rank
    assert FmhaCompileCost.FAST_JIT.rank < FmhaCompileCost.SLOW_JIT.rank
    assert CuteDslMlaFmha.compile_cost is FmhaCompileCost.FAST_JIT
    assert PrimsTSFmha.compile_cost is FmhaCompileCost.SLOW_JIT
    assert TrtllmGenFmha.compile_cost is FmhaCompileCost.PREBUILT

    events: list[tuple] = []
    gated_cls = _make_perf_gated_phased_cls(
        "PerfGatedFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=False,
    )
    incapable_cls = _make_perf_gated_phased_cls(
        "IncapableFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=False,
        perf_favorable=True,
    )
    attn = FakeAttention()
    q = torch.empty((4, 128), dtype=torch.bfloat16)
    metadata = _make_metadata(num_contexts=0, num_generations=4)
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)

    gated = gated_cls(attn)
    incapable = incapable_cls(attn)
    assert is_fmha_perf_gate_bypassed() is False
    assert gated.is_supported(q, None, None, metadata, fwd, phase=FmhaPhase.GENERATION) is False
    assert gated.can_support(q, None, None, metadata, fwd, phase=FmhaPhase.GENERATION) is True
    assert incapable.can_support(q, None, None, metadata, fwd, phase=FmhaPhase.GENERATION) is False
    assert is_fmha_perf_gate_bypassed() is False


def test_selection_policy_kv_len_bucketing_and_bypass_perf_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple] = []
    short_kv_cls = _make_perf_gated_phased_cls(
        "ShortKvFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
    )
    long_kv_cls = _make_perf_gated_phased_cls(
        "LongKvGatedFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=False,
    )
    incapable_cls = _make_perf_gated_phased_cls(
        "IncapableBypassFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=False,
        perf_favorable=False,
    )
    _patch_registry(
        monkeypatch,
        {
            "short_kv": short_kv_cls,
            "long_kv": long_kv_cls,
            "incapable": incapable_cls,
        },
    )

    policy = FmhaSelectionPolicy(
        name="kv_len_split_policy",
        rules=(
            FmhaSelectionRule(
                id="short_kv_rule",
                phase=FmhaPhase.GENERATION,
                priority=200,
                when=FmhaRuleCondition(max_kv_len=2048),
                prefer=("short_kv",),
            ),
            FmhaSelectionRule(
                id="long_kv_rule",
                phase=FmhaPhase.GENERATION,
                priority=200,
                when=FmhaRuleCondition(min_kv_len=2049),
                prefer=("incapable", "long_kv"),
                bypass_perf_gate=True,
            ),
        ),
    )
    roundtripped = FmhaSelectionPolicy.from_dict(policy.to_dict())
    assert roundtripped.kv_len_boundaries() == (2047, 2048, 2049, 2050)
    assert roundtripped.rules[1].bypass_perf_gate is True

    attn = FakeAttention()
    manager = FmhaManager(
        attn,
        fmha_libs=["short_kv", "incapable", "long_kv"],
        use_fmha_libs_env=False,
        fmha_selector=roundtripped,
    )
    q = torch.empty((8, 128), dtype=torch.bfloat16)
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)

    # Short KV (1024) selects short_kv.
    meta_short = _make_metadata(
        num_contexts=0,
        num_generations=8,
        kv_lens=torch.full((8,), 1024, dtype=torch.int32),
    )
    sel_short = manager.select(attn, q, None, None, meta_short, fwd)
    assert type(sel_short).__name__ == "ShortKvFmha"

    # Long KV (16384) maps to a distinct cache bucket, skips incapable even with bypass_perf_gate,
    # and selects long_kv despite its internal perf gate returning False.
    meta_long = _make_metadata(
        num_contexts=0,
        num_generations=8,
        kv_lens=torch.full((8,), 16384, dtype=torch.int32),
    )
    sel_long = manager.select(attn, q, None, None, meta_long, fwd)
    assert type(sel_long).__name__ == "LongKvGatedFmha"

    # Confirm short_kv cache entry was not polluted by long_kv.
    assert type(manager.select(attn, q, None, None, meta_short, fwd)).__name__ == "ShortKvFmha"
    assert len(manager._cache) == 2


def test_global_selector_selects_fastest_feasible_regardless_of_lib_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple] = []
    lib_a = _make_perf_gated_phased_cls(
        "LibAFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
    )
    lib_b = _make_perf_gated_phased_cls(
        "LibBFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=False,
    )
    lib_c = _make_perf_gated_phased_cls(
        "LibCFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=False,
        perf_favorable=True,
    )
    _patch_registry(monkeypatch, {"lib_a": lib_a, "lib_b": lib_b, "lib_c": lib_c})

    attn = FakeAttention()
    q = torch.empty((8, 128), dtype=torch.bfloat16)
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)

    meta_1k = _make_metadata(
        num_contexts=0,
        num_generations=8,
        kv_lens=torch.full((8,), 1024, dtype=torch.int32),
    )
    meta_16k = _make_metadata(
        num_contexts=0,
        num_generations=8,
        kv_lens=torch.full((8,), 16384, dtype=torch.int32),
    )
    meta_32k = _make_metadata(
        num_contexts=0,
        num_generations=8,
        kv_lens=torch.full((8,), 32768, dtype=torch.int32),
    )

    ctx_1k = FmhaSelectionContext.from_request(
        attn, q, meta_1k, fwd, phase=FmhaPhase.GENERATION, sm_version=103
    )
    ctx_16k = FmhaSelectionContext.from_request(
        attn, q, meta_16k, fwd, phase=FmhaPhase.GENERATION, sm_version=103
    )

    cache = FmhaLatencyCache(env_fingerprint="test-env")
    # At 1K KV, lib_a is faster (13.7 us vs 16.0 us); lib_c is fastest in cache but incapable.
    cache.record_many(
        FmhaProfileKey.from_context(ctx_1k),
        {"lib_a": 13.7, "lib_b": 16.0, "lib_c": 5.0},
    )
    # At 16K KV, lib_b is faster (19.0 us vs 25.0 us) even though lib_b is listed AFTER lib_a
    # and its internal perf gate returns False.
    cache.record_many(
        FmhaProfileKey.from_context(ctx_16k),
        {"lib_a": 25.0, "lib_b": 19.0, "lib_c": 5.0},
    )

    selector = GlobalFmhaSelector(latency_cache=cache, env_fingerprint="test-env")
    manager = FmhaManager(
        attn,
        fmha_libs=["lib_c", "lib_a", "lib_b"],
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )

    sel_1k = manager.select(attn, q, None, None, meta_1k, fwd)
    assert type(sel_1k).__name__ == "LibAFmha"
    trace_1k = manager.explain_selection(attn, q, None, None, meta_1k, fwd)
    assert trace_1k.selected == "lib_a"
    assert trace_1k.selection_tier == "perf_exact"
    assert trace_1k.scores_us == {"lib_a": 13.7, "lib_b": 16.0}

    sel_16k = manager.select(attn, q, None, None, meta_16k, fwd)
    assert type(sel_16k).__name__ == "LibBFmha"
    trace_16k = manager.explain_selection(attn, q, None, None, meta_16k, fwd)
    assert trace_16k.selected == "lib_b"
    assert trace_16k.selection_tier == "perf_exact"

    # Unseen 32K bucket uses bounded positive-slope extrapolation from 1K->16K (lib_b still faster).
    sel_32k = manager.select(attn, q, None, None, meta_32k, fwd)
    assert type(sel_32k).__name__ == "LibBFmha"
    trace_32k = manager.explain_selection(attn, q, None, None, meta_32k, fwd)
    assert trace_32k.selection_tier == "perf_extrapolated"
    assert trace_32k.scores_us["lib_b"] < trace_32k.scores_us["lib_a"]


def test_global_selector_compile_cost_guard_and_cache_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple] = []
    slow_jit_cls = _make_perf_gated_phased_cls(
        "SlowJitFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
        compile_cost=FmhaCompileCost.SLOW_JIT,
    )
    prebuilt_cls = _make_perf_gated_phased_cls(
        "PrebuiltFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
        compile_cost=FmhaCompileCost.PREBUILT,
    )
    fast_jit_cls = _make_perf_gated_phased_cls(
        "FastJitFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=False,
        compile_cost=FmhaCompileCost.FAST_JIT,
    )
    _patch_registry(
        monkeypatch,
        {
            "slow_jit": slow_jit_cls,
            "prebuilt": prebuilt_cls,
            "fast_jit": fast_jit_cls,
        },
    )

    attn = FakeAttention()
    q = torch.empty((16, 128), dtype=torch.bfloat16)
    meta = _make_metadata(
        num_contexts=0,
        num_generations=16,
        kv_lens=torch.full((16,), 16384, dtype=torch.int32),
    )
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)

    # Without an offline cache, perf_gate_default skips SLOW_JIT even if listed first.
    cold_selector = GlobalFmhaSelector(
        max_compile_cost=FmhaCompileCost.FAST_JIT,
        env_fingerprint="sm103:GB300:trtllm1.0",
    )
    cold_mgr = FmhaManager(
        attn,
        fmha_libs=["slow_jit", "prebuilt", "fast_jit"],
        use_fmha_libs_env=False,
        fmha_selector=cold_selector,
    )
    assert type(cold_mgr.select(attn, q, None, None, meta, fwd)).__name__ == "PrebuiltFmha"
    assert cold_mgr.explain_selection(attn, q, None, None, meta, fwd).selection_tier == (
        "perf_gate_default"
    )

    # Persist an offline latency profile and reload with matching fingerprint.
    ctx = FmhaSelectionContext.from_request(attn, q, meta, fwd, phase=FmhaPhase.GENERATION)
    cache_file = tmp_path / "fmha_latency_cache.json"
    offline_cache = FmhaLatencyCache(env_fingerprint="sm103:GB300:trtllm1.0")
    offline_cache.record_many(
        FmhaProfileKey.from_context(ctx),
        {"prebuilt": 24.5, "fast_jit": 18.2},
    )
    offline_cache.save(cache_file)
    assert cache_file.is_file()

    reloaded = GlobalFmhaSelector(
        cache_path=cache_file,
        env_fingerprint="sm103:GB300:trtllm1.0",
    )
    manager2 = FmhaManager(
        attn,
        fmha_libs=["slow_jit", "prebuilt", "fast_jit"],
        use_fmha_libs_env=False,
        fmha_selector=reloaded,
    )
    assert type(manager2.select(attn, q, None, None, meta, fwd)).__name__ == "FastJitFmha"
    assert manager2.explain_selection(attn, q, None, None, meta, fwd).selection_tier == (
        "perf_exact"
    )

    # Different hardware/build fingerprint safely invalidates stale entries on load.
    mismatched = GlobalFmhaSelector(
        cache_path=cache_file,
        env_fingerprint="sm100:B200:trtllm1.0",
    )
    assert len(mismatched.latency_cache) == 0


def test_global_selector_benchmark_ingestion_and_mixed_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple] = []
    ctx_slow = _make_perf_gated_phased_cls("CtxSlowFmha", {FmhaPhase.CONTEXT}, events)
    ctx_fast = _make_perf_gated_phased_cls("CtxFastFmha", {FmhaPhase.CONTEXT}, events)
    gen_slow = _make_perf_gated_phased_cls("GenSlowFmha", {FmhaPhase.GENERATION}, events)
    gen_fast = _make_perf_gated_phased_cls(
        "GenFastFmha",
        {FmhaPhase.GENERATION},
        events,
        perf_favorable=False,
    )
    _patch_registry(
        monkeypatch,
        {
            "ctx_slow": ctx_slow,
            "ctx_fast": ctx_fast,
            "gen_slow": gen_slow,
            "gen_fast": gen_fast,
        },
    )

    attn = FakeAttention()
    q = torch.empty((12, 128), dtype=torch.bfloat16)
    meta = _make_metadata(
        num_contexts=2,
        num_generations=4,
        num_ctx_tokens=8,
        kv_lens=torch.full((6,), 4096, dtype=torch.int32),
    )
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.mixed)
    ctx_ctx = FmhaSelectionContext.from_request(
        attn, q, meta, fwd, phase=FmhaPhase.CONTEXT, sm_version=103
    )
    ctx_gen = FmhaSelectionContext.from_request(
        attn, q, meta, fwd, phase=FmhaPhase.GENERATION, sm_version=103
    )

    bench_payload = {
        "metadata": {"sm_version": 103},
        "records": [
            {
                "phase": "context",
                "is_mla": ctx_ctx.is_mla,
                "num_heads": ctx_ctx.num_heads,
                "num_kv_heads": ctx_ctx.num_kv_heads,
                "head_dim": ctx_ctx.head_dim,
                "v_head_dim": ctx_ctx.v_head_dim,
                "has_fp8_kv_cache": ctx_ctx.has_fp8_kv_cache,
                "has_fp4_kv_cache": ctx_ctx.has_fp4_kv_cache,
                "q_dtype": ctx_ctx.q_dtype,
                "output_dtype": ctx_ctx.output_dtype,
                "tokens_per_block": ctx_ctx.tokens_per_block,
                "batch_size": ctx_ctx.context_batch_size,
                "seq_len_q": 0,
                "kv_len": 4096,
                "candidates": {
                    "ctx_slow": {"supported": True, "median_us": 42.0},
                    "ctx_fast": {"supported": True, "median_us": 28.0},
                    "gen_fast": {"supported": False, "median_us": 1.0},
                },
            },
            {
                "phase": "generation",
                "is_mla": ctx_gen.is_mla,
                "num_heads": ctx_gen.num_heads,
                "num_kv_heads": ctx_gen.num_kv_heads,
                "head_dim": ctx_gen.head_dim,
                "v_head_dim": ctx_gen.v_head_dim,
                "has_fp8_kv_cache": ctx_gen.has_fp8_kv_cache,
                "has_fp4_kv_cache": ctx_gen.has_fp4_kv_cache,
                "q_dtype": ctx_gen.q_dtype,
                "output_dtype": ctx_gen.output_dtype,
                "tokens_per_block": ctx_gen.tokens_per_block,
                "batch_size": ctx_gen.generation_batch_size,
                "seq_len_q": ctx_gen.generation_seq_len_q,
                "kv_len": 4096,
                "candidates": {
                    "gen_slow": {"supported": True, "median_us": 30.0},
                    "gen_fast": {"supported": True, "median_us": 17.5},
                },
            },
        ],
    }
    bench_file = tmp_path / "bench_results.json"
    bench_file.write_text(json.dumps(bench_payload), encoding="utf-8")

    selector = GlobalFmhaSelector.from_benchmark_file(bench_file)
    manager = FmhaManager(
        attn,
        fmha_libs=["ctx_slow", "gen_slow", "ctx_fast", "gen_fast"],
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )

    selected = manager.select(attn, q, None, None, meta, fwd)
    assert isinstance(selected, CombinedFmha)
    assert type(selected._context_impl).__name__ == "CtxFastFmha"
    assert type(selected._generation_impl).__name__ == "GenFastFmha"


def test_global_selector_mla_path_and_from_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple] = []
    mla_first = _make_perf_gated_phased_cls(
        "MlaFirstFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
    )
    mla_second = _make_perf_gated_phased_cls(
        "MlaSecondFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=False,
    )
    _patch_registry(monkeypatch, {"mla_first": mla_first, "mla_second": mla_second})

    attn = FakeAttention()
    attn.is_mla_enable = True
    q = torch.empty((4, 128), dtype=torch.bfloat16)
    meta = _make_metadata(
        num_contexts=0,
        num_generations=4,
        kv_lens=torch.full((4,), 16384, dtype=torch.int32),
    )
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)

    ctx = FmhaSelectionContext.from_request(
        attn, q, meta, fwd, phase=FmhaPhase.GENERATION, sm_version=103
    )
    cache = FmhaLatencyCache(env_fingerprint="mla-env")
    cache.record_many(
        FmhaProfileKey.from_context(ctx),
        {"mla_first": 21.0, "mla_second": 14.5},
    )
    selector = GlobalFmhaSelector(latency_cache=cache, env_fingerprint="mla-env")
    manager = FmhaManager(
        attn,
        fmha_libs=["mla_first", "mla_second"],
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )

    selected = manager.select(attn, q, None, None, meta, fwd)
    assert type(selected).__name__ == "MlaSecondFmha"

    # Verify opt-in environment factory.
    monkeypatch.delenv(FMHA_GLOBAL_SELECTOR_ENV, raising=False)
    assert GlobalFmhaSelector.from_env() is None

    cache_path = tmp_path / "env_cache.json"
    monkeypatch.setenv(FMHA_GLOBAL_SELECTOR_ENV, "1")
    monkeypatch.setenv(FMHA_PERF_TABLE_PATH_ENV, str(cache_path))
    env_selector = GlobalFmhaSelector.from_env()
    assert env_selector is not None
    assert env_selector.perf_table_path == cache_path

    # Passing a declarative policy still honors TRTLLM_FMHA_GLOBAL_SELECTOR.
    prior_policy = FmhaSelectionPolicy(name="prior", rules=())
    wrapped_mgr = FmhaManager(
        attn,
        fmha_libs=["mla_first", "mla_second"],
        use_fmha_libs_env=False,
        fmha_selector=prior_policy,
    )
    assert isinstance(wrapped_mgr.selector, GlobalFmhaSelector)
    assert wrapped_mgr.selector.prior_policy is prior_policy
    assert wrapped_mgr.selector.perf_table_path == cache_path


def test_global_selector_dual_layer_coarse_cache_and_fine_correctness_grid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple] = []

    bounded_fast_cls = _make_named_phased_cls(
        "BoundedFastFmha",
        {FmhaPhase.GENERATION},
        events,
        support_predicate=lambda meta, phase: int(meta.num_generations) <= 22,
    )
    safe_cls = _make_perf_gated_phased_cls(
        "SafeAllBatchFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
    )
    _patch_registry(monkeypatch, {"safe_lib": safe_cls, "fast_bounded": bounded_fast_cls})

    assert normalize_batch_size_bucket(0) == 0
    assert normalize_batch_size_bucket(17) == 32
    assert normalize_batch_size_bucket(32) == 32
    assert normalize_batch_size_bucket(33) == 64

    attn = FakeAttention()
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)

    # Seed a single coarse offline entry for (batch=17, kv_len=4096) in per-backend tables.
    cache_file = tmp_path / "dual_grid_cache.json"
    seed_q = torch.empty((17, 128), dtype=torch.bfloat16)
    seed_meta = _make_metadata(
        num_contexts=0,
        num_generations=17,
        kv_lens=torch.full((17,), 4096, dtype=torch.int32),
    )
    seed_ctx = FmhaSelectionContext.from_request(
        attn, seed_q, seed_meta, fwd, phase=FmhaPhase.GENERATION
    )
    seed_cache = FmhaLatencyCache(env_fingerprint="sm103:GB300:dual-grid")
    seed_cache.record_many(
        FmhaProfileKey.from_context(seed_ctx),
        {"safe_lib": 25.0, "fast_bounded": 14.0},
    )
    seed_cache.save(cache_file)

    selector = GlobalFmhaSelector(
        cache_path=cache_file,
        env_fingerprint="sm103:GB300:dual-grid",
    )

    monkeypatch.setenv(fmha_manager._FMHA_CACHE_SANITY_CHECK_ENV, "1")
    manager = FmhaManager(
        attn,
        fmha_libs=["safe_lib", "fast_bounded"],
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )

    # B=17, 20, 23, 30 are 4 distinct fine-grid cache cells; B=17 is exact, B=20..30 extrapolate
    # within 2x ratio while fine-grid can_support enforces B<=22 for fast_bounded.
    def _run_batch(batch_size: int):
        q = torch.empty((batch_size, 128), dtype=torch.bfloat16)
        meta = _make_metadata(
            num_contexts=0,
            num_generations=batch_size,
            kv_lens=torch.full((batch_size,), 4096, dtype=torch.int32),
        )
        return manager.select(attn, q, None, None, meta, fwd)

    assert type(_run_batch(17)).__name__ == "BoundedFastFmha"
    assert type(_run_batch(20)).__name__ == "BoundedFastFmha"

    # B=23 and B=30 are predicted from the same perf table, but fine-grid can_support rejects fast.
    assert type(_run_batch(23)).__name__ == "SafeAllBatchFmha"
    assert type(_run_batch(30)).__name__ == "SafeAllBatchFmha"
    assert len(manager._cache) == 4

    # Custom coarse batch buckets inject (b-1, b) boundaries into FmhaManager's fine grid.
    custom_selector = GlobalFmhaSelector(
        batch_size_buckets=(1, 50, 100),
        kv_len_buckets=(1024, 4096, 16384),
        cache_path=cache_file,
        env_fingerprint="sm103:GB300:dual-grid",
    )
    custom_mgr = FmhaManager(
        attn,
        fmha_libs=["safe_lib", "fast_bounded"],
        use_fmha_libs_env=False,
        fmha_selector=custom_selector,
    )
    for boundary in (49, 50, 99, 100):
        assert boundary in custom_mgr._batch_size_grid

    # Persisted per-backend store preserves tables and bucket metadata across reload.
    reloaded = FmhaLatencyCache.load(cache_file, expected_env_fingerprint="sm103:GB300:dual-grid")
    assert reloaded.batch_size_buckets == selector.batch_size_buckets
    assert reloaded.kv_len_buckets == selector.kv_len_buckets
    assert reloaded.backend_names == ("fast_bounded", "safe_lib")
    assert len(reloaded) == 2
    assert (cache_file.stat().st_mode & 0o444) == 0o444


def test_global_selector_nearest_neighbor_avoids_extrapolating_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Extrapolation must not project fallback-group latencies over a specialized feasible lib."""
    events: list[tuple] = []
    fallback_cls = _make_perf_gated_phased_cls(
        "FallbackLikeFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
    )
    specialized_cls = _make_perf_gated_phased_cls(
        "SpecializedMlaFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
    )
    _patch_registry(monkeypatch, {"trtllm_gen": fallback_cls, "specialized_mla": specialized_cls})

    attn = FakeAttention()
    attn.is_mla_enable = True
    attn.num_heads = 128
    attn.head_dim = 576
    attn.v_head_dim = 512
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)

    cache = FmhaLatencyCache(env_fingerprint="sm103:GB300:nearest-guard")
    # Record a measurement at B=1 where fallback-group trtllm_gen beat specialized_mla.
    q1 = torch.empty((1, 576), dtype=torch.bfloat16)
    m1 = _make_metadata(
        num_contexts=0, num_generations=1, kv_lens=torch.tensor([16384], dtype=torch.int32)
    )
    ctx1 = FmhaSelectionContext.from_request(attn, q1, m1, fwd, phase=FmhaPhase.GENERATION)
    key1 = FmhaProfileKey.from_context(ctx1)
    cache.record_many(key1, {"trtllm_gen": 22.8, "specialized_mla": 27.7})

    selector = GlobalFmhaSelector(
        latency_cache=cache,
        env_fingerprint="sm103:GB300:nearest-guard",
    )
    manager = FmhaManager(
        attn,
        fmha_libs=["trtllm_gen", "specialized_mla"],
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )

    # At exact measured point (B=1), trtllm_gen is verified runnable and may win.
    assert type(manager.select(attn, q1, None, None, m1, fwd)).__name__ == "FallbackLikeFmha"

    # At unmeasured extrapolated point (B=2), guard avoids extrapolating fallback-group library.
    q2 = torch.empty((2, 576), dtype=torch.bfloat16)
    m2 = _make_metadata(
        num_contexts=0,
        num_generations=2,
        kv_lens=torch.tensor([16384, 16384], dtype=torch.int32),
    )
    trace2 = manager.explain_selection(attn, q2, None, None, m2, fwd)
    assert trace2.selection_tier == "perf_extrapolated"
    assert trace2.selected == "specialized_mla"


def test_per_backend_perf_table_bilinear_interpolation_and_async_grids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each backend predicts workload latency from its own offline table, even with async grids."""
    events: list[tuple] = []
    cute_cls = _make_perf_gated_phased_cls(
        "CuteDslLikeFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=False,
    )
    fi_cls = _make_perf_gated_phased_cls(
        "FlashInferLikeFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
    )
    _patch_registry(monkeypatch, {"flashinfer_like": fi_cls, "cute_like": cute_cls})

    attn = FakeAttention()
    attn.is_mla_enable = True
    attn.num_heads = 128
    attn.head_dim = 576
    attn.v_head_dim = 512
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)

    sample_q = torch.empty((1, 576), dtype=torch.bfloat16)
    sample_meta = _make_metadata(
        num_contexts=0, num_generations=1, kv_lens=torch.tensor([1024], dtype=torch.int32)
    )
    sig = FmhaStaticSignature.from_context(
        FmhaSelectionContext.from_request(
            attn, sample_q, sample_meta, fwd, phase=FmhaPhase.GENERATION
        )
    )

    # Backend A (cute_like) measured on (B=1, 8, 32) x (KV=1024, 4096, 16384) — real GB300 numbers.
    cute_table = BackendPerfTable("cute_like", env_fingerprint="sm103:GB300:test")
    for b, kv, lat in (
        (1, 1024, 15.97),
        (1, 4096, 16.90),
        (1, 16384, 19.33),
        (8, 1024, 17.70),
        (8, 4096, 20.99),
        (8, 16384, 29.09),
        (32, 1024, 23.58),
        (32, 4096, 31.71),
        (32, 16384, 71.90),
    ):
        cute_table.record(sig, b, kv, lat)

    # Backend B (flashinfer_like) measured on a DIFFERENT asynchronous grid: (B=2, 16, 64) x (KV=2048, 8192).
    fi_table = BackendPerfTable("flashinfer_like", env_fingerprint="sm103:GB300:test")
    for b, kv, lat in (
        (2, 2048, 18.0),
        (2, 8192, 22.0),
        (16, 2048, 25.0),
        (16, 8192, 34.0),
        (64, 2048, 44.0),
        (64, 8192, 80.0),
    ):
        fi_table.record(sig, b, kv, lat)

    # Check exact bilinear math for cute_like at (B=16, KV=8192):
    # At B=8: 20.99 + (29.09 - 20.99) * (8192 - 4096) / (16384 - 4096) = 23.69
    # At B=32: 31.71 + (71.90 - 31.71) * (8192 - 4096) / (16384 - 4096) = 45.106667
    # At B=16: 23.69 + (45.106667 - 23.69) * (16 - 8) / (32 - 8) = 30.828889
    pred_cute = cute_table.predict(sig, 16, 8192)
    assert pred_cute is not None
    assert pred_cute.mode == "interpolated"
    assert pred_cute.latency_us == pytest.approx(30.828889, rel=1e-4)

    store = FmhaPerfTableStore(
        tables={"cute_like": cute_table, "flashinfer_like": fi_table},
        env_fingerprint="sm103:GB300:test",
    )
    selector = GlobalFmhaSelector(perf_tables=store, env_fingerprint="sm103:GB300:test")
    manager = FmhaManager(
        attn,
        fmha_libs=["flashinfer_like", "cute_like"],
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )

    # At (B=16, KV=8192): flashinfer_like is exact (34.0 us), cute_like is bilinearly interpolated
    # (30.83 us) -> cute_like wins cleanly despite never sharing a single measured grid point!
    q16 = torch.empty((16, 576), dtype=torch.bfloat16)
    m16_8k = _make_metadata(
        num_contexts=0,
        num_generations=16,
        kv_lens=torch.full((16,), 8192, dtype=torch.int32),
    )
    trace = manager.explain_selection(attn, q16, None, None, m16_8k, fwd)
    assert trace.selected == "cute_like"
    assert trace.selection_tier == "perf_interpolated"
    assert trace.scores_us["flashinfer_like"] == pytest.approx(34.0)
    assert trace.scores_us["cute_like"] == pytest.approx(30.828889, rel=1e-4)

    # At (B=16, KV=32768): cute_like extrapolates within 2x from 16K (KV=32K/16K=2.0),
    # whereas flashinfer_like exceeds max_kv_ratio (32K/8K=4.0) and is omitted.
    m16_32k = _make_metadata(
        num_contexts=0,
        num_generations=16,
        kv_lens=torch.full((16,), 32768, dtype=torch.int32),
    )
    trace_32k = manager.explain_selection(attn, q16, None, None, m16_32k, fwd)
    assert trace_32k.selected == "cute_like"
    assert trace_32k.selection_tier == "perf_extrapolated"
    assert "cute_like" in trace_32k.scores_us
    assert "flashinfer_like" not in trace_32k.scores_us

    # Far out of bounds (KV=131072): both exceed max_kv_ratio -> safe perf_gate_default fallback.
    m16_128k = _make_metadata(
        num_contexts=0,
        num_generations=16,
        kv_lens=torch.full((16,), 131072, dtype=torch.int32),
    )
    trace_128k = manager.explain_selection(attn, q16, None, None, m16_128k, fwd)
    assert trace_128k.selected == "flashinfer_like"
    assert trace_128k.selection_tier == "perf_gate_default"

    # Missing/unknown KV length (kv_len <= 0): skip perf-table prediction and fall back directly.
    assert cute_table.predict(sig, 16, 0) is None
    m16_no_kv = _make_metadata(num_contexts=0, num_generations=16, kv_lens=None)
    trace_no_kv = manager.explain_selection(attn, q16, None, None, m16_no_kv, fwd)
    assert trace_no_kv.selected == "flashinfer_like"
    assert trace_no_kv.selection_tier == "perf_gate_default"
    assert trace_no_kv.scores_us == {}


def test_per_backend_perf_table_dir_incremental_update_and_legacy_v1_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-backend JSON files support independent single-backend updates and v1 compatibility."""
    events: list[tuple] = []
    lib_a = _make_perf_gated_phased_cls("LibAFmha", {FmhaPhase.GENERATION}, events)
    lib_b = _make_perf_gated_phased_cls("LibBFmha", {FmhaPhase.GENERATION}, events)
    _patch_registry(monkeypatch, {"lib_a": lib_a, "lib_b": lib_b})

    attn = FakeAttention()
    q = torch.empty((8, 128), dtype=torch.bfloat16)
    meta = _make_metadata(
        num_contexts=0,
        num_generations=8,
        kv_lens=torch.full((8,), 4096, dtype=torch.int32),
    )
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    sig = FmhaStaticSignature.from_context(
        FmhaSelectionContext.from_request(attn, q, meta, fwd, phase=FmhaPhase.GENERATION)
    )

    table_dir = tmp_path / "sm103_tables"
    table_a = BackendPerfTable("lib_a", env_fingerprint="sm103:GB300:inc")
    table_a.record(sig, 8, 4096, 20.0)
    table_b = BackendPerfTable("lib_b", env_fingerprint="sm103:GB300:inc")
    table_b.record(sig, 8, 4096, 25.0)

    store = FmhaPerfTableStore(
        tables={"lib_a": table_a, "lib_b": table_b},
        env_fingerprint="sm103:GB300:inc",
    )
    written = store.save_dir(table_dir)
    assert sorted(p.name for p in written) == ["lib_a.json", "lib_b.json"]

    # Load from directory via TRTLLM_FMHA_PERF_TABLE_PATH -> lib_a wins (20.0 < 25.0).
    monkeypatch.setenv(FMHA_GLOBAL_SELECTOR_ENV, "1")
    monkeypatch.setenv(FMHA_PERF_TABLE_PATH_ENV, str(table_dir))
    sel1 = GlobalFmhaSelector.from_perf_table_dir(table_dir, env_fingerprint="sm103:GB300:inc")
    mgr1 = FmhaManager(
        attn, fmha_libs=["lib_a", "lib_b"], use_fmha_libs_env=False, fmha_selector=sel1
    )
    assert type(mgr1.select(attn, q, None, None, meta, fwd)).__name__ == "LibAFmha"

    # Incrementally re-profile ONLY lib_b (15.0 us) without touching lib_a.json -> lib_b wins!
    table_b_v2 = BackendPerfTable("lib_b", env_fingerprint="sm103:GB300:inc")
    table_b_v2.record(sig, 8, 4096, 15.0)
    table_b_v2.save(table_dir / "lib_b.json")

    sel2 = GlobalFmhaSelector.from_perf_table_dir(table_dir, env_fingerprint="sm103:GB300:inc")
    mgr2 = FmhaManager(
        attn, fmha_libs=["lib_a", "lib_b"], use_fmha_libs_env=False, fmha_selector=sel2
    )
    assert type(mgr2.select(attn, q, None, None, meta, fwd)).__name__ == "LibBFmha"

    # Verify legacy v1 FmhaLatencyCache JSON still loads cleanly into per-backend tables.
    v1_file = tmp_path / "legacy_v1.json"
    v1_payload = {
        "schema_version": 1,
        "env_fingerprint": "sm103:GB300:inc",
        "entries": [
            {
                "profile": FmhaProfileKey.from_signature(sig, batch_size=8, kv_len=4096).to_dict(),
                "latencies_us": {"lib_a": 19.5, "lib_b": 14.0},
            }
        ],
    }
    v1_file.write_text(json.dumps(v1_payload), encoding="utf-8")
    loaded_v1 = FmhaPerfTableStore.load(v1_file, expected_env_fingerprint="sm103:GB300:inc")
    assert loaded_v1.backend_names == ("lib_a", "lib_b")
    assert loaded_v1.get_table("lib_b").get_exact(sig, 8, 4096) == pytest.approx(14.0)


@pytest.mark.cpu_only
def test_global_selector_compile_cost_tie_break_and_tier1_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Tier-1 max_compile_cost filtering and near-tie compile-cost preference."""
    events: list[tuple] = []
    prebuilt_cls = _make_perf_gated_phased_cls(
        "PrebuiltTieFmha",
        {FmhaPhase.GENERATION},
        events,
        compile_cost=FmhaCompileCost.PREBUILT,
    )
    slow_jit_cls = _make_perf_gated_phased_cls(
        "SlowJitTieFmha",
        {FmhaPhase.GENERATION},
        events,
        compile_cost=FmhaCompileCost.SLOW_JIT,
    )
    _patch_registry(monkeypatch, {"prebuilt": prebuilt_cls, "slow_jit": slow_jit_cls})

    attn = FakeAttention()
    q = torch.empty((10, 128), dtype=torch.bfloat16)
    meta = _make_metadata(
        num_contexts=0,
        num_generations=10,
        kv_lens=torch.full((10,), 6144, dtype=torch.int32),
    )
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    ctx = FmhaSelectionContext.from_request(attn, q, meta, fwd, phase=FmhaPhase.GENERATION)
    sig = FmhaStaticSignature.from_context(ctx)

    # Case 1: SLOW_JIT is 20% faster, but max_compile_cost=FAST_JIT must still skip it in Tier 1.
    store_clear = FmhaPerfTableStore(env_fingerprint="sm103:GB300:trtllm1.0")
    store_clear.get_or_create_table("prebuilt").record(sig, 10, 6144, 30.0)
    store_clear.get_or_create_table("slow_jit").record(sig, 10, 6144, 24.0)

    sel_fast = GlobalFmhaSelector(
        perf_tables=store_clear,
        max_compile_cost=FmhaCompileCost.FAST_JIT,
        env_fingerprint="sm103:GB300:trtllm1.0",
    )
    mgr_fast = FmhaManager(
        attn, fmha_libs=["slow_jit", "prebuilt"], use_fmha_libs_env=False, fmha_selector=sel_fast
    )
    assert type(mgr_fast.select(attn, q, None, None, meta, fwd)).__name__ == "PrebuiltTieFmha"

    sel_slow = GlobalFmhaSelector(
        perf_tables=store_clear,
        max_compile_cost=FmhaCompileCost.SLOW_JIT,
        env_fingerprint="sm103:GB300:trtllm1.0",
    )
    mgr_slow = FmhaManager(
        attn, fmha_libs=["slow_jit", "prebuilt"], use_fmha_libs_env=False, fmha_selector=sel_slow
    )
    assert type(mgr_slow.select(attn, q, None, None, meta, fwd)).__name__ == "SlowJitTieFmha"

    # Case 2: Near-tie (1.8% gap < default 2.0% margin) prefers lower compile_cost PREBUILT;
    # disabling margin (0.0) picks raw argmin SLOW_JIT.
    store_tie = FmhaPerfTableStore(env_fingerprint="sm103:GB300:trtllm1.0")
    store_tie.get_or_create_table("prebuilt").record(sig, 10, 6144, 25.96)
    store_tie.get_or_create_table("slow_jit").record(sig, 10, 6144, 25.50)

    sel_tie = GlobalFmhaSelector(
        perf_tables=store_tie,
        max_compile_cost=FmhaCompileCost.SLOW_JIT,
        env_fingerprint="sm103:GB300:trtllm1.0",
    )
    mgr_tie = FmhaManager(
        attn, fmha_libs=["slow_jit", "prebuilt"], use_fmha_libs_env=False, fmha_selector=sel_tie
    )
    assert type(mgr_tie.select(attn, q, None, None, meta, fwd)).__name__ == "PrebuiltTieFmha"

    sel_raw = GlobalFmhaSelector(
        perf_tables=store_tie,
        max_compile_cost=FmhaCompileCost.SLOW_JIT,
        compile_cost_tie_break_margin=0.0,
        env_fingerprint="sm103:GB300:trtllm1.0",
    )
    mgr_raw = FmhaManager(
        attn, fmha_libs=["slow_jit", "prebuilt"], use_fmha_libs_env=False, fmha_selector=sel_raw
    )
    assert type(mgr_raw.select(attn, q, None, None, meta, fwd)).__name__ == "SlowJitTieFmha"


@pytest.mark.cpu_only
def test_global_selector_prefers_in_range_over_extrapolated_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-range (exact/interpolated) candidates must not be overridden by out-of-range extrapolation."""
    events: list[tuple] = []
    full_range_cls = _make_perf_gated_phased_cls(
        "FullRangeFmha",
        {FmhaPhase.GENERATION},
        events,
        compile_cost=FmhaCompileCost.FAST_JIT,
    )
    partial_range_cls = _make_perf_gated_phased_cls(
        "PartialRangeFmha",
        {FmhaPhase.GENERATION},
        events,
        compile_cost=FmhaCompileCost.SLOW_JIT,
    )
    _patch_registry(monkeypatch, {"full_range": full_range_cls, "partial_range": partial_range_cls})

    attn = FakeAttention()
    q80 = torch.empty((80, 128), dtype=torch.bfloat16)
    meta80 = _make_metadata(
        num_contexts=0,
        num_generations=80,
        kv_lens=torch.full((80,), 8192, dtype=torch.int32),
    )
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    ctx80 = FmhaSelectionContext.from_request(attn, q80, meta80, fwd, phase=FmhaPhase.GENERATION)
    sig = FmhaStaticSignature.from_context(ctx80)

    store = FmhaPerfTableStore(env_fingerprint="sm103:GB300:trtllm1.0")
    t_full = store.get_or_create_table("full_range")
    t_part = store.get_or_create_table("partial_range")
    for kv in (4096, 16384):
        t_full.record(sig, 76, kv, 100.0)
        t_full.record(sig, 96, kv, 220.0)
        t_part.record(sig, 64, kv, 80.0)
        t_part.record(sig, 76, kv, 95.0)

    selector = GlobalFmhaSelector(
        perf_tables=store,
        max_compile_cost=FmhaCompileCost.SLOW_JIT,
        env_fingerprint="sm103:GB300:trtllm1.0",
    )
    manager = FmhaManager(
        attn,
        fmha_libs=["partial_range", "full_range"],
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )
    trace = manager.explain_selection(attn, q80, None, None, meta80, fwd)
    assert trace.selected == "full_range"
    assert trace.selection_tier == "perf_interpolated"


@pytest.mark.cpu_only
def test_gb300_mainstream_perf_tables_fixture() -> None:
    """Validate packaged SM103 (GB300) perf tables across flagship MLA, GQA, sparse, and context workloads."""
    tables_dir = BUILTIN_FMHA_PERF_TABLES_DIR / "sm103"
    store = FmhaPerfTableStore.load_dir(tables_dir)
    assert set(store.backend_names) == {
        "cute_dsl_mla",
        "fallback",
        "gqa_decode",
        "gqa_kv_replica",
        "gqa_kv_replica_fused",
        "gqa_segmented",
        "gqa_split_kv",
        "prims_ts",
        "prims_ts_dsa_sparse_mla",
        "prims_ts_sparse_mla",
    }
    assert len(store) >= 2700

    unique_sigs: set[FmhaStaticSignature] = set()
    for backend_name in store.backend_names:
        table = store.get_table(backend_name)
        assert table is not None
        for sig in table._signatures.values():
            assert sig.sm_version == 103
            unique_sigs.add(sig)
    assert len(unique_sigs) == 23

    def _sig(
        *,
        is_mla: bool,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        v_head_dim: int,
        fp8: bool,
        fp4: bool = False,
        seq_len_q: int = 1,
        tokens_per_block: int = 64,
        sparse_algorithm: str = "",
        phase: str = "generation",
        sliding_window: int = 0,
        has_sinks: bool = False,
        is_chunked_prefill: bool = False,
        kv_replicas: int = 1,
    ) -> FmhaStaticSignature:
        return FmhaStaticSignature(
            sm_version=103,
            is_mla=is_mla,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            has_fp8_kv_cache=fp8,
            has_fp4_kv_cache=fp4,
            q_dtype="bfloat16",
            output_dtype="bfloat16",
            tokens_per_block=tokens_per_block,
            sparse_algorithm=sparse_algorithm,
            phase=phase,
            seq_len_q=seq_len_q,
            sliding_window=sliding_window,
            has_sinks=has_sinks,
            is_chunked_prefill=is_chunked_prefill,
            kv_replicas=kv_replicas,
        )

    mla_all = ("prims_ts", "cute_dsl_mla", "fallback")
    mla_fast = ("cute_dsl_mla", "fallback")
    gqa_all = ("prims_ts", "fallback")

    # DeepSeek-R1 MLA FP8 q=1/q=4 crossovers, 2-wave jump, and 64K+1 extrapolation.
    ds_fp8_q1 = _sig(
        is_mla=True, num_heads=128, num_kv_heads=1, head_dim=576, v_head_dim=512, fp8=True
    )
    p_small = store.predict_candidates(ds_fp8_q1, 1, 1024, mla_all)
    assert min(p_small, key=lambda k: p_small[k].latency_us) == "fallback"
    p_p2 = store.predict_candidates(ds_fp8_q1, 32, 16384, mla_all)
    assert min(p_p2, key=lambda k: p_p2[k].latency_us) == "cute_dsl_mla"
    p_np2_fast = store.predict_candidates(ds_fp8_q1, 10, 6144, mla_fast)
    assert min(p_np2_fast, key=lambda k: p_np2_fast[k].latency_us) == "cute_dsl_mla"
    assert p_np2_fast["cute_dsl_mla"].mode == "interpolated"
    p_np2_all = store.predict_candidates(ds_fp8_q1, 10, 6144, mla_all)
    assert min(p_np2_all, key=lambda k: p_np2_all[k].latency_us) == "prims_ts"
    p_w2 = store.predict_candidates(ds_fp8_q1, 80, 8192, mla_all)
    assert min(p_w2, key=lambda k: p_w2[k].latency_us) == "cute_dsl_mla"
    p_64k1 = store.predict_candidates(ds_fp8_q1, 16, 65537, mla_all)
    assert min(p_64k1, key=lambda k: p_64k1[k].latency_us) == "cute_dsl_mla"
    assert p_64k1["cute_dsl_mla"].mode == "extrapolated"

    p_ds_q4 = store.predict_candidates(
        _sig(
            is_mla=True,
            num_heads=128,
            num_kv_heads=1,
            head_dim=576,
            v_head_dim=512,
            fp8=True,
            seq_len_q=4,
        ),
        5,
        8192,
        mla_all,
    )
    assert min(p_ds_q4, key=lambda k: p_ds_q4[k].latency_us) == "prims_ts"
    p_mla_ctx = store.predict_candidates(
        _sig(
            is_mla=True,
            num_heads=128,
            num_kv_heads=128,
            head_dim=192,
            v_head_dim=128,
            fp8=False,
            seq_len_q=0,
            phase="context",
        ),
        1,
        4096,
        ("prims_ts", "fallback"),
    )
    assert set(p_mla_ctx.keys()) == {"prims_ts", "fallback"}

    # Llama-3 / Qwen3 GQA Decode, Context, Chunked Prefill, and gqa_segmented win at long KV.
    p_llama_fp8 = store.predict_candidates(
        _sig(is_mla=False, num_heads=64, num_kv_heads=8, head_dim=128, v_head_dim=128, fp8=True),
        22,
        8192,
        gqa_all,
    )
    assert min(p_llama_fp8, key=lambda k: p_llama_fp8[k].latency_us) == "prims_ts"
    p_ctx_bf16 = store.predict_candidates(
        _sig(
            is_mla=False,
            num_heads=64,
            num_kv_heads=8,
            head_dim=128,
            v_head_dim=128,
            fp8=False,
            seq_len_q=0,
            phase="context",
        ),
        3,
        3072,
        ("prims_ts", "fallback"),
    )
    assert set(p_ctx_bf16.keys()) == {"prims_ts", "fallback"}
    p_chunked = store.predict_candidates(
        _sig(
            is_mla=False,
            num_heads=64,
            num_kv_heads=8,
            head_dim=128,
            v_head_dim=128,
            fp8=False,
            seq_len_q=0,
            phase="context",
            is_chunked_prefill=True,
        ),
        8,
        2048,
        ("prims_ts",),
    )
    assert set(p_chunked.keys()) == {"prims_ts"}
    p_seg = store.predict_candidates(
        _sig(
            is_mla=False,
            num_heads=64,
            num_kv_heads=8,
            head_dim=128,
            v_head_dim=128,
            fp8=True,
            seq_len_q=4,
        ),
        2,
        65536,
        ("gqa_segmented", "gqa_decode", "prims_ts", "fallback"),
    )
    assert min(p_seg, key=lambda k: p_seg[k].latency_us) == "gqa_segmented"

    # Qwen3-Next D=256: gqa_split_kv and TP=4 gqa_kv_replica_fused vs local fallback.
    p_skv = store.predict_candidates(
        _sig(is_mla=False, num_heads=8, num_kv_heads=1, head_dim=256, v_head_dim=256, fp8=True),
        2,
        8192,
        ("gqa_split_kv", "gqa_decode"),
    )
    assert set(p_skv.keys()) == {"gqa_split_kv", "gqa_decode"}
    p_rep_tp4 = store.predict_candidates(
        _sig(
            is_mla=False,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
            v_head_dim=256,
            fp8=True,
            seq_len_q=1,
            kv_replicas=4,
        ),
        16,
        16384,
        ("gqa_kv_replica_fused", "gqa_kv_replica", "gqa_decode", "fallback"),
    )
    assert set(p_rep_tp4.keys()) == {
        "gqa_kv_replica_fused",
        "gqa_kv_replica",
        "gqa_decode",
        "fallback",
    }
    assert min(p_rep_tp4, key=lambda k: p_rep_tp4[k].latency_us) == "gqa_kv_replica_fused"

    # GPT-OSS D=64 SWA + Sinks, DSA NVFP4 crossover (H=8 vs H=64), and DeepSeek-V4 sparse MLA.
    p_swa = store.predict_candidates(
        _sig(
            is_mla=False,
            num_heads=64,
            num_kv_heads=8,
            head_dim=64,
            v_head_dim=64,
            fp8=False,
            sliding_window=128,
            has_sinks=True,
        ),
        8,
        4096,
        ("fallback",),
    )
    assert set(p_swa.keys()) == {"fallback"}
    p_dsa_h8 = store.predict_candidates(
        _sig(
            is_mla=True,
            num_heads=8,
            num_kv_heads=1,
            head_dim=576,
            v_head_dim=512,
            fp8=False,
            fp4=True,
            sparse_algorithm="dsa",
        ),
        16,
        16384,
        ("prims_ts_dsa_sparse_mla", "fallback"),
    )
    assert min(p_dsa_h8, key=lambda k: p_dsa_h8[k].latency_us) == "fallback"
    p_dsa_h64 = store.predict_candidates(
        _sig(
            is_mla=True,
            num_heads=64,
            num_kv_heads=1,
            head_dim=576,
            v_head_dim=512,
            fp8=False,
            fp4=True,
            sparse_algorithm="dsa",
        ),
        8,
        8192,
        ("prims_ts_dsa_sparse_mla", "fallback"),
    )
    assert min(p_dsa_h64, key=lambda k: p_dsa_h64[k].latency_us) == "prims_ts_dsa_sparse_mla"
    p_dsv4 = store.predict_candidates(
        _sig(
            is_mla=True,
            num_heads=16,
            num_kv_heads=1,
            head_dim=512,
            v_head_dim=512,
            fp8=True,
            tokens_per_block=128,
            sparse_algorithm="deepseek_v4",
        ),
        8,
        8192,
        ("prims_ts_sparse_mla", "fallback"),
    )
    assert set(p_dsv4.keys()) == {"prims_ts_sparse_mla", "fallback"}


@pytest.mark.cpu_only
def test_b100_mainstream_perf_tables_fixture() -> None:
    """Validate packaged SM100 perf tables across all 11 backends and 23-sig parity with SM103."""
    b100_dir = BUILTIN_FMHA_PERF_TABLES_DIR / "sm100"
    gb300_dir = BUILTIN_FMHA_PERF_TABLES_DIR / "sm103"
    store = FmhaPerfTableStore.load_dir(b100_dir)
    gb300_store = FmhaPerfTableStore.load_dir(gb300_dir)

    assert set(store.backend_names) == {
        "cute_dsl_mla",
        "fallback",
        "flash_attn4_generation",
        "gqa_decode",
        "gqa_kv_replica",
        "gqa_kv_replica_fused",
        "gqa_segmented",
        "gqa_split_kv",
        "prims_ts",
        "prims_ts_dsa_sparse_mla",
        "prims_ts_sparse_mla",
    }
    assert len(store) >= 1200

    def _sig_no_sm(sig: FmhaStaticSignature) -> tuple[tuple[str, object], ...]:
        d = sig.to_dict()
        d.pop("sm_version", None)
        return tuple(sorted(d.items()))

    b100_sigs_no_sm: set[tuple[tuple[str, object], ...]] = set()
    gb300_sigs_no_sm: set[tuple[tuple[str, object], ...]] = set()
    for backend_name in store.backend_names:
        table = store.get_table(backend_name)
        assert table is not None
        for sig in table._signatures.values():
            assert sig.sm_version == 100
            b100_sigs_no_sm.add(_sig_no_sm(sig))
    for backend_name in gb300_store.backend_names:
        table = gb300_store.get_table(backend_name)
        assert table is not None
        for sig in table._signatures.values():
            assert sig.sm_version == 103
            gb300_sigs_no_sm.add(_sig_no_sm(sig))

    assert len(b100_sigs_no_sm) == 23
    assert b100_sigs_no_sm == gb300_sigs_no_sm

    def _sig(
        *,
        is_mla: bool,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        v_head_dim: int,
        fp8: bool,
        fp4: bool = False,
        seq_len_q: int = 1,
        tokens_per_block: int = 64,
        sparse_algorithm: str = "",
        phase: str = "generation",
        sliding_window: int = 0,
        has_sinks: bool = False,
        is_chunked_prefill: bool = False,
        kv_replicas: int = 1,
    ) -> FmhaStaticSignature:
        return FmhaStaticSignature(
            sm_version=100,
            is_mla=is_mla,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            has_fp8_kv_cache=fp8,
            has_fp4_kv_cache=fp4,
            q_dtype="bfloat16",
            output_dtype="bfloat16",
            tokens_per_block=tokens_per_block,
            sparse_algorithm=sparse_algorithm,
            phase=phase,
            seq_len_q=seq_len_q,
            sliding_window=sliding_window,
            has_sinks=has_sinks,
            is_chunked_prefill=is_chunked_prefill,
            kv_replicas=kv_replicas,
        )

    # Dense GQA + opt-in FlashAttention-4 (FA4) win on SM100 spec-decode q=4 B=32 KV=1024.
    p_fa4_spec = store.predict_candidates(
        _sig(
            is_mla=False,
            num_heads=64,
            num_kv_heads=8,
            head_dim=128,
            v_head_dim=128,
            fp8=False,
            seq_len_q=4,
        ),
        32,
        1024,
        ("flash_attn4_generation", "fallback"),
    )
    assert min(p_fa4_spec, key=lambda k: p_fa4_spec[k].latency_us) == "flash_attn4_generation"

    # Dense MLA Decode & Context competition.
    p_mla = store.predict_candidates(
        _sig(is_mla=True, num_heads=128, num_kv_heads=1, head_dim=576, v_head_dim=512, fp8=True),
        8,
        4096,
        ("prims_ts", "cute_dsl_mla", "fallback"),
    )
    assert {"prims_ts", "cute_dsl_mla"}.issubset(p_mla.keys())
    p_mla_ctx = store.predict_candidates(
        _sig(
            is_mla=True,
            num_heads=128,
            num_kv_heads=128,
            head_dim=192,
            v_head_dim=128,
            fp8=True,
            phase="context",
            seq_len_q=0,
        ),
        1,
        4096,
        ("prims_ts", "fallback"),
    )
    assert set(p_mla_ctx.keys()) == {"prims_ts", "fallback"}

    # DSA NVFP4 SM100 crossover: H=8 -> fallback, H=64 -> prims_ts_dsa_sparse_mla.
    p_dsa_h8 = store.predict_candidates(
        _sig(
            is_mla=True,
            num_heads=8,
            num_kv_heads=1,
            head_dim=576,
            v_head_dim=512,
            fp8=False,
            fp4=True,
            sparse_algorithm="dsa",
        ),
        8,
        8192,
        ("prims_ts_dsa_sparse_mla", "fallback"),
    )
    assert min(p_dsa_h8, key=lambda k: p_dsa_h8[k].latency_us) == "fallback"
    p_dsa_h64 = store.predict_candidates(
        _sig(
            is_mla=True,
            num_heads=64,
            num_kv_heads=1,
            head_dim=576,
            v_head_dim=512,
            fp8=False,
            fp4=True,
            sparse_algorithm="dsa",
        ),
        8,
        8192,
        ("prims_ts_dsa_sparse_mla", "fallback"),
    )
    assert min(p_dsa_h64, key=lambda k: p_dsa_h64[k].latency_us) == "prims_ts_dsa_sparse_mla"

    # DS-V4, SWA+Sinks, Chunked Prefill, gqa_split_kv, gqa_segmented, and TP=4 gqa_kv_replica_fused.
    p_dsv4 = store.predict_candidates(
        _sig(
            is_mla=True,
            num_heads=16,
            num_kv_heads=1,
            head_dim=512,
            v_head_dim=512,
            fp8=True,
            tokens_per_block=128,
            sparse_algorithm="deepseek_v4",
        ),
        8,
        8192,
        ("prims_ts_sparse_mla", "fallback"),
    )
    assert set(p_dsv4.keys()) == {"prims_ts_sparse_mla", "fallback"}
    p_swa = store.predict_candidates(
        _sig(
            is_mla=False,
            num_heads=64,
            num_kv_heads=8,
            head_dim=64,
            v_head_dim=64,
            fp8=False,
            sliding_window=128,
            has_sinks=True,
        ),
        8,
        4096,
        ("fallback",),
    )
    assert set(p_swa.keys()) == {"fallback"}
    p_chunked = store.predict_candidates(
        _sig(
            is_mla=False,
            num_heads=64,
            num_kv_heads=8,
            head_dim=128,
            v_head_dim=128,
            fp8=False,
            phase="context",
            seq_len_q=0,
            is_chunked_prefill=True,
        ),
        8,
        2048,
        ("prims_ts",),
    )
    assert set(p_chunked.keys()) == {"prims_ts"}
    p_skv = store.predict_candidates(
        _sig(is_mla=False, num_heads=8, num_kv_heads=1, head_dim=256, v_head_dim=256, fp8=True),
        2,
        8192,
        ("gqa_split_kv",),
    )
    assert "gqa_split_kv" in p_skv and p_skv["gqa_split_kv"].latency_us > 0.0
    p_seg = store.predict_candidates(
        _sig(is_mla=False, num_heads=6, num_kv_heads=1, head_dim=256, v_head_dim=256, fp8=True),
        1,
        65536,
        ("gqa_segmented", "gqa_decode", "fallback"),
    )
    assert min(p_seg, key=lambda k: p_seg[k].latency_us) == "gqa_segmented"
    p_rep_tp4 = store.predict_candidates(
        _sig(
            is_mla=False,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
            v_head_dim=256,
            fp8=True,
            seq_len_q=4,
            kv_replicas=4,
        ),
        32,
        32768,
        ("gqa_kv_replica_fused", "gqa_kv_replica", "gqa_decode", "fallback"),
    )
    assert min(p_rep_tp4, key=lambda k: p_rep_tp4[k].latency_us) == "gqa_kv_replica_fused"

    # Clean SM100 vs SM103 isolation: sm_version=103 queries return empty on SM100-only store.
    assert (
        store.predict_candidates(
            FmhaStaticSignature(
                sm_version=103,
                is_mla=False,
                num_heads=64,
                num_kv_heads=8,
                head_dim=128,
                v_head_dim=128,
                has_fp8_kv_cache=False,
                has_fp4_kv_cache=False,
                q_dtype="bfloat16",
                output_dtype="bfloat16",
                tokens_per_block=64,
                sparse_algorithm="",
                phase="generation",
                seq_len_q=1,
            ),
            8,
            4096,
            ("prims_ts", "fallback"),
        )
        == {}
    )


@pytest.mark.cpu_only
def test_vr200_mainstream_perf_tables_fixture() -> None:
    """Validate packaged SM107 (VR200) perf tables, 3-way parity, multi-SM merge, and SM107 rules."""
    assert default_perf_tables_dir(100) == BUILTIN_FMHA_PERF_TABLES_DIR / "sm100"
    assert default_perf_tables_dir(103) == BUILTIN_FMHA_PERF_TABLES_DIR / "sm103"
    assert default_perf_tables_dir(107) == BUILTIN_FMHA_PERF_TABLES_DIR / "sm107"
    assert default_perf_tables_dir(999) == BUILTIN_FMHA_PERF_TABLES_DIR

    b100_store = FmhaPerfTableStore.load_dir(BUILTIN_FMHA_PERF_TABLES_DIR / "sm100")
    gb300_store = FmhaPerfTableStore.load_dir(BUILTIN_FMHA_PERF_TABLES_DIR / "sm103")
    vr200_store = FmhaPerfTableStore.load_dir(BUILTIN_FMHA_PERF_TABLES_DIR / "sm107")
    merged_store = FmhaPerfTableStore.load_dir(BUILTIN_FMHA_PERF_TABLES_DIR)
    assert len(merged_store) == len(b100_store) + len(gb300_store) + len(vr200_store)

    assert set(vr200_store.backend_names) == {
        "cute_dsl_mla",
        "fallback",
        "gqa_decode",
        "gqa_kv_replica",
        "gqa_kv_replica_fused",
        "gqa_segmented",
        "gqa_split_kv",
        "prims_ts",
        "prims_ts_dsa_sparse_mla",
    }
    assert len(vr200_store) >= 1000

    def _sigs_no_sm(
        store: FmhaPerfTableStore, expected_sm: int
    ) -> set[tuple[tuple[str, object], ...]]:
        out: set[tuple[tuple[str, object], ...]] = set()
        for backend_name in store.backend_names:
            table = store.get_table(backend_name)
            assert table is not None
            for sig in table._signatures.values():
                assert sig.sm_version == expected_sm
                d = sig.to_dict()
                d.pop("sm_version", None)
                out.add(tuple(sorted(d.items())))
        return out

    b100_sigs = _sigs_no_sm(b100_store, 100)
    gb300_sigs = _sigs_no_sm(gb300_store, 103)
    vr200_sigs = _sigs_no_sm(vr200_store, 107)
    assert len(vr200_sigs) == 23
    assert vr200_sigs == b100_sigs == gb300_sigs

    def _sig(
        *,
        is_mla: bool,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        v_head_dim: int,
        fp8: bool,
        fp4: bool = False,
        seq_len_q: int = 1,
        tokens_per_block: int = 64,
        sparse_algorithm: str = "",
        phase: str = "generation",
        sliding_window: int = 0,
        has_sinks: bool = False,
        is_chunked_prefill: bool = False,
        kv_replicas: int = 1,
    ) -> FmhaStaticSignature:
        return FmhaStaticSignature(
            sm_version=107,
            is_mla=is_mla,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            has_fp8_kv_cache=fp8,
            has_fp4_kv_cache=fp4,
            q_dtype="bfloat16",
            output_dtype="bfloat16",
            tokens_per_block=tokens_per_block,
            sparse_algorithm=sparse_algorithm,
            phase=phase,
            seq_len_q=seq_len_q,
            sliding_window=sliding_window,
            has_sinks=has_sinks,
            is_chunked_prefill=is_chunked_prefill,
            kv_replicas=kv_replicas,
        )

    # DS-R1 FP8 q=1 3-way crossover on VR200: fallback (small B/short KV) -> cute_dsl_mla -> prims_ts.
    mla_fp8_q1 = _sig(
        is_mla=True, num_heads=128, num_kv_heads=1, head_dim=576, v_head_dim=512, fp8=True
    )
    p_small = vr200_store.predict_candidates(
        mla_fp8_q1, 1, 512, ("prims_ts", "cute_dsl_mla", "fallback")
    )
    assert min(p_small, key=lambda k: p_small[k].latency_us) == "fallback"
    p_long = vr200_store.predict_candidates(mla_fp8_q1, 4, 16384, ("prims_ts", "cute_dsl_mla"))
    assert min(p_long, key=lambda k: p_long[k].latency_us) == "cute_dsl_mla"
    p_large = vr200_store.predict_candidates(mla_fp8_q1, 64, 1024, ("prims_ts", "cute_dsl_mla"))
    assert min(p_large, key=lambda k: p_large[k].latency_us) == "prims_ts"

    # DS-R1 FP8 MTP-3 spec decode (q=4) large batch favors prims_ts.
    mla_fp8_q4 = _sig(
        is_mla=True,
        num_heads=128,
        num_kv_heads=1,
        head_dim=576,
        v_head_dim=512,
        fp8=True,
        seq_len_q=4,
    )
    p_q4 = vr200_store.predict_candidates(mla_fp8_q4, 16, 1024, ("prims_ts", "cute_dsl_mla"))
    assert min(p_q4, key=lambda k: p_q4[k].latency_us) == "prims_ts"

    # GQA Context BF16 on SM107: prims_ts outperforms fallback.
    p_gqa_ctx = vr200_store.predict_candidates(
        _sig(
            is_mla=False,
            num_heads=64,
            num_kv_heads=8,
            head_dim=128,
            v_head_dim=128,
            fp8=False,
            phase="context",
            seq_len_q=0,
        ),
        1,
        4096,
        ("prims_ts", "fallback"),
    )
    assert min(p_gqa_ctx, key=lambda k: p_gqa_ctx[k].latency_us) == "prims_ts"

    # DSA NVFP4 SM107 crossover: H=8 -> fallback, H=64 -> prims_ts_dsa_sparse_mla.
    p_dsa_h8 = vr200_store.predict_candidates(
        _sig(
            is_mla=True,
            num_heads=8,
            num_kv_heads=1,
            head_dim=576,
            v_head_dim=512,
            fp8=False,
            fp4=True,
            sparse_algorithm="dsa",
        ),
        8,
        8192,
        ("prims_ts_dsa_sparse_mla", "fallback"),
    )
    assert min(p_dsa_h8, key=lambda k: p_dsa_h8[k].latency_us) == "fallback"
    p_dsa_h64 = vr200_store.predict_candidates(
        _sig(
            is_mla=True,
            num_heads=64,
            num_kv_heads=1,
            head_dim=576,
            v_head_dim=512,
            fp8=False,
            fp4=True,
            sparse_algorithm="dsa",
        ),
        8,
        8192,
        ("prims_ts_dsa_sparse_mla", "fallback"),
    )
    assert min(p_dsa_h64, key=lambda k: p_dsa_h64[k].latency_us) == "prims_ts_dsa_sparse_mla"

    # Dedicated GQA D=256 and TP=4 kv_replicas=4 fused winner on VR200.
    p_skv = vr200_store.predict_candidates(
        _sig(is_mla=False, num_heads=8, num_kv_heads=1, head_dim=256, v_head_dim=256, fp8=True),
        2,
        8192,
        ("gqa_split_kv", "gqa_segmented", "gqa_decode"),
    )
    assert {"gqa_split_kv", "gqa_segmented", "gqa_decode"}.issubset(p_skv.keys())
    p_rep_tp4 = vr200_store.predict_candidates(
        _sig(
            is_mla=False,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
            v_head_dim=256,
            fp8=True,
            seq_len_q=4,
            kv_replicas=4,
        ),
        32,
        32768,
        ("gqa_kv_replica_fused", "gqa_kv_replica"),
    )
    assert min(p_rep_tp4, key=lambda k: p_rep_tp4[k].latency_us) == "gqa_kv_replica_fused"

    # SM107 vs SM103 isolation.
    assert (
        vr200_store.predict_candidates(
            FmhaStaticSignature(
                sm_version=103,
                is_mla=False,
                num_heads=64,
                num_kv_heads=8,
                head_dim=128,
                v_head_dim=128,
                has_fp8_kv_cache=False,
                has_fp4_kv_cache=False,
                q_dtype="bfloat16",
                output_dtype="bfloat16",
                tokens_per_block=64,
                sparse_algorithm="",
                phase="generation",
                seq_len_q=1,
            ),
            8,
            4096,
            ("prims_ts", "fallback"),
        )
        == {}
    )

    # Verify VR200-calibrated DeepSeek-R1 SM107 declarative rules align with the 3-way crossover.
    policy = FmhaSelectionPolicy.from_file(_EXAMPLE_RULES)
    candidates = ("prims_ts", "cute_dsl_mla", "trtllm_gen")
    for batch, kv_len, seq_q, expected_first in (
        (1, 512, 1, "trtllm_gen"),
        (8, 2048, 4, "trtllm_gen"),
        (4, 16384, 1, "cute_dsl_mla"),
        (1, 16384, 4, "cute_dsl_mla"),
        (64, 1024, 1, "prims_ts"),
        (16, 1024, 4, "prims_ts"),
    ):
        ctx = FmhaSelectionContext(
            phase="generation",
            sm_version=107,
            is_mla=True,
            num_heads=128,
            num_kv_heads=1,
            head_dim=576,
            v_head_dim=512,
            has_fp8_kv_cache=True,
            generation_batch_size=batch,
            generation_seq_len_q=seq_q,
            max_kv_len=kv_len,
        )
        ranked, _ = policy.rank_library_names(ctx, candidates)
        assert ranked[0] == expected_first, (batch, kv_len, seq_q, ranked)


@pytest.mark.cpu_only
def test_kv_replicas_signature_and_local_fallback() -> None:
    """kv_replicas=1 is omitted/defaulted for backwards compatibility, and kv_replicas>1
    queries match exact replica tables while falling back to kv_replicas=1 for local backends."""
    base_sig = FmhaStaticSignature(
        sm_version=100,
        is_mla=False,
        num_heads=8,
        num_kv_heads=1,
        head_dim=256,
        v_head_dim=256,
        has_fp8_kv_cache=True,
        has_fp4_kv_cache=False,
        q_dtype="bfloat16",
        output_dtype="bfloat16",
        tokens_per_block=64,
        sparse_algorithm="",
        phase="generation",
        seq_len_q=1,
    )
    assert base_sig.kv_replicas == 1
    d_base = base_sig.to_dict()
    d_legacy = {k: v for k, v in d_base.items() if k != "kv_replicas"}
    assert FmhaStaticSignature.from_dict(d_legacy) == base_sig

    rep_sig = FmhaStaticSignature(**{**d_base, "kv_replicas": 4})
    assert rep_sig.kv_replicas == 4
    assert FmhaStaticSignature.from_dict(rep_sig.to_dict()) == rep_sig
    assert rep_sig != base_sig

    store = FmhaPerfTableStore()
    store.get_or_create_table("gqa_decode").record(base_sig, 8, 16384, 50.0)
    store.get_or_create_table("gqa_kv_replica").record(rep_sig, 8, 16384, 30.0)
    store.get_or_create_table("gqa_kv_replica_fused").record(rep_sig, 8, 16384, 22.0)

    preds = store.predict_candidates(
        rep_sig, 8, 16384, ("gqa_kv_replica_fused", "gqa_kv_replica", "gqa_decode")
    )
    assert set(preds.keys()) == {"gqa_kv_replica_fused", "gqa_kv_replica", "gqa_decode"}
    assert preds["gqa_kv_replica_fused"].latency_us == pytest.approx(22.0)
    assert preds["gqa_kv_replica"].latency_us == pytest.approx(30.0)
    assert preds["gqa_decode"].latency_us == pytest.approx(50.0)
    assert min(preds, key=lambda k: preds[k].latency_us) == "gqa_kv_replica_fused"

    # A local query (kv_replicas=1) must never match kv_replicas=4 replica-only entries.
    local_preds = store.predict_candidates(
        base_sig, 8, 16384, ("gqa_kv_replica_fused", "gqa_kv_replica", "gqa_decode")
    )
    assert set(local_preds.keys()) == {"gqa_decode"}


@pytest.mark.cpu_only
def test_backend_perf_table_suppresses_interior_kv_spike() -> None:
    """Isolated non-monotonic KV timing spikes should not skew interpolated predictions."""
    sig = FmhaStaticSignature(
        sm_version=103,
        is_mla=True,
        num_heads=16,
        num_kv_heads=1,
        head_dim=512,
        v_head_dim=512,
        has_fp8_kv_cache=True,
        has_fp4_kv_cache=False,
        q_dtype="bfloat16",
        output_dtype="bfloat16",
        tokens_per_block=128,
        sparse_algorithm="deepseek_v4",
        phase="generation",
        seq_len_q=4,
    )
    table = BackendPerfTable(backend="fallback")
    # Simulate an isolated transient GPU clock spike at KV=16384 (22.35 us vs ~16 us neighbors).
    table.record(sig, 8, 4096, 16.82)
    table.record(sig, 8, 16384, 22.35)
    table.record(sig, 8, 65536, 14.74)
    table.record(sig, 12, 4096, 17.50)
    table.record(sig, 12, 16384, 17.60)
    table.record(sig, 12, 65536, 17.40)

    pred = table.predict(sig, 10, 8192)
    assert pred is not None
    assert pred.mode == "interpolated"
    # Without spike suppression, KV=8192 at B=8 would interpolate to 18.66 us (mean ~18.1 us).
    assert 16.5 <= pred.latency_us <= 17.6

    # Also verify a monotonic-but-spiked KV sample (e.g., clock-ramp spike at KV=16384 that stays
    # below KV=32768 but exceeds the linear KV secant by >25%) is dampened to the secant line.
    gqa_sig = FmhaStaticSignature(
        sm_version=103,
        is_mla=False,
        num_heads=64,
        num_kv_heads=8,
        head_dim=128,
        v_head_dim=128,
        has_fp8_kv_cache=False,
        has_fp4_kv_cache=False,
        q_dtype="bfloat16",
        output_dtype="bfloat16",
        tokens_per_block=64,
        sparse_algorithm="",
        phase="generation",
        seq_len_q=1,
    )
    gqa_table = BackendPerfTable(backend="fallback")
    gqa_table.record(gqa_sig, 39, 7168, 188.01)
    gqa_table.record(gqa_sig, 39, 16384, 568.93)  # +38% above secant (~412.6 us), < 811.91 us
    gqa_table.record(gqa_sig, 39, 32768, 811.91)
    gqa_table.record(gqa_sig, 48, 7168, 202.02)
    gqa_table.record(gqa_sig, 48, 16384, 445.85)
    gqa_table.record(gqa_sig, 48, 32768, 893.77)

    gqa_pred = gqa_table.predict(gqa_sig, 40, 12288)
    assert gqa_pred is not None
    assert gqa_pred.mode == "interpolated"
    # Without secant spike suppression, this jumps to ~393 us (>25% error); dampened is ~315 us.
    assert 305.0 <= gqa_pred.latency_us <= 325.0


@pytest.mark.cpu_only
def test_static_signature_extended_dimensions_roundtrip_and_isolation() -> None:
    """Sliding window, sinks, cross-attention, and chunked prefill must isolate signatures cleanly."""
    base = FmhaStaticSignature(
        sm_version=103,
        is_mla=False,
        num_heads=64,
        num_kv_heads=8,
        head_dim=64,
        v_head_dim=64,
        has_fp8_kv_cache=False,
        has_fp4_kv_cache=False,
        q_dtype="bfloat16",
        output_dtype="bfloat16",
        tokens_per_block=64,
        sparse_algorithm="",
        phase="generation",
        seq_len_q=1,
    )
    # Default values are omitted from serialized dicts for backward compatibility.
    base_dict = base.to_dict()
    assert "sliding_window" not in base_dict
    assert "has_sinks" not in base_dict
    assert "is_cross" not in base_dict
    assert "is_chunked_prefill" not in base_dict
    assert FmhaStaticSignature.from_dict(base_dict) == base

    swa_sinks = FmhaStaticSignature(
        sm_version=103,
        is_mla=False,
        num_heads=64,
        num_kv_heads=8,
        head_dim=64,
        v_head_dim=64,
        has_fp8_kv_cache=False,
        has_fp4_kv_cache=False,
        q_dtype="bfloat16",
        output_dtype="bfloat16",
        tokens_per_block=64,
        sparse_algorithm="",
        phase="generation",
        seq_len_q=1,
        sliding_window=128,
        has_sinks=True,
    )
    cross = FmhaStaticSignature(
        sm_version=103,
        is_mla=False,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        v_head_dim=128,
        has_fp8_kv_cache=False,
        has_fp4_kv_cache=False,
        q_dtype="bfloat16",
        output_dtype="bfloat16",
        tokens_per_block=64,
        sparse_algorithm="",
        phase="generation",
        seq_len_q=1,
        is_cross=True,
    )
    chunked = FmhaStaticSignature(
        sm_version=103,
        is_mla=False,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        v_head_dim=128,
        has_fp8_kv_cache=True,
        has_fp4_kv_cache=False,
        q_dtype="bfloat16",
        output_dtype="bfloat16",
        tokens_per_block=64,
        sparse_algorithm="",
        phase="context",
        seq_len_q=0,
        is_chunked_prefill=True,
    )
    assert FmhaStaticSignature.from_dict(swa_sinks.to_dict()) == swa_sinks
    assert FmhaStaticSignature.from_dict(cross.to_dict()) == cross
    assert FmhaStaticSignature.from_dict(chunked.to_dict()) == chunked
    assert base != swa_sinks

    table = BackendPerfTable(backend="fallback")
    table.record(base, 8, 4096, 50.0)
    table.record(swa_sinks, 8, 4096, 12.0)
    table.record(cross, 8, 4096, 30.0)
    table.record(chunked, 1, 4096, 95.0)
    reloaded = BackendPerfTable.from_dict(table.to_dict())
    assert reloaded.predict(base, 8, 4096).latency_us == pytest.approx(50.0)
    assert reloaded.predict(swa_sinks, 8, 4096).latency_us == pytest.approx(12.0)
    assert reloaded.predict(cross, 8, 4096).latency_us == pytest.approx(30.0)
    assert reloaded.predict(chunked, 1, 4096).latency_us == pytest.approx(95.0)

    # FmhaSelectionContext.from_request extracts sliding_window, has_sinks, is_cross, is_chunked_prefill.
    attn = SimpleNamespace(
        is_mla_enable=False,
        num_heads=64,
        num_kv_heads=8,
        head_dim=64,
        v_head_dim=64,
        kv_cache_dtype="auto",
        has_fp8_kv_cache=False,
        has_fp4_kv_cache=False,
        sparse_params=None,
    )
    q = SimpleNamespace(shape=(8, 4096), dtype="torch.bfloat16")
    out = SimpleNamespace(dtype="torch.bfloat16")
    meta = SimpleNamespace(
        num_contexts=1,
        num_generations=0,
        max_seq_len=8192,
        tokens_per_block=64,
        beam_width=1,
        is_cross=True,
        num_cached_tokens_per_seq=[2048],
        kv_lens_runtime=None,
    )
    fwd = SimpleNamespace(
        attention_input_type="context_only",
        attention_window_size=128,
        attention_sinks=object(),
        output=out,
        output_sf=None,
        kv_append=None,
    )
    ctx = FmhaSelectionContext.from_request(
        attn, q, meta, fwd, phase=FmhaPhase.CONTEXT, max_kv_len=4096, sm_version=103
    )
    assert ctx.sliding_window == 128
    assert ctx.has_sinks is True
    assert ctx.is_cross is True
    assert ctx.is_chunked_prefill is True
    sig = FmhaStaticSignature.from_context(ctx)
    assert sig.sliding_window == 128
    assert sig.has_sinks is True
    assert sig.is_cross is True
    assert sig.is_chunked_prefill is True
    # Generation phase forces is_chunked_prefill=False.
    gen_ctx = FmhaSelectionContext.from_request(
        attn, q, meta, fwd, phase=FmhaPhase.GENERATION, max_kv_len=4096, sm_version=103
    )
    assert FmhaStaticSignature.from_context(gen_ctx).is_chunked_prefill is False


@pytest.mark.cpu_only
def test_modeling_v2_load_target_fmha_config_perf_tables_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_target_fmha_config resolves sibling rules, default perf tables, and env overrides."""
    from tensorrt_llm._torch.attention.backends.fmha.global_selector import (
        FMHA_GLOBAL_SELECTOR_ENV,
        FMHA_PERF_TABLE_PATH_ENV,
        GlobalFmhaSelector,
    )
    from tensorrt_llm._torch.attention.backends.fmha.interface import FmhaCompileCost
    from tensorrt_llm._torch.modeling_v2._fmha_selection import (
        FMHA_MAX_COMPILE_COST_ENV,
        ModelingV2FmhaConfig,
    )

    monkeypatch.delenv(FMHA_GLOBAL_SELECTOR_ENV, raising=False)
    monkeypatch.delenv(FMHA_PERF_TABLE_PATH_ENV, raising=False)
    monkeypatch.delenv(FMHA_MAX_COMPILE_COST_ENV, raising=False)

    # Empty target with missing_ok=True returns an inert config (zero-overhead fast path).
    empty_dir = tmp_path / "empty_target"
    empty_dir.mkdir()
    inert = load_target_fmha_config(empty_dir, missing_ok=True)
    assert isinstance(inert, ModelingV2FmhaConfig)
    assert not inert.has_selector
    assert inert.fmha_libs is None
    assert inert.thop_attention_kwargs() == {"fmha_config": inert}

    # Target with sibling fmha_rules.json defaults to pure declarative FmhaSelectionPolicy.
    gb300_tables = BUILTIN_FMHA_PERF_TABLES_DIR / "sm103"
    target_dir = tmp_path / "ds_target"
    target_dir.mkdir()
    (target_dir / "fmha_rules.json").write_text(_EXAMPLE_RULES.read_text(encoding="utf-8"))

    rules_only = load_target_fmha_config(target_dir)
    assert rules_only.has_selector
    assert isinstance(rules_only.fmha_selector, FmhaSelectionPolicy)

    # Default perf-table resolution falls back to packaged perf_tables and is overridden by TRTLLM_FMHA_PERF_TABLE_PATH.
    assert resolve_perf_table_path(103) == gb300_tables
    monkeypatch.setenv(FMHA_PERF_TABLE_PATH_ENV, str(gb300_tables))
    assert resolve_perf_table_path(100) == gb300_tables

    # use_global_selector=True combines sibling fmha_rules.json with resolved perf tables.
    cfg = load_target_fmha_config(target_dir, use_global_selector=True)
    assert cfg.has_selector
    assert isinstance(cfg.fmha_selector, GlobalFmhaSelector)
    assert isinstance(cfg.fmha_selector.prior_policy, FmhaSelectionPolicy)
    assert cfg.fmha_selector.max_compile_cost == FmhaCompileCost.FAST_JIT
    assert cfg.fmha_selector.perf_table_path == gb300_tables
    assert len(cfg.fmha_selector.perf_tables) >= 2700

    # Explicit use_global_selector=False stays on pure declarative FmhaSelectionPolicy even with env set.
    monkeypatch.setenv(FMHA_GLOBAL_SELECTOR_ENV, "1")
    disabled_global = load_target_fmha_config(target_dir, use_global_selector=False)
    assert isinstance(disabled_global.fmha_selector, FmhaSelectionPolicy)

    # Env activation (TRTLLM_FMHA_GLOBAL_SELECTOR=1 without TRTLLM_FMHA_PERF_TABLE_PATH auto-loads packaged tables).
    monkeypatch.delenv(FMHA_PERF_TABLE_PATH_ENV, raising=False)
    builtin_env_cfg = load_target_fmha_config(empty_dir, missing_ok=True)
    assert isinstance(builtin_env_cfg.fmha_selector, GlobalFmhaSelector)
    assert len(builtin_env_cfg.fmha_selector.perf_tables) >= 1000
    builtin_from_env = GlobalFmhaSelector.from_env()
    assert builtin_from_env is not None
    assert len(builtin_from_env.perf_tables) >= 1000

    # Env activation with explicit TRTLLM_FMHA_PERF_TABLE_PATH override + compile cost override.
    monkeypatch.setenv(FMHA_PERF_TABLE_PATH_ENV, str(gb300_tables))
    monkeypatch.setenv(FMHA_MAX_COMPILE_COST_ENV, "slow_jit")
    env_cfg = load_target_fmha_config(empty_dir, missing_ok=True)
    assert isinstance(env_cfg.fmha_selector, GlobalFmhaSelector)
    assert env_cfg.fmha_selector.perf_table_path == gb300_tables
    assert env_cfg.fmha_selector.max_compile_cost == FmhaCompileCost.SLOW_JIT
    assert len(env_cfg.fmha_selector.perf_tables) >= 2700


@pytest.mark.cpu_only
def test_modeling_v2_thop_attention_dispatch_and_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """thop_attention preserves FallbackFmha fast path by default and dispatches via FmhaManager when configured."""
    from tensorrt_llm._torch.attention.backends.fmha.fallback import FallbackFmha
    from tensorrt_llm._torch.attention.backends.fmha.global_selector import (
        FMHA_GLOBAL_SELECTOR_ENV,
        GlobalFmhaSelector,
    )
    from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha, FmhaCompileCost
    from tensorrt_llm._torch.modeling_v2._fmha_selection import (
        ModelingV2FmhaConfig,
        clear_thop_fmha_dispatcher_cache,
    )
    from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
    from tensorrt_llm.quantization.mode import QuantMode

    monkeypatch.delenv(FMHA_GLOBAL_SELECTOR_ENV, raising=False)
    clear_thop_fmha_dispatcher_cache()

    fallback_calls: list[dict] = []
    monkeypatch.setattr(
        FallbackFmha, "attention", staticmethod(lambda **kwargs: fallback_calls.append(kwargs))
    )

    def _base_call_kwargs(num_tokens: int = 8, head_size: int = 128, num_heads: int = 16) -> dict:
        q = torch.zeros((num_tokens, num_heads * head_size), dtype=torch.bfloat16)
        out = torch.zeros_like(q)
        return dict(
            q=q,
            k=None,
            v=None,
            output=out,
            output_sf=None,
            local_layer_idx=1,
            num_heads=num_heads,
            num_kv_heads=2,
            head_size=head_size,
            sequence_length=torch.tensor([1024], dtype=torch.int32),
            host_past_key_value_lengths=torch.tensor([1024], dtype=torch.int32),
            host_total_kv_lens=torch.tensor([1024], dtype=torch.int64),
            context_lengths=torch.tensor([1], dtype=torch.int32),
            host_context_lengths=torch.tensor([1], dtype=torch.int32),
            host_request_types=torch.tensor([1], dtype=torch.int32),
            kv_cache_block_offsets=None,
            host_kv_cache_pool_pointers=None,
            host_kv_cache_pool_mapping=None,
            workspace=torch.zeros(64, dtype=torch.uint8),
            max_context_q_len_override=None,
            cache_indirection=None,
            kv_scale_orig_quant=None,
            kv_scale_quant_orig=None,
            out_scale=None,
            rotary_inv_freq=None,
            rotary_cos_sin=None,
            latent_cache=None,
            q_pe=None,
            block_ids_per_seq=None,
            attention_sinks=None,
            predicted_tokens_per_seq=1,
            tokens_per_block=64,
            max_num_requests=8,
            max_context_length=4096,
            max_seq_len=8192,
            attention_window_size=8192,
            beam_width=1,
            num_contexts=0,
            num_ctx_tokens=0,
            is_fused_qkv=True,
            update_kv_cache=True,
            use_paged_context_fmha=False,
            attention_input_type=0,
            is_mla_enable=False,
            chunked_prefill_buffer_batch_size=None,
            q_lora_rank=None,
            kv_lora_rank=None,
            qk_nope_head_dim=None,
            qk_rope_head_dim=None,
            v_head_dim=None,
            rope_append=None,
            mrope_rotary_cos_sin=None,
            mrope_position_deltas=None,
            helix_position_offsets=None,
            helix_is_inactive_rank=None,
            attention_chunk_size=None,
            softmax_stats_tensor=None,
            is_spec_decoding_enabled=False,
            use_spec_decoding=False,
            is_spec_dec_tree=False,
            spec_decoding_generation_lengths=None,
            spec_decoding_position_offsets=None,
            spec_decoding_packed_mask=None,
            spec_decoding_bl_tree_mask_offset=None,
            spec_decoding_bl_tree_mask=None,
            spec_bl_tree_first_sparse_mask_offset_kv=None,
            sparse_kv_indices=None,
            sparse_kv_offsets=None,
            sparse_attn_indices=None,
            sparse_attn_offsets=None,
            sparse_attn_indices_block_size=1,
            mask_type=1,
            q_scaling=1.0,
            quant_mode=0,
            position_embedding_type=0,
            rope_dim=0,
            rope_base=10000.0,
            rope_scale_type=0,
            rope_scale=1.0,
            rope_short_m_scale=1.0,
            rope_long_m_scale=1.0,
            rope_max_positions=8192,
            rope_original_max_positions=8192,
        )

    meta = SimpleNamespace(
        num_contexts=0,
        num_ctx_tokens=0,
        num_generations=8,
        max_num_requests=8,
        max_context_length=4096,
        max_seq_len=8192,
        tokens_per_block=64,
        beam_width=1,
        effective_beam_width=1,
        use_paged_context_fmha=False,
        use_spec_decoding=False,
        is_cross=False,
        is_cuda_graph=True,
        workspace_reclaimable=True,
        kv_cache_block_offsets=None,
        host_kv_cache_pool_pointers=None,
        host_kv_cache_pool_mapping=None,
        kv_cache_params=None,
        kv_lens_runtime=torch.full((8,), 16384, dtype=torch.int32),
        prompt_lens_cpu_runtime=torch.ones(8, dtype=torch.int32),
        kv_cache_manager=SimpleNamespace(layer_offsets={3: 0, 7: 1}),
    )

    # 1) Unconfigured call with inert config takes zero-overhead FallbackFmha fast path.
    thop_attention(**_base_call_kwargs(), attn_metadata=meta, fmha_config=ModelingV2FmhaConfig())
    assert len(fallback_calls) == 1

    # 2) Configured custom Fmha library + policy dispatches through FmhaManager,
    #    maps hybrid local_layer_idx=1 -> model layer_idx=7, and disables workspace reclamation under CUDA graph.
    dispatched: list[tuple[int, int, bool]] = []

    class _StubSelectedFmha(Fmha):
        name = "stub_selected"
        supports_workspace_reclamation = True

        def forward(self, q, k, v, metadata, forward_args) -> None:
            dispatched.append(
                (self.attn.layer_idx, self.attn.local_layer_idx, forward_args.is_fused_qkv)
            )
            forward_args.output.fill_(3.0)

    cfg = ModelingV2FmhaConfig(fmha_libs=(_StubSelectedFmha,), use_fmha_libs_env=False)
    out = thop_attention(**_base_call_kwargs(), attn_metadata=meta, fmha_config=cfg)
    assert len(fallback_calls) == 1
    assert dispatched == [(7, 1, True)]
    assert meta.workspace_reclaimable is False
    assert torch.all(out == 3.0)

    # 3) MLA generation call clears is_fused_qkv=False on forward_args (mirroring TrtllmAttention.forward)
    #    and supports GlobalFmhaSelector backed by packaged SM103 perf tables.
    gb300_tables = BUILTIN_FMHA_PERF_TABLES_DIR / "sm103"
    mla_picked: list[str] = []

    class _StubCuteDslMla(Fmha):
        name = "cute_dsl_mla"
        compile_cost = FmhaCompileCost.FAST_JIT

        def forward(self, q, k, v, metadata, forward_args) -> None:
            assert forward_args.is_fused_qkv is False
            mla_picked.append("cute_dsl_mla")
            forward_args.output.fill_(7.0)

    class _StubFallback(Fmha):
        name = "fallback"
        compile_cost = FmhaCompileCost.PREBUILT

        def forward(self, q, k, v, metadata, forward_args) -> None:
            assert forward_args.is_fused_qkv is False
            mla_picked.append("fallback")
            forward_args.output.fill_(2.0)

    monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 103)
    monkeypatch.setattr(
        "tensorrt_llm._torch.modeling_v2._fmha_selection.get_sm_version", lambda: 103
    )
    selector = GlobalFmhaSelector(perf_table_path=gb300_tables)
    mla_cfg = ModelingV2FmhaConfig(
        fmha_libs=(_StubCuteDslMla, _StubFallback),
        fmha_selector=selector,
        use_fmha_libs_env=False,
    )
    mla_kwargs = _base_call_kwargs(num_tokens=32, head_size=576, num_heads=128)
    mla_kwargs.update(
        output=torch.zeros((32, 128 * 512), dtype=torch.bfloat16),
        num_kv_heads=1,
        v_head_dim=512,
        is_mla_enable=True,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        rope_append=True,
        attention_input_type=2,
        quant_mode=int(QuantMode.from_description(use_fp8_kv_cache=True)),
        predicted_tokens_per_seq=1,
    )
    mla_meta = SimpleNamespace(
        num_contexts=0,
        num_ctx_tokens=0,
        num_generations=32,
        max_num_requests=32,
        max_context_length=4096,
        max_seq_len=32768,
        tokens_per_block=64,
        beam_width=1,
        effective_beam_width=1,
        use_paged_context_fmha=False,
        use_spec_decoding=False,
        is_cross=False,
        is_cuda_graph=False,
        workspace_reclaimable=True,
        kv_cache_block_offsets=None,
        host_kv_cache_pool_pointers=None,
        host_kv_cache_pool_mapping=None,
        kv_cache_params=None,
        kv_lens_runtime=torch.full((32,), 16384, dtype=torch.int32),
        prompt_lens_cpu_runtime=torch.ones(32, dtype=torch.int32),
        kv_cache_manager=SimpleNamespace(layer_offsets={0: 0, 1: 1}),
    )
    mla_out = thop_attention(**mla_kwargs, attn_metadata=mla_meta, fmha_config=mla_cfg)
    assert mla_picked == ["cute_dsl_mla"]
    assert torch.all(mla_out == 7.0)

    # 4) Metadata flag mismatch (use_paged_context_fmha=True vs meta.use_paged_context_fmha=False)
    #    falls back cleanly to FallbackFmha.attention without mutating metadata.
    mismatch_kwargs = _base_call_kwargs()
    mismatch_kwargs["use_paged_context_fmha"] = True
    thop_attention(**mismatch_kwargs, attn_metadata=meta, fmha_config=cfg)
    assert len(fallback_calls) == 2
    assert meta.use_paged_context_fmha is False
    clear_thop_fmha_dispatcher_cache()


@pytest.mark.cpu_only
def test_modeling_v2_sm10x_targets_wire_fmha_selection() -> None:
    """Verify wired SM10x Modeling V2 targets load target-local FMHA configs and ship valid rules."""
    repo_root = Path(__file__).resolve().parents[4]
    models_root = repo_root / "tensorrt_llm" / "_torch" / "modeling_v2" / "models"

    # DeepSeek-R1 target ships declarative fmha_rules.json matching its target path.
    r1_dir = models_root / "deepseek_v3" / "r1_0528_nvfp4__sm_10x__default"
    r1_cfg = load_target_fmha_config(r1_dir)
    assert r1_cfg.has_selector
    assert r1_cfg.fmha_libs == ("prims_ts", "cute_dsl_mla", "fallback")
    assert isinstance(r1_cfg.fmha_selector, FmhaSelectionPolicy)
    assert r1_cfg.fmha_selector.model_target == "deepseek_v3/r1_0528_nvfp4__sm_10x__default"

    wired_targets = (
        models_root / "deepseek_v3" / "r1_0528_nvfp4__sm_10x__default" / "modeling.py",
        models_root / "gpt_oss" / "gpt_oss_120b__sm_10x__default" / "modeling.py",
        models_root / "beam" / "_attention.py",
        models_root / "ergo" / "ergo_mxfp4__sm_103__default" / "modeling.py",
        models_root / "qwen4_exp" / "qwen4_35b_a3b_nvfp4__sm_10x__default" / "modeling.py",
        models_root / "qwen4_exp" / "qwen3_8_flash_next_nvfp4__sm_10x__default" / "modeling.py",
        models_root / "qwen4_exp" / "qwen3_8_flash_next_fp8__sm_10x__default" / "modeling.py",
        models_root / "qwen4_exp" / "qwen4_35b_a3b_bf16__sm_103__default" / "modeling.py",
        models_root / "qwen4_exp" / "qwen4_35b_a3b_fp8__sm_103__default" / "modeling.py",
        models_root / "minimax_m3" / "minimax_m3_nvfp4__sm_103__tp4" / "modeling.py",
        models_root / "minimax_m3" / "minimax_m3_nvfp4__sm_103__tp8" / "modeling.py",
        models_root / "minimax_m3" / "minimax_m3_1_flash_nvfp4__sm_103__tp4" / "modeling.py",
        models_root / "minimax_m3" / "msa" / "engine.py",
        models_root / "minimax_m3" / "msa" / "msa_backend.py",
        models_root / "glm5_next" / "glm_5_3_flash_nvfp4__sm_100__default" / "modeling.py",
        models_root
        / "glm5_next"
        / "glm_5_3_flash_nvfp4__sm_100__default_mtp_fused"
        / "modeling.py",
        models_root / "kimi_k31" / "ops" / "attention" / "dsa_attention.py",
        models_root / "kimi_k31" / "ops" / "attention" / "helix.py",
        models_root / "kimi_k31" / "kimi_k31_pro_mxfp4__sm_103__dep" / "modeling.py",
        models_root / "kimi_k31" / "kimi_k31_pro_nvfp4__sm_103__dep" / "modeling.py",
        models_root / "kimi_k31" / "kimi_k31_pro_nvfp4__sm_107__dep16" / "modeling.py",
        models_root / "kimi_k31" / "kimi_k31_pro_nvfp4__sm_107__helix8" / "modeling.py",
        models_root / "kimi_k31" / "kimi_k31_pro_nvfp4__sm_107__tep8" / "modeling.py",
        models_root / "kimi_k3_vl" / "mla.py",
        models_root / "kimi_k3_vl" / "ops" / "attention" / "k3_mla_attention.py",
        models_root / "nemotron_shortcut" / "attention_metadata.py",
        models_root / "deepseek_v41" / "ops" / "attention" / "csa2_staged_context.py",
        models_root / "glm_moe_dsa" / "glm_5_2_nvfp4__sm_107__high_throughput" / "_mla.py",
        models_root / "glm_moe_dsa" / "glm_5_2_nvfp4__sm_107__low_latency" / "_mla.py",
        models_root / "minimax_m3" / "minimax_m3_nvfp4__sm_107__tp2" / "modeling.py",
        models_root / "minimax_m3" / "minimax_m3_nvfp4__sm_107__tp4" / "modeling.py",
        models_root / "minimax_m3" / "minimax_m3_nvfp4__sm_107__tp8" / "modeling.py",
        models_root / "minimax_m3" / "minimax_m3_1_flash_nvfp4__sm_107__tp2" / "modeling.py",
        models_root / "minimax_m3" / "minimax_m3_1_flash_nvfp4__sm_107__tp4" / "modeling.py",
        models_root / "minimax_m3" / "minimax_m3_1_flash_nvfp4__sm_107__tp8" / "modeling.py",
    )
    from tensorrt_llm._torch.modeling_v2 import _fmha_selection as fmha_selection_mod

    for path in wired_targets:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        imported_from_fmha_selection: list[str] = []
        load_calls: list[ast.Call] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("_fmha_selection"):
                for alias in node.names:
                    assert hasattr(fmha_selection_mod, alias.name), (
                        f"{path} imports nonexistent symbol {alias.name!r} from _fmha_selection"
                    )
                    imported_from_fmha_selection.append(alias.name)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "load_target_fmha_config"
            ):
                load_calls.append(node)
        assert "load_target_fmha_config" in imported_from_fmha_selection, (
            f"Missing load_target_fmha_config import in {path}"
        )
        assert load_calls, f"Missing load_target_fmha_config() call in {path}"
        has_local_rules = (path.parent / "fmha_rules.json").is_file()
        for call in load_calls:
            assert call.args, f"load_target_fmha_config() missing path argument in {path}"
            first_arg = call.args[0]
            assert not (isinstance(first_arg, ast.Name) and first_arg.id == "__file__"), (
                f"{path} passes __file__ directly to load_target_fmha_config(); "
                "pass Path(__file__).resolve().parent instead"
            )
            if not has_local_rules:
                missing_ok_kw = next(
                    (kw for kw in call.keywords if kw.arg == "missing_ok"),
                    None,
                )
                assert (
                    missing_ok_kw is not None
                    and isinstance(missing_ok_kw.value, ast.Constant)
                    and missing_ok_kw.value.value is True
                ), f"{path} lacks fmha_rules.json and must pass missing_ok=True"
        if "thop_attention(" in src or "thop_attention_kwargs()" in src:
            assert "attn_metadata=" in src, f"Missing attn_metadata forwarding in {path}"
        cfg = load_target_fmha_config(path.parent, missing_ok=True)
        assert isinstance(cfg.attention_kwargs(), dict)
        assert isinstance(cfg.thop_attention_kwargs(), dict)
