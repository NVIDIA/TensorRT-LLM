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
    FMHA_GLOBAL_AUTOTUNE_ENV,
    FMHA_GLOBAL_CACHE_PATH_ENV,
    FMHA_GLOBAL_SELECTOR_ENV,
    FmhaLatencyCache,
    FmhaLiveBenchmarkConfig,
    FmhaLiveTuner,
    FmhaProfileKey,
    GlobalFmhaSelector,
    normalize_batch_size_bucket,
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
_EXAMPLE_RULES = _REPO_ROOT / "scripts/fmha_selection/examples/deepseek_r1_sm10x_fmha_rules.json"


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
    assert {"msa_prefill", "msa_decode", "trtllm_gen", "prims_ts", "flashinfer_trtllm_gen"} <= set(
        cfg.fmha_libs
    )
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

    # Eagle3 drafter dense GQA context -> prims_ts > trtllm_gen > flashinfer_trtllm_gen.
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
    assert ranked[:3] == ["prims_ts", "trtllm_gen", "flashinfer_trtllm_gen"]
    assert matched == ("sm103_drafter_gqa_context_prefer_prims_ts_trtllm_gen",)

    # Eagle3 drafter FP8 GQA generation -> trtllm_gen > prims_ts > flashinfer_trtllm_gen.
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
    assert ranked[:3] == ["trtllm_gen", "prims_ts", "flashinfer_trtllm_gen"]
    assert matched == ("sm103_drafter_gqa_generation_fp8_prefer_trtllm_gen",)

    # Eagle3 drafter BF16 GQA generation -> trtllm_gen > flashinfer_trtllm_gen > prims_ts.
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
    assert ranked[:3] == ["trtllm_gen", "flashinfer_trtllm_gen", "prims_ts"]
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

    # SM103 TP8 H=16: B=64 routes to cute_dsl_mla, B=16 falls back to flashinfer_trtllm_gen.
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
    assert ranked_16_16[0] == "flashinfer_trtllm_gen"
    assert matched_16_16 == ("sm103_fp8_mla_decode_other_trtllm_gen",)

    # SM100 (B100/B200): preserves B<64 -> flashinfer_trtllm_gen and B>=64 -> cute_dsl_mla.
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
    assert ranked_sm100_16[0] == "flashinfer_trtllm_gen"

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
    from tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen import (
        FlashInferTrtllmGenFmha,
    )
    from tensorrt_llm._torch.attention.backends.fmha.prims_ts import PrimsTSFmha

    assert FmhaCompileCost.PREBUILT.rank < FmhaCompileCost.FAST_JIT.rank
    assert FmhaCompileCost.FAST_JIT.rank < FmhaCompileCost.SLOW_JIT.rank
    assert CuteDslMlaFmha.compile_cost is FmhaCompileCost.FAST_JIT
    assert PrimsTSFmha.compile_cost is FmhaCompileCost.SLOW_JIT
    assert FlashInferTrtllmGenFmha.compile_cost is FmhaCompileCost.PREBUILT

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
    assert trace_1k.selection_tier == "cache_exact"
    assert trace_1k.scores_us == {"lib_a": 13.7, "lib_b": 16.0}

    sel_16k = manager.select(attn, q, None, None, meta_16k, fwd)
    assert type(sel_16k).__name__ == "LibBFmha"
    trace_16k = manager.explain_selection(attn, q, None, None, meta_16k, fwd)
    assert trace_16k.selected == "lib_b"
    assert trace_16k.selection_tier == "cache_exact"

    # Unseen 32K bucket falls back to nearest measured prior (16K -> lib_b).
    sel_32k = manager.select(attn, q, None, None, meta_32k, fwd)
    assert type(sel_32k).__name__ == "LibBFmha"
    trace_32k = manager.explain_selection(attn, q, None, None, meta_32k, fwd)
    assert trace_32k.selection_tier == "cache_nearest"


def test_global_selector_live_tuning_compile_cost_guard_and_persistence(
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

    bench_calls: list[list[str]] = []

    def _fake_bench(eligible, q, k, v, metadata, forward_args, phase):
        names = [type(c).__name__ for c in eligible]
        bench_calls.append(names)
        return {"prebuilt": 24.5, "fast_jit": 18.2}

    cache_file = tmp_path / "fmha_latency_cache.json"
    tuner = FmhaLiveTuner(
        FmhaLiveBenchmarkConfig(max_compile_cost=FmhaCompileCost.FAST_JIT),
        benchmark_fn=_fake_bench,
    )
    selector = GlobalFmhaSelector(
        cache_path=cache_file,
        enable_live_tuning=True,
        live_tuner=tuner,
        max_compile_cost=FmhaCompileCost.FAST_JIT,
        env_fingerprint="sm103:GB300:trtllm1.0",
    )

    attn = FakeAttention()
    manager = FmhaManager(
        attn,
        fmha_libs=["slow_jit", "prebuilt", "fast_jit"],
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )
    q = torch.empty((16, 128), dtype=torch.bfloat16)
    meta = _make_metadata(
        num_contexts=0,
        num_generations=16,
        kv_lens=torch.full((16,), 16384, dtype=torch.int32),
    )
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)

    selected = manager.select(attn, q, None, None, meta, fwd)
    assert type(selected).__name__ == "FastJitFmha"
    assert len(bench_calls) == 1
    assert bench_calls[0] == ["PrebuiltFmha", "FastJitFmha"]
    assert cache_file.is_file()

    # Reload into a new selector with the same fingerprint: exact cache hit, no re-benchmark.
    reloaded = GlobalFmhaSelector(
        cache_path=cache_file,
        enable_live_tuning=True,
        live_tuner=tuner,
        env_fingerprint="sm103:GB300:trtllm1.0",
    )
    manager2 = FmhaManager(
        attn,
        fmha_libs=["slow_jit", "prebuilt", "fast_jit"],
        use_fmha_libs_env=False,
        fmha_selector=reloaded,
    )
    assert type(manager2.select(attn, q, None, None, meta, fwd)).__name__ == "FastJitFmha"
    assert len(bench_calls) == 1

    # Different hardware/build fingerprint safely invalidates stale entries on load.
    mismatched = GlobalFmhaSelector(
        cache_path=cache_file,
        enable_live_tuning=False,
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

    # Verify opt-in environment factory & default-off autotune behavior.
    monkeypatch.delenv(FMHA_GLOBAL_SELECTOR_ENV, raising=False)
    monkeypatch.delenv(FMHA_GLOBAL_AUTOTUNE_ENV, raising=False)
    assert GlobalFmhaSelector.from_env() is None
    assert GlobalFmhaSelector().enable_live_tuning is False

    # Enabling global selector alone keeps live autotune OFF by default.
    monkeypatch.setenv(FMHA_GLOBAL_SELECTOR_ENV, "1")
    selector_no_tune = GlobalFmhaSelector.from_env()
    assert selector_no_tune is not None
    assert selector_no_tune.enable_live_tuning is False

    # Live autotune is enabled only when TRTLLM_FMHA_GLOBAL_AUTOTUNE is set.
    cache_path = tmp_path / "env_cache.json"
    monkeypatch.setenv(FMHA_GLOBAL_AUTOTUNE_ENV, "true")
    monkeypatch.setenv(FMHA_GLOBAL_CACHE_PATH_ENV, str(cache_path))
    env_selector = GlobalFmhaSelector.from_env()
    assert env_selector is not None
    assert env_selector.enable_live_tuning is True
    assert env_selector.cache_path == cache_path
    assert GlobalFmhaSelector().enable_live_tuning is True
    assert GlobalFmhaSelector(enable_live_tuning=False).enable_live_tuning is False

    # Passing a declarative policy still honors TRTLLM_FMHA_GLOBAL_SELECTOR + AUTOTUNE.
    prior_policy = FmhaSelectionPolicy(name="prior", rules=())
    wrapped_mgr = FmhaManager(
        attn,
        fmha_libs=["mla_first", "mla_second"],
        use_fmha_libs_env=False,
        fmha_selector=prior_policy,
    )
    assert isinstance(wrapped_mgr.selector, GlobalFmhaSelector)
    assert wrapped_mgr.selector.prior_policy is prior_policy
    assert wrapped_mgr.selector.enable_live_tuning is True


def test_global_selector_dual_layer_coarse_autotune_and_fine_correctness_grid(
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

    bench_calls: list[int] = []

    def _fake_bench(eligible, q, k, v, metadata, forward_args, phase):
        bench_calls.append(int(metadata.num_generations))
        return {"safe_lib": 25.0, "fast_bounded": 14.0}

    cache_file = tmp_path / "dual_grid_cache.json"
    tuner = FmhaLiveTuner(FmhaLiveBenchmarkConfig(), benchmark_fn=_fake_bench)
    selector = GlobalFmhaSelector(
        cache_path=cache_file,
        enable_live_tuning=True,
        live_tuner=tuner,
        env_fingerprint="sm103:GB300:dual-grid",
    )

    attn = FakeAttention()
    monkeypatch.setenv(fmha_manager._FMHA_CACHE_SANITY_CHECK_ENV, "1")
    manager = FmhaManager(
        attn,
        fmha_libs=["safe_lib", "fast_bounded"],
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)

    # B=17, 20, 23, 30 are 4 distinct fine-grid cache cells, all mapping to coarse bucket 32.
    def _run_batch(batch_size: int):
        q = torch.empty((batch_size, 128), dtype=torch.bfloat16)
        meta = _make_metadata(
            num_contexts=0,
            num_generations=batch_size,
            kv_lens=torch.full((batch_size,), 4096, dtype=torch.int32),
        )
        return manager.select(attn, q, None, None, meta, fwd)

    # First miss at B=17 runs live autotune once for coarse bucket 32 and picks fast_bounded.
    assert type(_run_batch(17)).__name__ == "BoundedFastFmha"
    assert bench_calls == [17]

    # B=20 hits fine cache miss, checks can_support, and reuses coarse bucket 32 without re-tuning.
    assert type(_run_batch(20)).__name__ == "BoundedFastFmha"
    assert bench_calls == [17]

    # B=23 is still in coarse bucket 32, but fine-grid can_support rejects fast_bounded -> safe_lib.
    assert type(_run_batch(23)).__name__ == "SafeAllBatchFmha"
    assert bench_calls == [17]

    # B=30 also stays in coarse bucket 32 with zero extra autotune calls.
    assert type(_run_batch(30)).__name__ == "SafeAllBatchFmha"
    assert bench_calls == [17]
    assert len(manager._cache) == 4

    # Custom coarse batch buckets inject (b-1, b) boundaries into FmhaManager's fine grid.
    custom_selector = GlobalFmhaSelector(
        batch_size_buckets=(1, 50, 100),
        kv_len_buckets=(1024, 4096, 16384),
        cache_path=cache_file,
        enable_live_tuning=False,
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

    # Persisted cache preserves batch_size_buckets and kv_len_buckets across reload.
    reloaded = FmhaLatencyCache.load(cache_file, expected_env_fingerprint="sm103:GB300:dual-grid")
    assert reloaded.batch_size_buckets == selector.batch_size_buckets
    assert reloaded.kv_len_buckets == selector.kv_len_buckets
    assert len(reloaded) == 1
    assert (cache_file.stat().st_mode & 0o444) == 0o444


def test_global_selector_nearest_neighbor_avoids_extrapolating_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nearest-neighbor lookup must not extrapolate catch-all 'fallback' over a specialized lib."""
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
        enable_live_tuning=False,
        env_fingerprint="sm103:GB300:nearest-guard",
    )
    manager = FmhaManager(
        attn,
        fmha_libs=["trtllm_gen", "specialized_mla"],
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )

    # At exact measured bucket (B=1), trtllm_gen is verified runnable and may win.
    assert type(manager.select(attn, q1, None, None, m1, fwd)).__name__ == "FallbackLikeFmha"

    # At unmeasured neighbor (B=2), cache_nearest prefers specialized_mla rather than
    # extrapolating a fallback-group library across batch sizes.
    q2 = torch.empty((2, 576), dtype=torch.bfloat16)
    m2 = _make_metadata(
        num_contexts=0,
        num_generations=2,
        kv_lens=torch.tensor([16384, 16384], dtype=torch.int32),
    )
    trace2 = manager.explain_selection(attn, q2, None, None, m2, fwd)
    assert trace2.selection_tier == "cache_nearest"
    assert trace2.selected == "specialized_mla"
