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
    FMHA_GLOBAL_SELECTOR_ENV,
    FMHA_MAX_COMPILE_COST_ENV,
    GlobalFmhaSelector,
)
from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha, FmhaCompileCost, FmhaPhase
from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager
from tensorrt_llm._torch.attention.backends.fmha.perf_table import (
    BUILTIN_FMHA_PERF_TABLES_DIR,
    FMHA_PERF_TABLE_PATH_ENV,
    BackendPerfTable,
    FmhaPerfTableStore,
    FmhaStaticSignature,
    default_perf_tables_dir,
    resolve_perf_table_path,
)
from tensorrt_llm._torch.attention.backends.fmha.selection import (
    FmhaSelectionContext,
    FmhaSelector,
    fmha_lib_name,
    is_fmha_perf_gate_bypassed,
)
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[4]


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
) -> type[Fmha]:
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


def test_manager_uses_selector_fmha_libs_and_selects_with_fallback(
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

    class _CustomSelector:
        fmha_libs = ("lib_a", "lib_b", "lib_c")

        def batch_size_boundaries(self) -> tuple[int, ...]:
            return (31, 32)

        def rank_candidates(self, context: FmhaSelectionContext, candidates):
            by_name = {type(lib).__name__: lib for lib in candidates}
            if context.phase == FmhaPhase.CONTEXT:
                return [by_name["LibB"], by_name["LibA"], by_name["LibC"]]
            if context.phase == FmhaPhase.GENERATION and context.generation_batch_size >= 32:
                return [by_name["LibA"], by_name["LibC"], by_name["LibB"]]
            return list(candidates)

    selector = _CustomSelector()
    attn = FakeAttention()
    attn.is_mla_enable = True
    manager = FmhaManager(attn, use_fmha_libs_env=False, fmha_selector=selector)
    assert [type(lib) for lib in manager.fmha_libs] == [lib_a, lib_b, lib_c]

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        # Context -> selector prefers lib_b even though lib_a is first in base order.
        ctx_meta = _make_metadata(num_contexts=2, num_generations=0)
        ctx_fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)
        assert isinstance(
            manager.select(attn, torch.empty((8, 4)), None, None, ctx_meta, ctx_fwd), lib_b
        )

        # Generation batch=32 -> selector prefers lib_a (supported since < 64).
        gen32_meta = _make_metadata(num_contexts=0, num_generations=32)
        gen_fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
        assert isinstance(
            manager.select(attn, torch.empty((32, 4)), None, None, gen32_meta, gen_fwd), lib_a
        )

        # Generation batch=64 -> selector prefers lib_a, which declines is_supported -> falls back to lib_c!
        gen64_meta = _make_metadata(num_contexts=0, num_generations=64)
        selected = manager.select(attn, torch.empty((64, 4)), None, None, gen64_meta, gen_fwd)
        assert isinstance(selected, lib_c)

        trace = manager.explain_selection(
            attn, torch.empty((64, 4)), None, None, gen64_meta, gen_fwd
        )
        assert trace.candidate_order == ("lib_a", "lib_c", "lib_b")
        assert trace.rejected == (("lib_a", "unsupported"),)
        assert trace.selected == "lib_c"


def test_manager_cache_grid_aligns_with_custom_selector_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom selector boundaries not in the default warmup grid must not alias in the cache."""
    events: list[tuple] = []
    lib_small = _make_named_phased_cls("LibSmall", {FmhaPhase.GENERATION}, events)
    lib_large = _make_named_phased_cls("LibLarge", {FmhaPhase.GENERATION}, events)
    monkeypatch.setattr(fmha_registry, "FMHA_LIBS", {"small": lib_small, "large": lib_large})
    monkeypatch.setattr(fmha_registry, "INITIALIZED_FMHA_LIBS", set())

    # 25 is NOT in _FMHA_CACHE_BATCH_SIZE_CANDIDATES (which jumps 24 -> 26).
    # 3 is NOT in _FMHA_CACHE_SEQ_LEN_Q_CANDIDATES (which jumps 2 -> 4).
    class _ThresholdSelector:
        fmha_libs = ("small", "large")

        def batch_size_boundaries(self) -> tuple[int, ...]:
            return (24, 25)

        def seq_len_q_boundaries(self) -> tuple[int, ...]:
            return (2, 3)

        def rank_candidates(self, context: FmhaSelectionContext, candidates):
            if context.generation_batch_size >= 25 and context.generation_seq_len_q >= 3:
                return list(reversed(candidates))
            return list(candidates)

    attn = FakeAttention()
    attn.is_mla_enable = True
    manager = FmhaManager(attn, use_fmha_libs_env=False, fmha_selector=_ThresholdSelector())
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


def test_manager_mixed_non_mla_per_phase_selector_builds_combined_fmha(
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

    class _PerPhaseSelector:
        fmha_libs = ("ctx_lib", "gen_lib")

        def rank_candidates(self, context: FmhaSelectionContext, candidates):
            if context.phase == FmhaPhase.GENERATION and context.generation_batch_size >= 4:
                return list(reversed(candidates))
            return list(candidates)

    attn = FakeAttention()
    manager = FmhaManager(attn, use_fmha_libs_env=False, fmha_selector=_PerPhaseSelector())
    meta = _make_metadata(num_contexts=1, num_generations=4, num_ctx_tokens=8)
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.mixed)
    q = torch.empty((12, 4))

    selected = manager.select(attn, q, None, None, meta, fwd)
    assert isinstance(selected, CombinedFmha)
    assert isinstance(selected._get_context_impl(), lib_ctx)
    assert isinstance(selected._get_generation_impl(), lib_gen)

    # Explicit select_for_phase API matches per-phase selector order.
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

    class _PickBSelector:
        fmha_libs = ("a", "b")

        def rank_candidates(self, context: FmhaSelectionContext, candidates):
            return list(reversed(candidates))

    selector = _PickBSelector()
    attn = TrtllmAttention.__new__(TrtllmAttention)
    attn._fmha_libs = None
    attn._use_fmha_libs_env = False
    attn._fmha_selector = selector
    attn.is_mla_enable = False
    attn.skip_correction_threshold = 0.0

    attn.update_quant_config(None)
    assert attn._fmha_manager is not None
    assert attn._fmha_manager.selector is selector
    assert [type(lib) for lib in attn._fmha_manager.fmha_libs] == [_LibA, _LibB]


def test_bypass_fmha_perf_gates_context_env_and_cache_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.attention.backends.fmha import (
        FMHA_BYPASS_PERF_GATE_ENV,
        bypass_fmha_perf_gates,
        is_fmha_perf_gate_bypassed,
        refresh_fmha_perf_gate_bypass_env,
    )

    try:
        with monkeypatch.context() as mp:
            mp.delenv(FMHA_BYPASS_PERF_GATE_ENV, raising=False)
            refresh_fmha_perf_gate_bypass_env()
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

            mp.setenv(FMHA_BYPASS_PERF_GATE_ENV, "1")
            refresh_fmha_perf_gate_bypass_env()
            assert is_fmha_perf_gate_bypassed() is True
            assert fmha_manager._is_fmha_cache_enabled() is False
    finally:
        refresh_fmha_perf_gate_bypass_env()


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
    setattr(attn, "layer_idx", 0)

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


def test_cute_dsl_mla_default_perf_gate_and_sparse_prims_ts_compile_cost() -> None:
    from tensorrt_llm._torch.attention.backends.fmha import CuteDslMlaFmha
    from tensorrt_llm._torch.attention.backends.fmha.prims_ts_dsa_sparse_mla import (
        PrimsTSDsaSparseMlaFmha,
    )
    from tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla import PrimsTSSparseMlaFmha

    # Without the global selector, CuteDslMlaFmha keeps its default _PERF_MIN_BATCH_FP8 gate
    # on both SM100 and SM103 (avoiding small-batch regressions on SM103 where fallback wins).
    for sm in (100, 103):
        with patch(
            "tensorrt_llm._torch.attention.backends.fmha.cute_dsl_mla.get_sm_version",
            return_value=sm,
        ):
            ok_b16, _ = CuteDslMlaFmha._is_perf_favorable(128, 16, 1, torch.float8_e4m3fn)
            assert ok_b16 is False
            ok_b64, _ = CuteDslMlaFmha._is_perf_favorable(128, 64, 1, torch.float8_e4m3fn)
            assert ok_b64 is True
            ok_q4, _ = CuteDslMlaFmha._is_perf_favorable(128, 16, 4, torch.float8_e4m3fn)
            assert ok_q4 is False
            ok_16_q1, _ = CuteDslMlaFmha._is_perf_favorable(16, 64, 1, torch.float8_e4m3fn)
            assert ok_16_q1 is False

    # Sparse PrimTS MLA adapters inherit directly from Fmha and must declare SLOW_JIT compile cost.
    assert PrimsTSDsaSparseMlaFmha.compile_cost == FmhaCompileCost.SLOW_JIT
    assert PrimsTSSparseMlaFmha.compile_cost == FmhaCompileCost.SLOW_JIT


def _make_perf_gated_phased_cls(
    cls_name: str,
    supported_phases: set[FmhaPhase | None],
    events: list[tuple],
    *,
    capable: bool = True,
    perf_favorable: bool = True,
    compile_cost: FmhaCompileCost = FmhaCompileCost.PREBUILT,
) -> type[Fmha]:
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

    store = FmhaPerfTableStore(env_fingerprint="test-env")
    # At 1K KV, lib_a is faster (13.7 us vs 16.0 us); lib_c is fastest in store but incapable.
    store.record_many(
        FmhaStaticSignature.from_context(ctx_1k),
        ctx_1k.generation_batch_size,
        ctx_1k.max_kv_len,
        {"lib_a": 13.7, "lib_b": 16.0, "lib_c": 5.0},
    )
    # At 16K KV, lib_b is faster (19.0 us vs 25.0 us) even though lib_b is listed AFTER lib_a
    # and its internal perf gate returns False.
    store.record_many(
        FmhaStaticSignature.from_context(ctx_16k),
        ctx_16k.generation_batch_size,
        ctx_16k.max_kv_len,
        {"lib_a": 25.0, "lib_b": 19.0, "lib_c": 5.0},
    )

    selector = GlobalFmhaSelector(perf_tables=store, env_fingerprint="test-env")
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
    table_file = tmp_path / "fmha_perf_tables.json"
    offline_store = FmhaPerfTableStore(env_fingerprint="sm103:GB300:trtllm1.0")
    offline_store.record_many(
        FmhaStaticSignature.from_context(ctx),
        ctx.generation_batch_size,
        ctx.max_kv_len,
        {"prebuilt": 24.5, "fast_jit": 18.2},
    )
    offline_store.save(table_file)
    assert table_file.is_file()

    reloaded = GlobalFmhaSelector(
        perf_table_path=table_file,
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
        perf_table_path=table_file,
        env_fingerprint="sm100:B200:trtllm1.0",
    )
    assert len(mismatched.perf_tables) == 0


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

    # #27/#28: Extended signature fields (e.g. is_chunked_prefill, sliding_window, kv_replicas)
    # are preserved during ingestion, and zero/non-finite latencies are rejected without incrementing count.
    ext_store = FmhaPerfTableStore()
    added = ext_store.ingest_benchmark_results(
        {
            "metadata": {"sm_version": 103},
            "records": [
                {
                    "phase": "context",
                    "num_heads": 8,
                    "num_kv_heads": 1,
                    "head_dim": 128,
                    "q_dtype": "bfloat16",
                    "tokens_per_block": 64,
                    "batch_size": 2,
                    "kv_len": 4096,
                    "is_chunked_prefill": False,
                    "sliding_window": 1024,
                    "has_sinks": True,
                    "is_cross": False,
                    "kv_replicas": 4,
                    "candidates": {
                        "ctx_fast": {"supported": True, "median_us": 12.5},
                        "ctx_zero": {"supported": True, "median_us": 0.0},
                        "ctx_nan": {"supported": True, "median_us": float("nan")},
                    },
                },
                {
                    "phase": "context",
                    "num_heads": 8,
                    "num_kv_heads": 1,
                    "head_dim": 128,
                    "q_dtype": "bfloat16",
                    "tokens_per_block": 64,
                    "batch_size": 2,
                    "kv_len": 4096,
                    "is_chunked_prefill": True,
                    "sliding_window": 1024,
                    "has_sinks": True,
                    "is_cross": False,
                    "kv_replicas": 4,
                    "candidates": {
                        "ctx_fast": {"supported": True, "median_us": 29.0},
                    },
                },
            ],
        }
    )
    assert added == 2
    assert len(ext_store) == 2
    plain_sig = FmhaStaticSignature(
        sm_version=103,
        is_mla=False,
        num_heads=8,
        num_kv_heads=1,
        head_dim=128,
        v_head_dim=128,
        has_fp8_kv_cache=False,
        has_fp4_kv_cache=False,
        q_dtype="bfloat16",
        output_dtype="bfloat16",
        tokens_per_block=64,
        sparse_algorithm="",
        phase="context",
        seq_len_q=0,
        sliding_window=1024,
        has_sinks=True,
        is_cross=False,
        is_chunked_prefill=False,
        kv_replicas=4,
    )
    chunked_sig = FmhaStaticSignature(
        **{**plain_sig.__dict__, "is_chunked_prefill": True},
    )
    tbl = ext_store.get_table("ctx_fast")
    assert tbl is not None
    assert tbl.get_exact(plain_sig, 2, 4096) == pytest.approx(12.5)
    assert tbl.get_exact(chunked_sig, 2, 4096) == pytest.approx(29.0)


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
    store = FmhaPerfTableStore(env_fingerprint="mla-env")
    store.record_many(
        FmhaStaticSignature.from_context(ctx),
        ctx.generation_batch_size,
        ctx.max_kv_len,
        {"mla_first": 21.0, "mla_second": 14.5},
    )
    selector = GlobalFmhaSelector(perf_tables=store, env_fingerprint="mla-env")
    manager = FmhaManager(
        attn,
        fmha_libs=["mla_first", "mla_second"],
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )

    selected = manager.select(attn, q, None, None, meta, fwd)
    assert type(selected).__name__ == "MlaSecondFmha"

    # Verify opt-in environment factory (including TRTLLM_FMHA_MAX_COMPILE_COST).
    monkeypatch.delenv(FMHA_GLOBAL_SELECTOR_ENV, raising=False)
    monkeypatch.delenv(FMHA_MAX_COMPILE_COST_ENV, raising=False)
    assert GlobalFmhaSelector.from_env() is None

    table_path = tmp_path / "env_tables.json"
    monkeypatch.setenv(FMHA_GLOBAL_SELECTOR_ENV, "1")
    monkeypatch.setenv(FMHA_PERF_TABLE_PATH_ENV, str(table_path))
    monkeypatch.setenv(FMHA_MAX_COMPILE_COST_ENV, "slow_jit")
    env_selector = GlobalFmhaSelector.from_env()
    assert env_selector is not None
    assert env_selector.perf_table_path == table_path
    assert env_selector.max_compile_cost == FmhaCompileCost.SLOW_JIT

    # FmhaManager auto-activates GlobalFmhaSelector when TRTLLM_FMHA_GLOBAL_SELECTOR=1.
    env_mgr = FmhaManager(
        attn,
        fmha_libs=["mla_first", "mla_second"],
        use_fmha_libs_env=False,
    )
    assert isinstance(env_mgr.selector, GlobalFmhaSelector)
    assert env_mgr.selector.perf_table_path == table_path
    assert env_mgr.selector.max_compile_cost == FmhaCompileCost.SLOW_JIT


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

    attn = FakeAttention()
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)

    # Seed a single coarse offline entry for (batch=17, kv_len=4096) in per-backend tables.
    table_file = tmp_path / "dual_grid_tables.json"
    seed_q = torch.empty((17, 128), dtype=torch.bfloat16)
    seed_meta = _make_metadata(
        num_contexts=0,
        num_generations=17,
        kv_lens=torch.full((17,), 4096, dtype=torch.int32),
    )
    seed_ctx = FmhaSelectionContext.from_request(
        attn, seed_q, seed_meta, fwd, phase=FmhaPhase.GENERATION
    )
    seed_store = FmhaPerfTableStore(env_fingerprint="sm103:GB300:dual-grid")
    seed_store.record_many(
        FmhaStaticSignature.from_context(seed_ctx),
        seed_ctx.generation_batch_size,
        seed_ctx.max_kv_len,
        {"safe_lib": 25.0, "fast_bounded": 14.0},
    )
    seed_store.save(table_file)

    selector = GlobalFmhaSelector(
        perf_table_path=table_file,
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
        perf_table_path=table_file,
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
    reloaded = FmhaPerfTableStore.load(table_file, expected_env_fingerprint="sm103:GB300:dual-grid")
    assert reloaded.batch_size_buckets == selector.batch_size_buckets
    assert reloaded.kv_len_buckets == selector.kv_len_buckets
    assert reloaded.backend_names == ("fast_bounded", "safe_lib")
    assert len(reloaded) == 2
    assert (table_file.stat().st_mode & 0o444) == 0o444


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

    store = FmhaPerfTableStore(env_fingerprint="sm103:GB300:nearest-guard")
    # Record a measurement at B=1 where fallback-group trtllm_gen beat specialized_mla.
    q1 = torch.empty((1, 576), dtype=torch.bfloat16)
    m1 = _make_metadata(
        num_contexts=0, num_generations=1, kv_lens=torch.tensor([16384], dtype=torch.int32)
    )
    ctx1 = FmhaSelectionContext.from_request(attn, q1, m1, fwd, phase=FmhaPhase.GENERATION)
    store.record_many(
        FmhaStaticSignature.from_context(ctx1),
        ctx1.generation_batch_size,
        ctx1.max_kv_len,
        {"trtllm_gen": 22.8, "specialized_mla": 27.7},
    )

    selector = GlobalFmhaSelector(
        perf_tables=store,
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

    # Reject unsupported schema versions explicitly.
    bad_file = tmp_path / "unsupported_schema.json"
    bad_file.write_text(json.dumps({"schema_version": 99, "backends": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported FMHA perf-table schema_version"):
        FmhaPerfTableStore.load(bad_file)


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
    assert min(p_p2, key=lambda k: p_p2[k].latency_us) == "prims_ts"
    p_p2_fast = store.predict_candidates(ds_fp8_q1, 32, 16384, mla_fast)
    assert min(p_p2_fast, key=lambda k: p_p2_fast[k].latency_us) == "cute_dsl_mla"
    p_np2_fast = store.predict_candidates(ds_fp8_q1, 10, 6144, mla_fast)
    assert min(p_np2_fast, key=lambda k: p_np2_fast[k].latency_us) == "cute_dsl_mla"
    assert p_np2_fast["cute_dsl_mla"].mode == "interpolated"
    p_np2_all = store.predict_candidates(ds_fp8_q1, 10, 6144, mla_all)
    assert min(p_np2_all, key=lambda k: p_np2_all[k].latency_us) == "prims_ts"
    p_w2 = store.predict_candidates(ds_fp8_q1, 80, 16384, mla_all)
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
    """Validate packaged SM100 (GB200) perf tables across all 10 backends and 23-sig parity with SM103."""
    b100_dir = BUILTIN_FMHA_PERF_TABLES_DIR / "sm100"
    gb300_dir = BUILTIN_FMHA_PERF_TABLES_DIR / "sm103"
    store = FmhaPerfTableStore.load_dir(b100_dir)
    gb300_store = FmhaPerfTableStore.load_dir(gb300_dir)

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
    assert len(store) >= 1700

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

    # Dense GQA Decode competition on SM100 (GB200, 152 SMs) across wave-refined grid.
    p_gqa_gen = store.predict_candidates(
        _sig(
            is_mla=False,
            num_heads=64,
            num_kv_heads=8,
            head_dim=128,
            v_head_dim=128,
            fp8=False,
            seq_len_q=1,
        ),
        38,
        4096,
        ("prims_ts", "fallback", "gqa_decode"),
    )
    assert set(p_gqa_gen.keys()) == {"prims_ts", "fallback", "gqa_decode"}
    assert p_gqa_gen["fallback"].mode == "exact"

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
def test_backend_perf_table_extrapolation_skips_wave_step_cliff() -> None:
    """Right-tail extrapolation must not use a tight (left, left+1) SM-wave step jump as slope."""
    sig = FmhaStaticSignature(
        sm_version=107,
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
        seq_len_q=4,
    )
    table = BackendPerfTable(backend="fallback")
    # Plateau at ~100 us up to wave boundary B=53, then a vertical +40 us wave jump at B=54.
    for b, us in ((16, 60.0), (32, 95.0), (53, 100.0), (54, 140.0)):
        table.record(sig, b, 4096, us)

    # Naive slope from (53, 54) would extrapolate B=58 to 140 + 4 * 40 = 300 us.
    # Skipping the 1-unit wave step uses secant (32 -> 54) -> ~148 us.
    pred = table.predict(sig, 58, 4096)
    assert pred is not None
    assert pred.mode == "extrapolated"
    assert 140.0 <= pred.latency_us <= 160.0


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
def test_global_selector_env_and_packaged_perf_table_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GlobalFmhaSelector.from_env resolves packaged perf tables and env overrides."""
    monkeypatch.delenv(FMHA_GLOBAL_SELECTOR_ENV, raising=False)
    monkeypatch.delenv(FMHA_PERF_TABLE_PATH_ENV, raising=False)
    monkeypatch.delenv(FMHA_MAX_COMPILE_COST_ENV, raising=False)

    assert GlobalFmhaSelector.from_env() is None

    # Default perf-table resolution falls back to packaged perf_tables and is overridden by TRTLLM_FMHA_PERF_TABLE_PATH.
    gb300_tables = BUILTIN_FMHA_PERF_TABLES_DIR / "sm103"
    assert resolve_perf_table_path(103) == gb300_tables
    monkeypatch.setenv(FMHA_PERF_TABLE_PATH_ENV, str(gb300_tables))
    assert resolve_perf_table_path(100) == gb300_tables

    # Env activation (TRTLLM_FMHA_GLOBAL_SELECTOR=1 without TRTLLM_FMHA_PERF_TABLE_PATH auto-loads packaged tables).
    monkeypatch.setenv(FMHA_GLOBAL_SELECTOR_ENV, "1")
    monkeypatch.delenv(FMHA_PERF_TABLE_PATH_ENV, raising=False)
    builtin_from_env = GlobalFmhaSelector.from_env()
    assert builtin_from_env is not None
    assert builtin_from_env.max_compile_cost == FmhaCompileCost.FAST_JIT
    assert len(builtin_from_env.perf_tables) >= 1000

    # Env activation with explicit TRTLLM_FMHA_PERF_TABLE_PATH + TRTLLM_FMHA_MAX_COMPILE_COST overrides.
    monkeypatch.setenv(FMHA_PERF_TABLE_PATH_ENV, str(gb300_tables))
    monkeypatch.setenv(FMHA_MAX_COMPILE_COST_ENV, "slow_jit")
    env_sel = GlobalFmhaSelector.from_env()
    assert env_sel is not None
    assert env_sel.perf_table_path == gb300_tables
    assert env_sel.max_compile_cost == FmhaCompileCost.SLOW_JIT
    assert len(env_sel.perf_tables) >= 2700


@pytest.mark.cpu_only
def test_modeling_v2_thop_attention_dispatch_and_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """thop_attention preserves FallbackFmha fast path by default and dispatches via FmhaManager when configured."""
    from tensorrt_llm._torch.attention.backends.fmha.fallback import FallbackFmha
    from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha, FmhaCompileCost
    from tensorrt_llm._torch.attention.backends.fmha.thop_dispatch import (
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

    # 1) Unconfigured call with attn_metadata takes zero-overhead FallbackFmha fast path.
    thop_attention(**_base_call_kwargs(), attn_metadata=meta)
    assert len(fallback_calls) == 1

    # 2) Configured custom Fmha library dispatches through FmhaManager,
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

    out = thop_attention(
        **{**_base_call_kwargs(), "host_past_key_value_lengths": meta.kv_lens_runtime},
        attn_metadata=meta,
        fmha_libs=(_StubSelectedFmha,),
    )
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
        "tensorrt_llm._torch.attention.backends.fmha.thop_dispatch.get_sm_version", lambda: 103
    )
    monkeypatch.setitem(fmha_registry.FMHA_LIBS, "cute_dsl_mla", _StubCuteDslMla)
    monkeypatch.setitem(fmha_registry.FMHA_LIBS, "fallback", _StubFallback)
    selector = GlobalFmhaSelector(perf_table_path=gb300_tables)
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
    # Put _StubFallback BEFORE _StubCuteDslMla so _StubCuteDslMla can only win via perf tables.
    mla_kwargs["host_past_key_value_lengths"] = mla_meta.kv_lens_runtime
    mla_kwargs["max_num_requests"] = mla_meta.max_num_requests
    mla_kwargs["max_seq_len"] = mla_meta.max_seq_len
    mla_kwargs["attention_window_size"] = mla_meta.max_seq_len
    mla_out = thop_attention(
        **mla_kwargs,
        attn_metadata=mla_meta,
        fmha_libs=(_StubFallback, _StubCuteDslMla),
        fmha_selector=selector,
    )
    assert mla_picked == ["cute_dsl_mla"]
    assert torch.all(mla_out == 7.0)

    # 4) Metadata flag mismatch (use_paged_context_fmha=True vs meta.use_paged_context_fmha=False)
    #    falls back cleanly to FallbackFmha.attention without mutating metadata.
    mismatch_kwargs = _base_call_kwargs()
    mismatch_kwargs["use_paged_context_fmha"] = True
    thop_attention(**mismatch_kwargs, attn_metadata=meta, fmha_libs=(_StubSelectedFmha,))
    assert len(fallback_calls) == 2
    assert meta.use_paged_context_fmha is False
    clear_thop_fmha_dispatcher_cache()


@pytest.mark.cpu_only
def test_modeling_v2_thop_attention_targets_forward_attn_metadata() -> None:
    """Verify wired SM10x thop_attention Modeling V2 targets forward attn_metadata cleanly."""
    repo_root = Path(__file__).resolve().parents[4]
    models_root = repo_root / "tensorrt_llm" / "_torch" / "modeling_v2" / "models"

    thop_targets = (
        models_root / "beam" / "_attention.py",
        models_root / "deepseek_v3" / "r1_0528_nvfp4__sm_10x__default" / "modeling.py",
        models_root / "ergo" / "core.py",
        models_root / "gpt_oss" / "gpt_oss_120b__sm_10x__default" / "modeling.py",
        models_root / "kimi_k31" / "kimi_k31_pro_mxfp4__sm_103__dep" / "modeling.py",
        models_root / "kimi_k31" / "kimi_k31_pro_nvfp4__sm_103__dep" / "modeling.py",
        models_root / "kimi_k31" / "kimi_k31_pro_nvfp4__sm_107__dep16" / "modeling.py",
        models_root / "kimi_k31" / "kimi_k31_pro_nvfp4__sm_107__helix8" / "modeling.py",
        models_root / "kimi_k31" / "kimi_k31_pro_nvfp4__sm_107__tep8" / "modeling.py",
        models_root / "kimi_k31" / "ops" / "attention" / "dsa_attention.py",
        models_root / "kimi_k3_vl" / "mla.py",
        models_root / "kimi_k3_vl" / "ops" / "attention" / "k3_mla_attention.py",
        models_root / "nemotron_shortcut" / "attention_metadata.py",
        models_root / "qwen4_exp" / "qwen3_8_flash_next_fp8__sm_10x__default" / "modeling.py",
        models_root / "qwen4_exp" / "qwen3_8_flash_next_nvfp4__sm_10x__default" / "modeling.py",
        models_root / "qwen4_exp" / "qwen4_35b_a3b_bf16__sm_103__default" / "modeling.py",
        models_root / "qwen4_exp" / "qwen4_35b_a3b_fp8__sm_103__default" / "modeling.py",
        models_root / "qwen4_exp" / "qwen4_35b_a3b_nvfp4__sm_10x__default" / "modeling.py",
    )
    thop_batch_kw_markers = {
        "sequence_length",
        "kv_cache_block_offsets",
        "host_kv_cache_pool_pointers",
        "force_prepare_spec_dec_tree_mask",
    }
    for path in thop_targets:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        # Resolve the local name(s) bound to imported `thop_attention`.
        thop_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if (node.module or "").endswith(("_fmha_selection", "thop_dispatch")):
                    raise AssertionError(
                        f"Unexpected FMHA dispatcher import in {path}; thop_attention dispatches automatically"
                    )
                for alias in node.names:
                    if alias.name == "thop_attention":
                        thop_names.add(alias.asname or alias.name)
        has_batch_dict_forwarding = False
        thop_calls: list[ast.Call] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            func_name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else None
            )
            kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
            md_val = kw_map.get("attn_metadata")
            is_non_none = md_val is not None and not (
                isinstance(md_val, ast.Constant) and md_val.value is None
            )
            if func_name in thop_names:
                thop_calls.append(node)
            elif (
                func_name == "dict" and is_non_none and bool(thop_batch_kw_markers & kw_map.keys())
            ):
                has_batch_dict_forwarding = True

        if thop_names:
            assert thop_calls, f"No thop_attention(...) call found in {path}"
            for call in thop_calls:
                kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
                md_val = kw_map.get("attn_metadata")
                direct_non_none = md_val is not None and not (
                    isinstance(md_val, ast.Constant) and md_val.value is None
                )
                has_kwargs_unpack = any(kw.arg is None for kw in call.keywords)
                assert direct_non_none or (has_kwargs_unpack and has_batch_dict_forwarding), (
                    f"thop_attention call at {path}:{call.lineno} does not forward non-None attn_metadata="
                )
        else:
            # Pure kwargs-builder helper modules (e.g. nemotron_shortcut/attention_metadata.py).
            assert has_batch_dict_forwarding, (
                f"Missing non-None attn_metadata= forwarding in kwargs helper {path}"
            )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "qwen_target",
    (
        "qwen3_8_flash_next_fp8__sm_10x__default",
        "qwen3_8_flash_next_nvfp4__sm_10x__default",
        "qwen4_35b_a3b_bf16__sm_103__default",
        "qwen4_35b_a3b_fp8__sm_103__default",
        "qwen4_35b_a3b_nvfp4__sm_10x__default",
    ),
)
def test_qwen4_exp_step_args_forwards_non_none_attn_metadata(qwen_target: str) -> None:
    """#20: Verify each Qwen target's _step_args forwards the actual metadata object (not None)."""
    path = (
        Path(__file__).resolve().parents[4]
        / "tensorrt_llm"
        / "_torch"
        / "modeling_v2"
        / "models"
        / "qwen4_exp"
        / qwen_target
        / "modeling.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    step_args_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_step_args"
    )
    param_name = step_args_fn.args.args[0].arg
    # Compile just the pure `_step_args` helper in isolation so the test stays CPU-only and fast.
    mod = ast.Module(body=[step_args_fn], type_ignores=[])
    ns: dict[str, object] = {
        "TrtllmAttentionMetadata": object,
        "get_spec_decoding_position_offsets": lambda _md: "sentinel_pos_offsets",
    }
    exec(compile(mod, str(path), "exec"), ns)
    step_args_callable = ns["_step_args"]

    class _AttrEcho:
        def __getattr__(self, name: str) -> str:
            return f"sentinel_{name}"

    md = _AttrEcho()
    result = step_args_callable(md, 1, 8, False)  # type: ignore[operator]
    assert result["attn_metadata"] is md, f"{qwen_target}._step_args did not forward {param_name}"


@pytest.mark.cpu_only
def test_perf_table_fallback_group_resolution_and_exact_spike_suppression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default expanded native fallback libs resolve packaged 'fallback' tables and exact lookups suppress spikes."""
    from tensorrt_llm._torch.attention.backends.fmha.fallback import NATIVE_FMHA_LIBS
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha

    # 1) #26: Expanded native fallback candidate ('trtllm_gen') resolves SM103 'fallback' table
    #    and beats 'cute_dsl_mla' at B=1, KV=1024 (13.376 us vs 16.272 us), then crosses over at B=32, KV=16384.
    gb300_tables = BUILTIN_FMHA_PERF_TABLES_DIR / "sm103"
    events: list[tuple] = []
    stub_trtllm_gen = _make_perf_gated_phased_cls(
        "StubTrtllmGen",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
        compile_cost=FmhaCompileCost.PREBUILT,
    )
    stub_cute_dsl = _make_perf_gated_phased_cls(
        "StubCuteDsl",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
        compile_cost=FmhaCompileCost.FAST_JIT,
    )
    _patch_registry(
        monkeypatch,
        {"trtllm_gen": stub_trtllm_gen, "cute_dsl_mla": stub_cute_dsl},
    )
    monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 103)
    assert TrtllmGenFmha in NATIVE_FMHA_LIBS

    selector = GlobalFmhaSelector(perf_table_path=gb300_tables)
    attn = FakeAttention()
    attn.is_mla_enable = True
    attn.num_heads = 128
    attn.num_kv_heads = 1
    attn.head_dim = 576
    attn.v_head_dim = 512
    attn.has_fp8_kv_cache = True
    setattr(attn, "kv_cache_dtype", "fp8")
    mgr = FmhaManager(
        attn,
        fmha_libs=("cute_dsl_mla", "trtllm_gen"),
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )

    # B=1, KV=1024: fallback (13.376 us) beats cute_dsl_mla (16.272 us) even when cute_dsl_mla is listed first.
    q_small = torch.empty((1, 128 * 576), dtype=torch.bfloat16)
    fwd_small = AttentionForwardArgs(
        attention_input_type=AttentionInputType.generation_only,
        output=torch.empty((1, 128 * 512), dtype=torch.bfloat16),
    )
    meta_small = _make_metadata(
        num_contexts=0,
        num_generations=1,
        tokens_per_block=64,
        kv_lens=torch.tensor([1024], dtype=torch.int32),
    )
    chosen_small = mgr.select(attn, q_small, None, None, meta_small, fwd_small)
    assert isinstance(chosen_small, stub_trtllm_gen)
    ctx_small = FmhaSelectionContext.from_request(
        attn, q_small, meta_small, fwd_small, phase=FmhaPhase.GENERATION
    )
    dec_small = selector.select_best(
        ctx_small,
        mgr.fmha_libs,
        q_small,
        None,
        None,
        meta_small,
        fwd_small,
        phase=FmhaPhase.GENERATION,
    )
    assert dec_small.tier.startswith("perf_")

    # B=32, KV=16384: cute_dsl_mla wins via SM103 perf tables.
    q_large = torch.empty((32, 128 * 576), dtype=torch.bfloat16)
    fwd_large = AttentionForwardArgs(
        attention_input_type=AttentionInputType.generation_only,
        output=torch.empty((32, 128 * 512), dtype=torch.bfloat16),
    )
    meta_large = _make_metadata(
        num_contexts=0,
        num_generations=32,
        tokens_per_block=64,
        kv_lens=torch.full((32,), 16384, dtype=torch.int32),
    )
    chosen_large = mgr.select(attn, q_large, None, None, meta_large, fwd_large)
    assert isinstance(chosen_large, stub_cute_dsl)

    # 2) #15: Exact-shape lookup suppresses the 129.504 us spike in SM107 gqa_split_kv at (B=4, KV=32768).
    sm107_store = FmhaPerfTableStore.load(BUILTIN_FMHA_PERF_TABLES_DIR / "sm107")
    sig_sm107 = FmhaStaticSignature(
        sm_version=107,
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
    gqa_split_table = sm107_store.get_table("gqa_split_kv")
    assert gqa_split_table is not None
    raw_spike = gqa_split_table.get_exact(sig_sm107, 4, 32768)
    assert raw_spike is not None and raw_spike > 100.0
    preds = sm107_store.predict_candidates(sig_sm107, 4, 32768, ("gqa_split_kv", "gqa_decode"))
    assert preds["gqa_split_kv"].latency_us < 20.0
    assert preds["gqa_split_kv"].latency_us < preds["gqa_decode"].latency_us


@pytest.mark.cpu_only
def test_global_selector_compile_budget_prefers_unpredicted_in_budget_over_over_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#13: An over-budget predicted kernel must not beat an unpredicted feasible in-budget kernel."""
    events: list[tuple] = []
    in_budget_cls = _make_perf_gated_phased_cls(
        "InBudgetFastJit",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
        compile_cost=FmhaCompileCost.FAST_JIT,
    )
    over_budget_cls = _make_perf_gated_phased_cls(
        "OverBudgetSlowJit",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
        compile_cost=FmhaCompileCost.SLOW_JIT,
    )
    _patch_registry(monkeypatch, {"in_budget": in_budget_cls, "over_budget": over_budget_cls})

    attn = FakeAttention()
    q = torch.empty((8, 128), dtype=torch.bfloat16)
    meta = _make_metadata(
        num_contexts=0,
        num_generations=8,
        kv_lens=torch.full((8,), 4096, dtype=torch.int32),
    )
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    ctx = FmhaSelectionContext.from_request(attn, q, meta, fwd, phase=FmhaPhase.GENERATION)
    sig = FmhaStaticSignature.from_context(ctx)

    store = FmhaPerfTableStore()
    store.record(sig, 8, 4096, "over_budget", 24.0)

    selector = GlobalFmhaSelector(perf_tables=store, max_compile_cost=FmhaCompileCost.FAST_JIT)
    mgr = FmhaManager(
        attn,
        fmha_libs=("over_budget", "in_budget"),
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )
    chosen = mgr.select(attn, q, None, None, meta, fwd)
    assert isinstance(chosen, in_budget_cls)
    dec = selector.select_best(
        ctx, mgr.fmha_libs, q, None, None, meta, fwd, phase=FmhaPhase.GENERATION
    )
    assert dec.tier == "perf_gate_default"


@pytest.mark.cpu_only
def test_selection_context_mask_enum_name_and_cache_key_selector_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#16/#4/#5/#14/#17: Enum mask names, selector-visible cache key fields, and per-phase KV buckets."""
    from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask

    attn = FakeAttention()
    q_bf16 = torch.empty((4, 128), dtype=torch.bfloat16)
    meta_ctx = _make_metadata(
        num_contexts=2,
        num_generations=0,
        kv_lens=torch.full((2,), 2048, dtype=torch.int32),
    )

    # #16: Direct from_request() resolves integer AttentionForwardArgs.mask_type to enum names.
    causal_ctx = FmhaSelectionContext.from_request(
        attn,
        q_bf16,
        meta_ctx,
        AttentionForwardArgs(attention_mask=PredefinedAttentionMask.CAUSAL),
        phase=FmhaPhase.CONTEXT,
    )
    full_ctx = FmhaSelectionContext.from_request(
        attn,
        q_bf16,
        meta_ctx,
        AttentionForwardArgs(attention_mask=PredefinedAttentionMask.FULL),
        phase=FmhaPhase.CONTEXT,
    )
    assert causal_ctx.attention_mask_type == "causal"
    assert full_ctx.attention_mask_type == "padding"
    assert causal_ctx.has_variable_window is False
    # #29: End-only variable window sets has_variable_window=True (matching Fmha.is_supported).
    end_only_ctx = FmhaSelectionContext.from_request(
        attn,
        q_bf16,
        meta_ctx,
        AttentionForwardArgs(variable_window_token_ends=torch.tensor([1, 2], dtype=torch.int32)),
        phase=FmhaPhase.CONTEXT,
    )
    assert end_only_ctx.has_variable_window is True

    # #4/#5/#17: Cache keys distinguish q_dtype, attention_input_type, is_chunked_prefill,
    # and generation_rows_uniform when a selector is active.
    events: list[tuple] = []
    lib_a = _make_perf_gated_phased_cls(
        "KeyLibA", {FmhaPhase.CONTEXT, FmhaPhase.GENERATION}, events
    )
    lib_b = _make_perf_gated_phased_cls(
        "KeyLibB", {FmhaPhase.CONTEXT, FmhaPhase.GENERATION}, events
    )
    lib_a.supports_variable_window = True
    lib_b.supports_variable_window = True
    _patch_registry(monkeypatch, {"lib_a": lib_a, "lib_b": lib_b})

    class _FieldSensitiveSelector:
        def rank_candidates(self, context: FmhaSelectionContext, candidates):
            prefer_b = (
                context.q_dtype == "float16"
                or context.attention_input_type == "context_only"
                or context.is_chunked_prefill
                or not context.generation_rows_uniform
                or context.has_variable_window
            )
            return list(reversed(candidates)) if prefer_b else list(candidates)

    mgr = FmhaManager(
        attn,
        fmha_libs=("lib_a", "lib_b"),
        use_fmha_libs_env=False,
        fmha_selector=_FieldSensitiveSelector(),
    )

    # q.dtype: BF16 -> lib_a, FP16 -> lib_b (same shape).
    fwd_mixed = AttentionForwardArgs(attention_input_type=AttentionInputType.mixed)
    assert isinstance(mgr.select(attn, q_bf16, None, None, meta_ctx, fwd_mixed), lib_a)
    # End-only variable window must not alias with the normal entry in FmhaManager._cache
    # (both with a selector and on the default no-selector path).
    fwd_var_end = AttentionForwardArgs(
        attention_input_type=AttentionInputType.mixed,
        variable_window_token_ends=torch.tensor([1, 2], dtype=torch.int32),
    )
    assert isinstance(mgr.select(attn, q_bf16, None, None, meta_ctx, fwd_var_end), lib_b)
    lib_no_vw = _make_perf_gated_phased_cls(
        "KeyLibNoVw", {FmhaPhase.CONTEXT, FmhaPhase.GENERATION}, events
    )
    lib_vw = _make_perf_gated_phased_cls(
        "KeyLibVw", {FmhaPhase.CONTEXT, FmhaPhase.GENERATION}, events
    )
    lib_vw.supports_variable_window = True
    mgr_default = FmhaManager(
        attn,
        fmha_libs=(lib_no_vw, lib_vw),
        use_fmha_libs_env=False,
        fmha_selector=None,
    )
    assert isinstance(mgr_default.select(attn, q_bf16, None, None, meta_ctx, fwd_mixed), lib_no_vw)
    assert isinstance(mgr_default.select(attn, q_bf16, None, None, meta_ctx, fwd_var_end), lib_vw)
    q_fp16 = torch.empty((4, 128), dtype=torch.float16)
    assert isinstance(mgr.select(attn, q_fp16, None, None, meta_ctx, fwd_mixed), lib_b)

    # attention_input_type: mixed -> lib_a, context_only -> lib_b (same context-only metadata).
    fwd_ctx_only = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)
    assert isinstance(mgr.select(attn, q_bf16, None, None, meta_ctx, fwd_ctx_only), lib_b)

    # is_chunked_prefill: unchunked -> lib_a, cached prefix -> lib_b.
    meta_chunked = _make_metadata(
        num_contexts=2,
        num_generations=0,
        kv_lens=torch.full((2,), 2048, dtype=torch.int32),
    )
    meta_chunked.num_cached_tokens_per_seq = [512, 0]
    assert isinstance(mgr.select(attn, q_bf16, None, None, meta_chunked, fwd_mixed), lib_b)

    # generation_rows_uniform: [2, 2] -> lib_a, [1, 3] -> lib_b (same token count = 4).
    meta_uniform = _make_metadata(
        num_contexts=0,
        num_generations=2,
        kv_lens=torch.full((2,), 1024, dtype=torch.int32),
    )
    meta_uniform.seq_lens = torch.tensor([2, 2], dtype=torch.int32)
    meta_uniform.host_seq_lens = torch.tensor([2, 2], dtype=torch.int32)
    meta_ragged = _make_metadata(
        num_contexts=0,
        num_generations=2,
        kv_lens=torch.full((2,), 1024, dtype=torch.int32),
    )
    meta_ragged.seq_lens = torch.tensor([1, 3], dtype=torch.int32)
    meta_ragged.host_seq_lens = torch.tensor([1, 3], dtype=torch.int32)
    fwd_gen = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    assert isinstance(mgr.select(attn, q_bf16, None, None, meta_uniform, fwd_gen), lib_a)
    assert isinstance(mgr.select(attn, q_bf16, None, None, meta_ragged, fwd_gen), lib_b)

    # #14: Mixed batch with context KV=65536 and generation KV=1024 passes phase-specific KV lengths.
    observed_kv_by_phase: dict[FmhaPhase, int] = {}

    class _PhaseKvGlobalSelector(GlobalFmhaSelector):
        def select_best(
            self, context, candidates, q, k, v, metadata, forward_args, *, phase=None, declined=()
        ):
            if phase is not None:
                observed_kv_by_phase[phase] = context.max_kv_len
            return super().select_best(
                context, candidates, q, k, v, metadata, forward_args, phase=phase, declined=declined
            )

    mixed_meta = _make_metadata(
        num_contexts=1,
        num_generations=1,
        kv_lens=torch.tensor([65536, 1024], dtype=torch.int32),
    )
    mixed_meta.kv_lens_runtime = torch.tensor([65536, 1024], dtype=torch.int32)
    mixed_meta.host_past_key_value_lengths = torch.tensor([65536, 1024], dtype=torch.int32)
    mixed_meta.prompt_lens_cpu_runtime = torch.tensor([65536, 1024], dtype=torch.int32)

    q_mixed = torch.empty((2, 128), dtype=torch.bfloat16)
    ctx_probe = FmhaSelectionContext.from_request(
        attn, q_mixed, mixed_meta, fwd_mixed, phase=FmhaPhase.CONTEXT, max_kv_len=65536
    )
    gen_probe = FmhaSelectionContext.from_request(
        attn, q_mixed, mixed_meta, fwd_mixed, phase=FmhaPhase.GENERATION, max_kv_len=1024
    )
    mixed_store = FmhaPerfTableStore()
    mixed_store.record(FmhaStaticSignature.from_context(ctx_probe), 1, 65536, "lib_a", 10.0)
    mixed_store.record(FmhaStaticSignature.from_context(ctx_probe), 1, 65536, "lib_b", 50.0)
    mixed_store.record(FmhaStaticSignature.from_context(gen_probe), 1, 1024, "lib_a", 50.0)
    mixed_store.record(FmhaStaticSignature.from_context(gen_probe), 1, 1024, "lib_b", 10.0)
    # Put opposite latencies at KV=65536 for generation so leaking ctx KV=65536 would pick lib_a.
    mixed_store.record(FmhaStaticSignature.from_context(gen_probe), 1, 65536, "lib_a", 5.0)
    mixed_store.record(FmhaStaticSignature.from_context(gen_probe), 1, 65536, "lib_b", 80.0)

    mixed_mgr = FmhaManager(
        attn,
        fmha_libs=("lib_a", "lib_b"),
        use_fmha_libs_env=False,
        fmha_selector=_PhaseKvGlobalSelector(perf_tables=mixed_store),
    )
    chosen_mixed = mixed_mgr.select(attn, q_mixed, None, None, mixed_meta, fwd_mixed)
    assert observed_kv_by_phase[FmhaPhase.CONTEXT] == 65536
    assert observed_kv_by_phase[FmhaPhase.GENERATION] == 1024
    assert isinstance(chosen_mixed, CombinedFmha)
    assert isinstance(chosen_mixed._context_impl, lib_a)
    assert isinstance(chosen_mixed._generation_impl, lib_b)


@pytest.mark.cpu_only
def test_mixed_batch_ranked_pair_fallback_and_phase_exclusion_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#6/#7: Mixed-batch tries next ranked phase pair and preserves phase exclusions on whole-batch fallback."""
    events: list[tuple] = []
    # #6: lib_a supports CONTEXT and GENERATION separately, but NOT phase=None; lib_b supports GENERATION.
    lib_a = _make_perf_gated_phased_cls(
        "PhaseOnlyA", {FmhaPhase.CONTEXT, FmhaPhase.GENERATION}, events
    )
    lib_b = _make_perf_gated_phased_cls("GenAltB", {FmhaPhase.GENERATION}, events)
    _patch_registry(monkeypatch, {"lib_a": lib_a, "lib_b": lib_b})

    class _PhaseDistinctSelector:
        def rank_candidates(self, context: FmhaSelectionContext, candidates):
            # Rank whole-batch differently from per-phase so the ranked mixed-batch pairing path runs.
            return list(reversed(candidates)) if context.phase is None else list(candidates)

    attn = FakeAttention()
    q = torch.empty((2, 128), dtype=torch.bfloat16)
    meta = _make_metadata(
        num_contexts=1,
        num_generations=1,
        kv_lens=torch.full((2,), 2048, dtype=torch.int32),
    )
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.mixed)

    mgr = FmhaManager(
        attn,
        fmha_libs=("lib_a", "lib_b"),
        use_fmha_libs_env=False,
        fmha_selector=_PhaseDistinctSelector(),
    )
    chosen = mgr.select(attn, q, None, None, meta, fwd)
    assert isinstance(chosen, CombinedFmha)
    assert isinstance(chosen._context_impl, lib_a)
    assert isinstance(chosen._generation_impl, lib_b)

    # #7: Generation selector excludes whole_a, gen_bad cannot serve generation, whole_c is eligible for both.
    whole_a = _make_perf_gated_phased_cls(
        "WholeA", {FmhaPhase.CONTEXT, FmhaPhase.GENERATION, None}, events
    )
    gen_bad = _make_perf_gated_phased_cls("GenBad", {FmhaPhase.CONTEXT}, events)
    whole_c = _make_perf_gated_phased_cls("WholeC", {None}, events)
    _patch_registry(monkeypatch, {"whole_a": whole_a, "gen_bad": gen_bad, "whole_c": whole_c})

    class _ExcludeAForGenSelector:
        def rank_candidates(self, context: FmhaSelectionContext, candidates):
            if context.phase == FmhaPhase.GENERATION:
                return [c for c in candidates if fmha_lib_name(c) != "whole_a"]
            return list(candidates)

    mgr_excl = FmhaManager(
        attn,
        fmha_libs=("whole_a", "gen_bad", "whole_c"),
        use_fmha_libs_env=False,
        fmha_selector=_ExcludeAForGenSelector(),
    )
    chosen_excl = mgr_excl.select(attn, q, None, None, meta, fwd)
    assert isinstance(chosen_excl, whole_c)


@pytest.mark.cpu_only
def test_modeling_v2_dispatch_guards_rope_table_and_no_hotpath_env_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#18/#19/#22/#23/#24/#25: Sparse DSA, override bypass, rope resize, and no hot-path env reads."""
    import os

    from tensorrt_llm._torch.attention.backends.fmha import thop_dispatch as mv2_fmha
    from tensorrt_llm._torch.attention.backends.fmha.fallback import FallbackFmha
    from tensorrt_llm._torch.attention.backends.fmha.fp4_mla import Fp4MlaFmha
    from tensorrt_llm._torch.attention.backends.interface import RopeParams
    from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
    from tensorrt_llm.quantization.mode import QuantMode

    monkeypatch.delenv(FMHA_GLOBAL_SELECTOR_ENV, raising=False)
    mv2_fmha.clear_thop_fmha_dispatcher_cache()

    fallback_calls: list[dict] = []
    monkeypatch.setattr(
        FallbackFmha, "attention", staticmethod(lambda **kwargs: fallback_calls.append(kwargs))
    )

    dense_calls: list[str] = []

    class _DenseOnlyMlaStub(Fmha):
        compile_cost = FmhaCompileCost.FAST_JIT

        def is_supported(self, q, k, v, metadata, forward_args, *, phase=None) -> bool:
            # Mirror real dense MLA kernels (CuteDslMlaFmha / PrimsTSFmha): decline when sparse_params is set.
            return self.attn.sparse_params is None

        def forward(self, q, k, v, metadata, forward_args) -> None:
            dense_calls.append("dense")

    seq_len_t = torch.full((32,), 16384, dtype=torch.int32)
    host_kv_t = torch.full((32,), 16384, dtype=torch.int32)
    host_total_t = torch.tensor([0, 32 * 16384], dtype=torch.int64)
    block_offsets_t = torch.zeros((1, 32, 2, 16), dtype=torch.int32)

    base_md = SimpleNamespace(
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
        kv_lens_cuda_runtime=seq_len_t,
        kv_lens_runtime=host_kv_t,
        host_total_kv_lens=host_total_t,
        kv_cache_block_offsets=block_offsets_t,
        host_kv_cache_pool_pointers=None,
        host_kv_cache_pool_mapping=None,
        kv_cache_params=None,
        prompt_lens_cpu_runtime=torch.ones(32, dtype=torch.int32),
        num_sparse_topk=0,
        kv_cache_manager=SimpleNamespace(layer_offsets={0: 0}),
    )

    def _call_kwargs() -> dict:
        q = torch.zeros((32, 64 * 576), dtype=torch.bfloat16)
        return dict(
            q=q,
            k=None,
            v=None,
            output=torch.zeros((32, 64 * 512), dtype=torch.bfloat16),
            output_sf=None,
            workspace=None,
            sequence_length=seq_len_t,
            host_past_key_value_lengths=host_kv_t,
            host_total_kv_lens=host_total_t,
            context_lengths=torch.ones(32, dtype=torch.int32),
            host_context_lengths=torch.ones(32, dtype=torch.int32),
            host_request_types=torch.ones(32, dtype=torch.int32),
            max_context_q_len_override=None,
            kv_cache_block_offsets=block_offsets_t,
            host_kv_cache_pool_pointers=None,
            host_kv_cache_pool_mapping=None,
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
            is_fused_qkv=False,
            update_kv_cache=True,
            predicted_tokens_per_seq=1,
            local_layer_idx=0,
            num_heads=64,
            num_kv_heads=1,
            head_size=576,
            tokens_per_block=64,
            max_num_requests=32,
            max_context_length=4096,
            max_seq_len=32768,
            attention_window_size=32768,
            beam_width=1,
            mask_type=1,
            quant_mode=int(QuantMode.from_description(use_fp8_kv_cache=True)),
            q_scaling=1.0,
            position_embedding_type=0,
            rope_dim=64,
            rope_base=10000.0,
            rope_scale_type=0,
            rope_scale=1.0,
            rope_short_m_scale=1.0,
            rope_long_m_scale=1.0,
            rope_max_positions=4096,
            rope_original_max_positions=4096,
            use_paged_context_fmha=False,
            attention_input_type=2,
            is_mla_enable=True,
            chunked_prefill_buffer_batch_size=1,
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=512,
            rope_append=True,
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
        )

    # #18: Sparse DSA call without sparse_metadata_params declines dispatch -> FallbackFmha.attention.
    dsa_kw = _call_kwargs()
    dsa_kw["sparse_attn_indices"] = torch.zeros((32, 2048), dtype=torch.int32)
    thop_attention(**dsa_kw, attn_metadata=base_md, fmha_libs=(_DenseOnlyMlaStub,))
    assert dense_calls == []
    assert len(fallback_calls) == 1

    # #18b: Real DSA metadata carries sparse_metadata_params (DSAMetadataParams):
    # adapter resolves algorithm="dsa" and uses_dsa_sparse_mla=True, dense MLA declines,
    # and a DSA-aware backend handles the call.
    dsa_calls: list[tuple[str | None, bool]] = []

    class _DsaAwareMlaStub(Fmha):
        compile_cost = FmhaCompileCost.PREBUILT

        def is_supported(self, q, k, v, metadata, forward_args, *, phase=None) -> bool:
            return getattr(self.attn.sparse_params, "algorithm", None) == "dsa"

        def forward(self, q, k, v, metadata, forward_args) -> None:
            dsa_calls.append(
                (
                    getattr(self.attn.sparse_params, "algorithm", None),
                    bool(self.attn.uses_dsa_sparse_mla),
                )
            )

    class DSAMetadataParams:
        pass

    class DeepSeekV4MetadataParams(DSAMetadataParams):
        pass

    dsa_meta_params = DSAMetadataParams()
    pool_ptrs = torch.zeros((1, 2, 2), dtype=torch.int64)
    dsa_md = SimpleNamespace(
        **{
            **vars(base_md),
            "host_kv_cache_pool_pointers": pool_ptrs,
            "sparse_metadata_params": dsa_meta_params,
        }
    )
    dsa_kw_ok = _call_kwargs()
    dsa_kw_ok["sparse_attn_indices"] = torch.zeros((32, 2048), dtype=torch.int32)
    dsa_kw_ok["host_kv_cache_pool_pointers"] = pool_ptrs
    thop_attention(
        **dsa_kw_ok, attn_metadata=dsa_md, fmha_libs=(_DenseOnlyMlaStub, _DsaAwareMlaStub)
    )
    assert dense_calls == []
    assert dsa_calls == [("dsa", True)]
    assert len(fallback_calls) == 1

    # DeepSeekV4MetadataParams subclasses DSAMetadataParams and must resolve to deepseek_v4 -> fallback.
    dsv4_md = SimpleNamespace(
        **{
            **vars(base_md),
            "host_kv_cache_pool_pointers": pool_ptrs,
            "sparse_metadata_params": DeepSeekV4MetadataParams(),
        }
    )
    thop_attention(**dsa_kw_ok, attn_metadata=dsv4_md, fmha_libs=(_DsaAwareMlaStub,))
    assert len(dsa_calls) == 1
    assert len(fallback_calls) == 2

    # Overridden host_kv_cache_pool_pointers (e.g. kimi_k31 _k31_pool_pointers()) bypasses dispatch.
    dsa_kw_pool_override = dict(dsa_kw_ok)
    dsa_kw_pool_override["host_kv_cache_pool_pointers"] = torch.zeros((1, 2, 2), dtype=torch.int64)
    thop_attention(**dsa_kw_pool_override, attn_metadata=dsa_md, fmha_libs=(_DsaAwareMlaStub,))
    assert len(dsa_calls) == 1
    assert len(fallback_calls) == 3

    # #23: Per-call num_sparse_topk=2048 override vs md.num_sparse_topk=0 bypasses selection cleanly.
    topk_kw = _call_kwargs()
    topk_kw["num_sparse_topk"] = 2048
    thop_attention(**topk_kw, attn_metadata=base_md, fmha_libs=(_DenseOnlyMlaStub,))
    assert dense_calls == []
    assert len(fallback_calls) == 4
    assert fallback_calls[-1]["num_sparse_topk"] == 2048
    assert base_md.num_sparse_topk == 0

    # #19/#22: Per-call sequence_length / max_num_requests overrides bypass selection.
    chunk_kw = _call_kwargs()
    chunk_kw["sequence_length"] = torch.full((32,), 512, dtype=torch.int32)
    thop_attention(**chunk_kw, attn_metadata=base_md, fmha_libs=(_DenseOnlyMlaStub,))
    assert dense_calls == []
    assert len(fallback_calls) == 5

    helix_kw = _call_kwargs()
    helix_kw["max_num_requests"] = 8
    thop_attention(**helix_kw, attn_metadata=base_md, fmha_libs=(_DenseOnlyMlaStub,))
    assert dense_calls == []
    assert len(fallback_calls) == 6

    # Undersized MLA context rotary_cos_sin table (e.g. 1x layout or < max_seq_len * 2 * rope_dim)
    # falls back cleanly to FallbackFmha.attention instead of rebuilding/corrupting identity/YaRN tables.
    ctx_md = SimpleNamespace(
        **{
            **vars(base_md),
            "num_contexts": 1,
            "num_ctx_tokens": 32,
            "num_generations": 0,
            "max_seq_len": 1024,
        }
    )
    ctx_kw_1x = _call_kwargs()
    ctx_kw_1x["attention_input_type"] = 1
    ctx_kw_1x["max_seq_len"] = 1024
    ctx_kw_1x["rotary_cos_sin"] = torch.ones(
        1024 * 64, dtype=torch.float32
    )  # 1x, half of duplicated MLA size
    thop_attention(**ctx_kw_1x, attn_metadata=ctx_md, fmha_libs=(_DenseOnlyMlaStub,))
    assert dense_calls == []
    assert len(fallback_calls) == 7

    ctx_kw_2x = _call_kwargs()
    ctx_kw_2x["attention_input_type"] = 1
    ctx_kw_2x["max_seq_len"] = 1024
    ctx_kw_2x["rotary_cos_sin"] = torch.ones(
        1024 * 64 * 2, dtype=torch.float32
    )  # duplicated MLA layout
    thop_attention(**ctx_kw_2x, attn_metadata=ctx_md, fmha_libs=(_DenseOnlyMlaStub,))
    assert dense_calls == ["dense"]
    assert len(fallback_calls) == 7

    # _FlatLayerAdapter._ensure_rope_table_size accounts for duplicate_data=True on MLA, never mutates
    # RopeParams, and raises if reached with an undersized table instead of silently rebuilding.
    dispatcher_kwargs = dict(
        layer_idx=0,
        local_layer_idx=0,
        num_heads=128,
        num_kv_heads=1,
        head_dim=576,
        v_head_dim=512,
        is_mla_enable=True,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        rope_append=True,
        predicted_tokens_per_seq=1,
        quant_mode=int(QuantMode.from_description(use_fp8_kv_cache=True)),
        q_scaling=1.0,
        attention_chunk_size=None,
        position_embedding_type=0,
        skip_correction_threshold=0.0,
        sparse_params=None,
        device=torch.device("cpu"),
        fmha_libs=(_DenseOnlyMlaStub,),
        fmha_selector=None,
        use_fmha_libs_env=False,
    )
    rope_params = RopeParams(dim=64, max_positions=512, duplicate_data=True)
    adapter, manager = mv2_fmha._get_or_create_thop_dispatcher(
        rope_params=rope_params, **dispatcher_kwargs
    )
    caller_cos_sin = torch.ones(1024 * 64 * 2, dtype=torch.float32)
    adapter.rotary_cos_sin = caller_cos_sin
    adapter._ensure_rope_table_size(1024)
    assert adapter.rotary_cos_sin is caller_cos_sin
    assert adapter.rope_params.max_positions == 512
    with pytest.raises(RuntimeError, match="below required 2048"):
        adapter._ensure_rope_table_size(2048)

    # _FlatLayerAdapter never admits Fp4MlaFmha (which needs V1 fp4_mla_state & get_fp4_mla_local_layer_idx).
    fp4_adapter, _ = mv2_fmha._get_or_create_thop_dispatcher(
        rope_params=rope_params,
        **{**dispatcher_kwargs, "quant_mode": int(QuantMode.NVFP4_KV_CACHE)},
    )
    assert fp4_adapter.uses_fp4_mla_attention is False
    assert Fp4MlaFmha.is_available(fp4_adapter) is False  # type: ignore[arg-type]

    adapter_again, manager_again = mv2_fmha._get_or_create_thop_dispatcher(
        rope_params=RopeParams(dim=64, max_positions=512, duplicate_data=True), **dispatcher_kwargs
    )
    assert adapter_again is adapter
    assert manager_again is manager

    # #25: Hot-path should_dispatch_thop_fmha() and is_fmha_perf_gate_bypassed() never read os.environ.
    def _forbid_env(*args, **kwargs):
        raise AssertionError("Per-step FMHA dispatch must not read os.environ")

    with monkeypatch.context() as mp:
        mp.setattr(os.environ, "get", _forbid_env)
        assert mv2_fmha.should_dispatch_thop_fmha(base_md) is False
        assert is_fmha_perf_gate_bypassed() is False
    mv2_fmha.clear_thop_fmha_dispatcher_cache()


def test_global_selector_autotuner_warmup_exercises_uses_autotuner_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.attention.backends.fmha.cute_dsl_mla import CuteDslMlaFmha
    from tensorrt_llm._torch.autotuner import AutoTuner

    assert Fmha.uses_autotuner is False
    assert CuteDslMlaFmha.uses_autotuner is True

    events: list[tuple] = []
    fast_prebuilt = _make_perf_gated_phased_cls(
        "FastPrebuiltMlaFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
    )
    fast_prebuilt.compile_cost = FmhaCompileCost.PREBUILT

    autotuned_jit = _make_perf_gated_phased_cls(
        "AutotunedJitMlaFmha",
        {FmhaPhase.GENERATION},
        events,
        capable=True,
        perf_favorable=True,
    )
    autotuned_jit.compile_cost = FmhaCompileCost.FAST_JIT
    autotuned_jit.uses_autotuner = True

    monkeypatch.setattr(
        fmha_registry,
        "FMHA_LIBS",
        {"fast_prebuilt": fast_prebuilt, "autotuned_jit": autotuned_jit},
    )
    monkeypatch.setattr(fmha_registry, "INITIALIZED_FMHA_LIBS", set())
    monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 100)

    attn = FakeAttention()
    attn.is_mla_enable = True
    q = torch.empty((1, 128), dtype=torch.bfloat16)
    meta = _make_metadata(
        num_contexts=0,
        num_generations=1,
        kv_lens=torch.full((1,), 2048, dtype=torch.int32),
    )
    fwd = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    ctx = FmhaSelectionContext.from_request(
        attn, q, meta, fwd, phase=FmhaPhase.GENERATION, sm_version=100
    )

    store = FmhaPerfTableStore(env_fingerprint="autotuner-env")
    store.record_many(
        FmhaStaticSignature.from_context(ctx),
        ctx.generation_batch_size,
        ctx.max_kv_len,
        {"fast_prebuilt": 10.0, "autotuned_jit": 18.0},
    )
    selector = GlobalFmhaSelector(
        perf_tables=store,
        env_fingerprint="autotuner-env",
        max_compile_cost=FmhaCompileCost.FAST_JIT,
    )
    manager = FmhaManager(
        attn,
        fmha_libs=["fast_prebuilt", "autotuned_jit"],
        use_fmha_libs_env=False,
        fmha_selector=selector,
    )

    # Normal serving: fastest backend in the offline table wins.
    fake_tuner = SimpleNamespace(is_tuning_mode=False)
    monkeypatch.setattr(AutoTuner, "_instance", fake_tuner)
    assert type(manager.select(attn, q, None, None, meta, fwd)).__name__ == "FastPrebuiltMlaFmha"
    assert len(manager._cache) == 1

    # During AutoTuner warmup: reachable uses_autotuner backend is exercised without polluting cache.
    manager._cache.clear()
    fake_tuner.is_tuning_mode = True
    decision = selector.select_best(
        ctx, manager.fmha_libs, q, None, None, meta, fwd, phase=FmhaPhase.GENERATION
    )
    assert decision.tier == "autotuner_warmup"
    assert type(decision.selected).__name__ == "AutotunedJitMlaFmha"
    assert type(manager.select(attn, q, None, None, meta, fwd)).__name__ == "AutotunedJitMlaFmha"
    assert len(manager._cache) == 0

    # Respects max_compile_cost even during tuning mode.
    prebuilt_selector = GlobalFmhaSelector(
        perf_tables=store,
        env_fingerprint="autotuner-env",
        max_compile_cost=FmhaCompileCost.PREBUILT,
    )
    prebuilt_decision = prebuilt_selector.select_best(
        ctx, manager.fmha_libs, q, None, None, meta, fwd, phase=FmhaPhase.GENERATION
    )
    assert prebuilt_decision.tier == "perf_exact"
    assert type(prebuilt_decision.selected).__name__ == "FastPrebuiltMlaFmha"

    # When no perf table exists for the static signature, tuning mode still warms up uses_autotuner.
    empty_selector = GlobalFmhaSelector(
        perf_tables=FmhaPerfTableStore(env_fingerprint="empty-env"),
        env_fingerprint="empty-env",
        max_compile_cost=FmhaCompileCost.FAST_JIT,
    )
    empty_decision = empty_selector.select_best(
        ctx, manager.fmha_libs, q, None, None, meta, fwd, phase=FmhaPhase.GENERATION
    )
    assert empty_decision.tier == "autotuner_warmup"
    assert type(empty_decision.selected).__name__ == "AutotunedJitMlaFmha"

    # After tuning exits, serving immediately picks the fastest offline winner again.
    fake_tuner.is_tuning_mode = False
    assert type(manager.select(attn, q, None, None, meta, fwd)).__name__ == "FastPrebuiltMlaFmha"
