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

import gc
import itertools
import weakref
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest
import torch
from fmha_test_utils import FakeAttention, FakeFmha, FakePhasedFmha

from tensorrt_llm._torch.attention.backends.fmha import manager as fmha_manager
from tensorrt_llm._torch.attention.backends.fmha import registry as fmha_registry
from tensorrt_llm._torch.attention.backends.fmha.combined import (
    CombinedFmha,
    generation_rows_uniform,
)
from tensorrt_llm._torch.attention.backends.fmha.interface import FmhaPhase
from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager
from tensorrt_llm._torch.attention.backends.fmha.phased import PhasedFmha
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.attention.backends.sparse.params import (
    BlockSparseForwardInputs,
    SparseRuntimeParams,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only


def _make_manager(*, sanity_check_enabled: bool = False) -> tuple[FakeAttention, FmhaManager]:
    attn = FakeAttention()
    with patch.object(fmha_manager, "get_enabled_fmha_lib_classes", return_value=[]):
        manager = FmhaManager(attn)
    manager._cache_sanity_check_enabled = sanity_check_enabled
    return attn, manager


def _make_metadata(
    *,
    num_contexts: int,
    num_generations: int,
    num_ctx_tokens: int = 0,
    use_spec_decoding: bool = False,
    num_sparse_topk: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        num_contexts=num_contexts,
        num_generations=num_generations,
        num_ctx_tokens=num_ctx_tokens,
        use_spec_decoding=use_spec_decoding,
        num_sparse_topk=num_sparse_topk,
        fmha_plan_caches={},
    )


def test_manager_does_not_retain_attention() -> None:
    attn, manager = _make_manager()
    attn_ref = weakref.ref(attn)

    del attn
    gc.collect()

    assert attn_ref() is None
    assert manager.fmha_libs == []


def test_select_non_mla_fmha_combines_supported_phases() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    context_fmha = FakePhasedFmha(attn, {FmhaPhase.CONTEXT}, "context", events)
    generation_fmha = FakePhasedFmha(attn, {FmhaPhase.GENERATION}, "generation", events)
    manager.fmha_libs = [context_fmha, generation_fmha]

    selected = manager.select(
        attn,
        torch.empty((2, 4)),
        None,
        None,
        _make_metadata(num_contexts=1, num_generations=1, num_ctx_tokens=1),
        AttentionForwardArgs(attention_input_type=AttentionInputType.mixed),
    )

    assert isinstance(selected, CombinedFmha)
    assert selected.attn is attn
    assert selected._get_context_impl() is context_fmha
    assert selected._get_generation_impl() is generation_fmha
    assert events == [
        ("support", "context", None),
        ("support", "context", FmhaPhase.CONTEXT),
        ("support", "context", FmhaPhase.GENERATION),
        ("support", "generation", None),
        ("support", "generation", FmhaPhase.GENERATION),
    ]


def test_select_non_mla_fmha_checks_followup_support() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    context_fmha = FakePhasedFmha(attn, {FmhaPhase.CONTEXT}, "context", events)
    unsupported_followup = FakePhasedFmha(attn, set(), "followup", events)
    manager.fmha_libs = [context_fmha, unsupported_followup]

    selected = manager.select(
        attn,
        torch.empty((2, 4)),
        None,
        None,
        _make_metadata(num_contexts=1, num_generations=1, num_ctx_tokens=1),
        AttentionForwardArgs(attention_input_type=AttentionInputType.mixed),
    )

    assert selected is None
    assert events == [
        ("support", "context", None),
        ("support", "context", FmhaPhase.CONTEXT),
        ("support", "context", FmhaPhase.GENERATION),
        ("support", "followup", None),
        ("support", "followup", FmhaPhase.GENERATION),
    ]


def test_select_non_mla_fmha_reuses_one_implementation() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    fmha = FakePhasedFmha(
        attn,
        {None, FmhaPhase.CONTEXT, FmhaPhase.GENERATION},
        "both",
        events,
    )
    manager.fmha_libs = [fmha]

    selected = manager.select(
        attn,
        torch.empty((2, 4)),
        None,
        None,
        _make_metadata(num_contexts=1, num_generations=1, num_ctx_tokens=1),
        AttentionForwardArgs(attention_input_type=AttentionInputType.mixed),
    )

    assert selected is fmha
    assert events == [("support", "both", None)]


def test_select_non_mla_fmha_skips_same_phased_implementation_after_full_rejection() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    phased_fmha = FakePhasedFmha(
        attn,
        {FmhaPhase.CONTEXT, FmhaPhase.GENERATION},
        "phased",
        events,
    )
    fallback_fmha = FakeFmha(attn, "fallback", events)
    manager.fmha_libs = [phased_fmha, fallback_fmha]

    selected = manager.select(
        attn,
        torch.empty((2, 4)),
        None,
        None,
        _make_metadata(num_contexts=1, num_generations=1),
        AttentionForwardArgs(attention_input_type=AttentionInputType.mixed),
    )

    assert selected is fallback_fmha
    assert events == [
        ("support", "phased", None),
        ("support", "phased", FmhaPhase.CONTEXT),
        ("support", "phased", FmhaPhase.GENERATION),
        ("support", "fallback", None),
    ]


def test_select_non_mla_fmha_uses_context_only_phased_implementation() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    context_fmha = FakePhasedFmha(attn, {FmhaPhase.CONTEXT}, "context", events)
    manager.fmha_libs = [context_fmha]

    selected = manager.select(
        attn,
        torch.empty((2, 4)),
        None,
        None,
        _make_metadata(num_contexts=1, num_generations=0),
        AttentionForwardArgs(attention_input_type=AttentionInputType.mixed),
    )

    assert selected is context_fmha
    assert events == [
        ("support", "context", None),
        ("support", "context", FmhaPhase.CONTEXT),
    ]


def test_select_non_mla_fmha_preserves_registry_order() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    non_phased_fmha = FakeFmha(attn, "non-phased", events)
    phased_fmha = FakePhasedFmha(
        attn,
        {FmhaPhase.CONTEXT, FmhaPhase.GENERATION},
        "phased",
        events,
    )
    manager.fmha_libs = [non_phased_fmha, phased_fmha]

    selected = manager.select(
        attn,
        torch.empty((2, 4)),
        None,
        None,
        _make_metadata(num_contexts=1, num_generations=1, num_ctx_tokens=1),
        AttentionForwardArgs(attention_input_type=AttentionInputType.mixed),
    )

    assert selected is non_phased_fmha
    assert events == [("support", "non-phased", None)]


def _whole_batch_fake(attn, events, supported_phases=None):
    """A phased library that supports whole mixed batches and their phases (like the thop op)."""
    if supported_phases is None:
        supported_phases = {None, FmhaPhase.CONTEXT, FmhaPhase.GENERATION}
    return FakePhasedFmha(attn, supported_phases, "fallback", events)


class _PairingFakePhasedFmha(FakePhasedFmha):
    """A generation library that opted in to pair with a whole-batch context library."""

    pairs_with_whole_batch_context = True


def _select_mixed(manager, attn, *, num_contexts=1, num_generations=2):
    return manager.select(
        attn,
        torch.empty((1 + 4 * num_generations, 4)),
        None,
        None,
        _make_metadata(
            num_contexts=num_contexts,
            num_generations=num_generations,
            num_ctx_tokens=num_contexts,
        ),
        AttentionForwardArgs(attention_input_type=AttentionInputType.mixed),
    )


def test_select_non_mla_fmha_pairs_generation_library_with_whole_batch_context() -> None:
    """A mixed batch: the opted-in generation library keeps its rows, the phased whole-batch
    library takes only the context requests."""
    events: list[tuple] = []
    attn, manager = _make_manager()
    generation_fmha = _PairingFakePhasedFmha(attn, {FmhaPhase.GENERATION}, "generation", events)
    fallback_fmha = _whole_batch_fake(attn, events)
    manager.fmha_libs = [generation_fmha, fallback_fmha]

    selected = _select_mixed(manager, attn)

    assert isinstance(selected, CombinedFmha)
    assert selected._get_context_impl() is fallback_fmha
    assert selected._get_generation_impl() is generation_fmha
    assert events == [
        ("support", "generation", None),
        ("support", "generation", FmhaPhase.CONTEXT),
        ("support", "generation", FmhaPhase.GENERATION),
        ("support", "fallback", None),
        ("support", "fallback", FmhaPhase.CONTEXT),
    ]


@pytest.mark.parametrize("pairs, phased", [(False, True), (True, False)])
def test_select_non_mla_fmha_keeps_whole_batch_library_without_both_opt_ins(
    pairs: bool, phased: bool
) -> None:
    """Without the generation library's opt-in, or with a whole-batch library that is not
    phased (it cannot serve the context phase alone), the whole-batch library serves the
    mixed batch as before."""
    events: list[tuple] = []
    attn, manager = _make_manager()
    generation_cls = _PairingFakePhasedFmha if pairs else FakePhasedFmha
    generation_fmha = generation_cls(attn, {FmhaPhase.GENERATION}, "generation", events)
    fallback_fmha = (
        _whole_batch_fake(attn, events) if phased else FakeFmha(attn, "fallback", events)
    )
    manager.fmha_libs = [generation_fmha, fallback_fmha]

    assert _select_mixed(manager, attn) is fallback_fmha


def test_select_non_mla_fmha_pairing_requires_context_phase_support() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    generation_fmha = _PairingFakePhasedFmha(attn, {FmhaPhase.GENERATION}, "generation", events)
    # Whole batch supported, context phase alone refused.
    fallback_fmha = _whole_batch_fake(attn, events, supported_phases={None})
    manager.fmha_libs = [generation_fmha, fallback_fmha]

    assert _select_mixed(manager, attn) is fallback_fmha


@pytest.mark.parametrize("with_xqa", [True, False], ids=["xqa", "fa4-only"])
def test_select_non_mla_fmha_follows_the_fa4_mixed_kv_threshold(
    with_xqa: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm._torch.attention.backends.fmha.flash_attn4_generation import (
        MIXED_MIN_KV_ENV,
        FlashAttn4GenerationFmha,
    )

    class Fa4(_PairingFakePhasedFmha):
        serves_mixed_generation_rows = FlashAttn4GenerationFmha.serves_mixed_generation_rows

    monkeypatch.delenv(MIXED_MIN_KV_ENV, raising=False)
    events: list[tuple] = []
    attn, manager = _make_manager()
    fa4 = Fa4(attn, {FmhaPhase.GENERATION}, "fa4", events)
    fmha_v2 = FakePhasedFmha(attn, {FmhaPhase.CONTEXT}, "fmha_v2", events)
    xqa = FakePhasedFmha(attn, {FmhaPhase.GENERATION}, "xqa", events)
    manager.fmha_libs = [fa4, fmha_v2, *([xqa] if with_xqa else [])]

    selected = []
    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        for mean_kv in (2047, 2048, 2047):
            metadata = _make_metadata(num_contexts=1, num_generations=2, num_ctx_tokens=1)
            metadata.host_total_kv_lens = torch.tensor([1, 2 * mean_kv])
            selected.append(
                manager.select(
                    attn,
                    torch.empty((9, 4)),
                    None,
                    None,
                    metadata,
                    AttentionForwardArgs(attention_input_type=AttentionInputType.mixed),
                )
            )

    assert all(isinstance(fmha, CombinedFmha) for fmha in selected)
    combined = cast(list[CombinedFmha], selected)
    assert all(fmha._get_context_impl() is fmha_v2 for fmha in combined)
    short_kv = xqa if with_xqa else fa4
    assert [fmha._get_generation_impl() for fmha in combined] == [short_kv, fa4, short_kv]
    assert selected[2] is selected[0]


def test_select_non_mla_fmha_pairing_leaves_pure_batches_alone() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    generation_fmha = _PairingFakePhasedFmha(attn, {FmhaPhase.GENERATION}, "generation", events)
    fallback_fmha = _whole_batch_fake(attn, events)
    manager.fmha_libs = [generation_fmha, fallback_fmha]

    assert _select_mixed(manager, attn, num_contexts=0, num_generations=2) is generation_fmha
    assert _select_mixed(manager, attn, num_contexts=2, num_generations=0) is fallback_fmha


def test_only_flash_attn4_opts_in_to_whole_batch_pairing() -> None:
    """Pairing is opt-in: with FA4 disabled no enabled library changes its mixed-batch selection."""
    from tensorrt_llm._torch.attention.backends.fmha.registry import FMHA_LIBS

    assert {
        name
        for name, cls in FMHA_LIBS.items()
        if getattr(cls, "pairs_with_whole_batch_context", False)
    } == {"flash_attn4_generation"}


def test_fmha_cache_separates_non_uniform_generation_rows() -> None:
    """Two rows of 3 + 3 and of 1 + 5 tokens (a row without drafts next to a 1 + K row) have the
    same batch size and average Q length; with a library that serves only uniform rows, one selected
    for the first is not reused from the cache for the second."""
    events: list[tuple] = []
    attn, manager = _make_manager()
    uniform_only = FakeFmha(
        attn,
        "uniform-only",
        events,
        request_support_predicate=lambda q, metadata: generation_rows_uniform(q, metadata),
    )
    fallback = FakeFmha(attn, "fallback", events)
    manager.fmha_libs = [uniform_only, fallback]
    manager._keys_rows_uniform = True
    q = torch.empty((6, 4))
    forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    metadata_by_rows = {}
    for uniform, gen_lens in ((True, [3, 3]), (False, [1, 5])):
        metadata = _make_metadata(num_contexts=0, num_generations=2, use_spec_decoding=True)
        metadata.seq_lens = torch.tensor(gen_lens, dtype=torch.int32)
        metadata.max_total_draft_tokens = 4
        metadata_by_rows[uniform] = metadata
    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        for _ in range(2):
            selected = {
                uniform: manager.select(
                    attn, q, None, None, metadata_by_rows[uniform], forward_args
                )
                for uniform in (True, False)
            }
            assert selected == {True: uniform_only, False: fallback}

    assert len(manager._cache) == 2


@pytest.mark.parametrize(("lower_q_length", "upper_q_length"), [(3, 4), (7, 8)])
@pytest.mark.parametrize("upper_first", [False, True])
def test_fmha_cache_separates_generation_q_boundaries(
    lower_q_length: int,
    upper_q_length: int,
    upper_first: bool,
) -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    attn.is_mla_enable = True
    upper_boundary_fmha = FakeFmha(
        attn,
        "upper-boundary",
        events,
        request_support_predicate=lambda q, metadata: q.shape[0] // metadata.num_generations
        == upper_q_length,
    )
    fallback = FakeFmha(attn, "fallback", events)
    manager.fmha_libs = [upper_boundary_fmha, fallback]
    batch_size = 128
    metadata = _make_metadata(num_contexts=0, num_generations=batch_size)
    forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    request_order = (
        (upper_q_length, lower_q_length) if upper_first else (lower_q_length, upper_q_length)
    )

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        selected_by_q_length = {
            q_length: manager.select(
                attn, torch.empty((batch_size * q_length, 4)), None, None, metadata, forward_args
            )
            for q_length in request_order
        }
        for q_length in request_order:
            assert (
                manager.select(
                    attn,
                    torch.empty((batch_size * q_length, 4)),
                    None,
                    None,
                    metadata,
                    forward_args,
                )
                is selected_by_q_length[q_length]
            )

    assert selected_by_q_length == {
        lower_q_length: fallback,
        upper_q_length: upper_boundary_fmha,
    }
    assert len(manager._cache) == 2
    assert events.count(("support", "upper-boundary", None)) == 2
    assert events.count(("support", "fallback", None)) == 1


@pytest.mark.parametrize(
    ("lower_batch_size", "upper_batch_size", "q_length"),
    [(31, 32, 4), (63, 64, 1)],
)
@pytest.mark.parametrize("upper_first", [False, True])
def test_fmha_cache_separates_generation_batch_boundaries(
    lower_batch_size: int,
    upper_batch_size: int,
    q_length: int,
    upper_first: bool,
) -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    attn.is_mla_enable = True
    upper_boundary_fmha = FakeFmha(
        attn,
        "upper-boundary",
        events,
        request_support_predicate=lambda _q, metadata: metadata.num_generations == upper_batch_size,
    )
    fallback = FakeFmha(attn, "fallback", events)
    manager.fmha_libs = [upper_boundary_fmha, fallback]
    forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    request_order = (
        (upper_batch_size, lower_batch_size)
        if upper_first
        else (lower_batch_size, upper_batch_size)
    )

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        selected_by_batch_size = {
            batch_size: manager.select(
                attn,
                torch.empty((batch_size * q_length, 4)),
                None,
                None,
                _make_metadata(num_contexts=0, num_generations=batch_size),
                forward_args,
            )
            for batch_size in request_order
        }
        for batch_size in request_order:
            assert (
                manager.select(
                    attn,
                    torch.empty((batch_size * q_length, 4)),
                    None,
                    None,
                    _make_metadata(num_contexts=0, num_generations=batch_size),
                    forward_args,
                )
                is selected_by_batch_size[batch_size]
            )

    assert selected_by_batch_size == {
        lower_batch_size: fallback,
        upper_batch_size: upper_boundary_fmha,
    }
    assert len(manager._cache) == 2
    assert events.count(("support", "upper-boundary", None)) == 2
    assert events.count(("support", "fallback", None)) == 1


def test_fmha_cache_reuses_grid_cell() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    boundary_fmha = FakeFmha(
        attn,
        "boundary",
        events,
        request_support_predicate=lambda q, metadata: (
            metadata.num_generations == 64 and q.shape[0] // metadata.num_generations == 8
        ),
    )
    fallback = FakeFmha(attn, "fallback", events)
    manager.fmha_libs = [boundary_fmha, fallback]
    forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        for batch_size, q_length in ((57, 5), (63, 7)):
            assert (
                manager.select(
                    attn,
                    torch.empty((batch_size * q_length, 4)),
                    None,
                    None,
                    _make_metadata(num_contexts=0, num_generations=batch_size),
                    forward_args,
                )
                is fallback
            )
        assert (
            manager.select(
                attn,
                torch.empty((64 * 8, 4)),
                None,
                None,
                _make_metadata(num_contexts=0, num_generations=64),
                forward_args,
            )
            is boundary_fmha
        )

    assert len(manager._cache) == 2
    assert events == [
        ("support", "boundary", None),
        ("support", "fallback", None),
        ("support", "boundary", None),
    ]


def test_context_fmha_cache_uses_batch_grid_only() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    fmha = FakeFmha(attn, "fmha", events)
    manager.fmha_libs = [fmha]
    forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        first = manager.select(
            attn,
            torch.empty((57 * 3, 4)),
            None,
            None,
            _make_metadata(num_contexts=57, num_generations=0, num_ctx_tokens=57 * 3),
            forward_args,
        )
        second = manager.select(
            attn,
            torch.empty((63 * 17, 4)),
            None,
            None,
            _make_metadata(num_contexts=63, num_generations=0, num_ctx_tokens=63 * 17),
            forward_args,
        )
        same_batch_different_q_length = manager.select(
            attn,
            torch.empty((63 * 3, 4)),
            None,
            None,
            _make_metadata(num_contexts=63, num_generations=0, num_ctx_tokens=63 * 3),
            forward_args,
        )

    assert first is fmha
    assert second is fmha
    assert same_batch_different_q_length is fmha
    assert len(manager._cache) == 1
    assert events == [("support", "fmha", None)]


@pytest.mark.parametrize("generation_first", [False, True])
def test_fmha_cache_separates_compacted_mla_phases(generation_first: bool) -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    attn.is_mla_enable = True
    context_fmha = FakePhasedFmha(attn, {FmhaPhase.CONTEXT}, "context", events)
    generation_fmha = FakePhasedFmha(attn, {FmhaPhase.GENERATION}, "generation", events)
    manager.fmha_libs = [context_fmha, generation_fmha]
    metadata = _make_metadata(num_contexts=3, num_generations=2, num_ctx_tokens=6)
    requests = {
        FmhaPhase.CONTEXT: (
            torch.empty((6, 4)),
            AttentionForwardArgs(attention_input_type=AttentionInputType.context_only),
        ),
        FmhaPhase.GENERATION: (
            torch.empty((2, 4)),
            AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only),
        ),
    }
    request_order = (
        (FmhaPhase.GENERATION, FmhaPhase.CONTEXT)
        if generation_first
        else (FmhaPhase.CONTEXT, FmhaPhase.GENERATION)
    )

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        selected_by_phase = {
            phase: manager.select(
                attn,
                requests[phase][0],
                None,
                None,
                metadata,
                requests[phase][1],
            )
            for phase in request_order
        }
        for phase in request_order:
            assert (
                manager.select(
                    attn,
                    requests[phase][0],
                    None,
                    None,
                    metadata,
                    requests[phase][1],
                )
                is selected_by_phase[phase]
            )

    assert selected_by_phase == {
        FmhaPhase.CONTEXT: context_fmha,
        FmhaPhase.GENERATION: generation_fmha,
    }
    assert len(manager._cache) == 2
    assert events.count(("support", "context", FmhaPhase.CONTEXT)) == 1
    assert events.count(("support", "context", FmhaPhase.GENERATION)) == 1
    assert events.count(("support", "generation", FmhaPhase.GENERATION)) == 1


def test_fmha_cache_tracks_attention_mask_data() -> None:
    for mask_data_first in (True, False):
        events: list[tuple] = []
        attn, manager = _make_manager()
        implicit_mask_only = FakeFmha(
            attn,
            "implicit-mask-only",
            events,
            support_predicate=lambda forward_args: forward_args.attention_mask_data is None,
        )
        fallback = FakeFmha(attn, "fallback", events)
        manager.fmha_libs = [implicit_mask_only, fallback]
        metadata = _make_metadata(num_contexts=0, num_generations=1)
        q = torch.empty((1, 4))
        implicit_mask_args = AttentionForwardArgs(
            attention_input_type=AttentionInputType.generation_only,
            attention_mask=PredefinedAttentionMask.CAUSAL,
        )
        mask_data_args = AttentionForwardArgs(
            attention_input_type=AttentionInputType.generation_only,
            attention_mask=PredefinedAttentionMask.CAUSAL,
            attention_mask_data=torch.empty((1, 1)),
        )
        request_order = (
            (mask_data_args, implicit_mask_args)
            if mask_data_first
            else (implicit_mask_args, mask_data_args)
        )

        with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
            selected = [
                manager.select(attn, q, None, None, metadata, forward_args)
                for forward_args in request_order
            ]

        expected = (
            [fallback, implicit_mask_only] if mask_data_first else [implicit_mask_only, fallback]
        )
        assert selected == expected
        assert (
            manager.select(attn, q, None, None, metadata, implicit_mask_args) is implicit_mask_only
        )
        assert manager.select(attn, q, None, None, metadata, mask_data_args) is fallback
        assert len(manager._cache) == 2


def test_block_sparse_requests_only_reach_libraries_that_declare_support() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    dense_fmha = FakeFmha(attn, "dense", events)
    block_sparse_fmha = FakeFmha(attn, "block-sparse", events)
    block_sparse_fmha.supports_block_sparse_inputs = True
    manager.fmha_libs = [dense_fmha, block_sparse_fmha]
    metadata = _make_metadata(num_contexts=1, num_generations=0, num_ctx_tokens=1)
    forward_args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.context_only,
        sparse_runtime_params=SparseRuntimeParams(
            block_sparse_inputs=BlockSparseForwardInputs(
                q_block_size=64,
                kv_block_size=64,
                exact_block_bits=torch.zeros((1, 1, 1, 1), dtype=torch.int32),
            )
        ),
    )

    selected = manager.select(attn, torch.empty((1, 4)), None, None, metadata, forward_args)

    assert selected is block_sparse_fmha
    assert [event[1] for event in events if event[0] == "support"] == ["block-sparse"]


@pytest.mark.parametrize("thresholds", [(0.0, 8.0, 4.0, 0.0), (8.0, 0.0, 0.0, 4.0)])
def test_skip_softmax_phase_selects_its_cached_library(thresholds) -> None:
    attn, manager = _make_manager()
    events = []
    dense = FakeFmha(
        attn,
        "dense-sage",
        events,
        support_predicate=lambda fwd: fwd.sparse_runtime_params.threshold_scale_factor_prefill == 0,
    )
    fallback = FakeFmha(attn, "fallback", events)
    manager.fmha_libs = [dense, fallback]
    q = torch.empty((1, 4))
    metadata = _make_metadata(num_contexts=1, num_generations=0, num_ctx_tokens=1)
    for threshold in thresholds:
        fwd = AttentionForwardArgs(
            attention_input_type=AttentionInputType.context_only,
            sparse_runtime_params=SparseRuntimeParams(threshold_scale_factor_prefill=threshold),
        )
        assert manager.select(attn, q, None, None, metadata, fwd) is (
            fallback if threshold else dense
        )
    assert len(manager._cache) == 2


@pytest.mark.parametrize("block_sparse_first", [False, True])
def test_fmha_cache_separates_block_sparse_mode(block_sparse_first: bool) -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    block_sparse_fmha = FakeFmha(
        attn,
        "block-sparse",
        events,
        support_predicate=lambda forward_args: (
            forward_args.sparse_runtime_params.block_sparse_inputs is not None
        ),
    )
    block_sparse_fmha.supports_block_sparse_inputs = True
    dense_fmha = FakeFmha(
        attn,
        "dense",
        events,
        support_predicate=lambda forward_args: (
            forward_args.sparse_runtime_params.block_sparse_inputs is None
        ),
    )
    manager.fmha_libs = [block_sparse_fmha, dense_fmha]
    metadata = _make_metadata(num_contexts=1, num_generations=0, num_ctx_tokens=1)
    q = torch.empty((1, 4))
    by_mode = {
        False: AttentionForwardArgs(attention_input_type=AttentionInputType.context_only),
        True: AttentionForwardArgs(
            attention_input_type=AttentionInputType.context_only,
            sparse_runtime_params=SparseRuntimeParams(
                block_sparse_inputs=BlockSparseForwardInputs(
                    q_block_size=64,
                    kv_block_size=64,
                    exact_block_bits=torch.zeros((1, 1), dtype=torch.uint32),
                ),
            ),
        ),
    }
    order = (True, False) if block_sparse_first else (False, True)

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        selected = {
            mode: manager.select(attn, q, None, None, metadata, by_mode[mode]) for mode in order
        }

    assert selected == {False: dense_fmha, True: block_sparse_fmha}
    assert len(manager._cache) == 2


@pytest.mark.parametrize("smooth_v_first", [False, True])
def test_fmha_cache_separates_sage_v_smoothing(smooth_v_first: bool) -> None:
    """A cached dense selection is not reused for a call that smooths V, and vice versa."""
    events: list[tuple] = []
    attn, manager = _make_manager()
    dense_fmha = FakeFmha(attn, "dense", events)
    smooth_v_fmha = FakeFmha(attn, "smooth-v", events)
    smooth_v_fmha.supports_sage_smooth_v = True
    manager.fmha_libs = [dense_fmha, smooth_v_fmha]
    metadata = _make_metadata(num_contexts=1, num_generations=0, num_ctx_tokens=1)
    q = torch.empty((1, 4))
    by_mode = {
        smooth_v: AttentionForwardArgs(
            attention_input_type=AttentionInputType.context_only, sage_attn_smooth_v=smooth_v
        )
        for smooth_v in (False, True)
    }
    order = (True, False) if smooth_v_first else (False, True)

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        selected = {
            mode: manager.select(attn, q, None, None, metadata, by_mode[mode]) for mode in order
        }

    assert selected == {False: dense_fmha, True: smooth_v_fmha}
    assert len(manager._cache) == 2


@pytest.mark.parametrize("deferred_first", [False, True])
def test_deferred_prologue_requests_only_reach_libraries_that_declare_support(
    deferred_first: bool,
) -> None:
    """A query that is the raw projection of a deferred prologue must never reach a library that would attend it."""
    events: list[tuple] = []
    attn, manager = _make_manager()
    regular_fmha = FakeFmha(attn, "regular", events)
    deferred_fmha = FakeFmha(attn, "deferred", events)
    deferred_fmha.supports_deferred_prologue = True
    manager.fmha_libs = [regular_fmha, deferred_fmha]
    metadata = _make_metadata(num_contexts=0, num_generations=2)
    q = torch.empty((2, 4))
    by_mode = {
        False: AttentionForwardArgs(kv_append=SimpleNamespace(fold=None)),
        True: AttentionForwardArgs(kv_append=SimpleNamespace(fold=object())),
    }
    order = (True, False) if deferred_first else (False, True)

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        selected = {
            mode: manager.select(attn, q, None, None, metadata, by_mode[mode]) for mode in order
        }

    assert selected == {False: regular_fmha, True: deferred_fmha}
    assert len(manager._cache) == 2


@pytest.mark.parametrize("speculative_first", [False, True])
def test_fmha_cache_separates_speculative_decoding(speculative_first: bool) -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    regular_only = FakeFmha(
        attn,
        "regular-only",
        events,
        request_support_predicate=lambda _q, metadata: not metadata.use_spec_decoding,
    )
    fallback = FakeFmha(attn, "fallback", events)
    manager.fmha_libs = [regular_only, fallback]
    q = torch.empty((4, 4))
    forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    metadata_by_mode = {
        False: _make_metadata(
            num_contexts=0,
            num_generations=1,
            use_spec_decoding=False,
        ),
        True: _make_metadata(
            num_contexts=0,
            num_generations=1,
            use_spec_decoding=True,
        ),
    }
    request_order = (True, False) if speculative_first else (False, True)

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        selected_by_mode = {
            use_spec_decoding: manager.select(
                attn,
                q,
                None,
                None,
                metadata_by_mode[use_spec_decoding],
                forward_args,
            )
            for use_spec_decoding in request_order
        }
        for use_spec_decoding in request_order:
            assert (
                manager.select(
                    attn,
                    q,
                    None,
                    None,
                    metadata_by_mode[use_spec_decoding],
                    forward_args,
                )
                is selected_by_mode[use_spec_decoding]
            )

    assert selected_by_mode == {False: regular_only, True: fallback}
    assert len(manager._cache) == 2
    assert events.count(("support", "regular-only", None)) == 2
    assert events.count(("support", "fallback", None)) == 1


def test_fmha_cache_tracks_lora_output_representation() -> None:
    for lora_first in (True, False):
        events: list[tuple] = []
        attn, manager = _make_manager()
        unpacked_only = FakeFmha(
            attn,
            "unpacked-only",
            events,
            support_predicate=lambda forward_args: forward_args.output is not None
            and forward_args.output.dtype == torch.bfloat16,
        )
        fallback = FakeFmha(attn, "fallback", events)
        manager.fmha_libs = [unpacked_only, fallback]
        metadata = _make_metadata(num_contexts=0, num_generations=4)
        q = torch.empty((4, 4), dtype=torch.bfloat16)
        lora_args = AttentionForwardArgs(
            output=torch.empty((4, 4), dtype=torch.bfloat16),
            attention_input_type=AttentionInputType.generation_only,
        )
        base_args = AttentionForwardArgs(
            output=torch.empty((4, 2), dtype=torch.uint8),
            output_sf=torch.empty(4, dtype=torch.uint8),
            attention_input_type=AttentionInputType.generation_only,
        )
        request_order = (lora_args, base_args) if lora_first else (base_args, lora_args)

        with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
            selected = [
                manager.select(attn, q, None, None, metadata, forward_args)
                for forward_args in request_order
            ]
            assert manager.select(attn, q, None, None, metadata, lora_args) is unpacked_only
            assert manager.select(attn, q, None, None, metadata, base_args) is fallback

        expected = [unpacked_only, fallback] if lora_first else [fallback, unpacked_only]
        assert selected == expected
        assert len(manager._cache) == 2


def test_fmha_cache_sanity_check_logs_mismatched_inputs() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager(sanity_check_enabled=True)
    preferred = FakeFmha(
        attn,
        "preferred",
        events,
        request_support_predicate=lambda q, metadata: q.shape[1] == 4,
    )
    fallback = FakeFmha(attn, "fallback", events)
    manager.fmha_libs = [preferred, fallback]
    cached_metadata = _make_metadata(num_contexts=0, num_generations=1)
    cached_metadata.beam_width = 1
    uncached_metadata = _make_metadata(num_contexts=0, num_generations=1)
    uncached_metadata.beam_width = 2
    cached_args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.generation_only,
        relative_attention_max_distance=0,
    )
    uncached_args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.generation_only,
        relative_attention_max_distance=7,
    )

    with (
        patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True),
        patch.object(fmha_manager.logger, "error") as log_error,
    ):
        assert (
            manager.select(
                attn,
                torch.empty((1, 4)),
                torch.empty((1, 2)),
                None,
                cached_metadata,
                cached_args,
            )
            is preferred
        )
        with pytest.raises(RuntimeError, match="FMHA cache sanity check failed"):
            manager.select(
                attn,
                torch.empty((1, 8)),
                torch.empty((1, 3)),
                torch.empty((1, 3)),
                uncached_metadata,
                uncached_args,
            )

    log_error.assert_called_once()
    message = log_error.call_args.args[0]
    assert "cached=FakeFmha, uncached=FakeFmha" in message
    assert "q: cached=shape=(1, 4), uncached=shape=(1, 8)" in message
    assert "k: cached=shape=(1, 2), uncached=shape=(1, 3)" in message
    assert "v: cached=None, uncached=shape=(1, 3)" in message
    assert "metadata.beam_width: cached=1, uncached=2" in message
    assert "forward_args.relative_attention_max_distance: cached=0, uncached=7" in message


def test_fmha_cache_sanity_check_accepts_equivalent_combined_fmha() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager(sanity_check_enabled=True)
    context_fmha = FakePhasedFmha(attn, {FmhaPhase.CONTEXT}, "context", events)
    generation_fmha = FakePhasedFmha(attn, {FmhaPhase.GENERATION}, "generation", events)
    manager.fmha_libs = [context_fmha, generation_fmha]
    metadata = _make_metadata(num_contexts=1, num_generations=1, num_ctx_tokens=1)
    forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.mixed)
    q = torch.empty((2, 4))

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        first = manager.select(attn, q, None, None, metadata, forward_args)
        second = manager.select(attn, q, None, None, metadata, forward_args)

    assert isinstance(first, CombinedFmha)
    assert second is first
    assert events == [
        ("support", "context", None),
        ("support", "context", FmhaPhase.CONTEXT),
        ("support", "context", FmhaPhase.GENERATION),
        ("support", "generation", None),
        ("support", "generation", FmhaPhase.GENERATION),
        ("support", "context", None),
        ("support", "context", FmhaPhase.CONTEXT),
        ("support", "context", FmhaPhase.GENERATION),
        ("support", "generation", None),
        ("support", "generation", FmhaPhase.GENERATION),
    ]


def test_fmha_cache_keeps_combined_selections_immutable() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    context_small = FakePhasedFmha(
        attn,
        {FmhaPhase.CONTEXT},
        "context-small",
        events,
        support_predicate=lambda metadata, phase: metadata.num_contexts == 1,
    )
    context_large = FakePhasedFmha(
        attn,
        {FmhaPhase.CONTEXT},
        "context-large",
        events,
        support_predicate=lambda metadata, phase: metadata.num_contexts > 1,
    )
    generation_small = FakePhasedFmha(
        attn,
        {FmhaPhase.GENERATION},
        "generation-small",
        events,
        support_predicate=lambda metadata, phase: metadata.num_generations == 1,
    )
    generation_large = FakePhasedFmha(
        attn,
        {FmhaPhase.GENERATION},
        "generation-large",
        events,
        support_predicate=lambda metadata, phase: metadata.num_generations > 1,
    )
    manager.fmha_libs = [
        context_small,
        context_large,
        generation_small,
        generation_large,
    ]
    forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.mixed)
    small_metadata = _make_metadata(num_contexts=1, num_generations=1, num_ctx_tokens=2)
    large_metadata = _make_metadata(num_contexts=26, num_generations=26, num_ctx_tokens=52)

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        small = manager.select(attn, torch.empty((3, 4)), None, None, small_metadata, forward_args)
        large = manager.select(attn, torch.empty((78, 4)), None, None, large_metadata, forward_args)
        num_events_after_misses = len(events)
        small_again = manager.select(
            attn, torch.empty((3, 4)), None, None, small_metadata, forward_args
        )

    assert isinstance(small, CombinedFmha)
    assert isinstance(large, CombinedFmha)
    assert small is small_again
    assert small is not large
    assert small._get_context_impl() is context_small
    assert small._get_generation_impl() is generation_small
    assert large._get_context_impl() is context_large
    assert large._get_generation_impl() is generation_large
    assert len(events) == num_events_after_misses


@pytest.mark.parametrize("variable_window_first", [False, True])
def test_fmha_cache_separates_variable_window_selections(variable_window_first: bool) -> None:
    class _VariableWindowFmha(FakeFmha):
        supports_variable_window = True

    events: list[tuple] = []
    attn, manager = _make_manager()
    variable_window_fmha = _VariableWindowFmha(
        attn,
        "variable-window",
        events,
        support_predicate=lambda args: args.variable_window_token_starts is not None,
    )
    regular_fmha = FakeFmha(
        attn,
        "regular",
        events,
        support_predicate=lambda args: args.variable_window_token_starts is None,
    )
    manager.fmha_libs = [variable_window_fmha, regular_fmha]
    metadata = _make_metadata(num_contexts=1, num_generations=0, num_ctx_tokens=1)
    regular_args = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)
    bounds = torch.zeros(1, dtype=torch.int32)
    variable_window_args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.context_only,
        variable_window_token_starts=bounds,
        variable_window_token_ends=bounds,
    )
    requests = (
        (variable_window_args, variable_window_fmha),
        (regular_args, regular_fmha),
    )
    if not variable_window_first:
        requests = tuple(reversed(requests))

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        for forward_args, expected_fmha in requests:
            selected = manager.select(attn, torch.empty((1, 4)), None, None, metadata, forward_args)
            assert selected is expected_fmha

    assert len(manager._cache) == 2
    assert {key.has_variable_window for key in manager._cache} == {False, True}


def test_fmha_cache_is_bypassed_while_autotuning() -> None:
    cases = (
        (False, AttentionInputType.mixed, 1, 1, 1, 2),
        (True, AttentionInputType.context_only, 1, 0, 1, 1),
        (True, AttentionInputType.generation_only, 0, 1, 0, 1),
    )
    for (
        is_mla_enable,
        attention_input_type,
        num_contexts,
        num_generations,
        num_ctx_tokens,
        num_q_tokens,
    ) in cases:
        events: list[tuple] = []
        attn, manager = _make_manager()
        attn.is_mla_enable = is_mla_enable
        fmha = FakeFmha(attn, "fmha", events)
        manager.fmha_libs = [fmha]
        metadata = _make_metadata(
            num_contexts=num_contexts,
            num_generations=num_generations,
            num_ctx_tokens=num_ctx_tokens,
        )
        forward_args = AttentionForwardArgs(attention_input_type=attention_input_type)
        q = torch.empty((num_q_tokens, 4))

        with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=False):
            assert manager.select(attn, q, None, None, metadata, forward_args) is fmha
            assert manager.select(attn, q, None, None, metadata, forward_args) is fmha
        assert not manager._cache
        with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
            assert manager.select(attn, q, None, None, metadata, forward_args) is fmha
            assert manager.select(attn, q, None, None, metadata, forward_args) is fmha
        with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=False):
            assert manager.select(attn, q, None, None, metadata, forward_args) is fmha
        with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
            assert manager.select(attn, q, None, None, metadata, forward_args) is fmha

        assert events == [
            ("support", "fmha", None),
            ("support", "fmha", None),
            ("support", "fmha", None),
            ("support", "fmha", None),
        ]


def test_fmha_cache_does_not_cache_failed_selection() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    unsupported = FakePhasedFmha(attn, set(), "unsupported", events)
    manager.fmha_libs = [unsupported]
    metadata = _make_metadata(num_contexts=1, num_generations=0, num_ctx_tokens=1)
    forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)
    q = torch.empty((1, 4))

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        assert manager.select(attn, q, None, None, metadata, forward_args) is None
        assert manager.select(attn, q, None, None, metadata, forward_args) is None

    assert events == [
        ("support", "unsupported", None),
        ("support", "unsupported", FmhaPhase.CONTEXT),
        ("support", "unsupported", None),
        ("support", "unsupported", FmhaPhase.CONTEXT),
    ]


def test_update_quant_config_replaces_manager_with_fresh_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fmha_registry, "INITIALIZED_FMHA_LIBS", set())
    events: list[tuple] = []
    quant_states_during_construction: list[bool] = []

    class _OldFmha(FakeFmha):
        def __init__(self, attn: TrtllmAttention) -> None:
            super().__init__(attn, "old", events)

    class _NewFmha(FakeFmha):
        def __init__(self, attn: TrtllmAttention) -> None:
            quant_states_during_construction.append(attn.has_fp8_kv_cache)
            super().__init__(attn, "new", events)

    attn = TrtllmAttention.__new__(TrtllmAttention)
    attn._fmha_libs = None
    attn._use_fmha_libs_env = False
    attn.is_mla_enable = False
    attn.skip_correction_threshold = 0.0
    metadata = _make_metadata(num_contexts=0, num_generations=1)
    forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    q = torch.empty((1, 4))

    with (
        patch.object(fmha_manager, "get_enabled_fmha_lib_classes", return_value=[_OldFmha]),
        patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True),
    ):
        attn.update_quant_config(None)
        old_manager = attn._fmha_manager
        old = old_manager.select(attn, q, None, None, metadata, forward_args)

    assert fmha_registry.INITIALIZED_FMHA_LIBS == {_OldFmha}
    with patch.object(
        fmha_manager,
        "get_enabled_fmha_lib_classes",
        return_value=[_NewFmha],
    ):
        attn.update_quant_config(QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8))

    assert isinstance(old, _OldFmha)
    assert len(old_manager._cache) == 1
    assert attn._fmha_manager is not old_manager
    assert attn._fmha_manager._cache == {}
    assert isinstance(attn._fmha_manager.fmha_libs[0], _NewFmha)
    assert fmha_registry.INITIALIZED_FMHA_LIBS == {_OldFmha, _NewFmha}
    assert quant_states_during_construction == [True]
    assert events == [("support", "old", None)]


def _listed_fmha(name: str, available: bool, checked: list) -> type:
    """An FMHA library class that records its availability check."""

    def is_available(cls, attn) -> bool:
        checked.append((name, attn))
        return available

    return type(
        name,
        (FakeFmha,),
        {"is_available": classmethod(is_available), "__init__": lambda self, attn: None},
    )


@pytest.mark.parametrize("declared", [False, True], ids=["undeclared", "empty"])
def test_manager_without_prepended_libraries_builds_the_registry_list(declared: bool) -> None:
    checked: list = []
    registry = [_listed_fmha("First", True, checked), _listed_fmha("Second", True, checked)]
    attn = FakeAttention()
    if declared:
        attn.prepended_fmha_lib_classes = ()

    with patch.object(fmha_manager, "get_enabled_fmha_lib_classes", return_value=registry):
        manager = FmhaManager(attn)

    assert [type(lib) for lib in manager.fmha_libs] == registry
    assert TrtllmAttention.prepended_fmha_lib_classes == ()


@pytest.mark.parametrize(
    ("fmha_libs", "env", "use_env", "expected"),
    [
        pytest.param(None, "", True, ["model", "first", "second"], id="prepend-before-defaults"),
        pytest.param(
            None, "+second", True, ["model", "second", "first"], id="prepend-before-env-addition"
        ),
        pytest.param(
            ["model", "second"], "-model", True, ["model", "second"], id="env-removal-keeps-prepend"
        ),
        pytest.param(None, "first", True, ["model", "first"], id="exact-env-keeps-prepend"),
        pytest.param(["second", "model"], "", True, ["model", "second"], id="explicit-dedup"),
        pytest.param([], "", True, ["model"], id="empty-base"),
        pytest.param(None, "first", False, ["model", "first", "second"], id="env-disabled"),
    ],
)
def test_manager_resolves_prepended_library_priority(
    monkeypatch: pytest.MonkeyPatch,
    fmha_libs: list[str] | None,
    env: str,
    use_env: bool,
    expected: list[str],
) -> None:
    checked: list = []
    libraries = {name: _listed_fmha(name, True, checked) for name in ("model", "first", "second")}
    monkeypatch.setattr(fmha_registry, "FMHA_LIBS", libraries)
    monkeypatch.setattr(fmha_registry, "DEFAULT_FMHA_LIBS", ("first", "second"))
    monkeypatch.setattr(fmha_registry, "INITIALIZED_FMHA_LIBS", set())
    monkeypatch.setenv("TLLM_FMHA_LIBS", env)
    attn = FakeAttention()
    attn.prepended_fmha_lib_classes = (libraries["model"],)

    manager = FmhaManager(attn, fmha_libs=fmha_libs, use_fmha_libs_env=use_env)

    assert [type(lib) for lib in manager.fmha_libs] == [libraries[name] for name in expected]
    assert checked == [(name, attn) for name in expected]


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        pytest.param("-first", ["anonymous", "second"], id="signed-keeps-anonymous-prepend"),
        pytest.param("second", ["anonymous", "second"], id="exact-keeps-anonymous-prepend"),
    ],
)
def test_manager_env_override_with_anonymous_prepend(
    monkeypatch: pytest.MonkeyPatch, env: str, expected: list[str]
) -> None:
    checked: list = []
    first = _listed_fmha("first", True, checked)
    second = _listed_fmha("second", True, checked)
    anonymous = _listed_fmha("anonymous", True, checked)
    monkeypatch.setattr(fmha_registry, "FMHA_LIBS", {"first": first, "second": second})
    monkeypatch.setattr(fmha_registry, "DEFAULT_FMHA_LIBS", ("first", "second"))
    monkeypatch.setattr(fmha_registry, "INITIALIZED_FMHA_LIBS", set())
    monkeypatch.setenv("TLLM_FMHA_LIBS", env)
    attn = FakeAttention()
    attn.prepended_fmha_lib_classes = (anonymous,)

    manager = FmhaManager(attn)

    assert [type(lib).__name__ for lib in manager.fmha_libs] == expected
    assert checked == [(name, attn) for name in expected]


def test_manager_skips_an_unavailable_prepended_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fmha_registry, "INITIALIZED_FMHA_LIBS", set())
    checked: list = []
    first = _listed_fmha("First", True, checked)
    attn = FakeAttention()
    attn.prepended_fmha_lib_classes = (_listed_fmha("Prepended", False, checked),)

    manager = FmhaManager(attn, fmha_libs=[first], use_fmha_libs_env=False)

    assert [type(lib) for lib in manager.fmha_libs] == [first]
    assert [name for name, _ in checked] == ["Prepended", "First"]
    assert fmha_registry.INITIALIZED_FMHA_LIBS == {first}


class _PlanningFakePhasedFmha(FakePhasedFmha):
    """A library whose support follows its per-step plan (``metadata.planned``)."""

    def __init__(self, attn: FakeAttention) -> None:
        super().__init__(
            attn,
            {None, FmhaPhase.GENERATION},
            "planning",
            [],
            support_predicate=lambda metadata, phase: metadata.planned,
        )

    @classmethod
    def plan_step(cls, metadata) -> None:
        pass

    @classmethod
    def selection_cache_key(cls, metadata) -> bool:
        return metadata.planned


def test_fmha_cache_keys_on_plans_of_model_selected_libraries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An anonymous planner participates in shared preparation and the layer cache."""
    monkeypatch.setenv("TLLM_FMHA_LIBS", "+")
    monkeypatch.setattr(fmha_registry, "INITIALIZED_FMHA_LIBS", set())
    steady_metadata = cast(
        TrtllmAttentionMetadata,
        SimpleNamespace(
            kv_cache_manager=object(),
            enable_flash_mla=False,
            enable_helix=False,
            enable_context_mla_with_cached_kv=False,
            fp4_mla_state=None,
            _has_mixed_precision_staging=lambda: False,
            mixed_precision_high_block_table=None,
            kv_cache_params=SimpleNamespace(use_full_generation_page_table=False),
        ),
    )
    assert TrtllmAttentionMetadata._steady_decode_config_supported(steady_metadata)
    attn = FakeAttention()
    manager = FmhaManager(attn, fmha_libs=[_PlanningFakePhasedFmha], use_fmha_libs_env=False)
    assert fmha_registry.step_planning_fmha_lib_classes() == (_PlanningFakePhasedFmha,)
    assert not TrtllmAttentionMetadata._steady_decode_config_supported(steady_metadata)
    planning_fmha = manager.fmha_libs[0]

    def select(planned: bool):
        metadata = _make_metadata(num_contexts=0, num_generations=2)
        metadata.planned = planned
        return manager.select(
            attn,
            torch.empty((8, 4)),
            None,
            None,
            metadata,
            AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only),
        )

    assert select(True) is planning_fmha
    assert select(False) is None
    assert select(True) is planning_fmha


class _UniformRowsFakePhasedFmha(FakePhasedFmha):
    """A generation library that serves only uniform generation rows."""

    requires_uniform_generation_rows = True


def _reference_cache_key(
    manager: FmhaManager,
    q: torch.Tensor,
    metadata: SimpleNamespace,
    forward_args: AttentionForwardArgs,
) -> fmha_manager._FmhaCacheKey:
    """The selection key built field by field from the field definitions, independent of the
    manager's derived library tuples and lookup caches."""
    input_type = forward_args.attention_input_type
    if (
        forward_args.attention_mask == fmha_manager.CustomAttentionMask.CUSTOM
        or forward_args.attention_mask_data is not None
    ):
        mask_type = fmha_manager.AttentionMaskType.custom_mask
    else:
        mask_type = fmha_manager.AttentionMaskType(forward_args.mask_type)
    seq_len_q = 0
    rows_uniform = True
    if input_type != AttentionInputType.context_only and metadata.num_generations > 0:
        gen_tokens = q.shape[0]
        if input_type == AttentionInputType.mixed:
            gen_tokens -= metadata.num_ctx_tokens
        if any(getattr(f, "requires_uniform_generation_rows", False) for f in manager.fmha_libs):
            rows_uniform = generation_rows_uniform(q, metadata, gen_tokens)
        seq_len_q = fmha_manager._normalize_fmha_cache_grid_value(
            gen_tokens // metadata.num_generations, fmha_manager._FMHA_CACHE_SEQ_LEN_Q_GRID
        )
    both_phases = (
        input_type == AttentionInputType.mixed
        and metadata.num_contexts > 0
        and metadata.num_generations > 0
    )
    sparse = forward_args.sparse_runtime_params
    return fmha_manager._FmhaCacheKey(
        context_batch_size=fmha_manager._normalize_fmha_cache_grid_value(
            metadata.num_contexts, fmha_manager._FMHA_CACHE_BATCH_SIZE_GRID
        ),
        generation_batch_size=fmha_manager._normalize_fmha_cache_grid_value(
            metadata.num_generations, fmha_manager._FMHA_CACHE_BATCH_SIZE_GRID
        ),
        generation_seq_len_q=seq_len_q,
        generation_rows_uniform=rows_uniform,
        attention_mask_type=mask_type,
        has_variable_window=forward_args.variable_window_token_starts is not None,
        use_spec_decoding=metadata.use_spec_decoding,
        has_block_sparse_inputs=sparse.block_sparse_inputs is not None,
        has_skip_softmax_prefill=bool(sparse.threshold_scale_factor_prefill),
        has_skip_softmax_decode=bool(sparse.threshold_scale_factor_decode),
        sage_attn_smooth_v=forward_args.sage_attn_smooth_v,
        output_dtype=None if forward_args.output is None else forward_args.output.dtype,
        output_sf_dtype=None if forward_args.output_sf is None else forward_args.output_sf.dtype,
        deferred_prologue=(
            forward_args.kv_append is not None and forward_args.kv_append.fold is not None
        ),
        library_plans=tuple(
            type(f).selection_cache_key(metadata)
            for f in manager.fmha_libs
            if type(f).plans_steps()
        ),
        mixed_generation_rows=tuple(
            f.serves_mixed_generation_rows(metadata)
            for f in manager.fmha_libs
            if both_phases and isinstance(f, PhasedFmha) and f.pairs_with_whole_batch_context
        ),
    )


def _cache_key_forward_args(
    input_type: AttentionInputType, num_tokens: int
) -> list[AttentionForwardArgs]:
    """One default call and one call per selection input the key reads from the arguments."""
    sparse_inputs = BlockSparseForwardInputs(
        q_block_size=64,
        kv_block_size=64,
        exact_block_bits=torch.zeros((1, 1), dtype=torch.uint32),
    )
    variants: list[dict] = [
        {},
        {"attention_mask": PredefinedAttentionMask.FULL},
        {"attention_mask": fmha_manager.CustomAttentionMask.CUSTOM},
        {"attention_mask_data": torch.ones((1, 1), dtype=torch.bool)},
        {"variable_window_token_starts": torch.zeros(1, dtype=torch.int32)},
        {"sparse_runtime_params": SparseRuntimeParams(block_sparse_inputs=sparse_inputs)},
        {"sparse_runtime_params": SparseRuntimeParams(threshold_scale_factor_prefill=8.0)},
        {"sparse_runtime_params": SparseRuntimeParams(threshold_scale_factor_decode=4.0)},
        {"sage_attn_smooth_v": True},
        {"output": torch.empty((num_tokens, 4), dtype=torch.bfloat16)},
        {
            "output": torch.empty((num_tokens, 2), dtype=torch.uint8),
            "output_sf": torch.empty(num_tokens, dtype=torch.uint8),
        },
        {"kv_append": SimpleNamespace(fold=None)},
        {"kv_append": SimpleNamespace(fold=object())},
    ]
    return [AttentionForwardArgs(attention_input_type=input_type, **kw) for kw in variants]


@pytest.mark.parametrize("libraries", ["plain", "uniform_rows", "planning", "paired"])
def test_cache_key_matches_its_field_definitions(libraries: str) -> None:
    """The key built for selection equals one built field by field, across batch shapes at and
    around grid boundaries, every input type and every per-call input the key reads."""
    attn, manager = _make_manager()
    events: list[tuple] = []
    fallback = _whole_batch_fake(attn, events)
    extra = {
        "plain": [],
        "uniform_rows": [_UniformRowsFakePhasedFmha(attn, {FmhaPhase.GENERATION}, "u", events)],
        "planning": [_PlanningFakePhasedFmha(attn)],
        "paired": [_PairingFakePhasedFmha(attn, {FmhaPhase.GENERATION}, "p", events)],
    }[libraries]
    manager.fmha_libs = [*extra, fallback]

    keys = set()
    # (contexts, generations, context tokens, generation q_len)
    shapes = [
        (1, 0, 512, 0),
        (4, 0, 4096, 0),
        (0, 1, 0, 1),
        (0, 4, 0, 4),
        (0, 24, 0, 3),
        (0, 25, 0, 1),
        (2, 3, 700, 1),
        (1, 2, 7, 4),
        (2047, 2049, 4000, 2),
    ]
    for num_contexts, num_generations, num_ctx_tokens, q_len in shapes:
        for use_spec_decoding, planned in itertools.product((False, True), (False, True)):
            metadata = _make_metadata(
                num_contexts=num_contexts,
                num_generations=num_generations,
                num_ctx_tokens=num_ctx_tokens,
                use_spec_decoding=use_spec_decoding,
            )
            metadata.planned = planned
            metadata.max_total_draft_tokens = 3
            # One generation row shorter than the rest, so rows are uniform only for q_len 1.
            metadata.seq_lens = torch.tensor(
                [5] * num_contexts + [1] + [q_len] * (num_generations - 1), dtype=torch.int32
            )
            for input_type in AttentionInputType:
                num_tokens = {
                    AttentionInputType.context_only: num_ctx_tokens,
                    AttentionInputType.generation_only: num_generations * q_len,
                    AttentionInputType.mixed: num_ctx_tokens + num_generations * q_len,
                }[input_type]
                q = torch.empty((num_tokens, 4))
                for forward_args in _cache_key_forward_args(input_type, num_tokens):
                    key = manager._make_cache_key(q, metadata, forward_args)
                    assert key == _reference_cache_key(manager, q, metadata, forward_args)
                    assert type(key) is fmha_manager._FmhaCacheKey
                    assert type(key.attention_mask_type) is fmha_manager.AttentionMaskType
                    keys.add(key)
    # The product reaches distinct keys rather than one repeated default.
    assert len(keys) > 100


def test_cache_key_grid_lookups_match_the_grid() -> None:
    for value in range(-1, 2 * fmha_manager._FMHA_CACHE_BATCH_SIZE_GRID[-1]):
        assert fmha_manager._batch_size_bucket(value) == (
            fmha_manager._normalize_fmha_cache_grid_value(
                value, fmha_manager._FMHA_CACHE_BATCH_SIZE_GRID
            )
        )
    for value in range(-1, 2 * fmha_manager._FMHA_CACHE_SEQ_LEN_Q_GRID[-1]):
        assert fmha_manager._seq_len_q_bucket(value) == (
            fmha_manager._normalize_fmha_cache_grid_value(
                value, fmha_manager._FMHA_CACHE_SEQ_LEN_Q_GRID
            )
        )
    for mask_type in fmha_manager.AttentionMaskType:
        for value in (mask_type, int(mask_type)):
            resolved = fmha_manager._attention_mask_type(value)
            assert resolved is mask_type


def test_assigning_fmha_libs_rederives_selection_inputs() -> None:
    """Reassigning the library list (as CSA2's update_quant_config does) recomputes the planning
    libraries, the uniform-rows check and the paired libraries, and starts a new cache."""
    events: list[tuple] = []
    attn, manager = _make_manager()
    planning = _PlanningFakePhasedFmha(attn)
    uniform = _UniformRowsFakePhasedFmha(attn, {FmhaPhase.GENERATION}, "uniform", events)
    paired = _PairingFakePhasedFmha(attn, {FmhaPhase.GENERATION}, "paired", events)
    fallback = _whole_batch_fake(attn, events)

    manager.fmha_libs = [planning, paired, uniform, fallback]
    assert manager._planning_libs == (_PlanningFakePhasedFmha,)
    assert manager._keys_rows_uniform
    assert manager._paired_generation_libs == (paired,)

    with patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=True):
        metadata = _make_metadata(num_contexts=1, num_generations=2, num_ctx_tokens=1)
        metadata.planned = False
        forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.mixed)
        q = torch.empty((9, 4))
        first = manager.select(attn, q, None, None, metadata, forward_args)
        key = manager._make_cache_key(q, metadata, forward_args)
        assert key.library_plans == (False,)
        assert key.mixed_generation_rows == (True,)
        assert manager._cache

        manager.fmha_libs = [fallback]
        assert manager._planning_libs == ()
        assert not manager._keys_rows_uniform
        assert manager._paired_generation_libs == ()
        assert manager._cache == {} and manager._cache_inputs == {}
        key = manager._make_cache_key(q, metadata, forward_args)
        assert key.library_plans == () and key.mixed_generation_rows == ()
        assert manager._mixed_generation_choices(metadata, forward_args) == ()
        selected = manager.select(attn, q, None, None, metadata, forward_args)

    assert isinstance(first, CombinedFmha)
    assert selected is fallback


def test_fmha_cache_is_disabled_only_while_tuning(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.autotuner import AutoTuner

    monkeypatch.setattr(AutoTuner, "_instance", None)
    assert fmha_manager._is_fmha_cache_enabled()
    monkeypatch.setattr(
        AutoTuner, "_instance", SimpleNamespace(is_tuning_mode=False), raising=False
    )
    assert fmha_manager._is_fmha_cache_enabled()
    monkeypatch.setattr(AutoTuner, "_instance", SimpleNamespace(is_tuning_mode=True), raising=False)
    assert not fmha_manager._is_fmha_cache_enabled()
