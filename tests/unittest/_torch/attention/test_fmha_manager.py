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
import weakref
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest
import torch
from fmha_test_utils import FakeAttention, FakeFmha, FakePhasedFmha

from tensorrt_llm._torch.attention.backends.fmha import flash_attn4_context
from tensorrt_llm._torch.attention.backends.fmha import manager as fmha_manager
from tensorrt_llm._torch.attention.backends.fmha import registry as fmha_registry
from tensorrt_llm._torch.attention.backends.fmha.combined import (
    CombinedFmha,
    generation_rows_uniform,
)
from tensorrt_llm._torch.attention.backends.fmha.interface import FmhaPhase
from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager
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
    is_cuda_graph: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        num_contexts=num_contexts,
        num_generations=num_generations,
        num_ctx_tokens=num_ctx_tokens,
        use_spec_decoding=use_spec_decoding,
        num_sparse_topk=num_sparse_topk,
        is_cuda_graph=is_cuda_graph,
        fmha_plan_caches={},
    )


def test_manager_does_not_retain_attention() -> None:
    attn, manager = _make_manager()
    attn_ref = weakref.ref(attn)

    del attn
    gc.collect()

    assert attn_ref() is None
    assert manager.fmha_libs == []


@pytest.mark.parametrize(
    "invalid",
    [
        "cache_update",
        "fused_qkv",
        "key_input",
        "value_input",
        "query_rank",
        "query_width",
        "query_dtype",
        "attention_input_type",
        "use_paged_context_fmha",
        "kv_cache_block_offsets",
        "host_kv_cache_pool_pointers",
        "host_kv_cache_pool_mapping",
    ],
)
def test_fmha_cache_separates_read_only_context_inputs(
    monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    """A cached fill or read-only selection cannot admit a different input contract."""

    class ReadOnlyFmha(FakeFmha):
        def _is_supported(
            self,
            q: torch.Tensor,
            k: torch.Tensor | None,
            v: torch.Tensor | None,
            metadata: object,
            forward_args: AttentionForwardArgs,
            *,
            phase: FmhaPhase | None = None,
        ) -> bool:
            return (
                k is None
                and v is None
                and super()._is_supported(q, k, v, metadata, forward_args, phase=phase)
            )

    attn, manager = _make_manager()
    events: list[tuple] = []
    writer = FakeFmha(
        attn,
        "writer",
        events,
        support_predicate=lambda args: args.is_fused_qkv and args.update_kv_cache,
    )

    def supports_read_only(q: torch.Tensor, metadata: object) -> bool:
        meta = cast(SimpleNamespace, metadata)
        return (
            q.ndim == 2
            and q.shape[-1] == 4
            and q.dtype == torch.float32
            and meta.use_paged_context_fmha
            and meta.kv_cache_block_offsets is not None
            and meta.host_kv_cache_pool_pointers is not None
            and meta.host_kv_cache_pool_mapping is not None
        )

    reader = ReadOnlyFmha(
        attn,
        "reader",
        events,
        support_predicate=lambda args: not args.is_fused_qkv
        and not args.update_kv_cache
        and args.attention_input_type == AttentionInputType.context_only,
        request_support_predicate=supports_read_only,
    )
    manager.fmha_libs = [writer, reader]
    metadata = _make_metadata(num_contexts=1, num_generations=0, num_ctx_tokens=2)
    metadata.use_paged_context_fmha = True
    table = torch.empty(1, dtype=torch.int32)
    metadata.kv_cache_block_offsets = table
    metadata.host_kv_cache_pool_pointers = table
    metadata.host_kv_cache_pool_mapping = table
    fill_args = AttentionForwardArgs(
        is_fused_qkv=True,
        update_kv_cache=True,
        attention_input_type=AttentionInputType.context_only,
    )
    read_args = AttentionForwardArgs(
        is_fused_qkv=False,
        update_kv_cache=False,
        attention_input_type=AttentionInputType.context_only,
    )
    q = torch.empty((2, 4))
    monkeypatch.setattr(fmha_manager, "_is_fmha_cache_enabled", lambda: True)
    assert manager.select(attn, torch.empty((2, 12)), None, None, metadata, fill_args) is writer
    assert manager.select(attn, q, None, None, metadata, read_args) is reader

    with monkeypatch.context() as change:
        invalid_q = q
        k: torch.Tensor | None = None
        v: torch.Tensor | None = None
        if invalid == "cache_update":
            change.setattr(read_args, "update_kv_cache", True)
        elif invalid == "fused_qkv":
            change.setattr(read_args, "is_fused_qkv", True)
        elif invalid == "key_input":
            k = q
        elif invalid == "value_input":
            v = q
        elif invalid == "query_rank":
            invalid_q = q.flatten()
        elif invalid == "query_width":
            invalid_q = torch.empty((2, 5))
        elif invalid == "query_dtype":
            invalid_q = q.double()
        elif invalid == "attention_input_type":
            change.setattr(read_args, invalid, AttentionInputType.generation_only)
        elif invalid == "use_paged_context_fmha":
            change.setattr(metadata, invalid, False)
        else:
            change.setattr(metadata, invalid, None)
        assert manager.select(attn, invalid_q, k, v, metadata, read_args) is None

    calls = len(events)
    assert manager.select(attn, q, None, None, metadata, read_args) is reader
    assert len(events) == calls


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
        ("support", "followup", FmhaPhase.GENERATION),
        ("support", "followup", None),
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


def test_mixed_batch_keeps_first_whole_backup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Later backups for both phases cannot displace an earlier whole-batch backup."""
    attn, manager = _make_manager()
    whole = FakeFmha(attn, "whole", [])
    context = FakePhasedFmha(attn, {FmhaPhase.CONTEXT}, "context", [])
    generation = FakePhasedFmha(attn, {None, FmhaPhase.GENERATION}, "generation", [])
    manager.fmha_libs = [whole, context, generation]
    monkeypatch.setattr(fmha_manager.Fmha, "_is_perf_favorable", lambda *args, phase: False)

    assert _select_mixed(manager, attn) is whole


def test_first_supported_library_wins_when_all_are_backups(monkeypatch: pytest.MonkeyPatch) -> None:
    attn, manager = _make_manager()
    first = FakePhasedFmha(attn, {FmhaPhase.CONTEXT}, "first", [])
    second = FakeFmha(attn, "second", [])
    manager.fmha_libs = [first, second]
    monkeypatch.setattr(first, "_is_perf_favorable", lambda *args, phase: False)
    monkeypatch.setattr(second, "_is_perf_favorable", lambda *args, phase: False)

    assert _select_mixed(manager, attn, num_contexts=1, num_generations=0) is first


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


@pytest.mark.parametrize("phase", [FmhaPhase.CONTEXT, FmhaPhase.GENERATION])
def test_select_non_mla_fmha_preserves_phase_priority(phase: FmhaPhase) -> None:
    """A later library that supports the whole batch fills only the remaining phase."""
    attn, manager = _make_manager()
    preferred = FakePhasedFmha(attn, {phase}, "preferred", [])
    fallback = _whole_batch_fake(attn, [])
    manager.fmha_libs = [preferred, fallback]

    selected = _select_mixed(manager, attn)

    assert isinstance(selected, CombinedFmha)
    context, generation = (
        (preferred, fallback) if phase == FmhaPhase.CONTEXT else (fallback, preferred)
    )
    assert selected._get_context_impl() is context
    assert selected._get_generation_impl() is generation


@pytest.mark.parametrize("phased", [False, True])
def test_select_non_mla_fmha_requires_support_for_the_remaining_phase(phased: bool) -> None:
    """A library that can only serve the whole batch must run both phases together."""
    attn, manager = _make_manager()
    generation = FakePhasedFmha(attn, {FmhaPhase.GENERATION}, "generation", [])
    fallback = (
        _whole_batch_fake(attn, [], supported_phases={None})
        if phased
        else FakeFmha(attn, "fallback", [])
    )
    manager.fmha_libs = [generation, fallback]

    assert _select_mixed(manager, attn) is fallback


@pytest.mark.parametrize("deferred", [FmhaPhase.CONTEXT, FmhaPhase.GENERATION])
def test_mixed_batch_prefers_another_library_for_one_phase(
    deferred: FmhaPhase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A whole-batch library can yield one phase and keep the other."""
    attn, manager = _make_manager()
    first = _whole_batch_fake(attn, [])
    second = _whole_batch_fake(attn, [])
    monkeypatch.setattr(first, "_is_perf_favorable", lambda *args, phase: phase != deferred)
    manager.fmha_libs = [first, second]

    selected = _select_mixed(manager, attn)

    assert isinstance(selected, CombinedFmha)
    assert selected._get_context_impl() is (second if deferred == FmhaPhase.CONTEXT else first)
    assert selected._get_generation_impl() is (
        second if deferred == FmhaPhase.GENERATION else first
    )


@pytest.mark.parametrize("partner", ["xqa", "context-only", "separate-phases"])
def test_select_non_mla_fmha_follows_the_fa4_mixed_kv_threshold(
    partner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm._torch.attention.backends.fmha.flash_attn4_generation import (
        MIXED_MIN_KV_ENV,
        FlashAttn4GenerationFmha,
    )

    monkeypatch.delenv(MIXED_MIN_KV_ENV, raising=False)
    attn, manager = _make_manager()
    fa4 = FlashAttn4GenerationFmha(attn)
    monkeypatch.setattr(fa4, "_is_supported", lambda *args, phase: phase == FmhaPhase.GENERATION)
    phases: set[FmhaPhase | None] = {FmhaPhase.CONTEXT}
    if partner == "separate-phases":
        # This library rejects the whole batch. FA4 must remain available for generation.
        phases.add(FmhaPhase.GENERATION)
    context = FakePhasedFmha(attn, phases, "context", [])
    xqa = FakePhasedFmha(attn, {FmhaPhase.GENERATION}, "xqa", [])
    manager.fmha_libs = [fa4, context, *([xqa] if partner == "xqa" else [])]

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
    assert all(fmha._get_context_impl() is context for fmha in combined)
    short_kv = xqa if partner == "xqa" else fa4
    assert [fmha._get_generation_impl() for fmha in combined] == [short_kv, fa4, short_kv]
    assert selected[2] is selected[0]


def test_legacy_generation_preference_changes_cached_pair() -> None:
    """A legacy library can change its preference without changing the batch shape."""

    class LegacyGeneration(FakePhasedFmha):
        pairs_with_whole_batch_context = True

        def serves_mixed_generation_rows(self, metadata: TrtllmAttentionMetadata) -> bool:
            return bool(metadata.fmha_plan_caches.get("legacy"))

    attn, manager = _make_manager()
    legacy = LegacyGeneration(attn, {FmhaPhase.GENERATION}, "legacy", [])
    whole = _whole_batch_fake(attn, [])
    manager.fmha_libs = [legacy, whole]
    metadata = _make_metadata(num_contexts=1, num_generations=1, num_ctx_tokens=1)
    args = AttentionForwardArgs(attention_input_type=AttentionInputType.mixed)
    q = torch.empty((2, 4))

    assert manager.select(attn, q, None, None, metadata, args) is whole
    metadata.fmha_plan_caches["legacy"] = True
    selected = manager.select(attn, q, None, None, metadata, args)
    assert isinstance(selected, CombinedFmha)
    assert selected._get_context_impl() is whole
    assert selected._get_generation_impl() is legacy


def test_select_non_mla_fmha_pairing_leaves_pure_batches_alone() -> None:
    events: list[tuple] = []
    attn, manager = _make_manager()
    generation_fmha = FakePhasedFmha(attn, {FmhaPhase.GENERATION}, "generation", events)
    fallback_fmha = _whole_batch_fake(attn, events)
    manager.fmha_libs = [generation_fmha, fallback_fmha]

    assert _select_mixed(manager, attn, num_contexts=0, num_generations=2) is generation_fmha
    assert _select_mixed(manager, attn, num_contexts=2, num_generations=0) is fallback_fmha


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


@pytest.mark.parametrize(
    "lengths", [[3], [-1, 4], [1, 1]], ids=["missing", "negative", "wrong-total"]
)
def test_fa4_context_rejects_invalid_segments(lengths: list[int]) -> None:
    """Reject invalid host lengths before loading or launching FA4."""
    attn = FakeAttention()
    fmha = flash_attn4_context.FlashAttn4ContextFmha(cast(TrtllmAttention, attn))
    metadata = _make_metadata(num_contexts=2, num_generations=0, num_ctx_tokens=3)
    metadata.num_tokens = 3
    metadata.seq_lens = torch.tensor(lengths, dtype=torch.int32)
    qkv = torch.empty(3, 3 * attn.head_dim, dtype=torch.bfloat16)
    args = AttentionForwardArgs(output=torch.empty(3, attn.head_dim, dtype=qkv.dtype))
    with patch.object(flash_attn4_context, "fa4_forward") as load:
        with pytest.raises(ValueError, match="valid packed segment lengths"):
            fmha.forward(qkv, None, None, cast(TrtllmAttentionMetadata, metadata), args)
        load.assert_not_called()


@pytest.mark.parametrize("cache", [True, False])
def test_fmha_cache_keys_vision_inputs(cache: bool) -> None:
    """Cache distinct fallbacks and do not run any support checks on a hit."""
    events: list[tuple] = []

    class Stats(FakeFmha):
        def __init__(self, attn: FakeAttention) -> None:
            super().__init__(
                attn,
                "stats",
                events,
                support_predicate=lambda a: a.softmax_stats_tensor is not None,
            )

    class Fallback(FakeFmha):
        def __init__(self, attn: FakeAttention) -> None:
            super().__init__(attn, "fallback", events)

    attn, manager = _make_manager()
    vision = flash_attn4_context.FlashAttn4ContextFmha(cast(TrtllmAttention, attn))
    manager.fmha_libs = [vision, Stats(attn), Fallback(attn)]
    metadata = _make_metadata(num_contexts=1, num_generations=0, num_ctx_tokens=1)
    metadata.num_tokens = 1
    metadata.max_seq_len = 32
    metadata.seq_lens = torch.ones(1, dtype=torch.int32)
    metadata.kv_cache_manager = metadata.kv_cache_params = None
    q = torch.empty(1, 4)
    args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.context_only,
        attention_mask=PredefinedAttentionMask.FULL,
    )
    # Change one request property at a time, including between two kinds of fallback.
    requests = [
        (None, None, 32, False, type(vision)),
        (torch.empty(1), None, 32, False, Stats),
        (None, torch.empty(1), 32, False, Fallback),
        (None, None, 4, False, Fallback),
        (None, None, 32, True, Fallback),
    ]
    with (
        patch.object(flash_attn4_context, "_layout_supported", return_value=True),
        patch.object(vision, "is_supported", wraps=vision.is_supported) as support,
        patch.object(fmha_manager, "_is_fmha_cache_enabled", return_value=cache),
        patch.object(fmha_manager.logger, "info_once") as announce,
    ):
        for stats, gate, window, graph, expected in requests * 2:
            metadata.is_cuda_graph = graph
            args.softmax_stats_tensor = stats
            args.output_gate = gate
            args.attention_window_size = window
            selected = manager.select(attn, q, None, None, metadata, args)
            assert isinstance(selected, expected)
    assert len(manager._cache) == (len(requests) if cache else 0)
    passes = 1 if cache else 2
    assert support.call_count == len(requests) * passes
    assert events.count(("support", "stats", None)) == 4 * passes
    assert events.count(("support", "fallback", None)) == 3 * passes
    prefix = "fmha_serves" if cache else "fmha_serves_uncached"
    assert [call.kwargs["key"] for call in announce.call_args_list] == [
        f"{prefix}:None:{expected.__name__}" for _, _, _, _, expected in requests
    ] * passes


def test_fmha_uncached_announcement_does_not_hide_cached_selection() -> None:
    """Report the cached selection after an uncached tuning call on the same layer."""
    attn, manager = _make_manager()
    library = FakeFmha(attn, "ordinary", [])
    manager.fmha_libs = [library]
    metadata = _make_metadata(num_contexts=1, num_generations=0, num_ctx_tokens=1)
    q = torch.empty(1, 4)
    args = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)
    with (
        patch.object(fmha_manager, "_is_fmha_cache_enabled", side_effect=[False, True, True]),
        patch.object(fmha_manager.logger, "info_once") as announce,
    ):
        for _ in range(3):
            assert manager.select(attn, q, None, None, metadata, args) is library
    uncached, cached = announce.call_args_list
    assert uncached.kwargs["key"] != cached.kwargs["key"]
    assert "uncached requests" in uncached.args[0]
    assert "context_batch" in cached.args[0]


def test_fmha_cache_skips_vision_inputs_without_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ordinary layers must neither inspect the vision layout nor split their cache."""
    attn, manager = _make_manager()
    events: list[tuple] = []
    library = FakeFmha(attn, "ordinary", events)
    manager.fmha_libs = [library]
    metadata = _make_metadata(num_contexts=1, num_generations=0, num_ctx_tokens=1)
    q = torch.empty(1, 4)
    args = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)
    monkeypatch.setattr(fmha_manager, "_is_fmha_cache_enabled", lambda: True)
    with patch.object(flash_attn4_context, "_layout_supported") as check:
        assert manager.select(attn, q, None, None, metadata, args) is library
        args.softmax_stats_tensor = torch.empty(1)
        metadata.is_cuda_graph = True
        assert manager.select(attn, q, None, None, metadata, args) is library
        check.assert_not_called()
    assert len(manager._cache) == 1
    assert events == [("support", "ordinary", None)]


def test_fmha_cache_collects_only_request_key_overrides() -> None:
    """Collect the current candidates' keys in order, even after a setup-time replacement."""

    class OperandKey(FakeFmha):
        def request_selection_key(
            self,
            q: torch.Tensor,
            k: torch.Tensor | None,
            v: torch.Tensor | None,
            metadata: TrtllmAttentionMetadata,
            forward_args: AttentionForwardArgs,
        ) -> bool:
            operand = k if self._name == "key" else v
            return operand is not None and operand.stride(-1) == q.stride(-1)

    attn, manager = _make_manager()
    ordinary = FakeFmha(attn, "ordinary", [])
    manager.fmha_libs = [ordinary]
    metadata = cast(TrtllmAttentionMetadata, _make_metadata(num_contexts=1, num_generations=0))
    args = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)
    q = torch.empty(1, 4)
    strided = torch.empty(1, 8)[:, ::2]
    key = manager._make_cache_key
    assert key(q, metadata, args, k=q, v=strided).request_keys == ()
    manager.fmha_libs = [OperandKey(attn, "key", []), ordinary, OperandKey(attn, "value", [])]
    assert key(q, metadata, args, k=q, v=strided).request_keys == (True, False)
    assert key(q, metadata, args, k=strided, v=q).request_keys == (False, True)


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
        ("support", "generation", FmhaPhase.GENERATION),
        ("support", "context", None),
        ("support", "context", FmhaPhase.CONTEXT),
        ("support", "context", FmhaPhase.GENERATION),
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
