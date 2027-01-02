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
"""Tests for the opt-in sampling_shared_prefix FMHA library (n-sample requests with a linear draft,
KV cache manager V2).

The grouping and the cost model run on the CPU. The tests check the planner and the shared-prefix
kernels against float64 references on a supported GPU. The end-to-end tests compare EAGLE-3
n-sampling with and without the library on Qwen3-8B and Qwen2.5-7B-Instruct. Each test requires
the target and its EAGLE-3 draft under ``llm_models_root()``. Missing checkpoints fail the test.
"""

import contextlib
import math
import os
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from utils.llm_data import llm_models_root

from tensorrt_llm._torch.attention.backends.fmha import registry
from tensorrt_llm._torch.attention.backends.fmha import sampling_shared_prefix as lib


def _fa4_available():
    if not torch.cuda.is_available():
        return False
    from tensorrt_llm._torch.attention.backends.fmha.shared_prefix_fa4 import fa4_supported

    return fa4_supported(128, torch.bfloat16)


def _triton_available():
    if not torch.cuda.is_available():
        return False
    from tensorrt_llm._torch.attention.backends.fmha.shared_prefix_triton import triton_supported

    return triton_supported(128, torch.bfloat16)


needs_fa4 = pytest.mark.skipif(not _fa4_available(), reason="needs FA4 prefix support on this GPU")
needs_kernel = pytest.mark.skipif(
    not (_fa4_available() or _triton_available()),
    reason="needs FA4 prefix support or Triton with bf16 tensor cores",
)


def _e2e_gpu_available():
    # The end-to-end tests load 7B or 8B checkpoints. Run them on FlashAttention-4 GPUs
    # and on SM120 only, not on every GPU that has the Triton backend.
    if _fa4_available():
        return True
    return _triton_available() and torch.cuda.get_device_capability()[0] == 12


needs_e2e_gpu = pytest.mark.skipif(
    not _e2e_gpu_available(),
    reason="needs FA4 prefix support or SM120",
)
BACKENDS = ["fa4", "triton"]


def _require_backend(backend):
    """Skip a case of a backend the GPU cannot run."""
    if backend == "fa4" and not _fa4_available():
        pytest.skip("needs FA4 prefix support on this GPU")
    if backend == "triton" and not _triton_available():
        pytest.skip("needs a GPU Triton supports with bf16 tensor cores")


def _backend_classes(backend):
    from tensorrt_llm._torch.attention.backends.fmha import shared_prefix_fa4 as fa4
    from tensorrt_llm._torch.attention.backends.fmha import shared_prefix_triton as triton_kernels

    if backend == "triton":
        return triton_kernels.TritonPrefix, triton_kernels.TritonTail
    return fa4.Fa4Prefix, fa4.Fa4Tail


@pytest.fixture(autouse=True)
def _open_size_gate(monkeypatch):
    """The tests use short prompts; keep every group of two or more rows unless a test says otherwise."""
    monkeypatch.setenv(lib.MIN_SHARED_ENV, "0")
    monkeypatch.setenv(lib.MIN_GROUP_ENV, "2")


def _build(pages, kv_lens, tpb, *, q_len=1, max_sharing_groups=None, padded_groups=None, **kw):
    pages = np.asarray(pages, dtype=np.int64)
    return lib._build_grouping(
        1,
        np.arange(pages.shape[0]),
        pages,
        np.asarray(kv_lens),
        tpb,
        max_sharing_groups=max_sharing_groups,
        padded_groups=padded_groups,
        q_len=q_len,
        **kw,
    )


# --------------------------------------------------------------------------- #
# Grouping (host)
# --------------------------------------------------------------------------- #
@pytest.mark.cpu_only
def test_grouping_groups_rows_with_common_leading_pages():
    tpb = 4
    # Rows 0, 2, 3 share pages 5, 6 (a third page differs); row 1 is alone;
    # rows 2, 3 also share page 7 but row 2's first token of the step sits in it.
    tables = [[5, 6, 10, 0], [20, 21, 22, 0], [5, 6, 7, 0], [5, 6, 7, 11]]
    grouping = _build(tables, [10, 9, 12, 14], tpb)
    # Groups in order of first appearance: {0, 2, 3} then the placeholder {1}.
    assert grouping.perm.tolist() == [0, 2, 3, 1]
    assert not grouping.is_identity
    assert grouping.qo_indptr.tolist() == [0, 3, 4]
    assert grouping.prefix_indptr.tolist() == [0, 2, 3]
    assert grouping.prefix_indices.tolist()[:2] == [5, 6]
    assert grouping.prefix_last_page_len.tolist() == [tpb, 1]
    assert grouping.prefix_empty.tolist() == [False, False, False, True]
    assert grouping.shared_g.tolist() == [2, 2, 2, 0]
    assert grouping.shared_tokens == 3 * 2 * tpb


@pytest.mark.cpu_only
def test_grouping_with_draft_tokens_shares_only_pages_before_the_step():
    """With ``q_len`` tokens per row, the shared run ends before the page of the row's first step token."""
    tpb, q_len = 4, 4
    tables = [[5, 6, 7, 30], [5, 6, 7, 31]]
    # kv 14: the step's tokens are positions 10-13, the first in page 2.
    grouping = _build(tables, [14, 14], tpb, q_len=q_len)
    assert grouping.prefix_indptr.tolist() == [0, 2]
    assert grouping.qo_indptr.tolist() == [0, 2 * q_len]
    assert grouping.private_from.tolist() == [2, 2] and grouping.last_pages.tolist() == [3, 3]


@pytest.mark.cpu_only
def test_grouping_pads_groups_and_demotes_surplus_sharing_groups():
    """A batch size gets a fixed number of prefix groups: the sharing groups that save the most page
    reads, the placeholder group (also without rows) and empty padding groups."""
    tpb = 4
    # Group {0, 1} shares two pages, group {2, 3, 4} shares one page (the
    # current token of row 4 sits in the second), row 5 shares nothing.
    tables = [[1, 2, 9], [1, 2, 10], [3, 4, 11], [3, 4, 12], [3, 13, 0], [5, 14, 0]]
    kv_lens = [10, 11, 9, 12, 7, 6]
    grouping = _build(tables, kv_lens, tpb, padded_groups=4)
    assert grouping.num_sharing == 2 and grouping.num_groups == 4
    assert grouping.perm.tolist() == [0, 1, 2, 3, 4, 5]
    assert grouping.qo_indptr.tolist() == [0, 2, 5, 6, 6]
    assert grouping.prefix_indptr.tolist() == [0, 2, 3, 4, 5]
    assert grouping.prefix_indices.tolist()[:3] == [1, 2, 3]
    assert grouping.prefix_last_page_len.tolist() == [tpb, tpb, 1, 1]
    assert grouping.prefix_empty.tolist() == [False] * 5 + [True]

    # Room for one sharing group: {0, 1} and {2, 3, 4} both save two page
    # reads; the tie goes to the group with the lower first page.
    grouping = _build(tables, kv_lens, tpb, max_sharing_groups=1, padded_groups=2)
    assert grouping.num_sharing == 1
    assert grouping.qo_indptr.tolist() == [0, 2, 6]
    assert grouping.prefix_empty.tolist() == [False, False] + [True] * 4
    assert grouping.shared_g.tolist() == [2, 2, 0, 0, 0, 0]

    # No sharing at all still yields the placeholder group plus padding.
    grouping = _build([tables[i] for i in (0, 2, 5)], [10, 9, 6], tpb, padded_groups=3)
    assert grouping.num_sharing == 0
    assert grouping.qo_indptr.tolist() == [0, 3, 3, 3]
    assert grouping.prefix_empty.all()


def _stats_meta(manager, request_ids, *, cuda_graph=True, num_contexts=0, rows=None):
    return SimpleNamespace(
        num_generations=len(request_ids) - num_contexts if rows is None else rows,
        num_contexts=num_contexts,
        is_cuda_graph=cuda_graph,
        request_ids=request_ids,
        kv_cache_manager=manager,
    )


def _stats_state(grouping, *, planned=True, captured=False):
    return SimpleNamespace(
        step_grouping=grouping,
        plan=SimpleNamespace(grouping=grouping) if planned else None,
        captured=captured,
        stats_grouping=None,
        stats_counts=(),
        pending_shared=None,
        table_rows_key=None,
        real_rows_key=None,
        real_rows=0,
    )


@pytest.mark.cpu_only
def test_grouping_keeps_padding_and_dummy_rows_out_of_groups():
    """Rows marked not groupable go to the placeholder group even when they share pages."""
    tables = [[1, 2, 9], [1, 2, 10], [7, 8, 0], [7, 8, 0]]
    groupable = np.array([True, True, False, False])
    grouping = _build(tables, [10, 11, 9, 9], 4, padded_groups=3, groupable=groupable)
    assert grouping.num_sharing == 1
    assert grouping.shareable_rows.tolist() == [True, True, False, False]
    assert grouping.prefix_empty.tolist() == [False, False, True, True]
    # The placeholder page stays a real page.
    assert grouping.prefix_indices.tolist()[2] == 7


@pytest.mark.cpu_only
def test_step_stats_count_request_steps_per_kv_manager():
    """Every real generation request of a step counts once; padding and attention-DP dummies do
    not; shared rows count when the library attends the step."""
    tpb = 4
    pad = (1 << 64) - 1
    # Rows 0, 1 share two pages and pass the gate; rows 2, 3 share one page and do not; row 4
    # shares nothing; rows 5, 6 are padding.
    tables = [[1, 2, 9], [1, 2, 10], [3, 11, 0], [3, 12, 0], [5, 14, 0], [7, 8, 0], [7, 8, 0]]
    groupable = np.array([True] * 5 + [False] * 2)
    grouping = _build(
        tables,
        [10, 11, 6, 7, 6, 9, 9],
        tpb,
        padded_groups=4,
        group_pays=lambda rows, tokens: tokens >= 2 * tpb,
        groupable=groupable,
    )
    assert grouping.num_sharing == 1
    manager, other = _Manager(), _Manager()
    ids = [11, 12, 13, 14, 15, pad, pad]
    lib.reset_step_stats()

    # Eager step: shared rows wait for the library to run the step.
    state = _stats_state(grouping)
    lib._record_step(_stats_meta(manager, ids, cuda_graph=False), state)
    assert lib.step_stats(manager).shared_request_steps == 0
    lib._commit_shared(state)
    lib._commit_shared(state)  # once per step
    # A planned step the library then declines on every layer: never committed.
    state = _stats_state(grouping)
    lib._record_step(_stats_meta(manager, ids, cuda_graph=False), state)
    state.pending_shared = None  # what plan_step does at the next step
    # Replay of a graph captured with the library: counted at plan time.
    state = _stats_state(grouping, captured=True)
    lib._record_step(_stats_meta(manager, ids), state)
    # A step declined before grouping, with a context row first and an attention-DP dummy.
    lib._record_step(_stats_meta(manager, [99, 21, 0, 22], num_contexts=1, cuda_graph=False), None)
    lib._record_step(_stats_meta(other, ids), None)

    assert lib.step_stats(manager).as_dict() == {
        "requestSteps": 5 + 5 + 5 + 2,
        "shareableRequestSteps": 4 + 4 + 4,
        "sharedRequestSteps": 2 + 2,
    }
    assert lib.step_stats(other).as_dict() == {
        "requestSteps": 5,
        "shareableRequestSteps": 0,
        "sharedRequestSteps": 0,
    }
    assert lib.step_stats().request_steps == 17 + 5
    lib.reset_step_stats(manager)
    assert lib.step_stats(manager).request_steps == 0
    assert lib.step_stats(other).request_steps == 5
    # A manager without weak-reference support is not counted (nor kept alive).
    lib._record_step(_stats_meta(SimpleNamespace(), ids), None)
    assert lib.step_stats().request_steps == 5
    lib.reset_step_stats()


@pytest.mark.cpu_only
def test_step_stats_are_reported_only_while_the_library_is_enabled(monkeypatch):
    """The executor reports ``fmha_step_stats``: the counters of the enabled libraries that keep
    them, under their record field; None (nothing added to the record) when none is enabled."""
    from tensorrt_llm._torch.attention.backends.fmha.registry import (
        fmha_step_stats,
        reset_fmha_step_stats,
    )

    manager = _Manager()
    monkeypatch.setattr(registry, "INITIALIZED_FMHA_LIBS", {lib.SamplingSharedPrefixFmha})
    lib.reset_step_stats()
    lib._record_step(_stats_meta(manager, [5, 6]), None)
    assert fmha_step_stats(manager) == {
        "sharedPrefixAttnStats": {
            "requestSteps": 2,
            "shareableRequestSteps": 0,
            "sharedRequestSteps": 0,
        }
    }
    assert fmha_step_stats(None) is None
    reset_fmha_step_stats(manager)
    assert fmha_step_stats(manager)["sharedPrefixAttnStats"]["requestSteps"] == 0
    registry.INITIALIZED_FMHA_LIBS.clear()
    assert fmha_step_stats(manager) is None
    lib.reset_step_stats()


@pytest.mark.cpu_only
def test_grouping_drops_groups_that_do_not_pay():
    """``group_pays`` sees each candidate group's rows and shared tokens; the rows of the
    groups it rejects take the tail alone."""
    tpb = 4
    tables = [[1, 2, 9], [1, 2, 10], [3, 4, 11], [3, 4, 12], [3, 4, 13]]
    seen = []

    def pays(rows, tokens):
        seen.append((rows.tolist(), tokens.tolist()))
        return rows >= 3

    grouping = _build(tables, [10, 11, 10, 11, 12], tpb, padded_groups=3, group_pays=pays)
    assert seen == [([2, 3], [2 * tpb, 2 * tpb])]
    assert grouping.num_sharing == 1
    assert grouping.perm.tolist() == [2, 3, 4, 0, 1]
    assert grouping.prefix_empty.tolist() == [False] * 3 + [True] * 2
    assert grouping.shared_g.tolist() == [2, 2, 2, 0, 0]


@pytest.mark.cpu_only
def test_grouping_advances_across_page_boundaries_unless_a_capped_run_may_grow():
    """Rows crossing a page boundary keep their groups, unless a group's shared run was limited
    by its members' full pages."""
    tpb = 4
    # {0, 1, 2} share pages 1-3 and diverge at their fourth page; {3, 4} share
    # page 5 only up to row 4's current page; row 5 stands alone.
    tables = [
        [1, 2, 3, 10, 11, 12],
        [1, 2, 3, 20, 21, 22],
        [1, 2, 3, 30, 31, 32],
        [5, 6, 40, 41, 42, 43],
        [5, 6, 50, 51, 52, 53],
        [7, 60, 61, 62, 63, 64],
    ]
    grouping = _build(tables, [15, 16, 14, 13, 6, 9], tpb, padded_groups=4)
    assert grouping.num_sharing == 2 and grouping.capped_keys.tolist() == [1]

    # Rows 0 and 5 cross a boundary; group {3, 4} keeps its cap.
    after = np.array([17, 16, 14, 13, 6, 10])
    advanced = lib._advance(grouping, (after - 1) // tpb, (after - 1) // tpb)
    rebuilt = _build(tables, after, tpb, padded_groups=4)
    assert advanced is not None and advanced.version == grouping.version
    for name in (
        "perm",
        "prefix_empty",
        "shared_g",
        "qo_indptr",
        "prefix_indptr",
        "prefix_indices",
    ):
        assert getattr(advanced, name).tolist() == getattr(rebuilt, name).tolist(), name
    assert advanced.private_from.tolist() == rebuilt.private_from.tolist()

    # Row 4's current token moves to its third page: group {3, 4} may now share
    # its second page, so the groups have to be rebuilt.
    after = np.array([15, 16, 14, 13, 9, 9])
    assert lib._advance(grouping, (after - 1) // tpb, (after - 1) // tpb) is None


# --------------------------------------------------------------------------- #
# Cost model (host)
# --------------------------------------------------------------------------- #
@pytest.mark.cpu_only
def test_size_gate_follows_saved_bytes(monkeypatch):
    """A group shares when the KV bytes it saves per layer reach the threshold of its attention
    type: MHA needs wide groups or long prefixes, GQA shares every group (see ``COST_MODEL``)."""
    monkeypatch.delenv(lib.MIN_SHARED_ENV)
    mha, gqa = (20, 20, 128), (28, 4, 128)
    rows, tokens = np.array([2, 2, 4, 8, 40, 20]), np.array([32, 1600, 128, 320, 4000, 600])
    # MHA: 10,240 bytes per token; 8 MB is 781 token-rows not read again.
    assert lib.group_saved_bytes(rows, tokens, mha).tolist() == [
        (r - 1) * t * 10240 for r, t in zip(rows.tolist(), tokens.tolist())
    ]
    assert lib._group_filter(9, mha)(rows, tokens).tolist() == [
        False, True, False, True, True, True
    ]  # fmt: skip
    assert lib._group_filter(9, gqa)(rows, tokens).all()
    # Wide groups with a prefix of a few hundred tokens or more share.
    wide = np.array([[20, 600], [40, 600], [80, 600], [20, 6500]])
    assert lib._group_filter(9, mha)(wide[:, 0], wide[:, 1]).all()


@pytest.mark.cpu_only
def test_group_filter_follows_the_env_threshold(monkeypatch):
    rows, tokens = np.array([2, 40, 40, 1]), np.array([4000, 32, 4000, 4000])
    mha = (20, 20, 128)
    monkeypatch.setenv(lib.MIN_SHARED_ENV, "1000")
    assert lib._group_filter(9, mha)(rows, tokens).tolist() == [True, False, True, False]
    monkeypatch.setenv(lib.MIN_GROUP_ENV, "3")
    assert lib._group_filter(9, mha)(rows, tokens).tolist() == [False, False, True, False]


# --------------------------------------------------------------------------- #
# Batch eligibility (host)
# --------------------------------------------------------------------------- #
def _eligible_meta(manager, beam_width=1):
    return SimpleNamespace(
        beam_width=beam_width,
        num_generations=8,
        num_contexts=0,
        is_cross=False,
        enable_helix=False,
        is_spec_dec_tree=False,
        is_spec_dec_dynamic_tree=False,
        kv_cache_block_offsets=torch.empty(0),
        kv_cache_params=SimpleNamespace(use_cache=True, num_extra_kv_tokens=0),
        kv_cache_manager=manager,
        fmha_plan_caches={},
        is_cuda_graph=False,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_kernel_backend_is_detected_from_the_gpu():
    """FlashAttention-4 where it runs and Triton otherwise; a dtype or head size neither runs gets
    no backend."""
    fa4, triton = _fa4_available(), _triton_available()
    expected = "fa4" if fa4 else ("triton" if triton else None)
    assert lib._kernel_backend(128, torch.bfloat16, None) == expected
    assert lib._kernel_backend(128, torch.float16, None) is None
    assert lib._kernel_backend(96, torch.bfloat16, None) is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "capability,expected",
    [
        ((7, 5), None),  # no bf16 tensor cores
        ((8, 0), "triton"),
        ((8, 6), "triton"),
        ((8, 9), "triton"),
        ((9, 0), "fa4"),
        ((10, 0), "fa4"),
        ((10, 3), "fa4"),
        ((12, 0), "triton"),  # RTX PRO 6000: the FlashAttention-4 forward has no paged KV here
        ((12, 1), "triton"),
    ],
)
def test_kernel_backend_per_compute_capability(capability, expected, monkeypatch):
    """FlashAttention-4 on SM90, SM100 and SM103, Triton on the other GPUs with bf16 tensor cores."""
    from tensorrt_llm._torch.attention.backends.fmha import flash_attn4_kernels as fa4_kernels
    from tensorrt_llm._torch.attention.backends.fmha import shared_prefix_fa4

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(fa4_kernels, "_fa4_sm", lambda index: capability[0] * 10 + capability[1])
    monkeypatch.setattr(shared_prefix_fa4, "fa4_forward", lambda: object())
    assert lib._kernel_backend(128, torch.bfloat16, None) == expected


@pytest.mark.cpu_only
def test_fa4_arch_support_follows_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve the current device on each call and cache its capability by device index."""
    from tensorrt_llm._torch.attention.backends.fmha import flash_attn4_kernels as fa4

    capability = Mock(side_effect=[(10, 0), (10, 3), (9, 0), (10, 7)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", Mock(side_effect=[0, 1, 1, 0]))
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    fa4._fa4_sm_for_index.cache_clear()
    try:
        assert fa4.fa4_arch_supported()
        assert fa4.fa4_arch_supported(supported_sms=(103,))
        assert fa4.fa4_arch_supported()
        assert not fa4.fa4_arch_supported(supported_sms=(103,))
        assert fa4.fa4_arch_supported("cuda:2")
        assert not fa4.fa4_arch_supported("cuda:3")
        assert capability.call_args_list == [call(0), call(1), call(2), call(3)]
    finally:
        fa4._fa4_sm_for_index.cache_clear()


@pytest.mark.cpu_only
def test_beam_search_batches_and_a_v1_manager_are_declined():
    """n-sample batches on the V2 manager only: with ``beam_width > 1`` or a V1 manager (no index
    mapper) the library plans nothing and the regular kernel runs."""
    manager = SimpleNamespace(
        get_buffers=lambda layer, kv_layout: None,
        host_kv_cache_block_offsets=None,
        kv_factor=2,
        tokens_per_block=32,
    )
    meta = _eligible_meta(manager)
    assert not lib.sampling_metadata_eligible(meta)  # V1: no index mapper
    lib.plan_step(meta)
    assert meta.fmha_plan_caches == {} and not lib.has_active_plan(meta)
    manager.index_mapper = object()
    assert lib.sampling_metadata_eligible(meta)
    beam = _eligible_meta(manager, beam_width=4)
    assert not lib.sampling_metadata_eligible(beam)
    lib.plan_step(beam)
    assert beam.fmha_plan_caches == {} and not lib.has_active_plan(beam)


@pytest.mark.cpu_only
def test_per_layer_page_tables_are_declined():
    """With per-layer page tables (SWA scratch reuse) the block-offset table is indexed by local
    layer, and two layers of one lifecycle group can map different pages; the library reads the
    group's table for every layer, so it declines such a manager."""
    manager = SimpleNamespace(
        get_buffers=lambda layer, kv_layout: None,
        host_kv_cache_block_offsets=None,
        kv_factor=2,
        tokens_per_block=32,
        index_mapper=object(),
        _use_per_layer_page_tables=False,
    )
    assert lib.sampling_metadata_eligible(_eligible_meta(manager))
    manager._use_per_layer_page_tables = True
    meta = _eligible_meta(manager)
    assert not lib.sampling_metadata_eligible(meta)
    lib.plan_step(meta)
    assert meta.fmha_plan_caches == {} and not lib.has_active_plan(meta)


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #
class _Manager(SimpleNamespace):  # weak-referenceable, like the real managers
    pass


def _planner_meta(host, request_ids, slot_of, kv_lens, tpb, *, q_len, caches, index_scale=2,
                  kv_factor=2, is_cuda_graph=False, kv_heads=20, head_dim=128,
                  heads_per_kv=1):  # fmt: skip
    """Metadata of an executor whose KV pool view is [512 pages, 2, kv_heads, tpb, head_dim]."""
    rows = len(request_ids)
    manager = _Manager(
        layer_offsets={0: 0},
        kv_factor=kv_factor,
        max_beam_width=1,
        index_mapper=SimpleNamespace(get_index=lambda rid: slot_of[rid]),
        layer_to_pool_mapping_dict={0: 0},
        get_layer_page_index_scale=lambda layer_idx: index_scale,
        get_buffers=lambda layer, kv_layout: torch.empty(
            (512, 2, kv_heads, tpb, head_dim), dtype=torch.bfloat16, device="meta"
        ),
        tokens_per_block=tpb,
        host_kv_cache_block_offsets=host,
    )
    return SimpleNamespace(
        fmha_plan_caches=caches,
        kv_cache_manager=manager,
        request_ids=request_ids,
        host_kv_cache_block_offsets=host,
        kv_cache_block_offsets=torch.empty((0,), device="cuda"),
        kv_lens_runtime=torch.tensor(kv_lens),
        tokens_per_block=tpb,
        num_generations=rows,
        num_contexts=0,
        num_tokens=rows * q_len,
        seq_lens=torch.full((rows,), q_len, dtype=torch.int32),
        is_cuda_graph=is_cuda_graph,
        max_num_heads_per_kv=heads_per_kv,
    )


@needs_kernel
def test_plan_takes_the_attention_shape_of_its_executor():
    """Two models of different attention shapes in one process (one after the other, or side by
    side) each plan with the shape of their own KV cache and query heads per KV head: step buffers
    and size gate never carry another model's shape."""
    tpb, q_len = 4, 4
    host = torch.zeros(1, 2, 2, 4, dtype=torch.int32)
    host[0, :, 0, :] = torch.tensor([[5, 6, 10, 11], [5, 6, 7, 12]])
    plans = {}
    for name, kv_heads, head_dim, heads_per_kv in (("mha", 20, 128, 1), ("gqa", 4, 64, 7)):
        caches = {}
        meta = _planner_meta(host, [1, 2], {1: 0, 2: 1}, [12, 14], tpb, q_len=q_len, caches=caches,
                             kv_heads=kv_heads, head_dim=head_dim,
                             heads_per_kv=heads_per_kv)  # fmt: skip
        lib._plan_sampling_step(meta)
        plans[name] = caches[lib.SAMPLING_KEY]
    assert plans["mha"].shape == (20, 20, 128)
    assert plans["gqa"].shape == (28, 4, 64)
    for state in plans.values():
        num_heads, _, head_dim = state.shape
        assert state.buffers.tail.out.shape[1:] == (num_heads, head_dim)
        assert state.buffers.prefix.q.shape[1:] == (num_heads, head_dim)


@needs_kernel
def test_a_layer_of_another_shape_than_the_plan_takes_the_regular_kernel():
    """A layer whose (heads, KV heads, head size) differ from the plan's declines the batch, so the
    step buffers are never used with another shape; layers of the plan's shape take it."""
    from tensorrt_llm._torch.attention.backends.interface import (
        AttentionForwardArgs,
        AttentionInputType,
    )
    from tensorrt_llm.functional import PositionEmbeddingType

    tpb, q_len, rows = 4, 4, 2
    host = torch.zeros(1, 2, 2, 4, dtype=torch.int32)
    host[0, :, 0, :] = torch.tensor([[5, 6, 10, 11], [5, 6, 7, 12]])
    caches = {}
    meta = _planner_meta(host, [1, 2], {1: 0, 2: 1}, [12, 14], tpb, q_len=q_len,
                         caches=caches)  # fmt: skip
    lib._plan_sampling_step(meta)
    assert caches[lib.SAMPLING_KEY].shape == (20, 20, 128)
    # Batch fields of an eligible n-sample decode step (``sampling_metadata_eligible``).
    manager = meta.kv_cache_manager
    manager.host_kv_cache_block_offsets = host
    manager.tokens_per_block = tpb
    for key, value in dict(beam_width=1, is_cross=False, enable_helix=False,
                           is_spec_dec_tree=False, is_spec_dec_dynamic_tree=False,
                           kv_cache_params=SimpleNamespace(use_cache=True),
                           max_seq_len=64).items():  # fmt: skip
        setattr(meta, key, value)
    forward_args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.generation_only,
        is_fused_qkv=True,
        update_kv_cache=True,
    )
    q = torch.empty((rows * q_len, 1), dtype=torch.bfloat16)

    def supported(num_heads, num_kv_heads, head_dim):
        attn = _Attn(num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
                     layer_idx=0, is_mla_enable=False,
                     position_embedding_type=int(PositionEmbeddingType.learned_absolute))  # fmt: skip
        return lib.SamplingSharedPrefixFmha(attn)._is_supported(q, None, None, meta, forward_args)

    assert supported(20, 20, 128)
    assert not supported(28, 4, 128)
    assert not supported(20, 20, 64)


@needs_kernel
def test_draft_step_dispatch_cache_key_and_eager_decline(monkeypatch):
    """A draft step is served only on the planned draft manager and layout; the plan cache key tells
    a batch with a draft plan from one without; an eager draft step whose pages share nothing is
    left to the regular kernel, while a CUDA graph step is always planned.

    Only the Triton kernels plan the draft layer, and the test plans without launching a kernel, so
    it selects the Triton backend on every GPU, including those that run FlashAttention-4."""
    monkeypatch.setattr(lib, "_kernel_backend", lambda *args, **kwargs: "triton")
    from tensorrt_llm._torch.attention.backends.interface import (
        AttentionForwardArgs,
        AttentionInputType,
    )
    from tensorrt_llm.functional import PositionEmbeddingType

    tpb, q_len, rows = 4, 4, 2
    host = torch.zeros(1, 2, 2, 4, dtype=torch.int32)
    host[0, :, 0, :] = torch.tensor([[5, 6, 10, 11], [5, 6, 7, 12]])
    alone = torch.zeros(1, 2, 2, 4, dtype=torch.int32)
    alone[0, :, 0, :] = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])

    def draft_manager(draft_host):
        return _Manager(
            layer_offsets={1: 0},
            kv_factor=2,
            max_beam_width=1,
            # Slots and page scale other than the target's ({1: 0, 2: 1}, 2): a draft step routed
            # through the target's table rows or scale would read other pages.
            index_mapper=SimpleNamespace(get_index=lambda rid: 2 - rid),
            layer_to_pool_mapping_dict={0: 0},
            get_layer_page_index_scale=lambda layer_idx: 4,
            get_buffers=lambda layer, kv_layout: torch.empty(
                (512, 2, 20, tpb, 128), dtype=torch.bfloat16, device="meta"
            ),
            tokens_per_block=tpb,
            host_kv_cache_block_offsets=draft_host,
        )

    def planned(draft_host, *, is_cuda_graph):
        caches = {}
        meta = _planner_meta(host, [1, 2], {1: 0, 2: 1}, [12, 14], tpb, q_len=q_len,
                             caches=caches, is_cuda_graph=is_cuda_graph)  # fmt: skip
        manager = draft_manager(draft_host) if draft_host is not None else None
        meta.draft_kv_cache_manager = manager
        lib._plan_sampling_step(meta)
        return meta, caches[lib.SAMPLING_KEY], manager

    # The cache key tells a batch with a draft plan from one without.
    meta, state, _ = planned(None, is_cuda_graph=False)
    key_without = lib.SamplingSharedPrefixFmha.selection_cache_key(meta)
    assert state.draft_buffers is None
    meta, state, manager = planned(host, is_cuda_graph=False)
    assert state.draft_buffers is not None and state.draft_manager_ref is not None
    assert lib.SamplingSharedPrefixFmha.selection_cache_key(meta) != key_without
    # The draft layer is planned from the draft manager's own slots and page scale, and the device
    # tables hold the draft grouping.
    assert state.draft_table_rows.tolist() == [1, 0]
    assert state.draft_layout != lib.page_layout(meta, 0)
    torch.cuda.synchronize()
    uploaded, grouping = state.draft_buffers, state.draft_grouping
    assert uploaded.perm.cpu().tolist() == grouping.perm.tolist()
    assert uploaded.shared.cpu().tolist() == grouping.shared_g.tolist()
    assert uploaded.empty.cpu().tolist() == grouping.prefix_empty.tolist()

    # An eager step whose draft pages share nothing is declined; a CUDA graph step is planned.
    _, state, _ = planned(alone, is_cuda_graph=False)
    assert state.draft_buffers is None and state.draft_manager_ref is None
    _, state, _ = planned(alone, is_cuda_graph=True)
    assert state.draft_buffers is not None and state.draft_manager_ref is not None

    # Dispatch of a draft step (the draft manager swapped into the metadata).
    meta, state, manager = planned(host, is_cuda_graph=False)
    manager.host_kv_cache_block_offsets = host
    eligible = dict(beam_width=1, is_cross=False, enable_helix=False, is_spec_dec_tree=False,
                    is_spec_dec_dynamic_tree=False, kv_cache_params=SimpleNamespace(use_cache=True),
                    max_seq_len=64)  # fmt: skip
    for key, value in eligible.items():
        setattr(meta, key, value)
    forward_args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.generation_only,
        is_fused_qkv=True,
        update_kv_cache=True,
    )
    draft_meta = SimpleNamespace(**vars(meta))
    draft_meta.kv_cache_manager = manager
    q = torch.empty((rows, 1), dtype=torch.bfloat16)
    attn = _Attn(num_heads=20, num_kv_heads=20, head_dim=128, layer_idx=1, is_mla_enable=False,
                 position_embedding_type=int(PositionEmbeddingType.learned_absolute))  # fmt: skip
    library = lib.SamplingSharedPrefixFmha(attn)
    assert library._is_supported(q, None, None, draft_meta, forward_args)
    # The target manager in place of the draft one: the plan describes the target step.
    assert not library._is_supported(q, None, None, meta, forward_args)
    # A draft layout other than the planned one.
    manager.get_layer_page_index_scale = lambda layer_idx: 2
    assert not library._is_supported(q, None, None, draft_meta, forward_args)
    # No draft plan: the draft layer takes the regular kernel.
    meta, state, manager = planned(None, is_cuda_graph=False)
    for key, value in eligible.items():
        setattr(meta, key, value)
    draft_meta = SimpleNamespace(**vars(meta))
    draft_meta.kv_cache_manager = draft_manager(host)
    assert not library._is_supported(q, None, None, draft_meta, forward_args)


@needs_kernel
def test_draft_plan_follows_the_step_and_the_draft_block_table_width(monkeypatch):
    """A step that plans no draft layer drops the previous step's draft plan, and the draft step
    buffers are sized from the draft manager's block table, not the target's."""
    monkeypatch.setattr(lib, "_kernel_backend", lambda *args, **kwargs: "triton")
    tpb, q_len = 4, 4
    host = torch.zeros(1, 2, 2, 4, dtype=torch.int32)
    host[0, :, 0, :] = torch.tensor([[5, 6, 10, 11], [5, 6, 7, 12]])

    def draft_manager(width):
        table = torch.zeros(1, 2, 2, width, dtype=torch.int32)
        table[0, :, 0, :4] = host[0, :, 0, :]
        return _Manager(
            layer_offsets={1: 0},
            kv_factor=2,
            max_beam_width=1,
            index_mapper=SimpleNamespace(get_index=lambda rid: 2 - rid),
            layer_to_pool_mapping_dict={0: 0},
            get_layer_page_index_scale=lambda layer_idx: 4,
            get_buffers=lambda layer, kv_layout: torch.empty(
                (512, 2, 20, tpb, 128), dtype=torch.bfloat16, device="meta"
            ),
            tokens_per_block=tpb,
            host_kv_cache_block_offsets=table,
        )

    caches = {}
    meta = _planner_meta(host, [1, 2], {1: 0, 2: 1}, [12, 14], tpb, q_len=q_len, caches=caches)
    meta.draft_kv_cache_manager = draft_manager(4)
    lib._plan_sampling_step(meta)
    state = caches[lib.SAMPLING_KEY]
    assert lib.has_draft_plan(meta) and state.draft_buffers.max_pages == 4

    # A draft manager with a wider block table: the buffers are built again at that width.
    meta.draft_kv_cache_manager = draft_manager(6)
    lib._plan_sampling_step(meta)
    assert lib.has_draft_plan(meta) and state.draft_buffers.max_pages == 6

    # A step declined before any planning leaves no draft plan behind.
    declined = SimpleNamespace(**vars(meta))
    declined.beam_width = 4
    lib.plan_step(declined)
    assert not lib.has_draft_plan(declined)
    assert lib.SamplingSharedPrefixFmha.selection_cache_key(declined) == (False, False)


@needs_kernel
def test_planner_reads_kv_manager_v2_block_table():
    """V2 keeps base page indices by request slot; the planner rescales them to the pages of the
    layer's ``get_buffers`` view and uploads the grouping to the step buffers."""
    tpb, q_len, index_scale, kv_factor = 4, 4, 4, 2
    # Base page indices per request slot; slot order differs from batch order.
    slot_tables = {3: [5, 6, 10, 11], 0: [5, 6, 7, 12], 1: [20, 21, 22, 23]}
    request_ids = [101, 102, 103]  # batch order -> slots 3, 0, 1
    slot_of = {101: 3, 102: 0, 103: 1}
    host = torch.zeros(1, 4, 2, 4, dtype=torch.int32)
    for slot, table in slot_tables.items():
        host[0, slot, 0, :] = torch.tensor(table)
    caches = {}
    meta = _planner_meta(host, request_ids, slot_of, [12, 14, 13], tpb, q_len=q_len, caches=caches,
                         index_scale=index_scale, kv_factor=kv_factor)  # fmt: skip
    lib._plan_sampling_step(meta)
    state = caches[lib.SAMPLING_KEY]
    assert state.plan is not None
    grouping = state.plan.grouping
    pages_per_base = index_scale // kv_factor
    # Rows 0 and 1 share two base pages; row 2 stands alone.
    assert grouping.is_identity
    assert grouping.qo_indptr.tolist()[:3] == [0, 2 * q_len, 3 * q_len]
    assert grouping.prefix_indices.tolist()[:2] == [5 * pages_per_base, 6 * pages_per_base]
    torch.cuda.synchronize()
    buffers = state.buffers
    assert buffers.perm.tolist() == [0, 1, 2]
    assert buffers.shared.tolist() == [2, 2, 0]
    assert buffers.empty.tolist() == [False, False, True]


@needs_kernel
@pytest.mark.parametrize("new_request_ids", [True, False], ids=["new_requests", "same_requests"])
def test_planner_follows_new_pages_in_recycled_slots(new_request_ids):
    """Rows whose slots, first pages and lengths stay the same but whose shared pages change get a new
    grouping: new requests in recycled slots (``new_requests``), or the same requests with their pages
    released and allocated again (``same_requests``, e.g. preemption). The plan must match one built
    from scratch for the new tables."""
    tpb, q_len = 4, 4
    host = torch.zeros(1, 2, 2, 4, dtype=torch.int32)

    def meta(request_ids, slot_of, caches):
        # 12 tokens: the step's tokens are positions 8-11 (page 2); pages 0-1 may be shared.
        return _planner_meta(host, request_ids, slot_of, [12, 12], tpb, q_len=q_len,
                             caches=caches, index_scale=1, kv_factor=1)  # fmt: skip

    host[0, 0, 0, :3] = torch.tensor([5, 6, 7])
    host[0, 1, 0, :3] = torch.tensor([5, 6, 8])
    caches = {}
    lib._plan_sampling_step(meta([101, 102], {101: 0, 102: 1}, caches))
    assert caches[lib.SAMPLING_KEY].plan.grouping.prefix_indices.tolist()[:2] == [5, 6]

    # The slots are reused; the first prompt page hits the reuse cache, the second is new.
    host[0, 0, 0, :3] = torch.tensor([5, 9, 30])
    host[0, 1, 0, :3] = torch.tensor([5, 9, 31])
    request_ids = [201, 202] if new_request_ids else [101, 102]
    slot_of = dict(zip(request_ids, (0, 1)))
    lib._plan_sampling_step(meta(request_ids, slot_of, caches))
    state = caches[lib.SAMPLING_KEY]
    fresh_caches = {}
    lib._plan_sampling_step(meta(request_ids, slot_of, fresh_caches))
    fresh = fresh_caches[lib.SAMPLING_KEY].plan.grouping
    assert state.plan.grouping.prefix_indices.tolist()[:2] == [5, 9]
    assert state.plan.grouping.prefix_indices.tolist() == fresh.prefix_indices.tolist()

    # Entries past a row's last page were never read: changing them keeps the grouping.
    version = state.grouping.version
    host[0, 0, 0, 3] = 40
    lib._plan_sampling_step(meta(request_ids, slot_of, caches))
    assert state.grouping.version == version

    # New requests in the same slots, with every block-table entry and length unchanged: the
    # grouping is rebuilt from their tables, while the same requests keep it.
    lib._plan_sampling_step(meta(request_ids, slot_of, caches))
    assert state.grouping.version == version
    newer_ids = [301, 302]
    lib._plan_sampling_step(meta(newer_ids, dict(zip(newer_ids, (0, 1))), caches))
    assert state.grouping.version != version
    assert state.plan.grouping.prefix_indices.tolist() == fresh.prefix_indices.tolist()


@needs_kernel
def test_planner_declines_short_drafts_and_eager_batches_without_sharing(monkeypatch):
    tpb = 4
    host = torch.zeros(1, 3, 2, 4, dtype=torch.int32)
    host[0, 0, 0, :] = torch.tensor([1, 2, 3, 4])
    host[0, 1, 0, :] = torch.tensor([5, 6, 7, 8])
    host[0, 2, 0, :] = torch.tensor([9, 10, 11, 12])
    ids, slots = [1, 2, 3], {1: 0, 2: 1, 3: 2}
    # Fewer query tokens per row than MIN_Q_LEN.
    caches = {}
    lib._plan_sampling_step(_planner_meta(host, ids, slots, [12] * 3, tpb, q_len=lib.MIN_Q_LEN - 1,
                                          caches=caches))  # fmt: skip
    assert lib.SAMPLING_KEY not in caches
    # No two rows share a page: an eager batch is declined, a CUDA graph batch is planned.
    caches = {}
    lib._plan_sampling_step(_planner_meta(host, ids, slots, [12] * 3, tpb, q_len=4, caches=caches))
    assert caches[lib.SAMPLING_KEY].plan is None
    caches = {}
    lib._plan_sampling_step(_planner_meta(host, ids, slots, [12] * 3, tpb, q_len=4, caches=caches,
                                          is_cuda_graph=True))  # fmt: skip
    plan = caches[lib.SAMPLING_KEY].plan
    assert plan is not None and plan.grouping.num_sharing == 0
    assert plan.grouping.prefix_empty.all()


def _step_tables(prompts, children, private_pages, first_private, gen_lens, tpb):
    """Block tables and KV lengths of ``children`` samples per prompt.

    ``prompts`` lists (first page, prompt length) per prompt; the full prompt
    pages are shared, everything after them is private to the child.
    """
    tables, kv_lens = [], []
    next_page = first_private
    for (first, prompt_len), count in zip(prompts, children):
        full = prompt_len // tpb
        for child in range(count):
            kv_len = prompt_len + gen_lens[len(kv_lens) % len(gen_lens)] + child % 3
            num_blocks = (kv_len + tpb - 1) // tpb
            private = list(range(next_page, next_page + num_blocks - full))
            next_page += private_pages
            tables.append(list(range(first, first + full)) + private)
            kv_lens.append(kv_len)
    return tables, kv_lens


class _Attn(SimpleNamespace):  # weak-referenceable, like the real attention layers
    def out_head_size(self, is_gen_only):
        return self.head_dim


@needs_kernel
def test_library_cuda_graph_replay_matches_eager_across_steps(monkeypatch):
    """Capture one CUDA graph around the library's generation call of a layer (``run_generation``:
    per-step tail tables, K/V write, FA4 prefix, tail and merge) and replay it over steps whose
    plans differ: tails that grow inside a page and across a page boundary, fewer and smaller
    groups, surplus sharing groups, a batch without any sharing, and padded dummy rows.

    Each replay must equal an eager call on the same planned buffers bit for bit (the graph reads
    the refreshed tables, not the captured ones), write the step's K/V like it, and match a dense
    float32 reference over each row's whole page table."""
    from tensorrt_llm.functional import PositionEmbeddingType

    monkeypatch.setenv(lib.MAX_GROUPS_ENV, "3")
    device = torch.device("cuda")
    num_heads, num_kv_heads, head_dim, q_len = 20, 20, 128, 4
    tpb, rows, num_pages, max_blocks = 16, 12, 160, 12
    sm_scale = 1.0 / math.sqrt(head_dim)
    gen = torch.Generator(device=device).manual_seed(11)
    pool = torch.randn(num_pages, 2, num_kv_heads, tpb, head_dim, generator=gen, device=device)
    pool = pool.bfloat16()
    eager_pool = pool.clone()

    # Prompt pages 0-29; private pages from 40 on, 8 per row.
    steps = []
    # 1. Three prompts x four children with ragged prompts and tails.
    steps.append(_step_tables([(0, 70), (10, 37), (20, 100)], [4, 4, 4], 8, 40, [5, 7], tpb))
    # 2. Same rows, every tail one token longer (same pages).
    steps.append((steps[0][0], [n + 1 for n in steps[0][1]]))
    # 3. Tails across a page boundary.
    steps.append(_step_tables([(0, 70), (10, 37), (20, 100)], [4, 4, 4], 8, 40, [16, 18], tpb))
    # 4. Fewer, smaller groups: 2 x 3 children, the rest unrelated prompts.
    tables, kv_lens = _step_tables([(0, 70), (20, 100)], [3, 3], 8, 40, [9], tpb)
    for r in range(6):
        tables.append([30 + r] + list(range(100 + 8 * r, 104 + 8 * r)))
        kv_lens.append(44 + r)
    steps.append((tables, kv_lens))
    # 5. Four sharing groups for three group slots: the smallest saving is demoted (a tie goes
    # to the lower first page, so the group of the prompt at page 26 joins the placeholder).
    steps.append(
        _step_tables([(0, 70), (10, 37), (20, 100), (26, 40)], [3, 3, 3, 3], 8, 40, [6], tpb)
    )
    # 6. No sharing at all.
    steps.append(
        ([[30 + r, 100 + 4 * r, 101 + 4 * r] for r in range(rows)], [37 + r for r in range(rows)])
    )
    # 7. Two real groups and padded dummy rows that all map one page.
    tables, kv_lens = _step_tables([(0, 70), (10, 37)], [4, 4], 8, 40, [6], tpb)
    for _ in range(4):
        tables.append([150])
        kv_lens.append(q_len)
    steps.append((tables, kv_lens))
    # (sharing groups, rows without a shared prefix) of every step.
    expected_groups = [(3, 0), (3, 0), (3, 0), (2, 6), (3, 3), (0, 12), (2, 4)]

    # Fixed-address step inputs, refreshed per step like the metadata of a captured batch size.
    offsets = torch.zeros(1, rows, 2, max_blocks, dtype=torch.int32, device=device)
    kv_lens_device = torch.zeros(rows, dtype=torch.int32, device=device)
    width = (num_heads + 2 * num_kv_heads) * head_dim
    qkv_static = torch.zeros(rows * q_len, width, dtype=torch.bfloat16, device=device)
    out_static = torch.zeros(
        rows * q_len, num_heads * head_dim, dtype=torch.bfloat16, device=device
    )
    caches = {}
    attn = _Attn(
        num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim, layer_idx=0,
        q_scaling=1.0, is_mla_enable=False,
        position_embedding_type=int(PositionEmbeddingType.learned_absolute), rotary_cos_sin=None,
    )  # fmt: skip
    # One manager for every step, as in a real run; ``pool_of`` picks the pool its view returns.
    pool_of = {"pool": pool}
    manager = _Manager(
        layer_offsets={0: 0},
        kv_factor=2,
        max_beam_width=1,
        index_mapper=SimpleNamespace(get_index=lambda rid: rid - 1),  # ids start at 1
        layer_to_pool_mapping_dict={0: 0},
        get_layer_page_index_scale=lambda layer_idx: 2,
        get_buffers=lambda layer, kv_layout: pool_of["pool"],
    )
    graph_lib = lib.SamplingSharedPrefixFmha(attn)
    eager_lib = lib.SamplingSharedPrefixFmha(attn)
    graph = None
    for step, (tables, kv_lens) in enumerate(steps):
        assert len(tables) == rows
        host = torch.zeros(1, rows, 2, max_blocks, dtype=torch.int32)
        for r, table in enumerate(tables):
            host[0, r, 0, : len(table)] = torch.tensor(table)
        offsets.copy_(host * 2)  # device entries: pool-view page times the KV factor
        kv_lens_device.copy_(torch.tensor(kv_lens, dtype=torch.int32))
        meta = SimpleNamespace(
            fmha_plan_caches=caches,
            kv_cache_manager=manager,
            request_ids=list(range(1, rows + 1)),  # 0 is the attention-DP dummy id
            host_kv_cache_block_offsets=host,
            kv_cache_block_offsets=offsets,
            kv_lens_runtime=torch.tensor(kv_lens),
            kv_lens_cuda_runtime=kv_lens_device,
            tokens_per_block=tpb,
            num_generations=rows,
            num_contexts=0,
            num_tokens=rows * q_len,
            seq_lens=torch.full((rows,), q_len, dtype=torch.int32),
            is_cuda_graph=True,
            max_num_heads_per_kv=1,
        )
        lib._plan_sampling_step(meta)
        state = caches[lib.SAMPLING_KEY]
        assert state.plan is not None
        grouping = state.plan.grouping
        assert (grouping.num_sharing, grouping.num_placeholder_rows) == expected_groups[step]
        assert grouping.num_groups == state.buffers.num_groups == 4

        qkv = torch.randn(rows * q_len, width, generator=gen, device=device).bfloat16()
        dummy_rows = [r for r in range(rows) if tables[r] == [150]]
        for r in dummy_rows:
            # Padding rows repeat one request: identical inputs, the same KV slots.
            qkv[r * q_len : (r + 1) * q_len] = qkv[
                dummy_rows[0] * q_len : (dummy_rows[0] + 1) * q_len
            ]

        def params(qkv_in, out):
            return SimpleNamespace(qkv_input=qkv_in, attn=attn, meta=meta, num_tokens=rows * q_len,
                                   output=out)  # fmt: skip

        # The eager call works on a copy of the pool (its layer view is fetched again).
        eager_pool.copy_(pool)
        eager_out = torch.zeros_like(out_static)
        pool_of["pool"] = eager_pool
        eager_lib._pool_views.clear()
        eager_lib.run_generation(params(qkv.clone(), eager_out))
        pool_of["pool"] = pool
        qkv_static.copy_(qkv)
        if graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_lib.run_generation(params(qkv_static, out_static))
        graph.replay()
        torch.cuda.synchronize()

        assert torch.equal(out_static, eager_out), f"step {step}: replay differs from eager"
        assert torch.equal(pool, eager_pool), f"step {step}: replay wrote different K/V"
        q = qkv[:, : num_heads * head_dim].view(rows * q_len, num_heads, head_dim)
        out = out_static.view(rows * q_len, num_heads, head_dim)
        for r in range(rows):
            if r in dummy_rows:
                continue
            pages = torch.tensor(tables[r], device=device)
            kv = pool[pages].permute(0, 3, 1, 2, 4).reshape(-1, 2, num_kv_heads, head_dim)
            for j in range(q_len):
                visible = kv[: kv_lens[r] - q_len + j + 1].float()
                qr = q[r * q_len + j].float().view(num_kv_heads, -1, head_dim)
                scores = torch.einsum("kgd,tkd->kgt", qr, visible[:, 0]) * sm_scale
                expected = torch.einsum(
                    "kgt,tkd->kgd", torch.softmax(scores, dim=-1), visible[:, 1]
                ).reshape(num_heads, head_dim)
                torch.testing.assert_close(out[r * q_len + j].float(), expected, atol=2e-2,
                                           rtol=2e-2, msg=f"step {step} row {r} token {j}")  # fmt: skip


# --------------------------------------------------------------------------- #
# Shared-prefix kernels: FlashAttention-4 and Triton
# --------------------------------------------------------------------------- #
def _spec_case(num_heads, num_kv_heads, head_dim, q_len, shuffled, placeholder_rows, seed,
               overshoot, massive=False, prefix_pages=4, max_cached=90):  # fmt: skip
    """Tables, tensors and float64 reference of one speculative step: 3 groups of 5 rows sharing 4
    pages each, plus ``placeholder_rows`` rows without a shared prefix.

    ``cached[r]`` private tokens precede the step's ``q_len`` tokens. With ``overshoot`` the host page
    table of every row is one page longer than the device length needs, as under the overlap
    scheduler.
    """
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(seed)
    tpb, groups, per_group = 32, 3, 5
    sharing_rows = groups * per_group
    rows = sharing_rows + placeholder_rows
    # Tail lengths hitting page boundaries (-q_len, -1, 0, +1 around multiples of tpb) and random ones.
    special = [tpb - q_len, tpb - 1, tpb, tpb + 1, 2 * tpb - q_len, 0, 1]
    cached = [
        special[r % len(special)]
        if r % 2 == 0
        else int(torch.randint(0, max_cached, (1,), generator=gen))
        for r in range(rows)
    ]
    cached = [max(c, 0) if r < sharing_rows else max(c, 0) + 70 for r, c in enumerate(cached)]
    need = [(c + q_len + tpb - 1) // tpb for c in cached]
    blocks = [n + (1 if overshoot else 0) for n in need]
    num_pages = groups * prefix_pages + 1 + sum(blocks)
    dgen = torch.Generator(device=device).manual_seed(seed)
    pool = (
        0.7 * torch.randn(num_pages, 2, num_kv_heads, tpb, head_dim, generator=dgen, device=device)
    ).bfloat16()
    ntok = rows * q_len
    q = torch.randn(ntok, num_heads, head_dim, generator=dgen, device=device).bfloat16()
    k = torch.randn(ntok, num_kv_heads, head_dim, generator=dgen, device=device).bfloat16()
    v = torch.randn(ntok, num_kv_heads, head_dim, generator=dgen, device=device).bfloat16()
    perm = torch.randperm(rows, generator=gen) if shuffled else torch.arange(rows)
    placeholder_page = groups * prefix_pages
    page, own = placeholder_page + 1, []
    for b in blocks:
        own.append(list(range(page, page + b)))
        page += b
    if massive:
        # Massive activations as in real models: large keys of one sign and queries of either sign per head,
        # so odd heads have every logit hugely negative and even heads random-signed.
        pool[:, 0] = (pool[:, 0].float().abs() * 600.0).bfloat16()
        sign = torch.where(torch.arange(num_heads, device=device) % 2 == 1, -1.0, 1.0)[
            None, :, None
        ]
        q = (q.float().abs() * 80.0 * sign).bfloat16()
        q[:, ::2] = (torch.randn(q[:, ::2].shape, generator=dgen, device=device) * 80.0).bfloat16()
        k = (k.float().abs() * 600.0).bfloat16()
    qo = [g * per_group * q_len for g in range(groups + 1)] + [
        (rows if placeholder_rows else groups * per_group) * q_len
    ]
    grouping = SimpleNamespace(
        num_groups=groups + 1,
        qo_indptr=np.array(qo, dtype=np.int32),
        prefix_indptr=np.array(
            [g * prefix_pages for g in range(groups + 1)] + [groups * prefix_pages + 1], np.int32
        ),
        prefix_indices=np.array(list(range(groups * prefix_pages)) + [placeholder_page], np.int32),
        prefix_last_page_len=np.array([tpb] * groups + [1], np.int32),
    )
    empty = [False] * sharing_rows + [True] * placeholder_rows
    # Dense reference in float64 on the pre-step pool.
    pf, gs = pool.double(), num_heads // num_kv_heads
    ref = torch.zeros(ntok, num_heads, head_dim, dtype=torch.float64, device=device)
    for i in range(rows):
        b = int(perm[i])
        segs = []
        if i < sharing_rows:
            g = i // per_group
            segs.append(
                pf[g * prefix_pages : (g + 1) * prefix_pages]
                .permute(1, 2, 0, 3, 4)
                .reshape(2, num_kv_heads, -1, head_dim)
            )
        for j, p in enumerate(own[i]):
            n = min(tpb, cached[i] - j * tpb)
            if n > 0:
                segs.append(pf[p, :, :, :n, :])
        kv = torch.cat(segs, dim=2)
        for t in range(q_len):
            keys = torch.cat([kv[0], k[b * q_len : b * q_len + t + 1].double().permute(1, 0, 2)], 1)
            vals = torch.cat([kv[1], v[b * q_len : b * q_len + t + 1].double().permute(1, 0, 2)], 1)
            qh = q[b * q_len + t].double().view(num_kv_heads, gs, head_dim)
            probs = torch.softmax(torch.einsum("hgd,htd->hgt", qh, keys) / math.sqrt(head_dim), -1)
            ref[b * q_len + t] = torch.einsum("hgt,htd->hgd", probs, vals).reshape(
                num_heads, head_dim
            )
    return dict(
        pool=pool, q=q, k=k, v=v, ref=ref, grouping=grouping, rows=rows, cached=cached, own=own,
        tpb=tpb, per_group=per_group, prefix_pages=prefix_pages, ntok=ntok,
        sharing_rows=sharing_rows, perm=perm.to(device, torch.int64),
        empty=torch.tensor(empty, device=device),
    )  # fmt: skip


def _make_prefix(case, num_heads, head_dim, q_len, splits=1, backend="fa4"):
    from tensorrt_llm._torch.attention.backends.fmha.shared_prefix_fa4 import prefix_request_tables

    Fa4Prefix, _ = _backend_classes(backend)
    groups = case["grouping"].num_groups
    requests = Fa4Prefix.num_requests_for(groups + 1, case["ntok"], q_len) * splits
    max_pages = max(8, case["prefix_pages"])
    prefix = Fa4Prefix(case["ntok"], num_heads, head_dim, q_len, requests, max_pages,
                       torch.bfloat16, torch.device("cuda"), case["tpb"], splits=splits)  # fmt: skip
    tables = prefix_request_tables(
        case["grouping"], case["tpb"], prefix.chunk_tokens, requests, max_pages, splits=splits
    )
    for dst, host in zip(prefix.table_arrays(), tables):
        dst.copy_(torch.from_numpy(host))
    return prefix


def _make_tail(case, num_heads, head_dim, q_len, kv_factor=2, splits=1, backend="fa4"):
    """The tail of a case (``Fa4Tail`` or ``TritonTail``) with its step tables built from a device
    block-offset table (batch order, ``kv_factor`` entries per pool-view page, a row's shared pages
    first)."""
    _, Fa4Tail = _backend_classes(backend)
    device = torch.device("cuda")
    rows, tpb, prefix_pages = case["rows"], case["tpb"], case["prefix_pages"]
    perm = case["perm"].tolist()
    max_blocks = max(64, prefix_pages + max(len(own) for own in case["own"]) + 2)
    offsets = torch.full((rows, max_blocks), -7, dtype=torch.int32)
    shared, kv_lens = [], [0] * rows
    for i in range(rows):
        b = perm[i]
        sharing = i < case["sharing_rows"]
        g = i // case["per_group"]
        pages = (list(range(g * prefix_pages, (g + 1) * prefix_pages)) if sharing else []) + case[
            "own"
        ][i]
        offsets[b, : len(pages)] = torch.tensor(pages, dtype=torch.int32) * kv_factor
        shared.append(prefix_pages if sharing else 0)
        kv_lens[b] = shared[-1] * tpb + case["cached"][i] + q_len
    tail = Fa4Tail(
        rows, q_len, num_heads, head_dim, max_blocks, torch.bfloat16, device, splits=splits
    )
    tail.build_tables(
        offsets.to(device),
        case["perm"],
        torch.tensor(shared, dtype=torch.int32, device=device),
        torch.tensor(kv_lens, dtype=torch.int32, device=device),
        kv_factor,
        tpb,
    )
    torch.cuda.synchronize()
    for i in range(rows):
        b = perm[i]
        own = case["own"][i]
        assert tail.table[b, : len(own)].tolist() == own
        assert int(tail.tail_lens[b]) == case["cached"][i] + q_len
    return tail


def _run(case, pool, q, k, v, out, prefix, tail, head_dim):
    from tensorrt_llm._torch.attention.backends.fmha.shared_prefix_fa4 import (
        fa4_shared_prefix_attention,
    )

    fa4_shared_prefix_attention(pool, q, k, v, out, perm=case["perm"], prefix_empty=case["empty"],
                           prefix=prefix, tail=tail, sm_scale=1.0 / math.sqrt(head_dim))  # fmt: skip


# (backend, prefix runs, tail runs, minimum split tokens). The Triton tail has no split-KV.
_SPLIT_CASES = [
    (backend, prefix_splits, tail_splits, min_split_tokens)
    for backend in BACKENDS
    for prefix_splits, tail_splits, min_split_tokens in [
        (1, 1, 512),
        (3, 1, 32),
        (1, 4, 32),
        (8, 16, 32),
    ]
    if backend != "triton" or tail_splits == 1
]


# Pre-merge cells cover every shape tuple (GQA/MHA, massive activations,
# placeholder rows, overshoot) and every split configuration.
PRE_MERGE_CELLS = {
    "test_shared_prefix_attention_matches_dense_and_writes_kv": [
        dict(num_heads=28, num_kv_heads=4, q_len=9, massive=False, prefix_splits=1, tail_splits=1),
        dict(num_heads=28, num_kv_heads=4, q_len=9, massive=False, prefix_splits=8, tail_splits=16),
        dict(num_heads=28, num_kv_heads=4, q_len=9, massive=True, prefix_splits=3, tail_splits=1),
        dict(num_heads=20, num_kv_heads=20, q_len=4, massive=False, prefix_splits=1, tail_splits=4),
        dict(num_heads=20, num_kv_heads=20, q_len=9, massive=False, prefix_splits=1, tail_splits=1),
        dict(
            num_heads=20, num_kv_heads=20, q_len=9, massive=False, prefix_splits=8, tail_splits=16
        ),
    ],
}


@needs_kernel
@pytest.mark.parametrize(
    "num_heads,num_kv_heads,head_dim,q_len,shuffled,placeholder_rows,overshoot,massive",
    [
        (28, 4, 128, 9, True, 2, True, False),
        (28, 4, 128, 9, True, 2, True, True),
        (20, 20, 128, 4, False, 0, False, False),
        (20, 20, 128, 9, True, 2, False, False),
        (20, 20, 64, 9, True, 2, False, False),
    ],
)
@pytest.mark.parametrize("backend,prefix_splits,tail_splits,min_split_tokens", _SPLIT_CASES)
def test_shared_prefix_attention_matches_dense_and_writes_kv(
    backend, num_heads, num_kv_heads, head_dim, q_len, shuffled, placeholder_rows, overshoot,
    massive, prefix_splits, tail_splits, min_split_tokens, monkeypatch,
):  # fmt: skip
    """The kernels (FlashAttention-4, or Triton, whose tail has no split-KV) for the shared pages
    (whole, or split into runs, some empty: 4 shared pages split 8 ways) and the private pages + their
    merge against the float64 reference (also with massive activations), and the step's K/V written at
    cached + j."""
    from tensorrt_llm._torch.attention.backends.fmha import flash_attn4_kernels as fa4_kernels

    _require_backend(backend)
    # One page (32 tokens) per run/chunk at least: the 4 shared pages really split.
    monkeypatch.setattr(fa4_kernels, "MIN_SPLIT_TOKENS", min_split_tokens)
    for seed in range(2):
        case = _spec_case(num_heads, num_kv_heads, head_dim, q_len, shuffled, placeholder_rows,
                          seed, overshoot, massive=massive)  # fmt: skip
        prefix = _make_prefix(
            case, num_heads, head_dim, q_len, splits=prefix_splits, backend=backend
        )
        tail = _make_tail(case, num_heads, head_dim, q_len, splits=tail_splits, backend=backend)
        pool = case["pool"]
        before = pool.clone()
        out = torch.empty_like(case["q"])
        _run(case, pool, case["q"], case["k"], case["v"], out, prefix, tail, head_dim)
        torch.cuda.synchronize()
        ref = case["ref"]
        if massive:
            head_max = ref.abs().amax(-1)
            err = (out.double() - ref).abs().amax(-1)
            assert not bool(((out.abs().amax(-1) == 0) & (head_max > 1e-3)).any()), "zero head"
            assert float((err / head_max.clamp(min=1e-3)).max()) < 2.5e-2
        else:
            err = (out.double() - ref).abs().amax() / ref.abs().amax()
            assert float(err) < 2e-2, f"seed {seed}: rel err {float(err)}"
        expect = before.clone()
        for i in range(case["rows"]):
            b = int(case["perm"][i])
            for j in range(q_len):
                pos = case["cached"][i] + j
                page = case["own"][i][pos // case["tpb"]]
                expect[page, 0, :, pos % case["tpb"]] = case["k"][b * q_len + j]
                expect[page, 1, :, pos % case["tpb"]] = case["v"][b * q_len + j]
        assert torch.equal(pool, expect)


@needs_kernel
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("prefix_splits", [1, 4])
def test_shared_prefix_attention_matches_dense_at_long_context(backend, prefix_splits):
    """Epic-sized shapes (20 MHA heads of size 128, 9 query tokens): 4,096 shared tokens per group
    and private tails up to 2,000 tokens, whole or with the prefix cut into 4 runs, against the
    float64 reference."""
    _require_backend(backend)
    num_heads, head_dim, q_len = 20, 128, 9
    case = _spec_case(num_heads, num_heads, head_dim, q_len, True, 2, 3, False,
                      prefix_pages=128, max_cached=2000)  # fmt: skip
    prefix = _make_prefix(case, num_heads, head_dim, q_len, splits=prefix_splits, backend=backend)
    tail = _make_tail(case, num_heads, head_dim, q_len, backend=backend)
    out = torch.empty_like(case["q"])
    _run(case, case["pool"], case["q"], case["k"], case["v"], out, prefix, tail, head_dim)
    torch.cuda.synchronize()
    err = (out.double() - case["ref"]).abs().amax() / case["ref"].abs().amax()
    assert float(err) < 2e-2, f"rel err {float(err)}"


@needs_kernel
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("q_len", [9])
def test_shared_prefix_attention_graph_replay_is_bit_exact(backend, q_len):
    """One CUDA graph of a layer, replayed on new inputs, equals eager calls on the same buffers bit
    for bit."""
    _require_backend(backend)
    device = torch.device("cuda")
    num_heads, num_kv_heads, head_dim = 20, 20, 128
    case = _spec_case(num_heads, num_kv_heads, head_dim, q_len, True, 2, 7, True)
    prefix = _make_prefix(case, num_heads, head_dim, q_len, backend=backend)
    tail = _make_tail(case, num_heads, head_dim, q_len, backend=backend)
    q, k, v = case["q"].clone(), case["k"].clone(), case["v"].clone()
    pool = case["pool"].clone()
    out_graph = torch.zeros_like(q)
    _run(case, pool, q, k, v, out_graph, prefix, tail, head_dim)  # warm up / compile
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(case, pool, q, k, v, out_graph, prefix, tail, head_dim)
    gen = torch.Generator(device=device).manual_seed(11)
    for _ in range(3):
        q.copy_(torch.randn(q.shape, generator=gen, device=device).bfloat16())
        k.copy_(torch.randn(k.shape, generator=gen, device=device).bfloat16())
        v.copy_(torch.randn(v.shape, generator=gen, device=device).bfloat16())
        eager_pool = pool.clone()
        eager_out = torch.zeros_like(q)
        _run(case, eager_pool, q, k, v, eager_out, prefix, tail, head_dim)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_graph, eager_out)
        assert torch.equal(pool, eager_pool)


needs_triton_only = pytest.mark.skipif(
    not (_triton_available() and not _fa4_available()),
    reason="the draft layer shares the prompt on the Triton kernels, which this GPU does not select",
)


@needs_triton_only
def test_draft_layer_shared_prefix_matches_dense_with_a_separate_draft_manager():
    """A chained draft step (one query token per row) on a separate draft KV manager, whose page
    ids differ from the target's, matches a dense float32 reference: eager, in CUDA graph replay
    with growing KV lengths, and after the sharing groups change."""
    from tensorrt_llm.functional import PositionEmbeddingType

    dev = torch.device("cuda")
    heads = kv_heads = 20
    head_dim, tpb, target_q_len = 128, 32, 9
    groups, per_group = 2, 64
    rows = groups * per_group
    prefix, generated, private, max_blocks = 5312, 1000, 40, 220
    sm_scale = 1.0 / math.sqrt(head_dim)
    gen = torch.Generator(device=dev).manual_seed(5)

    prefix_pages = prefix // tpb
    total_pages = groups * prefix_pages + rows * private + 16
    pool = torch.randn(
        total_pages, 2, kv_heads, tpb, head_dim, generator=gen, device=dev
    ).bfloat16()
    tables, kv_target = [], []
    next_page = groups * prefix_pages
    for g in range(groups):
        for c in range(per_group):
            kv = prefix + generated + c % 3  # the target step's KV length, with its 9 tokens
            blocks = (kv + tpb - 1) // tpb
            shared = list(range(g * prefix_pages, (g + 1) * prefix_pages))
            tables.append(shared + list(range(next_page, next_page + blocks - prefix_pages)))
            next_page += private
            kv_target.append(kv)

    draft_shift = 7  # the draft manager keeps request r in slot (r + 7) % rows, not in slot r

    def block_offsets(page_tables, shift=0):
        host = torch.zeros(1, rows, 2, max_blocks, dtype=torch.int32)
        for r, t in enumerate(page_tables):
            host[0, (r + shift) % rows, 0, : len(t)] = torch.tensor(t)
        return host

    host = block_offsets(tables)
    offsets = (host * 2).to(dev)
    kv_dev = torch.tensor(kv_target, dtype=torch.int32, device=dev)
    # The draft manager has its own pool and its own page ids (a fixed shuffle of the target's).
    draft_pool = torch.randn(
        total_pages, 2, kv_heads, tpb, head_dim, generator=gen, device=dev
    ).bfloat16()
    shuffle = torch.randperm(total_pages, generator=torch.Generator().manual_seed(3))
    draft_tables = [[int(shuffle[x]) for x in t] for t in tables]
    draft_host = block_offsets(draft_tables, draft_shift)
    # The device table is in batch order (slot order only in the host table).
    draft_offsets = (block_offsets(draft_tables) * 2).to(dev)

    class Manager(SimpleNamespace):  # a subclass takes the weak reference the library keeps
        pass

    def make_manager(layer, buffers, host_offsets=None, shift=0):
        fields = dict(
            layer_offsets={layer: 0},
            kv_factor=2,
            max_beam_width=1,
            index_mapper=SimpleNamespace(get_index=lambda rid: (rid - 1 + shift) % rows),
            layer_to_pool_mapping_dict={0: 0},
            get_layer_page_index_scale=lambda li: 2,
            get_buffers=lambda layer_idx, kv_layout: buffers,
        )
        if host_offsets is not None:
            fields.update(tokens_per_block=tpb, host_kv_cache_block_offsets=host_offsets)
        return Manager(**fields)

    manager = make_manager(0, pool)
    draft_manager = make_manager(40, draft_pool, draft_host, draft_shift)
    caches = {}

    class Attn(SimpleNamespace):  # weak-referenced by the library, like the managers
        def out_head_size(self, is_gen_only):
            return self.head_dim

    attn = Attn(
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        layer_idx=40,
        q_scaling=1.0,
        is_mla_enable=False,
        position_embedding_type=int(PositionEmbeddingType.learned_absolute),
        rotary_cos_sin=None,
    )
    meta = SimpleNamespace(
        draft_kv_cache_manager=draft_manager,
        fmha_plan_caches=caches,
        kv_cache_manager=manager,
        request_ids=list(range(1, rows + 1)),
        host_kv_cache_block_offsets=host,
        kv_cache_block_offsets=offsets,
        kv_lens_runtime=torch.tensor(kv_target),
        kv_lens_cuda_runtime=kv_dev,
        tokens_per_block=tpb,
        num_generations=rows,
        num_contexts=0,
        num_tokens=rows * target_q_len,
        seq_lens=torch.full((rows,), target_q_len, dtype=torch.int32),
        is_cuda_graph=True,
        max_num_heads_per_kv=1,
    )
    lib._plan_sampling_step(meta)
    state = caches[lib.SAMPLING_KEY]
    assert state.plan is not None
    assert state.draft_buffers is not None and state.draft_manager_ref is not None
    assert state.draft_grouping.num_sharing == groups

    def assert_uploaded():
        """The device tables hold the draft grouping, so a stale grouping cannot pass unseen."""
        torch.cuda.synchronize()
        uploaded, grouping = state.draft_buffers, state.draft_grouping
        assert uploaded.perm.cpu().tolist() == grouping.perm.tolist()
        assert uploaded.shared.cpu().tolist() == grouping.shared_g.tolist()
        assert uploaded.empty.cpu().tolist() == grouping.prefix_empty.tolist()

    assert_uploaded()
    library = lib.SamplingSharedPrefixFmha(attn)
    draft_meta = SimpleNamespace(**vars(meta))
    draft_meta.kv_cache_manager = draft_manager
    draft_meta.kv_cache_block_offsets = draft_offsets
    draft_meta.host_kv_cache_block_offsets = draft_host
    width = (heads + 2 * kv_heads) * head_dim
    qkv = torch.zeros(rows, width, dtype=torch.bfloat16, device=dev)
    out = torch.zeros(rows, heads * head_dim, dtype=torch.bfloat16, device=dev)

    def params():
        return SimpleNamespace(
            qkv_input=qkv, attn=attn, meta=draft_meta, num_tokens=rows, output=out
        )

    def fresh_inputs():
        qkv.copy_(torch.randn(rows, width, generator=gen, device=dev).bfloat16())

    def max_error(kv_lens, page_tables):
        q = qkv[:, : heads * head_dim].view(rows, heads, head_dim)
        result = out.view(rows, heads, head_dim)
        worst = 0.0
        for r in sorted({*range(0, rows, 7), 1}):  # a spread of rows from both groups, and row 1
            pages = torch.tensor(page_tables[r], device=dev)
            # The step writes the new token's K and V (no RoPE here) into the last slot.
            slot_page, slot = page_tables[r][(kv_lens[r] - 1) // tpb], (kv_lens[r] - 1) % tpb
            k_cols = qkv[r, heads * head_dim : (heads + kv_heads) * head_dim]
            v_cols = qkv[r, (heads + kv_heads) * head_dim :]
            assert torch.equal(
                draft_pool[slot_page, 0, :, slot], k_cols.view(kv_heads, head_dim)
            ), f"row {r}: the new token's K was not written"
            assert torch.equal(
                draft_pool[slot_page, 1, :, slot], v_cols.view(kv_heads, head_dim)
            ), f"row {r}: the new token's V was not written"
            kv = draft_pool[pages].permute(0, 3, 1, 2, 4).reshape(-1, 2, kv_heads, head_dim)
            kv = kv[: kv_lens[r]].float()
            qr = q[r].float().view(kv_heads, -1, head_dim)
            scores = torch.einsum("kgd,tkd->kgt", qr, kv[:, 0]) * sm_scale
            expected = torch.einsum("kgt,tkd->kgd", torch.softmax(scores, -1), kv[:, 1])
            row_error = (result[r].float() - expected.reshape(heads, head_dim)).abs().max().item()
            assert math.isfinite(row_error), f"row {r} is not finite"
            worst = max(worst, row_error)
        return worst

    tolerance = 2e-2
    kv_draft = [k - 3 for k in kv_target]  # a chained draft step attends below the target step
    kv_dev.copy_(torch.tensor(kv_draft, dtype=torch.int32))
    fresh_inputs()
    library.run_generation(params())
    torch.cuda.synchronize()
    assert max_error(kv_draft, draft_tables) < tolerance, "eager draft step"

    graph = torch.cuda.CUDAGraph()
    fresh_inputs()
    with torch.cuda.graph(graph):
        library.run_generation(params())
    for step in range(1, 4):  # replay with growing KV lengths and fresh inputs
        kv_draft = [k - 3 + step for k in kv_target]
        kv_dev.copy_(torch.tensor(kv_draft, dtype=torch.int32))
        fresh_inputs()
        graph.replay()
        torch.cuda.synchronize()
        assert max_error(kv_draft, draft_tables) < tolerance, f"graph replay {step}"

    # The groups change: only the first group keeps a shared prompt; the other rows get unrelated
    # page orders, so they share nothing.
    rnd = np.random.default_rng(9)
    tables2 = [list(t) for t in tables]
    for r in range(per_group, rows):
        head = tables2[r][:prefix_pages]
        rnd.shuffle(head)
        tables2[r][:prefix_pages] = head
    draft_tables2 = [[int(shuffle[x]) for x in t] for t in tables2]
    host.copy_(block_offsets(tables2))
    draft_host.copy_(block_offsets(draft_tables2, draft_shift))
    offsets.copy_(host * 2)
    draft_offsets.copy_(block_offsets(draft_tables2) * 2)
    version = state.draft_grouping.version
    lib._plan_sampling_step(meta)
    assert state.draft_grouping.version != version  # the draft pages changed: regrouped
    assert state.draft_grouping.num_sharing >= 1
    assert_uploaded()
    kv_draft = [k - 3 + 5 for k in kv_target]
    kv_dev.copy_(torch.tensor(kv_draft, dtype=torch.int32))
    fresh_inputs()
    graph.replay()
    torch.cuda.synchronize()
    assert max_error(kv_draft, draft_tables2) < tolerance, "replay after the groups changed"

    # One row of the sharing group gets another leading draft page (distinct KV values; the target
    # tables are unchanged), so the draft step must read that row's own page and not the group's.
    spare = int(shuffle[total_pages - 1])
    draft_tables3 = [list(t) for t in draft_tables2]
    draft_tables3[1][0] = spare
    draft_host.copy_(block_offsets(draft_tables3, draft_shift))
    draft_offsets.copy_(block_offsets(draft_tables3) * 2)
    version = state.draft_grouping.version
    lib._plan_sampling_step(meta)
    assert state.draft_grouping.version != version  # a page before the step changed: regrouped
    assert state.draft_grouping.num_sharing >= 1
    assert not state.draft_grouping.shareable_rows[1]  # row 1 left the group
    assert_uploaded()
    kv_draft = [k - 3 + 6 for k in kv_target]
    kv_dev.copy_(torch.tensor(kv_draft, dtype=torch.int32))
    fresh_inputs()
    graph.replay()
    torch.cuda.synchronize()
    assert max_error(kv_draft, draft_tables3) < tolerance, "replay after a draft page changed"

    # Every row crossing a page boundary moves the grouping on without rebuilding it (the pages it
    # read are unchanged), and the uploaded tables stay those of the grouping.
    version = state.draft_grouping.version
    meta.kv_lens_runtime = torch.tensor([k + tpb for k in kv_target])
    lib._plan_sampling_step(meta)
    assert state.draft_grouping.version == version
    expected_private = [(k + tpb - target_q_len) // tpb for k in kv_target]
    assert state.draft_grouping.private_from.tolist() == expected_private
    assert_uploaded()


@pytest.mark.cpu_only
def test_fa4_prefix_splits_follow_the_grid():
    from tensorrt_llm._torch.attention.backends.fmha.shared_prefix_fa4 import fa4_prefix_splits

    assert fa4_prefix_splits(120, 9, 28, 4, 132) == 1  # 60 tiles x 4 KV heads
    assert fa4_prefix_splits(60, 4, 28, 4, 132) == 3  # 14 tiles x 4 KV heads
    assert fa4_prefix_splits(4, 9, 28, 4, 132) == 8  # 2 tiles x 4 KV heads, capped
    assert fa4_prefix_splits(4, 9, 20, 20, 132) == 7  # MHA: 1 tile x 20 heads


@pytest.mark.cpu_only
def test_triton_prefix_splits_follow_the_grid():
    from tensorrt_llm._torch.attention.backends.fmha import shared_prefix_triton as triton_lib

    assert triton_lib.triton_prefix_splits(4, 28, 132) == triton_lib.MAX_PREFIX_SPLITS  # idle SMs
    assert triton_lib.triton_prefix_splits(120, 28, 132) == 1  # enough programs already
    assert triton_lib.triton_prefix_splits(30, 28, 132) == 2


# --------------------------------------------------------------------------- #
# End to end: EAGLE-3 n-sampling
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _accepted_drafts():
    """Counts the draft tokens the speculative worker accepts.

    ``LLM.get_stats`` returns nothing for this configuration, so the executor's per-iteration
    stats are read as they are produced; the executor must run in this process
    (``TLLM_WORKER_USE_SINGLE_PROCESS=1``).
    """
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    counts = {"accepted": 0, "requests": 0}
    original = PyExecutor._update_iter_stats

    def update(self, stats, *args, **kwargs):
        result = original(self, stats, *args, **kwargs)
        spec = getattr(stats, "specdec_stats", None)
        if spec is not None and spec.num_requests_with_draft_tokens > 0:
            counts["accepted"] += spec.num_accepted_tokens
            counts["requests"] += spec.num_requests_with_draft_tokens
        return result

    PyExecutor._update_iter_stats = update
    try:
        yield counts
    finally:
        PyExecutor._update_iter_stats = original


# (target, EAGLE-3 draft) under ``llm_models_root()``. Qwen3 applies RoPE in its fused QK-norm
# kernel; Qwen2 fuses RoPE into the attention op, so there the library's RoPE runs too.
EAGLE3_MODELS = {
    "qwen3_8b": ("Qwen3/Qwen3-8B", "Qwen3/qwen3_8b_eagle3"),
    "qwen2.5_7b": ("Qwen2.5-7B-Instruct", "EAGLE3-Qwen2.5-7B-Instruct"),
}


def _eagle3_paths(model):
    """(target, draft) checkpoints of ``EAGLE3_MODELS[model]`` under ``llm_models_root()``."""
    root = llm_models_root()
    assert root is not None, "LLM_MODELS_ROOT is not set"
    target, draft = (root / path for path in EAGLE3_MODELS[model])
    for checkpoint in (target, draft):
        assert checkpoint.is_dir(), f"{checkpoint} is not staged under llm_models_root()"
    return str(target), str(draft)


def _eagle3_models(*models):
    """Parametrize a test over ``models``."""
    return pytest.mark.parametrize("model", list(models))


_LIBRARY_ENV = {
    "TLLM_FMHA_LIBS": f"+{lib.LIB_NAME}",
    lib.MIN_SHARED_ENV: "0",
    lib.MIN_GROUP_ENV: "2",
}


@contextlib.contextmanager
def _env(values):
    values = {"TLLM_WORKER_USE_SINGLE_PROCESS": "1", **values}
    previous = {key: os.environ.get(key) for key in values}
    previous_fmha_libs = registry.INITIALIZED_FMHA_LIBS
    os.environ.update(values)
    try:
        registry.INITIALIZED_FMHA_LIBS = set()
        yield
    finally:
        registry.INITIALIZED_FMHA_LIBS = previous_fmha_libs
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _eagle3_llm(model, prompts, n, max_tokens, draft_len, block_reuse=True):
    from tensorrt_llm import LLM
    from tensorrt_llm.llmapi import CudaGraphConfig, Eagle3DecodingConfig, KvCacheConfig

    target, draft = _eagle3_paths(model)
    return LLM(
        model=target,
        max_batch_size=len(prompts) * n,
        max_num_tokens=8192,
        max_seq_len=max(len(p) for p in prompts) + max_tokens + draft_len + 1,
        speculative_config=Eagle3DecodingConfig(max_draft_len=draft_len, speculative_model=draft),
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=block_reuse,
            use_kv_cache_manager_v2=True,
            free_gpu_memory_fraction=0.3,
        ),
        cuda_graph_config=CudaGraphConfig(batch_sizes=[len(prompts) * n], enable_padding=True),
        skip_tokenizer_init=True,
        enable_iter_perf_stats=True,
    )


@needs_e2e_gpu
@pytest.mark.no_xdist
@_eagle3_models("qwen2.5_7b")
@pytest.mark.threadleak(enabled=False)
def test_eagle3_n_sampling_with_library_keeps_acceptance_e2e(model):
    """EAGLE-3 (3 draft tokens) with n-sample requests, CUDA graphs on: with the library forced open
    every child produces its tokens and the mean accepted length stays within 15% of the run
    without the library.

    At temperature 1 the two kernels round differently in bf16, so the sampled streams diverge and
    the accepted length of one run depends on how many of its few sequences fall into repetitive
    text. The seeds of one run are correlated, so their standard error understates the spread
    between runs: independent sets of 8 seeds differ by up to 11%. The bound catches a large loss
    of acceptance. The greedy test checks the numerics exactly.
    """
    from tensorrt_llm import SamplingParams

    prompts = [[1024 + ((29 * i + 7 * p) % 50000) for p in range(900 - 100 * i)] for i in range(2)]
    n, max_tokens, seeds = 8, 96, range(1, 9)

    def run(env):
        """The accepted length (accepted drafts + 1 per request) of each seed on one engine."""
        per_seed = []
        with _env(env):
            llm = _eagle3_llm(model, prompts, n, max_tokens, 3, block_reuse=False)
            with _accepted_drafts() as counts, llm:
                for seed in seeds:
                    before = dict(counts)
                    sampling = SamplingParams(
                        n=n, temperature=1.0, max_tokens=max_tokens, ignore_eos=True, end_id=-1,
                        seed=seed,
                    )  # fmt: skip
                    outputs = llm.generate(prompts, sampling_params=sampling)
                    assert all(len(c.token_ids) == max_tokens for o in outputs for c in o.outputs)
                    accepted = counts["accepted"] - before["accepted"]
                    requests = counts["requests"] - before["requests"]
                    assert requests > 0, "no speculative-decoding stats reported"
                    per_seed.append((accepted + requests) / requests)
        return per_seed

    off = run({"TLLM_FMHA_LIBS": f"-{lib.LIB_NAME}"})  # not the opt-in of the calling process
    on = run(_LIBRARY_ENV)
    mean_off, mean_on = float(np.mean(off)), float(np.mean(on))
    allowed = 0.15 * mean_off
    print(f"accepted length without {mean_off:.4f} {np.round(off, 3).tolist()}")
    print(f"accepted length with    {mean_on:.4f} {np.round(on, 3).tolist()}")
    print(f"difference {mean_on - mean_off:+.4f}, allowed {allowed:.4f}")
    assert abs(mean_on - mean_off) <= allowed, (mean_on, mean_off, allowed)


@needs_e2e_gpu
@pytest.mark.no_xdist
@_eagle3_models("qwen3_8b", "qwen2.5_7b")
@pytest.mark.threadleak(enabled=False)
def test_eagle3_greedy_n_sampling_matches_regular_attention_e2e(model):
    """Greedy EAGLE-3 (8 draft tokens) n-sample children with the library and without it (the
    regular kernels, with FlashAttention-4 decode attention where the GPU runs it) give the same
    first 16 tokens. The prompts
    repeat a 64-token pattern, which the model continues with a clear margin: on the regular kernel
    without speculation the top-2 logprob gap of every one of the first 16 greedy tokens is at least
    0.5 nats (output logprobs are not available with speculative decoding), so a bf16 rounding
    difference cannot flip them; random token prompts have exact ties there. Prompts end at and
    around page boundaries; Qwen2 fuses RoPE into the attention op, so the library's RoPE runs
    too."""
    from tensorrt_llm import SamplingParams

    def repeated(i, length):
        pattern = [1024 + ((977 * (i + 1) + 131 * t) % 30000) for t in range(64)]
        return (pattern * (length // 64 + 1))[:length]

    prompts = [repeated(i, length) for i, length in enumerate((511, 512, 513))]
    n, max_tokens = 6, 16

    def run(env):
        # ``_env`` keeps the worker in this process, so the step counters are readable here.
        with _env({"TLLM_ALLOW_N_GREEDY_DECODING": "1", **env}):
            with _eagle3_llm(model, prompts, n, max_tokens, 8) as llm:
                sampling = SamplingParams(
                    n=n, top_k=1, max_tokens=max_tokens, ignore_eos=True, end_id=-1
                )
                outputs = llm.generate(prompts, sampling_params=sampling)
                shared_steps = lib.step_stats().shared_request_steps
        return [[tuple(c.token_ids) for c in out.outputs] for out in outputs], shared_steps

    fa4_decode = ",+flash_attn4_generation" if _fa4_available() else ""
    # The reference opts the library out, whatever the calling process has set.
    reference, _ = run({"TLLM_FMHA_LIBS": f"-{lib.LIB_NAME}{fa4_decode}"})
    candidate, shared_steps = run(
        {**_LIBRARY_ENV, "TLLM_FMHA_LIBS": f"+{lib.LIB_NAME}{fa4_decode}"}
    )
    assert shared_steps > 0, "the library served no step, so the comparison proves nothing"
    assert len(reference) == len(candidate) == len(prompts)
    for ref_samples, cand_samples in zip(reference, candidate):
        assert len(ref_samples) == len(cand_samples) == n
        for ref_tokens, cand_tokens in zip(ref_samples, cand_samples):
            assert len(cand_tokens) == len(ref_tokens) == max_tokens
            assert cand_tokens == ref_tokens
