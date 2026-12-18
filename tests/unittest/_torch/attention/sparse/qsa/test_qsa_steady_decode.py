# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QSA metadata of a steady one-model MTP decode step (``RuntimeHooks.qsa``): the one-launch block-offset copy
writes what the native copy and the QSA unscale write, and the steady step unscales only the tables it copied
and leaves the row mapping to the forward only under ``steady_replay_gap`` on a CUDA-graph decode step."""

import sys
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends import trtllm
from tensorrt_llm._torch.attention.backends.sparse.qsa import metadata as qsa_metadata
from tensorrt_llm._torch.attention.backends.sparse.qsa.kernels import (
    triton_qsa_copy_block_offsets,
    triton_qsa_unscale_block_table,
)
from tensorrt_llm._torch.attention.backends.sparse.qsa.metadata import QSAAttentionMetadata
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.pyexecutor.runtime_hooks import QsaRuntimePolicy

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _pinned(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.pin_memory()


@_CUDA
@pytest.mark.parametrize(
    "pools,width,num_seqs", [(1, 8, 1), (3, 64, 5), (2, 1028, 7), (4, 2048, 3)]
)
@pytest.mark.parametrize("qsa_pool,role", [(0, 0), (1, 0), (1, 1)])
def test_copy_block_offsets_matches_native_copy_and_unscale(pools, width, num_seqs, qsa_pool, role):
    from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
        copy_batch_block_offsets_to_device,
    )

    if qsa_pool >= pools:
        pytest.skip("no such pool")
    gen = torch.Generator().manual_seed(pools * 1000 + width + num_seqs)
    src_rows = num_seqs + 9
    host = torch.randint(0, 1 << 16, (pools, src_rows, 2, width), generator=gen, dtype=torch.int32)
    host[torch.rand(host.shape, generator=gen) < 0.2] = -1  # BAD_PAGE_INDEX
    host = _pinned(host)
    copy_index = torch.randperm(src_rows, generator=gen)[:num_seqs].to(torch.int32)
    if num_seqs > 1 and torch.equal(copy_index, torch.arange(num_seqs, dtype=torch.int32)):
        copy_index = copy_index.flip(0)
    copy_index = _pinned(copy_index)
    scales = _pinned(torch.randint(1, 9, (pools,), generator=gen, dtype=torch.int32))
    kv_offset = _pinned(torch.randint(-50, 50, (pools,), generator=gen, dtype=torch.int32))
    dst_rows = num_seqs + 2  # two canary rows past the batch
    expected = torch.full((pools, dst_rows, 2, width), -7, dtype=torch.int32, device="cuda")
    actual = expected.clone()
    expected_table = torch.full((dst_rows, width), -9, dtype=torch.int32, device="cuda")
    actual_table = expected_table.clone()
    scale = int(scales[qsa_pool])

    copy_batch_block_offsets_to_device(
        host, expected, copy_index, scales, kv_offset, torch.cuda.current_stream().cuda_stream
    )
    triton_qsa_unscale_block_table(
        scaled_block_table=expected[qsa_pool, :num_seqs, role, :],
        block_table=expected_table[:num_seqs],
        page_index_scale=scale,
    )
    triton_qsa_copy_block_offsets(
        host_block_offsets=host,
        block_offsets=actual,
        copy_index=copy_index,
        index_scales=scales,
        kv_offset=kv_offset,
        num_seqs=num_seqs,
        qsa_table=actual_table,
        qsa_pool=qsa_pool,
        qsa_page_index_scale=scale,
        qsa_role=role,
    )
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)
    assert torch.equal(actual_table, expected_table)

    # Without the slot table it is the native copy alone.
    plain = torch.full_like(expected, -7)
    triton_qsa_copy_block_offsets(
        host_block_offsets=host,
        block_offsets=plain,
        copy_index=copy_index,
        index_scales=scales,
        kv_offset=kv_offset,
        num_seqs=num_seqs,
    )
    torch.cuda.synchronize()
    assert torch.equal(plain, expected)

    # Incremental slice: only changed_seqs and [col_start, live_width) are updated;
    # all other K/V and QSA entries keep their canaries.
    if num_seqs >= 5:
        changed = [1, 4]
        col_start = min(17, width // 4)
        live_width = width - min(13, width // 4)
        assert col_start > 0 and col_start < live_width < width
        partial = torch.full((pools, dst_rows, 2, width), -7, dtype=torch.int32, device="cuda")
        partial_table = torch.full((dst_rows, width), -9, dtype=torch.int32, device="cuda")
        changed_seqs = _pinned(torch.tensor(changed, dtype=torch.int32))
        triton_qsa_copy_block_offsets(
            host_block_offsets=host,
            block_offsets=partial,
            copy_index=copy_index,
            index_scales=scales,
            kv_offset=kv_offset,
            num_seqs=num_seqs,
            qsa_table=partial_table,
            qsa_pool=qsa_pool,
            qsa_page_index_scale=scale,
            qsa_role=role,
            live_width=live_width,
            col_start=col_start,
            changed_seqs=changed_seqs,
        )
        torch.cuda.synchronize()
        partial_expected = torch.full_like(expected, -7)
        partial_expected[:, changed, :, col_start:live_width] = expected[
            :, changed, :, col_start:live_width
        ]
        partial_table_expected = torch.full_like(expected_table, -9)
        partial_table_expected[changed, col_start:live_width] = expected_table[
            changed, col_start:live_width
        ]
        assert torch.equal(partial, partial_expected)
        assert torch.equal(partial_table, partial_table_expected)


@_CUDA
def test_copy_block_offsets_rejects_mismatched_tables():
    host = torch.zeros((2, 4, 2, 8), dtype=torch.int32).pin_memory()
    idx = torch.zeros(2, dtype=torch.int32).pin_memory()
    scales = torch.ones(2, dtype=torch.int32).pin_memory()
    with pytest.raises(ValueError):
        triton_qsa_copy_block_offsets(
            host_block_offsets=host,
            block_offsets=torch.zeros((2, 4, 2, 16), dtype=torch.int32, device="cuda"),
            copy_index=idx,
            index_scales=scales,
            kv_offset=scales,
            num_seqs=2,
        )
    with pytest.raises(ValueError):
        triton_qsa_copy_block_offsets(
            host_block_offsets=host,
            block_offsets=torch.zeros((2, 4, 2, 8), dtype=torch.int32, device="cuda"),
            copy_index=idx,
            index_scales=scales,
            kv_offset=scales,
            num_seqs=2,
            qsa_table=torch.zeros((2, 8), dtype=torch.int32, device="cuda"),
            qsa_pool=2,
        )


def _metadata(
    policy: QsaRuntimePolicy, *, draft: bool, cuda_graph: bool = True, contexts: int = 0
) -> QSAAttentionMetadata:
    md = object.__new__(QSAAttentionMetadata)
    md.qsa_policy = policy
    md.qsa_has_local_layers = True
    md.is_cuda_graph = cuda_graph
    md._num_contexts = contexts
    md.request_ids = [3, 4]
    md._steady_block_table_keys = ("t0", "d0")
    md.kv_cache_manager = SimpleNamespace(name="target")
    md.draft_kv_cache_manager = SimpleNamespace(name="draft") if draft else None
    md.qsa_draft_block_table = object() if draft else None
    return md


def _record_calls(monkeypatch, md, new_keys, fused=(False, False)):
    calls = []

    def parent_step(self, kv_lens, prompt_lens=None, *, precomputed_block_table_keys=(None, None)):
        calls.append(
            ("parent", kv_lens) if prompt_lens is None else ("parent", kv_lens, prompt_lens)
        )
        self._steady_block_table_keys = new_keys

    monkeypatch.setattr(TrtllmAttentionMetadata, "prepare_steady_decode_step", parent_step)
    for name in (
        "_refresh_qsa_speculative_snapshot_state",
        "_refresh_qsa_block_table",
        "_refresh_qsa_draft_block_table",
        "_refresh_qsa_token_mapping",
    ):
        monkeypatch.setattr(md, name, lambda name=name: calls.append(name), raising=False)
    monkeypatch.setattr(
        md,
        "_copy_changed_block_offsets",
        lambda last, kv_lens=None: calls.append("fused") or (fused, new_keys),
    )
    return calls


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "new_keys, draft, unscaled",
    [
        (("t0", "d0"), True, []),  # nothing changed: no unscale
        (("t1", "d0"), True, ["_refresh_qsa_block_table"]),
        (("t0", "d1"), True, ["_refresh_qsa_draft_block_table"]),
        (
            (None, None),
            True,
            ["_refresh_qsa_block_table", "_refresh_qsa_draft_block_table"],
        ),  # no key: copied every step
        (("t1", None), False, ["_refresh_qsa_block_table"]),  # no draft manager
    ],
)
def test_steady_step_unscales_only_copied_tables(monkeypatch, new_keys, draft, unscaled):
    md = _metadata(QsaRuntimePolicy(steady_decode=True), draft=draft)
    calls = _record_calls(monkeypatch, md, new_keys)
    md.prepare_steady_decode_step([10, 11])
    assert calls == [
        ("parent", [10, 11]),
        "_refresh_qsa_speculative_snapshot_state",
        *unscaled,
        "_refresh_qsa_token_mapping",
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cuda_graph, contexts, replay_gap, fused",
    [
        (True, 0, True, (False, False)),
        (True, 0, True, (True, False)),
        (True, 0, True, (True, True)),
        (False, 0, False, (False, False)),
        (True, 1, False, (False, False)),
    ],
)
def test_replay_gap_fuses_the_unscale_and_leaves_the_mapping(
    monkeypatch, cuda_graph, contexts, replay_gap, fused
):
    md = _metadata(
        QsaRuntimePolicy(steady_decode=True, steady_replay_gap=True),
        draft=True,
        cuda_graph=cuda_graph,
        contexts=contexts,
    )
    calls = _record_calls(monkeypatch, md, ("t1", "d1"), fused=fused)
    md.prepare_steady_decode_step([7, 8])
    taken = fused if replay_gap else (False, False)
    assert calls == [
        *(["fused"] if replay_gap else []),
        ("parent", [7, 8]),
        "_refresh_qsa_speculative_snapshot_state",
        *([] if taken[0] else ["_refresh_qsa_block_table"]),
        *([] if taken[1] else ["_refresh_qsa_draft_block_table"]),
        *([] if replay_gap else ["_refresh_qsa_token_mapping"]),
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize("policy", [QsaRuntimePolicy(), QsaRuntimePolicy(steady_decode=True)])
def test_the_prompt_lengths_of_joining_requests_reach_the_parent(monkeypatch, policy):
    md = _metadata(policy, draft=False)
    calls = _record_calls(monkeypatch, md, ("t0", None))
    md.prepare_steady_decode_step([5, 6], [3, 4])
    assert calls[0] == ("parent", [5, 6], [3, 4])


@pytest.mark.cpu_only
def test_without_the_policy_the_step_is_the_parents(monkeypatch):
    md = _metadata(QsaRuntimePolicy(), draft=True)
    calls = _record_calls(monkeypatch, md, ("t1", "d1"))
    md.prepare_steady_decode_step([1, 2])
    assert calls == [("parent", [1, 2])]


def _supports(monkeypatch, policy, fmha_plans=(), **over):
    md = _metadata(policy, draft=False)
    md.enable_flash_mla = False
    md.enable_helix = False
    md.enable_context_mla_with_cached_kv = False
    md.fp4_mla_state = None
    md.mixed_precision_high_block_table = None
    md.kv_cache_params = SimpleNamespace(use_full_generation_page_table=False)
    monkeypatch.setattr(md, "_has_mixed_precision_staging", lambda: False, raising=False)
    # No enabled FMHA library plans steps in prepare() (the parent's condition).
    monkeypatch.setattr(trtllm, "step_planning_fmha_lib_classes", lambda: fmha_plans)
    for name, value in over.items():
        setattr(md, name, value)
    return md.supports_steady_decode_step


@pytest.mark.cpu_only
def test_supports_steady_decode_step_follows_the_policy(monkeypatch):
    assert not _supports(monkeypatch, QsaRuntimePolicy())
    assert _supports(monkeypatch, QsaRuntimePolicy(steady_decode=True))
    assert not _supports(
        monkeypatch, QsaRuntimePolicy(steady_decode=True), qsa_has_local_layers=False
    )
    assert not _supports(monkeypatch, QsaRuntimePolicy(steady_decode=True), enable_helix=True)
    assert not _supports(monkeypatch, QsaRuntimePolicy(steady_decode=True), fmha_plans=(object,))
    assert not _supports(
        monkeypatch,
        QsaRuntimePolicy(steady_decode=True),
        kv_cache_params=SimpleNamespace(use_full_generation_page_table=True),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "change, plain",
    [
        (None, True),
        ("per_layer", False),
        ("expansion", False),
        ("width", False),  # host and destination tables of different widths (4 and 8)
        ("alignment", False),  # both 6 wide: not a multiple of the 4-entry copy
        ("override", False),
        ("tracked", False),
        ("stream", False),
    ],
)
def test_plain_copy_detection(monkeypatch, change, plain):
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvm

    class Manager(kvm.KVCacheManagerV2):
        def __init__(self):  # no pools: only the fields the check reads
            pass

    manager = Manager()
    width = 6 if change == "alignment" else 8
    host_width = 4 if change == "width" else width
    manager._use_per_layer_page_tables = change == "per_layer"
    manager._page_table_materializer = SimpleNamespace(uses_device_expansion=change == "expansion")
    manager.kv_cache_type = None
    manager.host_kv_cache_block_offsets = torch.zeros((2, 4, 2, host_width), dtype=torch.int32)
    manager._stream = SimpleNamespace(cuda_stream=int(change == "stream"))
    manager.skip_unchanged_draft_block_offsets = change == "tracked"
    if change == "override":
        Manager.copy_batch_block_offsets = lambda self, *a, **k: None
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *a, **k: SimpleNamespace(cuda_stream=0)
    )
    block_offsets = torch.zeros((2, 4, 2, width), dtype=torch.int32)
    assert sys.modules[QSAAttentionMetadata.__module__] is qsa_metadata
    assert qsa_metadata._plain_block_offsets_copy(manager, block_offsets) is plain


@pytest.mark.cpu_only
def test_on_update_kv_lens_rewrites_the_mapping(monkeypatch):
    """What steady_replay_gap relies on when the decode prologue declines: preprocess_inputs calls
    on_update_kv_lens on every other step (tests/unittest/_torch/pyexecutor/test_kv_lens_update_once.py),
    and QSA's rewrites the row mapping there."""
    md = _metadata(QsaRuntimePolicy(steady_decode=True, steady_replay_gap=True), draft=False)
    calls = []
    monkeypatch.setattr(
        TrtllmAttentionMetadata, "on_update_kv_lens", lambda self: calls.append("parent")
    )
    monkeypatch.setattr(
        md, "_refresh_qsa_token_mapping", lambda: calls.append("mapping"), raising=False
    )
    md.on_update_kv_lens()
    assert calls == ["parent", "mapping"]


@pytest.mark.cpu_only
def test_copy_changed_block_offsets_reuses_keys_and_guards_beam_width(monkeypatch):
    md = _metadata(QsaRuntimePolicy(steady_decode=True, steady_replay_gap=True), draft=False)
    md.beam_width = 2
    md.kv_cache_block_offsets = torch.zeros((1, 4, 2, 8), dtype=torch.int32)
    md.draft_kv_cache_block_offsets = None
    md.qsa_block_table = torch.zeros((4, 8), dtype=torch.int32)
    md._qsa_attention_pool_id = 0
    md._qsa_page_index_scale = 1
    initial_keys = md._steady_block_table_keys
    copies = []
    monkeypatch.setattr(
        qsa_metadata, "triton_qsa_copy_block_offsets", lambda **kw: copies.append(kw)
    )
    assert md._copy_changed_block_offsets(initial_keys) == ((False, False), (None, None))
    assert not copies
    assert md._steady_block_table_keys == initial_keys

    # beam_width == 1: compute the key once and return it to the parent.
    md.beam_width = 1
    key_calls = []
    md.kv_cache_manager.batch_block_table_key = lambda rids: key_calls.append(tuple(rids)) or "t0"
    monkeypatch.setattr(qsa_metadata, "_plain_block_offsets_copy", lambda m, b: True)
    taken, keys = md._copy_changed_block_offsets(("t0", None))
    assert taken == (False, False)
    assert key_calls == [(3, 4)]
    assert keys == ("t0", None)


@pytest.mark.cpu_only
def test_row_ring_teardown_keeps_explicit_drain_strict(monkeypatch):
    ring = qsa_metadata._ChangedRowRing(1, torch.device("cpu"))
    calls = []

    def synchronize():
        calls.append(True)
        raise RuntimeError("CUDA shutdown")

    monkeypatch.setattr(qsa_metadata, "sys", SimpleNamespace(is_finalizing=lambda: True))
    ring.events[0] = SimpleNamespace(synchronize=synchronize)
    ring.__del__()
    assert not calls
    monkeypatch.setattr(qsa_metadata, "sys", SimpleNamespace(is_finalizing=lambda: False))
    ring.__del__()
    assert len(calls) == 1
    with pytest.raises(RuntimeError, match="CUDA shutdown"):
        ring.drain()
    ring.events[0] = None


@_CUDA
def test_row_diff_uva_ring_wrap_and_growth(monkeypatch):
    """Keep the GPU behind the writer across a wrap and a capacity change."""
    monkeypatch.setattr(qsa_metadata, "_QSA_COPY_INCR", True)
    monkeypatch.setattr(qsa_metadata, "prefer_pinned", lambda: True)
    md = _metadata(QsaRuntimePolicy(steady_decode=True, steady_replay_gap=True), draft=False)
    md.beam_width = 1
    md._qsa_attention_pool_id = 0
    md._qsa_page_index_scale = 1
    rows, width = 514, 8
    idx = _pinned(torch.arange(rows, dtype=torch.int32))
    host = _pinned(
        torch.arange(1, rows + 1, dtype=torch.int32)
        .view(1, rows, 1, 1)
        .expand(1, rows, 2, width)
        .contiguous()
    )
    keys = [(4, 0)] * rows
    md.kv_cache_manager = SimpleNamespace(
        can_fuse_block_offsets_copy=lambda dst: True,
        batch_block_table_key=lambda ids: tuple(keys[: len(ids)]),
        host_kv_cache_block_offsets=host,
        index_mapper=SimpleNamespace(get_copy_index=lambda ids, *args: idx[: len(ids)]),
        index_scales=_pinned(torch.ones(1, dtype=torch.int32)),
        kv_offset=_pinned(torch.zeros(1, dtype=torch.int32)),
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        md.kv_cache_block_offsets = torch.full_like(host, -1, device="cuda")
        md.qsa_block_table = torch.full((rows, width), -1, dtype=torch.int32, device="cuda")

        def step(size: int, changed: range) -> None:
            md._seq_lens = torch.ones(size, dtype=torch.int32)
            md.request_ids = list(range(size))
            md._qsa_prev_req_ids = [tuple(md.request_ids), None]
            last = (tuple(keys[:size]), None)
            for row in changed:
                keys[row] = (4, keys[row][1] + 1)
            taken, _ = md._copy_changed_block_offsets(last)
            assert taken == (True, False)

        # Warm the JIT before delaying this non-default stream. Each row is
        # written once, so a late read of a recycled slot misses a unique row.
        step(32, range(1))
        stream.synchronize()
        torch.cuda._sleep(50_000_000)
        for row in range(1, 19):
            step(32, range(row, row + 1))
        wrapped = md.kv_cache_block_offsets[:, :19].clone()
        torch.cuda._sleep(50_000_000)
        before_growth = stream.record_event()
        step(32, range(19, 20))
        step(rows, range(1, rows))
        assert before_growth.query()
    stream.synchronize()
    assert torch.equal(wrapped.cpu(), host[:, :19])
    assert torch.equal(md.kv_cache_block_offsets.cpu(), host)
    assert torch.equal(md.qsa_block_table.cpu(), host[0, :, 0])


@pytest.mark.cpu_only
def test_row_diff_copy_grows_staging_buffer_past_512(monkeypatch):
    md = _metadata(QsaRuntimePolicy(steady_decode=True, steady_replay_gap=True), draft=False)
    num_seqs = 514
    md.beam_width = 1
    md._seq_lens = torch.ones((num_seqs,), dtype=torch.int32)
    md.request_ids = list(range(num_seqs))
    old_key = tuple((8, 0) for _ in range(num_seqs))
    new_key = tuple((8, 0) if r == 0 else (9, 1) for r in range(num_seqs))
    md._steady_block_table_keys = (old_key, None)
    md._qsa_prev_req_ids = [tuple(md.request_ids), None]
    seen = []
    monkeypatch.setattr(qsa_metadata, "_QSA_COPY_INCR", True)
    monkeypatch.setattr(qsa_metadata, "_plain_block_offsets_copy", lambda *a: True)
    monkeypatch.setattr(
        qsa_metadata,
        "triton_qsa_copy_block_offsets",
        lambda **kw: seen.append(kw["changed_seqs"].shape[0]),
    )
    md.kv_cache_manager = SimpleNamespace(
        batch_block_table_key=lambda req_ids: new_key,
        host_kv_cache_block_offsets=torch.zeros((1, num_seqs, 1, 4), dtype=torch.int32),
        index_mapper=SimpleNamespace(
            get_copy_index=lambda *a: torch.zeros((num_seqs,), dtype=torch.int32)
        ),
        index_scales=torch.ones((1,), dtype=torch.int32),
        kv_offset=torch.zeros((1,), dtype=torch.int32),
    )
    md.kv_cache_block_offsets = torch.zeros((1, num_seqs, 1, 4), dtype=torch.int32)
    md.qsa_block_table = torch.zeros((num_seqs, 4), dtype=torch.int32)
    md._qsa_attention_pool_id = 0
    md._qsa_page_index_scale = 1
    taken, _ = md._copy_changed_block_offsets(md._steady_block_table_keys)
    assert taken == (True, False)
    assert seen == [513]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "has_prologue, disable_overlap, expected_gap",
    [
        (False, True, False),
        (True, True, True),
        (False, False, True),
    ],
)
def test_arm_qsa_policy_gates_steady_replay_gap(has_prologue, disable_overlap, expected_gap):
    """`steady_replay_gap` is disabled unless either a decode_prologue or the overlap scheduler is
    active to rewrite QSA's token mapping before any reader."""
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.metadata import DecoderMetadata
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    dm = object.__new__(DecoderMetadata)
    dm._config = SimpleNamespace(disable_overlap_scheduler=disable_overlap)
    dm.runtime_hooks = RuntimeHooks(
        decode_prologue=object() if has_prologue else None,
        qsa=QsaRuntimePolicy(steady_decode=True, steady_replay_gap=True),
    )
    dm.attn_metadata = _metadata(QsaRuntimePolicy(), draft=False)
    dm._arm_qsa_policy()
    assert dm.attn_metadata.qsa_policy.steady_decode is True
    assert dm.attn_metadata.qsa_policy.steady_replay_gap is expected_gap


@pytest.mark.cpu_only
def test_precomputed_steady_keys_handoff_through_parent(monkeypatch):
    md = _metadata(QsaRuntimePolicy(steady_decode=True, steady_replay_gap=True), draft=True)
    md.beam_width = 1
    md._seq_lens = torch.ones((1,), dtype=torch.int32)
    md.request_ids = [7]
    md._steady_block_table_keys = (b"old0", b"old1")
    queries = []

    def _mk_mgr(key_val: bytes | None, tag: str) -> SimpleNamespace:
        return SimpleNamespace(
            batch_block_table_key=lambda req_ids: queries.append(tag) or key_val,
            host_kv_cache_block_offsets=torch.zeros((1, 1, 1, 4), dtype=torch.int32),
            index_mapper=SimpleNamespace(
                get_copy_index=lambda *a: torch.zeros((1,), dtype=torch.int32)
            ),
            index_scales=torch.ones((1,), dtype=torch.int32),
            kv_offset=torch.zeros((1,), dtype=torch.int32),
        )

    md.kv_cache_manager = _mk_mgr(b"old0", "target")
    md.draft_kv_cache_manager = _mk_mgr(None, "draft")
    md.kv_cache_block_offsets = torch.zeros((1, 1, 1, 4), dtype=torch.int32)
    md.draft_kv_cache_block_offsets = torch.zeros((1, 1, 1, 4), dtype=torch.int32)
    md.qsa_block_table = torch.zeros((1, 4), dtype=torch.int32)
    md.qsa_draft_block_table = torch.zeros((1, 4), dtype=torch.int32)
    md._qsa_attention_pool_id = 0
    md._qsa_page_index_scale = 1
    md._qsa_draft_attention_pool_id = 0
    md._qsa_draft_page_index_scale = 1
    monkeypatch.setattr(qsa_metadata, "_plain_block_offsets_copy", lambda *a: True)

    copies = []
    for manager, tag in ((md.kv_cache_manager, "target"), (md.draft_kv_cache_manager, "draft")):
        manager.max_seq_len = 128
        manager.copy_batch_block_offsets = lambda *a, name=tag, **kw: copies.append(name)
    md.kv_cache_params = SimpleNamespace(num_extra_kv_tokens=0)
    for name in (
        "kv_lens",
        "kv_lens_cuda",
        "prompt_lens_cpu",
        "prompt_lens_cuda",
        "host_request_types",
        "host_total_kv_lens",
    ):
        setattr(md, name, torch.zeros(2, dtype=torch.int32))
    monkeypatch.setattr(md, "_invalidate_mla_scheduler_buffers", lambda: None)
    monkeypatch.setattr(md, "_prepare_mamba_metadata", lambda: None)
    monkeypatch.setattr(md, "_bind_runtime_views", lambda **kwargs: None)
    monkeypatch.setattr(trtllm, "get_model_extra_attrs", lambda: object())
    monkeypatch.setattr(md, "_refresh_qsa_speculative_snapshot_state", lambda: None)
    monkeypatch.setattr(md, "_refresh_qsa_draft_block_table", lambda: None)
    md.prepare_steady_decode_step([8])
    assert queries == ["target", "draft", "draft"]
    assert copies == ["draft"]
    md.kv_cache_manager.batch_block_table_key = lambda ids: queries.append("target") or b"new"
    TrtllmAttentionMetadata.prepare_steady_decode_step(md, [9])
    assert queries[-2:] == ["target", "draft"]
    assert copies == ["draft", "target", "draft"]
    assert md._steady_block_table_keys == (b"new", None)


@pytest.mark.cpu_only
def test_prepare_clears_qsa_prev_req_ids(monkeypatch):
    """After `prepare()`, a subsequent steady step with the same request_ids must not enter the
    incremental `[min_bc - 4, max_bc + 4)` slice path."""
    md = _metadata(QsaRuntimePolicy(steady_decode=True, steady_replay_gap=True), draft=False)
    md.beam_width = 1
    md._seq_lens = torch.ones((2,), dtype=torch.int32)
    md.request_ids = [3, 4]
    old_key = ((32, 10), (32, 11))
    new_key = ((33, 12), (32, 11))
    newer_key = ((34, 13), (32, 11))
    md._qsa_prev_req_ids = [(3, 4), None]
    monkeypatch.setattr(TrtllmAttentionMetadata, "prepare", lambda self: None)
    monkeypatch.setattr(md, "_refresh_qsa_speculative_snapshot_state", lambda: None, raising=False)
    monkeypatch.setattr(md, "_refresh_qsa_device_state", lambda: None, raising=False)
    md.prepare()
    assert md._qsa_prev_req_ids == [None, None]

    # Simulate key_prepared_block_offsets() recording old_key after prepare().
    md._steady_block_table_keys = (old_key, None)
    calls = []
    monkeypatch.setattr(qsa_metadata, "_QSA_COPY_INCR", True)
    monkeypatch.setattr(qsa_metadata, "_QSA_COPY_TRUNC", False)
    monkeypatch.setattr(qsa_metadata, "_plain_block_offsets_copy", lambda *a: True)
    monkeypatch.setattr(
        qsa_metadata,
        "triton_qsa_copy_block_offsets",
        lambda **kw: calls.append((kw["col_start"], kw["live_width"], kw["changed_seqs"])),
    )
    key_box = [new_key]
    md.kv_cache_manager = SimpleNamespace(
        batch_block_table_key=lambda req_ids: key_box[0],
        host_kv_cache_block_offsets=torch.zeros((1, 2, 2, 64), dtype=torch.int32),
        index_mapper=SimpleNamespace(
            get_copy_index=lambda *a: torch.zeros((2,), dtype=torch.int32)
        ),
        index_scales=torch.ones((1,), dtype=torch.int32),
        kv_offset=torch.zeros((1,), dtype=torch.int32),
    )
    md.kv_cache_block_offsets = torch.zeros((1, 2, 2, 64), dtype=torch.int32)
    md.qsa_block_table = torch.zeros((2, 64), dtype=torch.int32)
    md._qsa_attention_pool_id = 0
    md._qsa_page_index_scale = 1

    # First steady step after prepare(): full copy (col_start=0, live_width=None, changed_seqs=None).
    taken, _ = md._copy_changed_block_offsets(md._steady_block_table_keys)
    assert taken == (True, False)
    assert calls[-1] == (0, None, None)

    # Next steady step with same request_ids: incremental copy engages.
    key_box[0] = newer_key
    taken, _ = md._copy_changed_block_offsets(md._steady_block_table_keys)
    assert taken == (True, False)
    cs, lw, chg = calls[-1]
    assert cs == 29 and lw == 38 and chg is not None and chg.tolist() == [0]


@pytest.mark.cpu_only
def test_plain_copy_rechecks_manager_capability(monkeypatch):
    md = _metadata(QsaRuntimePolicy(steady_decode=True, steady_replay_gap=True), draft=False)
    md.beam_width = 1
    md._seq_lens = torch.ones((2,), dtype=torch.int32)
    md.request_ids = [3, 4]
    md._steady_block_table_keys = (((4, 1), (4, 2)), None)
    cur_stream = [101]
    copy_calls = []
    monkeypatch.setattr(
        qsa_metadata, "triton_qsa_copy_block_offsets", lambda **kw: copy_calls.append(kw)
    )
    key_box = [((5, 3), (4, 2))]
    md.kv_cache_manager = SimpleNamespace(
        can_fuse_block_offsets_copy=lambda dst: cur_stream[0] == 101,
        batch_block_table_key=lambda req_ids: key_box[0],
        host_kv_cache_block_offsets=torch.zeros((1, 2, 2, 16), dtype=torch.int32),
        index_mapper=SimpleNamespace(
            get_copy_index=lambda *a: torch.zeros((2,), dtype=torch.int32)
        ),
        index_scales=torch.ones((1,), dtype=torch.int32),
        kv_offset=torch.zeros((1,), dtype=torch.int32),
    )
    md.kv_cache_block_offsets = torch.zeros((1, 2, 2, 16), dtype=torch.int32)
    md.qsa_block_table = torch.zeros((2, 16), dtype=torch.int32)
    md._qsa_attention_pool_id = 0
    md._qsa_page_index_scale = 1

    # The manager permits the fused copy on its stream.
    taken, _ = md._copy_changed_block_offsets(md._steady_block_table_keys)
    assert taken == (True, False)
    assert len(copy_calls) == 1

    # The manager declines after a stream switch.
    cur_stream[0] = 202
    key_box[0] = ((6, 4), (4, 2))
    taken, _ = md._copy_changed_block_offsets(md._steady_block_table_keys)
    assert taken == (False, False)
    assert len(copy_calls) == 1

    # Returning to the original stream permits fusion again.
    cur_stream[0] = 101
    taken, _ = md._copy_changed_block_offsets(md._steady_block_table_keys)
    assert taken == (True, False)
    assert len(copy_calls) == 2


@pytest.mark.cpu_only
def test_truncation_respects_spec_full_width_and_key_block_counts(monkeypatch):
    """Speculative metadata must keep full-width staging (`live_width=None`), and non-speculative
    truncation must never drop columns below `max(key[r][0])`."""
    md = _metadata(QsaRuntimePolicy(steady_decode=True, steady_replay_gap=True), draft=False)
    md.beam_width = 1
    md._seq_lens = torch.ones((2,), dtype=torch.int32)
    md.request_ids = [3, 4]
    seen_lw = []
    monkeypatch.setattr(qsa_metadata, "_QSA_COPY_INCR", False)
    monkeypatch.setattr(qsa_metadata, "_QSA_COPY_TRUNC", True)
    monkeypatch.setattr(qsa_metadata, "_plain_block_offsets_copy", lambda *a: True)
    monkeypatch.setattr(
        qsa_metadata,
        "triton_qsa_copy_block_offsets",
        lambda **kw: seen_lw.append(kw["live_width"]),
    )
    key = ((200, 7), (10, 2))
    md.kv_cache_manager = SimpleNamespace(
        tokens_per_block=32,
        batch_block_table_key=lambda req_ids: key,
        host_kv_cache_block_offsets=torch.zeros((1, 2, 2, 256), dtype=torch.int32),
        index_mapper=SimpleNamespace(
            get_copy_index=lambda *a: torch.zeros((2,), dtype=torch.int32)
        ),
        index_scales=torch.ones((1,), dtype=torch.int32),
        kv_offset=torch.zeros((1,), dtype=torch.int32),
    )
    md.kv_cache_block_offsets = torch.zeros((1, 2, 2, 256), dtype=torch.int32)
    md.qsa_block_table = torch.zeros((2, 256), dtype=torch.int32)
    md._qsa_attention_pool_id = 0
    md._qsa_page_index_scale = 1

    # Speculative decoding requires full width (live_width=None).
    md.is_spec_decoding_enabled = True
    md._steady_block_table_keys = (((1, 0), (1, 0)), None)
    taken, _ = md._copy_changed_block_offsets(md._steady_block_table_keys, kv_lens=[32, 32])
    assert taken == (True, False)
    assert seen_lw[-1] is None

    # Non-speculative truncation must still cover key's max block count (200 -> rounded to 208).
    md.is_spec_decoding_enabled = False
    md._steady_block_table_keys = (((1, 0), (1, 0)), None)
    taken, _ = md._copy_changed_block_offsets(md._steady_block_table_keys, kv_lens=[32, 32])
    assert taken == (True, False)
    assert seen_lw[-1] == 208


@_CUDA
def test_copy_block_offsets_rejects_pageable_changed_seqs_and_stages_on_cuda(monkeypatch):
    """Pageable CPU `changed_seqs` is rejected by `triton_qsa_copy_block_offsets`, and
    `_copy_changed_block_offsets` stages `changed_seqs` on CUDA when `prefer_pinned()` is False."""
    host = torch.zeros((1, 4, 2, 16), dtype=torch.int32).pin_memory()
    dst = torch.zeros((1, 4, 2, 16), dtype=torch.int32, device="cuda")
    idx = torch.arange(2, dtype=torch.int32).pin_memory()
    scales = torch.ones(1, dtype=torch.int32).pin_memory()
    offset = torch.zeros(1, dtype=torch.int32).pin_memory()
    pageable_chg = torch.tensor([0], dtype=torch.int32)
    assert not pageable_chg.is_pinned() and not pageable_chg.is_cuda
    with pytest.raises(ValueError, match="changed_seqs"):
        triton_qsa_copy_block_offsets(
            host_block_offsets=host,
            block_offsets=dst,
            copy_index=idx,
            index_scales=scales,
            kv_offset=offset,
            num_seqs=2,
            changed_seqs=pageable_chg,
        )

    # With prefer_pinned() == False (e.g. Confidential Compute), metadata stages changed_seqs on CUDA.
    md = _metadata(QsaRuntimePolicy(steady_decode=True, steady_replay_gap=True), draft=False)
    md.beam_width = 1
    md._seq_lens = torch.ones((2,), dtype=torch.int32)
    md.request_ids = [3, 4]
    md._steady_block_table_keys = (((8, 0), (8, 0)), None)
    md._qsa_prev_req_ids = [(3, 4), None]
    seen_chg = []
    orig_copy = qsa_metadata.triton_qsa_copy_block_offsets

    def _capture(**kw):
        seen_chg.append(kw["changed_seqs"])
        return orig_copy(**kw)

    monkeypatch.setattr(qsa_metadata, "_QSA_COPY_INCR", True)
    monkeypatch.setattr(qsa_metadata, "prefer_pinned", lambda: False)
    monkeypatch.setattr(qsa_metadata, "_plain_block_offsets_copy", lambda *a: True)
    monkeypatch.setattr(qsa_metadata, "triton_qsa_copy_block_offsets", _capture)
    md.kv_cache_manager = SimpleNamespace(
        batch_block_table_key=lambda req_ids: ((9, 1), (8, 0)),
        host_kv_cache_block_offsets=host,
        index_mapper=SimpleNamespace(get_copy_index=lambda *a: idx),
        index_scales=scales,
        kv_offset=offset,
    )
    md.kv_cache_block_offsets = dst
    md.qsa_block_table = torch.zeros((4, 16), dtype=torch.int32, device="cuda")
    md._qsa_attention_pool_id = 0
    md._qsa_page_index_scale = 1
    taken, _ = md._copy_changed_block_offsets(md._steady_block_table_keys)
    assert taken == (True, False)
    torch.cuda.synchronize()
    assert len(seen_chg) == 1 and seen_chg[0] is not None
    assert seen_chg[0].is_cuda and seen_chg[0].device == dst.device and seen_chg[0].tolist() == [0]


@pytest.mark.cpu_only
@pytest.mark.parametrize("steady_replay_gap", [False, True])
def test_admission_with_same_block_table_key_invalidates_and_copies(monkeypatch, steady_replay_gap):
    """On admission (`prompt_lens is not None`), a newly admitted request whose pages
    `[17, 12, 13]` collide with the previous request's `batch_block_table_key` (`[11, 12, 13]`)
    still invalidates cached keys and previous IDs and copies/unscales both managers."""
    md = _metadata(
        QsaRuntimePolicy(steady_decode=True, steady_replay_gap=steady_replay_gap),
        draft=True,
    )
    md.beam_width = 1
    md._seq_lens = torch.ones((1,), dtype=torch.int32)
    md.request_ids = [101]
    target_key = ((3, 12, 13),)
    draft_key = ((3, 22, 23),)
    # Previous request [11, 12, 13] had the exact same tail-based keys.
    md._steady_block_table_keys = (target_key, draft_key)
    md._qsa_prev_req_ids = [(101,), (101,)]

    parent_copies = []
    fused_copies = []
    qsa_refreshes = []

    def _mk_mgr(tag: str, key_val: tuple) -> SimpleNamespace:
        return SimpleNamespace(
            name=tag,
            batch_block_table_key=lambda req_ids: key_val,
            copy_batch_block_offsets=lambda *a, **kw: parent_copies.append(tag),
            host_kv_cache_block_offsets=torch.zeros((1, 1, 2, 16), dtype=torch.int32),
            index_mapper=SimpleNamespace(
                get_copy_index=lambda *a: torch.zeros((1,), dtype=torch.int32)
            ),
            index_scales=torch.ones((1,), dtype=torch.int32),
            kv_offset=torch.zeros((1,), dtype=torch.int32),
        )

    md.kv_cache_manager = _mk_mgr("target", target_key)
    md.draft_kv_cache_manager = _mk_mgr("draft", draft_key)
    md.kv_cache_block_offsets = torch.zeros((1, 1, 2, 16), dtype=torch.int32)
    md.draft_kv_cache_block_offsets = torch.zeros((1, 1, 2, 16), dtype=torch.int32)
    md.qsa_block_table = torch.zeros((1, 16), dtype=torch.int32)
    md.qsa_draft_block_table = torch.zeros((1, 16), dtype=torch.int32)
    md._qsa_attention_pool_id = 0
    md._qsa_page_index_scale = 1
    md._qsa_draft_attention_pool_id = 0
    md._qsa_draft_page_index_scale = 1

    # Simulate parent's key comparison and copy loop directly.
    def _parent_step(self, kv_lens, prompt_lens=None, *, precomputed_block_table_keys=(None, None)):
        keys = []
        for idx, (mgr, last_key) in enumerate(
            zip(
                (self.kv_cache_manager, self.draft_kv_cache_manager),
                self._steady_block_table_keys,
            )
        ):
            key = None
            if mgr is not None:
                key = precomputed_block_table_keys[idx]
                if key is None:
                    key = mgr.batch_block_table_key(self.request_ids)
                if key is None or key != last_key:
                    mgr.copy_batch_block_offsets()
            keys.append(key)
        self._steady_block_table_keys = tuple(keys)

    monkeypatch.setattr(TrtllmAttentionMetadata, "prepare_steady_decode_step", _parent_step)
    monkeypatch.setattr(qsa_metadata, "_QSA_COPY_INCR", True)
    monkeypatch.setattr(qsa_metadata, "_QSA_COPY_TRUNC", False)
    monkeypatch.setattr(qsa_metadata, "_plain_block_offsets_copy", lambda *a: True)
    monkeypatch.setattr(
        qsa_metadata,
        "triton_qsa_copy_block_offsets",
        lambda **kw: fused_copies.append(
            (
                kw["qsa_table"] is md.qsa_block_table,
                kw["col_start"],
                kw["live_width"],
                kw["changed_seqs"],
            )
        ),
    )
    monkeypatch.setattr(md, "_refresh_qsa_speculative_snapshot_state", lambda: None, raising=False)
    monkeypatch.setattr(
        md, "_refresh_qsa_block_table", lambda: qsa_refreshes.append("target"), raising=False
    )
    monkeypatch.setattr(
        md, "_refresh_qsa_draft_block_table", lambda: qsa_refreshes.append("draft"), raising=False
    )
    monkeypatch.setattr(md, "_refresh_qsa_token_mapping", lambda: None, raising=False)

    md.prepare_steady_decode_step([96], prompt_lens=[95])

    assert md._steady_block_table_keys == (target_key, draft_key)
    if steady_replay_gap:
        # Both managers perform full fused copies (no incremental slice); parent skips redundant copies.
        assert fused_copies == [(True, 0, None, None), (False, 0, None, None)]
        assert parent_copies == []
        assert qsa_refreshes == []
        assert md._qsa_prev_req_ids == [(101,), (101,)]
    else:
        # Both managers perform full parent copies and QSA unscales; prev_req_ids stays cleared.
        assert fused_copies == []
        assert parent_copies == ["target", "draft"]
        assert qsa_refreshes == ["target", "draft"]
        assert md._qsa_prev_req_ids == [None, None]
