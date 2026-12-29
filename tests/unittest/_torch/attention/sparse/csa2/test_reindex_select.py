# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Reindex layer's decode candidate logits and mapped Top-K in one launch (``reindex_select.py``) select
exactly what DeepGEMM's paged sparse MQA logits followed by ``select_mapped_consumer_topk_`` select."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.attention.backends.sparse.csa2 import decode_select
from tensorrt_llm._torch.attention.backends.sparse.csa2 import indexer as indexer_module
from tensorrt_llm._torch.attention.backends.sparse.csa2 import reindex_select as rs
from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2ForwardState
from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import pack_rows
from tensorrt_llm._torch.modules.top_k import TopKImplementation
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping

from ._utils import _plan_indexer
from .test_indexer import (
    _projected,
    _sparse_candidate_layout,
    _sparse_kernels_available,
    _StridedOwner,
)

NBLK, SB, TOP_K = 2048, 8, 512


def test_cluster_limit_is_cached_per_device(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("cutlass")
    from tensorrt_llm._torch.kernels.blackwell.top_k import single_pass_multi_cta_radix_topk_cluster

    cluster = single_pass_multi_cta_radix_topk_cluster
    queried = []
    devices = iter((0, 1, 0))
    limits = (16, 8)

    def query(kernel, config):
        queried.append(kernel)
        return limits[kernel]

    monkeypatch.setattr(torch.cuda, "current_device", lambda: next(devices))
    monkeypatch.setattr(
        cluster,
        "HardwareInfo",
        lambda device_id: SimpleNamespace(
            _get_device_function=lambda: device_id, _checkCudaErrors=lambda value: value
        ),
    )
    monkeypatch.setattr(cluster.driver, "cuFuncSetAttribute", lambda *args: None)
    monkeypatch.setattr(cluster.driver, "cuOccupancyMaxPotentialClusterSize", query)
    cache = cluster._query_max_cluster_size_for_device
    cache.cache_clear()
    try:
        assert [cluster._query_max_cluster_size() for _ in range(3)] == [16, 8, 16]
        assert queried == [0, 1]
    finally:
        cache.cache_clear()


@skip_pre_blackwell
def test_cluster_limit_query_without_prior_cuda_context() -> None:
    """Cluster-limit discovery via ``HardwareInfo._get_device_function`` and PrimTS
    ``cluster_limits`` must succeed without a prior thread-local CUDA context and restore
    the caller's null context."""
    pytest.importorskip("cutlass")
    script = """
import threading
import traceback
import torch
from cuda.bindings import driver
from tensorrt_llm._torch.attention.backends.prims_ts.common import hardware as prims_ts_hardware
from tensorrt_llm._torch.kernels.blackwell.top_k import single_pass_multi_cta_radix_topk_cluster

limit = single_pass_multi_cta_radix_topk_cluster._query_max_cluster_size()
assert limit > 0, limit

# Populate PyTorch CUDA on main thread so a fresh worker starts without a bound context.
buf = torch.empty(1, device="cuda:0")
del buf

results = []
errors = []

def worker():
    try:
        err, ctx_before = driver.cuCtxGetCurrent()
        assert err == driver.CUresult.CUDA_SUCCESS and (ctx_before is None or int(ctx_before) == 0)
        single_cta, max_cluster = prims_ts_hardware.cluster_limits(0)
        assert single_cta > 0 and max_cluster > 0, (single_cta, max_cluster)
        clusters_2 = prims_ts_hardware.query_max_active_clusters(0, 2)
        assert clusters_2 > 0, clusters_2
        err_after, ctx_after = driver.cuCtxGetCurrent()
        assert err_after == driver.CUresult.CUDA_SUCCESS and (ctx_after is None or int(ctx_after) == 0)
        results.append((single_cta, max_cluster, clusters_2))
    except Exception:
        errors.append(traceback.format_exc())

thread = threading.Thread(target=worker, daemon=True)
thread.start()
thread.join(timeout=30)
assert not thread.is_alive()
assert not errors, errors
assert len(results) == 1
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


@skip_pre_blackwell
@pytest.mark.skipif(
    not _sparse_kernels_available() or get_sm_version() not in (100, 103, 107),
    reason="DeepGEMM sparse MQA and fused Reindex require SM100, SM103 or SM107",
)
@torch.inference_mode()
def test_indexer_consumer_fused_equals_two_launches(monkeypatch):
    """A Reindex layer's decode in the fused launch, its source skipping the sparse logits schedule,
    selects what two launches select, eagerly and in graphs."""
    torch.manual_seed(4402)
    requests, tokens, page = 2, 6, 128
    next_n = tokens // requests
    width = 24576
    layout = _sparse_candidate_layout(NBLK, SB, topk=TOP_K)
    manager = _StridedOwner(
        layout, pack_rows(torch.randn(width, 128, device="cuda", dtype=torch.bfloat16), "index")
    )
    manager.max_total_draft_tokens = next_n - 1
    q, _, weights = _projected(tokens)
    metadata = CSA2TrtllmMetadata(max_num_requests=requests, max_num_tokens=tokens)
    metadata.kv_cache_manager = manager
    metadata.mapping = Mapping()
    metadata.is_cuda_graph = True
    metadata.csa2_kv_sources = {0: 0, 1: 0}
    metadata.csa2_num_context_requests = 0
    metadata.csa2_request_query_ranges = [(r * next_n, (r + 1) * next_n) for r in range(requests)]
    metadata.csa2_request_start_positions = [width - next_n - 1000 * r for r in range(requests)]
    metadata.csa2_request_lengths = [next_n] * requests
    metadata.csa2_global_max_positions = {0: width}
    metadata.csa2_global_page_sizes = {0: page}
    table = torch.stack([torch.randperm(width // page, device="cuda") for _ in range(requests)]).to(
        torch.int32
    )
    rows = torch.arange(requests, device="cuda").repeat_interleave(next_n)
    visible = torch.tensor(
        [width - 1000 * r - next_n + i + 1 for r in range(requests) for i in range(next_n)],
        device="cuda",
        dtype=torch.int32,
    )
    metadata.csa2_global_page_tables = {0: table}
    metadata.csa2_visible_lengths = {0: visible, 1: visible}
    metadata.csa2_token_requests = rows.to(torch.int64)
    metadata.csa2_decode_row_requests = rows.to(torch.int32)
    metadata.csa2_indices = {}
    metadata.csa2_candidates = {}
    metadata.csa2_candidate_blocks = {}
    metadata.csa2_candidate_counts = {}
    metadata.indexer_max_chunk_size = 16
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    state = CSA2ForwardState(
        metadata=metadata,
        swa_kv=torch.zeros(tokens, 512, device="cuda", dtype=torch.bfloat16),
        index_q=q,
        index_weights=weights,
    )
    source = CSA2Indexer(layout, 0, 32, 128)
    consumer = CSA2Indexer(layout, 1, 32, 128)
    assert consumer.top_k.decode_implementation == TopKImplementation.CUTE_DSL_RADIX
    calls, prebuilds = [], []
    original = rs.reindex_select_

    def counting(*args, **kwargs):
        launched = original(*args, **kwargs)
        if launched:
            calls.append(args[0].shape[0])
        return launched

    monkeypatch.setattr(rs, "reindex_select_", counting)
    prebuild = metadata.prebuild_sparse_schedule

    def counting_prebuild(*args, **kwargs):
        prebuilds.append(args[0])
        return prebuild(*args, **kwargs)

    monkeypatch.setattr(metadata, "prebuild_sparse_schedule", counting_prebuild)
    # Each path records its own consumers' use of the sparse logits schedule.
    schedule_needed = {False: {}, True: {}}

    def forward(fused):
        """The source publishes, then the consumer selects with the fused launch or two launches."""
        with monkeypatch.context() as patch:
            patch.setattr(indexer_module, "_SCHEDULE_NEEDED", schedule_needed[fused])
            if not fused:
                patch.setattr(rs, "_FUSED_SELECT_MAX_ROWS", 0)
            metadata._csa2_forward_serial = getattr(metadata, "_csa2_forward_serial", 0) + 1
            source(state, 0, tokens)
            return consumer(state, 0, tokens).clone()

    def both():
        return forward(False), forward(True)

    # The first forward records the consumer's fused select; later ones skip the prebuild.
    forward(True)
    for _ in range(2):
        calls.clear()
        prebuilds.clear()
        plain, fused = both()
        assert calls == [tokens]
        assert prebuilds == [0]
        assert torch.equal(fused, plain)
        assert int((plain >= 0).sum()) == tokens * TOP_K
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plain, fused = both()
    # Hold the projected inputs fixed to isolate replay of the page mapping and visibility.
    graph.replay()
    previous = plain.clone()
    table.copy_(table.roll(7, 1))
    visible.clamp_max_(8192)
    graph.replay()
    _plan_indexer(metadata)
    expected = forward(False)
    assert not torch.equal(plain, previous)
    assert torch.equal(plain, expected)
    assert torch.equal(fused, expected)
    assert int((plain >= 0).sum()) == tokens * TOP_K

    previous = expected
    q.neg_()
    graph.replay()
    expected = forward(False)
    assert not torch.equal(expected, previous)
    assert torch.equal(plain, expected)
    assert torch.equal(fused, expected)

    # The same shape must take the two-launch path where even an 8-CTA cluster cannot fit.
    calls.clear()
    monkeypatch.setattr(decode_select, "_max_cluster_size", lambda: 4)
    monkeypatch.setattr(rs, "_APPLIES", {})
    assert torch.equal(forward(True), expected)
    assert not calls


def test_sm103_indexer_suite_fails_closed_when_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    """All SM103 fast-path gates fail closed cleanly on non-SM103 GPUs or builds."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import full_logits as fl

    monkeypatch.setattr(
        torch.ops.trtllm, "csa2_indexer_sm103_supported", lambda: False, raising=False
    )
    monkeypatch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 100)

    assert not rs._sm103_reindex_available()
    assert rs.fused_select_max_rows() == rs._FUSED_SELECT_MAX_ROWS
    assert not fl.full_logits_covers(4, 2, 32, True)

    if torch.cuda.is_available():
        dummy_scores = torch.empty((4, 16384), dtype=torch.bfloat16, device="cuda")
        dummy_blocks = torch.empty((4, 2048), dtype=torch.int32, device="cuda")
        dummy_out = torch.empty((4, 512), dtype=torch.int32, device="cuda")
        assert not decode_select._sm103_mapped_radix_available(dummy_scores, 512)
        assert not decode_select.sm103_sparse_topk_blocks_supported(
            dummy_scores, dummy_blocks, 512, dummy_out
        )
        # Verify the op gate alone controlled the rejection on valid CUDA inputs.
        monkeypatch.setattr(
            torch.ops.trtllm, "csa2_indexer_sm103_supported", lambda: True, raising=False
        )
        assert decode_select._sm103_mapped_radix_available(dummy_scores, 512)
        assert decode_select.sm103_sparse_topk_blocks_supported(
            dummy_scores, dummy_blocks, 512, dummy_out
        )
        # Verify the operator escape hatch disables all SM103 fast paths even when the op reports True.
        from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import (
            DISABLE_SM103_INDEXER_ENV,
        )

        with monkeypatch.context() as env_patch:
            env_patch.setenv(DISABLE_SM103_INDEXER_ENV, "1")
            env_patch.setattr("tensorrt_llm._utils.get_sm_version", lambda: 103)
            assert not rs._sm103_reindex_available()
            assert rs.fused_select_max_rows() == rs._FUSED_SELECT_MAX_ROWS
            assert not decode_select._sm103_mapped_radix_available(dummy_scores, 512)
            assert not decode_select.sm103_sparse_topk_blocks_supported(
                dummy_scores, dummy_blocks, 512, dummy_out
            )
            assert not fl.full_logits_covers(4, 2, 32, True)


@skip_pre_blackwell
@pytest.mark.skipif(
    not _sparse_kernels_available() or get_sm_version() != 103,
    reason="SM103 native ReindexSelect and MappedRadixTopK cl22 require SM103",
)
@pytest.mark.parametrize("rows", [6, 24, 48])
@torch.inference_mode()
def test_sm103_reindex_select_and_mapped_radix_cl22_bitwise_exact(monkeypatch, rows):
    """SM103 ReindexSelect (CuTe-DSL + direct 16-stage native for M=6; native 1-wave for M=24/48)
    and MappedRadixTopK cl22 match references bit-for-bit."""
    assert torch.ops.trtllm.csa2_indexer_sm103_supported()
    torch.manual_seed(4403 + rows)
    next_n = 6
    requests = rows // next_n
    page = 128
    width = 24576
    layout = _sparse_candidate_layout(NBLK, SB, topk=TOP_K)
    manager = _StridedOwner(
        layout, pack_rows(torch.randn(width, 128, device="cuda", dtype=torch.bfloat16), "index")
    )
    setattr(manager, "max_total_draft_tokens", next_n - 1)
    q, _, weights = _projected(rows)
    metadata = CSA2TrtllmMetadata(max_num_requests=requests, max_num_tokens=rows)
    metadata.kv_cache_manager = manager
    metadata.mapping = Mapping()
    metadata.is_cuda_graph = True
    metadata.csa2_kv_sources = {0: 0, 1: 0}
    metadata.csa2_num_context_requests = 0
    metadata.csa2_request_query_ranges = [(r * next_n, (r + 1) * next_n) for r in range(requests)]
    metadata.csa2_request_start_positions = [width - next_n - 512 * r for r in range(requests)]
    metadata.csa2_request_lengths = [next_n] * requests
    metadata.csa2_global_max_positions = {0: width}
    metadata.csa2_global_page_sizes = {0: page}
    table = torch.stack([torch.randperm(width // page, device="cuda") for _ in range(requests)]).to(
        torch.int32
    )
    row_req = torch.arange(requests, device="cuda").repeat_interleave(next_n)
    visible = torch.tensor(
        [width - 512 * r - next_n + i + 1 for r in range(requests) for i in range(next_n)],
        device="cuda",
        dtype=torch.int32,
    )
    metadata.csa2_global_page_tables = {0: table}
    metadata.csa2_visible_lengths = {0: visible, 1: visible}
    metadata.csa2_token_requests = row_req.to(torch.int64)
    metadata.csa2_decode_row_requests = row_req.to(torch.int32)
    metadata.csa2_indices = {}
    metadata.csa2_candidates = {}
    metadata.csa2_candidate_blocks = {}
    metadata.csa2_candidate_counts = {}
    metadata.indexer_max_chunk_size = 16
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    state = CSA2ForwardState(
        metadata=metadata,
        swa_kv=torch.zeros(rows, 512, device="cuda", dtype=torch.bfloat16),
        index_q=q,
        index_weights=weights,
    )
    source = CSA2Indexer(layout, 0, 32, 128)
    consumer = CSA2Indexer(layout, 1, 32, 128)

    # Compare SM103 ReindexSelect against the 2-launch CuTe-DSL reference and assert launch counts.
    fused_calls: list[tuple] = []
    native_calls: list[bool] = []
    orig_fused = rs.reindex_select_
    orig_native = torch.ops.trtllm.csa2_reindex_select_sm103

    def record_fused(*args, **kwargs):
        fused_calls.append(args)
        return orig_fused(*args, **kwargs)

    def record_native(*args, **kwargs):
        native_calls.append(True)
        return orig_native(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(rs, "reindex_select_", record_fused)
        patch.setattr(torch.ops.trtllm, "csa2_reindex_select_sm103", record_native)
        metadata._csa2_forward_serial = 1
        source(state, 0, rows)
        sm103_out = consumer(state, 0, rows).clone()
    assert len(fused_calls) == 1
    if rows >= 24:
        assert len(native_calls) == 1

    with monkeypatch.context() as patch:
        patch.setattr(rs, "_FUSED_SELECT_MAX_ROWS", 0)
        patch.setattr(decode_select, "_sm103_mapped_radix_available", lambda *a: False)
        metadata._csa2_forward_serial = 2
        source(state, 0, rows)
        ref_out = consumer(state, 0, rows).clone()
    assert torch.equal(sm103_out, ref_out)

    # Directly exercise the 16-stage native launcher (rows <= 12) and table-row validation.
    q_arg, sf_q_arg, w_arg, pages_arg, tbl_arg, rr_arg, blk_arg, cnt_arg, pos_arg, _ = fused_calls[
        0
    ][:10]
    if rows == 6:
        direct_out = torch.empty_like(ref_out)
        orig_native(
            q_arg.contiguous(),
            sf_q_arg.contiguous(),
            w_arg.contiguous(),
            pages_arg,
            tbl_arg,
            rr_arg.contiguous(),
            blk_arg,
            cnt_arg.contiguous(),
            pos_arg,
            direct_out,
            True,
        )
        assert torch.equal(direct_out, ref_out)
        # Verify the 2-byte-aligned BF16 weights fallback matches aligned weights bit-for-bit.
        w_pad = torch.empty(rows * 32 + 1, dtype=torch.bfloat16, device="cuda")
        w_unaligned = w_pad[1:].view(rows, 32)
        w_unaligned.copy_(w_arg.contiguous())
        assert w_unaligned.data_ptr() % 4 == 2
        unaligned_out = torch.empty_like(ref_out)
        orig_native(
            q_arg.contiguous(),
            sf_q_arg.contiguous(),
            w_unaligned,
            pages_arg,
            tbl_arg,
            rr_arg.contiguous(),
            blk_arg,
            cnt_arg.contiguous(),
            pos_arg,
            unaligned_out,
            True,
        )
        assert torch.equal(unaligned_out, ref_out)
        # Reuse the six-row fixture to check the SM103 warp counts and the cold capture fallback.
        if (
            rs._ENABLE_PDL
            and torch.cuda.get_device_properties(q_arg.device).multi_processor_count == 152
            and decode_select._max_cluster_size() >= 16
        ):
            with monkeypatch.context() as patch:
                patch.setattr(rs, "_COUNTS_COMPILED", {})
                output = torch.empty_like(ref_out)
                inputs = list(fused_calls[0][:9])
                inputs[2] = w_arg.clone()
                inputs[7] = cnt_arg.clone()
                assert orig_fused(*inputs, output, pdl_hoist=True)
                default_key = (152, 16, q_arg.device.index, True)
                default = rs._SM107_COMPILED[default_key]
                for warmed in (False, True):
                    if warmed:
                        assert orig_fused(*inputs, output, pdl_hoist=True, warp_counts=True)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        assert orig_fused(*inputs, output, pdl_hoist=True, warp_counts=True)
                    assert (default_key in rs._COUNTS_COMPILED) == warmed
                    assert rs._SM107_COMPILED[default_key] is default
                    output.fill_(-2)
                    graph.replay()
                    assert torch.equal(output, ref_out)

                # All keys now tie. Short rows copy their positions and partial CTAs ignore padding.
                inputs[2].zero_()
                lengths = cnt_arg.new_tensor([0, 512, 513, 1025, 4097, 16383])
                inputs[7].view(-1).copy_(torch.minimum(cnt_arg.view(-1), lengths))
                output.fill_(-2)
                graph.replay()
                col = torch.arange(TOP_K, device=q_arg.device)
                expected = torch.where(col < inputs[7].view(-1, 1), pos_arg[:, :TOP_K], -1)
                assert torch.equal(output, expected)
    elif rows == 24:
        direct_out = torch.empty_like(ref_out)
        with pytest.raises(RuntimeError, match="table must be CUDA int32"):
            orig_native(
                q_arg.contiguous(),
                sf_q_arg.contiguous(),
                w_arg.contiguous(),
                pages_arg,
                tbl_arg[:1],
                rr_arg.contiguous(),
                blk_arg,
                cnt_arg.contiguous(),
                pos_arg,
                direct_out,
                True,
            )
        # Capture and replay native 24-row ReindexSelect with mutated page table & visible lengths.
        cap_native_calls: list[bool] = []
        with monkeypatch.context() as patch:
            patch.setattr(
                torch.ops.trtllm,
                "csa2_reindex_select_sm103",
                lambda *a, **kw: cap_native_calls.append(True) or orig_native(*a, **kw),
            )
            metadata._csa2_forward_serial = 3
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                source(state, 0, rows)
                captured = consumer(state, 0, rows)
        assert len(cap_native_calls) == 1
        # Mutate page table and shrink visible lengths (including short <=512 and partial-CTA rows).
        table.copy_(table.flip(1))
        visible.copy_(
            torch.tensor(
                [300 if i % 3 == 0 else (4000 if i % 3 == 1 else 12000) for i in range(rows)],
                device="cuda",
                dtype=torch.int32,
            )
        )
        graph.replay()
        replayed = captured.clone()
        with monkeypatch.context() as patch:
            patch.setattr(rs, "_FUSED_SELECT_MAX_ROWS", 0)
            patch.setattr(decode_select, "_sm103_mapped_radix_available", lambda *a: False)
            metadata._csa2_forward_serial = 4
            source(state, 0, rows)
            ref_replayed = consumer(state, 0, rows).clone()
        assert torch.equal(replayed, ref_replayed)

    # Also test MappedRadixTopK directly with ties, +/-0.0, partial counts, and non-identity positions.
    scores = torch.randn(rows, 16384, device="cuda", dtype=torch.bfloat16)
    scores[0, :2048] = 0.0
    scores[0, 2048:4096] = -0.0
    scores[1, ::3] = 1.5
    counts = torch.full((rows,), 16384, device="cuda", dtype=torch.int32)
    # Tie rows must have > 512 candidates so both +/-0.0 and 1.5 ties reach radix cutoff selection;
    # keep separate short rows (<= 512) for copy-and-pad coverage.
    counts[0] = 4096
    counts[1] = 8192
    counts[2] = 9001
    counts[3] = 512
    counts[4] = 257
    perm_pos = torch.randperm(16384, device="cuda", dtype=torch.int32)
    positions = (
        perm_pos[None, :] + torch.arange(rows, device="cuda", dtype=torch.int32)[:, None] * 17
    ).contiguous()
    out_cl22 = torch.empty((rows, TOP_K), device="cuda", dtype=torch.int32)
    out_ref = torch.empty_like(out_cl22)
    mr_calls: list[bool] = []
    orig_mr = torch.ops.trtllm.csa2_mapped_radix_topk_sm103

    def record_mr(*args, **kwargs):
        mr_calls.append(True)
        return orig_mr(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.ops.trtllm, "csa2_mapped_radix_topk_sm103", record_mr)
        decode_select.select_mapped_consumer_topk_(scores, counts, positions, out_cl22)
        assert len(mr_calls) == 1
        patch.setattr(decode_select, "_sm103_mapped_radix_available", lambda *a: False)
        decode_select.select_mapped_consumer_topk_(scores, counts, positions, out_ref)
        assert len(mr_calls) == 1
    assert torch.equal(out_cl22, out_ref)


@skip_pre_blackwell
@pytest.mark.skipif(
    not _sparse_kernels_available() or get_sm_version() != 107,
    reason="the SM107 fast ReindexSelect",
)
@pytest.mark.parametrize("next_n", [6, 1, 8])
@torch.inference_mode()
def test_sm107_reindex_select_is_bitwise(monkeypatch, next_n):
    """SM107 decode rows of one request take ReindexSelectSm107Kernel: ReindexSelectKernel's picks bit for bit, with and
    without the PDL hoist, eagerly and replayed."""
    torch.manual_seed(5107 + next_n)
    requests, rows = 1, next_n
    page, width = 128, 24576
    layout = _sparse_candidate_layout(NBLK, SB, topk=TOP_K)
    manager = _StridedOwner(
        layout, pack_rows(torch.randn(width, 128, device="cuda", dtype=torch.bfloat16), "index")
    )
    setattr(manager, "max_total_draft_tokens", next_n - 1)
    q, _, weights = _projected(rows)
    metadata = CSA2TrtllmMetadata(max_num_requests=requests, max_num_tokens=rows)
    metadata.kv_cache_manager = manager
    metadata.mapping = Mapping()
    metadata.is_cuda_graph = True
    metadata.csa2_kv_sources = {0: 0, 1: 0}
    metadata.csa2_num_context_requests = 0
    metadata.csa2_request_query_ranges = [(0, next_n)]
    metadata.csa2_request_start_positions = [width - next_n - 512]
    metadata.csa2_request_lengths = [next_n]
    metadata.csa2_global_max_positions = {0: width}
    metadata.csa2_global_page_sizes = {0: page}
    table = torch.randperm(width // page, device="cuda").to(torch.int32).view(1, -1)
    row_req = torch.zeros(rows, dtype=torch.int64, device="cuda")
    visible = torch.tensor(
        [width - 512 - next_n + i + 1 for i in range(next_n)], device="cuda", dtype=torch.int32
    )
    metadata.csa2_global_page_tables = {0: table}
    metadata.csa2_visible_lengths = {0: visible, 1: visible}
    metadata.csa2_token_requests = row_req
    metadata.csa2_decode_row_requests = row_req.to(torch.int32)
    metadata.csa2_indices = {}
    metadata.csa2_candidates = {}
    metadata.csa2_candidate_blocks = {}
    metadata.csa2_candidate_counts = {}
    metadata.indexer_max_chunk_size = 16
    metadata.indexer_q_split_threshold = -1
    _plan_indexer(metadata)
    state = CSA2ForwardState(
        metadata=metadata,
        swa_kv=torch.zeros(rows, 512, device="cuda", dtype=torch.bfloat16),
        index_q=q,
        index_weights=weights,
    )
    source = CSA2Indexer(layout, 0, 32, 128)
    consumer = CSA2Indexer(layout, 1, 32, 128)
    calls: list[tuple] = []
    original = rs.reindex_select_

    def record(*args, **kwargs):
        calls.append(args[:10])
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(rs, "reindex_select_", record)
        metadata._csa2_forward_serial = 1
        source(state, 0, rows)
        consumer(state, 0, rows)
    assert len(calls) == 1, "the consumer's decode rows take the one-launch select"
    args = calls[0]
    out = args[9]

    def run(hoist=False, fast=True):
        with monkeypatch.context() as patch:
            if not fast:
                patch.setattr(rs, "_sm107_applies", lambda *a: False)
            o = torch.full_like(out, -7)
            assert rs.reindex_select_(*args[:9], o, pdl_hoist=hoist)
            torch.cuda.synchronize()
            return o

    base = run(fast=False)
    assert int((base >= 0).sum()) == rows * TOP_K
    fast = run()
    hoisted = run(hoist=True)
    assert any(k[3] is False for k in rs._SM107_COMPILED) and any(k[3] for k in rs._SM107_COMPILED)
    assert torch.equal(fast, base) and torch.equal(hoisted, base)
    # replayed behind a PDL predecessor (a plain copy of the queries' scales), the hoisted form follows new queries
    sf_q = args[1]
    o = torch.full_like(out, -7)
    rs.reindex_select_(*args[:9], o, pdl_hoist=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sf_q.copy_(sf_q.clone())
        rs.reindex_select_(*args[:9], o, pdl_hoist=True)
    for trial in range(3):
        data = args[0].view(torch.uint8)
        data.copy_(torch.randint_like(data, 0, 256))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(o, run(fast=False)), trial
