# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import itertools
import weakref
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.qsa import kernels, prims_ts_core
from tensorrt_llm._torch.attention.backends.sparse.qsa.module import qsa_sparse_gqa_reference
from tensorrt_llm._torch.attention.backends.sparse.qsa.params import QSASparseParams
from tensorrt_llm._torch.attention.backends.sparse.qsa.prims_ts_core import (
    prims_ts_available,
    prims_ts_sparse_gqa,
    slice_request_boundaries,
)
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import (
    CUDAGraphRunner,
    CUDAGraphRunnerConfig,
    KeyType,
)
from tensorrt_llm.llmapi.llm_args import QSASparseAttentionConfig
from tensorrt_llm.mapping import Mapping

NUM_QO_HEADS = 12
NUM_KV_HEADS = 1
HEAD_DIM = 256
PAGE_SIZE = 32
COMPRESS_RATIO = 4
BLOCK_TOPK = 64
CONTEXT = 2048
PAGES_PER_REQUEST = CONTEXT // PAGE_SIZE


def _params(**overrides) -> QSASparseParams:
    kwargs = dict(
        index_n_heads=4,
        index_kv_heads=1,
        index_head_dim=128,
        token_topk=BLOCK_TOPK * COMPRESS_RATIO,
        compress_ratio=COMPRESS_RATIO,
    )
    kwargs.update(overrides)
    return QSASparseParams(**kwargs)


def test_sparse_core_backend_defaults_to_auto() -> None:
    assert _params().sparse_core_backend == "auto"
    assert _params().indexer_backend == "follow"
    assert _params(sparse_core_backend="prims_ts").sparse_core_backend == "prims_ts"
    with pytest.raises(ValueError, match="sparse_core_backend"):
        _params(sparse_core_backend="bogus")
    with pytest.raises(ValueError, match="indexer_backend"):
        _params(indexer_backend="bogus")


def _requires_prims_ts() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("PrimTS QToken sparse attention requires SM100/SM103/SM107")
    # The vendored package ships with TRT-LLM, so a missing kernel on a
    # supported GPU is a failure, not a skip.
    assert prims_ts_available()


def _make_case(query_lens: list[int], seed: int, kv_dtype: torch.dtype = torch.bfloat16):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    num_requests = len(query_lens)
    rows = sum(query_lens)
    num_pages = num_requests * PAGES_PER_REQUEST
    k_cache = torch.randn(
        num_pages, NUM_KV_HEADS, PAGE_SIZE, HEAD_DIM, dtype=torch.bfloat16, device=device
    ).to(kv_dtype)
    v_cache = torch.randn(
        num_pages, NUM_KV_HEADS, PAGE_SIZE, HEAD_DIM, dtype=torch.bfloat16, device=device
    ).to(kv_dtype)
    block_table = torch.randperm(num_pages, dtype=torch.int32, device=device).view(
        num_requests, PAGES_PER_REQUEST
    )
    q = torch.randn(rows, NUM_QO_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device)
    request_indices = torch.repeat_interleave(
        torch.arange(num_requests, dtype=torch.int32),
        torch.tensor(query_lens),
    )
    positions = torch.cat(
        [torch.arange(CONTEXT - length, CONTEXT, dtype=torch.int32) for length in query_lens]
    )
    block_ids = torch.full((rows, BLOCK_TOPK), -1, dtype=torch.int32)
    selected_tokens = torch.full(
        (rows, BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1), -1, dtype=torch.int32
    )
    for row in range(rows):
        position = int(positions[row])
        visible = (position + 1) // COMPRESS_RATIO
        chosen = torch.randperm(visible)[: min(BLOCK_TOPK, visible)]
        block_ids[row, : chosen.numel()] = chosen.to(torch.int32)
        tokens = (chosen[:, None] * COMPRESS_RATIO + torch.arange(COMPRESS_RATIO)).flatten()
        tail = torch.arange(visible * COMPRESS_RATIO, position + 1)
        tokens = torch.cat((tokens, tail))
        selected_tokens[row, : tokens.numel()] = tokens.to(torch.int32)
    metadata = SimpleNamespace(
        qsa_block_table=block_table,
        kv_cache_manager=SimpleNamespace(tokens_per_block=PAGE_SIZE),
    )
    return (
        q,
        k_cache,
        v_cache,
        block_table,
        block_ids.to(device),
        request_indices.to(device),
        positions.to(device),
        selected_tokens.to(device),
        metadata,
    )


def _kv_lens(positions: torch.Tensor, num_requests: int) -> torch.Tensor:
    return (positions + 1).view(num_requests, -1)[:, -1].contiguous()


def _sparse_gqa(q, k_cache, v_cache, block_table, block_ids, request_indices, positions, **kwargs):
    """Decode rows take per-request KV lengths; prefill rows take per-row metadata."""
    if kwargs["is_decode"]:
        seq_lens = _kv_lens(positions, block_table.shape[0])
        return prims_ts_sparse_gqa(
            q, k_cache, v_cache, block_table, block_ids, seq_lens=seq_lens, **kwargs
        )
    return prims_ts_sparse_gqa(
        q, k_cache, v_cache, block_table, block_ids, request_indices, positions, **kwargs
    )


@pytest.mark.parametrize(
    ("query_lens", "is_decode"),
    [
        ([37, 91], False),
        ([1] * 8, True),
    ],
    ids=["packed_prefill", "fixed_decode"],
)
def test_prims_ts_sparse_gqa_matches_reference(query_lens, is_decode) -> None:
    _requires_prims_ts()
    (
        q,
        k_cache,
        v_cache,
        block_table,
        block_ids,
        request_indices,
        positions,
        selected_tokens,
        metadata,
    ) = _make_case(query_lens, seed=1234 + len(query_lens))
    softmax_scale = HEAD_DIM**-0.5

    actual = _sparse_gqa(
        q,
        k_cache,
        v_cache,
        block_table,
        block_ids,
        request_indices,
        positions,
        page_size=PAGE_SIZE,
        max_seq_len_kv=CONTEXT,
        softmax_scale=softmax_scale,
        is_decode=is_decode,
    )
    expected = qsa_sparse_gqa_reference(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        selected_tokens=selected_tokens,
        request_indices=request_indices,
        metadata=metadata,
        softmax_scale=softmax_scale,
    )
    torch.cuda.synchronize()
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)


def test_slice_request_boundaries() -> None:
    cu_seq_lens = [37, 128, 131, 200]
    assert slice_request_boundaries(cu_seq_lens, 0, 200) == (0, 37, 128, 131, 200)
    assert slice_request_boundaries(cu_seq_lens, 0, 100) == (0, 37, 100)
    assert slice_request_boundaries(cu_seq_lens, 37, 128) == (0, 91)
    assert slice_request_boundaries(cu_seq_lens, 100, 140) == (0, 28, 31, 40)
    assert slice_request_boundaries(cu_seq_lens, 131, 200) == (0, 69)


def test_prims_ts_sparse_gqa_host_boundaries_match_readback() -> None:
    _requires_prims_ts()
    query_lens = [37, 91, 5]
    q, k_cache, v_cache, block_table, block_ids, request_indices, positions, _, _ = _make_case(
        query_lens, seed=99
    )
    kwargs = dict(
        page_size=PAGE_SIZE, max_seq_len_kv=CONTEXT, softmax_scale=HEAD_DIM**-0.5, is_decode=False
    )
    readback = prims_ts_sparse_gqa(
        q, k_cache, v_cache, block_table, block_ids, request_indices, positions, **kwargs
    )
    cu_seq_lens = list(itertools.accumulate(query_lens))
    host = prims_ts_sparse_gqa(
        q,
        k_cache,
        v_cache,
        block_table,
        block_ids,
        request_indices,
        positions,
        request_boundaries=slice_request_boundaries(cu_seq_lens, 0, sum(query_lens)),
        **kwargs,
    )
    torch.cuda.synchronize()
    assert torch.equal(readback, host)


def test_prefill_rows_share_plans_within_bucket() -> None:
    _requires_prims_ts()
    from tensorrt_llm._torch.attention.backends.sparse.qsa.prims_ts_core import _CORE

    kwargs = dict(
        page_size=PAGE_SIZE, max_seq_len_kv=CONTEXT, softmax_scale=HEAD_DIM**-0.5, is_decode=False
    )
    q, k_cache, v_cache, block_table, block_ids, request_indices, positions, _, _ = _make_case(
        [300, 200], seed=5
    )
    prims_ts_sparse_gqa(
        q, k_cache, v_cache, block_table, block_ids, request_indices, positions, **kwargs
    )
    plans = len(_CORE._plans)
    # 500 and 510 rows both pad to 512 rows and 256 routes.
    q2, _, _, block_table2, block_ids2, request_indices2, positions2, selected2, metadata = (
        _make_case([260, 250], seed=6)
    )
    out = prims_ts_sparse_gqa(
        q2, k_cache, v_cache, block_table2, block_ids2, request_indices2, positions2, **kwargs
    )
    assert len(_CORE._plans) == plans
    assert out.shape[0] == 510
    expected = qsa_sparse_gqa_reference(
        q=q2,
        k_cache=k_cache,
        v_cache=v_cache,
        selected_tokens=selected2,
        request_indices=request_indices2,
        metadata=metadata,
        softmax_scale=HEAD_DIM**-0.5,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)


def test_route_offsets_follow_layout_changes_without_replanning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _requires_prims_ts()
    import tensorrt_llm._torch.attention.backends.prims_ts.q_token_kv_block_sparse_metadata as fi_metadata

    kwargs = dict(
        page_size=PAGE_SIZE, max_seq_len_kv=CONTEXT, softmax_scale=HEAD_DIM**-0.5, is_decode=False
    )
    # Same row count and route count, different request boundaries.
    layouts = ([36, 92], [64, 64], [36, 92])
    cases = [_make_case(lens, seed=40 + i) for i, lens in enumerate(layouts)]
    k_cache, v_cache, block_table = cases[0][1], cases[0][2], cases[0][3]
    core = prims_ts_core._PrimsTSSparseCore()
    monkeypatch.setattr(prims_ts_core, "_CORE", core)
    monkeypatch.setattr(prims_ts_core, "_PREFILL_ROUTE_CACHE_SIZE", 2)
    wrapper_cls, workspace_size, make_qo_indptr = prims_ts_core._prims_ts_api()
    route_builder = mock.Mock(wraps=make_qo_indptr)
    monkeypatch.setattr(
        prims_ts_core, "_prims_ts_api", lambda: (wrapper_cls, workspace_size, route_builder)
    )

    def run(case, lens):
        q, _, _, _, block_ids, request_indices, positions, _, _ = case
        cu_seq_lens = list(itertools.accumulate(lens))
        return prims_ts_sparse_gqa(
            q,
            k_cache,
            v_cache,
            block_table,
            block_ids,
            request_indices,
            positions,
            request_boundaries=slice_request_boundaries(cu_seq_lens, 0, sum(lens)),
            **kwargs,
        )

    expected = [
        prims_ts_sparse_gqa(
            case[0], k_cache, v_cache, block_table, case[4], case[5], case[6], **kwargs
        ).clone()
        for case in cases
    ]
    assert route_builder.call_count == 2
    prepares = 0
    original = fi_metadata._prepare_q_token_kv_block_sparse_attention

    def counted(*args, **kw):
        nonlocal prepares
        prepares += 1
        return original(*args, **kw)

    fi_metadata._prepare_q_token_kv_block_sparse_attention = counted
    try:
        outputs = [run(case, lens).clone() for case, lens in zip(cases, layouts)]
        assert route_builder.call_count == 2
        # A hit leaves the insertion order intact, so a third layout evicts the first.
        new_layout = [48, 80]
        run(_make_case(new_layout, seed=43), new_layout)
        assert len(core._host_route_offsets) == 2
        assert route_builder.call_count == 3
        rebuilt = run(cases[0], layouts[0]).clone()
        assert route_builder.call_count == 4

        # Negative control: a different route count is a new plan and must
        # re-prepare, which shows the counter is live.
        control = _make_case([38, 92], seed=50)
        run(control, [38, 92])
    finally:
        fi_metadata._prepare_q_token_kv_block_sparse_attention = original
    torch.cuda.synchronize()
    assert prepares == 1
    assert route_builder.call_count == 5
    for out, ref in zip(outputs, expected):
        assert torch.equal(out, ref)
    assert torch.equal(rebuilt, expected[0])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_clamp_cast_fp8_matches_torch_for_packed_queries(dtype: torch.dtype) -> None:
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 requires SM89 or newer")

    qkv = torch.empty((9, 8, 256), dtype=dtype, device="cuda")
    q = qkv[:, :6]
    generator = torch.Generator(device=q.device).manual_seed(0)
    q.normal_(std=300, generator=generator)
    q[0, 0, :12] = torch.tensor(
        [
            float("nan"),
            float("inf"),
            -float("inf"),
            -512,
            -448,
            -0.0,
            0,
            2**-10,
            2**-9,
            1.0625,
            448,
            512,
        ],
        dtype=dtype,
        device=q.device,
    )
    kernel = mock.MagicMock()
    kernel.__getitem__.side_effect = kernels._qsa_clamp_cast_fp8_kernel.__getitem__
    for query, launches in ((q, 1), (q.transpose(1, 2), 0)):
        expected = query.clamp(-448, 448).to(torch.float8_e4m3fn).contiguous()
        kernel.reset_mock()
        with mock.patch.object(kernels, "_qsa_clamp_cast_fp8_kernel", kernel):
            actual = kernels.triton_qsa_clamp_cast_fp8(query)
        assert kernel.__getitem__.call_count == launches
        assert actual.is_contiguous()
        torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8))


def test_repeat_runs_skip_wrapper_validation() -> None:
    _requires_prims_ts()
    import tensorrt_llm._torch.attention.backends.prims_ts.q_token_kv_block_sparse_metadata as fi_metadata

    kwargs = dict(
        page_size=PAGE_SIZE, max_seq_len_kv=CONTEXT, softmax_scale=HEAD_DIM**-0.5, is_decode=False
    )
    cases = [_make_case([36, 92], seed=60 + i) for i in range(2)]
    # 192 rows need a larger workspace; the older plans plan again on it at their next eager run.
    larger = _make_case([40, 100], seed=70)
    # One K/V cache for every call, so the cases share a plan key.
    k_cache, v_cache, block_table = cases[0][1], cases[0][2], cases[0][3]
    pages = k_cache.shape[0]

    def run(
        case: tuple,
        positions_dtype: torch.dtype = torch.int32,
        k: torch.Tensor = k_cache,
        v: torch.Tensor = v_cache,
    ) -> torch.Tensor:
        q, _, _, _, block_ids, request_indices, positions, _, _ = case
        return prims_ts_sparse_gqa(
            q,
            k,
            v,
            block_table,
            block_ids,
            request_indices,
            positions.to(positions_dtype),
            **kwargs,
        )

    validated = []
    fail_next = []
    wrapper_cls = fi_metadata.QTokenKvBlockSparsePagedTSWrapper
    original = wrapper_cls.run

    def recorded(self, *args, validate: bool = True, **kw) -> torch.Tensor:
        validated.append(validate)
        result = original(self, *args, validate=validate, **kw)
        if fail_next:
            fail_next.pop()
            raise RuntimeError("injected launch failure")
        return result

    wrapper_cls.run = recorded
    try:
        core = prims_ts_core._PrimsTSSparseCore()
        with mock.patch.object(prims_ts_core, "_CORE", core):
            run(cases[0])
            run(cases[1])
            run(larger)
            run(cases[0])
            run(cases[0], torch.int64)
            run(cases[0], torch.int64)
            # Same storage with a new page geometry changes the ABI and is rejected.
            with pytest.raises((ValueError, RuntimeError)):
                run(
                    cases[0],
                    k=k_cache.view(2 * pages, 1, PAGE_SIZE // 2, HEAD_DIM),
                    v=v_cache.view(2 * pages, 1, PAGE_SIZE // 2, HEAD_DIM),
                )
            fail_next.append(True)
            with pytest.raises(RuntimeError, match="injected"):
                run(cases[0])
            run(cases[0])
            run(cases[0])
    finally:
        wrapper_cls.run = original
    torch.cuda.synchronize()
    # Validate once per plan and ABI: a repeat skips, a new plan key, a plan
    # rebuilt after workspace growth, a changed ABI, a rejected binding and a
    # failed launch each validate again.
    assert validated == [True, False, True, True, True, False, True, True, True, False]


def test_auto_gates_small_decode_batches() -> None:
    _requires_prims_ts()
    from tensorrt_llm._torch.attention.backends.sparse.qsa.prims_ts_core import (
        resolve_sparse_core_backend,
        use_prims_ts_indexer,
    )

    device = torch.device("cuda")
    k_cache = torch.empty(1, NUM_KV_HEADS, PAGE_SIZE, HEAD_DIM, dtype=torch.bfloat16, device=device)

    def core(backend, rows, is_decode):
        q = torch.empty(rows, NUM_QO_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device)
        return resolve_sparse_core_backend(
            _params(sparse_core_backend=backend),
            q=q,
            k_cache=k_cache,
            page_size=PAGE_SIZE,
            is_decode=is_decode,
            num_rows=rows,
        )

    def indexer(backend, rows, is_decode):
        q = torch.empty(rows, 4, 128, dtype=torch.bfloat16, device=device)
        return use_prims_ts_indexer(_params(sparse_core_backend=backend), q, is_decode=is_decode)

    assert core("auto", 1, True) == "triton"
    assert core("auto", 2, True) == "prims_ts"
    assert core("auto", 1, False) == "prims_ts"
    assert core("prims_ts", 1, True) == "prims_ts"
    # Rubin keeps decode on Triton; other parts take PrimTS from 32 rows.
    decode_wins = torch.cuda.get_device_capability(device) != (10, 7)
    assert not indexer("auto", 31, True)
    assert indexer("auto", 32, True) == decode_wins
    assert indexer("auto", 1, False)
    assert indexer("prims_ts", 1, True)
    assert not indexer("triton", 4096, False)
    q64 = torch.empty(64, 4, 128, dtype=torch.bfloat16, device=device)
    q31 = torch.empty(31, 4, 128, dtype=torch.bfloat16, device=device)
    assert not use_prims_ts_indexer(
        _params(sparse_core_backend="prims_ts", indexer_backend="triton"), q64
    )
    assert use_prims_ts_indexer(
        _params(sparse_core_backend="triton", indexer_backend="prims_ts"), q31, is_decode=True
    )
    assert not use_prims_ts_indexer(
        _params(sparse_core_backend="prims_ts", indexer_backend="auto"), q31, is_decode=True
    )
    assert not use_prims_ts_indexer(_params(), q64, tokens_per_block=48)
    assert use_prims_ts_indexer(_params(), q64, tokens_per_block=64)


def test_prefill_writes_into_caller_output() -> None:
    _requires_prims_ts()
    kwargs = dict(
        page_size=PAGE_SIZE, max_seq_len_kv=CONTEXT, softmax_scale=HEAD_DIM**-0.5, is_decode=False
    )
    for query_lens in ([128, 128], [37, 91]):
        q, k_cache, v_cache, block_table, block_ids, request_indices, positions, _, _ = _make_case(
            query_lens, seed=77
        )
        expected = prims_ts_sparse_gqa(
            q, k_cache, v_cache, block_table, block_ids, request_indices, positions, **kwargs
        ).clone()
        out = torch.full_like(q, float("nan"))
        result = prims_ts_sparse_gqa(
            q,
            k_cache,
            v_cache,
            block_table,
            block_ids,
            request_indices,
            positions,
            out=out,
            **kwargs,
        )
        torch.cuda.synchronize()
        assert result.data_ptr() == out.data_ptr()
        assert torch.equal(out, expected)


@pytest.mark.parametrize("is_decode", [False, True], ids=["packed_prefill", "fixed_decode"])
def test_prims_ts_sparse_gqa_fp8_kv_matches_reference(is_decode) -> None:
    _requires_prims_ts()
    query_lens = [1] * 8 if is_decode else [37, 91]
    q, k_cache, v_cache, block_table, block_ids, request_indices, positions, selected, metadata = (
        _make_case(query_lens, seed=4321, kv_dtype=torch.float8_e4m3fn)
    )
    softmax_scale = HEAD_DIM**-0.5
    actual = _sparse_gqa(
        q,
        k_cache,
        v_cache,
        block_table,
        block_ids,
        request_indices,
        positions,
        page_size=PAGE_SIZE,
        max_seq_len_kv=CONTEXT,
        softmax_scale=softmax_scale,
        is_decode=is_decode,
    )
    expected = qsa_sparse_gqa_reference(
        q=q,
        k_cache=k_cache.to(torch.bfloat16),
        v_cache=v_cache.to(torch.bfloat16),
        selected_tokens=selected,
        request_indices=request_indices,
        metadata=metadata,
        softmax_scale=softmax_scale,
    )
    torch.cuda.synchronize()
    # FP8 Q on the PrimTS side vs BF16 Q upcast on the reference side.
    torch.testing.assert_close(actual.float(), expected.float(), atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"])
def test_decode_graph_capture_replay(kv_dtype) -> None:
    _requires_prims_ts()
    q, k_cache, v_cache, block_table, block_ids, request_indices, positions, _, _ = _make_case(
        [1] * 4, seed=99, kv_dtype=kv_dtype
    )
    kwargs = dict(
        page_size=PAGE_SIZE, max_seq_len_kv=CONTEXT, softmax_scale=HEAD_DIM**-0.5, is_decode=True
    )
    out = torch.empty_like(q)
    # Eager run prepares the plan; capture must not need the host afterwards.
    _sparse_gqa(
        q, k_cache, v_cache, block_table, block_ids, request_indices, positions, out=out, **kwargs
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _sparse_gqa(
            q,
            k_cache,
            v_cache,
            block_table,
            block_ids,
            request_indices,
            positions,
            out=out,
            **kwargs,
        )
    q.copy_(torch.randn_like(q, dtype=torch.float32).to(q.dtype))
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    eager = _sparse_gqa(
        q, k_cache, v_cache, block_table, block_ids, request_indices, positions, **kwargs
    )
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_eager_replan_after_workspace_growth_records_the_launch_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _requires_prims_ts()
    core = prims_ts_core._PrimsTSSparseCore()
    monkeypatch.setattr(prims_ts_core, "_CORE", core)
    case = _make_case([4] * 8, seed=5)
    kwargs = dict(
        page_size=PAGE_SIZE, max_seq_len_kv=CONTEXT, softmax_scale=HEAD_DIM**-0.5, is_decode=True
    )
    expected = _sparse_gqa(*case[:7], **kwargs)
    workspace = core._workspace
    prepared = next(iter(core._plans.values())).wrapper._prepared_plan
    offsets = prepared._attention_plan._qo_indptr
    assert workspace is not None and offsets is not None
    workspace_ptr, offsets_ptr = workspace.data_ptr(), offsets.data_ptr()
    workspace_size, device = workspace.numel(), workspace.device
    del workspace, prepared, offsets

    # Check allocator registration directly. Reuse of a particular freed block
    # depends on allocator state and cannot serve as a reliable assertion.
    recorded = {}
    original_record_stream = torch.Tensor.record_stream

    def record_stream(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
        recorded[tensor.data_ptr()] = stream
        original_record_stream(tensor, stream)

    monkeypatch.setattr(torch.Tensor, "record_stream", record_stream)
    consumer = torch.cuda.Stream()
    consumer.wait_stream(torch.cuda.current_stream())
    done = torch.cuda.Event()
    with torch.cuda.stream(consumer):
        _sparse_gqa(*case[:7], **kwargs)
        core._workspace_for(workspace_size + 1, device)
        assert recorded == {}, "the plan keeps its workspace when the core outgrows it"
        # The next eager run plans again on the grown workspace and releases the old plan.
        actual = _sparse_gqa(*case[:7], **kwargs)
        done.record()
    done.synchronize()

    assert recorded[workspace_ptr] == consumer
    assert recorded[offsets_ptr] == consumer
    assert torch.equal(actual, expected)
    assert [plan.workspace for plan in core._plans.values()] == [core._workspace]


def test_decode_capture_after_workspace_growth_keeps_its_eager_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A decode shape planned before a prefill grew the workspace is captured without another
    eager run, and its graph keeps the old workspace after an eager run plans the shape again."""
    _requires_prims_ts()
    kwargs = dict(page_size=PAGE_SIZE, max_seq_len_kv=CONTEXT, softmax_scale=HEAD_DIM**-0.5)
    large_prefill = _make_case([1024, 1021], seed=4)
    q, k_cache, v_cache, block_table, block_ids, request_indices, positions, _, _ = _make_case(
        [4] * 8, seed=5
    )
    core = prims_ts_core._PrimsTSSparseCore()
    monkeypatch.setattr(prims_ts_core, "_CORE", core)
    out = torch.empty_like(q)

    def decode() -> torch.Tensor:
        return _sparse_gqa(
            q, k_cache, v_cache, block_table, block_ids, request_indices, positions,
            out=out, is_decode=True, **kwargs,
        )  # fmt: skip

    decode()
    torch.cuda.synchronize()
    expected = out.clone()
    decode_plan = next(iter(core._plans.values()))
    _sparse_gqa(*large_prefill[:7], is_decode=False, **kwargs)
    assert core._workspace is not decode_plan.workspace, "the prefill must grow the workspace"

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode()
    workspace = weakref.ref(decode_plan.workspace)
    del decode_plan
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, expected)

    decode()
    torch.cuda.synchronize()
    assert torch.equal(out, expected)
    assert all(plan.workspace is core._workspace for plan in core._plans.values())
    gc.collect()
    assert workspace() is not None, "the graph keeps the workspace it was captured with"
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, expected)


@pytest.mark.parametrize("managed", [True, False], ids=["runner", "raw-graph"])
def test_decode_graph_replay_survives_prefill_workspace_growth(
    monkeypatch: pytest.MonkeyPatch, managed: bool
) -> None:
    """A prefill that grows the shared workspace keeps captured decode plans alive.

    Replay reads device tensors the decode plan owns besides its workspace,
    such as its query offsets; were the plan dropped, later allocations would
    reuse that storage under the graph.
    """
    _requires_prims_ts()
    kwargs = dict(page_size=PAGE_SIZE, max_seq_len_kv=CONTEXT, softmax_scale=HEAD_DIM**-0.5)
    small_prefill = _make_case([64, 64], seed=3)
    large_prefill = _make_case([1024, 1021], seed=4)
    q, k_cache, v_cache, block_table, block_ids, request_indices, positions, _, _ = _make_case(
        [4] * 8, seed=5
    )
    core = prims_ts_core._PrimsTSSparseCore()
    monkeypatch.setattr(prims_ts_core, "_CORE", core)
    _sparse_gqa(*small_prefill[:7], is_decode=False, **kwargs)
    eager_plan = weakref.ref(next(iter(core._plans.values())).wrapper._prepared_plan)
    out = torch.empty_like(q)

    def forward(_inputs: dict[str, object]) -> torch.Tensor:
        return _sparse_gqa(
            q, k_cache, v_cache, block_table, block_ids, request_indices, positions,
            out=out, is_decode=True, **kwargs,
        )  # fmt: skip

    forward({})
    torch.cuda.synchronize()
    expected = out.clone()

    runner = None
    if managed:
        runner = CUDAGraphRunner(
            CUDAGraphRunnerConfig(
                use_cuda_graph=True,
                cuda_graph_padding_enabled=False,
                cuda_graph_batch_sizes=[8],
                max_cuda_graph_batch_size=8,
                max_beam_width=1,
                max_num_tokens=q.shape[0],
                spec_config=None,
                use_mrope=False,
                original_max_total_draft_tokens=0,
                enable_attention_dp=False,
                is_encoder_decoder=False,
                batch_size=8,
                mapping=Mapping(),
                dist=None,
                sparse_attention_config=QSASparseAttentionConfig(),
            )
        )
        key = KeyType(batch_size=8, draft_len=3)
        runner.capture(key, forward, {"attn_metadata": object()})
        graph = runner.graphs[key]
    else:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward({})

    assert core._workspace is not None
    workspace = weakref.ref(core._workspace)
    wrapper = next(reversed(core._plans.values())).wrapper
    prepared = weakref.ref(wrapper._prepared_plan)
    # A later eager ABI can replace the wrapper's prepared state before growth.
    _sparse_gqa(
        q, k_cache, v_cache, block_table, block_ids, request_indices, positions.to(torch.int64),
        out=out, is_decode=True, **kwargs,
    )  # fmt: skip
    assert wrapper._prepared_plan is not prepared()
    del wrapper
    _sparse_gqa(*large_prefill[:7], is_decode=False, **kwargs)
    assert core._workspace is not workspace(), "the large prefill must grow the workspace"
    # The next eager runs plan again on the grown workspace and release the old plans.
    _sparse_gqa(*small_prefill[:7], is_decode=False, **kwargs)
    forward({})
    gc.collect()
    assert eager_plan() is None
    assert prepared() is not None
    assert workspace() is not None
    # Small allocations that would take over any storage the decode plan released.
    filler = [torch.full((64,), -(2**30), dtype=torch.int32, device=q.device) for _ in range(4096)]
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    del filler
    assert torch.equal(out, expected)
    if runner is not None:
        replay_done = torch.cuda.Event()
        with torch.cuda.stream(torch.cuda.Stream()):
            graph.replay()
            replay_done.record()
        runner.clear()
        assert replay_done.query()
        assert prepared() is None
        assert workspace() is None


def test_decode_rows_get_exact_plans(monkeypatch: pytest.MonkeyPatch) -> None:
    _requires_prims_ts()
    core = prims_ts_core._PrimsTSSparseCore()
    monkeypatch.setattr(prims_ts_core, "_CORE", core)

    kwargs = dict(
        page_size=PAGE_SIZE, max_seq_len_kv=CONTEXT, softmax_scale=HEAD_DIM**-0.5, is_decode=True
    )
    q, k_cache, v_cache, block_table, block_ids, request_indices, positions, selected, metadata = (
        _make_case([1] * 5, seed=7)
    )
    # Run the larger decode first, so the smaller one fits in its workspace.
    out = _sparse_gqa(
        q, k_cache, v_cache, block_table, block_ids, request_indices, positions, **kwargs
    )
    assert len(core._plans) == 1
    out_three_rows = _sparse_gqa(
        q[:3],
        k_cache,
        v_cache,
        block_table[:3],
        block_ids[:3],
        request_indices[:3],
        positions[:3],
        **kwargs,
    )
    assert len(core._plans) == 2
    assert out.shape[0] == 5
    expected = qsa_sparse_gqa_reference(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        selected_tokens=selected,
        request_indices=request_indices,
        metadata=metadata,
        softmax_scale=HEAD_DIM**-0.5,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_three_rows, expected[:3], atol=2e-2, rtol=2e-2)


def test_decode_rows_derive_requests_from_seq_lens() -> None:
    _requires_prims_ts()
    kwargs = dict(
        page_size=PAGE_SIZE, max_seq_len_kv=CONTEXT, softmax_scale=HEAD_DIM**-0.5, is_decode=True
    )
    # Speculative verification: two consecutive rows per request.
    q, k_cache, v_cache, block_table, block_ids, request_indices, positions, selected, metadata = (
        _make_case([2] * 4, seed=11)
    )
    seq_lens = _kv_lens(positions, 4)
    out = prims_ts_sparse_gqa(
        q, k_cache, v_cache, block_table, block_ids, seq_lens=seq_lens, **kwargs
    )
    expected = qsa_sparse_gqa_reference(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        selected_tokens=selected,
        request_indices=request_indices,
        metadata=metadata,
        softmax_scale=HEAD_DIM**-0.5,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
    with pytest.raises(ValueError, match="request-aligned"):
        prims_ts_sparse_gqa(
            q[:7], k_cache, v_cache, block_table, block_ids[:7], seq_lens=seq_lens, **kwargs
        )
    with pytest.raises(ValueError, match="seq_lens"):
        prims_ts_sparse_gqa(
            q, k_cache, v_cache, block_table, block_ids, request_indices, positions, **kwargs
        )
    with pytest.raises(ValueError, match="seq_lens"):
        prims_ts_sparse_gqa(
            q,
            k_cache,
            v_cache,
            block_table,
            block_ids,
            request_indices,
            positions,
            seq_lens=seq_lens,
            **{**kwargs, "is_decode": False},
        )


_ARITY_ERROR = (
    "Mismatched number of arguments when calling: `run_fixed(...)`. Expected {} but got 0 arguments"
)


def _metadata_module_raising(message: str, error_type: type[Exception]):
    def run_fixed(*args):
        raise error_type(message)

    return lambda: SimpleNamespace(run_fixed=run_fixed)


def test_metadata_module_probe_reports_mismatch(monkeypatch) -> None:
    import tensorrt_llm._torch.attention.backends.prims_ts.q_token_kv_block_sparse_metadata as fi_metadata
    from tensorrt_llm._torch.attention.backends.sparse.qsa import prims_ts_core

    cases = (
        (_ARITY_ERROR.format(prims_ts_core._METADATA_RUN_FIXED_ARGS), TypeError, None),
        (_ARITY_ERROR.format(13), TypeError, "does not match the vendored tree"),
        ("JIT compilation is disabled via FLASHINFER_DISABLE_JIT", RuntimeError, "unavailable"),
    )
    try:
        for message, error_type, expected in cases:
            monkeypatch.setattr(
                fi_metadata,
                "_get_prims_ts_q_token_kv_block_sparse_metadata_module",
                _metadata_module_raising(message, error_type),
            )
            prims_ts_core._metadata_module_reason.cache_clear()
            reason = prims_ts_core._metadata_module_reason()
            if expected is None:
                assert reason is None
            else:
                assert expected in reason and message in reason
    finally:
        prims_ts_core._metadata_module_reason.cache_clear()


def test_metadata_module_build_failure_reports_unavailable(monkeypatch) -> None:
    import tensorrt_llm._torch.attention.backends.prims_ts.q_token_kv_block_sparse_metadata as fi_metadata
    from tensorrt_llm._torch.attention.backends.sparse.qsa import prims_ts_core

    def build_and_load():
        raise OSError("nvcc not found")

    monkeypatch.setattr(
        fi_metadata, "_get_prims_ts_q_token_kv_block_sparse_metadata_module", build_and_load
    )
    prims_ts_core._metadata_module_reason.cache_clear()
    try:
        reason = prims_ts_core._metadata_module_reason()
        assert "unavailable" in reason and "nvcc not found" in reason
    finally:
        prims_ts_core._metadata_module_reason.cache_clear()


def test_metadata_module_mismatch_falls_back_to_triton(monkeypatch) -> None:
    _requires_prims_ts()
    import tensorrt_llm._torch.attention.backends.prims_ts.q_token_kv_block_sparse_metadata as fi_metadata
    from tensorrt_llm._torch.attention.backends.sparse.qsa import prims_ts_core

    warnings = []
    monkeypatch.setattr(
        prims_ts_core,
        "logger",
        SimpleNamespace(warning_once=lambda *msg, key: warnings.append(key)),
    )
    monkeypatch.setattr(
        fi_metadata,
        "_get_prims_ts_q_token_kv_block_sparse_metadata_module",
        _metadata_module_raising(_ARITY_ERROR.format(13), TypeError),
    )
    device = torch.device("cuda")
    q = torch.empty(4, NUM_QO_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device)
    k_cache = torch.empty(1, NUM_KV_HEADS, PAGE_SIZE, HEAD_DIM, dtype=torch.bfloat16, device=device)

    def resolve(backend):
        return prims_ts_core.resolve_sparse_core_backend(
            _params(sparse_core_backend=backend),
            q=q,
            k_cache=k_cache,
            page_size=PAGE_SIZE,
            is_decode=True,
            num_rows=4,
        )

    prims_ts_core._metadata_module_reason.cache_clear()
    try:
        assert resolve("auto") == "triton"
        assert resolve("auto") == "triton"
        assert warnings == ["qsa_prims_ts_unavailable", "qsa_prims_ts_unavailable"]
        with pytest.raises(RuntimeError, match="does not match the vendored tree"):
            resolve("prims_ts")
    finally:
        prims_ts_core._metadata_module_reason.cache_clear()
