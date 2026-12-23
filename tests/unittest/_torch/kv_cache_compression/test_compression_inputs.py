# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoder query capture and compression buffer lifetimes."""

from contextlib import contextmanager
from functools import partial, partialmethod
from types import SimpleNamespace as Namespace
from unittest.mock import Mock, patch

import pytest
import torch
from _torch.pyexecutor.engine.runners.decoder.test_inputs import input_preparer_and_kv_cache
from _torch.pyexecutor.engine.runners.decoder.test_runner import _make_decoder_runner
from _torch.pyexecutor.engine_test_utils import _create_request_with_tokens, _make_request_stub
from torch.utils._python_dispatch import TorchDispatchMode

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.backends.interface import AttentionInputType, AttentionMetadata
from tensorrt_llm._torch.kv_cache_compression.inputs import QueryPhase as Phase
from tensorrt_llm._torch.kv_cache_compression.inputs import (
    QueryReusePolicy,
    QueryWindows,
    QueryWindowSpec,
)
from tensorrt_llm._torch.kv_cache_compression.query_sources import QuerySource
from tensorrt_llm._torch.kv_cache_compression.runtime import bind_compression_manager
from tensorrt_llm._torch.pyexecutor import _util, device_copy
from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderReplay
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
from tensorrt_llm._torch.pyexecutor.engine.runners.interface import ScheduledInputs
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    KVCacheCompressionManager,
    ResourceManager,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType as Resource
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode as Mode
from tensorrt_llm._torch.utils import model_extra_attrs
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
from tensorrt_llm.mapping import Mapping

from .conftest import make_fake_v2, make_request

POLICY = Resource.KV_CACHE_COMPRESSION_MANAGER
RECOMPUTE = QueryReusePolicy.RECOMPUTE_WINDOW


def _q(rows, width=6, *, device="cpu", dtype=torch.float32):
    return torch.arange(rows * width, device=device).reshape(rows, width).to(dtype)


def _request(slot=0, end=1, start=0, count=None):
    return make_request(
        slot,
        py_seq_slot=slot,
        py_prompt_len=end,
        orig_prompt_len=end,
        prompt_len=end,
        context_current_position=start,
        context_chunk_size=end - start if count is None else count,
        is_first_context_chunk=True,
        py_request_resources_released=False,
        is_finished=False,
    )


def _windows(width=1, device="cpu", *, phase=Phase.CONTEXT, overlap=False):
    sources = {
        (1, "q"): QuerySource((2, 3, torch.float32), Mock()),
        (3, "q"): QuerySource((1, 4, torch.float32), Mock()),
    }
    spec = QueryWindowSpec((1, 3), width, phase)
    return QueryWindows(spec, 2, sources, device=device, overlap=overlap)


def _cpu_storage():
    return patch.object(
        QueryWindows, "__init__", partialmethod(QueryWindows.__init__, device="cpu")
    )


def _bind_cpu(layer, width=1, engine=None, *, phase=Phase.CONTEXT, end=None):
    with _cpu_storage():
        spec = QueryWindowSpec((1,), width, phase, end=end)
        return QueryWindows.bind(spec, engine or _engine(layer), capacity=2)


def _packed(*requests):
    return Namespace(
        request_ids=[r.py_request_id for r in requests],
        prompt_lens=[r.context_chunk_size for r in requests],
        num_contexts=len(requests),
        is_cuda_graph=False,
    )


def _policy(windows=None, *, spec=None):
    manager = KVCacheCompressionManager(Namespace(changes_physical_kv_length=False))
    manager.query_windows, manager.query_window_spec = windows, spec
    return manager


def _batch(*, chunks=(), final=(), generation=()):
    batch = ScheduledRequests()
    batch.context_requests_chunking = list(chunks)
    batch.context_requests_last_chunk = list(final)
    batch.generation_requests = list(generation)
    return batch


def _prepare(windows, *requests):
    _policy(windows).prepare_resources(_batch(chunks=requests))
    return _packed(*requests)


def _step(manager, batch, q, *, order=None, lengths=None):
    manager.prepare_resources(batch)
    md = _packed(*(order or batch.context_requests or batch.generation_requests))
    md.num_contexts = len(batch.context_requests)
    if lengths is not None:
        md.seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cpu")
    with _forward(md):
        manager.query_windows.record(1, q)
    return batch


def _check(windows, req, expected, layer=1):
    with windows.query_window(req, layer) as rows:
        if expected is None:
            assert rows is None
        else:
            assert rows.dtype == expected.dtype
            assert torch.equal(
                rows.flatten(1).view(torch.uint8), expected.flatten(1).view(torch.uint8)
            )


def _forward(metadata):
    return model_extra_attrs({"attention_metadata": lambda: metadata})


@pytest.fixture
def host_copies():
    """Emulate the pitched DMA on CPU. CUDA cases use the real copy."""

    def copy(site, dst, src, stream, src_start, dst_start, count):
        assert site == device_copy.CopySite.KVCC_QUERY
        rows = dst.view(torch.uint8).numpy().reshape(len(dst), -1)
        source = src.view(torch.uint8).numpy().reshape(len(src), -1)
        rows[dst_start : dst_start + count] = source[src_start : src_start + count, : rows.shape[1]]
        return True

    copies = Mock(side_effect=copy)
    with patch.object(device_copy, "row_copier", side_effect=lambda *args: partial(copies, *args)):
        yield copies


@pytest.mark.cpu_only
def test_cross_chunk_query_uses_packed_rows_and_only_query_columns(host_copies):
    windows = _windows(64)
    first, second, dummy = _request(0, 1000, 768, 192), _request(1, 2), _request(9, 1)
    dummy.is_dummy = True
    _prepare(windows, first, second, dummy)
    # The decoder reorders the requests and pads after one generation token.
    md = _packed(second, dummy, first)
    md.request_ids.append(7)
    md.prompt_lens.append(1)
    query = _q(197, 12)
    with _forward(md):
        windows.record(1, query)
        assert [call.args[-1] for call in host_copies.call_args_list] == [2, 24]
        _check(windows, second, query[:2, :6])
        windows.record(1, query)
        _check(windows, first, None)  # Duplicate writes cannot fill a gap.
    first.is_first_context_chunk = False
    first.context_current_position, first.context_chunk_size = 960, 40
    tail = _q(40)
    _step(_policy(windows), _batch(chunks=[first]), tail)
    _check(windows, first, torch.cat([query[171:195, :6], tail]))
    _check(windows, first, None, layer=3)


@pytest.mark.cpu_only
@pytest.mark.parametrize("dp", [False, True], ids=["tp", "attention-dp"])
@pytest.mark.parametrize("rank", [0, 1])
def test_queries_follow_local_forward_order_and_ignore_foreign_ids(dp, rank, host_copies):
    layer, other = _attention(), _attention()
    other.layer_idx = 3
    engine = _engine(torch.nn.ModuleList([layer, other]))
    engine.mapping = Mapping(world_size=2, rank=rank, tp_size=2, enable_attention_dp=dp)
    with _cpu_storage():
        windows = QueryWindows.bind(QueryWindowSpec((1, 3), 1), engine, capacity=2)
    a, b = _request(), _request(1, 2)
    a.py_request_id = 10 * rank if dp else 0
    b.py_request_id = a.py_request_id + 1
    x, q = _q(3, 12) + rank * 100, _q(3)
    md = _prepare(windows, a, b)
    with _forward(md):
        layer(torch.arange(3), x, md)
        with _forward(_packed(_request(8, 1), b)):
            windows.record(3, q)
        _check(windows, a, None, 3)
    with _forward(_packed(b, a)):
        windows.record(3, q[:-1])
        _check(windows, b, None, 3)
        windows.record(3, q)
    _check(windows, a, x[:1, :6] + 10)
    _check(windows, b, x[2:, :6] + 10)
    _check(windows, a, q[2:], 3)
    _check(windows, b, q[1:2], 3)
    assert host_copies.call_count == 4
    windows.close()
    assert "preprocess_qkv" not in vars(layer)


@pytest.mark.cpu_only
def test_one_row_replay_and_cancellation_invalidate_old_plans(host_copies):
    windows, query = _windows(), _q(1, 4)
    manager = ResourceManager({POLICY: _policy(windows)})
    first, second = _request(0, 5, 4), _request()
    with _forward(_prepare(windows, first)):
        windows.record(3, query)
        windows.record(1, _q(1))
        with windows.query_window(first, 3) as rows, windows.query_window(first, 1) as other:
            address = rows.data_ptr()
            assert other is not None and torch.equal(rows.flatten(1), query)
            with pytest.raises(RuntimeError, match="already in use"):
                windows.record(3, query)
    first.prompt_len, first.context_current_position, first.context_chunk_size = 6, 0, 5
    with _forward(_prepare(windows, first)):
        windows.record(3, query)
        _check(windows, first, None, 3)
        manager.free_resources(first)
        windows.record(3, query)
    with _forward(_prepare(windows, second)):
        windows.record(3, query + 1)
    with pytest.raises(RuntimeError, match="does not belong"):
        _check(windows, first, None, 3)
    with windows.query_window(second, 3) as rows:
        assert rows.data_ptr() == address
        assert torch.equal(rows.flatten(1), query + 1)


@pytest.mark.cpu_only
def test_reused_prefix_contributes_only_computed_rows(host_copies):
    windows = _windows(2)
    full, partial = _request(0, 10, 8), _request(1, 10, 9)
    query = _q(3, 4)
    with _forward(_prepare(windows, partial, full)):
        windows.record(3, query)
    _check(windows, full, query[1:], 3)
    _check(windows, partial, None, 3)
    full.py_ced_replay = EncoderReplay(request_id=0, cache_identity=0, global_end=8, start=6)
    with (
        _forward(_prepare(windows, partial, full)),
        patch.object(windows, "_plan_copies", wraps=windows._plan_copies) as plan,
    ):
        windows.record(3, query)
        windows.record(1, torch.zeros(3, 6))
        plan.assert_called_once()
    _check(windows, full, None, 3)


@pytest.mark.cpu_only
def test_mismatched_dtype_skips_capture_but_invalid_rows_fail():
    windows, req = _windows(), _request()
    md = _prepare(windows, req)
    for q in (
        torch.zeros(1, 4, dtype=torch.float16),
        torch.zeros(1, 3),
        torch.zeros(1, 2, 2),
        torch.zeros(1, 8)[:, ::2],
        torch.zeros(0, 4),
    ):
        with _forward(md):
            windows.record(3, q)
    _check(windows, req, None, 3)
    md = _prepare(windows, req)
    md.prompt_lens[0] = 2
    with _forward(md), pytest.raises(ValueError, match="packed"):
        windows.record(3, torch.zeros(1, 4))
    req.context_chunk_size = 2
    with _forward(md), pytest.raises(ValueError, match="outside"):
        windows.record(3, torch.zeros(1, 4))


def _attention():
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.layer_idx, layer.register_to_config = 1, True
    layer.mapping = layer.mapping_o = Namespace(has_cp_helix=lambda: False)
    layer.qkv_proj = torch.nn.Identity()
    layer.qkv_proj.dtype = torch.float32
    layer.attn_output_gate = layer.rope_fusion = layer.use_gqa_decode_fmha = False
    layer.num_heads, layer.head_dim, layer.q_size, layer.kv_size = 2, 3, 6, 3
    layer.rotary_emb = lambda positions, values: (values[0] + 10, values[1])
    layer.sparse_attn_hooks, layer.support_fused_qkv = None, False
    layer.forward_impl = lambda query, *args, **kwargs: query
    layer.o_proj = lambda output, **kwargs: output
    return layer


def _engine(model):
    args = Namespace(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.DISABLED, torch_compile_config=None
    )
    return Namespace(mapping=Mapping(), model=model, spec_config=None, llm_args=args)


@pytest.mark.cpu_only
def test_attention_observer_reads_only_materialized_queries(host_copies):
    layer, req = _attention(), _request(0, 3)
    x, pos = _q(3, 12), torch.arange(3)
    baseline = layer(pos, x, _packed(req))
    windows = _bind_cpu(layer, phase=Phase.BOTH)
    md = _prepare(windows, req)
    with _forward(md):
        layer(None, x, md)
        with patch.object(md, "is_cuda_graph", True):
            layer(pos, x, md)
        host_copies.assert_not_called()
        assert torch.equal(layer(pos, x, md), baseline)
    _check(windows, req, x[-1:, :6] + 10)
    windows.prepare_batch(_batch(generation=[req]))
    md.num_contexts = 0
    with (
        _forward(md),
        patch.object(layer, "o_proj", side_effect=RuntimeError("forward failed")),
        pytest.raises(RuntimeError, match="forward failed"),
    ):
        layer(pos[:1], x[:1], md)
    windows.release(req)
    with pytest.raises(RuntimeError, match="does not belong"):
        _check(windows, req, None)
    windows.close()
    assert "preprocess_qkv" not in vars(layer)
    host_copies.reset_mock()
    md = _packed(req)
    with patch.object(Attention, "preprocess_qkv") as preprocess:
        windows = _bind_cpu(layer)
        with _forward(_prepare(windows, req)):
            preprocess.return_value = (x, None, None, None, Namespace(fold=object()))
            layer(pos, x, md)
            host_copies.assert_not_called()
            preprocess.return_value = (x + 20, None, None, None, None)
            layer(pos, x, md)
        _check(windows, req, x[-1:, :6] + 20)
        windows.close()


@pytest.mark.cpu_only
def test_missing_provider_and_ineligible_engine_have_no_storage():
    duplicate = torch.nn.ModuleList([_attention(), _attention()])
    fused, skipped, custom = _attention(), _attention(), _attention()
    fused.rope_fusion, skipped.skip_rope, custom.preprocess_qkv = True, True, Mock()
    engines = [_engine(m) for m in (torch.nn.Identity(), duplicate, fused, skipped, custom)]
    compiled, graph, cp = (_engine(_attention()) for _ in range(3))
    compiled.llm_args.torch_compile_config = object()
    graph.llm_args.prefill_cuda_graph_backend = PrefillCudaGraphBackend.PIECEWISE
    cp.mapping = Mapping(world_size=2, cp_size=2)
    with patch.object(QueryWindows, "__init__", side_effect=AssertionError):
        for engine in [*engines, compiled, graph, cp]:
            assert QueryWindows.bind(QueryWindowSpec((1,), 1), engine, capacity=2) is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("overlap, replay", [(True, False), (False, False), (True, True)])
def test_disabled_capture_does_not_touch_decoder_resources(overlap, replay):
    key = KeyType(batch_size=1, draft_len=0) if replay else None
    req = _make_request_stub(1)
    batch = _batch(generation=[req]) if replay else _batch(final=[req])
    runner, graph, resources, _, outputs = _make_decoder_runner(
        key, disable_overlap_scheduler=not overlap
    )
    with patch.object(torch.cuda, "Event", return_value=Mock()):
        result = runner.forward(ScheduledInputs(batch=batch), resource_manager=resources)
    assert result["logits"] is outputs["logits"]
    assert all(c.args[0] != POLICY for c in resources.get_resource_manager.call_args_list)
    if replay:
        graph.replay.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "role,phase,expected",
    [
        (None, None, None),
        (None, Phase.BOTH, Phase.BOTH),
        ("context", Phase.BOTH, Phase.CONTEXT),
        ("context", Phase.CONTEXT_CHUNK, Phase.CONTEXT_CHUNK),
        ("generation", Phase.BOTH, Phase.GENERATION),
        ("generation", Phase.CONTEXT, None),
        ("context", Phase.GENERATION, None),
    ],
)
def test_manager_binds_local_phases(role, phase, expected):
    engine = _engine(_attention())
    manager = _policy(spec=QueryWindowSpec((1,), 1, phase) if phase else None)
    windows = _bind_policy(manager, engine, make_fake_v2(), role)
    assert (windows.spec.include_phase if windows else None) == expected
    manager.unbind_kv_cache_managers()
    assert manager.query_windows is None and "preprocess_qkv" not in vars(engine.model)


def _bind_policy(manager, engine, cache, role=None):
    with _cpu_storage():
        bind_compression_manager(
            manager,
            engine.mapping,
            cache,
            None,
            model_engine=engine,
            max_num_sequences=2,
            role=role,
        )
    return manager.query_windows


@pytest.mark.cpu_only
def test_binding_failure_on_another_rank_detaches_the_query_producer():
    engine = _engine(_attention())
    engine.mapping = Mapping(world_size=2, tp_size=2)
    manager = _policy(spec=QueryWindowSpec((1,), 1))

    def reject(local_failure, **kwargs):
        assert not local_failure and manager.query_windows is not None
        assert "preprocess_qkv" in vars(engine.model)
        return 1

    with (
        patch.object(_util.Distributed, "get") as group,
        pytest.raises(RuntimeError, match="another rank"),
    ):
        group.return_value.allreduce.side_effect = reject
        _bind_policy(manager, engine, make_fake_v2())
    assert manager.query_windows is None and "preprocess_qkv" not in vars(engine.model)


def test_decoder_packs_slots_in_forward_order_and_clears_the_plan():
    with input_preparer_and_kv_cache(max_batch_size=2) as (preparer, cache):
        layer = _attention()
        windows = QueryWindows.bind(QueryWindowSpec((1,), 1), _engine(layer), capacity=2)
        manager = _policy(windows)
        resources = ResourceManager({Resource.KV_CACHE_MANAGER: cache, POLICY: manager})
        first = _create_request_with_tokens([10, 11, 12], 7)
        second = _create_request_with_tokens([20], 8)
        first.py_seq_slot, second.py_seq_slot = 1, 0
        batch = _batch(final=[first, second])
        manager.prepare_resources(batch)
        md = AttentionMetadata(max_num_requests=2, max_num_tokens=8, kv_cache_manager=cache)
        preparer.prepare_inputs(
            batch,
            cache,
            md,
            resource_manager=resources,
            enable_spec_decode=False,
            runtime_draft_len=0,
            is_dummy=False,
        )
        query = _q(4, 12, device="cuda")
        with _forward(md):
            layer(torch.arange(4, device="cuda"), query, md)
        _check(windows, second, query[3:4, :6] + 10)
        # Overlap can prepare the next batch before consuming this one.
        windows.prepare_batch(ScheduledRequests())
        _check(windows, first, query[2:3, :6] + 10)
        windows.close()
        assert "preprocess_qkv" not in vars(layer)


class _NoTorchOps(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        pytest.fail(f"Unexpected operator during query capture: {func}")


def test_pitched_query_capture_dispatches_no_torch_ops():
    layer = _attention()
    layer.sparse_attn_hooks = object()
    windows = QueryWindows.bind(QueryWindowSpec((1, 3), 3), _engine(layer), capacity=2)
    assert set(windows._storage) == {((1, "q"), torch.float32)}
    req = _request(1, 4)
    packed = _q(4, 12, device="cuda")
    for query in (packed, (packed + 1)[:, :6].view(4, 2, 3), packed[:, :6].contiguous()):
        with _NoTorchOps(), _forward(_prepare(windows, req)):
            windows.record(1, query)
            with windows.query_window(req, 1) as rows:
                assert rows.shape == (3, 2, 3)
        _check(windows, req, query.flatten(1)[1:, :6])
    _check(windows, req, None, 3)
    short = _request(1, 1)
    with _NoTorchOps(), _forward(_prepare(windows, short)):
        _check(windows, short, None)
        windows.record(1, packed)
    _check(windows, short, packed[:1, :6])
    windows.close()


def test_parallel_query_copy_preserves_native_rows():
    requests = [_request(i, 3) for i in range(16)]
    spec = QueryWindowSpec((1,), 2)
    windows = QueryWindows.bind(spec, _engine(_attention()), capacity=len(requests))
    q = _q(3 * len(requests), device="cuda")
    with patch.object(device_copy, "upload", wraps=device_copy.upload) as upload:
        _step(_policy(windows), _batch(final=requests), q, order=reversed(requests))
    upload.assert_called_once()
    for i, req in enumerate(reversed(requests)):
        _check(windows, req, q[3 * i + 1 : 3 * i + 3])
    windows.close()


@pytest.mark.parametrize("phase", [Phase.CONTEXT, Phase.BOTH])
def test_query_slot_orders_cross_stream_consumption_and_reuse(phase):
    windows = _windows(device="cuda", phase=phase)
    policy = _policy(windows)
    writer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    copies = []
    req = _request()
    for value in (1, 2):
        with torch.cuda.stream(writer):
            q = torch.full((1, 6), float(value), device="cuda")
            if phase == Phase.BOTH and value == 2:
                _decode(policy, [req], q)
            else:
                req = _request()
                _step(policy, _batch(chunks=[req]), q)
        with torch.cuda.stream(reader), windows.query_window(req, 1) as rows:
            if value == 1:
                torch.cuda._sleep(1_000_000)
            copies.append(rows.clone())
        if phase == Phase.CONTEXT:
            windows.release(req)
    reader.synchronize()
    assert torch.all(copies[0] == 1) and torch.all(copies[1] == 2)
    windows.close()


@pytest.mark.cpu_only
def test_producer_declares_a_source_and_detaches_on_close(host_copies):
    layer = torch.nn.Identity()
    layer.layer_idx, layer.attention = 1, _attention()

    def subscribe(stack, record):
        handle = layer.register_forward_hook(lambda module, args, q: record(q))
        stack.callback(handle.remove)

    layer.compression_query_source = Mock(return_value=None)
    assert _bind_cpu(layer) is None
    layer.compression_query_source.return_value = QuerySource((1, 4, torch.float32), subscribe)
    duplicate = _attention()
    duplicate.compression_query_source = layer.compression_query_source
    assert _bind_cpu(torch.nn.ModuleList([layer, duplicate])) is None
    windows, req, q = _bind_cpu(layer), _request(0, 2), _q(2, 4)
    assert "preprocess_qkv" not in vars(layer.attention)
    with _forward(_prepare(windows, req)):
        assert layer(q) is q
        _check(windows, req, q[-1:])
        windows.close()
        assert layer(q) is q
    assert not layer._forward_hooks
    host_copies.assert_called_once()


@pytest.mark.cpu_only
def test_recompute_window_can_end_at_original_prompt_boundary(host_copies):
    req, q = _request(0, 12, 0, 4), _q(12, 12)
    req.orig_prompt_len = 6
    layer = _attention()
    windows = _bind_cpu(layer, 4, end=lambda r: r.orig_prompt_len)
    for start in (0, 4, 8):
        req.context_current_position, req.is_first_context_chunk = start, start == 0
        md = _prepare(windows, req)
        with _forward(md):
            layer(torch.arange(start, start + 4), q[start : start + 4], md)
        _check(windows, req, q[2:6, :6] + 10 if start else None)
    windows.close()


@pytest.mark.cpu_only
def test_chunk_selection_uses_the_final_packed_size_and_restarts_on_recompute(host_copies):
    windows = _windows(3, phase=Phase.CONTEXT_CHUNK)
    policy = _policy(windows)
    policy.should_capture = Mock(side_effect=lambda req, phase, step: step % 2 == 1)
    req = _request(0, 10, 0, 4)
    q = _q(10)

    for start, size in [(0, 4), (4, 4), (8, 2), (0, 4)]:
        req.is_first_context_chunk = start == 0
        req.context_current_position, req.context_chunk_size = start, 4
        batch = _batch(final=[req]) if start == 8 else _batch(chunks=[req])
        policy.prepare_resources(batch)
        req.context_chunk_size = size
        chunk = q[start : start + size]
        with _forward(_packed(req)):
            windows.record(1, chunk)
            windows.record(3, chunk)
        _check(windows, req, None if start == 4 else chunk[-3:])
        policy.update_resources(batch)

    assert [call.args[1:] for call in policy.should_capture.call_args_list] == [
        (Phase.CONTEXT_CHUNK, i) for i in (1, 2, 3, 1)
    ]
    assert host_copies.call_count == 6


@pytest.mark.cpu_only
def test_sampled_decode_tracks_each_request_and_preserves_the_confirmed_window(host_copies):
    windows = _windows(2, phase=Phase.GENERATION, overlap=True)
    policy, q = _policy(windows), _q(9)
    policy.should_capture = lambda req, phase, step: step % 2 == 0
    a, b = _request(0, 1, 1), _request(1, 1, 1)
    previous = _step(policy, _batch(generation=[a]), q[:1])
    for i in range(1, 5):
        batch = _step(policy, _batch(generation=[a, b]), q[2 * i - 1 : 2 * i + 1], order=[b, a])
        policy.update_resources(previous)
        _check(windows, a, q[2 : 2 * i : 4] if i % 2 == 0 else None)
        if i > 1:
            _check(windows, b, q[3 : 2 * i : 4] if i % 2 else None)
        previous = batch
    assert host_copies.call_count == 4
    a.is_finished, a.py_decoding_iter = True, 5
    b.is_finished, b.py_decoding_iter = True, 4
    policy.on_request_finish = lambda req: _check(windows, req, q[[2, 6]] if req is a else None)
    policy.free_resources(a)
    policy.free_resources(b)


@pytest.mark.cpu_only
def test_declined_prefill_does_not_copy_or_survive_a_restart(host_copies):
    windows, req, q = _windows(2), _request(0, 2), _q(2)
    policy = _policy(windows)
    policy.should_capture = Mock(side_effect=[True, False])
    for expected in (q, None):
        _step(policy, _batch(final=[req]), q)
        _check(windows, req, expected)
    host_copies.assert_called_once()
    policy.on_request_finish = Mock(side_effect=ValueError("policy failed"))
    with pytest.raises(ValueError, match="policy failed"):
        policy.free_resources(req)
    with pytest.raises(RuntimeError, match="does not belong"):
        _check(windows, req, None)


def _decode(policy, requests, q, *, order=None, lengths=None):
    return _step(policy, _batch(generation=requests), q, order=order, lengths=lengths)


@pytest.mark.cpu_only
@pytest.mark.parametrize("phase", [Phase.CONTEXT, Phase.GENERATION, Phase.BOTH])
def test_phase_selects_rows_and_reuses_only_contiguous_queries(phase, host_copies):
    windows = _windows(4, phase=phase)
    policy, r, q = _policy(windows), _request(0, 34, 32), _q(10)
    _step(policy, _batch(chunks=[r]), q[:2])
    _check(windows, r, None)
    for i in range(2, 10):
        _decode(policy, [r], q[i : i + 1])
        expected = None
        if phase == Phase.GENERATION:
            expected = q[max(2, i - 3) : i + 1]
        elif phase == Phase.BOTH and i >= 3:
            expected = q[i - 3 : i + 1]
        _check(windows, r, expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize("width", [1, 3])
def test_missing_query_recovers_only_after_refill(width, host_copies):
    windows, req, q = _windows(width, phase=Phase.BOTH), _request(0, 3), _q(3)
    policy = _policy(windows)
    _step(policy, _batch(chunks=[req]), q)
    _decode(policy, [req], None)
    _check(windows, req, None)
    for i in range(width):
        _decode(policy, [req], q[i : i + 1])
        _check(windows, req, q[:width] if i + 1 == width else None)


@pytest.mark.cpu_only
def test_overlap_step_end_reads_its_own_queries_after_the_next_forward(host_copies):
    a, b, q = _request(0, 3, 0, 2), _request(1, 2), _q(9)
    windows = _windows(3, phase=Phase.BOTH, overlap=True)
    policy = _policy(windows)
    partial = _step(policy, _batch(chunks=[a]), q[:2])
    a.is_first_context_chunk, a.context_current_position, a.context_chunk_size = False, 2, 1
    policy.on_context_step_end = Mock(side_effect=lambda reqs: _check(windows, a, q[:3]))
    first = _step(policy, _batch(final=[a, b]), q[2:5])
    policy.update_resources(partial)
    policy.on_context_step_end.assert_not_called()
    _check(windows, a, None)
    second = _decode(policy, [a, b], q[5:7], order=[b, a])
    policy.update_resources(first)
    policy.on_context_step_end.assert_called_once_with([a, b])
    third = _decode(policy, [a, b], q[7:9])
    policy.on_generation_step_end = Mock(side_effect=lambda batch: _check(windows, b, q[3:6]))
    policy.update_resources(second)
    policy.on_generation_step_end.assert_called_once_with(second)
    policy.on_generation_step_end.side_effect = None
    policy.update_resources(third)
    _check(windows, a, q[[2, 6, 7]])
    _check(windows, b, q[[4, 5, 8]])


@pytest.mark.cpu_only
@pytest.mark.parametrize("lookahead", [False, True], ids=["length-limit", "early-stop"])
def test_finish_reads_last_confirmed_query_before_resource_update(lookahead, host_copies):
    windows = _windows(2, phase=Phase.BOTH, overlap=True)
    policy, req, q = _policy(windows), _request(0, 2), _q(4)
    prefill = _step(policy, _batch(final=[req]), q[:2])
    _decode(policy, [req], q[2:3])
    policy.update_resources(prefill)
    if lookahead:
        _decode(policy, [req], q[3:])
    req.is_finished, req.py_decoding_iter = True, 2
    policy.on_request_finish = Mock(side_effect=lambda r: _check(windows, r, q[1:3]))
    policy.free_resources(req)
    policy.on_request_finish.assert_called_once_with(req)


@pytest.mark.cpu_only
def test_generation_format_change_preserves_the_previous_callback(host_copies):
    spec = QueryWindowSpec((1,), 1, Phase.GENERATION)
    source = QuerySource((1, 4, torch.bfloat16), Mock(), torch.float8_e4m3fn, Phase.BOTH)
    windows = QueryWindows(spec, 2, {(1, "q"): source}, device="cpu", overlap=True)
    policy, req, q = _policy(windows), _request(0, 5, 5), _q(1, 4, dtype=torch.bfloat16)
    batches = [(_decode(policy, [req], x), x) for x in (q, (q + 1).to(torch.float8_e4m3fn))]
    for batch, expected in batches:
        windows.select_batch(batch)
        _check(windows, req, expected)


@pytest.mark.cpu_only
def test_phase_selection_and_binding_cleanup():
    engine = _engine(_attention())
    with pytest.raises(ValueError, match="fixed prefill"):
        QueryWindowSpec((1,), 1, end=lambda r: r.orig_prompt_len, include_phase=Phase.BOTH)
    with pytest.raises(ValueError, match="phase"):
        QueryWindowSpec((1,), 1, include_phase=Phase(0))
    with pytest.raises(ValueError, match="prompt window"):
        QueryWindowSpec((1,), 1, include_phase=Phase.CONTEXT_CHUNK | Phase.CONTEXT)
    assert _bind_cpu(_CSA2(), phase=Phase.GENERATION) is None
    with (
        patch.object(torch, "empty_like", side_effect=torch.OutOfMemoryError("scratch allocation")),
        pytest.raises(torch.OutOfMemoryError),
    ):
        _bind_cpu(engine.model, 3, engine, phase=Phase.BOTH)
    assert "preprocess_qkv" not in vars(engine.model)


def _graph(engine, spec, ids):
    hooks = []
    engine.cuda_graph_runner = Namespace(
        enabled=True,
        register_post_replay_hook=hooks.append,
        unregister_post_replay_hook=hooks.remove,
    )
    windows = QueryWindows.bind(spec, engine, capacity=len(ids))
    md = AttentionMetadata(max_num_requests=len(ids), max_num_tokens=8)
    md.request_ids, md.num_contexts, md.num_generations, md.is_cuda_graph = ids, 0, len(ids), True
    return windows, md, hooks


def _replay(graph, hooks, md, tokens):
    graph.replay()
    with patch.object(device_copy, "upload", wraps=device_copy.upload) as uploads:
        hooks[0](None, tokens, {}, {"attn_metadata": md})
    assert uploads.call_count <= 1  # Fields with identical destination rows share the upload.


@pytest.mark.parametrize("phase", [Phase.CONTEXT, Phase.BOTH, Phase.GENERATION])
def test_promoted_context_and_reordered_decode_graph(phase):
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import (
        _make_single_token_context_graph_batch,
    )

    engine = _engine(_attention())
    windows, md, hooks = _graph(engine, QueryWindowSpec((1,), 3, phase), [7, 8])
    a, b = _make_request_stub(7, 4), _make_request_stub(8, 1)
    for slot, req in enumerate((a, b)):
        req.py_seq_slot, req.prompt_len, req.is_first_context_chunk = slot, req.py_prompt_len, True
    a.context_current_position, a.context_chunk_size = 0, 3
    q = _q(3, device="cuda")
    _step(_policy(windows), _batch(chunks=[a]), q)
    a.context_current_position, a.context_chunk_size, a.is_first_context_chunk = 3, 1, False
    batch = _batch(final=[a, b])
    packed, promoted = _make_single_token_context_graph_batch(batch)
    assert promoted == {7, 8}
    md.request_ids = [r.py_request_id for r in packed.generation_requests]
    inputs = torch.zeros((2, 12), device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), _forward(md):
        engine.model(torch.arange(2, device="cuda"), inputs, md)
    expected = {7: q if phase != Phase.GENERATION else q[:0], 8: q[:0]}
    with patch.object(
        engine.model, "forward", side_effect=AssertionError("Python forward during replay")
    ):
        for i in range(6):
            if i:
                batch = _batch(generation=[a, b])
                md.request_ids.reverse()
            _policy(windows).prepare_resources(batch)
            inputs.copy_(torch.arange(24, device="cuda").view(2, 12) + 100 * i)
            _replay(graph, hooks, md, 2)
            for req in (a, b):
                rid = req.py_request_id
                row = md.request_ids.index(rid)
                if (Phase.GENERATION if i else Phase.CONTEXT) in phase:
                    expected[rid] = torch.cat((expected[rid], inputs[row : row + 1, :6] + 10))[-3:]
                _check(windows, req, expected[rid] if len(expected[rid]) else None)
    windows.close()
    assert not hooks and "preprocess_qkv" not in vars(engine.model)


@pytest.mark.cpu_only
def test_method_selects_complete_native_fields(host_copies):
    callbacks = {}

    def attach(name, stack, record):
        callbacks[name] = record
        stack.callback(callbacks.pop, name)

    model = _attention()
    model.compression_query_sources = Mock(
        return_value={
            (1, "q"): QuerySource((1, 4, torch.uint8), partial(attach, "q")),
            (1, "scale"): QuerySource((1, 1, torch.float32), partial(attach, "scale")),
            (2, "q"): QuerySource((1, 4, torch.uint8), Mock(side_effect=AssertionError)),
        }
    )
    with pytest.raises(ValueError, match="field"):
        QueryWindowSpec((1,), 1, fields=("q", "q"))
    spec = QueryWindowSpec((1, 2), 1, fields=("q", "scale"))
    with _cpu_storage():
        windows = QueryWindows.bind(spec, _engine(model), capacity=1)
    model.compression_query_sources.assert_called_once_with(spec.layers, spec.fields)
    req = _request()
    q = torch.tensor([[0x80, 0x02, 0xEF, 0x7F]], dtype=torch.uint8)
    with _forward(_prepare(windows, req)):
        callbacks["q"](q)
        _check(windows, req, None)
        callbacks["scale"](torch.tensor([[0.25]]))
    with windows.query_window(req, 1, field="scale") as scale:
        _check(windows, req, q)
        assert scale.item() == 0.25
    windows.close()
    assert not callbacks


def test_decode_graph_reuses_snapshots_after_parallel_writes():
    """Read on another stream while subsequent replays reuse both snapshots and slots."""
    engine = _engine(_attention())
    engine.model.compression_query_sources = Mock(
        return_value={
            (1, name): QuerySource((1, 4, dtype), Mock(), phases=Phase.GENERATION)
            for name, dtype in (("q", torch.uint8), ("scale", torch.float8_e4m3fn))
        }
    )
    spec = QueryWindowSpec((1,), 2, include_phase=Phase.GENERATION, fields=("q", "scale"))
    windows, md, hooks = _graph(engine, spec, [0, 99, 2])
    a, b = _request(2, 1, 1), _request(0, 1, 1)
    batch = _batch(generation=[a, b])
    q = torch.zeros(3, 4, dtype=torch.uint8, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), _forward(md):
        windows.record(1, q)
        windows.record(1, q.to(torch.float8_e4m3fn), field="scale")

    reader = torch.cuda.Stream()
    results = []
    for step in range(4):
        # Move the padding from the middle to the end of the batch.
        md.request_ids = [0, 99, 2] if step == 0 else [2, 0, 99]
        _policy(windows).prepare_resources(batch)
        q.fill_(0)
        for req in (a, b):
            q[md.request_ids.index(req.py_request_id)].fill_(step + 4 * req.py_seq_slot)
        _replay(graph, hooks, md, 3)
        with torch.cuda.stream(reader):
            for req in (a, b):
                for name, dtype in (("q", q.dtype), ("scale", torch.float8_e4m3fn)):
                    with windows.query_window(req, 1, field=name) as rows:
                        assert rows.dtype == dtype
                        results.append((rows.clone(), req.py_seq_slot, step))
    torch.cuda.current_stream().wait_stream(reader)
    for rows, slot, step in results:
        values = [4 * slot + j for j in range(max(0, step - 1), step + 1)]
        expected = torch.tensor(values).view(-1, 1, 1).repeat(1, 1, 4).to(rows.dtype)
        assert torch.equal(rows.view(torch.uint8).cpu(), expected.view(torch.uint8))
    windows.close()


def test_only_real_graph_capture_records_a_copy():
    engine = _engine(_attention())
    windows, md, hooks = _graph(engine, QueryWindowSpec((1,), 1, Phase.BOTH), [0])
    req = _request()
    q = torch.zeros(1, 6, device="cuda")
    _step(_policy(windows), _batch(chunks=[req]), q)
    with (
        _forward(md),
        patch.object(device_copy, "row_copier", side_effect=AssertionError("copy during warmup")),
    ):
        windows.record(1, q)
    windows.prepare_batch(_batch(generation=[req]))
    hooks[0](None, 1, {}, {"attn_metadata": md})
    _check(windows, req, None)
    windows.close()


@contextmanager
def _observe(layer, expected):
    request = _request(0, 2)
    windows = _bind_cpu(layer)
    md = _prepare(windows, request)
    with _forward(md):
        yield md
    _check(windows, request, expected)
    windows.close()


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["external", "append", "fused", "identity", "cached"])
def test_mla_observes_positioned_queries(mode, host_copies):
    from tensorrt_llm._torch.attention.mla import MLA
    from tensorrt_llm._torch.modules.kimi_k3_mla.kimi_k3_mla_attention import KimiK3MLAAttention

    cls = KimiK3MLAAttention if mode == "identity" else MLA
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.layer_idx, layer.num_heads_tp, layer.qk_head_dim = 1, 2, 3
    layer.dtype, layer.apply_rotary_emb = torch.float32, mode == "external"
    q = _q(2)
    if mode == "cached":

        class Backend:
            def mla_rope_append_paged_kv_assign_q(self, q, *args):
                q.add_(3)

        layer.mha = Backend()
        with _observe(layer, q[-1:] + 3):
            layer.mha.mla_rope_append_paged_kv_assign_q(q, None, None)
        assert "mla_rope_append_paged_kv_assign_q" not in vars(layer.mha)
    else:
        with patch.object(cls, "forward_absorption_context", return_value=None) as native:
            with _observe(layer, None if mode == "fused" else q[-1:]) as md:
                layer.forward_absorption_context(q, q, q, md, q, q_rope_applied=mode == "append")
            native.assert_called_once_with(q, q, q, md, q, q_rope_applied=mode == "append")
        assert "forward_absorption_context" not in vars(layer)
    assert host_copies.call_count == int(mode != "fused")


@pytest.mark.cpu_only
def test_nope_sparse_attention_ignores_index_and_generation_queries(host_copies):
    class Sparse(torch.nn.Module):
        layer_idx, num_heads, qk_head_dim, qk_rope_head_dim = 1, 2, 3, 0
        q_b_proj = Namespace(dtype=torch.float32)

        def _select_and_attend_paged(self, q_resid, query, *args):
            return query

    layer, q = Sparse(), _q(2).reshape(2, 2, 3)
    with _observe(layer, q[-1:]):
        for phase in [AttentionInputType.generation_only, AttentionInputType.context_only]:
            assert layer._select_and_attend_paged(-q, q, -q, None, None, phase) is q
    host_copies.assert_called_once()


class _CSA2(torch.nn.Module):
    layer = Namespace(layer_idx=1)
    num_heads_tp, qk_head_dim, dtype = 1, 4, torch.bfloat16

    def _rope_query(self, q, positions):
        return q + 1, False

    def _project_prefill_query_and_swa(self, q, **kwargs):
        return -q, q, -q


@pytest.mark.cpu_only
@pytest.mark.parametrize("path", ["rope", "fused", "fp8"])
def test_csa2_only_publishes_written_queries(path, host_copies):
    layer, q, pos = _CSA2(), _q(2, 4, dtype=torch.bfloat16), torch.arange(2)
    fp8 = q.to(torch.float8_e4m3fn)
    expected = {"rope": q + 1, "fused": -q, "fp8": fp8}[path]
    with _observe(layer, expected[-1:]):
        assert _bind_cpu(layer) is None  # Never replace an active subscription.
        layer._project_prefill_query_and_swa(q)
        host_copies.assert_not_called()
        if path == "rope":
            layer._rope_query(q, pos)
        else:
            layer._project_prefill_query_and_swa(
                -q, positions=pos, quant_q=fp8, fp8_only=path == "fp8"
            )


@pytest.mark.cpu_only
def test_v4_requires_full_rotated_fp8_and_preserves_native_output(host_copies):
    class V4(torch.nn.Module):
        layer_idx, num_heads_tp, qk_head_dim, dtype = 1, 1, 4, torch.bfloat16
        _quant_scale_qkv = 1
        forward_absorption_context = Mock(side_effect=AssertionError)

        def _attn_forward_gen(self, attn_backend, q, **kwargs):
            return q

    layer, q = V4(), torch.zeros(2, 4, dtype=torch.bfloat16)
    fp8 = _q(2, 4, dtype=torch.float8_e4m3fn).view(2, 1, 4)
    with _observe(layer, fp8[-1:]):
        run = partial(layer._attn_forward_gen, None, q, quant_q_buffer=fp8)
        run(attention_input_type=AttentionInputType.context_only)
        layer._fused_kv_norm_active = True
        run(attention_input_type=AttentionInputType.generation_only)
        host_copies.assert_not_called()
        assert run(attention_input_type=AttentionInputType.context_only) is q


@pytest.mark.cpu_only
def test_mixed_query_formats_never_form_a_complete_window(host_copies):
    layer, req, q = _CSA2(), _request(0, 2, 0, 1), _q(1, 4, dtype=torch.bfloat16)
    windows = _bind_cpu(layer, width=2)
    with _forward(_prepare(windows, req)):
        layer._rope_query(q, torch.arange(1))
    req.context_current_position, req.is_first_context_chunk = 1, False
    with _forward(_prepare(windows, req)):
        layer._project_prefill_query_and_swa(
            q, positions=torch.arange(1), fp8_only=True, quant_q=q.to(torch.float8_e4m3fn)
        )
    host_copies.assert_called_once()
    _check(windows, req, None)
    windows.close()


def test_shared_context_copies_unit_fp8_into_its_own_slot():
    class Shared(torch.nn.Module):
        layer, hl, hd = 1, 2, 4

        def _shared_context(self, ctx, q, *args):
            return q

    layer = Shared()
    windows = QueryWindows.bind(QueryWindowSpec((1,), 2), _engine(layer), capacity=2)
    first, second = _request(0, 3), _request(1, 1)
    q = torch.arange(32, device="cuda").reshape(4, 2, 4).to(torch.float8_e4m3fn)
    with _forward(_prepare(windows, first, second)):
        assert layer._shared_context(None, q) is q
    _check(windows, first, q[1:3])
    _check(windows, second, q[3:])
    windows.close()


@pytest.mark.cpu_only
@pytest.mark.parametrize("role", [None, "context", "generation"])
def test_pipeline_reuse_is_global_but_queries_are_local(role, host_copies):
    req = _request(0, 1591, 0, 512)
    req.orig_prompt_len, req.is_context_only_request = 1495, role == "context"
    spec = QueryWindowSpec((1,), 64, end=lambda r: r.orig_prompt_len, on_reuse=RECOMPUTE)
    for rank in (0, 1):
        # Both stages expose the same model. Only the second owns layer 1.
        engine, cache = _engine(_attention()), make_fake_v2()
        engine.mapping = Mapping(world_size=2, rank=rank, pp_size=2)
        cache.pp_layers, cache.tokens_per_block = [rank], 32
        manager = _policy(spec=spec)
        with patch.object(_util.Distributed, "get") as group:
            group.return_value.allreduce.return_value = 0
            windows = _bind_policy(manager, engine, cache, role)
        assert (windows is not None) == (rank == 1 and role != "generation")
        assert ("preprocess_qkv" in vars(engine.model)) == (windows is not None)
        if windows is not None:
            local, x = _request(0, 2), _q(2, 12)
            md = _prepare(windows, local)
            with _forward(md):
                engine.model(torch.arange(2), x, md)
            _check(windows, local, x[:, :6] + 10)
        limit = cache.context_reuse_claim_limit
        assert limit(req) == (None if role == "generation" else 1408)
        cache._spec_recompute_tail = 256
        assert limit(req) == (1408 if role == "context" else 1312)
        req.py_prompt_logprobs = 1
        assert limit(req) == 0
        req.py_prompt_logprobs, cache._spec_recompute_tail = None, 0
        manager.unbind_kv_cache_managers()
        assert limit(req) is None
    assert host_copies.call_count == int(role != "generation")


@pytest.mark.cpu_only
def test_required_window_cannot_silently_reduce_reuse_without_a_source():
    with pytest.raises(ValueError, match="context capture"):
        QueryWindowSpec((1,), 4, Phase.GENERATION, on_reuse=RECOMPUTE)
    manager = _policy(spec=QueryWindowSpec((1,), 8, on_reuse=RECOMPUTE))
    cache = make_fake_v2()
    with pytest.raises(ValueError, match="local source"):
        _bind_policy(manager, _engine(torch.nn.Identity()), cache)
    assert manager.query_windows is None and cache.kv_compression_recompute_tail is None


def _linear_engine(mode=Mode.MTP):
    layer = _attention()
    layer.draft_model = _attention()
    engine = _engine(layer)
    engine.spec_config = Namespace(spec_dec_mode=mode, is_linear_tree=True, tokens_per_gen_step=4)
    return engine


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mode",
    [
        Mode.MTP,
        Mode.MTP_EAGLE_ONE_MODEL,
        Mode.EAGLE3_ONE_MODEL,
        Mode.DRAFT_TARGET_ONE_MODEL,
    ],
)
def test_only_target_queries_bind_for_linear_speculation(mode):
    engine = _linear_engine(mode)
    target = engine.model
    windows = _bind_cpu(target, engine=engine, phase=Phase.BOTH)
    assert "preprocess_qkv" in vars(target)
    assert "preprocess_qkv" not in vars(target.draft_model)
    windows.close()
    engine.spec_config.use_dynamic_tree = True
    assert _bind_cpu(target, engine=engine, phase=Phase.GENERATION) is None
    _bind_cpu(target, engine=engine, phase=Phase.CONTEXT_CHUNK).close()


@pytest.mark.cpu_only
def test_linear_verification_commits_only_confirmed_rows_across_overlap_and_stop(host_copies):
    engine = _linear_engine()
    engine.llm_args.disable_overlap_scheduler = False
    w = _bind_cpu(engine.model, width=3, engine=engine, phase=Phase.BOTH)
    policy = _policy(w)
    a, b = _request(0, 2), _request(1, 1)
    q = _q(24)
    batch = _batch(final=[a, b])
    _step(policy, batch, q[:3])
    first = _decode(policy, [b, a], q[3:9], lengths=[2, 4])
    policy.update_resources(batch)
    _check(w, a, q[:2])
    _check(w, b, q[2:3])
    second = _decode(policy, [a, b], q[9:14], lengths=[4, 1])
    a.py_decoding_iter = b.py_decoding_iter = 2
    a.max_beam_num_tokens, b.max_beam_num_tokens = 5, 3
    policy.update_resources(first)
    _check(w, a, q[[1, 5, 6]])
    _check(w, b, q[2:4])
    _decode(policy, [b, a], q[14:16], lengths=[1, 1])
    a.py_decoding_iter = b.py_decoding_iter = 3
    a.max_beam_num_tokens, b.max_beam_num_tokens = 9, 4
    policy.update_resources(second)
    _check(w, a, q[10:13])
    _check(w, b, q[[2, 3, 13]])
    # EOS stops after one token, although the next verification already ran.
    _decode(policy, [b], q[16:20], lengths=[4])
    b.is_finished, b.py_decoding_iter, b.max_beam_num_tokens = True, 4, 5
    policy.on_request_finish = lambda req: _check(w, req, q[[3, 13, 14]])
    policy.free_resources(b)
    w.close()


@pytest.mark.parametrize("row_count", [8, 5], ids=["full", "incomplete-second-request"])
def test_verified_graph_replay_preserves_samples_and_shortens_a_final_step(row_count):
    engine = _linear_engine(Mode.EAGLE3_ONE_MODEL)
    w, md, hooks = _graph(engine, QueryWindowSpec((1,), 2, Phase.GENERATION), [99, 0])
    policy = _policy(w)
    policy.should_capture = lambda req, phase, step: step % 2 == 0
    first, req = _request(1, 1, 1), _request(0, 3, 3)
    first.py_request_id = 99
    md.seq_lens = torch.tensor([4, 4], dtype=torch.int32, device="cpu")
    md.prompt_lens = [1, 3]
    q = torch.zeros(8, 6, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), _forward(md):
        # The second request needs rows 4..7. The allocation can hold all eight rows.
        w.record(1, q[:row_count])
    total = 4
    retained = None
    for step, count in enumerate((2, 3, 1, 1), 1):
        batch = _batch(generation=[first, req])
        policy.prepare_resources(batch)
        q.copy_(torch.arange(48, device="cuda").reshape(8, 6) + 100 * step)
        _replay(graph, hooks, md, 8)
        first.py_decoding_iter, first.max_beam_num_tokens = step + 1, 2 + step
        total += count
        req.py_decoding_iter, req.max_beam_num_tokens = step + 1, total
        if step == 4:
            req.is_finished, req.py_num_accepted_draft_tokens = True, 3
            expected = torch.cat([retained, q[4:5]]) if retained is not None else None
            policy.on_request_finish = lambda r: _check(w, r, expected)
            policy.free_resources(req)
        else:
            with _NoTorchOps():
                policy.update_resources(batch)
            _check(w, first, q[:1] if step == 2 else None)
            if step == 2 and row_count == len(q):
                _check(w, req, q[5:7])
                retained = q[6:7].clone()
            else:
                _check(w, req, None)
    w.close()
    assert not hooks


@pytest.mark.cpu_only
def test_disaggregated_workers_share_a_policy_but_not_a_query_ring(host_copies):
    spec = QueryWindowSpec((1,), 3, Phase.BOTH, on_reuse=RECOMPUTE)
    q = _q(10)
    for role in ("context", "generation"):
        manager, cache = _policy(spec=spec), make_fake_v2()
        cache.tokens_per_block = 4
        windows = _bind_policy(manager, _linear_engine(), cache, role)
        req = _request(0, 7, 4)
        if role == "context":
            assert cache.context_reuse_claim_limit(req) == 4
            _step(manager, _batch(final=[req]), q[4:7])
            _check(windows, req, q[4:7])
        else:
            assert cache.context_reuse_claim_limit(req) is None
            batch = _decode(manager, [req], q[7:], lengths=[3])
            req.py_decoding_iter, req.max_beam_num_tokens = 2, 9
            manager.update_resources(batch)
            _check(windows, req, q[7:8])
        manager.free_resources(req)
        manager.shutdown()
