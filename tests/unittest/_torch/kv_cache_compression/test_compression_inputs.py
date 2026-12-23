# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoder query capture and compression buffer lifetimes."""

from collections.abc import Iterator
from functools import partial, partialmethod
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from _torch.pyexecutor.engine.runners.decoder.test_inputs import input_preparer_and_kv_cache
from _torch.pyexecutor.engine.runners.decoder.test_runner import _make_decoder_runner
from _torch.pyexecutor.engine_test_utils import _create_request_with_tokens, _make_request_stub
from torch.utils._python_dispatch import TorchDispatchMode

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.backends.interface import AttentionInputType, AttentionMetadata
from tensorrt_llm._torch.kv_cache_compression.inputs import (
    QueryPhase,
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
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    KVCacheCompressionManager,
    ResourceManager,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType as Resource
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm._torch.utils import model_extra_attrs
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
from tensorrt_llm.mapping import Mapping

from .conftest import make_request

POLICY = Resource.KV_CACHE_COMPRESSION_MANAGER


def _request(slot, end, start, count):
    return make_request(
        slot,
        py_seq_slot=slot,
        py_prompt_len=end,
        prompt_len=end,
        context_current_position=start,
        context_chunk_size=count,
        is_first_context_chunk=True,
        py_request_resources_released=False,
        is_finished=False,
    )


def _windows(width=1, device="cpu", *, phase=QueryPhase.CONTEXT, overlap=False):
    sources = {
        (1, "q"): QuerySource((2, 3, torch.float32), Mock()),
        (3, "q"): QuerySource((1, 4, torch.float32), Mock()),
    }
    return QueryWindows(
        QueryWindowSpec((1, 3), width, include_phase=phase),
        2,
        sources,
        device=device,
        overlap=overlap,
    )


def _bind_cpu(layer, width=1, engine=None, *, phase=QueryPhase.CONTEXT, end=None):
    with patch.object(QueryWindows, "__init__", partialmethod(QueryWindows.__init__, device="cpu")):
        return QueryWindows.bind(
            QueryWindowSpec((1,), width, end=end, include_phase=phase),
            engine or _engine(layer),
            capacity=2,
        )


def _packed(*requests):
    return SimpleNamespace(
        request_ids=[r.py_request_id for r in requests],
        prompt_lens=[r.context_chunk_size for r in requests],
        num_contexts=len(requests),
        is_cuda_graph=False,
    )


def _policy(windows):
    policy = KVCacheCompressionManager(config=SimpleNamespace())
    policy.query_windows = windows
    return policy


def _prepare(windows, *requests):
    batch = ScheduledRequests()
    batch.context_requests_chunking = list(requests)
    _policy(windows).prepare_resources(batch)
    return _packed(*requests)


def _check(windows, req, expected, layer=1):
    with windows.query_window(req, layer) as rows:
        if expected is None:
            assert rows is None
        else:
            assert torch.equal(rows.flatten(1), expected)


def _forward(metadata):
    return model_extra_attrs({"attention_metadata": lambda: metadata})


@pytest.fixture
def host_copies() -> Iterator[Mock]:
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
    first, second, dummy = _request(0, 1000, 768, 192), _request(1, 2, 0, 2), _request(9, 1, 0, 1)
    dummy.is_dummy = True
    _prepare(windows, first, second, dummy)
    # The decoder reorders the requests and pads after one generation token.
    md = _packed(second, dummy, first)
    md.request_ids.append(7)
    md.prompt_lens.append(1)
    query = torch.arange(197 * 12, dtype=torch.float32).reshape(-1, 12)
    with _forward(md):
        windows.record(1, query)
        assert [call.args[-1] for call in host_copies.call_args_list] == [2, 24]
        _check(windows, second, query[:2, :6])
        windows.record(1, query)
        _check(windows, first, None)  # Duplicate writes cannot fill a gap.
    first.is_first_context_chunk = False
    first.context_current_position, first.context_chunk_size = 960, 40
    tail = torch.arange(40 * 6, dtype=torch.float32).reshape(-1, 6)
    with _forward(_prepare(windows, first)):
        windows.record(1, tail)
    _check(windows, first, torch.cat([query[171:195, :6], tail]))
    _check(windows, first, None, layer=3)


@pytest.mark.cpu_only
def test_query_plan_follows_the_active_packed_context(host_copies):
    windows = _windows()
    a, b = _request(0, 1, 0, 1), _request(1, 2, 0, 2)
    first = torch.arange(18, dtype=torch.float32).reshape(3, 6)
    second = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    with _forward(_prepare(windows, a, b)):
        windows.record(1, first)
        # Another forward can publish different metadata before the next layer.
        with _forward(_packed(_request(8, 1, 0, 1), b)):
            windows.record(3, second)
        _check(windows, a, None, 3)
    md = _packed(b, a)
    with _forward(md):
        windows.record(3, second[:-1])  # Incomplete producer output must not publish a window.
        _check(windows, b, None, 3)
        windows.record(3, second)
    _check(windows, a, first[:1])
    _check(windows, b, first[2:])
    _check(windows, a, second[2:], 3)
    _check(windows, b, second[1:2], 3)
    assert host_copies.call_count == 4


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
def test_one_row_replay_and_cancellation_invalidate_old_plans():
    windows = _windows()
    manager = ResourceManager({POLICY: _policy(windows)})
    first, second = _request(0, 5, 4, 1), _request(0, 1, 0, 1)
    query = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    with _forward(_prepare(windows, first)):
        windows.record(3, query)
        windows.record(1, torch.zeros(1, 6))
        with windows.query_window(first, 3) as rows:
            address = rows.data_ptr()
            assert torch.equal(rows.flatten(1), query)
            with windows.query_window(first, 1) as other:
                assert other is not None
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
@pytest.mark.usefixtures("host_copies")
def test_reused_prefix_contributes_only_computed_rows():
    windows = _windows(2)
    full, partial = _request(0, 10, 8, 2), _request(1, 10, 9, 1)
    md = _prepare(windows, partial, full)
    query = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    with _forward(md):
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
    windows, req = _windows(), _request(0, 1, 0, 1)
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
    layer.mapping = layer.mapping_o = SimpleNamespace(has_cp_helix=lambda: False)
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
    args = SimpleNamespace(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.DISABLED, torch_compile_config=None
    )
    return SimpleNamespace(mapping=Mapping(), model=model, spec_config=None, llm_args=args)


@pytest.mark.cpu_only
def test_attention_observer_reads_only_materialized_queries(host_copies):
    layer, req = _attention(), _request(0, 3, 0, 3)
    x, pos = torch.arange(36, dtype=torch.float32).reshape(3, 12), torch.arange(3)
    baseline = layer(pos, x, _packed(req))
    windows = _bind_cpu(layer)
    md = _prepare(windows, req)
    with _forward(md):
        layer(None, x, md)
        with patch.object(md, "is_cuda_graph", True):
            layer(pos, x, md)
        host_copies.assert_not_called()
        assert torch.equal(layer(pos, x, md), baseline)
    _check(windows, req, x[-1:, :6] + 10)
    windows.close()
    assert "preprocess_qkv" not in vars(layer)

    with patch.object(Attention, "preprocess_qkv") as preprocess:
        windows = _bind_cpu(layer)
        with _forward(_prepare(windows, req)):
            preprocess.return_value = (x, None, None, None, SimpleNamespace(fold=object()))
            layer(pos, x, md)
            host_copies.assert_called_once()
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
    batch = ScheduledRequests()
    key = KeyType(batch_size=1, draft_len=0) if replay else None
    if replay:
        batch.generation_requests = [_make_request_stub(1)]
    else:
        batch.context_requests_last_chunk = [_make_request_stub(0)]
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
        (None, QueryPhase.BOTH, QueryPhase.BOTH),
        ("context", QueryPhase.BOTH, QueryPhase.CONTEXT),
        ("context", QueryPhase.CONTEXT_CHUNK, QueryPhase.CONTEXT_CHUNK),
        ("generation", QueryPhase.BOTH, QueryPhase.GENERATION),
        ("generation", QueryPhase.CONTEXT, None),
        ("context", QueryPhase.GENERATION, None),
    ],
)
def test_executor_registers_local_phases(role, phase, expected):
    layer = _attention()
    manager = KVCacheCompressionManager(config=SimpleNamespace(changes_physical_kv_length=False))
    if phase is not None:
        manager.query_window_spec = QueryWindowSpec((1,), 1, include_phase=phase)
    resources = {Resource.KV_CACHE_MANAGER: object(), POLICY: manager}
    args = SimpleNamespace(
        extra_resource_managers={}, env_overrides={"TRTLLM_DISAGG_ROLE": role} if role else {}
    )
    pipeline = ResourceManager(resources)
    move = pipeline.resource_managers.move_to_end

    def stop_after_bind(kind, *, last):
        move(kind, last=last)
        if kind == POLICY:
            raise StopIteration

    with (
        patch.object(_util, "set_low_latency_dispatch"),
        patch.object(manager, "bind_kv_cache_managers"),
        patch.object(QueryWindows, "__init__", partialmethod(QueryWindows.__init__, device="cpu")),
        patch.object(_util, "ResourceManager", return_value=pipeline),
        patch.object(pipeline.resource_managers, "move_to_end", side_effect=stop_after_bind),
        pytest.raises(StopIteration),
    ):
        _util.create_py_executor_resources(
            dist=None,
            resources=resources,
            mapping=Mapping(),
            llm_args=args,
            ctx_chunk_config=None,
            model_engine=_engine(layer),
            cache_transceiver_config=SimpleNamespace(backend="NIXL") if role else None,
            max_num_sequences=2,
        )
    assert list(pipeline.resource_managers)[-1] == POLICY
    assert pipeline.resource_managers[POLICY] is manager
    assert all(
        resource is not manager.query_windows for resource in pipeline.resource_managers.values()
    )
    if expected is None:
        assert manager.query_windows is None
    else:
        assert manager.query_windows.spec.include_phase == expected
        manager.unbind_kv_cache_managers()
        assert manager.query_windows is None
    assert "preprocess_qkv" not in vars(layer)


@pytest.mark.cpu_only
def test_binding_failure_on_another_rank_detaches_the_query_producer():
    layer = _attention()
    manager = KVCacheCompressionManager(SimpleNamespace(changes_physical_kv_length=False))
    manager.query_window_spec = QueryWindowSpec((1,), 1)

    def reject(local_failure, **kwargs):
        assert not local_failure
        assert manager.query_windows is not None and "preprocess_qkv" in vars(layer)
        return 1

    with (
        patch.object(manager, "bind_kv_cache_managers"),
        patch.object(QueryWindows, "__init__", partialmethod(QueryWindows.__init__, device="cpu")),
        patch.object(_util.Distributed, "get") as group,
        pytest.raises(RuntimeError, match="another rank"),
    ):
        group.return_value.allreduce.side_effect = reject
        bind_compression_manager(
            manager,
            Mapping(world_size=2, tp_size=2),
            object(),
            None,
            model_engine=_engine(layer),
            max_num_sequences=1,
        )
    assert manager.query_windows is None
    assert "preprocess_qkv" not in vars(layer)


def test_decoder_packs_slots_in_forward_order_and_clears_the_plan():
    with input_preparer_and_kv_cache(max_batch_size=2) as (preparer, cache):
        layer = _attention()
        windows = QueryWindows.bind(QueryWindowSpec((1,), 1), _engine(layer), capacity=2)
        resources = ResourceManager({Resource.KV_CACHE_MANAGER: cache, POLICY: _policy(windows)})
        batch = ScheduledRequests()
        first = _create_request_with_tokens([10, 11, 12], 7)
        second = _create_request_with_tokens([20], 8)
        first.py_seq_slot, second.py_seq_slot = 1, 0
        batch.context_requests_last_chunk = [first, second]
        _policy(windows).prepare_resources(batch)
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
        query = torch.arange(48, device="cuda", dtype=torch.float32).view(4, 12)
        with _forward(md):
            layer(torch.arange(4, device="cuda"), query, md)
        _check(windows, second, query[3:4, :6] + 10)
        # Overlap can prepare the next batch before consuming this one.
        windows.prepare_batch(ScheduledRequests())
        _check(windows, first, query[2:3, :6] + 10)
        windows.close()
        assert "preprocess_qkv" not in vars(layer)


def test_pitched_query_capture_dispatches_no_torch_ops():
    class NoTorchOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            pytest.fail(f"Unexpected operator during query capture: {func}")

    layer = _attention()
    layer.sparse_attn_hooks = object()
    windows = QueryWindows.bind(QueryWindowSpec((1, 3), 3), _engine(layer), capacity=2)
    assert set(windows._storage) == {((1, "q"), torch.float32)}
    req = _request(1, 4, 0, 4)
    packed = torch.arange(48, device="cuda", dtype=torch.float32).reshape(4, 12)
    for query in (packed, (packed + 1)[:, :6].view(4, 2, 3), packed[:, :6].contiguous()):
        with NoTorchOps():
            with _forward(_prepare(windows, req)):
                windows.record(1, query)
                with windows.query_window(req, 1) as rows:
                    assert rows.shape == (3, 2, 3)
        _check(windows, req, query.flatten(1)[1:, :6])
    _check(windows, req, None, 3)
    short = _request(1, 1, 0, 1)
    with NoTorchOps():
        with _forward(_prepare(windows, short)):
            _check(windows, short, None)
            windows.record(1, packed)
    _check(windows, short, packed[:1, :6])
    windows.close()


@pytest.mark.parametrize("phase", [QueryPhase.CONTEXT, QueryPhase.BOTH])
def test_query_slot_orders_cross_stream_consumption_and_reuse(phase):
    windows = _windows(device="cuda", phase=phase)
    writer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    copies = []
    req = _request(0, 1, 0, 1)
    for value in (1, 2):
        with torch.cuda.stream(writer):
            q = torch.full((1, 6), float(value), device="cuda")
            if phase == QueryPhase.BOTH and value == 2:
                _decode(windows, [req], q)
            else:
                req = _request(0, 1, 0, 1)
                with _forward(_prepare(windows, req)):
                    windows.record(1, q)
        with torch.cuda.stream(reader), windows.query_window(req, 1) as rows:
            if value == 1:
                torch.cuda._sleep(1_000_000)
            copies.append(rows.clone())
        if phase == QueryPhase.CONTEXT:
            windows.release(req)
    reader.synchronize()
    assert torch.all(copies[0] == 1) and torch.all(copies[1] == 2)
    windows.close()


@pytest.mark.cpu_only
@pytest.mark.parametrize("dp", [False, True], ids=["tp", "attention-dp"])
def test_local_capture_uses_packed_ids_and_ignores_foreign_requests(dp, host_copies):
    for rank in (0, 1):
        layer = _attention()
        engine = _engine(layer)
        engine.mapping = Mapping(world_size=2, rank=rank, tp_size=2, enable_attention_dp=dp)
        windows = _bind_cpu(layer, engine=engine)
        first, second = _request(0, 1, 0, 1), _request(1, 2, 0, 2)
        first.py_request_id = 10 * rank if dp else 0
        second.py_request_id = first.py_request_id + 1
        _prepare(windows, first, second)
        md = _packed(second, first)
        x = torch.arange(36, dtype=torch.float32).reshape(3, 12) + rank * 100
        with _forward(md):
            with patch.object(md, "request_ids", [-1, -2]):
                layer(torch.arange(3), x, md)
            _check(windows, first, None)
            layer(torch.arange(3), x, md)
        _check(windows, first, x[2:3, :6] + 10)
        _check(windows, second, x[1:2, :6] + 10)
        windows.close()
        assert "preprocess_qkv" not in vars(layer)
    assert host_copies.call_count == 4


@pytest.mark.cpu_only
def test_producer_declares_a_source_and_detaches_on_close(host_copies):
    class Decoder(torch.nn.Module):
        layer_idx = 1

        def compression_query_source(self):
            def subscribe(stack, record):
                handle = self.register_forward_hook(lambda layer, args, q: record(q))
                stack.callback(handle.remove)

            return QuerySource((1, 4, torch.float32), subscribe)

        def forward(self, q):
            return q

    layer, req = Decoder(), _request(0, 2, 0, 2)
    # The declared producer owns layer 1, including when it declines capture.
    layer.attention = _attention()
    with patch.object(layer, "compression_query_source", return_value=None):
        assert _bind_cpu(layer) is None
    assert _bind_cpu(torch.nn.ModuleList([layer, Decoder()])) is None
    windows = _bind_cpu(layer)
    assert "preprocess_qkv" not in vars(layer.attention)
    q = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    with _forward(_prepare(windows, req)):
        assert layer(q) is q
        _check(windows, req, q[-1:])
        windows.close()
        assert layer(q) is q
    assert not layer._forward_hooks
    host_copies.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
def test_recompute_window_can_end_at_original_prompt_boundary():
    layer = _attention()
    req = _request(0, 12, 0, 4)
    req.orig_prompt_len = 6
    windows = _bind_cpu(layer, 4, end=lambda request: request.orig_prompt_len)
    chunks = []
    for start in (0, 4, 8):
        req.context_current_position = start
        req.is_first_context_chunk = start == 0
        q = torch.arange(start * 12, (start + 4) * 12, dtype=torch.float32).reshape(4, 12)
        md = _prepare(windows, req)
        with _forward(md):
            layer(torch.arange(start, start + 4), q, md)
        chunks.append(q[:, :6] + 10)
        _check(windows, req, None if start == 0 else torch.cat(chunks)[:6][2:6])
    windows.close()


@pytest.mark.cpu_only
def test_chunk_selection_uses_the_final_packed_size_and_restarts_on_recompute(host_copies):
    windows = _windows(3, phase=QueryPhase.CONTEXT_CHUNK)
    policy = _policy(windows)
    policy.should_capture = Mock(side_effect=lambda req, phase, step: step % 2 == 1)
    req = _request(0, 10, 0, 4)
    q = torch.arange(60, dtype=torch.float32).view(10, 6)

    for start, size in [(0, 4), (4, 4), (8, 2), (0, 4)]:
        req.is_first_context_chunk = start == 0
        req.context_current_position, req.context_chunk_size = start, 4
        batch = ScheduledRequests()
        if start == 8:
            batch.context_requests_last_chunk = [req]
        else:
            batch.context_requests_chunking = [req]
        policy.prepare_resources(batch)
        req.context_chunk_size = size
        chunk = q[start : start + size]
        with _forward(_packed(req)):
            windows.record(1, chunk)
            windows.record(3, chunk)
        _check(windows, req, None if start == 4 else chunk[-3:])
        policy.update_resources(batch)

    assert [call.args[1:] for call in policy.should_capture.call_args_list] == [
        (QueryPhase.CONTEXT_CHUNK, i) for i in (1, 2, 3, 1)
    ]
    assert host_copies.call_count == 6


@pytest.mark.cpu_only
def test_sampled_decode_tracks_each_request_and_preserves_the_confirmed_window(host_copies):
    windows = _windows(2, phase=QueryPhase.GENERATION, overlap=True)
    policy = _policy(windows)
    policy.should_capture = lambda req, phase, step: step % 2 == 0
    a, b = _request(0, 1, 1, 0), _request(1, 1, 1, 0)
    q = torch.arange(54, dtype=torch.float32).view(9, 6)
    previous = None
    for i in range(5):
        batch = ScheduledRequests()
        batch.generation_requests = [a] if i == 0 else [a, b]
        policy.prepare_resources(batch)
        md = _packed(*reversed(batch.generation_requests))
        md.num_contexts = 0
        with _forward(md):
            windows.record(1, q[max(0, 2 * i - 1) : 2 * i + 1])
        if previous is not None:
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
    windows = _windows(2)
    policy = _policy(windows)
    policy.should_capture = Mock(side_effect=[True, False])
    req = _request(0, 2, 0, 2)
    q = torch.ones(2, 6)
    for expected in (q, None):
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [req]
        policy.prepare_resources(batch)
        with _forward(_packed(req)):
            windows.record(1, q)
        _check(windows, req, expected)
    host_copies.assert_called_once()
    policy.on_request_finish = Mock(side_effect=ValueError("policy failed"))
    with pytest.raises(ValueError, match="policy failed"):
        policy.free_resources(req)
    with pytest.raises(RuntimeError, match="does not belong"):
        _check(windows, req, None)


def _decode(windows, requests, q, *, order=None):
    batch = ScheduledRequests()
    batch.generation_requests = list(requests)
    _policy(windows).prepare_resources(batch)
    md = _packed(*(order or requests))
    md.num_contexts = 0
    with _forward(md):
        windows.record(1, q)
    return batch


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
@pytest.mark.parametrize("phase", [QueryPhase.CONTEXT, QueryPhase.GENERATION, QueryPhase.BOTH])
def test_phase_selects_rows_and_reuses_only_contiguous_queries(phase):
    windows = _windows(4, phase=phase)
    r = _request(0, 34, 32, 2)
    q = torch.arange(10 * 6, dtype=torch.float32).reshape(10, 6)
    with _forward(_prepare(windows, r)):
        windows.record(1, q[:2])
    _check(windows, r, None)
    for i in range(2, 10):
        _decode(windows, [r], q[i : i + 1])
        expected = None
        if phase == QueryPhase.GENERATION:
            expected = q[max(2, i - 3) : i + 1]
        elif phase == QueryPhase.BOTH and i >= 3:
            expected = q[i - 3 : i + 1]
        _check(windows, r, expected)


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
@pytest.mark.parametrize("width", [1, 3])
def test_missing_query_recovers_only_after_refill(width):
    windows = _windows(width, phase=QueryPhase.BOTH)
    req = _request(0, 3, 0, 3)
    q = torch.arange(18, dtype=torch.float32).reshape(3, 6)
    with _forward(_prepare(windows, req)):
        windows.record(1, q)
    _decode(windows, [req], None)
    _check(windows, req, None)
    for i in range(width):
        _decode(windows, [req], q[i : i + 1])
        _check(windows, req, q[:width] if i + 1 == width else None)


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
def test_overlap_step_end_reads_its_own_queries_after_the_next_forward():
    a, b = _request(0, 3, 0, 3), _request(1, 2, 0, 2)
    windows = _windows(3, phase=QueryPhase.BOTH, overlap=True)
    policy = _policy(windows)
    resources = ResourceManager({POLICY: policy})
    q = torch.arange(9 * 6, dtype=torch.float32).reshape(9, 6)
    partial = ScheduledRequests()
    partial.context_requests_chunking = [a]
    a.context_chunk_size = 2
    resources.prepare_resources(partial)
    with _forward(_packed(a)):
        windows.record(1, q[:2])
    first = ScheduledRequests()
    first.context_requests_last_chunk = [a, b]
    a.is_first_context_chunk, a.context_current_position, a.context_chunk_size = False, 2, 1
    with patch.object(
        policy, "on_context_step_end", side_effect=lambda requests: _check(windows, a, q[:3])
    ) as end:
        resources.prepare_resources(first)
        with _forward(_packed(a, b)):
            windows.record(1, q[2:5])
        resources.update_resources(partial)
        end.assert_not_called()
        _check(windows, a, None)
        second = _decode(windows, [a, b], q[5:7], order=[b, a])
        resources.update_resources(first)
        end.assert_called_once_with([a, b])
    third = _decode(windows, [a, b], q[7:9])
    with patch.object(
        policy, "on_generation_step_end", side_effect=lambda batch: _check(windows, b, q[3:6])
    ) as end:
        resources.update_resources(second)
        end.assert_called_once()
    resources.update_resources(third)
    _check(windows, a, q[[2, 6, 7]])
    _check(windows, b, q[[4, 5, 8]])


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
@pytest.mark.parametrize("lookahead", [False, True], ids=["length-limit", "early-stop"])
def test_finish_reads_last_confirmed_query_before_resource_update(lookahead):
    windows = _windows(2, phase=QueryPhase.BOTH, overlap=True)
    policy = _policy(windows)
    resources = ResourceManager({POLICY: policy})
    req = _request(0, 2, 0, 2)
    q = torch.arange(24, dtype=torch.float32).view(4, 6)
    prefill = ScheduledRequests()
    prefill.context_requests_last_chunk = [req]
    resources.prepare_resources(prefill)
    with _forward(_packed(req)):
        windows.record(1, q[:2])
    _decode(windows, [req], q[2:3])
    resources.update_resources(prefill)
    if lookahead:
        _decode(windows, [req], q[3:])
    req.is_finished, req.py_decoding_iter = True, 2
    with patch.object(
        policy, "on_request_finish", side_effect=lambda r: _check(windows, r, q[1:3])
    ) as finish:
        resources.free_resources(req)
        finish.assert_called_once_with(req)


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
def test_generation_format_change_preserves_the_previous_callback():
    spec = QueryWindowSpec((1,), 1, include_phase=QueryPhase.GENERATION)
    source = QuerySource(
        (1, 4, torch.bfloat16), Mock(), alternate_dtype=torch.float8_e4m3fn, phases=QueryPhase.BOTH
    )
    windows = QueryWindows(spec, 2, {(1, "q"): source}, device="cpu", overlap=True)
    req = _request(0, 5, 5, 0)
    q = torch.ones(1, 4, dtype=torch.bfloat16)
    first = _decode(windows, [req], q)
    second = _decode(windows, [req], (q * 2).to(torch.float8_e4m3fn))
    for batch, expected in [(first, q), (second, q * 2)]:
        windows.select_batch(batch)
        with windows.query_window(req, 1) as rows:
            assert torch.equal(rows.flatten(1).float(), expected.float())


@pytest.mark.cpu_only
def test_phase_selection_and_binding_cleanup():
    engine = _engine(_attention())
    with pytest.raises(ValueError, match="fixed prefill"):
        QueryWindowSpec((1,), 1, end=lambda r: r.orig_prompt_len, include_phase=QueryPhase.BOTH)
    with pytest.raises(ValueError, match="phase"):
        QueryWindowSpec((1,), 1, include_phase=QueryPhase(0))
    with pytest.raises(ValueError, match="prompt window"):
        QueryWindowSpec((1,), 1, include_phase=QueryPhase.CONTEXT_CHUNK | QueryPhase.CONTEXT)
    assert _bind_cpu(_CSA2(), phase=QueryPhase.GENERATION) is None
    with (
        patch.object(torch, "empty_like", side_effect=torch.OutOfMemoryError("scratch allocation")),
        pytest.raises(torch.OutOfMemoryError),
    ):
        _bind_cpu(engine.model, 3, engine, phase=QueryPhase.BOTH)
    assert "preprocess_qkv" not in vars(engine.model)


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
def test_native_release_after_failed_forward_invalidates_rolling_queries():
    layer = _attention()
    windows = _bind_cpu(layer, phase=QueryPhase.BOTH)
    req = _request(0, 1, 0, 1)
    with _forward(_prepare(windows, req)):
        layer(torch.arange(1), torch.ones(1, 12), _packed(req))
    windows.prepare_batch(SimpleNamespace(context_requests=[], generation_requests=[req]))
    md = _packed(req)
    md.num_contexts = 0
    with (
        _forward(md),
        patch.object(layer, "o_proj", side_effect=RuntimeError("forward failed")),
        pytest.raises(RuntimeError, match="forward failed"),
    ):
        layer(torch.arange(1), torch.zeros(1, 12), md)
    windows.release(req)
    with pytest.raises(RuntimeError, match="does not belong"):
        _check(windows, req, None)
    windows.close()


@pytest.mark.parametrize("phase", [QueryPhase.CONTEXT, QueryPhase.BOTH, QueryPhase.GENERATION])
def test_promoted_context_and_reordered_decode_graph(phase):
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import (
        _make_single_token_context_graph_batch,
    )

    engine = _engine(_attention())
    hooks = []
    engine.cuda_graph_runner = SimpleNamespace(
        enabled=True,
        register_post_replay_hook=hooks.append,
        unregister_post_replay_hook=hooks.remove,
    )
    windows = QueryWindows.bind(QueryWindowSpec((1,), 3, include_phase=phase), engine, capacity=2)
    a, b = _make_request_stub(7, 4), _make_request_stub(8, 1)
    for slot, req in enumerate((a, b)):
        req.py_seq_slot, req.prompt_len, req.is_first_context_chunk = slot, req.py_prompt_len, True
    a.context_current_position, a.context_chunk_size = 0, 3
    q = torch.arange(3 * 6, dtype=torch.float32, device="cuda").reshape(3, 6)
    with _forward(_prepare(windows, a)):
        windows.record(1, q)
    a.context_current_position, a.context_chunk_size, a.is_first_context_chunk = 3, 1, False
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [a, b]
    packed, promoted = _make_single_token_context_graph_batch(batch)
    assert promoted == {7, 8}
    md = AttentionMetadata(max_num_requests=2, max_num_tokens=8)
    md.num_contexts, md.num_generations, md.is_cuda_graph = 0, 2, True
    md.request_ids = [r.py_request_id for r in packed.generation_requests]
    inputs = torch.zeros((2, 12), device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), _forward(md):
        engine.model(torch.arange(2, device="cuda"), inputs, md)
    expected = {7: q if phase != QueryPhase.GENERATION else q[:0], 8: q[:0]}
    with patch.object(
        engine.model, "forward", side_effect=AssertionError("Python forward during replay")
    ):
        for i in range(6):
            if i:
                batch = ScheduledRequests()
                batch.generation_requests = [a, b]
                md.request_ids.reverse()
            _policy(windows).prepare_resources(batch)
            inputs.copy_(torch.arange(24, device="cuda").view(2, 12) + 100 * i)
            graph.replay()
            for hook in hooks:
                hook(None, 2, {}, {"attn_metadata": md})
            for req in (a, b):
                rid = req.py_request_id
                row = md.request_ids.index(rid)
                if (QueryPhase.GENERATION if i else QueryPhase.CONTEXT) in phase:
                    expected[rid] = torch.cat((expected[rid], inputs[row : row + 1, :6] + 10))[-3:]
                _check(windows, req, expected[rid] if len(expected[rid]) else None)
    windows.close()
    assert not hooks and "preprocess_qkv" not in vars(engine.model)


@pytest.mark.cpu_only
def test_method_selects_complete_native_fields(host_copies):
    callbacks = {}

    def subscribe(name):
        def attach(stack, record):
            callbacks[name] = record
            stack.callback(callbacks.pop, name)

        return attach

    class Model(torch.nn.Module):
        def compression_query_sources(self, layers, fields):
            assert layers == (1, 2) and fields == ("q", "scale")
            return {
                (1, "q"): QuerySource((1, 4, torch.uint8), subscribe("q")),
                (1, "scale"): QuerySource((1, 1, torch.float32), subscribe("scale")),
                (2, "q"): QuerySource((1, 4, torch.uint8), Mock(side_effect=AssertionError)),
            }

    with pytest.raises(ValueError, match="field"):
        QueryWindowSpec((1,), 1, fields=("q", "q"))
    spec = QueryWindowSpec((1, 2), 1, fields=("q", "scale"))
    with patch.object(QueryWindows, "__init__", partialmethod(QueryWindows.__init__, device="cpu")):
        windows = QueryWindows.bind(spec, _engine(Model()), capacity=1)
    req = _request(0, 1, 0, 1)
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
    engine.cuda_graph_runner = runner = Mock(enabled=True)
    engine.model.compression_query_sources = Mock(
        return_value={
            (1, name): QuerySource((1, 4, dtype), Mock(), phases=QueryPhase.GENERATION)
            for name, dtype in (("q", torch.uint8), ("scale", torch.float8_e4m3fn))
        }
    )
    spec = QueryWindowSpec((1,), 2, include_phase=QueryPhase.GENERATION, fields=("q", "scale"))
    windows = QueryWindows.bind(spec, engine, capacity=3)
    hook = runner.register_post_replay_hook.call_args.args[0]
    a, b = _request(2, 1, 1, 0), _request(0, 1, 1, 0)
    batch = ScheduledRequests()
    batch.generation_requests = [a, b]
    md = AttentionMetadata(max_num_requests=3, max_num_tokens=3)
    md.num_contexts, md.num_generations, md.is_cuda_graph = 0, 3, True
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
        graph.replay()
        hook(None, 3, {}, {"attn_metadata": md})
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
    engine.cuda_graph_runner = Mock(enabled=True)
    windows = QueryWindows.bind(
        QueryWindowSpec((1,), 1, include_phase=QueryPhase.BOTH), engine, capacity=2
    )
    req = _request(0, 1, 0, 1)
    q = torch.zeros(1, 6, device="cuda")
    with _forward(_prepare(windows, req)):
        windows.record(1, q)
    md = AttentionMetadata(max_num_requests=2, max_num_tokens=8)
    md.request_ids, md.is_cuda_graph, md.num_contexts, md.num_generations = [0], True, 0, 1
    with (
        _forward(md),
        patch.object(device_copy, "row_copier", side_effect=AssertionError("copy during warmup")),
    ):
        windows.record(1, q)
    windows.prepare_batch(SimpleNamespace(context_requests=[], generation_requests=[req]))
    hook = engine.cuda_graph_runner.register_post_replay_hook.call_args.args[0]
    hook(None, 1, {}, {"attn_metadata": md})
    _check(windows, req, None)
    windows.close()


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["external", "append", "fused", "identity"])
def test_mla_observes_only_positioned_context_before_absorption(mode, host_copies):
    from tensorrt_llm._torch.attention.mla import MLA
    from tensorrt_llm._torch.modules.kimi_k3_mla.kimi_k3_mla_attention import KimiK3MLAAttention

    cls = KimiK3MLAAttention if mode == "identity" else MLA
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.layer_idx, layer.num_heads_tp, layer.qk_head_dim = 1, 2, 3
    layer.dtype, layer.apply_rotary_emb = torch.float32, mode == "external"
    req, q = _request(0, 2, 0, 2), torch.arange(12, dtype=torch.float32).reshape(2, 6)
    with patch.object(cls, "forward_absorption_context", return_value=None) as native:
        windows = _bind_cpu(layer)
        md = _prepare(windows, req)
        with _forward(md):
            layer.forward_absorption_context(q, q, q, md, q, q_rope_applied=mode == "append")
        native.assert_called_once_with(q, q, q, md, q, q_rope_applied=mode == "append")
        _check(windows, req, None if mode == "fused" else q[-1:])
        assert host_copies.call_count == int(mode != "fused")
        windows.close()
        assert "forward_absorption_context" not in vars(layer)


@pytest.mark.cpu_only
def test_nope_sparse_attention_never_records_index_or_generation_queries(host_copies):
    class Sparse(torch.nn.Module):
        layer_idx, num_heads, qk_head_dim, qk_rope_head_dim = 1, 2, 3, 0
        q_b_proj = SimpleNamespace(dtype=torch.float32)

        def _select_and_attend_paged(
            self, q_resid, query, index_weights, visible, metadata, input_type
        ):
            return query

    layer, req = Sparse(), _request(0, 2, 0, 2)
    windows = _bind_cpu(layer)
    q = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    with _forward(_prepare(windows, req)):
        for phase in [AttentionInputType.generation_only, AttentionInputType.context_only]:
            assert layer._select_and_attend_paged(-q, q, -q, None, None, phase) is q
    host_copies.assert_called_once()
    _check(windows, req, q[-1:].flatten(1))
    windows.close()


class _CSA2(torch.nn.Module):
    layer = SimpleNamespace(layer_idx=1)
    num_heads_tp, qk_head_dim, dtype = 1, 4, torch.bfloat16

    def _rope_query(self, q, positions):
        return q + 1, False

    def _project_prefill_query_and_swa(self, q, **kwargs):
        return -q, q, -q


@pytest.mark.cpu_only
def test_existing_query_subscription_is_never_replaced():
    layer = _CSA2()
    windows = _bind_cpu(layer)
    assert windows is not None
    try:
        with patch.object(QueryWindows, "__init__", side_effect=AssertionError):
            assert QueryWindows.bind(QueryWindowSpec((1,), 1), _engine(layer), capacity=2) is None
    finally:
        windows.close()


@pytest.mark.cpu_only
@pytest.mark.parametrize("path", ["rope", "fused", "fp8"])
def test_csa2_ignores_latent_unrotated_and_unwritten_rows(path, host_copies):
    layer, req = _CSA2(), _request(0, 2, 0, 2)
    windows = _bind_cpu(layer)
    q = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    fp8 = q.to(torch.float8_e4m3fn)
    with _forward(_prepare(windows, req)):
        layer._project_prefill_query_and_swa(q)
        host_copies.assert_not_called()
        if path == "rope":
            expected, _ = layer._rope_query(q, torch.arange(2))
        else:
            layer._project_prefill_query_and_swa(
                -q, positions=torch.arange(2), quant_q=fp8, fp8_only=path == "fp8"
            )
            expected = fp8 if path == "fp8" else -q
    with windows.query_window(req, 1) as rows:
        assert rows.dtype == expected.dtype
        assert torch.equal(rows.flatten(1).float(), expected[-1:].float())
    windows.close()


@pytest.mark.cpu_only
def test_v4_requires_full_rotated_fp8_and_preserves_native_output(host_copies):
    class V4(torch.nn.Module):
        layer_idx, num_heads_tp, qk_head_dim, dtype = 1, 1, 4, torch.bfloat16
        _quant_scale_qkv = 1
        _fused_q_rope_applied = _fused_kv_norm_active = apply_rotary_emb = False

        def forward_absorption_context(self):
            pytest.fail("V4 has its own context path")

        def _attn_forward_gen(self, attn_backend, q, **kwargs):
            return q

    layer, req = V4(), _request(1, 2, 0, 2)
    windows = _bind_cpu(layer)
    placeholder = torch.zeros(2, 4, dtype=torch.bfloat16)
    fp8 = torch.arange(8).reshape(2, 1, 4).to(torch.float8_e4m3fn)
    with _forward(_prepare(windows, req)):

        def run(phase):
            return layer._attn_forward_gen(
                None, placeholder, attention_input_type=phase, quant_q_buffer=fp8
            )

        run(AttentionInputType.context_only)
        layer._fused_kv_norm_active = True
        run(AttentionInputType.generation_only)
        host_copies.assert_not_called()
        assert run(AttentionInputType.context_only) is placeholder
        with windows.query_window(req, 1) as rows:
            assert torch.equal(rows.float(), fp8[-1:].float())
    windows.close()


@pytest.mark.cpu_only
def test_mixed_query_formats_do_not_silently_form_a_complete_window(host_copies):
    layer, req = _CSA2(), _request(0, 2, 0, 1)
    windows = _bind_cpu(layer, width=2)
    q = torch.ones(1, 4, dtype=torch.bfloat16)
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


@pytest.mark.cpu_only
def test_dense_cached_mla_observes_the_in_place_append(host_copies):
    class Backend:
        def mla_rope_append_paged_kv_assign_q(self, q, *args):
            q.add_(3)

    class Dense(torch.nn.Module):
        layer_idx, num_heads_tp, qk_head_dim, dtype = 1, 1, 4, torch.float32

        def forward_absorption_context(self, q):
            return q

    layer, req = Dense(), _request(0, 2, 0, 2)
    layer.mha = Backend()
    windows = _bind_cpu(layer)
    q = torch.zeros(2, 4)
    with _forward(_prepare(windows, req)):
        layer.mha.mla_rope_append_paged_kv_assign_q(q, None, None)
    _check(windows, req, torch.full((1, 4), 3.0))
    windows.close()
    assert "mla_rope_append_paged_kv_assign_q" not in vars(layer.mha)


def test_shared_context_copies_unit_fp8_into_its_own_slot():
    class Shared(torch.nn.Module):
        layer, hl, hd = 1, 2, 4

        def _shared_context(self, ctx, q, *args):
            return q

    layer = Shared()
    windows = QueryWindows.bind(QueryWindowSpec((1,), 2), _engine(layer), capacity=2)
    first, second = _request(0, 3, 0, 3), _request(1, 1, 0, 1)
    q = torch.arange(32, device="cuda").reshape(4, 2, 4).to(torch.float8_e4m3fn)
    with _forward(_prepare(windows, first, second)):
        assert layer._shared_context(None, q) is q
    for req, expected in [(first, q[1:3]), (second, q[3:])]:
        with windows.query_window(req, 1) as rows:
            assert rows.dtype == q.dtype
            assert torch.equal(rows.float(), expected.float())
    windows.close()


@pytest.mark.cpu_only
def test_pipeline_capture_only_binds_local_layers(host_copies):
    """Layer 1 belongs to the second PP rank. Its Q does not cross a stage boundary."""
    for rank in (0, 1):
        layer = _attention()
        layer.layer_idx = rank
        engine = _engine(layer)
        engine.mapping = Mapping(world_size=2, rank=rank, tp_size=1, pp_size=2)
        windows = _bind_cpu(layer, engine=engine)
        if rank == 0:
            assert windows is None
            assert "preprocess_qkv" not in vars(layer)
            continue
        request = _request(0, 2, 0, 2)
        x = torch.arange(24, dtype=torch.float32).reshape(2, 12)
        md = _prepare(windows, request)
        with _forward(md):
            layer(torch.arange(2), x, md)
        _check(windows, request, x[-1:, :6] + 10)
        windows.close()
    host_copies.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize("role", [None, "context", "generation"])
def test_recompute_limit_is_global_even_on_a_pipeline_stage_without_queries(role):
    req = _request(0, 1591, 0, 512)
    req.orig_prompt_len = 1495
    req.is_context_only_request = role == "context"
    for rank in (0, 1):
        # A full model can expose layer 1 even on the first pipeline stage.
        layer = _attention()
        engine = _engine(layer)
        engine.mapping = Mapping(world_size=2, rank=rank, pp_size=2)
        cache = object.__new__(KVCacheManagerV2)
        cache.pp_layers, cache.is_draft, cache.tokens_per_block = [rank], False, 32
        manager = KVCacheCompressionManager(SimpleNamespace(changes_physical_kv_length=False))
        manager.query_window_spec = QueryWindowSpec(
            (1,), 64, end=lambda r: r.orig_prompt_len, on_reuse=QueryReusePolicy.RECOMPUTE_WINDOW
        )
        with (
            patch.object(
                QueryWindows, "__init__", partialmethod(QueryWindows.__init__, device="cpu")
            ),
            patch.object(_util.Distributed, "get") as group,
        ):
            group.return_value.allreduce.return_value = 0
            bind_compression_manager(
                manager,
                engine.mapping,
                cache,
                None,
                model_engine=engine,
                max_num_sequences=2,
                role=role,
            )
        assert (manager.query_windows is not None) == (rank == 1 and role != "generation")
        assert ("preprocess_qkv" in vars(layer)) == (manager.query_windows is not None)
        assert cache.context_reuse_claim_limit(req) == (None if role == "generation" else 1408)
        cache._spec_recompute_tail = 256
        assert cache.context_reuse_claim_limit(req) == (1408 if role == "context" else 1312)
        req.py_prompt_logprobs = 1
        assert cache.context_reuse_claim_limit(req) == 0
        req.py_prompt_logprobs = None
        cache._spec_recompute_tail = 0
        manager.unbind_kv_cache_managers()
        assert cache.context_reuse_claim_limit(req) is None


@pytest.mark.cpu_only
def test_required_window_cannot_silently_reduce_reuse_without_a_source():
    with pytest.raises(ValueError, match="context capture"):
        QueryWindowSpec((1,), 4, QueryPhase.GENERATION, on_reuse=QueryReusePolicy.RECOMPUTE_WINDOW)
    manager = KVCacheCompressionManager(SimpleNamespace(changes_physical_kv_length=False))
    manager.query_window_spec = QueryWindowSpec((1,), 8, on_reuse=QueryReusePolicy.RECOMPUTE_WINDOW)
    cache = object.__new__(KVCacheManagerV2)
    with pytest.raises(ValueError, match="local source"):
        bind_compression_manager(
            manager,
            Mapping(),
            cache,
            None,
            model_engine=_engine(torch.nn.Identity()),
            max_num_sequences=2,
        )
    assert manager.query_windows is None and cache.kv_compression_recompute_tail is None


def _linear_engine(mode=SpeculativeDecodingMode.MTP):
    layer = _attention()
    layer.draft_model = _attention()
    engine = _engine(layer)
    engine.spec_config = SimpleNamespace(
        spec_dec_mode=mode, is_linear_tree=True, tokens_per_gen_step=4
    )
    return engine


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mode",
    [
        SpeculativeDecodingMode.MTP,
        SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL,
        SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
        SpeculativeDecodingMode.DRAFT_TARGET_ONE_MODEL,
    ],
)
def test_only_target_queries_bind_for_linear_speculation(mode):
    engine = _linear_engine(mode)
    target = engine.model
    windows = _bind_cpu(target, engine=engine, phase=QueryPhase.BOTH)
    assert "preprocess_qkv" in vars(target)
    assert "preprocess_qkv" not in vars(target.draft_model)
    windows.close()
    engine.spec_config.use_dynamic_tree = True
    assert _bind_cpu(target, engine=engine, phase=QueryPhase.GENERATION) is None
    _bind_cpu(target, engine=engine, phase=QueryPhase.CONTEXT_CHUNK).close()


def _verify_step(policy, requests, lengths, q):
    batch = ScheduledRequests()
    batch.generation_requests = list(requests)
    policy.prepare_resources(batch)
    md = _packed(*requests)
    md.num_contexts = 0
    md.seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cpu")
    with _forward(md):
        policy.query_windows.record(1, q)
    return batch


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
def test_linear_verification_commits_only_confirmed_rows_across_overlap_and_stop():
    engine = _linear_engine()
    engine.llm_args.disable_overlap_scheduler = False
    w = _bind_cpu(engine.model, width=3, engine=engine, phase=QueryPhase.BOTH)
    policy = _policy(w)
    a, b = _request(0, 2, 0, 2), _request(1, 1, 0, 1)
    q = torch.arange(24 * 6, dtype=torch.float32).reshape(-1, 6)
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [a, b]
    policy.prepare_resources(batch)
    with _forward(_packed(a, b)):
        w.record(1, q[:3])
    first = _verify_step(policy, [b, a], [2, 4], q[3:9])
    policy.update_resources(batch)
    _check(w, a, q[:2])
    _check(w, b, q[2:3])
    second = _verify_step(policy, [a, b], [4, 1], q[9:14])
    a.py_decoding_iter = b.py_decoding_iter = 2
    a.max_beam_num_tokens, b.max_beam_num_tokens = 5, 3
    policy.update_resources(first)
    _check(w, a, q[[1, 5, 6]])
    _check(w, b, q[2:4])
    _verify_step(policy, [b, a], [1, 1], q[14:16])
    a.py_decoding_iter = b.py_decoding_iter = 3
    a.max_beam_num_tokens, b.max_beam_num_tokens = 9, 4
    policy.update_resources(second)
    _check(w, a, q[10:13])
    _check(w, b, q[[2, 3, 13]])
    # EOS stops after one token, although the next verification already ran.
    _verify_step(policy, [b], [4], q[16:20])
    b.is_finished, b.py_decoding_iter, b.max_beam_num_tokens = True, 4, 5
    policy.on_request_finish = lambda req: _check(w, req, q[[3, 13, 14]])
    policy.free_resources(b)
    w.close()


@pytest.mark.parametrize("row_count", [8, 5], ids=["full", "incomplete-second-request"])
def test_verified_graph_replay_preserves_samples_and_shortens_a_final_step(row_count):
    engine = _linear_engine(SpeculativeDecodingMode.EAGLE3_ONE_MODEL)
    hooks = []
    engine.cuda_graph_runner = SimpleNamespace(
        enabled=True,
        register_post_replay_hook=hooks.append,
        unregister_post_replay_hook=hooks.remove,
    )
    w = QueryWindows.bind(QueryWindowSpec((1,), 2, QueryPhase.GENERATION), engine, capacity=2)
    policy = _policy(w)
    policy.should_capture = lambda req, phase, step: step % 2 == 0
    req = _request(0, 3, 3, 0)
    md = AttentionMetadata(max_num_requests=2, max_num_tokens=8)
    md.seq_lens = torch.tensor([4, 4], dtype=torch.int32, device="cpu")
    md.request_ids, md.prompt_lens, md.is_cuda_graph, md.num_contexts = [99, 0], [0, 3], True, 0
    q = torch.zeros(8, 6, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), _forward(md):
        # The second request needs rows 4..7. The allocation can hold all eight rows.
        w.record(1, q[:row_count])
    total = 4
    retained = None
    for step, count in enumerate((2, 3, 1, 1), 1):
        batch = ScheduledRequests()
        batch.generation_requests = [req]
        policy.prepare_resources(batch)
        q.copy_(torch.arange(48, device="cuda").reshape(8, 6) + 100 * step)
        graph.replay()
        hooks[0](None, 8, {}, {"attn_metadata": md})
        total += count
        req.py_decoding_iter, req.max_beam_num_tokens = step + 1, total
        if step == 4:
            req.is_finished, req.py_num_accepted_draft_tokens = True, 3
            expected = torch.cat([retained, q[4:5]]) if retained is not None else None
            policy.on_request_finish = lambda r: _check(w, r, expected)
            policy.free_resources(req)
        else:
            policy.update_resources(batch)
            if step == 2 and row_count == len(q):
                _check(w, req, q[5:7])
                retained = q[6:7].clone()
            else:
                _check(w, req, None)
    w.close()
    assert not hooks


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
def test_disaggregated_workers_share_a_policy_but_not_a_query_ring():
    spec = QueryWindowSpec((1,), 3, QueryPhase.BOTH, on_reuse=QueryReusePolicy.RECOMPUTE_WINDOW)
    q = torch.arange(60, dtype=torch.float32).view(10, 6)
    for role in ("context", "generation"):
        manager = KVCacheCompressionManager(SimpleNamespace(changes_physical_kv_length=False))
        manager.query_window_spec = spec
        engine = _linear_engine()
        cache = object.__new__(KVCacheManagerV2)
        cache.is_draft, cache.tokens_per_block = False, 4
        with patch.object(
            QueryWindows, "__init__", partialmethod(QueryWindows.__init__, device="cpu")
        ):
            bind_compression_manager(
                manager,
                engine.mapping,
                cache,
                None,
                model_engine=engine,
                max_num_sequences=1,
                role=role,
            )
        r = _request(0, 7, 4, 3)
        w = manager.query_windows
        if role == "context":
            assert cache.context_reuse_claim_limit(r) == 4
            batch = ScheduledRequests()
            batch.context_requests_last_chunk = [r]
            manager.prepare_resources(batch)
            with _forward(_packed(r)):
                w.record(1, q[4:7])
            _check(w, r, q[4:7])
        else:
            assert cache.context_reuse_claim_limit(r) is None
            batch = _verify_step(manager, [r], [3], q[7:])
            r.py_decoding_iter, r.max_beam_num_tokens = 2, 9
            manager.update_resources(batch)
            _check(w, r, q[7:8])
        manager.free_resources(r)
        manager.shutdown()
