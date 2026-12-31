# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise query capture through the KVCC binding and the public window readers."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.kv_cache_compression.query_capture import (
    QueryCapture,
    QueryPhase,
    QuerySource,
)
from tensorrt_llm._torch.kv_cache_compression.runtime import (
    bind_compression_manager,
    initialize_compression_manager,
)
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm._torch.utils import model_extra_attrs
from tensorrt_llm._utils import current_cuda_stream
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
from tensorrt_llm.mapping import Mapping

from .conftest import make_fake_v2, make_request


def _request(slot, length=1, start=0, count=None):
    return make_request(
        slot,
        py_seq_slot=slot,
        prompt_len=length,
        py_prompt_len=length,
        context_current_position=start,
        context_chunk_size=length - start if count is None else count,
        is_first_context_chunk=True,
        is_generation_only_request=False,
        py_request_resources_released=False,
        is_finished=False,
    )


def _engine(model, *, overlap=False, spec=None, graph=None, role=None):
    args = SimpleNamespace(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.DISABLED,
        torch_compile_config=None,
        max_beam_width=1,
        disable_overlap_scheduler=not overlap,
        cache_transceiver_config=None,
        env_overrides={"TRTLLM_DISAGG_ROLE": role} if role else {},
    )
    return SimpleNamespace(
        model=model,
        llm_args=args,
        mapping=Mapping(),
        spec_config=spec,
        cuda_graph_runner=graph,
        prepare_query_capture=None,
    )


@contextmanager
def _bound(capture, model=None, *, disagg=False, cache=None, policy=None, capacity=2, **options):
    if model is None:
        source = QuerySource((2, 3, torch.float32), Mock(), phases=QueryPhase.BOTH)
        model = SimpleNamespace(compression_query_sources=Mock(return_value={(1, "q"): source}))
    engine = _engine(model, **options)
    if cache is None:
        cache = make_fake_v2()
        cache._stream = torch.cuda.current_stream()
    engine.mapping = cache.mapping
    if policy is None:
        policy = KVCacheCompressionManager(SimpleNamespace(changes_physical_kv_length=False))
    policy.query_capture = capture
    initialize_compression_manager(policy, engine.llm_args, engine, is_disagg=disagg)
    bind_compression_manager(
        policy, engine.mapping, cache, None, model_engine=engine, max_num_sequences=capacity
    )
    try:
        yield policy, engine, cache
    finally:
        policy.shutdown()
    assert engine.prepare_query_capture is None
    assert cache.required_prompt_tail is None and policy.kvcc_buffers is None


def _dispatch(engine, *, context=(), generation=()):
    batch = ScheduledRequests()
    batch.context_requests_chunking = list(context)
    batch.generation_requests = list(generation)
    engine.prepare_query_capture(batch)
    return batch


def _write(capture, batch, q, *, lengths=None, field="q"):
    context = batch.context_requests
    md = SimpleNamespace(
        request_ids=[r.py_request_id for r in batch.all_requests()],
        prompt_lens=[r.context_chunk_size for r in context],
        num_contexts=len(context),
        seq_lens=None
        if lengths is None
        else torch.tensor(lengths, dtype=torch.int32, device="cpu"),
        is_cuda_graph=False,
    )
    with model_extra_attrs({"attention_metadata": lambda: md}):
        capture.record(1, q, field=field)


def _check(capture, request, expected):
    with capture.take_window(request, 1) as rows:
        if expected is None:
            assert rows is None
        else:
            assert rows.dtype == expected.dtype
            assert torch.equal(rows.flatten(1), expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "options",
    [
        {"width": 0},
        {"layers": (1, 1)},
        {"fields": ()},
        {"phases": QueryPhase.CONTEXT | QueryPhase.CONTEXT_CHUNK},
        {"phases": QueryPhase.GENERATION, "recompute_on_reuse": True},
        {"phases": QueryPhase.BOTH, "end": lambda r: r.prompt_len},
    ],
)
def test_invalid_declarations_fail_before_discovery(options):
    model = SimpleNamespace(compression_query_sources=Mock())
    with pytest.raises(ValueError):
        QueryCapture(**({"layers": (1,), "width": 2} | options)).initialize(
            _engine(model), is_disagg=False
        )
    model.compression_query_sources.assert_not_called()


@pytest.mark.cpu_only
def test_missing_source_only_blocks_required_windows():
    engine = _engine(torch.nn.Identity())
    optional = QueryCapture((1,), 2)
    optional.initialize(engine, is_disagg=False)
    _check(optional, _request(0), None)
    with pytest.raises(ValueError, match="local source"):
        QueryCapture((1,), 2, recompute_on_reuse=True).initialize(engine, is_disagg=False)


def test_packed_fields_share_one_index_and_require_complete_rows():
    sources = {
        (1, "q"): QuerySource((1, 4, torch.uint8), Mock(), phases=QueryPhase.BOTH),
        (1, "scale"): QuerySource((1, 1, torch.float32), Mock(), phases=QueryPhase.BOTH),
    }
    model = SimpleNamespace(compression_query_sources=Mock(return_value=sources))
    capture = QueryCapture((1,), 1, QueryPhase.BOTH, fields=("q", "scale"))
    request = _request(0)
    q = torch.tensor([[0x80, 0x02, 0xEF, 0x7F]], dtype=torch.uint8, device="cuda")
    with _bound(capture, model) as (_, engine, _):
        batch = _dispatch(engine, context=[request])
        _write(capture, batch, q)
        with capture.take([request]) as groups:
            assert not groups
        _write(capture, batch, torch.ones(1, 1, device="cuda"), field="scale")
        with capture.take([request]) as (group,):
            assert group.indices.tolist() == [[0, 0, 0, 1]]
            assert torch.equal(group.rows[1, "q"][0, 0], q)
            assert group.rows[1, "scale"].dtype == torch.float32

        # A short field must not hide or renumber a valid request in the same batch.
        other = _request(1)
        batch = _dispatch(engine, generation=[request, other])
        _write(capture, batch, q.repeat(2, 1))
        _write(capture, batch, torch.ones(1, 1, device="cuda"), field="scale")
        with capture.take([other, request]) as (group,):
            assert group.indices.tolist() == [[1, 0, 0, 1]]


def test_policy_and_queries_share_only_the_current_binding():
    class Policy(KVCacheCompressionManager):
        def bind_kv_cache_managers(self, target, draft=None):
            super().bind_kv_cache_managers(target, draft)
            self.kvcc_buffers.constant("scores", [2.0, 3.0])
            self.kvcc_buffers.allocate()

    policy = Policy(SimpleNamespace(changes_physical_kv_length=True))
    previous = make_fake_v2()
    policy.bind_kv_cache_managers(previous)
    old_scores = policy.kvcc_buffers["scores"].fill_(7)
    capture, request = QueryCapture((1,), 1), _request(0)
    with _bound(capture, policy=policy) as (_, engine, cache):
        assert not previous.kv_compression_manages_history and cache.kv_compression_manages_history
        scores = policy.kvcc_buffers["scores"]
        _write(capture, _dispatch(engine, context=[request]), torch.ones(1, 6, device="cuda"))
        with capture.take([request]) as (group,):
            views = scores, group.indices, group.rows[1, "q"]
            assert len({v.untyped_storage().data_ptr() for v in views}) == 1
            assert scores.tolist() == [2, 3] and old_scores.tolist() == [7, 7]
    assert not cache.kv_compression_manages_history


@pytest.mark.parametrize(
    "peer_failure,error,message",
    [(True, RuntimeError, "another rank"), (False, ValueError, "owns query layers")],
)
def test_failed_pipeline_binding_detaches_the_local_source(peer_failure, error, message):
    cache = make_fake_v2()
    cache.mapping = Mapping(world_size=2, pp_size=2, rank=1)
    cache.pp_layers, cache._stream = [1], torch.cuda.current_stream()
    policy = KVCacheCompressionManager(SimpleNamespace(changes_physical_kv_length=True))
    capture = QueryCapture((1, 2), 1, recompute_on_reuse=True)
    detach = Mock()
    source = QuerySource((1, 4, torch.float32), lambda stack, record: stack.callback(detach))
    model = SimpleNamespace(compression_query_sources=Mock(return_value={(1, "q"): source}))
    group = Mock()
    group.allreduce.return_value = int(peer_failure)
    group.allgather.return_value = [[0], [1]]
    with (
        patch.object(Distributed, "get", return_value=group),
        pytest.raises(error, match=message),
        _bound(capture, model, cache=cache, policy=policy),
    ):
        pytest.fail("the pipeline must reject this binding")
    detach.assert_called_once_with()
    assert policy.kvcc_buffers is None and policy.kv_cache_manager is None
    assert cache.required_prompt_tail is None and not cache.kv_compression_manages_history


@pytest.mark.parametrize("merge", [False, True])
def test_query_indices_land_before_eager_readers(merge):
    site = device_copy.CopySite.KVCC_QUERY_INDICES
    plan = device_copy.CopyPlan(merge={site}, parallel_scatter=True)
    q = torch.arange(12, device="cuda", dtype=torch.float32).view(2, 6)
    request = _request(0, 2)
    capture = QueryCapture((1,), 1)
    copier = device_copy.DeviceCopier(plan, q.device) if merge else None
    with (
        _bound(capture) as (_, engine, _),
        device_copy.active(copier),
        patch.object(device_copy, "copy", wraps=device_copy.copy) as upload,
    ):
        device_copy.begin()
        _write(capture, _dispatch(engine, context=[request]), q)
        with capture.take([request]) as (group,):
            assert group.indices.tolist() == [[0, 0, 0, 1]]
            assert torch.equal(group.rows[1, "q"][0, 0].flatten(), q[1])
        assert [call.args[0] for call in upload.call_args_list] == [site, site]
        device_copy.flush()


def test_reordered_fields_on_different_streams_share_the_write_index():
    capture = QueryCapture((1,), 1, fields=("q", "scale"))
    sources = {(1, name): QuerySource((1, 1, torch.float32), Mock()) for name in capture.fields}
    model = SimpleNamespace(compression_query_sources=Mock(return_value=sources))
    a, b = _request(0), _request(1)
    with _bound(capture, model) as (_, engine, _):
        batch = _dispatch(engine, context=[a, b])
        stream = current_cuda_stream()
        with patch.object(stream, "wait_event", wraps=stream.wait_event) as first:
            _write(capture, batch, torch.tensor([[1.0], [2.0]], device="cuda"))
        # The second producer overwrites the shared table in reverse order.
        batch.context_requests_chunking.reverse()
        with torch.cuda.stream(torch.cuda.Stream()):
            other = current_cuda_stream()
            with patch.object(other, "wait_event", wraps=other.wait_event) as second:
                _write(capture, batch, torch.tensor([[4.0], [3.0]], device="cuda"), field="scale")
            second.assert_any_call(first.call_args_list[0].args[0])
        with capture.take([a, b]) as (group,):
            assert group.rows[1, "q"].flatten().tolist() == [1, 2]
            assert group.rows[1, "scale"].flatten().tolist() == [3, 4]


def test_unselected_negative_length_cannot_shift_a_later_query():
    capture = QueryCapture((1,), 1, should_capture=lambda req, *_: req.py_request_id == 1)
    invalid, valid = _request(0), _request(1)
    with _bound(capture) as (_, engine, _):
        batch = _dispatch(engine, context=[invalid, valid])
        invalid.context_chunk_size = -1
        with pytest.raises(ValueError, match="packed"):
            _write(capture, batch, torch.zeros(1, 6, device="cuda"))


def test_partial_subscription_rolls_back():
    detach = Mock()
    sources = {
        (1, "q"): QuerySource((1, 4, torch.float32), lambda stack, record: stack.callback(detach)),
        (2, "q"): QuerySource((1, 4, torch.float32), Mock(side_effect=RuntimeError("subscribe"))),
    }
    model = SimpleNamespace(compression_query_sources=Mock(return_value=sources))
    capture = QueryCapture((1, 2), 1)
    with pytest.raises(RuntimeError, match="subscribe"), _bound(capture, model):
        pytest.fail("binding should fail before dispatch")
    detach.assert_called_once_with()
    _check(capture, _request(0), None)


def test_post_rope_capture_does_not_change_attention_output():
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
    request = _request(0, 3)
    pos = torch.arange(3, device="cuda")
    packed = torch.arange(36, device="cuda", dtype=torch.float32).view(3, 12)
    md = SimpleNamespace(request_ids=[0], prompt_lens=[3], num_contexts=1, is_cuda_graph=False)
    expected = layer(pos, packed, md)
    capture = QueryCapture((1,), 2)
    with _bound(capture, layer) as (_, engine, _):
        _dispatch(engine, context=[request])
        with model_extra_attrs({"attention_metadata": lambda: md}):
            assert torch.equal(layer(pos, packed, md), expected)
        _check(capture, request, packed[-2:, :6] + 10)
    assert "preprocess_qkv" not in vars(layer)


def test_mixed_batch_keeps_chunk_boundaries_and_request_order():
    capture = QueryCapture((1,), 3, QueryPhase.BOTH)
    a, b = _request(0, 5, count=3), _request(1, 2)
    q = torch.arange(96, device="cuda", dtype=torch.float32).view(8, 12)
    with _bound(capture) as (_, engine, _):
        _write(capture, _dispatch(engine, context=[b, a]), q[:5])
        _check(capture, a, None)
        a.context_current_position, a.context_chunk_size, a.is_first_context_chunk = 3, 2, False
        _write(capture, _dispatch(engine, context=[a], generation=[b]), q[5:])
        with capture.take([b, a]) as (group,):
            assert group.indices.tolist() == [[0, 1, 0, 3], [1, 0, 0, 3]]
            assert torch.equal(group.rows[1, "q"][0].flatten(1), q[4:7, :6])
            assert torch.equal(group.rows[1, "q"][1].flatten(1), q[[0, 1, 7], :6])


@pytest.mark.parametrize("phase", [QueryPhase.CONTEXT_CHUNK, QueryPhase.GENERATION])
def test_sampling_and_recompute_reset(phase):
    select = Mock(side_effect=lambda req, phase, step: step % 2 == 1)
    capture = QueryCapture((1,), 2, phase, should_capture=select)
    request = _request(0, 3, count=1)
    q = torch.arange(18, device="cuda", dtype=torch.float32).view(3, 6)
    chunked = phase == QueryPhase.CONTEXT_CHUNK
    with _bound(capture) as (_, engine, _):
        for i in range(3):
            request.is_first_context_chunk = i == 0
            request.context_current_position = i
            batch = (
                _dispatch(engine, context=[request])
                if chunked
                else _dispatch(engine, generation=[request])
            )
            _write(capture, batch, q[i : i + 1])
        _check(capture, request, q[2:] if chunked else q[[0, 2]])
        assert [call.args[-1] for call in select.call_args_list] == [1, 2, 3]
        if chunked:
            request.is_first_context_chunk, request.context_current_position = True, 0
            _dispatch(engine, context=[request])
            select.assert_called_with(request, phase, 1)


def test_reuse_skips_incomplete_prompt_or_caps_the_claim():
    request = _request(0, 321, start=300)
    q = torch.ones(21, 6, device="cuda")
    for required in (False, True):
        capture = QueryCapture((1,), 64, recompute_on_reuse=required)
        with _bound(capture) as (_, engine, cache):
            cache.tokens_per_block = 32
            assert cache.context_reuse_claim_limit(request) == (256 if required else None)
            if not required:
                _write(capture, _dispatch(engine, context=[request]), q)
                _check(capture, request, None)


def test_conversation_retry_keeps_the_query_recompute_boundary():
    from _torch.pyexecutor.kv_cache.test_kvcm2_integration import (
        _make_context_request,
        _run_context,
    )

    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import BlockReuseConfig, KvCacheConfig

    cache = KVCacheManagerV2(
        KvCacheConfig(
            enable_block_reuse=True,
            max_gpu_total_bytes=16 << 20,
            max_attention_window=[512, 256],
            block_reuse_config=BlockReuseConfig(policy="per_conversation", max_num_turns=5),
        ),
        CacheType.SELF,
        num_layers=2,
        num_kv_heads=1,
        head_dim=128,
        tokens_per_block=32,
        max_seq_len=512,
        max_batch_size=2,
        mapping=Mapping(),
        vocab_size=4096,
    )
    try:
        # The sliding-window layer enables per-conversation retention.
        assert cache.conversation_manager is not None
        first = _make_context_request(1, list(range(256)), "same")
        _run_context(cache, first)
        cache.free_resources(first)
        for uid, required, expected in ((2, False, 256), (3, True, 224)):
            request = _make_context_request(uid, list(range(288)), "same")
            capture = QueryCapture((1,), 64, recompute_on_reuse=required)
            with _bound(capture, cache=cache):
                for _ in range(2):
                    assert cache.prepare_context(request)
                    assert request.context_current_position == expected
                cache.free_resources(request)
    finally:
        cache.shutdown()


def test_context_only_skips_imported_rows_without_renumbering_local_requests(monkeypatch):
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    received, local = _request(0, 5, 4), _request(1)
    received.is_generation_only_request, received.is_first_context_chunk = True, False
    capture = QueryCapture((1,), 1)
    q = torch.arange(12, device="cuda", dtype=torch.float32).view(2, 6)
    with _bound(capture, disagg=True) as (_, engine, _):
        _write(capture, _dispatch(engine, context=[received, local]), q)
        _check(capture, received, None)
        with capture.take([received, local]) as (group,):
            assert group.indices.tolist() == [[1, 1, 0, 1]]
            assert torch.equal(group.rows[1, "q"][1, 0].flatten(), q[1])


@pytest.mark.parametrize("role", [None, "generation"])
@pytest.mark.parametrize("start", [0, 64])
def test_received_suffix_does_not_count_as_local_decode(role, start, monkeypatch):
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    capture = QueryCapture((1,), 3, QueryPhase.BOTH, recompute_on_reuse=True)
    req, other = _request(0, 128 + start, start), _request(1)
    req.is_generation_only_request, req.is_first_context_chunk = True, start == 0
    q = torch.arange(130 * 6, device="cuda", dtype=torch.float32).view(130, 6)
    with _bound(capture, disagg=True, role=role) as (_, engine, cache):
        assert cache.context_reuse_claim_limit(req) is None
        _write(capture, _dispatch(engine, context=[req], generation=[other]), q[:129])
        _check(capture, req, None)
        _check(capture, other, q[128:129])
        _write(capture, _dispatch(engine, generation=[req]), q[129:])
        _check(capture, req, q[129:])


def test_skipping_a_step_preserves_history_but_a_missing_write_requires_refill():
    choose = Mock(side_effect=lambda request, phase, step: step != 2)
    capture = QueryCapture((1,), 2, QueryPhase.GENERATION, should_capture=choose)
    req = _request(0)
    q = torch.arange(36, device="cuda", dtype=torch.float32).view(6, 6)
    with _bound(capture) as (policy, engine, _):
        retry = ScheduledRequests()
        retry.generation_requests = [req]
        policy.prepare_resources(retry)
        choose.assert_not_called()
        for i, expected in enumerate((q[:1], None, q[[0, 2]], None, None, q[4:])):
            batch = _dispatch(engine, generation=[req])
            if i != 3:
                _write(capture, batch, q[i : i + 1])
            _check(capture, req, expected)
        assert [call.args[-1] for call in choose.call_args_list] == list(range(1, 7))


def test_finish_before_forward_and_stale_slot_are_distinct():
    capture = QueryCapture((1,), 1)
    old, new = _request(0), _request(0)
    with _bound(capture) as (policy, engine, _):
        policy.on_request_finish = Mock(side_effect=lambda req: _check(capture, req, None))
        old.py_seq_slot = None
        policy.free_resources(old)
        policy.on_request_finish.assert_called_once_with(old)
        old.py_seq_slot = new.py_seq_slot
        _write(capture, _dispatch(engine, context=[new]), torch.ones(1, 6, device="cuda"))
        with pytest.raises(RuntimeError, match="does not belong"):
            _check(capture, old, None)
        old.py_request_resources_released = True
        with capture.take([old, new]) as (group,):
            assert group.indices.tolist() == [[1, 0, 0, 1]]


def test_speculative_overlap_commits_only_the_accepted_prefix():
    spec = SimpleNamespace(
        spec_dec_mode=SpeculativeDecodingMode.MTP, is_linear_tree=True, tokens_per_gen_step=4
    )
    capture = QueryCapture((1,), 3, QueryPhase.GENERATION)
    req = _request(0)
    q = torch.arange(48, device="cuda", dtype=torch.float32).view(8, 6)
    with _bound(capture, overlap=True, spec=spec) as (policy, engine, _):
        first = _dispatch(engine, generation=[req])
        _write(capture, first, q[:4], lengths=[4])
        second = _dispatch(engine, generation=[req])
        _write(capture, second, q[4:], lengths=[4])
        req.py_decoding_iter, req.max_beam_num_tokens = 2, 4
        policy.update_resources(first)
        _check(capture, req, q[:2])
        req.py_decoding_iter, req.max_beam_num_tokens = 3, 5
        policy.update_resources(second)
        _check(capture, req, q[[0, 1, 4]])


@pytest.mark.parametrize("promotes", [True, False])
def test_prompt_capture_only_subscribes_to_graphs_that_can_run_a_prompt(promotes):
    runner = Mock(enabled=True)
    cache = make_fake_v2()
    cache._stream = current_cuda_stream()
    cache.promotes_final_contexts = promotes
    with _bound(QueryCapture((1,), 1), cache=cache, graph=runner):
        assert runner.register_pre_replay_hook.call_count == int(promotes)
    assert runner.unregister_pre_replay_hook.call_count == int(promotes)


def test_graph_replay_follows_slot_order_and_unregisters():
    hooks = []
    runner = SimpleNamespace(
        enabled=True, register_pre_replay_hook=hooks.append, unregister_pre_replay_hook=hooks.remove
    )
    capture = QueryCapture((1,), 1, QueryPhase.BOTH)
    a, b = _request(3), _request(1)
    md = AttentionMetadata(max_num_requests=2, max_num_tokens=2)
    md.num_contexts, md.num_generations, md.is_cuda_graph = 0, 2, True
    q = torch.arange(12, device="cuda", dtype=torch.float32).view(2, 6)
    original = q.clone()
    with _bound(capture, graph=runner, capacity=4) as (_, engine, _):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), model_extra_attrs({"attention_metadata": lambda: md}):
            capture.record(1, q)
        for order, first in (([3, 1], a), ([], a), ([], a), ([1, 3], b)):
            _dispatch(engine, generation=[a, b] if order else [])
            md.request_ids = order
            # An empty replay must clear both previous writes, even when input bytes change.
            if order:
                q.copy_(original)
            else:
                q.fill_(-1)
            hooks[0](None, 2, {}, {"attn_metadata": md})
            graph.replay()
            _check(capture, first, original[:1])
            _check(capture, b if first is a else a, original[1:])

        # The graph and an eager projection can report the same promoted prompt row.
        prompt = _request(2)
        batch = _dispatch(engine, context=[prompt], generation=[a])
        md.request_ids = [a.py_request_id, prompt.py_request_id]
        hooks[0](None, 2, {}, {"attn_metadata": md})
        graph.replay()
        _write(capture, batch, torch.full_like(q, -1))
        _check(capture, prompt, original[1:])
    assert not hooks
