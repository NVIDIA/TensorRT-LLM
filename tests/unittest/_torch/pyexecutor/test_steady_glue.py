# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The steady glue: a steady decode step's staging launch also doing the graph's Engram pre-replay refresh
(for joining requests, with their history seeds) writes what the staging launch plus the replay's own hook
write, bit for bit."""

import types
from unittest.mock import MagicMock, Mock

import pytest
import torch
from _torch.helpers import create_mock_cuda_graph_runner

from tensorrt_llm._torch.modules.engram import EngramConfig, EngramHashProvider, EngramPreReplayHook
from tensorrt_llm._torch.modules.engram import engram as engram_module
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
from tensorrt_llm._torch.pyexecutor.steady_graph import SteadyGraphs, SteadyStage, cu
from tensorrt_llm._torch.pyexecutor.steady_spec_prepare import DynamicBatch, SteadyMtpPrepare
from tensorrt_llm._utils import is_blackwell_datacenter, prefer_pinned

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_blackwell_datacenter(),
    reason="The steady glue's one-launch Engram refresh runs on SM100 / SM103",
)

SLOTS, MAX_SEQ = 8, 4096


def _provider(monkeypatch, ngram, heads, layers):
    bound = torch.iinfo(torch.int64).max // 256
    mapping = types.SimpleNamespace(
        compressed_tokenizer=types.SimpleNamespace(lookup_table=torch.arange(256) // 2),
        pad_id=-7,
        layer_multipliers={
            layer: torch.tensor([bound - 2 * (layer + i) for i in range(ngram)]) for layer in layers
        },
        vocab_size_across_layers={
            layer: [
                [101 + 2 * (order * heads + head) for head in range(heads)]
                for order in range(ngram - 1)
            ]
            for layer in layers
        },
    )
    monkeypatch.setattr(engram_module, "NgramHashMapping", lambda **kwargs: mapping)
    config = EngramConfig(layer_ids=list(layers), max_ngram_size=ngram, n_head_per_ngram=heads)
    return EngramHashProvider(config)


class _Side:
    """One engine's steady decode path: graph runner with the Engram hook, provider, steady prepare."""

    def __init__(self, monkeypatch, engram, glue, b, t, slots, bases):
        n = b * t
        self.provider = _provider(monkeypatch, *engram)
        self.runner = create_mock_cuda_graph_runner(n, max_num_tokens=n)
        self.key = KeyType(batch_size=b, draft_len=t - 1)
        self.hook_calls = 0
        i32 = dict(dtype=torch.int32, device="cuda")
        self.buffers = types.SimpleNamespace(
            input_ids_cuda=torch.zeros((n,), **i32),
            draft_tokens_cuda=torch.zeros((n,), **i32),
            previous_batch_indices_cuda=torch.zeros((n,), **i32),
            previous_pos_indices_cuda=torch.zeros((n,), **i32),
            previous_pos_id_offsets_cuda=torch.zeros((n,), **i32),
            previous_kv_lens_offsets_cuda=torch.zeros((b,), **i32),
            position_ids_cuda=torch.zeros((n,), **i32),
            mrope_position_ids_cuda=None,
            gather_ids_cuda=torch.zeros((n,), **i32),
        )
        self.requests = [
            types.SimpleNamespace(
                py_request_id=100 + r,
                py_seq_slot=slot,
                py_batch_idx=slot,
                is_dummy=False,
                py_multimodal_data=None,
                py_needs_onehot_draft_probs=False,
                max_beam_num_tokens=base + 1,
                py_num_compressed_tokens=0,
            )
            for r, (slot, base) in enumerate(zip(slots, bases))
        ]
        self.attn = types.SimpleNamespace(
            is_cuda_graph=True,
            num_ctx_tokens=0,
            num_tokens=n,
            request_ids=[request.py_request_id for request in self.requests],
            seq_lens=torch.full((b,), t, dtype=torch.int32),
            seq_lens_kv=torch.full((b,), t, dtype=torch.int32),
            kv_cache_manager=types.SimpleNamespace(max_seq_len=MAX_SEQ),
        )

        def refresh(key, num_tokens, static_tensors, current_inputs):
            # DeepseekV41ForCausalLM's hook (_compute_engram_hashes with refresh=True).
            self.hook_calls += 1
            attn = current_inputs["attn_metadata"]
            self.hook_positions = static_tensors["position_ids"][..., :num_tokens][
                ..., : attn.num_tokens
            ]
            self.provider.refresh_captured_hashes(
                static_tensors["input_ids"][:num_tokens].view(-1)[: attn.num_tokens],
                position_ids=self.hook_positions,
                request_ids=attn.request_ids,
                seq_lens_host=attn.seq_lens,
                max_seq_len=attn.kv_cache_manager.max_seq_len,
                padded_num_tokens=num_tokens,
            )

        self.runner.register_pre_replay_hook(EngramPreReplayHook(self.provider, refresh))
        self.steady = SteadyMtpPrepare(
            max_batch_size=b,
            max_num_tokens=n,
            max_tokens_per_step=t,
            use_mrope=False,
            has_static_inputs=True,
            graph_runner=self.runner if glue else None,
            steady_decode_prepare=True,
        )
        assert (self.steady.glue_provider is not None) == glue

    def full_pass(self, ids, positions, seeds):
        """The recorded full pass: history seeds, the provider's own refresh, graph capture, record."""
        for request, seed in zip(self.requests, seeds):
            self.provider.queue_history_seed(request.py_request_id, *seed)
        n = ids.numel()
        hashes = self.provider.compute_hashes(
            ids,
            position_ids=positions,
            request_ids=self.attn.request_ids,
            seq_lens_host=self.attn.seq_lens,
            max_seq_len=MAX_SEQ,
            padded_num_tokens=n,
        )
        static = self.runner.shared_static_tensors
        inputs = dict(
            attn_metadata=self.attn,
            input_ids=static["input_ids"][:n],
            position_ids=static["position_ids"][:, :n],
        )
        layers = sorted(hashes)

        def model(inputs):
            outputs = [inputs["input_ids"].long()] + [hashes[layer].view(-1) for layer in layers]
            if hasattr(self.attn, "kv_lens_cuda"):
                outputs.extend(
                    [
                        inputs["position_ids"].view(-1) + self.buffers.previous_pos_id_offsets_cuda,
                        self.attn.kv_lens_cuda + self.buffers.previous_kv_lens_offsets_cuda,
                        self.buffers.draft_tokens_cuda,
                    ]
                )
            return torch.cat(outputs)

        self.runner.capture(self.key, model, inputs)
        self.steady.record_batch(
            requests=self.requests,
            prompt_lengths=[1] * len(self.requests),
            sequence_lengths=[n // len(self.requests)] * len(self.requests),
            tokens_per_step=n // len(self.requests),
            runtime_draft_len=n // len(self.requests) - 1,
            num_extra_kv_tokens=0,
            use_full_generation_page_table=False,
            attn_metadata=self.attn,
            spec_metadata=object(),
            static_tensors=static,
        )

    def admit(self, slots, bases, seeds, tokens):
        """New requests take the batch's rows at their first step, their history seeds queued as at a
        disaggregated generation request's arrival."""
        num_new = len(slots)
        for request in self.requests[:num_new]:
            self.provider.release_request_state(request.py_request_id)
        self.requests[:num_new] = [
            types.SimpleNamespace(
                py_request_id=self.requests[r].py_request_id + 100,
                py_seq_slot=slot,
                py_batch_idx=None,
                is_dummy=False,
                py_multimodal_data=None,
                py_needs_onehot_draft_probs=False,
                max_beam_num_tokens=base + 1,
                py_num_compressed_tokens=0,
                py_prompt_len=base,
                py_draft_tokens=list(ids[1:]),
                get_last_tokens=lambda beam, last=ids[0]: last,
            )
            for r, (slot, base, ids) in enumerate(zip(slots, bases, tokens))
        ]
        for request, seed in zip(self.requests, seeds):
            self.provider.queue_history_seed(request.py_request_id, *seed)
        if num_new == len(self.requests):
            self.steady.admit(self.requests)
        else:
            self.steady.update_dynamic(self.requests, DynamicBatch(len(self.requests), num_new))
        self.attn.request_ids = [request.py_request_id for request in self.requests]

    def step(
        self,
        device_tensors: types.SimpleNamespace,
        from_host: bool = False,
        dynamic: DynamicBatch | None = None,
    ) -> tuple[bool | SteadyStage, torch.Tensor]:
        n = self.attn.num_tokens
        _, _, staged, _, glue = self.steady.stage(
            self.requests,
            device_tensors,
            self.buffers,
            self.attn,
            from_host=from_host,
            dynamic=dynamic,
        )
        for request in self.requests:
            request.py_batch_idx = request.py_seq_slot
        inputs = dict(
            attn_metadata=self.attn,
            input_ids=self.buffers.input_ids_cuda[:n],
            position_ids=self.buffers.position_ids_cuda[:n].view(1, n),
        )
        output = self.runner.replay(
            self.key,
            inputs,
            position_id_offsets=self.buffers.previous_pos_id_offsets_cuda,
            static_inputs_staged=staged,
            pre_replay_staged=glue,
        )
        return glue, output.clone()


def test_steady_glue_matches_the_staging_launch_and_replay_hook(monkeypatch):
    engram, b, t = (3, 8, (1, 15)), 2, 6
    n = b * t
    gen = torch.Generator().manual_seed(11)
    slots, bases = [5, 2], [1000, 2500]
    candidate = _Side(monkeypatch, engram, True, b, t, slots, bases)
    reference = _Side(monkeypatch, engram, False, b, t, slots, bases)
    ids = torch.randint(-5, 300, (n,), generator=gen, dtype=torch.int32).cuda()
    positions = torch.tensor(
        [base + j for base in bases for j in range(t)], dtype=torch.int32
    ).cuda()
    seeds = [(base - 2, [7 + base % 5, 300]) for base in bases]
    for side in (candidate, reference):
        side.full_pass(ids.clone(), positions.clone(), seeds)
    for step in range(9):
        device_tensors = types.SimpleNamespace(
            new_tokens=torch.randint(
                -5, 300, (t, SLOTS, 1), generator=gen, dtype=torch.int32
            ).cuda(),
            new_tokens_lens=torch.randint(
                1, t + 1, (SLOTS,), generator=gen, dtype=torch.int32
            ).cuda(),
            next_draft_tokens=torch.randint(
                0, 300, (SLOTS, t), generator=gen, dtype=torch.int32
            ).cuda(),
        )
        if step == 4:
            # A pending history seed in the batch: the step takes the replay's hook.
            for side in (candidate, reference):
                side.provider.queue_history_seed(100, 2400 + step, [17, 23])
        if step == 6:
            # New requests join on recycled history rows, seeded: the launch writes the seeds too.
            tokens = torch.randint(-5, 300, (b, t), generator=gen, dtype=torch.int32).tolist()
            for side in (candidate, reference):
                side.admit([3, 6], [3000, 700], [(2998, [11, 302]), (698, [4, 9])], tokens)
            first, second = (request.py_request_id for request in candidate.requests)
            first_seed = candidate.provider._pending_history_seeds[first]
            candidate.provider.queue_history_seed(second, MAX_SEQ - 1, [4, 9])
            with pytest.raises(ValueError, match="exceeds the configured sequence length"):
                candidate.step(device_tensors, from_host=True)
            assert candidate.provider._pending_history_seeds[first] == first_seed
            candidate.provider.queue_history_seed(second, 698, [4, 9])
        results = [
            side.step(device_tensors, from_host=step == 6) for side in (candidate, reference)
        ]
        torch.cuda.synchronize()
        assert results[0][0] == (step < 4 or step >= 6) and not results[1][0], step
        assert torch.equal(results[0][1], results[1][1]), step
        assert torch.equal(candidate.provider._history, reference.provider._history), step
        if step == 6:
            assert not candidate.provider._pending_history_seeds
        assert torch.equal(
            candidate.runner._pre_replay_position_ids, reference.runner._pre_replay_position_ids
        ), step
        for name, value in vars(candidate.buffers).items():
            if value is not None:
                assert torch.equal(value, getattr(reference.buffers, name)), (step, name)
        for side in (candidate, reference):
            for request in side.requests:
                request.max_beam_num_tokens += 3
    assert candidate.hook_calls == 2 and reference.hook_calls == 9

    # One host row joins ahead of a verifier. The replay hook must refresh both rows.
    outputs = []
    accepted = 3
    device_tensors.new_tokens_lens.fill_(accepted)
    for side in (candidate, reference):
        side.admit([5], [100], [(98, [11, 13])], [[17, 18, 19, 20, 21, 22]])
        before = side.hook_calls
        glue, output = side.step(device_tensors, dynamic=DynamicBatch(num_real=2, num_new=1))
        assert not glue
        assert side.hook_calls == before + 1
        assert not side.provider._pending_history_seeds
        # The host row starts at its last token. Only the verifier advances.
        verifier_base = side.requests[1].max_beam_num_tokens - 1
        expected = [base + j for base in (100, verifier_base + accepted) for j in range(t)]
        assert side.hook_positions.flatten().tolist() == expected
        outputs.append(output)
    assert torch.equal(outputs[0], outputs[1])
    assert torch.equal(candidate.provider._history, reference.provider._history)


@pytest.mark.skipif(
    not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"), reason="requires raw CUDA graphs"
)
def test_steady_stage_child_graph(monkeypatch):
    """Replay rotating events and slab slots. Failed instantiation must run each child once."""
    cache = SteadyGraphs()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    counter = torch.zeros(1, device="cuda", dtype=torch.int32)
    source = torch.zeros_like(counter)
    with torch.cuda.graph(graph):
        counter.add_(source)
    graph.instantiate()
    stream = torch.cuda.Stream()
    # Check the recorded edge directly. Host scheduling can hide a missing edge
    # if the test only queries the event after launch.
    staging_nodes = []
    add_child = cu.cuGraphAddChildGraphNode

    def capture_child(parent, deps, count, child):
        result = add_child(parent, deps, count, child)
        if count == 0:
            staging_nodes.append(result[1])
        return result

    monkeypatch.setattr(cu, "cuGraphAddChildGraphNode", capture_child)
    record = Mock(wraps=cu.cuGraphAddEventRecordNode)
    monkeypatch.setattr(cu, "cuGraphAddEventRecordNode", record)
    slots = [torch.cuda.Event() for _ in range(3)]
    for i in range(30):
        with torch.cuda.stream(stream):
            source.fill_(i)
            ready = stream.record_event()
        torch.cuda.current_stream().wait_event(ready)
        stage = SteadyStage((i // 6,), lambda: source.add_(1), slots[i % 3])
        cache.replay(graph, stage)
        assert counter.item() == (i + 1) * (i + 2) // 2
        assert slots[i % 3].query()
    assert len(cache._cache) == record.call_count == 15
    for i, call in enumerate(record.call_args_list):
        _, deps, count, event = call.args
        assert count == 1 and deps == [staging_nodes[i]]
        assert int(event) == slots[i % 3].cuda_event
    for i in range(15):
        cache.replay(graph, stage._replace(signature=(i + 6,)))
    assert len(cache._cache) == 24
    oldest, second, *_ = cache._cache
    cache.replay(graph, stage._replace(slab_ready=oldest[1], signature=oldest[2]))
    cache.replay(graph, stage._replace(signature=(99,)))
    assert oldest in cache._cache and second not in cache._cache
    torch.cuda.synchronize()

    def fail(*args):
        raise RuntimeError("injected failure")

    stage = stage._replace(signature=(100,))
    for operation in ("cuGraphExecDestroy", "cuGraphDestroy"):
        with monkeypatch.context() as patch:
            patch.setattr(cu, operation, fail)
            with pytest.raises(RuntimeError, match="injected failure"):
                cache.replay(graph, stage)
        assert len(cache._cache) == 24
    assert cache._parent is not None
    cache.replay(graph, stage)
    assert cache._parent is None and len(cache._cache) == 24
    torch.cuda.synchronize()

    cache.clear(graph)
    assert not cache._cache
    counter.zero_()
    source.zero_()

    monkeypatch.setattr(cu, "cuGraphInstantiate", fail)
    cache.replay(graph, stage)
    assert counter.item() == 1 and not cache._cache


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 3)
    or not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"),
    reason="SM103 child graphs",
)
@pytest.mark.parametrize(
    "t, mode", [(4, "fused"), (6, "fused"), (6, "pageable"), (6, "hostfunc"), (6, "failure")]
)
def test_steady_graph_reuses_slots_after_row_map_change(monkeypatch, t, mode):
    from tensorrt_llm._torch.pyexecutor import cuda_graph_runner, steady_spec_prepare
    from tensorrt_llm._torch.speculative.spec_sampler_base import StepOutputRows

    pinned = mode != "pageable"
    if pinned and not prefer_pinned():
        pytest.skip("Graph staging needs zero-copy slabs")
    if not pinned:
        monkeypatch.setattr(steady_spec_prepare, "prefer_pinned", lambda: False)
    b = 2
    slots = (0, 1)
    ids = torch.arange(b * t, device="cuda", dtype=torch.int32)
    rows = StepOutputRows(
        next_new_tokens=ids.view(b, t),
        next_draft_tokens=ids.view(b, t)[:, 1:],
        new_tokens_lens=torch.ones(b, device="cuda", dtype=torch.int32),
        slots=slots,
    )
    inputs = types.SimpleNamespace(rows=rows, stores_ready=None)
    sides = [_Side(monkeypatch, (4, 8, (1, 15)), True, b, t, slots, [128, 256]) for _ in range(2)]
    candidate, reference = sides
    for side in sides:
        side.attn._csa2_defer_decode_outputs = True
        side.attn.kv_lens_cuda = torch.zeros(b, device="cuda", dtype=torch.int32)
        with monkeypatch.context() as patch:
            if mode == "hostfunc" and side is candidate:
                handles = MagicMock()
                handles.__len__.side_effect = [0, 1]
                patch.setattr(cuda_graph_runner, "HOSTFUNC_USER_DATA_HANDLES", handles)
            side.full_pass(ids, ids + 128, [(126, [7, 8]), (254, [11, 12])])
        side.steady.record.attn_steady = True
    reference.runner.steady_graphs.captures.clear()
    if mode == "hostfunc":
        assert candidate.key in candidate.runner._hostfunc_graph_keys
        monkeypatch.setattr(cuda_graph_runner, "record_hostfunc_graph_replay", Mock())
    instantiate = Mock(side_effect=RuntimeError("injected failure"))
    if mode == "failure":
        monkeypatch.setattr(cu, "cuGraphInstantiate", instantiate)
    for _ in range(3):
        for accepted in (1, t, 2):
            ids.add_(1)
            rows.new_tokens_lens.fill_(accepted)
            actual = candidate.step(inputs)[1]
            expected = reference.step(inputs)[1]
            assert torch.equal(actual, expected)
            assert torch.equal(candidate.provider._history, reference.provider._history)
        assert len(candidate.runner.steady_graphs._cache) == (3 if mode == "fused" else 0)
        for side in sides:
            provider = side.provider
            first, second = side.attn.request_ids
            mapping = provider._history_row_of
            mapping[first], mapping[second] = mapping[second], mapping[first]
            provider._decode_history_rows([mapping[first], mapping[second]], (t, t), ids.device)

    if mode == "failure":
        instantiate.assert_called_once()
    if mode != "fused":
        assert not candidate.runner.steady_graphs.captures
        return

    # Simulate a failed step between input preparation and replay. Recovery may
    # overwrite the previous outputs as soon as stage() returns.
    side_stream = torch.cuda.Stream()
    snapshot = torch.empty_like(ids)
    expected_ids = ids.clone()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        snapshot.copy_(ids)
        inputs.stores_ready = side_stream.record_event()
    stream = Mock(wraps=torch.cuda.current_stream())
    monkeypatch.setattr(steady_spec_prepare, "current_cuda_stream", lambda: stream)
    *_, stage = candidate.steady.stage(
        candidate.requests, inputs, candidate.buffers, candidate.attn
    )
    stream.wait_event.assert_called_once_with(inputs.stores_ready)
    assert isinstance(stage, SteadyStage)
    ids.zero_()
    side_stream.synchronize()
    assert torch.equal(snapshot, expected_ids)
    candidate.runner.steady_graphs.clear()
