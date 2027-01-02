# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The steady glue: a steady decode step's staging launch also doing the graph's Engram pre-replay refresh
(for joining requests, with their history seeds) writes what the staging launch plus the replay's own hook
write, bit for bit."""

import functools
import gc
import types
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest
import torch
from _torch.helpers import create_mock_cuda_graph_runner
from _torch.pyexecutor.engine.runners.decoder.utils import decoder_config, decoder_graphs

from tensorrt_llm._torch.modules.engram import EngramConfig, EngramHashProvider, EngramPreReplayHook
from tensorrt_llm._torch.modules.engram import engram as engram_module
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
from tensorrt_llm._torch.pyexecutor.steady_graph import SteadyGraphs, SteadyStage, cu
from tensorrt_llm._torch.pyexecutor.steady_spec_prepare import DynamicBatch, SteadyMtpPrepare
from tensorrt_llm._utils import is_sm_100f, prefer_pinned

blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(),
    reason="The steady glue's one-launch Engram refresh runs on the SM100 family",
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

    def __init__(
        self, monkeypatch, engram, glue, b, t, slots, bases, *, graph_widths=(), stage_rng=False
    ):
        n = b * t
        self.provider = _provider(monkeypatch, *engram)
        self.runner = create_mock_cuda_graph_runner(n, max_num_tokens=n)
        self.runner.steady_program = True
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
        max_width = max((t, *graph_widths))
        self.rng_buffers = (
            tuple(
                torch.full((size,), -1, dtype=torch.int64, device="cuda") for size in (b, b, n, n)
            )
            if stage_rng
            else None
        )
        self.steady = SteadyMtpPrepare(
            max_batch_size=b,
            max_num_tokens=b * max_width,
            max_tokens_per_step=max_width,
            graph_tokens_per_step=graph_widths,
            stage_rng=stage_rng,
            use_mrope=False,
            has_static_inputs=True,
            graph_runner=self.runner if glue else None,
            steady_decode_prepare=True,
            slab_args=True,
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

        self.runner.capture(self.key, model, inputs, allow_steady=True)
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
        rng_state: tuple[list[int], list[int]] | None = None,
    ) -> tuple[bool | SteadyStage, torch.Tensor]:
        n = self.attn.num_tokens
        _, _, staged, _, glue = self.steady.stage(
            self.requests,
            device_tensors,
            self.buffers,
            self.attn,
            from_host=from_host,
            dynamic=dynamic,
            rng_state=rng_state,
            rng_buffers=self.rng_buffers,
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


@blackwell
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


@pytest.mark.cpu_only
def test_steady_capture_program(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.models.modeling_deepseekv41 import (
        DeepseekV41DecoderLayer,
        DeepseekV41ForCausalLM,
    )
    from tensorrt_llm._torch.models.modeling_dspark_v41 import DSv41DSparkForCausalLM
    from tensorrt_llm._torch.nccl_window_tensor_scope import install_eager_nccl_window_tensor_scopes
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import _allow_steady_capture
    from tensorrt_llm._torch.pyexecutor.forward_hot_reload import ADAPTER_ENV
    from tensorrt_llm._torch.speculative.dspark_v41 import DSv41DSparkWorker

    def empty(cls: type) -> Any:
        obj = object.__new__(cls)
        if isinstance(obj, torch.nn.Module):
            torch.nn.Module.__init__(obj)
        return obj

    monkeypatch.delenv(ADAPTER_ENV, raising=False)
    metadata = empty(CSA2TrtllmMetadata)
    model = empty(DeepseekV41ForCausalLM)
    model.spec_worker = empty(DSv41DSparkWorker)
    model.draft_model = empty(DSv41DSparkForCausalLM)
    assert _allow_steady_capture(model, metadata)
    assert not _allow_steady_capture(model, Mock())
    with model.register_forward_hook(Mock()):
        assert not _allow_steady_capture(model, metadata)
    with monkeypatch.context() as patch:
        patch.setenv(ADAPTER_ENV, "default")
        assert not _allow_steady_capture(model, metadata)
    with monkeypatch.context() as patch:
        patch.setattr(model, "forward", torch.rand_like)
        assert not _allow_steady_capture(model, metadata)
    # Restoring the bound class method must not disable capture.
    assert _allow_steady_capture(model, metadata)
    model.layer = empty(DeepseekV41DecoderLayer)
    handles = install_eager_nccl_window_tensor_scopes(model)
    assert handles and "forward" in vars(model.layer)
    assert _allow_steady_capture(model, metadata)
    with model.layer.register_forward_pre_hook(Mock()):
        assert not _allow_steady_capture(model, metadata)
    with monkeypatch.context() as patch:
        patch.setattr(model, "draft_model", torch.nn.Identity())
        assert not _allow_steady_capture(model, metadata)
    assert _allow_steady_capture(model, metadata)
    for handle in handles:
        handle.remove()
    model.layer.forward = functools.wraps(model.layer.forward)(lambda x: torch.rand_like(x))
    assert not _allow_steady_capture(model, metadata)
    assert install_eager_nccl_window_tensor_scopes(model)
    assert not _allow_steady_capture(model, metadata)


@pytest.mark.cpu_only
@pytest.mark.parametrize("source", ["rows", "stores", "host"])
def test_failed_stage_fences_sampler(monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    from tensorrt_llm._torch.pyexecutor import steady_spec_prepare

    stager = SteadyMtpPrepare.__new__(SteadyMtpPrepare)
    stager.steady_decode_prepare = True
    stager.record = Mock(tokens_per_step=4)
    stream = Mock()
    monkeypatch.setattr(steady_spec_prepare, "current_cuda_stream", lambda: stream)
    monkeypatch.setattr(
        stager, "_previous_rows", Mock(return_value=Mock() if source == "rows" else None)
    )

    def abort(*args: Any) -> None:
        assert stream.wait_event.call_count == int(source == "stores")
        raise RuntimeError("stage aborted")

    monkeypatch.setattr(stager, "_stage_inputs", abort)
    inputs = Mock()
    with pytest.raises(RuntimeError, match="stage aborted"):
        stager.stage([], inputs, Mock(), Mock(), from_host=source == "host")
    stream.wait_event.assert_called_once_with(inputs.stores_ready)


@pytest.mark.cpu_only
def test_steady_row_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    stager = SteadyMtpPrepare.__new__(SteadyMtpPrepare)
    stager.block = 8
    stager._row_sources = [None]
    stager._graph_rows = [None]
    original, changed = torch.arange(4), torch.arange(4) + 1
    slot = stager._bind_graph_rows(0, original)
    assert slot is not None
    with monkeypatch.context() as patch:
        patch.setattr(device_copy, "merges_now", lambda site: True)
        patch.setattr(device_copy, "copy", Mock(side_effect=AssertionError("unexpected pack")))
        assert stager._bind_graph_rows(0, changed) is None
    # Discarding that pack cannot leave the changed source marked as current.
    assert stager._bind_graph_rows(0, changed) is slot
    assert torch.equal(slot[:4], changed)
    monkeypatch.setattr(device_copy, "CHECK_MODE", True)
    slot[0] = -1
    with pytest.raises(RuntimeError, match="unchanged=True"):
        stager._bind_graph_rows(0, changed)
    with monkeypatch.context() as patch:
        patch.setattr(device_copy, "copy", Mock(side_effect=RuntimeError("copy failed")))
        with pytest.raises(RuntimeError, match="copy failed"):
            stager._bind_graph_rows(0, original)
    assert stager._row_sources[0] is None
    assert stager._bind_graph_rows(0, changed) is slot
    assert torch.equal(slot[:4], changed)


@pytest.mark.cpu_only
@pytest.mark.parametrize("recapture", [False, True])
def test_deferred_stage_before_eager_or_capture(
    recapture: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm._torch.pyexecutor import steady_graph

    monkeypatch.setattr(steady_graph, "current_cuda_stream", Mock())
    runner = Mock(is_warmup_only=True)
    runner.needs_capture.return_value = True
    runner.capture.side_effect = lambda key, forward, inputs, **kwargs: forward(inputs)
    decoder = decoder_graphs(decoder_config(), cuda_graph_runner=runner)
    ids = torch.zeros(1, dtype=torch.int32)
    launch = Mock(side_effect=lambda: ids.add_(1))
    result = decoder._run(
        KeyType(batch_size=1, draft_len=3) if recapture else None,
        {"input_ids": ids},
        lambda inputs: inputs["input_ids"].clone(),
        Mock(),
        attn_metadata=Mock(),
        draft_kv_cache_manager=None,
        moe_load_balancer=None,
        enable_spec_decode=True,
        gather_context_logits=False,
        position_id_offsets=None,
        pre_replay_staged=SteadyStage((), launch, Mock(), (1, 1)),
    )
    assert result.item() == 1
    launch.assert_called_once()
    assert runner.capture.call_count == int(recapture)


class _AcceleratorError(RuntimeError):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.error_code = code


@pytest.fixture
def steady_capture(monkeypatch: pytest.MonkeyPatch):
    from tensorrt_llm._torch.pyexecutor import steady_graph

    cache = SteadyGraphs()
    graph, capture, launch = Mock(), Mock(), Mock()
    cache.captures[1] = graph
    stage = SteadyStage((), launch, Mock(), (1, 1))
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "stream", MagicMock())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Mock(return_value=capture))
    monkeypatch.setattr(steady_graph, "current_cuda_stream", Mock())

    return cache, graph, capture, stage


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "footer",
    [
        "",
        "Device-side assertion tracking was not enabled by user.",
        "Device-side assertions disabled because not all devices support managed memory.",
        "Device-side assertions were explicitly omitted for this error check.",
        "Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.",
        "Looking for device-side assertion failure information...",
    ],
)
def test_steady_capture_invalidated(steady_capture, footer: str) -> None:
    cache, graph, capture, stage = steady_capture
    stage.launch.side_effect = [RuntimeError("unsupported capture"), None]
    capture.capture_end.side_effect = _AcceleratorError(
        901, f"cudaErrorStreamCaptureInvalidated\n{footer}"
    )

    cache.replay(graph, stage)

    capture.capture_end.assert_called_once()
    assert stage.launch.call_count == 2  # One capture attempt and one eager launch.
    stage.slab_ready.record.assert_called_once()
    graph.replay.assert_called_once()
    assert not cache.captures


@pytest.mark.cpu_only
@pytest.mark.parametrize("explicit_cause", [False, True])
def test_steady_capture_fatal_status(steady_capture, explicit_cause: bool) -> None:
    from tensorrt_llm._torch.pyexecutor.error_classification import ErrorBudget

    cache, graph, capture, stage = steady_capture
    first = _AcceleratorError(716, "misaligned address")
    if explicit_cause:
        wrapped = RuntimeError("staging failed")
        wrapped.__cause__ = first
        stage.launch.side_effect = wrapped
    else:
        stage.launch.side_effect = first
    capture.capture_end.side_effect = RuntimeError("cudaErrorStreamCaptureInvalidated")
    with pytest.raises(RuntimeError, match="716") as error:
        cache.replay(graph, stage)
    assert error.value.__cause__ is first
    assert ErrorBudget().consume(str(error.value))
    capture.capture_end.assert_called_once()
    stage.launch.assert_called_once()
    stage.slab_ready.record.assert_not_called()
    graph.replay.assert_not_called()
    assert cache.captures[1] is graph


@pytest.mark.cpu_only
def test_steady_capture_errors(steady_capture) -> None:
    from tensorrt_llm._torch.pyexecutor.error_classification import ErrorBudget

    cache, graph, capture, stage = steady_capture
    launch = stage.launch
    fatal = RuntimeError("cudaErrorLaunchFailure")
    capture.capture_begin.side_effect = fatal
    with pytest.raises(RuntimeError) as error:
        cache.replay(graph, stage)
    assert error.value is fatal and ErrorBudget().consume(str(error.value))
    capture.capture_end.assert_not_called()
    launch.assert_not_called()
    graph.replay.assert_not_called()
    assert cache.captures[1] is graph

    # End an active capture even if staging fails. Do not lose the first error.
    capture.capture_begin.side_effect = None
    for primary, secondary in (
        ("an illegal memory access was encountered", "capture invalidated"),
        (
            "Looking for device-side assertion failure information...\n"
            "1 CUDA device-side assertion failures were found on GPU #0",
            "capture invalidated",
        ),
        ("an illegal memory access was encountered", "cudaErrorLaunchFailure"),
        (
            "device-side assert triggered\nDevice-side assertion tracking was not enabled by user.",
            "cudaErrorStreamCaptureInvalidated",
        ),
    ):
        launch.reset_mock()
        capture.capture_end.reset_mock()
        first = RuntimeError(primary)
        launch.side_effect = first
        capture.capture_end.side_effect = RuntimeError(secondary)
        with pytest.raises(RuntimeError) as error:
            cache.replay(graph, stage)
        assert error.value is first
        capture.capture_end.assert_called_once()
        launch.assert_called_once()
        graph.replay.assert_not_called()
        assert cache.captures[1] is graph

    # Unsupported capture still runs the eager path exactly once.
    capture.capture_begin.side_effect = RuntimeError("unsupported capture")
    launch.reset_mock(side_effect=True)
    cache.replay(graph, stage)
    launch.assert_called_once()
    graph.replay.assert_called_once()
    assert not cache.captures


@pytest.mark.cpu_only
def test_steady_driver_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.pyexecutor import steady_graph
    from tensorrt_llm._torch.pyexecutor.error_classification import ErrorBudget, classify_error

    cache = SteadyGraphs()
    graph = Mock()
    stage = SteadyStage((), Mock(), Mock(), (1, 1))
    executable = Mock()
    monkeypatch.setattr(cache, "_compose", Mock(return_value=executable))
    monkeypatch.setattr(steady_graph, "current_cuda_stream", lambda: Mock(cuda_stream=0))
    launch = Mock(return_value=(cu.CUresult.CUDA_SUCCESS,))
    monkeypatch.setattr(cu, "cuGraphLaunch", launch)
    cache.replay(graph, stage)
    for status in (*steady_graph._FATAL_STATUSES, cu.CUresult.CUDA_ERROR_OUT_OF_MEMORY):
        launch.reset_mock()
        launch.return_value = (status,)
        with pytest.raises(RuntimeError, match="cuGraphLaunch") as error:
            cache.replay(graph, stage)
        launch.assert_called_once()
        fatal = status != cu.CUresult.CUDA_ERROR_OUT_OF_MEMORY
        assert ErrorBudget().consume(str(error.value)) is fatal
        if not fatal:
            assert classify_error(str(error.value)) == "severe"
    # A previous asynchronous fault can also surface before the first launch.
    destroy = Mock(return_value=(cu.CUresult.CUDA_ERROR_ILLEGAL_ADDRESS,))
    monkeypatch.setattr(cu, "cuGraphExecDestroy", destroy)
    with pytest.raises(RuntimeError, match="CUDA_ERROR_ILLEGAL_ADDRESS") as error:
        cache.replay(graph, stage._replace(history_binding=(2, 1)))
    assert ErrorBudget().consume(str(error.value))
    destroy.assert_called_once_with(executable)
    stage.launch.assert_not_called()
    graph.replay.assert_not_called()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"),
    reason="requires raw CUDA graphs",
)
def test_steady_stage_child_graph(monkeypatch: pytest.MonkeyPatch) -> None:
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

    def capture_child(parent: Any, deps: Any, count: int, child: Any) -> Any:
        result = add_child(parent, deps, count, child)
        if count == 0:
            staging_nodes.append(result[1])
        return result

    monkeypatch.setattr(cu, "cuGraphAddChildGraphNode", capture_child)
    record = Mock(wraps=cu.cuGraphAddEventRecordNode)
    monkeypatch.setattr(cu, "cuGraphAddEventRecordNode", record)
    slots = [torch.cuda.Event() for _ in range(3)]
    monkeypatch.setattr(cache, "_CAPACITY", 3)
    for i in range(12):
        with torch.cuda.stream(stream):
            source.fill_(i)
            ready = stream.record_event()
        torch.cuda.current_stream().wait_event(ready)
        stage = SteadyStage((i // 6,), lambda: source.add_(1), slots[i % 3], (1, 1))
        cache.replay(graph, stage)
        assert counter.item() == (i + 1) * (i + 2) // 2
        assert slots[i % 3].query()
    assert len(cache._cache) == record.call_count == 3
    for i, call in enumerate(record.call_args_list):
        _, deps, count, event = call.args
        assert count == 1 and deps == [staging_nodes[i]]
        assert int(event) == slots[i % 3].cuda_event

    def fail(*args: Any) -> None:
        raise RuntimeError("injected failure")

    stage = stage._replace(signature=(0,))
    # A launch error can surface after submission. Never retry either child.
    with monkeypatch.context() as patch:
        eager, replay = Mock(), Mock()
        patch.setattr(SteadyStage, "eager", eager)
        patch.setattr(torch.cuda.CUDAGraph, "replay", replay)
        patch.setattr(cu, "cuGraphLaunch", fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            cache.replay(graph, stage)
        eager.assert_not_called()
        replay.assert_not_called()

    # The second signature fell back on the full cache without evicting the first.
    with monkeypatch.context() as patch:
        patch.setattr(cu, "cuGraphExecDestroy", fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            cache.clear(graph)
    assert len(cache._cache) == 3
    # Growth must retire even inactive bindings without losing the decode capture.
    cache.captures[1] = graph
    stage = stage._replace(history_binding=(2, 1))
    counter.zero_()
    source.zero_()
    with monkeypatch.context() as patch:
        patch.setattr(cu, "cuGraphExecDestroy", fail)
        cache.replay(graph, stage)
        assert counter.item() == 1 and len(cache._cache) == 3
    with monkeypatch.context() as patch:
        destroy = Mock(wraps=cu.cuGraphExecDestroy)
        patch.setattr(cu, "cuGraphExecDestroy", destroy)
        cache.replay(graph, stage)
        cache.replay(graph, stage)
        assert counter.item() == 6 and destroy.call_count == 3
        assert record.call_count == 4 and len(cache._cache) == 1
        assert cache.captures[1] is graph
    cache.clear(graph)
    cache.replay(graph, stage)
    assert len(cache._cache) == 1

    other = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(other):
        counter.add_(source)
    other.instantiate()
    counter.zero_()
    source.zero_()
    with monkeypatch.context() as patch:
        patch.setattr(cu, "cuGraphDestroy", fail)
        cache.replay(other, stage)
        assert cache._parent is not None and counter.item() == 1
        cache.replay(graph, stage)
        assert counter.item() == 3
        cache.clear(graph)
        assert cache._parent is not None and len(cache._cache) == 1
    cache.replay(other, stage._replace(signature=(101,)))
    assert cache._parent is None and len(cache._cache) == 2
    cache.clear()

    def fail_during_capture() -> None:
        # A partially recorded launch must never run in addition to the fallback.
        source.add_(1)
        if torch.cuda.is_current_stream_capturing():
            assert not gc.isenabled()
            raise RuntimeError("injected failure")

    counter.zero_()
    source.zero_()
    enabled = gc.isenabled()
    cache.replay(graph, stage._replace(launch=fail_during_capture))
    assert counter.item() == 1 and gc.isenabled() == enabled
    with torch.cuda.stream(cache._stream):
        assert not torch.cuda.is_current_stream_capturing()
    counter.zero_()
    source.zero_()
    cache.captures[1] = graph
    with monkeypatch.context() as patch:
        patch.setattr(cu, "cuGraphInstantiate", fail)
        patch.setattr(cu, "cuGraphDestroy", fail)
        cache.replay(graph, stage)
    assert counter.item() == 1 and not cache._cache and not cache.captures
    assert cache._parent is not None
    cache.clear()
    assert cache._parent is None


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 3)
    or not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"),
    reason="SM103 child graphs",
)
@pytest.mark.parametrize(
    "t, mode", [(4, "fused"), (6, "fused"), (6, "pageable"), (6, "hostfunc"), (6, "failure")]
)
def test_steady_graph_reuses_slots_after_row_map_change(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, t: int, mode: str
) -> None:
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
    scheduled = t == 4
    sides = []
    for _ in range(2):
        with monkeypatch.context() as patch:
            warm = Mock(wraps=steady_spec_prepare.stage_steady_inputs)
            patch.setattr(steady_spec_prepare, "stage_steady_inputs", warm)
            side = _Side(
                monkeypatch,
                (4, 8, (1, 15)),
                True,
                b,
                t,
                slots,
                [128, 256],
                graph_widths=(4, 6) if scheduled else (),
                stage_rng=scheduled,
            )
            request.addfinalizer(side.runner.clear)
            sides.append(side)
        if scheduled:
            assert {
                (call.args[2], "rng_slab" in call.kwargs)
                for call in warm.call_args_list
                if call.kwargs.get("engram") is not None and call.kwargs["rows"] is not None
            } == {(4, False), (4, True), (6, False), (6, True)}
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
    instantiate = Mock(wraps=cu.cuGraphInstantiate)
    if mode == "failure":
        instantiate.side_effect = RuntimeError("injected failure")
    monkeypatch.setattr(cu, "cuGraphInstantiate", instantiate)
    for cycle in range(3 if mode == "fused" else 1):
        # Queue two full turns of the slab ring before checking any device results.
        snapshots = []
        for i, accepted in enumerate((1, t, 2) * 2):
            ids.add_(1)
            rows.new_tokens_lens.fill_(accepted)
            step = cycle * 6 + i
            rng = ([100 + step, 200 + step], [300 + step, 400 + step]) if scheduled else None
            for side in sides:
                for req in side.requests:
                    req.max_beam_num_tokens += accepted
                output = side.step(inputs, rng_state=rng)[1]
                snapshots.append(
                    (
                        output,
                        side.provider._history.clone(),
                        *(x.clone() for x in side.rng_buffers or ()),
                    )
                )
        for actual, expected in zip(snapshots[::2], snapshots[1::2], strict=True):
            for a, e in zip(actual, expected, strict=True):
                assert torch.equal(a, e)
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

    assert instantiate.call_count == 3
    rows.next_new_tokens = ids.clone().view(b, t)
    assert torch.equal(candidate.step(inputs)[1], reference.step(inputs)[1])
    assert instantiate.call_count == 4
    # Force a real history reallocation, then exercise two full turns at capacity.
    for side in sides:
        provider = side.provider
        history = provider._history
        provider._reserve_history_rows(
            list(range(1000, 1000 + history.shape[0])), MAX_SEQ, ids.device
        )
        assert provider._history is not history
    cache = candidate.runner.steady_graphs
    monkeypatch.setattr(cache, "_CAPACITY", 3)
    for _ in range(6):
        ids.add_(1)
        assert torch.equal(candidate.step(inputs)[1], reference.step(inputs)[1])
    assert instantiate.call_count == 7 and len(cache._cache) == 3
    assert torch.equal(candidate.provider._history, reference.provider._history)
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
    with monkeypatch.context() as patch:
        patch.setattr(steady_spec_prepare, "current_cuda_stream", lambda: stream)
        *_, stage = candidate.steady.stage(
            candidate.requests, inputs, candidate.buffers, candidate.attn
        )
    stream.wait_event.assert_called_once_with(inputs.stores_ready)
    assert isinstance(stage, SteadyStage)
    ids.zero_()
    side_stream.synchronize()
    assert torch.equal(snapshot, expected_ids)
    candidate.runner.retire_graphs(lambda key: key == candidate.key)
    assert not candidate.runner.steady_graphs.captures
    assert not candidate.runner.steady_graphs._cache
    # A replacement forward has no opt-in. Torch must advance its generator.
    static = candidate.runner.shared_static_tensors
    model_inputs = dict(
        attn_metadata=candidate.attn,
        input_ids=static["input_ids"][: b * t],
        position_ids=static["position_ids"][:, : b * t],
    )
    candidate.runner.capture(candidate.key, lambda _: torch.rand(32, device="cuda"), model_inputs)
    assert not candidate.runner.steady_graphs.captures
    first = candidate.step(inputs)[1]
    second = candidate.step(inputs)[1]
    assert not torch.equal(first, second)
