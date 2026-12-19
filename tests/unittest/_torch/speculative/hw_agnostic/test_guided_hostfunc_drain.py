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
"""The guided decoder must not return to its caller with host functions pending.

``CapturableGuidedDecoder`` builds its bitmask from CUDA host functions, and
each is a callback into Python that takes the GIL. A one-engine drafter's next
act is a draft forward whose native extension calls hold the GIL for their
whole duration, so a pending callback can never be serviced: it waits for the
GIL while the extension call waits for work only it can advance, and the rank
spins with no error and no log line.

These tests pin the drain that closes that window at the enqueue sites — the
last statement of ``execute`` / ``execute_draft_batch`` /
``rollback_rejected_batch`` — and the cases where it must NOT happen: while a
CUDA graph is being captured (a host wait is illegal there, and the captured
host nodes do not run until replay), and for the non-capturable decoder, which
runs its build inline and enqueues no callback. They also pin that every
worker-side guided-decoding path goes through the drained methods.

Host functions of a replayed CUDA graph are drained before multimodal encoder
work. An eager forward with no constrained request enqueues none, still drains
a replayed graph, and cannot be captured.
"""

import builtins
import sys
import types
from queue import Queue
from unittest.mock import MagicMock, patch

import pytest
import torch

from tensorrt_llm._torch import hostfunc
from tensorrt_llm._torch.models import modeling_multimodal_utils
from tensorrt_llm._torch.pyexecutor.guided_decoder import (
    CapturableGuidedDecoder,
    GuidedDecoder,
    GuidedRequests,
    _disable_torch_native_cuda_overrides,
)
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase
from tensorrt_llm.inputs.multimodal import MultimodalParams

pytestmark = pytest.mark.cpu_only


class _Worker(SpecWorkerBase):
    """Bare carrier for the method under test.

    ``SpecWorkerBase.__init__`` builds real drafter state; nothing here needs it,
    so the instance skips it and carries only the one attribute the method
    reads. The two abstract members exist to make the class concrete; neither is
    reachable from the method under test, and both raise if that ever stops
    being true.
    """

    def __init__(self, guided_decoder):
        self.guided_decoder = guided_decoder

    @property
    def max_draft_len(self):
        raise AssertionError("the drain path must not consult the draft length")

    def _forward_impl(self, *args, **kwargs):
        raise AssertionError("the drain path must not run a draft forward")


def _decoder(cls):
    """A decoder of ``cls`` with no ``__init__`` side effects, calls recorded.

    Everything ``execute`` / ``execute_draft_batch`` / ``rollback_rejected_batch``
    touch is a recorded mock, so the tests run without a GPU and observe only
    the ordering the methods impose.
    """
    decoder = object.__new__(cls)
    decoder.stream = MagicMock(name="stream")
    decoder.token_event = MagicMock(name="token_event")
    decoder.bitmask_event = MagicMock(name="bitmask_event")
    decoder.requests = []
    decoder.active = True
    decoder.max_num_draft_tokens = 1
    for name in (
        "fetch_batch",
        "init_disagg_gen_requests",
        "build",
        "copy_bitmask",
        "apply_bitmask",
        "fetch_draft_batch",
        "fetch_accepted_batch",
        "rollback_rejected_tokens",
        "rollback_draft_tokens",
        "add_accepted_batch",
    ):
        setattr(decoder, name, MagicMock(name=name))
    return decoder


def _run(fn, *, capturing):
    """Run ``fn`` with CUDA stream plumbing stubbed out (no GPU needed)."""
    with (
        patch("torch.cuda.stream"),
        patch("torch.cuda.current_stream"),
        patch("torch.cuda.is_current_stream_capturing", return_value=capturing),
    ):
        return fn()


def _call(decoder, method):
    if method == "execute":
        return lambda: decoder.execute(MagicMock(name="logits"))
    if method == "execute_draft_batch":
        return lambda: decoder.execute_draft_batch(MagicMock(name="logits"), draft_step=0)
    assert method == "rollback_rejected_batch"
    return lambda: decoder.rollback_rejected_batch(MagicMock(name="num_accepted_tokens"))


_ENQUEUE_METHODS = ["execute", "execute_draft_batch", "rollback_rejected_batch"]


@pytest.mark.parametrize("method", _ENQUEUE_METHODS)
def test_capturable_decoder_drains_when_not_capturing(method):
    """Eager path: every enqueue method ends with a host wait that releases the GIL."""
    decoder = _decoder(CapturableGuidedDecoder)
    _run(_call(decoder, method), capturing=False)

    decoder.bitmask_event.synchronize.assert_called_once_with()


@pytest.mark.parametrize("method", _ENQUEUE_METHODS)
def test_capturable_decoder_drain_is_the_last_step(method):
    """Order matters: draining before the host functions are enqueued is a no-op."""
    decoder = _decoder(CapturableGuidedDecoder)
    calls = []
    decoder.bitmask_event.record.side_effect = lambda *a, **k: calls.append("record")
    decoder.bitmask_event.synchronize.side_effect = lambda *a, **k: calls.append("synchronize")

    _run(_call(decoder, method), capturing=False)

    assert calls == ["record", "synchronize"], calls


@pytest.mark.parametrize("method", _ENQUEUE_METHODS)
def test_no_drain_while_capturing_a_cuda_graph(method):
    """A host wait inside capture is illegal, and the host nodes wait for replay."""
    decoder = _decoder(CapturableGuidedDecoder)
    _run(_call(decoder, method), capturing=True)

    decoder.bitmask_event.synchronize.assert_not_called()


@pytest.mark.parametrize("method", _ENQUEUE_METHODS)
def test_inactive_forward_enqueues_nothing(method):
    """An inactive forward enqueues no host function but still drains a replayed graph."""
    decoder = _decoder(CapturableGuidedDecoder)
    decoder.active = False

    with patch("tensorrt_llm._torch.pyexecutor.guided_decoder.drain_captured_hostfuncs") as drain:
        result = _run(_call(decoder, method), capturing=False)

    for name in ("fetch_batch", "fetch_draft_batch", "fetch_accepted_batch", "build"):
        getattr(decoder, name).assert_not_called()
    decoder.bitmask_event.record.assert_not_called()
    decoder.bitmask_event.synchronize.assert_not_called()
    drain.assert_called_once_with()
    assert result in (None, [])


@pytest.mark.parametrize("method", _ENQUEUE_METHODS)
def test_capturing_an_inactive_forward_raises(method):
    """A graph captured from an inactive forward would replay without guided decoding."""
    decoder = _decoder(CapturableGuidedDecoder)
    decoder.active = False

    with pytest.raises(
        RuntimeError, match="Cannot capture a CUDA graph while guided decoding is inactive"
    ):
        _run(_call(decoder, method), capturing=True)

    decoder.fetch_batch.assert_not_called()


@pytest.mark.parametrize(
    "is_cuda_graph,constrained",
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_add_batch_activates_for_cuda_graphs_and_constrained_batches(is_cuda_graph, constrained):
    """A graph replays the guided work it captured, whatever the batch holds."""
    decoder = object.__new__(CapturableGuidedDecoder)
    decoder.max_num_draft_tokens = 1
    decoder.queue = Queue()
    decoder._num_added_batches = 0
    snapshot = MagicMock(name="guided_requests")
    snapshot.valid_requests.side_effect = lambda: iter([object()] if constrained else [])

    with patch.object(GuidedRequests, "from_scheduled_requests", return_value=snapshot):
        decoder.add_batch(MagicMock(name="scheduled_requests"), is_cuda_graph=is_cuda_graph)

    expected = is_cuda_graph or constrained
    assert decoder.active == expected
    assert decoder.queue.qsize() == int(expected)


@pytest.mark.parametrize("capturing", [False, True])
def test_drain_waits_for_the_last_replay_outside_capture(monkeypatch, capturing):
    """The drain waits on the replay event, except during stream capture."""
    event = MagicMock(name="replay_event")
    monkeypatch.setattr(hostfunc, "_replay_event", event)

    with patch("torch.cuda.is_current_stream_capturing", return_value=capturing):
        hostfunc.drain_captured_hostfuncs()

    assert event.synchronize.call_count == int(not capturing)
    assert hostfunc._replay_event is (event if capturing else None)


@pytest.mark.parametrize(
    "replayed,completed,expected",
    [(False, False, False), (True, False, True), (True, True, True)],
)
def test_hostfuncs_pending_until_the_replay_is_drained(monkeypatch, replayed, completed, expected):
    """Device progress is not consulted, so every rank answers the same way."""
    event = MagicMock(name="replay_event")
    event.query.return_value = completed
    monkeypatch.setattr(hostfunc, "_replay_event", event if replayed else None)

    assert hostfunc.hostfuncs_pending() is expected
    event.query.assert_not_called()


_IMAGE = {"image": {"pixel_values": torch.zeros(1)}}
_EMBEDDING = {"multimodal_embedding": torch.zeros(1, 4)}


@pytest.mark.parametrize(
    "multimodal_data,expected",
    [
        ([], False),
        ([{}], False),
        ([_EMBEDDING], False),
        ([_IMAGE], True),
        ([_EMBEDDING, _IMAGE], True),
    ],
)
def test_needs_multimodal_encoder(multimodal_data, expected):
    """Only a param with content and no attached embedding needs the encoder."""
    params = [MultimodalParams(multimodal_data=data) for data in multimodal_data]
    assert modeling_multimodal_utils.needs_multimodal_encoder(params) is expected


def test_no_drain_for_the_non_capturable_decoder():
    """The base decoder builds inline and enqueues no callback, so it owes no drain."""
    decoder = _decoder(GuidedDecoder)
    _run(lambda: decoder.execute(MagicMock(name="logits")), capturing=False)

    decoder.bitmask_event.synchronize.assert_not_called()


def test_worker_executes_the_guided_decoder():
    """The worker helper delegates to ``execute``, which drains internally."""
    decoder = MagicMock(name="guided_decoder")
    worker = _Worker(decoder)
    logits = object()

    worker._execute_guided_decoder_if_present(logits)

    decoder.execute.assert_called_once_with(logits)


def test_no_guided_decoder_is_a_no_op():
    """The overwhelmingly common path must not touch CUDA at all."""
    worker = _Worker(None)
    with patch("torch.cuda.is_current_stream_capturing") as capturing:
        worker._execute_guided_decoder_if_present(object())
    capturing.assert_not_called()


def test_skip_drafting_routes_through_the_guided_helper():
    """``skip_drafting`` must route through the shared guided helper (not call
    ``guided_decoder.execute`` directly) so every guard in the helper covers it."""
    worker = _Worker(MagicMock(name="guided_decoder"))
    batch_size = 3
    attn_metadata = MagicMock(num_seqs=batch_size, num_contexts=1, kv_cache_manager=None)
    logits = torch.zeros((batch_size, 8))
    with (
        patch.object(_Worker, "_execute_guided_decoder_if_present") as helper,
        patch.object(
            _Worker,
            "_sample_tokens_for_batch",
            return_value=torch.arange(batch_size, dtype=torch.int),
        ),
    ):
        out = worker.skip_drafting(
            input_ids=None,
            position_ids=None,
            hidden_states=None,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=MagicMock(name="spec_metadata"),
            draft_model=None,
        )

    helper.assert_called_once_with(logits)
    assert out["new_tokens"].tolist() == [[0], [1], [2]]


def test_disable_torch_native_cuda_overrides_deregisters_cuda(monkeypatch):
    """When `torch._native.registry` is available, deregister its CUDA overrides."""
    deregister = MagicMock(name="deregister_op_overrides")
    fake_registry = types.ModuleType("torch._native.registry")
    fake_registry.deregister_op_overrides = deregister
    fake_native = types.ModuleType("torch._native")
    fake_native.registry = fake_registry
    monkeypatch.setitem(sys.modules, "torch._native", fake_native)
    monkeypatch.setitem(sys.modules, "torch._native.registry", fake_registry)

    _disable_torch_native_cuda_overrides()

    deregister.assert_called_once_with(disable_dispatch_keys="CUDA")


def test_disable_torch_native_cuda_overrides_noop_when_absent(monkeypatch):
    """Older PyTorch builds without `torch._native` must be a clean no-op."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch._native.registry":
            raise ImportError("no torch._native")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "torch._native.registry", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    _disable_torch_native_cuda_overrides()


def test_capturable_decoder_init_disables_torch_native_cuda_overrides(monkeypatch):
    """`CapturableGuidedDecoder.__init__` disables both torch.compile and torch._native CUDA overrides."""
    set_stance = MagicMock(name="set_stance")
    disable_native = MagicMock(name="disable_native")
    monkeypatch.setattr(torch.compiler, "set_stance", set_stance)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.guided_decoder._disable_torch_native_cuda_overrides",
        disable_native,
    )

    def fake_base_init(self, **kwargs):
        self.max_num_draft_tokens = 0
        self.max_num_sequences = 1

    monkeypatch.setattr(GuidedDecoder, "__init__", fake_base_init)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.guided_decoder.prefer_pinned", lambda: False
    )

    CapturableGuidedDecoder(
        guided_decoding_config=MagicMock(),
        max_num_sequences=1,
        vocab_size_padded=8,
    )

    set_stance.assert_called_once_with("force_eager")
    disable_native.assert_called_once_with()
