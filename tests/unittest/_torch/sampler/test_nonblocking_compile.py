# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import sys
import threading
import time
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch._dynamo

from tensorrt_llm._torch.pyexecutor.sampler.ops import nonblocking_compile as nbc

TIMEOUT_S = 120.0
# Inductor with max-autotune is slower to compile than the test backends.
CUDA_TIMEOUT_S = 600.0


class GatedBackend:
    """Blocks each compile until ``release`` is set and counts runs of the compiled graph."""

    def __init__(self, fail: bool = False):
        self.release = threading.Event()
        self.compile_started = threading.Event()
        self.compile_threads: list[threading.Thread] = []
        self.graph_runs = 0
        self.fail = fail

    def __call__(self, gm: torch.fx.GraphModule, example_inputs):
        self.compile_threads.append(threading.current_thread())
        self.compile_started.set()
        assert self.release.wait(TIMEOUT_S), "test did not release the compile"
        if self.fail:
            raise RuntimeError("injected compile failure")

        def run(*args):
            self.graph_runs += 1
            return gm.forward(*args)

        return run


class EagerCounter:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.fn(*args, **kwargs)


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv(nbc.ENABLE_ENV, "1")


@pytest.fixture
def gated():
    """Makes GatedBackends and releases them all at teardown.

    The worker thread is shared by all tests, so a test that fails before releasing its compile
    would otherwise leave it blocked for the tests after it.
    """
    backends = []

    def make(fail: bool = False) -> GatedBackend:
        backend = GatedBackend(fail)
        backends.append(backend)
        return backend

    yield make
    for backend in backends:
        backend.release.set()


def _make(backend, fn, **compile_kwargs):
    wrapped = nbc.nonblocking_compile(backend=backend, fullgraph=True, **compile_kwargs)(fn)
    wrapped._eager = EagerCounter(wrapped._eager)
    return wrapped


def _affine(x: torch.Tensor) -> torch.Tensor:
    return x * 2 + 1


def _accumulate(x: torch.Tensor, out: torch.Tensor) -> None:
    out.add_(x)


def _sum3(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return a + b + c


@pytest.mark.cpu_only
def test_miss_runs_eagerly_while_compiling_in_background(enabled, gated):
    backend = gated()
    f = _make(backend, _affine)
    x = torch.arange(6.0)

    # The compile is blocked, so this result can only come from the eager path.
    torch.testing.assert_close(f(x), _affine(x))
    assert backend.compile_started.wait(TIMEOUT_S)
    assert backend.compile_threads[0] is not threading.current_thread()
    # Same specialization while its compile is pending: eager again, nothing new queued.
    torch.testing.assert_close(f(x + 1), _affine(x + 1))
    assert f._eager.calls == 2

    backend.release.set()
    assert f.wait_for_compiles(TIMEOUT_S)
    runs_after_compile = backend.graph_runs  # includes the run on the clones

    torch.testing.assert_close(f(x), _affine(x))
    assert f._eager.calls == 2
    assert backend.graph_runs == runs_after_compile + 1
    assert len(backend.compile_threads) == 1


@pytest.mark.cpu_only
def test_background_compile_does_not_touch_caller_tensors(enabled, gated):
    backend = gated()
    backend.release.set()
    f = _make(backend, _accumulate)
    x = torch.arange(4.0)
    out = torch.zeros(4)

    f(x, out)
    assert f.wait_for_compiles(TIMEOUT_S)
    # The graph ran on the clones in the background, so ``out`` only saw the eager call.
    torch.testing.assert_close(out, x)

    f(x, out)
    torch.testing.assert_close(out, 2 * x)
    assert f._eager.calls == 1


@pytest.mark.cpu_only
def test_dynamic_dim_size_classes(enabled, gated):
    backend = gated()
    backend.release.set()
    f = _make(backend, _affine)

    def call(n):
        x = torch.ones(n, 3)
        torch._dynamo.mark_dynamic(x, 0)
        torch.testing.assert_close(f(x), _affine(x))
        assert f.wait_for_compiles(TIMEOUT_S)

    call(4)
    assert f._eager.calls == 1
    call(9)  # same size class as 4
    assert f._eager.calls == 1
    call(1)  # size 1 is specialized
    assert f._eager.calls == 2
    call(1)
    assert f._eager.calls == 2


@pytest.mark.cpu_only
def test_static_shape_change_is_a_new_specialization(enabled, gated):
    backend = gated()
    backend.release.set()
    f = _make(backend, _affine, dynamic=False)

    for n, expected_eager_calls in ((4, 1), (4, 1), (5, 2), (4, 2)):
        x = torch.ones(n)
        torch.testing.assert_close(f(x), _affine(x))
        assert f.wait_for_compiles(TIMEOUT_S)
        assert f._eager.calls == expected_eager_calls


@pytest.mark.cpu_only
def test_failed_background_compile_raises_on_next_call(enabled, gated):
    backend = gated(fail=True)
    backend.release.set()
    f = _make(backend, _affine)
    x = torch.arange(3.0)

    torch.testing.assert_close(f(x), _affine(x))
    assert f.wait_for_compiles(TIMEOUT_S)
    # This time torch.compile runs on this thread and raises, as it would without the wrapper.
    with pytest.raises(Exception, match="injected compile failure"):
        f(x)
    assert backend.compile_threads[-1] is threading.current_thread()


@pytest.mark.cpu_only
def test_disabled_compiles_on_the_caller(monkeypatch, gated):
    monkeypatch.delenv(nbc.ENABLE_ENV, raising=False)
    backend = gated()
    backend.release.set()
    f = _make(backend, _affine)
    x = torch.arange(3.0)

    torch.testing.assert_close(f(x), _affine(x))
    assert backend.compile_threads == [threading.current_thread()]
    assert backend.graph_runs == 1
    assert f._eager.calls == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("make_in_inference_mode", [False, True])
def test_clone_keeps_inference_flag_and_dynamo_marks(make_in_inference_mode):
    with torch.inference_mode(make_in_inference_mode):
        x = torch.ones(4, 2)
    torch._dynamo.mark_dynamic(x, 0)

    with torch.inference_mode():
        clone = nbc._clone_arg(x)

    assert clone.is_inference() == x.is_inference()
    assert clone.data_ptr() != x.data_ptr()
    assert clone._dynamo_dynamic_indices == x._dynamo_dynamic_indices
    assert clone._dynamo_dynamic_indices is not x._dynamo_dynamic_indices


@pytest.mark.cpu_only
def test_inference_mode_call_reuses_background_graph(enabled, gated):
    backend = gated()
    backend.release.set()
    f = _make(backend, _affine)
    x = torch.arange(5.0)  # normal tensor, called under inference mode like the sampler does

    with torch.inference_mode():
        torch.testing.assert_close(f(x), _affine(x))
        assert f.wait_for_compiles(TIMEOUT_S)
        f(x)
    assert f._eager.calls == 1
    assert len(backend.compile_threads) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("view", ["gap", "permuted", "expanded"])
def test_clone_keeps_strides(view):
    base = torch.arange(24.0).reshape(4, 3, 2)
    if view == "gap":
        x = base[1, :, 1]
    elif view == "permuted":
        x = base.permute(2, 0, 1)
    else:
        x = base[:, :1, 1].expand(4, 5)

    clone = nbc._clone_arg(x)

    assert clone.stride() == x.stride()
    torch.testing.assert_close(clone, x)
    expected = x.clone()
    base.zero_()
    torch.testing.assert_close(clone, expected)


@pytest.mark.cpu_only
def test_strided_view_reuses_background_graph(enabled, gated):
    backend = gated()
    backend.release.set()
    f = _make(backend, _affine, dynamic=False)
    tokens = torch.arange(24.0).reshape(4, 3, 2)

    # Like new_tokens[step, :, beam]: a 1-D view with stride 2.
    torch.testing.assert_close(f(tokens[1, :, 1]), _affine(tokens[1, :, 1]))
    assert f.wait_for_compiles(TIMEOUT_S)
    torch.testing.assert_close(f(tokens[2, :, 0]), _affine(tokens[2, :, 0]))
    assert f._eager.calls == 1
    assert threading.current_thread() not in backend.compile_threads

    # A contiguous tensor of the same shape is a different specialization.
    x = torch.arange(3.0)
    torch.testing.assert_close(f(x), _affine(x))
    assert f._eager.calls == 2
    assert f.wait_for_compiles(TIMEOUT_S)


@pytest.mark.cpu_only
def test_repeated_tensor_argument_reuses_background_graph(enabled, gated):
    backend = gated()
    backend.release.set()
    f = _make(backend, _sum3, dynamic=False)
    x, y = torch.arange(4.0), torch.ones(4)

    torch.testing.assert_close(f(x, x, y), _sum3(x, x, y))
    assert f.wait_for_compiles(TIMEOUT_S)
    torch.testing.assert_close(f(x, x, y), _sum3(x, x, y))
    assert f._eager.calls == 1
    assert threading.current_thread() not in backend.compile_threads

    # Three distinct tensors are a different specialization.
    torch.testing.assert_close(f(x, y, y + 1), _sum3(x, y, y + 1))
    assert f._eager.calls == 2
    assert f.wait_for_compiles(TIMEOUT_S)


@pytest.mark.cpu_only
def test_keyword_order_does_not_change_the_alias_pattern(enabled, gated):
    backend = gated()
    backend.release.set()
    f = _make(backend, _sum3, dynamic=False)
    x, y = torch.arange(4.0), torch.ones(4)

    torch.testing.assert_close(f(a=x, b=x, c=y), _sum3(x, x, y))
    assert f.wait_for_compiles(TIMEOUT_S)
    # Same tensors bound to other names: a and c are now the same tensor, not a and b.
    torch.testing.assert_close(f(c=x, a=x, b=y), _sum3(x, y, x))
    assert f._eager.calls == 2
    assert f.wait_for_compiles(TIMEOUT_S)
    # The first binding with its keywords in another order is the first specialization.
    torch.testing.assert_close(f(b=x, c=y, a=x), _sum3(x, x, y))
    assert f._eager.calls == 2
    assert threading.current_thread() not in backend.compile_threads


@pytest.mark.cpu_only
def test_capture_compiles_on_the_caller(enabled, gated, monkeypatch):
    monkeypatch.setattr(nbc, "_capturing", lambda: True)
    backend = gated()
    backend.release.set()
    f = _make(backend, _affine)
    x = torch.arange(3.0)

    torch.testing.assert_close(f(x), _affine(x))
    assert backend.compile_threads == [threading.current_thread()]
    assert f._eager.calls == 0
    assert not f._pending and not f._ready


@pytest.mark.cpu_only
def test_submit_failure_does_not_leave_the_key_pending(enabled, gated, monkeypatch):
    backend = gated()
    backend.release.set()
    f = _make(backend, _affine)
    x = torch.arange(3.0)

    def fail():
        raise RuntimeError("injected submit failure")

    with monkeypatch.context() as m:
        m.setattr(nbc, "_get_worker", fail)
        with pytest.raises(RuntimeError, match="injected submit failure"):
            f(x)
    assert f.wait_for_compiles(0)
    assert f._eager.calls == 0

    # The next call submits the same specialization again.
    torch.testing.assert_close(f(x), _affine(x))
    assert f.wait_for_compiles(TIMEOUT_S)
    assert f._eager.calls == 1
    assert len(backend.compile_threads) == 1


@pytest.mark.cpu_only
def test_invalid_switch_interval_uses_the_default(enabled, gated, monkeypatch):
    monkeypatch.setenv(nbc.SWITCH_INTERVAL_ENV, "fast")
    assert nbc._switch_interval_s() == nbc._DEFAULT_SWITCH_INTERVAL_US * 1e-6
    backend = gated()
    backend.release.set()
    f = _make(backend, _affine)
    x = torch.arange(3.0)
    interval = sys.getswitchinterval()

    torch.testing.assert_close(f(x), _affine(x))
    assert f.wait_for_compiles(TIMEOUT_S)
    assert nbc._worker.thread.is_alive()
    assert sys.getswitchinterval() == interval
    f(x)
    assert f._eager.calls == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("fail", [False, True])
def test_worker_frees_the_clones(enabled, gated, monkeypatch, fail):
    clones = []
    clone_arg = nbc._clone_arg

    def recording_clone_arg(x):
        clone = clone_arg(x)
        clones.append(weakref.ref(clone))
        return clone

    monkeypatch.setattr(nbc, "_clone_arg", recording_clone_arg)
    backend = gated(fail=fail)
    backend.release.set()
    f = _make(backend, _affine)

    f(torch.arange(4.0))
    assert f.wait_for_compiles(TIMEOUT_S)
    assert clones
    # The worker drops its references just after it reports the result.
    deadline = time.monotonic() + TIMEOUT_S
    while any(ref() is not None for ref in clones) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert all(ref() is None for ref in clones)


@pytest.mark.cpu_only
def test_failed_cuda_compile_synchronizes_its_stream_before_raising(monkeypatch):
    events = []

    class RecordingStream:
        def __init__(self, device):
            pass

        def wait_event(self, event):
            events.append("wait_event")

        def synchronize(self):
            events.append("synchronize")

    def compiled(*args):
        events.append("compiled")
        raise RuntimeError("injected compile failure")

    monkeypatch.setattr(torch.cuda, "Stream", RecordingStream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    worker = object.__new__(nbc._CompileWorker)
    worker._streams = {}
    job = nbc._CompileJob(
        owner=SimpleNamespace(_compiled=compiled),
        key=None,
        args=(torch.ones(2),),
        kwargs={},
        grad_enabled=False,
        inference_mode=True,
        device=torch.device("cuda", 0),
        inputs_ready=None,
        clone_bytes=8,
    )

    with pytest.raises(RuntimeError, match="injected compile failure"):
        worker._compile(job)
    # Kernels the failed compile launched may still read the clones until the stream is done.
    assert events == ["wait_event", "compiled", "synchronize"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("view", ["contiguous", "gap", "permuted", "expanded", "empty"])
def test_clone_bytes_match_the_clone(view):
    base = torch.arange(24.0).reshape(4, 3, 2)
    x = {
        "contiguous": base,
        "gap": base[1, :, 1],
        "permuted": base.permute(2, 0, 1),
        "expanded": base[:, :1, 1].expand(4, 5),
        "empty": base[:, :0],
    }[view]

    assert nbc._clone_nbytes(x) == nbc._clone_arg(x).untyped_storage().nbytes()


@pytest.mark.cpu_only
def test_arguments_over_the_clone_budget_compile_on_the_caller(enabled, gated, monkeypatch):
    monkeypatch.setenv(nbc.CLONE_BUDGET_ENV, "0")
    backend = gated()
    backend.release.set()
    f = _make(backend, _affine)
    x = torch.arange(3.0)

    torch.testing.assert_close(f(x), _affine(x))
    torch.testing.assert_close(f(x), _affine(x))
    assert backend.compile_threads == [threading.current_thread()]
    assert f._eager.calls == 0
    assert not f._pending and len(f._ready) == 1


@pytest.mark.cpu_only
def test_full_clone_budget_runs_eagerly_and_retries(enabled, gated, monkeypatch):
    monkeypatch.setenv(nbc.CLONE_BUDGET_ENV, "1")
    backend = gated()
    f = _make(backend, _affine, dynamic=False)
    # 600 KB each, so the clones of both do not fit in 1 MiB at once.
    a, b = torch.ones(150_000), torch.ones(150_001)

    torch.testing.assert_close(f(a), _affine(a))
    assert backend.compile_started.wait(TIMEOUT_S)
    torch.testing.assert_close(f(b), _affine(b))
    assert f._eager.calls == 2
    assert len(f._pending) == 1  # only ``a`` was queued

    backend.release.set()
    assert f.wait_for_compiles(TIMEOUT_S)
    assert nbc._queued_clone_bytes == 0
    torch.testing.assert_close(f(b), _affine(b))  # queued now
    assert f.wait_for_compiles(TIMEOUT_S)
    torch.testing.assert_close(f(b), _affine(b))
    assert f._eager.calls == 3
    assert threading.current_thread() not in backend.compile_threads


@pytest.mark.cpu_only
def test_out_of_memory_while_cloning_runs_eagerly(enabled, gated, monkeypatch):
    backend = gated()
    backend.release.set()
    f = _make(backend, _affine)
    x = torch.arange(3.0)

    def out_of_memory(_):
        raise torch.OutOfMemoryError("injected out of memory")

    with monkeypatch.context() as m:
        m.setattr(nbc, "_clone_arg", out_of_memory)
        torch.testing.assert_close(f(x), _affine(x))
    assert f._eager.calls == 1
    assert not backend.compile_threads
    assert nbc._queued_clone_bytes == 0

    # Without clones to allocate, the next call compiles on this thread.
    torch.testing.assert_close(f(x), _affine(x))
    assert backend.compile_threads == [threading.current_thread()]
    assert f._eager.calls == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("keywords", [False, True], ids=["positional", "keyword"])
def test_out_of_memory_after_a_partial_clone_frees_it(enabled, gated, monkeypatch, keywords):
    backend = gated()
    backend.release.set()
    f = _make(backend, _sum3)
    x, y, z = torch.arange(3.0), torch.ones(3), torch.zeros(3)
    clone_arg, release_clone_bytes, eager = nbc._clone_arg, nbc._release_clone_bytes, f._eager
    first_clone = []
    seen = []

    def clone_then_out_of_memory(t):
        if first_clone:
            raise torch.OutOfMemoryError("injected out of memory")
        clone = clone_arg(t)
        first_clone.append(weakref.ref(clone))
        return clone

    def release_after_free(nbytes):
        seen.append(("release", first_clone[0]() is None))
        release_clone_bytes(nbytes)

    def eager_after_release(*args, **kwargs):
        seen.append(("eager", first_clone[0]() is None, nbc._queued_clone_bytes))
        return eager(*args, **kwargs)

    monkeypatch.setattr(nbc, "_clone_arg", clone_then_out_of_memory)
    monkeypatch.setattr(nbc, "_release_clone_bytes", release_after_free)
    monkeypatch.setattr(f, "_eager", eager_after_release)

    # With keywords the positional clone is complete when cloning a keyword fails.
    result = f(x, b=y, c=z) if keywords else f(x, y, z)
    torch.testing.assert_close(result, _sum3(x, y, z))
    assert seen == [("release", True), ("eager", True, 0)]


@pytest.mark.cpu_only
def test_out_of_memory_in_the_eager_penalty_step_leaves_the_counts(monkeypatch):
    """A new specialization runs the penalty fusion eagerly, one op at a time.

    An allocation that fails there must not leave the pending token folded into the persistent
    counts, or the retried step would count it twice.
    """
    from tensorrt_llm._torch.pyexecutor.sampler.ops import vanilla

    num_slots, vocab = 3, 16
    counts = torch.zeros(num_slots, vocab, dtype=torch.int32)
    logits = torch.randn(2, vocab)
    original = logits.clone()
    args = dict(
        logits=logits,
        counts_cuda=counts,
        prefix_seen_cuda=None,
        active_cuda=torch.ones(num_slots, dtype=torch.bool),
        has_previous_token_cuda=torch.ones(num_slots, dtype=torch.bool),
        # the previous step sampled 5, 6 and 7 for slots 0, 1 and 2
        new_tokens=torch.tensor([[[5], [6], [7]]], dtype=torch.int32),
        seq_slots=torch.tensor([2, 0]),
        request_offsets=torch.tensor([0, 1]),
        request_num_steps=torch.tensor([1, 1]),
        repetition_cuda=torch.ones(num_slots),
        presence_cuda=torch.full((num_slots,), 0.5),
        frequency_cuda=torch.zeros(num_slots),
        request_num_beams=None,
        max_beam_width=1,
        fold_pending=True,
    )
    eager = vanilla.Fusions._apply_occurrence_penalties_impl._eager

    def out_of_memory(*args, **kwargs):
        raise torch.OutOfMemoryError("injected")

    with monkeypatch.context() as m:
        m.setattr(vanilla, "occurrence_penalized_logits", out_of_memory)
        with pytest.raises(torch.OutOfMemoryError):
            eager(**args)
    assert not counts.any()
    assert torch.equal(logits, original)

    eager(**args)
    assert counts[2, 7] == 1 and counts[0, 5] == 1 and counts.sum() == 2
    assert logits[0, 7] == original[0, 7] - 0.5
    assert logits[1, 5] == original[1, 5] - 0.5


def _enable_fusion(monkeypatch, fusion):
    # The flag is read at import time; turn it on for this function only, with no compiles
    # recorded by earlier tests.
    monkeypatch.setattr(fusion, "_enabled", True)
    monkeypatch.setattr(fusion, "_ready", set())
    monkeypatch.setattr(fusion, "_pending", set())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fusion_on_cuda_matches_reference(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import Fusions

    impl = Fusions._determine_sampled_rank_impl
    _enable_fusion(monkeypatch, impl)
    torch.manual_seed(0)
    group = torch.randn(8, 16, device="cuda")
    sampled = group[:, 3:4].clone()
    expected = (group > sampled).count_nonzero(dim=-1).to(torch.int32)

    torch.testing.assert_close(Fusions.determine_sampled_rank(group, sampled), expected)
    assert impl.wait_for_compiles(CUDA_TIMEOUT_S)
    torch.testing.assert_close(Fusions.determine_sampled_rank(group, sampled), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fusion_with_persistent_state_on_cuda_matches_eager(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import Fusions

    impl = Fusions._update_beam_occurrence_counts_impl
    _enable_fusion(monkeypatch, impl)
    torch.manual_seed(0)
    num_slots, beams, vocab = 4, 2, 32
    counts = torch.zeros(num_slots * beams, vocab, dtype=torch.int32, device="cuda")
    expected = counts.clone()
    active, has_previous_token, beam_slot = (
        torch.ones(num_slots, dtype=torch.bool, device="cuda") for _ in range(3)
    )
    seq_slots = torch.tensor([0, 2, 3], device="cuda")
    request_num_beams = torch.full((3,), beams, dtype=torch.int32, device="cuda")

    for step in range(4):
        new_tokens = torch.randint(
            0, vocab, (1, num_slots, beams), dtype=torch.int32, device="cuda"
        )
        predecessor_beams = torch.randint(
            0, beams, (num_slots, beams), dtype=torch.int32, device="cuda"
        )
        args = (
            active,
            has_previous_token,
            beam_slot,
            new_tokens,
            predecessor_beams,
            seq_slots,
            request_num_beams,
            beams,
        )
        Fusions.update_beam_occurrence_counts(counts, *args)
        if step == 0:
            # The background run on the clones must leave ``counts`` alone.
            assert impl.wait_for_compiles(CUDA_TIMEOUT_S)
        impl._eager(expected, *args)
        torch.testing.assert_close(counts, expected)
    assert impl._ready


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_strided_fusion_input_on_cuda_reuses_background_graph(monkeypatch):
    from torch._dynamo.utils import counters

    from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import Fusions

    impl = Fusions._top_p_decay_update_impl
    _enable_fusion(monkeypatch, impl)
    torch.manual_seed(0)
    num_slots, beams = 8, 2

    def per_slot(value, dtype=torch.float32):
        return torch.full((num_slots,), value, dtype=dtype, device="cuda")

    runtime_top_p = per_slot(0.9)
    expected = runtime_top_p.clone()
    state = (
        per_slot(0.9),  # initial_top_p
        per_slot(0.5),  # top_p_decay
        per_slot(0.1),  # top_p_min
        per_slot(3, torch.int32),  # reset_ids
        per_slot(True, torch.bool),  # is_decay_slot
    )
    sampled_slots = torch.tensor([0, 3, 5], device="cuda")

    for step in range(3):
        new_tokens = torch.randint(0, 5, (1, num_slots, beams), dtype=torch.int32, device="cuda")
        # The sampler passes new_tokens[0, :, 0], which has stride ``beams``.
        step_tokens = new_tokens[0, :, 0]
        graphs = counters["stats"]["unique_graphs"]
        Fusions.top_p_decay_update(
            runtime_top_p=runtime_top_p,
            initial_top_p=state[0],
            top_p_decay=state[1],
            top_p_min=state[2],
            reset_ids=state[3],
            is_decay_slot=state[4],
            step_tokens=step_tokens,
            sampled_slots=sampled_slots,
        )
        if step == 0:
            assert impl.wait_for_compiles(CUDA_TIMEOUT_S)
        else:
            # Nothing was compiled on this thread.
            assert counters["stats"]["unique_graphs"] == graphs
        impl._eager(expected, *state, step_tokens, sampled_slots)
        torch.testing.assert_close(runtime_top_p, expected)
    assert impl._ready


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_sampled_tokens_do_not_depend_on_the_default_generators():
    # A background compile can rewind the default CPU and CUDA generators, see the module
    # docstring. TorchSampler draws from per-row Philox (seed, offset) pairs, so its tokens must
    # not depend on those generators.
    from tensorrt_llm._torch.pyexecutor.sampler.ops.custom import fused_sample_from_logits

    rows, vocab = 64, 1024
    logits = torch.randn(
        rows, vocab, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0)
    )
    params = (
        torch.ones(rows, device="cuda"),  # temperature
        torch.zeros(rows, dtype=torch.int32, device="cuda"),  # top_k, 0 keeps all
        torch.ones(rows, device="cuda"),  # top_p
        torch.zeros(rows, device="cuda"),  # min_p
    )
    seed = torch.full((rows,), 1234, dtype=torch.int64, device="cuda")
    offset = torch.arange(rows, dtype=torch.int64, device="cuda")

    def sample():
        return fused_sample_from_logits(logits, *params, seed=seed, offset=offset)

    # Restores the default CPU and CUDA generators that the checks below reseed and advance.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(0)
        reference = sample()
        torch.manual_seed(1)
        torch.testing.assert_close(sample(), reference)
        torch.rand(rows, device="cuda")
        torch.rand(rows)
        torch.testing.assert_close(sample(), reference)
