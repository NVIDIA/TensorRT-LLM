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

import threading

import pytest
import torch
import torch._dynamo

from tensorrt_llm._torch.pyexecutor.sampler.ops import nonblocking_compile as nbc

TIMEOUT_S = 120.0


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


def _make(backend, fn, **compile_kwargs):
    wrapped = nbc.nonblocking_compile(backend=backend, fullgraph=True, **compile_kwargs)(fn)
    wrapped._eager = EagerCounter(wrapped._eager)
    return wrapped


def _affine(x: torch.Tensor) -> torch.Tensor:
    return x * 2 + 1


def _accumulate(x: torch.Tensor, out: torch.Tensor) -> None:
    out.add_(x)


@pytest.mark.cpu_only
def test_miss_runs_eagerly_while_compiling_in_background(enabled):
    backend = GatedBackend()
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
def test_background_compile_does_not_touch_caller_tensors(enabled):
    backend = GatedBackend()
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
def test_dynamic_dim_size_classes(enabled):
    backend = GatedBackend()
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
def test_static_shape_change_is_a_new_specialization(enabled):
    backend = GatedBackend()
    backend.release.set()
    f = _make(backend, _affine, dynamic=False)

    for n, expected_eager_calls in ((4, 1), (4, 1), (5, 2), (4, 2)):
        x = torch.ones(n)
        torch.testing.assert_close(f(x), _affine(x))
        assert f.wait_for_compiles(TIMEOUT_S)
        assert f._eager.calls == expected_eager_calls


@pytest.mark.cpu_only
def test_failed_background_compile_raises_on_next_call(enabled):
    backend = GatedBackend(fail=True)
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
def test_disabled_compiles_on_the_caller(monkeypatch):
    monkeypatch.delenv(nbc.ENABLE_ENV, raising=False)
    backend = GatedBackend()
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
def test_inference_mode_call_reuses_background_graph(enabled):
    backend = GatedBackend()
    backend.release.set()
    f = _make(backend, _affine)
    x = torch.arange(5.0)  # normal tensor, called under inference mode like the sampler does

    with torch.inference_mode():
        torch.testing.assert_close(f(x), _affine(x))
        assert f.wait_for_compiles(TIMEOUT_S)
        f(x)
    assert f._eager.calls == 1
    assert len(backend.compile_threads) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fusion_on_cuda_matches_reference(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import Fusions

    impl = Fusions._determine_sampled_rank_impl
    # The flag is read at import time; turn it on for this function only.
    monkeypatch.setattr(impl, "_enabled", True)
    torch.manual_seed(0)
    group = torch.randn(8, 16, device="cuda")
    sampled = group[:, 3:4].clone()
    expected = (group > sampled).count_nonzero(dim=-1).to(torch.int32)

    torch.testing.assert_close(Fusions.determine_sampled_rank(group, sampled), expected)
    assert impl.wait_for_compiles(TIMEOUT_S)
    torch.testing.assert_close(Fusions.determine_sampled_rank(group, sampled), expected)
