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
"""What a finished request the generation pool holds keeps, on CPU:
- the executor (py_executor `_terminate_request`): a held request keeps only its KV pages -- its sequence slot and
  its drafter's, spec and PEFT resources go at its hold, once; its release frees the pages alone. Before, held
  requests kept their slots: with the real SeqSlotManager, the next completed receive raised NoFreeSlotsError
  (the crash this fixes);
- the pool, in pull as in pull_lazy: a held request's window pages (RELEASE_WINDOW_ENV) and IndexMapper slot go back
  once its cache's last resize is past, while the full-attention pages the directory's hold list names stay until
  they land; held requests now / at most and the gen-init admissions held while held pages filled a group are on the
  stats line (admissions had waited on held windows);
- the copy thread's device: a thread starts on device 0; unbound, its first event is a context on
  another rank's full GPU and fails; bound by bind_thread_device, its batches run."""

__extra_import_path__ = ["."]

import __future__

import ast
import ctypes
import enum
import os
import random
import textwrap
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace
from typing import List

import numpy as np
import pytest

pytest.importorskip("xxhash")
from ctx_fakes import FA, WIN  # noqa: E402
from dataplane_fakes import FakeCudart, StreamOrderedCopies  # noqa: E402
from gen_fakes import WIN_PG, GenWorld, gs, kr  # noqa: E402

pytestmark = pytest.mark.cpu_only


def real_classes(module: str, names, **names_in):
    """The named top-level classes of pyexecutor/<module>.py, the real source compiled on its own (the CPU harness's
    modules of those names are stand-ins); `names_in`: what their bodies read besides each other. Compiled with
    postponed annotations: Python 3.12 evaluates a class body's and a def's annotations as they run, and a stand-in
    such as `Optional=object` then raises (`Optional[...]`: "type 'object' is not subscriptable"; the CPU runner,
    the CPU runner); 3.14 defers them, so each class's and method's annotations are read here once, as 3.12 would
    evaluate them -- strings, with the flag."""
    path = os.path.join(os.path.dirname(os.path.dirname(gs.__file__)), f"{module}.py")
    with open(path) as f:
        src = f.read()
    ns = dict(names_in)
    for node in ast.parse(src).body:
        if isinstance(node, ast.ClassDef) and node.name in names:
            code = compile(
                textwrap.dedent(ast.get_source_segment(src, node)),
                path,
                "exec",
                flags=__future__.annotations.compiler_flag,
                dont_inherit=True,
            )
            exec(code, ns)  # noqa: S102
    missing = [n for n in names if n not in ns]
    assert not missing, missing
    for name in names:
        cls = ns[name]
        getattr(cls, "__annotations__", None)
        for member in vars(cls).values():
            getattr(member, "__annotations__", None)
    return [ns[n] for n in names]


NoFreeSlotsError, SlotManager, ResourceManagerType = real_classes(
    "resource_manager",
    ("NoFreeSlotsError", "SlotManager", "ResourceManagerType"),
    enum=enum,
    List=List,
    LlmRequest=object,
    torch=SimpleNamespace(Tensor=object),
)
(ResourceManager,) = real_classes(
    "resource_manager",
    ("ResourceManager",),
    ResourceManagerType=ResourceManagerType,
    OrderedDict=OrderedDict,
    BaseResourceManager=object,
    LlmRequest=object,
    List=List,
    ScheduledRequests=object,
    Optional=object,
    Dict=dict,
    nvtx_range=lambda name: (lambda fn: fn),
)
(SeqSlotManager,) = real_classes(
    "seq_slot_manager",
    ("SeqSlotManager",),
    BaseResourceManager=object,
    SlotManager=SlotManager,
    LlmRequest=object,
    ScheduledRequests=object,
    logger=SimpleNamespace(info=lambda *a, **k: None),
)


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        w = GenWorld(**kw)
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the executor: a held request keeps only its pages


class Freer:
    """A resource manager that records which requests it freed."""

    def __init__(self):
        self.freed = []

    def free_resources(self, request):
        self.freed.append(request.py_request_id)


class Holder:
    """The generation pool's `take`: holds each request once (its first termination), then declines (its release)."""

    def __init__(self):
        self.held = set()

    def take(self, request, kv_cache_manager):
        if request.py_request_id in self.held:
            return False
        self.held.add(request.py_request_id)
        return True


def request(rid: int):
    return SimpleNamespace(
        request_id=rid,
        py_request_id=rid,
        seq_slot=None,
        py_seq_slot=None,
        is_disagg_generation_init_state=False,
        is_disagg_generation_transmission_complete=True,
        return_perf_metrics=False,
        py_from_adp_pad_reserve=False,
        is_dummy_request=False,
    )


@pytest.fixture(autouse=True)
def real_resource_types(monkeypatch):
    """py_executor reads ResourceManagerType: the real enum, not the harness's stand-in."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    monkeypatch.setattr(py_executor, "ResourceManagerType", ResourceManagerType)


def executor(slots: int, pool=None):
    from tensorrt_llm._torch.pyexecutor import py_executor  # noqa: F401 - the module under test

    kv, spec, draft, peft = Freer(), Freer(), Freer(), Freer()
    seq = SeqSlotManager(slots)
    managers = {
        ResourceManagerType.KV_CACHE_MANAGER: kv,
        ResourceManagerType.SEQ_SLOT_MANAGER: seq,
        ResourceManagerType.SPEC_RESOURCE_MANAGER: spec,
        ResourceManagerType.DRAFT_KV_CACHE_MANAGER: draft,
        ResourceManagerType.PEFT_CACHE_MANAGER: peft,
    }
    ex = SimpleNamespace(
        resource_manager=ResourceManager(managers),
        kv_cache_manager=kv,
        _kv_pool_gen=pool,
        _gen_relay=None,
        kv_connector_manager=None,
        _disagg_pp_termination_handler=None,
        _kv_defer_close_armed=False,
        _prefetched_request_ids=set(),
        gather_all_responses=True,
        result_wait_queues={},
        disagg=SimpleNamespace(forget_request=lambda rid: None),
        dist=SimpleNamespace(rank=0),
        peft=peft,
    )  # (`peft`: the test's handle on it)
    for name in ("_free_held_request_extras", "_free_request_resources", "_do_terminate_request"):
        setattr(ex, name, getattr(py_executor.PyExecutor, name).__get__(ex))
    return ex, seq, kv, spec, draft


def receive(seq: SeqSlotManager, req) -> None:
    """A completed receive: _prepare_disagg_gen_transmission_complete's SeqSlotManager.prepare_resources."""
    seq.prepare_resources(SimpleNamespace(all_requests=lambda: [req]))


def test_held_requests_give_their_sequence_slots_back_at_their_hold():
    from tensorrt_llm._torch.pyexecutor import py_executor

    ex, seq, kv, spec, draft = executor(slots=2, pool=Holder())
    first = [request(1), request(2)]
    for r in first:
        receive(seq, r)
        py_executor.PyExecutor._terminate_request(ex, r)  # decode end: held by the pool
    peft = ex.peft
    assert kv.freed == [] and spec.freed == draft.freed == peft.freed == [
        1,
        2,
    ]  # only its pages stay
    later = request(3)
    receive(seq, later)  # its slot is one a held request gave back: no NoFreeSlotsError
    assert later.seq_slot is not None
    for r in first:
        py_executor.PyExecutor._terminate_request(
            ex, r
        )  # the pool releases it: its pages alone go now
    assert kv.freed == [1, 2] and spec.freed == draft.freed == peft.freed == [1, 2]  # nothing twice
    receive(seq, request(4))  # (one slot each: 3 and 4 hold the two)


def test_without_the_hold_s_release_held_requests_exhaust_the_slots():
    """The behaviour before the fix, as the executor had it: a held request skipped every free_resources -- the next
    completed receive finds no slot (rank 2 raised NoFreeSlotsError and every rank was killed)."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    ex, seq, kv, spec, _ = executor(slots=2, pool=Holder())
    ex._free_held_request_extras = lambda request: None  # the old path
    for r in (request(1), request(2)):
        receive(seq, r)
        py_executor.PyExecutor._terminate_request(ex, r)
    with pytest.raises(NoFreeSlotsError):
        receive(seq, request(3))


def test_a_drafter_that_is_the_kv_cache_manager_is_left_to_the_release():
    from tensorrt_llm._torch.pyexecutor import py_executor

    ex, seq, kv, spec, _ = executor(slots=1, pool=Holder())
    ex.resource_manager.resource_managers[ResourceManagerType.DRAFT_KV_CACHE_MANAGER] = (
        kv  # one manager, shared
    )
    r = request(1)
    receive(seq, r)
    py_executor.PyExecutor._terminate_request(ex, r)
    assert kv.freed == [] and spec.freed == [1]  # the shared manager keeps the pages
    py_executor.PyExecutor._terminate_request(ex, r)
    assert kv.freed == [1]  # once, at the release


def test_without_a_pool_a_request_is_freed_as_before():
    from tensorrt_llm._torch.pyexecutor import py_executor

    ex, seq, kv, spec, draft = executor(slots=1)
    r = request(1)
    receive(seq, r)
    py_executor.PyExecutor._terminate_request(ex, r)
    assert kv.freed == spec.freed == draft.freed == [1]
    receive(seq, request(2))


# ---------------------------------------------------------------------------------------------------------------
# the pool: pull holds give back their windows and slots; the counters


def held_world(world, rid: int, **kw):
    """A world whose movers hold every pull and landing (the chain stays held), and request `rid` (8 blocks, a short
    decode) taken at its end, a few ticks later: its post-hold releases are due."""
    w = world(
        pages_per_step=4,
        lead_s=0.0,
        partial_release=True,
        window_release=True,
        win_slots=8,
        win_pages=2,
        **kw,
    )
    for mover in w.movers.values():
        mover.hold = True
    req = w.request(rid, blocks=8, max_new=1)
    w.receive(req)
    w.step(1)
    assert not w.terminate(req)  # held for its pull
    w.step(gs.RELEASE_AFTER_TICKS + 1)
    return w, req, w.pool._held[rid]


@pytest.mark.parametrize("writeback", ["pull", "pull_lazy"])
def test_a_pull_hold_gives_back_its_windows_and_index_slot_and_keeps_its_listed_pages(
    world, writeback
):
    w, req, held = held_world(world, 41, writeback=writeback, release_window=True)
    c = w.pool.counts
    assert c["held_index_slots_released"] == 1 and sum(w.pool._window_released.values()) > 0
    assert held.windows is None and w.pool.stats()["held"]["requests_peak"] == 1
    fa = np.asarray(held.cache.get_base_page_indices(FA))
    assert (fa[: held.blocks] >= 0).all()  # its prompt chain's pages stay until they land
    assert not (
        np.asarray(held.cache.get_base_page_indices(WIN)) >= 0
    ).any()  # its window pages went back


def row_burst(world, seed: int) -> dict:
    """A burst of finished chains held at once with the IndexMapper nearly full (seed: its size, more than a step's
    MAX_RELEASES, the chains' lengths, the live requests beside it). At the step their post-hold releases come due a
    wave of receives asks for every row the live requests leave -- one with no row waits (KVCacheManagerV2.
    _create_kv_cache refuses then; the receive retries at the next step). Returns the counts."""
    rng = random.Random(seed)
    burst = rng.randint(gs.MAX_RELEASES + 1, 2 * gs.MAX_RELEASES)
    live = rng.randint(1, 3)
    rows = burst + live + rng.randint(0, 2)
    w = world(
        writeback="pull",
        pages_per_step=4,
        lead_s=0.0,
        partial_release=True,
        window_release=True,
        release_window=True,
        win_slots=8 * rows,
        win_pages=2,
        slots=12 * 2 * rows,
        index_rows=rows,
    )
    for mover in w.movers.values():
        mover.hold = True  # every pull held: the burst's chains stay held
    for i in range(live):
        w.receive(
            w.request(500 + i, blocks=2, max_new=10_000)
        )  # decoding throughout: their rows stay
    held = [w.request(600 + i, blocks=rng.randint(1, 4), max_new=1) for i in range(burst)]
    for req in held:
        w.receive(req)
    w.step(1)
    for req in held:
        assert not w.terminate(req)  # held for its pull
    for _ in range(gs.RELEASE_AFTER_TICKS + 2):  # up to the step their releases come due
        w.step(1)
        if w.pool.counts.get("held_index_slots_released"):
            break
    released = w.pool.counts.get("held_index_slots_released", 0)
    waits = 0
    for i in range(rows - live):  # the wave
        if not w.kvms[0]._free_rows:
            waits += 1  # no row: _create_kv_cache's refusal, the receive waits
            continue
        w.receive(w.request(700 + i, blocks=1, max_new=10_000))
    return {
        "burst": burst,
        "rows": rows,
        "live": live,
        "released_in_the_due_step": released,
        "waits": waits,
    }


@pytest.mark.parametrize("seed", range(8))
def test_a_burst_of_held_chains_with_the_index_mapper_nearly_full_leaves_no_receive_waiting(
    world, seed
):
    """Every held chain's row goes back in the step it comes due, however many: the wave finds a row for each."""
    got = row_burst(world, seed)
    assert got["released_in_the_due_step"] == got["burst"] and got["waits"] == 0, got


def test_with_the_slots_under_the_step_s_cap_again_the_burst_leaves_receives_waiting_on_every_seed(
    world, monkeypatch
):
    """The ablation (the rows released only with the windows: MAX_RELEASES a step, as before): on all eight seeds the
    wave finds the burst's rows past the cap still held and a receive waits."""
    monkeypatch.setattr(gs.GenPool, "_post_hold_slots", lambda self, busy: None)
    runs = [row_burst(world, seed) for seed in range(8)]
    missed = [i for i, got in enumerate(runs) if not got["waits"]]
    assert not missed, f"no receive waited on seeds {missed}: {runs}"
    assert all(got["released_in_the_due_step"] == gs.MAX_RELEASES for got in runs), runs


@pytest.mark.parametrize("writeback", ["pull", "pull_lazy"])
def test_the_stats_line_says_whether_held_windows_go_back_in_every_mode(world, writeback):
    w, req, held = held_world(world, 45, writeback=writeback, release_window=True)
    line = w.pool.stats()["window_release"]
    assert line["on"] is True and line["ok"] is True and sum(line["pages"].values()) > 0
    off = world(pages_per_step=4, lead_s=0.0)  # d2h
    assert off.pool.stats()["window_release"] == {"on": False, "ok": False, "pages": {}}


@pytest.mark.parametrize("writeback", ["pull", "pull_lazy"])
def test_in_pull_modes_a_rank_copies_only_what_a_plan_gave_it(world, writeback):
    """With pull and pull_lazy a generation rank starts no D2H of its own -- every task it
    copies is one a precopy_plan answer gave it (GenPool makes tasks nowhere else). The movers pull here (held: their
    pulls never land) and the rank asks, holds and copies exactly what the directory planned: nothing, while its
    segments are the movers' to pull."""
    w, req, held = held_world(world, 44, writeback=writeback)
    w.step(60)
    answers = [m for d, m in w.router.log if d == "gen0" and m.get("op") == "precopy_plan"]
    planned = sum(len(m.get("tasks") or ()) for m in answers)
    assert w.clients[0].ops("precopy_plan") and w.pool.counts.get("tasks", 0) == planned
    if planned == 0:
        assert w.copiers[0].stats["submits"] == 0 and w.pool.holds_pages()


def test_a_d2h_hold_keeps_its_windows_and_slot_as_before(world):
    w = world(
        pages_per_step=4,
        lead_s=0.0,
        window_release=True,
        release_window=True,
        win_slots=8,
        win_pages=2,
    )
    req = w.request(42, blocks=8, max_new=1)
    w.receive(req)
    w.step(1)
    assert not w.terminate(req)
    w.step(gs.RELEASE_AFTER_TICKS + 1)
    assert "held_index_slots_released" not in w.pool.counts and not w.pool.release_window


def test_gen_init_holds_are_counted_with_the_held_pages_they_waited_on(world):
    w, req, held = held_world(
        world, 43, writeback="pull"
    )  # its window pages kept: no RELEASE_WINDOW_ENV
    pool = w.pool
    pool.note_gen_init_hold(
        f"pool group {WIN_PG}: 3 free pages < 2 for the request + 2 reserved for 1 request(s)"
    )
    pool.note_gen_init_hold(f"pool group {pool.groups.fa}: 0 free pages < 9 for the request")
    pool.note_gen_init_hold("no pool group named")
    c = pool.counts
    assert (
        c["gen_init_holds"] == 3
        and c["gen_init_holds_held_windows"] == 1
        and c["gen_init_holds_held_fa"] == 1
    )
    assert pool.stats()["held"]["requests"] == 1 and pool.stats()["held"]["requests_peak"] == 1


@pytest.mark.parametrize(
    "value, pull, pull_lazy, d2h",
    [(None, True, True, False), ("0", False, False, False), ("1", True, True, True)],
)
def test_window_release_is_on_by_default_in_pull_and_pull_lazy_and_off_in_d2h(
    monkeypatch, value, pull, pull_lazy, d2h
):
    """RELEASE_WINDOW_ENV defaults on with the pull write-backs, 0 turns it off; d2h stays
    off unless 1 (and its holds release no window either way: GenPool gives d2h no post-hold release)."""
    if value is None:
        monkeypatch.delenv(gs.RELEASE_WINDOW_ENV, raising=False)
    else:
        monkeypatch.setenv(gs.RELEASE_WINDOW_ENV, value)
    assert [gs.release_window_on(mode) for mode in ("pull", "pull_lazy", "d2h")] == [
        pull,
        pull_lazy,
        d2h,
    ]


def test_with_the_pool_off_no_generation_pool_is_made_whatever_the_window_switch(monkeypatch):
    """Pool off: create_for_executor returns before reading anything of the pool's (the executor as without it)."""
    monkeypatch.setenv("TRTLLM_KV_POOL", "off")
    for value in (None, "0", "1"):
        if value is None:
            monkeypatch.delenv(gs.RELEASE_WINDOW_ENV, raising=False)
        else:
            monkeypatch.setenv(gs.RELEASE_WINDOW_ENV, value)
        assert gs.create_for_executor(SimpleNamespace()) is None


def test_the_gen_hello_carries_the_full_attention_pool_s_pages():
    """The directory's hold budget (10 % of the rank's full-attention pool): `fa_pool_pages` in the hello, the pages of
    that pool group -- one a block, as gen_end's lists count them."""
    # (the function's text by its name in the file now, not by the line the imported module saw it at: inspect
    # reads the file again, and a file changed since the import put another line under that number)
    with open(gs.__file__) as f:
        text = f.read()
    node = next(
        n
        for n in ast.parse(text).body
        if isinstance(n, ast.FunctionDef) and n.name == "create_for_executor"
    )
    src = ast.get_source_segment(text, node)
    assert 'hello["fa_pool_pages"] = fa_slots' in src
    assert src.index('hello["fa_pool_pages"]') < src.index(
        "GenDirectory.connect("
    )  # in the hello it sends


# ---------------------------------------------------------------------------------------------------------------
# the copy thread's device


class DeviceCudart(FakeCudart):
    """FakeCudart with a current device per thread (0 in a new thread, as the CUDA runtime has it): an event made on
    any device but `own` -- the rank's GPU -- needs a new context on a GPU another rank filled, and fails with
    cudaErrorMemoryAllocation (as seen on ranks 1-3)."""

    class cudaError_t(FakeCudart.cudaError_t):
        cudaErrorMemoryAllocation = 2

    def __init__(self, stream, own: int):
        super().__init__(stream)
        self.own = int(own)
        self._tls = threading.local()

    def cudaSetDevice(self, device):
        self._tls.device = int(device)
        return (self.cudaError_t.cudaSuccess,)

    def current(self) -> int:
        return getattr(self._tls, "device", 0)

    def cudaEventCreateWithFlags(self, flags):
        if self.current() != self.own:
            self._call("create")
            return self.cudaError_t.cudaErrorMemoryAllocation, None
        return super().cudaEventCreateWithFlags(flags)


class TorchCuda:
    """torch.cuda's set_device, per thread, as a stand-in: it sets the runtime's current device of the thread."""

    def __init__(self, runtime: DeviceCudart):
        self.runtime = runtime
        self.calls = []

    def set_device(self, device):
        self.calls.append((threading.current_thread().name, int(device)))
        self.runtime.cudaSetDevice(int(device))


def copy_once(on_thread, rank_device: int = 3):
    """A threaded D2HPush whose copier's events are the real CudaEvents over DeviceCudart: one batch; what the pool
    heard ("ran" / "failed")."""
    stream = StreamOrderedCopies()
    rt = DeviceCudart(stream, own=rank_device)
    events = kr.CudaEvents(runtime=rt)
    copier = kr.BatchCopier(1, engine=stream, events=events, batch_pages=64, max_inflight=2)
    heard = []

    class Pool:
        def _pieces_ran(self, pieces):
            heard.append("ran")

        def _pieces_failed(self, pieces, exc, drained=True, fatal=None):
            heard.append(("failed", str(exc), gs.fatal_copy_error(exc) if fatal is None else fatal))

        def _pieces_unissued(self, pieces):
            heard.append("unissued")

    path = gs.D2HPush(
        copier,
        None,
        SimpleNamespace(copies_per_page=1),
        name="kvpool-gen-copy-3",
        on_thread=None if on_thread is None else (lambda: on_thread(rt)),
        sync=lambda: stream.wait(len(stream.issued)),
    )
    path.start(Pool())
    src, dst = (
        ctypes.create_string_buffer(b"\x5a" * 128, 128),
        ctypes.create_string_buffer(128),
    )  # the stream copies
    task = SimpleNamespace(
        dsts=ctypes.addressof(dst) + np.arange(2, dtype=np.int64) * 64,
        srcs=ctypes.addressof(src) + np.arange(2, dtype=np.int64) * 64,
        sizes=np.full(2, 64, dtype=np.int64),
    )
    path.submit([(task, 0, 2)])
    deadline = time.monotonic() + 5.0
    while not heard:
        assert time.monotonic() < deadline, "the copy thread did not answer"
        time.sleep(0.001)
    path.close(time.monotonic() + 5.0)
    if heard == ["ran"]:
        assert dst.raw == src.raw  # its copies ran into the destination
    return heard, rt


def test_a_copy_thread_left_on_device_0_cannot_make_its_event_and_one_bound_to_its_gpu_copies():
    heard, rt = copy_once(None)
    ((what, why, fatal),) = heard  # unbound: its event goes to device 0 -- another rank's full GPU
    assert what == "failed" and "cudaEventCreateWithFlags failed" in why and fatal
    torch_cuda = []

    def bind(rt):
        tc = TorchCuda(rt)
        torch_cuda.append(tc)
        gs.bind_thread_device(3, torch_cuda=tc, runtime=rt)

    heard, rt = copy_once(bind)
    assert (
        heard == ["ran"] and rt.calls.get("create") == 1
    )  # bound: its event made on its GPU, the batch ran
    assert torch_cuda[0].calls == [
        ("kvpool-gen-copy-3", 3)
    ]  # torch's device set on the copy thread itself


def test_bind_thread_device_raises_when_the_runtime_refuses_the_device():
    class Refusing(DeviceCudart):
        def cudaSetDevice(self, device):
            return (101,)  # cudaErrorInvalidDevice

    rt = Refusing(None, own=3)
    with pytest.raises(RuntimeError, match=r"cudaSetDevice\(3\) failed: 101"):
        gs.bind_thread_device(3, torch_cuda=SimpleNamespace(set_device=lambda d: None), runtime=rt)
