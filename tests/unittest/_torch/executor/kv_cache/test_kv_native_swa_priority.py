# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native SWA endpoint priority (TRTLLM_KV_NATIVE_SWA_PRIORITY=1, default off).

The bindings' `SwaEndpointPriority` replaces the Python `_swa_endpoint_priority` closure the C++ manager called, with
the GIL, for every new page. It must give every page the same priority, so eviction and every block ID are unchanged:

1. formula: `evaluate` equals the Python closure for random prompts, rewinds, windows, sinks, fork and branch points
   (and 35 for a life cycle without a window), exhaustively over ordinals;
2. cells: the fork / branch cells the manager writes mirror into the native object, and a session-lease retarget
   gives the Python takeover closure's values (no fork, no branch, new prompt);
3. real manager: the same prompts through a real core with the Python closure and with the native object give the
   same (ordinal, life cycle, priority) for every page in the same order, the same page indices, and the same
   eviction under bounded pressure; a mock FAIL (a native object with a wrong rewind) differs;
4. wiring: with the knob the manager passes the native object (fork / branch cells, lease cell), without it the
   closure; with the knob on bindings without the class, construction refuses.
"""

import random
from unittest.mock import Mock

import pytest
import torch
from test_kvcm2_integration import TOKENS_PER_BLOCK

from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvm
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    BlockReusePolicy,
    KVCacheManagerV2,
    Role,
    _NativeBranchCell,
    _NativeForkCell,
    _swa_endpoint_priority,
    _SwaBranchCell,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    AttnLifeCycle,
    BufferConfig,
    CudaStream,
    GpuCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
    LayerId,
    ReuseScope,
    _introspection,
)

Native = kvm._native_swa_priority_class()
pytestmark = pytest.mark.skipif(Native is None, reason="bindings without SwaEndpointPriority")


def _python_value(prompt, tpb, rewind, fork, branch, ordinal, window, sinks):
    fork_cell = None if fork is None else [fork]
    branch_cell = None
    if branch is not False:
        branch_cell = _SwaBranchCell()
        branch_cell.point = branch
    fn = _swa_endpoint_priority(prompt, tpb, rewind, fork_cell, branch_cell)
    return fn(ordinal, AttnLifeCycle(window, sinks))


def _native_value(prompt, tpb, rewind, fork, branch, ordinal, window, sinks):
    native = Native(prompt, tpb, rewind, has_fork=fork is not None, has_branch=branch is not False)
    if fork is not None:
        native.fork_point = fork
    if branch is not False:
        native.branch_point = -1 if branch is None else branch
    return native.evaluate(ordinal, True, window, sinks)


@pytest.mark.cpu_only
@pytest.mark.parametrize("seed", range(6))
def test_native_formula_equals_the_python_closure(seed):
    rng = random.Random(f"nsp-{seed}")
    checked = 0
    for _ in range(60):
        tpb = rng.choice([4, 16, 32, 64])
        prompt = rng.randrange(0, 40000)
        rewind = rng.choice([0, tpb, 1024, rng.randrange(0, 4096)])
        window = rng.choice([None, tpb, 2 * tpb, 128, 2048, 4096, rng.randrange(1, 8192)])
        sinks = rng.choice([0, 0, 1, 2, 4])
        fork = rng.choice([None, 0, rng.randrange(0, prompt + 1)])
        branch = rng.choice([False, None, rng.randrange(0, prompt + 1) if prompt else 0])
        last = prompt // tpb + 4
        ordinals = sorted(
            {*range(0, min(last, 64)), *rng.sample(range(0, last + 1), k=min(last + 1, 200))}
        )
        for ordinal in ordinals:
            want = _python_value(prompt, tpb, rewind, fork, branch, ordinal, window, sinks)
            got = _native_value(prompt, tpb, rewind, fork, branch, ordinal, window, sinks)
            assert got == want, (
                seed,
                tpb,
                prompt,
                rewind,
                window,
                sinks,
                fork,
                branch,
                ordinal,
                got,
                want,
            )
            checked += 1
    assert checked > 2000
    # A life cycle that is not sliding-window attention: 35, as the closure (no window, or not an AttnLifeCycle).
    native = Native(1000, 32, 64)
    assert (
        native.evaluate(3, True, None, 0)
        == 35
        == _swa_endpoint_priority(1000, 32, 64)(3, AttnLifeCycle(None, 0))
    )
    assert (
        native.evaluate(3, False, None, 0)
        == 35
        == _swa_endpoint_priority(1000, 32, 64)(3, object())
    )


@pytest.mark.cpu_only
def test_cells_mirror_into_the_native_object_and_retarget_matches_the_takeover_closure():
    native = Native(40000, 32, 1024, has_fork=True, has_branch=True)
    fork, branch = _NativeForkCell(native), _NativeBranchCell(native)
    assert (
        fork == [0]
        and native.fork_point == 0
        and branch.point is None
        and native.branch_point is None
    )
    fork[0] = 12608
    branch.point = 20000
    assert native.fork_point == 12608 and native.branch_point == 20000
    python = _swa_endpoint_priority(
        40000, 32, 1024, fork, branch
    )  # the same cells drive the closure
    for ordinal in range(0, 1300, 7):
        for window in (2048, 4096, None):
            assert native.evaluate(ordinal, True, window, 0) == python(
                ordinal, AttnLifeCycle(window, 0)
            )
    branch.point = None
    assert native.branch_point is None
    # Session-lease takeover: the Python path swaps in _swa_endpoint_priority(prompt_len, tpb, rewind).
    native.retarget(9000)
    takeover = _swa_endpoint_priority(9000, 32, 1024)
    assert native.prompt_length == 9000 and native.fork_point == 0 and native.branch_point is None
    for ordinal in range(0, 400):
        assert native.evaluate(ordinal, True, 2048, 1) == takeover(ordinal, AttnLifeCycle(2048, 1))


def _core(window_size):
    return KVCacheManager(
        KVCacheManagerConfig(
            tokens_per_block=TOKENS_PER_BLOCK,
            # 64 pages: the 37-token prompt holds 10 pages in each of the two life cycles.
            cache_tiers=[GpuCacheTierConfig(quota=8 << 20)],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[
                        BufferConfig(role=Role.KEY, size=65536),
                        BufferConfig(role=Role.VALUE, size=65536),
                    ],
                    sliding_window_size=window_size,
                    num_sink_tokens=TOKENS_PER_BLOCK,
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(1),
                    buffers=[
                        BufferConfig(role=Role.KEY, size=65536),
                        BufferConfig(role=Role.VALUE, size=65536),
                    ],
                    sliding_window_size=None,
                ),
            ],
        )
    )


EXTRA_PINS = 2


def _run_real(kind, prompts, fork=None, branch=None, rewind=TOKENS_PER_BLOCK, native_rewind=None):
    """Commit and release `prompts` in order through a fresh core; returns (priorities per page, page indices,
    surviving SWA pages of every prompt and the pin count after EXTRA_PINS forced evictions)."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.cuda.init()
    torch.cuda.synchronize()
    window_size = 2 * TOKENS_PER_BLOCK
    core = _core(window_size)
    records, indices, pins = [], [], []
    stream = CudaStream(torch.cuda.current_stream().cuda_stream)
    try:
        for prompt in prompts:
            if kind == "python":
                fork_cell = None if fork is None else [0]
                branch_cell = None if branch is None else _SwaBranchCell()
                fn = _swa_endpoint_priority(
                    len(prompt), TOKENS_PER_BLOCK, rewind, fork_cell, branch_cell
                )

                def callback(ordinal, life_cycle, _fn=fn):
                    value = _fn(ordinal, life_cycle)
                    window = getattr(life_cycle, "window_size", None)
                    records.append(
                        (
                            ordinal,
                            -1 if window is None else window,
                            getattr(life_cycle, "num_sink_blocks", -1),
                            value,
                        )
                    )
                    return value
            else:
                native = Native(
                    len(prompt),
                    TOKENS_PER_BLOCK,
                    rewind if native_rewind is None else native_rewind,
                    has_fork=fork is not None,
                    has_branch=branch is not None,
                )
                native.set_trace(True)
                fork_cell = _NativeForkCell(native) if fork is not None else None
                branch_cell = _NativeBranchCell(native) if branch is not None else None
                callback = native
            cache = core.create_kv_cache(None, prompt, custom_priority_callback=callback)
            try:
                assert cache.resume(stream)
                if fork_cell is not None:
                    fork_cell[0] = fork  # set before any page, as _set_swa_fork_point does
                if branch_cell is not None:
                    branch_cell.point = branch
                assert cache.resize(len(prompt))
                uncommitted = prompt[cache.num_committed_tokens :]
                if uncommitted:
                    cache.commit(uncommitted)
                indices.append(
                    [
                        list(
                            cache.get_aggregated_page_indices(
                                core.get_layer_group_id(LayerId(layer))
                            )
                        )
                        for layer in (0, 1)
                    ]
                )
            finally:
                cache.close()
            torch.cuda.synchronize()
            if kind != "python":
                records.extend(tuple(row) for row in native.trace())
        swa_lc_id = _introspection.swa_life_cycle_ids(core)[0]

        def free_pages():
            return sum(stats.free for stats in core.get_storage_statistics())

        # Bounded pressure: pin one-block holds until no page is free, then EXTRA_PINS more, each of which must evict
        # (a pin takes a page per life cycle, so the count of pins is not the count of pages).
        extra = EXTRA_PINS
        while extra > 0:
            assert len(pins) < 1000
            if free_pages() == 0:
                extra -= 1
            pin = core.create_kv_cache()
            pins.append(pin)
            assert pin.resume(stream)
            assert pin.resize(TOKENS_PER_BLOCK)
        survivors = []
        for prompt in prompts:
            _, pages = _introspection.reuse_match_pages(core, ReuseScope(), prompt, swa_lc_id)
            survivors.append([page is not None for page in pages])
        survivors.append(len(pins))
    finally:
        for pin in pins:
            pin.close()
        core.shutdown()
    return records, indices, survivors


def _prompts():
    prompt = list(range(4 * TOKENS_PER_BLOCK))
    touch = prompt[:TOKENS_PER_BLOCK] + [1000 + i for i in range(TOKENS_PER_BLOCK)]
    longer = list(range(9 * TOKENS_PER_BLOCK + 1))
    return [prompt, touch, longer]


@pytest.mark.parametrize(
    "fork,branch",
    [
        (None, None),
        (3 * TOKENS_PER_BLOCK, None),
        (None, 2 * TOKENS_PER_BLOCK),
        (6 * TOKENS_PER_BLOCK, 5 * TOKENS_PER_BLOCK),
    ],
    ids=["plain", "fork", "branch", "fork+branch"],
)
def test_real_manager_same_page_priorities_indices_and_eviction(fork, branch):
    python = _run_real("python", _prompts(), fork, branch)
    native = _run_real("native", _prompts(), fork, branch)
    assert (
        python[0] and native[0] == python[0]
    )  # every page, same life cycle and priority, same order
    assert native[1] == python[1]  # same page indices for every prompt and layer group
    assert (
        native[2] == python[2]
    )  # same pages survive the forced evictions, after the same number of pins
    assert any(value == 70 for *_, value in python[0])
    # With intermediate (priority 0) SWA pages the pressure must reach them first; with a fork and a branch every
    # new SWA page of these prompts is an endpoint, so the full-attention pages (35) absorb it instead.
    intermediate = any(value == 0 for *_, value in python[0])
    if intermediate:
        assert not all(
            all(row) for row in python[2][:-1]
        )  # the pressure evicted at least one SWA page
    if fork is None and branch is None:
        assert intermediate


def test_mock_fail_a_wrong_native_policy_is_caught():
    """The comparison above must catch a native object that prices pages differently (rewind off by a block)."""
    python = _run_real("python", _prompts())
    wrong = _run_real("native", _prompts(), native_rewind=2 * TOKENS_PER_BLOCK)
    assert wrong[0] != python[0]


def _wiring_manager(native_on, *, fork=False, branch=False, leases=False):
    manager = object.__new__(KVCacheManagerV2)
    manager._swa_endpoint_rewind = 1024
    manager.block_reuse_policy = BlockReusePolicy.ALL_REUSABLE
    manager.enable_block_reuse = True
    manager.is_draft = False
    manager.tokens_per_block = 32
    manager.kv_cache_map = {}
    manager.index_mapper = Mock()
    manager.index_mapper.num_free_slots.return_value = 1
    manager.max_beam_width = 1
    manager.num_pools = 0
    manager.impl = Mock()
    manager.impl.create_kv_cache.return_value.beam_width = 1
    manager._native_swa_priority = Native if native_on else None
    manager._prio_rank = 0
    manager._swa_fork_anchor = fork
    manager._swa_retirer = Mock() if branch else None
    manager._session_leases = Mock() if leases else None
    manager._lease_cells = {}
    return manager


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "fork,branch,leases", [(False, False, False), (True, True, True), (True, False, True)]
)
def test_manager_passes_the_native_object_with_the_knob(monkeypatch, fork, branch, leases):
    monkeypatch.setattr(
        kvm.KVCacheManagerV2, "_set_swa_fork_point", lambda self, kv_cache, cell, length: None
    )
    manager = _wiring_manager(True, fork=fork, branch=branch, leases=leases)
    manager._create_kv_cache(7, None, None, is_dummy=False, expected_prompt_length=8192)
    callback = manager.impl.create_kv_cache.call_args.kwargs["custom_priority_callback"]
    assert isinstance(callback, Native) and callback.prompt_length == 8192
    python = _wiring_manager(False, fork=fork, branch=branch, leases=leases)
    python._create_kv_cache(7, None, None, is_dummy=False, expected_prompt_length=8192)
    if branch:
        request_id, cell = manager._swa_pending_branch
        assert request_id == 7 and isinstance(cell, _NativeBranchCell)
        cell.point = 4096
        python._swa_pending_branch[1].point = 4096  # the same branch point on the Python path
        assert callback.branch_point == 4096
    if leases:
        assert manager._lease_cells[7] == [callback]
    closure = python.impl.create_kv_cache.call_args.kwargs["custom_priority_callback"]
    assert callable(closure) and not isinstance(closure, Native)
    for ordinal in range(0, 300, 3):
        for window in (2048, None):
            assert callback.evaluate(ordinal, True, window, 0) == closure(
                ordinal, AttnLifeCycle(window, 0)
            )


@pytest.mark.cpu_only
def test_knob_reads_and_refuses_bindings_without_the_class(monkeypatch):
    manager = object.__new__(KVCacheManagerV2)
    manager.is_draft = True  # no stats thread from a test
    monkeypatch.delenv(kvm.NATIVE_SWA_PRIORITY_ENV, raising=False)
    monkeypatch.delenv(kvm.PRIO_CB_STATS_ENV, raising=False)
    manager._setup_priority_knobs()
    assert manager._native_swa_priority is None and manager._prio_cb_stats is False
    monkeypatch.setenv(kvm.NATIVE_SWA_PRIORITY_ENV, "1")
    manager._setup_priority_knobs()
    assert manager._native_swa_priority is Native
    monkeypatch.setattr(kvm, "_native_swa_priority_class", lambda: None)
    with pytest.raises(RuntimeError, match="SwaEndpointPriority"):
        manager._setup_priority_knobs()


@pytest.mark.cpu_only
def test_prio_cb_stats_counts_python_callbacks():
    stats = kvm._PrioStats()
    counted = stats.counted(_swa_endpoint_priority(8192, 32, 1024))
    values = [counted(o, AttnLifeCycle(2048, 0)) for o in range(50)]
    assert values == [
        _swa_endpoint_priority(8192, 32, 1024)(o, AttnLifeCycle(2048, 0)) for o in range(50)
    ]
    assert stats.calls == 50 and stats.body_ns > 0
    line = stats.summary("rank=0 pid=1")
    assert (
        line.startswith("KVCM2_PRIO rank=0 pid=1 window_s=")
        and " calls=50 " in line
        and stats.calls == 0
    )
