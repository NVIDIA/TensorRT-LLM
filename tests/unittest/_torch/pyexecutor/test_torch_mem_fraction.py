# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The PyTorch memory cap leaves up to 1 GiB, or the model's declared margin, to the driver."""

import pytest

from tensorrt_llm._torch.pyexecutor import _util
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks, runtime_hooks_of

pytestmark = pytest.mark.cpu_only

GiB = 1024**3
MiB = 1024**2


def _torch_cap(
    monkeypatch, *, mem_free, mem_reserved, mem_total=80 * GiB, margin=None, min_bytes=None
):
    fractions = []
    monkeypatch.setattr(_util.torch.cuda, "set_per_process_memory_fraction", fractions.append)
    monkeypatch.setattr(_util.torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(_util.torch.cuda, "memory_reserved", lambda: mem_reserved)
    monkeypatch.setattr(_util.torch.cuda, "mem_get_info", lambda: (mem_free, mem_total))
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    returned = _util._adjust_torch_mem_fraction(margin, min_bytes)

    assert fractions[0] == 1.0
    assert returned == pytest.approx(fractions[-1])
    return fractions[-1] * mem_total


@pytest.mark.parametrize("mem_reserved", [0, 3 * GiB])
def test_torch_cap_leaves_one_gib_outside(monkeypatch, mem_reserved):
    cap = _torch_cap(monkeypatch, mem_free=20 * GiB, mem_reserved=mem_reserved)

    assert cap == pytest.approx(20 * GiB + mem_reserved - GiB)


@pytest.mark.parametrize("mem_free", [512 * MiB, 0])
@pytest.mark.parametrize("mem_reserved", [0, 3 * GiB])
def test_torch_cap_never_drops_below_reserved_memory(monkeypatch, mem_free, mem_reserved):
    # Less than 1 GiB is left after the final KV cache and CUDA graphs: the
    # margin takes what is free, and the cap stays at what PyTorch holds.
    cap = _torch_cap(monkeypatch, mem_free=mem_free, mem_reserved=mem_reserved)

    assert cap == pytest.approx(mem_reserved)


@pytest.mark.parametrize(
    "min_bytes, expected",
    [
        pytest.param(10 * GiB, 11 * GiB, id="covered"),
        pytest.param(11 * GiB + 512 * MiB, 11 * GiB + 512 * MiB, id="uses_the_margin"),
        pytest.param(14 * GiB, 12 * GiB, id="stops_at_free_memory"),
    ],
)
def test_torch_cap_covers_the_profiled_peak(monkeypatch, min_bytes, expected):
    cap = _torch_cap(monkeypatch, mem_free=2 * GiB, mem_reserved=10 * GiB, min_bytes=min_bytes)

    assert cap == pytest.approx(expected)


class _DeclaresMargin:
    runtime_hooks = RuntimeHooks(torch_mem_safety_margin=4 * GiB)


class _DeclaresNothing:
    pass


def test_model_declares_its_margin_on_the_class():
    # The executor creator reads the margin from the model it holds.
    assert runtime_hooks_of(_DeclaresMargin()).torch_mem_safety_margin == 4 * GiB
    assert runtime_hooks_of(_DeclaresNothing()).torch_mem_safety_margin is None


@pytest.mark.parametrize("mem_reserved", [0, 3 * GiB])
def test_declared_margin_replaces_the_default(monkeypatch, mem_reserved):
    cap = _torch_cap(monkeypatch, mem_free=20 * GiB, mem_reserved=mem_reserved, margin=4 * GiB)

    assert cap == pytest.approx(20 * GiB + mem_reserved - 4 * GiB)


@pytest.mark.parametrize("mem_free", [3 * GiB, 0])
def test_declared_margin_is_clamped_to_free_memory(monkeypatch, mem_free):
    cap = _torch_cap(monkeypatch, mem_free=mem_free, mem_reserved=2 * GiB, margin=4 * GiB)

    assert cap == pytest.approx(2 * GiB)


def _make_shutdown_executor(py_executor_mod, *, device_id: int, own_fraction: float | None):
    from unittest.mock import MagicMock

    executor = object.__new__(py_executor_mod.PyExecutor)
    executor._closed = False
    executor._resources_released = True
    executor._terminal_model_engines = ()
    executor.device_id = device_id
    executor.model_engine = MagicMock()
    executor.draft_model_engine = None
    executor.register_torch_mem_fraction(own_fraction)
    return executor


@pytest.mark.parametrize(
    ("is_available", "is_initialized", "own_fraction", "current_fraction", "expected"),
    [
        (True, True, 0.75, 0.75, [(1.0, 2)]),
        (True, True, 0.75, 0.60, []),
        (True, True, None, 0.75, []),
        (False, False, 0.75, 0.75, []),
        (True, False, 0.75, 0.75, []),
    ],
)
def test_py_executor_shutdown_restores_torch_memory_fraction(
    monkeypatch, is_available, is_initialized, own_fraction, current_fraction, expected
):
    """PyExecutor.shutdown restores the cap on its device only when its own cap is still active."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

    monkeypatch.setattr(py_executor_mod, "_ACTIVE_TORCH_MEM_FRACTIONS", {})
    calls = []
    queried_devices = []
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_available", lambda: is_available)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_initialized", lambda: is_initialized)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        py_executor_mod.torch.cuda,
        "get_per_process_memory_fraction",
        lambda device=None: (queried_devices.append(device), current_fraction)[1],
    )
    monkeypatch.setattr(
        py_executor_mod.torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: calls.append((fraction, device)),
    )

    executor = _make_shutdown_executor(py_executor_mod, device_id=2, own_fraction=own_fraction)
    executor.shutdown()

    assert executor._closed is True
    assert calls == expected
    if is_available and is_initialized and own_fraction is not None:
        assert queried_devices == [2]
    else:
        assert queried_devices == []
    assert py_executor_mod._ACTIVE_TORCH_MEM_FRACTIONS == {}


@pytest.mark.parametrize(
    ("cap_a", "cap_b", "shutdown_order", "expected_after_first"),
    [
        (0.75, 0.60, ("a", "b"), 0.60),
        (0.75, 0.60, ("b", "a"), 0.75),
        (0.75, 0.75, ("a", "b"), 0.75),
        (0.75, 0.75, ("b", "a"), 0.75),
    ],
)
def test_py_executor_shutdown_tracks_multiple_live_owners_per_device(
    monkeypatch, cap_a, cap_b, shutdown_order, expected_after_first
):
    """Shared-device executors preserve remaining owners' caps and reset to 1.0 only after the last."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

    monkeypatch.setattr(py_executor_mod, "_ACTIVE_TORCH_MEM_FRACTIONS", {})
    device_caps = {2: 1.0}
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        py_executor_mod.torch.cuda,
        "get_per_process_memory_fraction",
        lambda device=None: device_caps[device],
    )

    def _set_cap(fraction, device=None):
        device_caps[device] = fraction

    monkeypatch.setattr(py_executor_mod.torch.cuda, "set_per_process_memory_fraction", _set_cap)

    device_caps[2] = cap_a
    exec_a = _make_shutdown_executor(py_executor_mod, device_id=2, own_fraction=cap_a)
    device_caps[2] = cap_b
    exec_b = _make_shutdown_executor(py_executor_mod, device_id=2, own_fraction=cap_b)
    executors = {"a": exec_a, "b": exec_b}

    executors[shutdown_order[0]].shutdown()
    assert device_caps[2] == pytest.approx(expected_after_first)

    executors[shutdown_order[1]].shutdown()
    assert device_caps[2] == pytest.approx(1.0)
    assert py_executor_mod._ACTIVE_TORCH_MEM_FRACTIONS == {}


def test_py_executor_shutdown_selects_tightest_remaining_cap_among_three_owners(monkeypatch):
    """With three live owners on a device, shutdown restores the minimum remaining cap."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

    monkeypatch.setattr(py_executor_mod, "_ACTIVE_TORCH_MEM_FRACTIONS", {})
    device_caps = {2: 1.0}
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        py_executor_mod.torch.cuda,
        "get_per_process_memory_fraction",
        lambda device=None: device_caps[device],
    )
    monkeypatch.setattr(
        py_executor_mod.torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: device_caps.__setitem__(device, fraction),
    )

    device_caps[2] = 0.75
    exec_a = _make_shutdown_executor(py_executor_mod, device_id=2, own_fraction=0.75)
    device_caps[2] = 0.60
    exec_b = _make_shutdown_executor(py_executor_mod, device_id=2, own_fraction=0.60)
    device_caps[2] = 0.70
    exec_c = _make_shutdown_executor(py_executor_mod, device_id=2, own_fraction=0.70)

    exec_c.shutdown()
    assert device_caps[2] == pytest.approx(0.60)

    exec_a.shutdown()
    assert device_caps[2] == pytest.approx(0.60)

    exec_b.shutdown()
    assert device_caps[2] == pytest.approx(1.0)
    assert py_executor_mod._ACTIVE_TORCH_MEM_FRACTIONS == {}


def test_py_executor_shutdown_continues_if_memory_fraction_query_fails(monkeypatch):
    """A CUDA error while resetting the memory cap must not block shutdown completion."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

    monkeypatch.setattr(py_executor_mod, "_ACTIVE_TORCH_MEM_FRACTIONS", {})
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "synchronize", lambda: None)

    def _raise_cuda_error(_device=None):
        raise RuntimeError("CUDA context lost")

    monkeypatch.setattr(
        py_executor_mod.torch.cuda, "get_per_process_memory_fraction", _raise_cuda_error
    )

    executor = _make_shutdown_executor(py_executor_mod, device_id=0, own_fraction=0.75)
    executor.shutdown()

    assert executor._closed is True
    assert not hasattr(executor, "model_engine")
    assert py_executor_mod._ACTIVE_TORCH_MEM_FRACTIONS == {}


def test_raise_torch_mem_fraction_by_bytes_updates_two_owners_for_shutdown_handoff(monkeypatch):
    """Raising the PyTorch cap after KV borrow updates the borrower and later owners consistently."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

    monkeypatch.setattr(py_executor_mod, "_ACTIVE_TORCH_MEM_FRACTIONS", {})
    device_caps = {1: 1.0}
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        py_executor_mod.torch.cuda, "mem_get_info", lambda device=None: (10 * GiB, 80 * GiB)
    )
    monkeypatch.setattr(
        py_executor_mod.torch.cuda,
        "get_per_process_memory_fraction",
        lambda device=None: device_caps[device],
    )
    monkeypatch.setattr(
        py_executor_mod.torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device=None: device_caps.__setitem__(device, fraction),
    )

    device_caps[1] = 0.70
    exec_a = _make_shutdown_executor(py_executor_mod, device_id=1, own_fraction=0.70)
    device_caps[1] = 0.60
    exec_b = _make_shutdown_executor(py_executor_mod, device_id=1, own_fraction=0.60)

    # Executor A frees 8 GiB (+0.10 of 80 GiB) from its KV cache: the active device cap
    # rises from 0.60 to 0.70, A's recorded cap rises to 0.80, and later owner B rises to 0.70.
    exec_a.raise_torch_mem_fraction_by_bytes(8 * GiB)
    assert device_caps[1] == pytest.approx(0.70)
    assert exec_a._torch_mem_fraction == pytest.approx(0.80)
    assert exec_b._torch_mem_fraction == pytest.approx(0.70)

    # Shutting down B hands off cleanly to A's raised cap (0.80); shutting down A restores 1.0.
    exec_b.shutdown()
    assert device_caps[1] == pytest.approx(0.80)
    exec_a.shutdown()
    assert device_caps[1] == pytest.approx(1.0)
    assert py_executor_mod._ACTIVE_TORCH_MEM_FRACTIONS == {}
