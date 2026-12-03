# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The PyTorch memory cap leaves up to 1 GiB, or the model's declared margin, to the driver."""

import pytest

from tensorrt_llm._torch.pyexecutor import _util
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks, runtime_hooks_of

pytestmark = pytest.mark.cpu_only

GiB = 1024**3
MiB = 1024**2


def _torch_cap(monkeypatch, *, mem_free, mem_reserved, mem_total=80 * GiB, margin=None):
    fractions = []
    monkeypatch.setattr(_util.torch.cuda, "set_per_process_memory_fraction", fractions.append)
    monkeypatch.setattr(_util.torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(_util.torch.cuda, "memory_reserved", lambda: mem_reserved)
    monkeypatch.setattr(_util.torch.cuda, "mem_get_info", lambda: (mem_free, mem_total))
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    returned = _util._adjust_torch_mem_fraction(margin)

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
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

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

    executor = object.__new__(py_executor_mod.PyExecutor)
    executor._closed = False
    executor._resources_released = True
    executor._terminal_model_engines = ()
    executor.device_id = 2
    executor._torch_mem_fraction = own_fraction
    executor.model_engine = MagicMock()
    executor.draft_model_engine = None

    executor.shutdown()

    assert executor._closed is True
    assert calls == expected
    if is_available and is_initialized and own_fraction is not None:
        assert queried_devices == [2]
    else:
        assert queried_devices == []


def test_py_executor_shutdown_continues_if_memory_fraction_query_fails(monkeypatch):
    """A CUDA error while resetting the memory cap must not block shutdown completion."""
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(py_executor_mod.torch.cuda, "synchronize", lambda: None)

    def _raise_cuda_error(_device=None):
        raise RuntimeError("CUDA context lost")

    monkeypatch.setattr(
        py_executor_mod.torch.cuda, "get_per_process_memory_fraction", _raise_cuda_error
    )

    executor = object.__new__(py_executor_mod.PyExecutor)
    executor._closed = False
    executor._resources_released = True
    executor._terminal_model_engines = ()
    executor.device_id = 0
    executor._torch_mem_fraction = 0.75
    executor.model_engine = MagicMock()
    executor.draft_model_engine = None

    executor.shutdown()

    assert executor._closed is True
    assert not hasattr(executor, "model_engine")
