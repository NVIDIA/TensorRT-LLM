# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

import pytest
import torch

from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.llmapi import serialization
from tensorrt_llm.llmapi.llm_args import CheckpointIOPolicy

pytestmark = pytest.mark.cpu_only


class TestClass:

    def __init__(self, name: str):
        self.name = name


@pytest.mark.parametrize("policy", list(CheckpointIOPolicy))
def test_checkpoint_enums_round_trip(policy: CheckpointIOPolicy) -> None:
    # Each CheckpointIOPolicy member, plus one CheckpointFormat member to check
    # that CheckpointFormat is an approved class too.
    payload = {
        "checkpoint_io_policy": policy,
        "checkpoint_format": CheckpointFormat.MISTRAL,
    }
    restored = serialization.loads(
        serialization.dumps(payload),
        approved_imports=serialization.BASE_EXAMPLE_CLASSES,
    )
    assert restored["checkpoint_io_policy"] is policy
    assert restored["checkpoint_format"] is CheckpointFormat.MISTRAL


def test_serialization_allowed_class():
    obj = TestClass("test")
    serialization.register_approved_class(TestClass)
    module = TestClass.__module__
    assert module in serialization.BASE_EXAMPLE_CLASSES
    assert "TestClass" in serialization.BASE_EXAMPLE_CLASSES[module]
    a = serialization.dumps(obj)
    b = serialization.loads(a,
                            approved_imports=serialization.BASE_EXAMPLE_CLASSES)
    assert type(obj) == type(b) and obj.name == b.name


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(
            __import__("tensorrt_llm.llmapi.llm_args",
                       fromlist=["MoeLoadBalancerConfig"
                                 ]).MoeLoadBalancerConfig(num_slots=8),
            id="standard",
        ),
        pytest.param(
            __import__(
                "tensorrt_llm.llmapi.llm_args",
                fromlist=["MoePerLayerDynamicLoadBalancerConfig"],
            ).MoePerLayerDynamicLoadBalancerConfig(num_slots=16),
            id="per-layer-dynamic",
        ),
        pytest.param(
            __import__(
                "tensorrt_llm.llmapi.llm_args",
                fromlist=["MoeAdaptiveLoadBalancerConfig"],
            ).MoeAdaptiveLoadBalancerConfig(num_slots=16),
            id="adaptive",
        ),
    ],
)
def test_moe_load_balancer_configs_use_restricted_serialization(config):
    restored = serialization.loads(
        serialization.dumps(config),
        approved_imports=serialization.BASE_EXAMPLE_CLASSES,
    )
    assert type(restored) is type(config)
    assert restored == config


def test_lora_config_uses_restricted_serialization():
    from tensorrt_llm.llmapi import LoraConfig

    config = LoraConfig(lora_dir=["/tmp/lora"])
    restored = serialization.loads(
        serialization.dumps(config),
        approved_imports=serialization.BASE_EXAMPLE_CLASSES,
    )
    assert type(restored) is LoraConfig
    assert restored == config


@pytest.mark.parametrize(
    "old_module, new_module, name",
    [
        (
            "tensorrt_llm.executor.postproc_worker",
            "tensorrt_llm.llmapi.engine_client.postproc_worker",
            "PostprocWorker.Input",
        ),
        (
            "tensorrt_llm.executor.result",
            "tensorrt_llm.llmapi.engine_client.result",
            "GenerationResult",
        ),
        (
            "tensorrt_llm.llmapi.mpi_session",
            "tensorrt_llm.executor.mpi_session",
            "RemoteTask",
        ),
        (
            "tensorrt_llm.llmapi.mpi_session",
            "tensorrt_llm.executor.mpi_session",
            "RemoteWorkerDeath",
        ),
    ],
)
def test_moved_classes_use_restricted_serialization(old_module: str,
                                                    new_module: str,
                                                    name: str) -> None:
    import re
    from importlib import import_module
    from operator import attrgetter

    expected = attrgetter(name)(import_module(new_module))
    approved = serialization.BASE_EXAMPLE_CLASSES

    # Protocol 4 GLOBAL references can contain a qualified class name.
    legacy_global = b"\x80\x04c" + f"{old_module}\n{name}\n.".encode("ascii")
    current_payload = serialization.dumps(expected)
    old_pattern = [f"^{re.escape(old_module)}$"]
    new_pattern = [f"^{re.escape(new_module)}$"]
    unmatched_pattern = [r"^tensorrt_llm\.nonexistent_module$"]
    assert serialization.loads(legacy_global,
                               approved_imports=approved) is expected
    assert serialization.loads(current_payload,
                               approved_imports=approved) is expected
    assert serialization.loads(legacy_global,
                               approved_module_patterns=old_pattern) is expected
    assert serialization.loads(legacy_global,
                               approved_module_patterns=new_pattern) is expected

    with pytest.raises(ValueError, match="is not allowed"):
        serialization.loads(legacy_global,
                            approved_imports={new_module: [name]})
    with pytest.raises(ValueError, match="is not allowed"):
        serialization.loads(legacy_global,
                            approved_module_patterns=unmatched_pattern)
    with pytest.raises(ValueError, match="is not allowed"):
        serialization.loads(legacy_global,
                            approved_imports=approved,
                            disallowed_imports={new_module: [name]})
    with pytest.raises(ValueError, match="is not allowed"):
        serialization.loads(current_payload,
                            approved_imports=approved,
                            disallowed_imports={old_module: [name]})
    with pytest.raises(ValueError, match="is not allowed"):
        serialization.loads(legacy_global,
                            approved_module_patterns=new_pattern,
                            disallowed_imports={old_module: [name]})


def _dumps_with_legacy_module(obj, new_module: str, old_module: str) -> bytes:
    """Pickle *obj* using protocol 4 while rewriting *new_module* globals to *old_module*."""
    import io
    import pickle

    if TYPE_CHECKING:
        from collections.abc import Callable

        # The stdlib stubs omit these hooks on the pure-Python pickler.
        class _PicklerBase(pickle._Pickler):
            save: Callable[[object], None]
            write: Callable[[bytes], object]
            memoize: Callable[[object], None]

            def save_global(self, obj: object, name: str | None = None) -> None:
                ...
    else:
        _PicklerBase = pickle._Pickler

    class _LegacyModulePickler(_PicklerBase):

        def save_global(self, obj, name=None):
            if getattr(obj, "__module__", None) == new_module:
                qualname = name or getattr(obj, "__qualname__", obj.__name__)
                self.save(old_module)
                self.save(qualname)
                self.write(pickle.STACK_GLOBAL)
                self.memoize(obj)
                return
            super().save_global(obj, name)

    buf = io.BytesIO()
    _LegacyModulePickler(buf, protocol=4).dump(obj)
    payload = buf.getvalue()
    assert old_module.encode("ascii") in payload
    assert new_module.encode("ascii") not in payload
    return payload


def test_moved_worker_message_instances_use_restricted_serialization() -> None:
    """Pre-move and current-path worker message instances load through restricted unpickling."""
    from tensorrt_llm.executor.mpi_session import RemoteTask, RemoteWorkerDeath
    from tensorrt_llm.executor.utils import ResponseWrapper
    from tensorrt_llm.executor.worker import worker_main
    from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker

    approved = serialization.BASE_EXAMPLE_CLASSES

    task = RemoteTask(
        task=worker_main,
        args=(1, "payload"),
        kwargs={"flag": True},
        sync=True,
        sys_path=("/app", ),
    )
    for payload in (
            _dumps_with_legacy_module(
                task,
                "tensorrt_llm.executor.mpi_session",
                "tensorrt_llm.llmapi.mpi_session",
            ),
            serialization.dumps(task),
    ):
        restored_task = serialization.loads(payload, approved_imports=approved)
        assert type(restored_task) is RemoteTask
        assert restored_task.task is worker_main
        assert restored_task.args == (1, "payload")
        assert restored_task.kwargs == {"flag": True}
        assert restored_task.sync is True
        assert restored_task.sys_path == ("/app", )

    death = RemoteWorkerDeath(exc_type="RuntimeError", message="worker crashed")
    for payload in (
            _dumps_with_legacy_module(
                death,
                "tensorrt_llm.executor.mpi_session",
                "tensorrt_llm.llmapi.mpi_session",
            ),
            serialization.dumps(death),
    ):
        restored_death = serialization.loads(payload, approved_imports=approved)
        assert type(restored_death) is RemoteWorkerDeath
        assert restored_death == death

    postproc_input = PostprocWorker.Input(
        rsp=ResponseWrapper(response=None),
        streaming=True,
    )
    for payload in (
            _dumps_with_legacy_module(
                postproc_input,
                "tensorrt_llm.llmapi.engine_client.postproc_worker",
                "tensorrt_llm.executor.postproc_worker",
            ),
            serialization.dumps(postproc_input),
    ):
        restored_input = serialization.loads(payload, approved_imports=approved)
        assert type(restored_input) is PostprocWorker.Input
        assert type(restored_input.rsp) is ResponseWrapper
        assert restored_input.rsp._response is None
        assert restored_input.streaming is True


def test_serialization_disallowed_class():
    obj = TestClass("test")
    a = serialization.dumps(obj)
    excep = None
    try:
        serialization.loads(a, approved_imports={})
    except Exception as e:
        excep = e
        print(excep)
    assert isinstance(excep, ValueError) and str(
        excep) == "Import llmapi.test_serialization | TestClass is not allowed"


def test_serialization_basic_object():
    obj = {"test": "test"}
    a = serialization.dumps(obj)
    b = serialization.loads(a,
                            approved_imports=serialization.BASE_EXAMPLE_CLASSES)
    assert obj == b


def test_serialization_complex_object_allowed_class():
    obj = torch.tensor([1, 2, 3])
    a = serialization.dumps(obj)
    b = serialization.loads(a,
                            approved_imports=serialization.BASE_EXAMPLE_CLASSES)
    assert torch.all(obj == b)


def test_serialization_complex_object_partially_allowed_class():
    obj = torch.tensor([1, 2, 3])
    a = serialization.dumps(obj)
    excep = None
    try:
        b = serialization.loads(a,
                                approved_imports={
                                    'torch._utils': ['_rebuild_tensor_v2'],
                                })
    except Exception as e:
        excep = e
    assert isinstance(excep, ValueError) and str(
        excep) == "Import torch.storage | _load_from_bytes is not allowed"


def test_serialization_complex_object_disallowed_class():
    obj = torch.tensor([1, 2, 3])
    a = serialization.dumps(obj)
    excep = None
    try:
        serialization.loads(a)
    except Exception as e:
        excep = e
    assert isinstance(excep, ValueError) and str(
        excep) == "Import torch._utils | _rebuild_tensor_v2 is not allowed"


def test_serialization_none_approved_imports_does_not_attribute_error() -> None:
    obj = torch.tensor([1, 2, 3])
    data = serialization.dumps(obj)
    with pytest.raises(ValueError, match="is not allowed"):
        serialization.loads(data, approved_imports=None)


def test_serialization_default_approved_imports_not_shared() -> None:
    import io

    u1 = serialization.Unpickler(io.BytesIO(b""))
    u2 = serialization.Unpickler(io.BytesIO(b""))
    assert u1.approved_imports is not u2.approved_imports
    u1.approved_imports["torch._utils"] = ["_rebuild_tensor_v2"]
    assert u2.approved_imports == {}


if __name__ == "__main__":
    test_serialization_allowed_class()
