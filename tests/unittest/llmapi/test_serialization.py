# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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
    ],
)
def test_moved_classes_use_restricted_serialization(old_module: str,
                                                    new_module: str,
                                                    name: str) -> None:
    from importlib import import_module
    from operator import attrgetter

    expected = attrgetter(name)(import_module(new_module))
    approved = serialization.BASE_EXAMPLE_CLASSES

    # Protocol 4 GLOBAL references can contain a qualified class name.
    legacy_global = b"\x80\x04c" + f"{old_module}\n{name}\n.".encode("ascii")
    assert serialization.loads(legacy_global,
                               approved_imports=approved) is expected
    assert serialization.loads(serialization.dumps(expected),
                               approved_imports=approved) is expected

    with pytest.raises(ValueError, match="is not allowed"):
        serialization.loads(legacy_global,
                            approved_imports={new_module: [name]})
    with pytest.raises(ValueError, match="is not allowed"):
        serialization.loads(legacy_global,
                            approved_imports=approved,
                            disallowed_imports={new_module: [name]})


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


if __name__ == "__main__":
    test_serialization_allowed_class()
