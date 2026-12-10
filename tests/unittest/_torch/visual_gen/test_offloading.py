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
"""Tests for visual generation module parameter offloading."""

from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from torch.multiprocessing.reductions import StorageWeakRef

from tensorrt_llm._torch.visual_gen.config import CpuOffloadConfig, VisualGenArgs
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3 import (
    COSMOS3_GENERATOR_OFFLOAD_COMPONENT,
    COSMOS3_REASONER_OFFLOAD_COMPONENT,
    COSMOS3_TEXT_GUARDRAIL_OFFLOAD_COMPONENT,
    COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT,
    Cosmos3OmniMoTPipeline,
)
from tensorrt_llm._torch.visual_gen.offloading import ModuleOffloadManager, OffloadPipeline
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._utils import prefer_pinned


class _ToyModule(nn.Module):
    def __init__(self, weight_value: float, bias_value: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((2, 2), weight_value))
        self.register_buffer("bias", torch.full((2,), bias_value))


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu_only),
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_component_replacement_preserves_aliases_strides_and_empty_buffers(device: str) -> None:
    class Aliases(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.matrix = nn.Parameter(torch.arange(81, dtype=torch.float32).reshape(9, 9))
            self.transpose = nn.Parameter(self.matrix.t())
            self.register_buffer("empty", torch.empty(0))
            self.register_buffer("tail", torch.tensor([5.0]))
            self.rebuild_tensor_metadata = {"matrix": {"param": self.matrix}}

    original = nn.Linear(2, 2, bias=False)
    replacement = Aliases()
    expected = {name: tensor.clone() for name, tensor in replacement.state_dict().items()}
    other = _ToyModule(weight_value=11.0, bias_value=13.0)
    pipeline = OffloadPipeline(
        ["encoder", "other"],
        {"encoder": original, "other": other},
        device,
        pin_memory=device == "cuda",
    )
    pipeline.initialize()
    try:
        with torch.inference_mode(), pipeline.replacing_component("encoder", replacement):
            if device == "cuda" and prefer_pinned():
                assert all(
                    view.is_pinned()
                    for view in pipeline.manager.layouts["encoder"].cpu_views
                    if view.numel()
                )
            for _ in range(2):
                with pipeline.context("encoder"):
                    for name, tensor in replacement.state_dict().items():
                        assert tensor.device.type == device
                        torch.testing.assert_close(tensor.cpu(), expected[name], rtol=0, atol=0)
                    assert replacement.matrix.data_ptr() == replacement.transpose.data_ptr()
                    assert replacement.transpose.stride() == (1, 9)
                    assert (
                        replacement.rebuild_tensor_metadata["matrix"]["param"] is replacement.matrix
                    )
                with pipeline.context("other"):
                    torch.testing.assert_close(other.weight.cpu(), torch.full((2, 2), 11.0))
    finally:
        pipeline.cleanup()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "failure",
    [
        "layout",
        "arena",
        "retry",
        "forward",
        "cleanup",
        "restage",
    ],
)
def test_component_replacement_failure_restores_existing_stage(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    original = nn.Embedding(20, 8)
    other = nn.Embedding(20, 8)
    pipeline = OffloadPipeline(
        ["encoder", "other"], {"encoder": original, "other": other}, "cpu", pin_memory=False
    )
    pipeline.initialize()
    inputs = torch.tensor([1, 2])
    expected = original(inputs).detach().clone()
    other_expected = other(inputs).detach().clone()
    replacement = nn.Embedding(16, 16)
    capacity = pipeline.manager.gpu_arena.numel()
    registration_hook = None
    allocations_available = True
    arenas = [(StorageWeakRef(pipeline.manager.gpu_arena.untyped_storage()), capacity)]
    if failure == "layout":
        replacement.weight = nn.Parameter(torch.ones(1).expand(16, 16))
    else:
        allocate = pipeline.manager._allocate_gpu_arena
        rejected_storage: StorageWeakRef | None = None

        def allocate_or_fail(num_bytes: int) -> torch.Tensor:
            nonlocal rejected_storage
            if not allocations_available:
                raise RuntimeError("arena temporarily unavailable")
            if failure == "restage":
                live_bytes = sum(size for storage, size in arenas if not storage.expired())
                if live_bytes + num_bytes > 1024:
                    raise RuntimeError("arena budget exceeded")
            if failure == "arena" and num_bytes > capacity:
                arena = allocate(num_bytes)
                rejected_storage = StorageWeakRef(arena.untyped_storage())
                raise RuntimeError("replacement arena failed")
            if rejected_storage is not None and not rejected_storage.expired():
                raise RuntimeError("rejected allocation is still live")
            arena = allocate(num_bytes)
            arenas.append((StorageWeakRef(arena.untyped_storage()), num_bytes))
            return arena

        monkeypatch.setattr(pipeline.manager, "_allocate_gpu_arena", allocate_or_fail)
    if failure == "retry":
        allocations_available = False
    if failure == "cleanup":

        def reject_candidate_cleanup(module: nn.Module, name: str, parameter: nn.Parameter) -> None:
            if module is replacement and pipeline.manager.active_stage_name == "encoder":
                raise RuntimeError("candidate cleanup failed")

        registration_hook = torch.nn.modules.module.register_module_parameter_registration_hook(
            reject_candidate_cleanup
        )

    def fail_forward() -> None:
        raise RuntimeError("candidate forward failed")

    message = {
        "layout": "overlapping or non-dense",
        "arena": "replacement arena failed",
        "retry": "arena temporarily unavailable",
        "forward": "candidate forward failed",
        "cleanup": "candidate cleanup failed",
        "restage": "index out of range",
    }[failure]
    try:
        with (
            pytest.raises((ValueError, RuntimeError, IndexError), match=message),
            pipeline.replacing_component("encoder", replacement),
        ):
            if failure not in {"forward", "cleanup", "restage"}:
                pytest.fail("An invalid replacement reached encoding")
            with pipeline.context("encoder"):
                if failure == "restage":
                    replacement(torch.tensor([16]))
                else:
                    fail_forward()
        allocations_available = True
        assert pipeline.components["encoder"] is original
        assert pipeline.manager.active_stage_name is None
        retained_error: Future[None] = Future()
        if failure == "restage":
            with patch.object(
                torch.Tensor, "as_strided", side_effect=RuntimeError("stage view interrupted")
            ):
                with pytest.raises(RuntimeError, match="stage view interrupted") as raised:
                    pipeline.context("encoder")
                retained_error.set_exception(raised.value)
        if failure == "retry":
            with (
                pytest.raises(RuntimeError, match="retry control rollback"),
                pipeline.replacing_component("encoder", replacement),
            ):
                with pipeline.context("encoder"):
                    raise RuntimeError("retry control rollback")
            assert pipeline.components["encoder"] is original
        with pipeline.context("other"):
            torch.testing.assert_close(other(inputs), other_expected, rtol=0, atol=0)
        with pipeline.context("encoder"):
            torch.testing.assert_close(original(inputs), expected, rtol=0, atol=0)
        if failure == "restage":
            assert retained_error.done()
            assert str(retained_error.exception()) == "stage view interrupted"
    finally:
        if registration_hook is not None:
            registration_hook.remove()
        pipeline.cleanup()


@pytest.mark.cpu_only
def test_component_replacement_setup_preserves_saved_error() -> None:
    original = nn.Linear(2, 2, bias=False)
    replacement = nn.Linear(2, 2, bias=False)
    pipeline = OffloadPipeline(["encoder"], {"encoder": original}, "cpu", pin_memory=False)
    pipeline.initialize()
    original_arena = pipeline.manager.gpu_arena
    inputs = torch.ones(1, 2)
    expected = original(inputs).detach().clone()

    def requests() -> Iterator[ValueError | str]:
        diagnostic = "caller diagnostic"
        try:
            raise ValueError("earlier request failed")
        except ValueError as error:
            yield error
        yield diagnostic

    stream = requests()
    saved_error = next(stream)
    assert isinstance(saved_error, ValueError)
    original_traceback = saved_error.__traceback__
    future: Future[None] = Future()
    future.set_exception(saved_error)

    def reject_registration(module: nn.Module, name: str, parameter: nn.Parameter) -> None:
        if module is replacement:
            future.result()

    hook = torch.nn.modules.module.register_module_parameter_registration_hook(reject_registration)
    try:
        with (
            pytest.raises(ValueError, match="earlier request failed"),
            pipeline.replacing_component("encoder", replacement),
        ):
            pytest.fail("An invalid replacement reached encoding")
        traceback = saved_error.__traceback__
        while traceback is not None and traceback is not original_traceback:
            assert traceback.tb_frame.f_code is not reject_registration.__code__
            traceback = traceback.tb_next
        assert traceback is original_traceback
        assert next(stream) == "caller diagnostic"
        assert pipeline.manager.gpu_arena is original_arena
        assert pipeline.components["encoder"] is original
        with pipeline.context("encoder"):
            torch.testing.assert_close(original(inputs), expected, rtol=0, atol=0)
    finally:
        hook.remove()
        stream.close()
        pipeline.cleanup()


class _AlignmentToyModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.prefix = nn.Parameter(torch.ones((1,), dtype=torch.bfloat16))
        self.alignment_sensitive = nn.Parameter(torch.ones((3,), dtype=torch.bfloat16))


class _ChannelsLast3dToyModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weight = torch.arange(2 * 3 * 4 * 5 * 6, dtype=torch.float32).reshape(2, 3, 4, 5, 6)
        self.weight = nn.Parameter(weight.contiguous(memory_format=torch.channels_last_3d))


class _OverlappingToyModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("broadcast", torch.zeros(1, 3).expand(4, 3))


class _NonDenseToyModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("strided", torch.zeros(4, 6)[:, ::2])


class _ToyTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = _ToyModule(weight_value=3.0, bias_value=30.0)

    @property
    def device(self):
        return next(self.parameters()).device


class _OffloadCudaGraphPipeline(BasePipeline):
    def _init_transformer(self) -> None:
        self.transformer = _ToyModule(weight_value=1.0, bias_value=10.0)

    def default_offload_stages(self) -> tuple[tuple[str, ...], ...]:
        return (("transformer",),)


class _CustomOffloadPipeline(BasePipeline):
    def _init_transformer(self) -> None:
        self.transformer = _ToyTransformer()
        self.text_encoder = _ToyModule(weight_value=1.0, bias_value=10.0)
        self.vae = _ToyModule(weight_value=2.0, bias_value=20.0)


def _make_config(
    *,
    offload_enable: bool = True,
    offload_stages: list[str | list[str]] | None = None,
    device: str = "cuda",
):
    return SimpleNamespace(
        primary_pretrained_config=SimpleNamespace(),
        device=device,
        cuda_graph=SimpleNamespace(enable=False),
        torch_compile=SimpleNamespace(enable=False),
        cpu_offload_config=CpuOffloadConfig(
            enable=offload_enable,
            stages=offload_stages,
        ),
    )


def test_pipeline_device_uses_config_not_transformer_parameter_device():
    pipeline = _CustomOffloadPipeline(_make_config(device="cuda:3"))

    assert pipeline.transformer.device == torch.device("cpu")
    assert pipeline.device == torch.device("cuda:3")


def _make_manager() -> tuple[ModuleOffloadManager, _ToyModule, _ToyModule]:
    stage_a = _ToyModule(weight_value=1.0, bias_value=10.0)
    stage_b = _ToyModule(weight_value=2.0, bias_value=20.0)
    manager = ModuleOffloadManager(
        stages={
            "stage_a": stage_a,
            "stage_b": stage_b,
        },
        device="cpu",
        pin_memory=False,
    )
    manager.initialize()
    return manager, stage_a, stage_b


def _storage_ptr(tensor: torch.Tensor) -> int:
    return tensor.untyped_storage().data_ptr()


def test_cuda_graphs_with_offload_raise_not_implemented():
    config = _make_config()
    config.cuda_graph.enable = True

    with pytest.raises(
        NotImplementedError,
        match="CUDA graphs are not supported with visual generation offloading",
    ):
        _OffloadCudaGraphPipeline(config)


def test_offload_context_requires_initialized_pipeline_when_configured():
    pipeline = _OffloadCudaGraphPipeline(_make_config())

    with pipeline.offloader.context("transformer", enable=False):
        pass

    with pytest.raises(
        RuntimeError,
        match="offload pipeline has not been initialized",
    ):
        with pipeline.offloader.context("transformer"):
            pass


def test_configured_offload_stages_override_model_defaults_and_expose_vae():
    pipeline = _CustomOffloadPipeline(
        _make_config(
            offload_stages=[
                "text_encoder",
                ["transformer", "vae"],
                "transformer_2",
            ]
        )
    )

    assert pipeline.offloader.stages() == (
        ("text_encoder",),
        ("transformer", "vae"),
        ("transformer_2",),
    )

    components = pipeline.offload_pipeline_components()
    assert components["text_encoder"] is pipeline.text_encoder
    assert components["transformer"] is pipeline.transformer.blocks
    assert components["vae"] is pipeline.vae

    assert pipeline.offloader.filter_available_stages(pipeline.offloader.stages(), components) == (
        ("text_encoder",),
        ("transformer", "vae"),
    )


def test_offload_context_resolves_component_to_stageed_stage():
    pipeline = _CustomOffloadPipeline(_make_config(offload_stages=[["transformer", "vae"]]))
    pipeline.initialize_offload_pipeline()

    with pipeline.offloader.context("vae"):
        assert pipeline.offloader.offload_pipeline is not None
        assert pipeline.offloader.offload_pipeline.manager.active_stage_name == "transformer+vae"

    pipeline.cleanup()


def test_initialize_rejects_configured_stage_components_that_are_unavailable_for_model():
    pipeline = _CustomOffloadPipeline(
        _make_config(offload_stages=[["transformer", "transformer_2"]])
    )

    with pytest.raises(
        ValueError,
        match=r"Unknown cpu_offload_config\.stages entries.*transformer_2.*transformer",
    ):
        pipeline.initialize_offload_pipeline()


def test_visual_gen_args_loads_yaml_offload_stages(tmp_path):
    config_path = tmp_path / "visual_gen.yaml"
    config_path.write_text(
        """
cpu_offload_config:
  enable: true
  stages:
    - text_encoder
    - [transformer, vae]
""",
        encoding="utf-8",
    )

    args = VisualGenArgs.from_yaml(config_path)

    assert args.cpu_offload_config.enable is True
    assert args.cpu_offload_config.stages == [
        "text_encoder",
        ["transformer", "vae"],
    ]


def test_visual_gen_args_allows_model_specific_offload_stage_names():
    args = VisualGenArgs(
        cpu_offload_config={
            "enable": True,
            "stages": ["future_model_stage"],
        }
    )

    assert args.cpu_offload_config.stages == ["future_model_stage"]


def test_pipeline_rejects_unknown_offload_stage_names_for_this_model():
    pipeline = _CustomOffloadPipeline(_make_config(offload_stages=["transformer.blocks"]))

    with pytest.raises(
        ValueError,
        match=r"Unknown cpu_offload_config\.stages entries.*transformer\.blocks.*transformer",
    ):
        pipeline.initialize_offload_pipeline()


def test_initialize_reports_cpu_storage_allocation_context():
    stage = _ToyModule(weight_value=1.0, bias_value=10.0)
    manager = ModuleOffloadManager(
        stages={"stage": stage},
        device="cpu",
        pin_memory=False,
    )
    gpu_arena = torch.empty(1024, dtype=torch.uint8, device="cpu")

    def fail_cpu_storage(*args, **kwargs):
        raise RuntimeError("cpu allocation failed")

    with (
        patch.object(manager, "_allocate_gpu_arena", return_value=gpu_arena),
        patch("torch.empty", side_effect=fail_cpu_storage),
    ):
        with pytest.raises(
            RuntimeError,
            match="Failed to allocate packed CPU storage for visual generation offload",
        ) as exc_info:
            manager.initialize()

    message = str(exc_info.value)
    assert "Failed to allocate packed CPU storage for visual generation offload" in message
    assert "pin_memory=False" in message
    assert "stages=[stage=" in message


def test_initialize_reports_cuda_arena_allocation_hint():
    stage = _ToyModule(weight_value=1.0, bias_value=10.0)
    manager = ModuleOffloadManager(
        stages={"stage": stage},
        device="cuda",
        pin_memory=False,
    )
    original_empty = torch.empty

    def fail_cuda_arena(*args, **kwargs):
        device = torch.device(kwargs.get("device", "cpu"))
        if device.type == "cuda":
            raise RuntimeError("cuda allocation failed")
        return original_empty(*args, **kwargs)

    with patch("torch.empty", side_effect=fail_cuda_arena):
        with pytest.raises(
            RuntimeError,
            match="Failed to allocate GPU arena for visual generation offload",
        ) as exc_info:
            manager.initialize()

    message = str(exc_info.value)
    assert "Failed to allocate GPU arena for visual generation offload" in message
    assert "device=cuda" in message
    assert "stages=[stage=" in message
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in message


def test_initialize_packs_stage_before_rebinding_to_cpu():
    stage_a = _ToyModule(weight_value=1.0, bias_value=10.0)
    stage_b = _ToyModule(weight_value=2.0, bias_value=20.0)
    manager = ModuleOffloadManager(
        stages={
            "stage_a": stage_a,
            "stage_b": stage_b,
        },
        device="cpu",
        pin_memory=False,
    )
    events = []
    original_rebind_to_cpu = manager._rebind_to_cpu
    original_allocate_cpu_storage = manager._allocate_cpu_storage

    def record_rebind_to_cpu(name):
        events.append(("rebind_cpu", name))
        return original_rebind_to_cpu(name)

    def record_allocate_cpu_storage(num_bytes, stage_name=None):
        events.append(("allocate_cpu", stage_name))
        return original_allocate_cpu_storage(num_bytes, stage_name=stage_name)

    with (
        patch.object(manager, "_rebind_to_cpu", side_effect=record_rebind_to_cpu),
        patch.object(
            manager,
            "_allocate_cpu_storage",
            side_effect=record_allocate_cpu_storage,
        ),
    ):
        manager.initialize()

    assert events.index(("allocate_cpu", "stage_a")) < events.index(("rebind_cpu", "stage_a"))
    assert events.index(("allocate_cpu", "stage_b")) < events.index(("rebind_cpu", "stage_b"))


def test_packed_tensor_views_are_sufficiently_aligned():
    stage = _AlignmentToyModule()
    manager = ModuleOffloadManager(
        stages={"stage": stage},
        device="cpu",
        pin_memory=False,
    )
    manager.initialize()

    layout = manager.layouts["stage"]
    for spec in layout.specs:
        assert spec.offset % 16 == 0

    manager.stage("stage")
    assert stage.prefix.data_ptr() % 16 == 0
    assert stage.alignment_sensitive.data_ptr() % 16 == 0


def test_offload_preserves_channels_last_3d_layout():
    stage = _ChannelsLast3dToyModule()
    expected = stage.weight.detach().clone()
    expected_stride = stage.weight.stride()
    manager = ModuleOffloadManager(
        stages={"stage": stage},
        device="cpu",
        pin_memory=False,
    )

    manager.initialize()
    assert stage.weight.stride() == expected_stride
    torch.testing.assert_close(stage.weight, expected)

    manager.stage("stage")
    assert stage.weight.stride() == expected_stride
    torch.testing.assert_close(stage.weight, expected)


@pytest.mark.parametrize("stage", [_OverlappingToyModule(), _NonDenseToyModule()])
def test_offload_rejects_overlapping_or_non_dense_tensor(stage):
    manager = ModuleOffloadManager(
        stages={"stage": stage},
        device="cpu",
        pin_memory=False,
    )

    with pytest.raises(ValueError, match=r"overlapping or non-dense"):
        manager.initialize()


def test_offload_pipeline_context_stages_requested_stage():
    stage_a = _ToyModule(weight_value=1.0, bias_value=10.0)
    stage_b = _ToyModule(weight_value=2.0, bias_value=20.0)
    pipeline = OffloadPipeline(
        stages=(("stage_a",), ("stage_b",)),
        components={
            "stage_a": stage_a,
            "stage_b": stage_b,
        },
        device="cpu",
        pin_memory=False,
    )
    pipeline.initialize()

    assert pipeline.manager.active_stage_name is None
    with pipeline.context("stage_a"):
        assert pipeline.manager.active_stage_name == "stage_a"
    assert pipeline.manager.active_stage_name == "stage_a"

    with pipeline.context("stage_b"):
        assert pipeline.manager.active_stage_name == "stage_b"


def test_inactive_stage_stays_cpu_backed_after_staging_another_stage():
    manager, stage_a, stage_b = _make_manager()
    assert manager.gpu_arena is not None
    stage_a_cpu_storage = manager.layouts["stage_a"].cpu_storage
    stage_b_cpu_storage = manager.layouts["stage_b"].cpu_storage
    assert stage_a_cpu_storage is not None
    assert stage_b_cpu_storage is not None
    stage_a_cpu_storage_ptr = _storage_ptr(stage_a_cpu_storage)
    stage_b_cpu_storage_ptr = _storage_ptr(stage_b_cpu_storage)
    gpu_arena_ptr = _storage_ptr(manager.gpu_arena)

    manager.stage("stage_a")

    assert manager.active_stage_name == "stage_a"
    assert _storage_ptr(stage_a.weight) == gpu_arena_ptr
    assert _storage_ptr(stage_a.bias) == gpu_arena_ptr
    assert _storage_ptr(stage_b.weight) == stage_b_cpu_storage_ptr
    assert _storage_ptr(stage_b.bias) == stage_b_cpu_storage_ptr
    torch.testing.assert_close(stage_b.weight, torch.full((2, 2), 2.0))
    torch.testing.assert_close(stage_b.bias, torch.full((2,), 20.0))

    manager.stage("stage_b")

    assert manager.active_stage_name == "stage_b"
    assert _storage_ptr(stage_a.weight) == stage_a_cpu_storage_ptr
    assert _storage_ptr(stage_a.bias) == stage_a_cpu_storage_ptr
    assert _storage_ptr(stage_b.weight) == gpu_arena_ptr
    assert _storage_ptr(stage_b.bias) == gpu_arena_ptr
    torch.testing.assert_close(stage_a.weight, torch.full((2, 2), 1.0))
    torch.testing.assert_close(stage_a.bias, torch.full((2,), 10.0))


def test_state_dict_reads_correct_inactive_stage_data():
    manager, stage_a, stage_b = _make_manager()

    manager.stage("stage_a")
    stage_b_state = stage_b.state_dict()
    torch.testing.assert_close(stage_b_state["weight"], torch.full((2, 2), 2.0))
    torch.testing.assert_close(stage_b_state["bias"], torch.full((2,), 20.0))

    manager.stage("stage_b")
    stage_a_state = stage_a.state_dict()
    torch.testing.assert_close(stage_a_state["weight"], torch.full((2, 2), 1.0))
    torch.testing.assert_close(stage_a_state["bias"], torch.full((2,), 10.0))


def test_rebinding_reuses_cached_view_objects():
    manager, stage_a, _ = _make_manager()
    cpu_weight = stage_a.weight
    cpu_bias = stage_a.bias

    manager.stage("stage_a")
    gpu_weight = stage_a.weight
    gpu_bias = stage_a.bias

    assert gpu_weight is not cpu_weight
    assert gpu_bias is not cpu_bias

    manager.stage("stage_b")
    assert stage_a.weight is cpu_weight
    assert stage_a.bias is cpu_bias

    manager.stage("stage_a")
    assert stage_a.weight is gpu_weight
    assert stage_a.bias is gpu_bias


# ============================================================================
# Cosmos3-specific offload wiring (no GPU / no checkpoint)
# ============================================================================


class _FakeRunner:
    """Stand-in for cosmos_guardrail.GuardrailRunner (a plain object)."""

    def __init__(self, models: list) -> None:
        self._models = models

    @property
    def models(self) -> list:
        return self._models


class _FakeSafetyChecker:
    def __init__(self, text_models: list, video_models: list) -> None:
        self.text_guardrail = _FakeRunner(text_models)
        self.video_guardrail = _FakeRunner(video_models)


class _FakeCosmos3Transformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([nn.Linear(2, 2)])
        self.gen_layers = nn.ModuleList([nn.Linear(2, 2)])


class _Cosmos3OffloadUnitPipeline(Cosmos3OmniMoTPipeline):
    """Cosmos3 pipeline with a fake transformer to avoid loading the model."""

    def _init_transformer(self) -> None:
        self.transformer = _FakeCosmos3Transformer()


def _make_cosmos3_unit_config(
    *,
    offload_enable: bool = True,
    offload_stages: Optional[list] = None,
    device: str = "cpu",
):
    return SimpleNamespace(
        primary_pretrained_config=SimpleNamespace(),
        device=device,
        cuda_graph=SimpleNamespace(enable=False),
        torch_compile=SimpleNamespace(enable=False),
        cpu_offload_config=CpuOffloadConfig(enable=offload_enable, stages=offload_stages),
    )


def _make_cosmos3_unit_pipeline(**config_kwargs) -> _Cosmos3OffloadUnitPipeline:
    return _Cosmos3OffloadUnitPipeline(_make_cosmos3_unit_config(**config_kwargs))


def test_cosmos3_offload_components_expose_towers_vae_and_guardrails():
    pipeline = _make_cosmos3_unit_pipeline()
    pipeline.vae = nn.Linear(2, 2)
    text_model = nn.Linear(2, 2)
    video_model = nn.Linear(2, 2)
    pipeline.safety_checker = _FakeSafetyChecker(
        text_models=[text_model], video_models=[video_model]
    )

    components = pipeline.offload_pipeline_components()

    assert (
        components[COSMOS3_REASONER_OFFLOAD_COMPONENT] is pipeline.transformer.language_model.layers
    )
    assert components[COSMOS3_GENERATOR_OFFLOAD_COMPONENT] is pipeline.transformer.gen_layers
    assert components["vae"] is pipeline.vae

    text_component = components[COSMOS3_TEXT_GUARDRAIL_OFFLOAD_COMPONENT]
    video_component = components[COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT]
    assert isinstance(text_component, nn.ModuleList) and list(text_component) == [text_model]
    assert isinstance(video_component, nn.ModuleList) and list(video_component) == [video_model]


def test_cosmos3_video_encoding_uses_vae_offload_context():
    pipeline = _make_cosmos3_unit_pipeline(offload_enable=False)
    pipeline.pipeline_config.torch_dtype = torch.float32
    video = torch.zeros(1, 3, 1, 2, 2)
    pipeline.vae = SimpleNamespace(
        dtype=torch.float32,
        config=SimpleNamespace(scaling_factor=1.0),
        encode=lambda value: SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: value)),
    )

    with patch.object(
        pipeline.offloader,
        "context_if_requested",
        return_value=nullcontext(),
    ) as offload_context:
        encoded = pipeline._encode_video_tensor(video)

    offload_context.assert_called_once_with("vae")
    assert torch.equal(encoded, video)


def test_cosmos3_guardrail_components_absent_without_safety_checker():
    pipeline = _make_cosmos3_unit_pipeline()
    # safety_checker is loaded on rank 0 only; emulate ranks where it is missing.
    components = pipeline.offload_pipeline_components()

    assert COSMOS3_REASONER_OFFLOAD_COMPONENT in components
    assert COSMOS3_GENERATOR_OFFLOAD_COMPONENT in components
    assert COSMOS3_TEXT_GUARDRAIL_OFFLOAD_COMPONENT not in components
    assert COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT not in components


def test_cosmos3_guardrail_components_wrap_only_nn_modules():
    pipeline = _make_cosmos3_unit_pipeline()
    nn_model = nn.Linear(2, 2)
    # Blocklist is a plain object (not nn.Module) and must be skipped.
    pipeline.safety_checker = _FakeSafetyChecker(
        text_models=[object(), nn_model], video_models=[object()]
    )

    components = pipeline.offload_pipeline_components()

    assert list(components[COSMOS3_TEXT_GUARDRAIL_OFFLOAD_COMPONENT]) == [nn_model]
    # video guardrail has no nn.Module members -> no component registered.
    assert COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT not in components


def test_cosmos3_default_offload_stages_exclude_guardrails():
    pipeline = _make_cosmos3_unit_pipeline()

    assert pipeline.default_offload_stages() == (
        (COSMOS3_REASONER_OFFLOAD_COMPONENT,),
        (COSMOS3_GENERATOR_OFFLOAD_COMPONENT,),
    )


def test_cosmos3_validate_accepts_guardrail_names_even_when_not_loaded():
    # Emulates a non-rank-0 process: guardrail components are configured but absent
    # from offload_pipeline_components. Validation must not raise on the guardrails.
    pipeline = _make_cosmos3_unit_pipeline(
        offload_stages=[
            COSMOS3_REASONER_OFFLOAD_COMPONENT,
            COSMOS3_TEXT_GUARDRAIL_OFFLOAD_COMPONENT,
            COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT,
        ]
    )
    available_components = {
        COSMOS3_REASONER_OFFLOAD_COMPONENT: pipeline.transformer.language_model.layers
    }

    # Guardrail names are tolerated even though they are not in available_components.
    pipeline.offloader.validate_configured_stages(pipeline.offloader.stages(), available_components)


def test_cosmos3_validate_still_rejects_unknown_component_names():
    pipeline = _make_cosmos3_unit_pipeline(offload_stages=["not_a_real_component"])
    available_components = {
        COSMOS3_REASONER_OFFLOAD_COMPONENT: pipeline.transformer.language_model.layers
    }

    with pytest.raises(
        ValueError, match=r"Unknown cpu_offload_config\.stages entries.*not_a_real_component"
    ):
        pipeline.offloader.validate_configured_stages(
            pipeline.offloader.stages(), available_components
        )
