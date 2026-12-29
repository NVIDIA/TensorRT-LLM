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

"""Synthetic pipeline-level tests for MiniMax-H3."""

import itertools
import json
import sys
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from types import FrameType, SimpleNamespace
from typing import Any, Literal
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
from PIL import Image
from torch.multiprocessing.reductions import StorageWeakRef

from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl
from tensorrt_llm._torch.visual_gen import offloading
from tensorrt_llm._torch.visual_gen.cache import seacache
from tensorrt_llm._torch.visual_gen.config import (
    DiffusionPipelineConfig,
    discover_pipeline_components,
)
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import pipeline as family_pipeline
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import vae as h3_vae
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.linear import (
    TensorParallelSubgroup,
    TensorParallelSum,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.fasth3.pipeline import (
    FastH3Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline import (
    pipeline as h3_pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
    MiniMaxH3Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.packing import (
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    build_row_timesteps,
    resolve_canvas_size,
)
from tensorrt_llm._torch.visual_gen.offloading import PipelineOffloader
from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
from tensorrt_llm._torch.visual_gen.pipeline_registry import AutoPipeline, PipelineComponent
from tensorrt_llm._torch.visual_gen.quantization.transformer_quant_dispatcher import (
    TransformerQuantDispatcher,
    TransformerQuantSchedule,
)
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    BaseQuantAttentionConfig,
    CpuOffloadConfig,
    DeCoQuantAttentionConfig,
    ParallelConfig,
    QuantAttentionConfig,
    SeaCacheConfig,
    TorchCompileConfig,
    VCQuantAttentionConfig,
    VisualGenArgs,
)
from tensorrt_llm.visual_gen.sparse_attention import SolAttentionConfig

from .._pipeline_fixtures import SyntheticH3Pipeline as _SyntheticMiniMaxH3Pipeline
from .._pipeline_fixtures import (
    _checkpoint_text_pipeline,
    _CheckpointTextEncoder,
    _FakeMiniMaxH3Transformer,
    _InjectedInterrupt,
)

pytestmark = pytest.mark.cpu_only


@contextmanager
def _pinned_encoder_handoff(
    monkeypatch: pytest.MonkeyPatch,
    pipeline: MiniMaxH3Pipeline,
    *,
    release: bool,
    recovery: bool = False,
    cache_error: Literal["trim", "sync"] | None = None,
) -> Iterator[Callable[[], int]]:
    original_storage = StorageWeakRef(pipeline.text_encoder.weight.untyped_storage())
    replacement_storage: list[StorageWeakRef] = []
    pinned_storage = (
        [original_storage] if "text_encoder" in pipeline.offloader.requested_components() else []
    )
    encode = h3_pipeline.encode_text_tokens
    tensor_factory = torch.tensor
    tensor_to = torch.Tensor.to
    synchronizations = 0
    releases = 0
    cache_failed = False

    def pin(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.is_pinned():
            return tensor
        tensor = tensor.clone()
        storage = StorageWeakRef(tensor.untyped_storage())
        pinned_storage.append(storage)
        replacement_storage.append(storage)
        return tensor

    def encode_on_cpu(*args: object, **kwargs: object) -> torch.Tensor:
        kwargs["device"] = torch.device("cpu")
        return encode(*args, **kwargs)

    def tensor_on_cpu(*args: object, **kwargs: object) -> torch.Tensor:
        if kwargs.get("device") == torch.device("cuda"):
            kwargs["device"] = torch.device("cpu")
        return tensor_factory(*args, **kwargs)

    def to_on_cpu(tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        if kwargs.get("device") == torch.device("cuda"):
            kwargs["device"] = torch.device("cpu")
        return tensor_to(tensor, *args, **kwargs)

    def synchronize(device: torch.device) -> None:
        nonlocal synchronizations, cache_failed
        assert device == torch.device("cuda")
        synchronizations += 1
        if cache_error == "sync" and synchronizations == 2:
            cache_failed = True
            raise RuntimeError("cleanup CUDA synchronization rejected")

    def empty_host_cache() -> None:
        nonlocal releases, cache_failed
        assert synchronizations == (2 if (recovery and releases) or cache_failed else 1)
        retired = replacement_storage if pipeline.text_encoder.fused else [original_storage]
        if recovery and releases == 0:
            assert retired and any(not storage.expired() for storage in retired)
        else:
            assert retired and all(storage.expired() for storage in retired)
        if cache_error == "trim" and not cache_failed:
            cache_failed = True
            raise RuntimeError("pinned cache trim failed")
        releases += 1

    with (
        monkeypatch.context() as cuda,
        patch.object(offloading.logger, "warning", wraps=offloading.logger.warning) as warning,
    ):
        runtime = pipeline.offloader.offload_pipeline
        if runtime is not None:
            cuda.setattr(runtime, "pin_memory", True)
            cuda.setattr(runtime, "device", torch.device("cuda"))
            cuda.setattr(runtime.manager, "pin_memory", True)
        cuda.setattr(pipeline, "_device", torch.device("cuda"))
        cuda.setattr(h3_pipeline, "encode_text_tokens", encode_on_cpu)
        cuda.setattr(torch, "tensor", tensor_on_cpu)
        cuda.setattr(torch.Tensor, "to", to_on_cpu)
        cuda.setattr(offloading, "maybe_pin_memory", pin)
        cuda.setattr(
            torch.Tensor,
            "is_pinned",
            lambda tensor: StorageWeakRef(tensor.untyped_storage()) in pinned_storage,
        )
        cuda.setattr(torch.cuda, "empty_cache", lambda: None)
        cuda.setattr(torch.cuda, "synchronize", synchronize)
        cuda.setattr(torch.accelerator.memory, "empty_host_cache", empty_host_cache)
        yield lambda: releases
        if cache_error is not None:
            assert cache_failed
            warning.assert_called_once()
            message = (
                "pinned cache trim failed"
                if cache_error == "trim"
                else "cleanup CUDA synchronization rejected"
            )
            assert message in str(warning.call_args)
    expected_releases = (2 if recovery else int(release)) - int(cache_error == "sync")
    assert synchronizations == expected_releases + int(cache_error is not None)
    assert releases == expected_releases


@pytest.fixture
def saved_request_error() -> Iterator[tuple[ValueError, Iterator[ValueError | str]]]:
    def requests() -> Generator[ValueError | str, None, None]:
        diagnostic = "caller diagnostic"
        try:
            raise ValueError("earlier request failed")
        except ValueError as error:
            yield error
        yield diagnostic

    stream = requests()
    error = next(stream)
    assert isinstance(error, ValueError)
    try:
        yield error, stream
    finally:
        stream.close()


@pytest.mark.parametrize(
    "enabled,stages,load_device",
    [
        (False, None, "cuda"),
        (True, None, "cpu"),
        (True, ["transformer"], "cuda"),
        (True, [], "cuda"),
    ],
)
def test_text_encoder_offload_preserves_fused_selection(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    stages: list[str] | None,
    load_device: str,
) -> None:
    offload = CpuOffloadConfig(enable=enabled, stages=stages, pin_memory=False)
    with _checkpoint_text_pipeline(monkeypatch, offload) as (pipeline, loaded_devices):
        assert pipeline.text_encoder.fused
        assert loaded_devices["fused"] == torch.device(load_device)


@pytest.mark.parametrize(
    "enabled,stages",
    [
        (False, None),
        (True, None),
        (True, ["transformer"]),
        (True, [["transformer", "text_encoder"]]),
    ],
)
def test_offloaded_fused_text_encoder_switches_to_vision_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    stages: list[str | list[str]] | None,
    saved_request_error: tuple[ValueError, Iterator[ValueError | str]],
) -> None:
    offload = CpuOffloadConfig(enable=enabled, stages=stages, pin_memory=False)
    with _checkpoint_text_pipeline(monkeypatch, offload) as (pipeline, _):
        assert pipeline.text_encoder.fused
        transformer_pointer = pipeline.transformer.weight.data_ptr()
        transformer_expected = pipeline.transformer.weight.detach().clone()
        runtime = pipeline.offloader.offload_pipeline
        if enabled and stages != ["transformer"]:
            assert runtime is not None
            saved_error, stream = saved_request_error
            future: Future[None] = Future()
            future.set_exception(saved_error)

            def reject_registration(
                module: torch.nn.Module, name: str, parameter: torch.nn.Parameter
            ) -> None:
                del name
                target = (
                    module is pipeline.transformer and parameter.data_ptr() != transformer_pointer
                    if stages == [["transformer", "text_encoder"]]
                    else isinstance(module, _CheckpointTextEncoder) and not module.fused
                )
                if target and parameter.is_pinned():
                    assert not runtime.components["text_encoder"].weight.is_pinned()
                    future.result()

            hook = torch.nn.modules.module.register_module_parameter_registration_hook(
                reject_registration
            )
            try:
                with (
                    _pinned_encoder_handoff(monkeypatch, pipeline, release=True),
                    pytest.raises(ValueError, match="earlier request failed"),
                ):
                    pipeline._encode_text_tokens([1, 2], {"pixel_values": torch.ones(1)})
            finally:
                hook.remove()
            assert pipeline.text_encoder.fused
            assert runtime.components["text_encoder"] is pipeline.text_encoder
            assert pipeline.transformer.weight.data_ptr() == transformer_pointer
            assert next(stream) == "caller diagnostic"
        with _pinned_encoder_handoff(
            monkeypatch,
            pipeline,
            release=enabled and stages != ["transformer"],
            cache_error="trim" if enabled and stages != ["transformer"] else None,
        ) as cache_releases:
            actual = pipeline._encode_text_tokens([1, 2], {"pixel_values": torch.ones(1)})
            if enabled and stages != ["transformer"]:
                assert cache_releases() == 0
                with (
                    patch.object(
                        torch.cuda,
                        "synchronize",
                        side_effect=RuntimeError("CUDA synchronization rejected"),
                    ),
                    pytest.raises(RuntimeError, match="CUDA synchronization rejected"),
                ):
                    pipeline._encode_text_tokens([1, 2], {})
                torch.testing.assert_close(
                    pipeline._encode_text_tokens([1, 2], {}), actual - 1, rtol=0, atol=0
                )
                assert cache_releases() == 1
        text_expected = torch.tensor([[[4.0], [5.0]]], dtype=torch.bfloat16)
        torch.testing.assert_close(actual, text_expected + 1, rtol=0, atol=0)
        if runtime is not None:
            runtime.cleanup()
        if stages == [["transformer", "text_encoder"]]:
            assert pipeline.transformer.weight.untyped_storage().nbytes() == (
                pipeline.transformer.weight.numel() * pipeline.transformer.weight.element_size()
            )
        else:
            assert pipeline.transformer.weight.data_ptr() == transformer_pointer
        torch.testing.assert_close(
            pipeline.transformer.weight, transformer_expected, rtol=0, atol=0
        )
        torch.testing.assert_close(
            pipeline._encode_text_tokens([1, 2], {}), text_expected, rtol=0, atol=0
        )
        assert not pipeline.text_encoder.fused
        if runtime is not None:
            assert runtime.components["text_encoder"] is pipeline.text_encoder


@pytest.mark.parametrize(
    "failure,enabled,stages,cleanup_error",
    [
        ("load", True, None, None),
        ("encode", True, [["text_encoder", "transformer"]], None),
        ("encode", True, [["text_encoder", "transformer"]], "sync"),
        ("encode", False, None, None),
        ("interrupt", True, None, None),
        ("interrupt", False, None, None),
    ],
)
def test_fused_text_encoder_failure_restores_offload_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    enabled: bool,
    stages: list[list[str]] | None,
    cleanup_error: Literal["sync"] | None,
) -> None:
    offload = CpuOffloadConfig(enable=enabled, stages=stages, pin_memory=False)
    with _checkpoint_text_pipeline(monkeypatch, offload, failure=failure) as (pipeline, _):
        original = pipeline.text_encoder
        transformer_pointer = pipeline.transformer.weight.data_ptr()
        execution_device = torch.device("meta")
        placement = execution_device
        if failure == "interrupt":
            pipeline._device = execution_device

            def move_original(device: torch.device | str) -> _CheckpointTextEncoder:
                nonlocal placement
                placement = torch.device(device)
                return original

            monkeypatch.setattr(original, "to", move_original)
        assert original.fused
        error_class = _InjectedInterrupt if failure == "interrupt" else RuntimeError
        cache_check = (
            _pinned_encoder_handoff(
                monkeypatch,
                pipeline,
                release=failure == "encode",
                cache_error="trim" if failure == "encode" else None,
            )
            if enabled and failure != "interrupt"
            else nullcontext()
        )
        expected = torch.tensor([[[2.0], [3.0]]], dtype=torch.bfloat16)
        with cache_check as cache_releases:
            with pytest.raises(error_class, match="checkpoint .* failed"):
                pipeline._encode_text_tokens([1, 2], {"pixel_values": torch.ones(1)})
            assert pipeline.text_encoder is original
            assert pipeline.transformer.weight.data_ptr() == transformer_pointer
            if failure == "interrupt":
                assert placement == (torch.device("cpu") if enabled else execution_device)
                pipeline._device = torch.device("cpu")
            if failure == "encode" and enabled:
                assert cache_releases is not None
                assert cache_releases() == 0
            torch.testing.assert_close(
                pipeline._encode_text_tokens([1, 2], {}), expected, rtol=0, atol=0
            )
            if enabled:
                assert pipeline.offloader.offload_pipeline.components["text_encoder"] is original
                pipeline.offloader.offload_pipeline.cleanup()
                assert pipeline.transformer.weight.data_ptr() == transformer_pointer
            if failure == "encode" and enabled:
                assert cache_releases() == 1
        if failure == "encode" and enabled:
            rejected_cpu_rebind = False
            block_cpu_rebind = True

            def reject_original_cpu_rebind(
                module: torch.nn.Module, name: str, parameter: torch.nn.Parameter
            ) -> None:
                nonlocal rejected_cpu_rebind
                if (
                    module is pipeline.transformer
                    and parameter.data_ptr() == transformer_pointer
                    and block_cpu_rebind
                ):
                    rejected_cpu_rebind = True
                    raise RuntimeError("original CPU rebind rejected")

            hook = torch.nn.modules.module.register_module_parameter_registration_hook(
                reject_original_cpu_rebind
            )
            try:
                for completion in ("text", "cleanup"):
                    rejected_cpu_rebind = False
                    block_cpu_rebind = True
                    with _pinned_encoder_handoff(
                        monkeypatch,
                        pipeline,
                        release=True,
                        recovery=True,
                        cache_error=cleanup_error if completion == "cleanup" else None,
                    ) as cache_releases:
                        with pytest.raises(RuntimeError, match="original CPU rebind rejected"):
                            pipeline._encode_text_tokens([1, 2], {"pixel_values": torch.ones(1)})
                        assert rejected_cpu_rebind
                        assert pipeline.transformer.weight.data_ptr() != transformer_pointer
                        if completion == "text":
                            with pytest.raises(RuntimeError, match="original CPU rebind rejected"):
                                pipeline._encode_text_tokens([1, 2], {})
                        else:
                            runtime = pipeline.offloader.offload_pipeline
                            with pytest.raises(RuntimeError, match="original CPU rebind rejected"):
                                pipeline.cleanup()
                            assert pipeline.offloader.offload_pipeline is runtime
                        block_cpu_rebind = False
                        if completion == "text":
                            for _request in range(2):
                                torch.testing.assert_close(
                                    pipeline._encode_text_tokens([1, 2], {}),
                                    expected,
                                    rtol=0,
                                    atol=0,
                                )
                                assert cache_releases() == 2
                            pipeline.offloader.offload_pipeline.cleanup()
                            assert pipeline.transformer.weight.data_ptr() == transformer_pointer
                        else:
                            pipeline.cleanup()
                            assert pipeline.offloader.offload_pipeline is None
                            pipeline.cleanup()
            finally:
                hook.remove()
    assert pipeline.offloader.offload_pipeline is None


def test_fused_text_encoder_setup_interruption_restores_next_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    offload = CpuOffloadConfig(enable=True, pin_memory=False)
    with _checkpoint_text_pipeline(monkeypatch, offload) as (pipeline, _):
        original = pipeline.text_encoder
        runtime = pipeline.offloader.offload_pipeline
        layout = runtime.manager.layouts["text_encoder"]

        def interrupt_setup(frame: FrameType, event: str, arg: object) -> Callable[..., object]:
            del frame, arg
            if event == "line" and runtime.manager.layouts["text_encoder"] is not layout:
                raise _InjectedInterrupt("checkpoint setup interrupted")
            return interrupt_setup

        previous_trace = sys.gettrace()
        try:
            sys.settrace(interrupt_setup)
            with pytest.raises(_InjectedInterrupt, match="checkpoint setup interrupted"):
                pipeline._encode_text_tokens([1, 2], {"pixel_values": torch.ones(1)})
        finally:
            sys.settrace(previous_trace)
        assert pipeline.text_encoder is original
        assert runtime.components["text_encoder"] is original
        torch.testing.assert_close(
            pipeline._encode_text_tokens([1, 2], {}),
            torch.tensor([[[2.0], [3.0]]], dtype=torch.bfloat16),
            rtol=0,
            atol=0,
        )
        assert original.weight.untyped_storage().data_ptr() == (
            runtime.manager.gpu_arena.untyped_storage().data_ptr()
        )


def test_fused_text_encoder_handoff_interruption_keeps_committed_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    offload = CpuOffloadConfig(enable=True, pin_memory=False)
    with _checkpoint_text_pipeline(monkeypatch, offload) as (pipeline, _):
        original = pipeline.text_encoder
        runtime = pipeline.offloader.offload_pipeline
        replace = pipeline.offloader.replacing_component

        @contextmanager
        def interrupt_handoff(name: str, component: torch.nn.Module) -> Iterator[None]:
            with replace(name, component):
                yield
            raise _InjectedInterrupt("checkpoint handoff interrupted")

        monkeypatch.setattr(pipeline.offloader, "replacing_component", interrupt_handoff)
        with pytest.raises(_InjectedInterrupt, match="checkpoint handoff interrupted"):
            pipeline._encode_text_tokens([1, 2], {"pixel_values": torch.ones(1)})
        selected = runtime.components["text_encoder"]
        assert selected is not original
        assert pipeline.text_encoder is selected
        assert not selected.fused
        torch.testing.assert_close(
            pipeline._encode_text_tokens([1, 2], {}),
            torch.tensor([[[4.0], [5.0]]], dtype=torch.bfloat16),
            rtol=0,
            atol=0,
        )
        assert selected.weight.untyped_storage().data_ptr() == (
            runtime.manager.gpu_arena.untyped_storage().data_ptr()
        )


@pytest.mark.parametrize(
    "failure", ["embedding", "wrapped", "saved_cause", "active_replay", "saved_chain"]
)
def test_fused_text_encoder_forward_failure_restores_memory_budget(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    saved_request_error: tuple[ValueError, Iterator[ValueError | str]],
) -> None:
    stages = ["transformer"] if failure in {"saved_cause", "saved_chain"} else ["text_encoder"]
    offload = CpuOffloadConfig(enable=True, stages=stages, pin_memory=False)
    with _checkpoint_text_pipeline(monkeypatch, offload) as (pipeline, _):
        original = pipeline.text_encoder
        runtime = pipeline.offloader.offload_pipeline
        manager = runtime.manager
        capacity = manager.gpu_arena.numel()
        arenas = [(StorageWeakRef(manager.gpu_arena.untyped_storage()), capacity)]
        allocate = manager._allocate_gpu_arena

        saved_error, stream = saved_request_error
        original_traceback = saved_error.__traceback__
        future: Future[None] = Future()
        future.set_exception(saved_error)

        class Encoder(_CheckpointTextEncoder):
            def __init__(self) -> None:
                super().__init__(fused=False)
                self.weight = torch.nn.Parameter(torch.ones(16, 64))

            def forward(self, input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
                del kwargs
                weight = self.weight.detach()
                try:
                    if failure in {"saved_cause", "active_replay"}:
                        future.result()
                    torch.nn.functional.embedding(input_ids, weight)
                except (IndexError, ValueError) as error:
                    if failure == "saved_chain":
                        saved_error.__cause__ = error
                    elif failure in {"wrapped", "saved_cause"}:
                        raise RuntimeError("encoder forward failed") from error
                    else:
                        raise
                if failure == "saved_chain":
                    raise RuntimeError("encoder forward failed") from saved_error
                pytest.fail("Invalid embedding index did not fail")

        def allocate_with_budget(num_bytes: int) -> torch.Tensor:
            live_bytes = sum(size for storage, size in arenas if not storage.expired())
            if live_bytes + num_bytes > 4096:
                raise RuntimeError("arena capacity exceeded")
            arena = allocate(num_bytes)
            arenas.append((StorageWeakRef(arena.untyped_storage()), num_bytes))
            return arena

        monkeypatch.setattr(manager, "_allocate_gpu_arena", allocate_with_budget)
        encode = original.encode

        def encode_with_budget(input_ids: torch.Tensor) -> torch.Tensor:
            output = encode(input_ids)
            allocate_with_budget(output.numel() * output.element_size())
            return output

        monkeypatch.setattr(original, "encode", encode_with_budget)
        expected = torch.tensor([[[2.0], [3.0]]], dtype=torch.bfloat16)
        torch.testing.assert_close(
            pipeline._encode_text_tokens([1, 2], {}), expected, rtol=0, atol=0
        )
        monkeypatch.setattr(
            family_pipeline.Qwen3VLForConditionalGeneration,
            "from_pretrained",
            lambda *args, **kwargs: Encoder(),
        )

        error_type = {
            "embedding": IndexError,
            "wrapped": RuntimeError,
            "saved_cause": RuntimeError,
            "active_replay": ValueError,
            "saved_chain": RuntimeError,
        }[failure]
        message = {
            "embedding": "index out of range",
            "wrapped": "encoder forward failed",
            "saved_cause": "encoder forward failed",
            "active_replay": "earlier request failed",
            "saved_chain": "encoder forward failed",
        }[failure]

        def capture_failure() -> BaseException:
            if failure == "active_replay":
                assert sys.exc_info()[1] is saved_error
            with pytest.raises(error_type, match=message) as raised:
                pipeline._encode_text_tokens([16], {"pixel_values": torch.ones(1)})
            return raised.value

        if failure == "active_replay":
            try:
                raise saved_error
            except ValueError:
                forward_error = capture_failure()
        else:
            forward_error = capture_failure()
        if failure in {"wrapped", "saved_cause", "saved_chain"}:
            cause_type = IndexError if failure == "wrapped" else ValueError
            assert isinstance(forward_error.__cause__, cause_type)
        traceback = saved_error.__traceback__
        while traceback is not None and traceback is not original_traceback:
            assert traceback.tb_frame.f_code is not Encoder.forward.__code__
            traceback = traceback.tb_next
        assert traceback is original_traceback
        if failure == "saved_chain":
            assert isinstance(saved_error.__cause__, IndexError)
            traceback = saved_error.__cause__.__traceback__
            while traceback is not None:
                assert traceback.tb_frame.f_code is not Encoder.forward.__code__
                traceback = traceback.tb_next
        assert next(stream) == "caller diagnostic"
        assert runtime.components["text_encoder"] is pipeline.text_encoder is original
        torch.testing.assert_close(
            pipeline._encode_text_tokens([1, 2], {}),
            expected,
            rtol=0,
            atol=0,
        )
        assert sum(size for storage, size in arenas if not storage.expired()) <= capacity


@pytest.mark.parametrize("stages", [["transformer"], []])
def test_fused_text_encoder_failure_preserves_caller_and_placement(
    monkeypatch: pytest.MonkeyPatch,
    stages: list[str],
    saved_request_error: tuple[ValueError, Iterator[ValueError | str]],
) -> None:
    offload = CpuOffloadConfig(enable=True, stages=stages, pin_memory=False)
    with _checkpoint_text_pipeline(monkeypatch, offload) as (pipeline, _):
        original = pipeline.text_encoder
        execution_device = torch.device("meta")
        pipeline._device = execution_device
        placement = execution_device
        rejected_storage: StorageWeakRef | None = None

        class FailingEncoder(_CheckpointTextEncoder):
            def __init__(self) -> None:
                super().__init__(fused=False)
                self.weight = torch.nn.Parameter(torch.ones(16, 64))
                nonlocal rejected_storage
                rejected_storage = StorageWeakRef(self.weight.untyped_storage())
                if not stages:
                    raise RuntimeError("checkpoint loading failed")

            def to(self, device: torch.device | str) -> "FailingEncoder":
                nonlocal rejected_storage
                self.weight.data = self.weight.detach().clone()
                if torch.device(device) == execution_device:
                    rejected_storage = StorageWeakRef(self.weight.untyped_storage())
                return self

            def forward(self, *args: object, **kwargs: object) -> SimpleNamespace:
                del args, kwargs
                try:
                    torch.nn.functional.embedding(torch.tensor([16]), self.weight)
                except IndexError as error:
                    raise RuntimeError("checkpoint forward failed") from error
                pytest.fail("Invalid embedding index did not fail")

        def move_original(device: torch.device | str) -> _CheckpointTextEncoder:
            nonlocal placement
            if torch.device(device) == execution_device:
                assert rejected_storage is not None
                if not stages and not rejected_storage.expired():
                    raise RuntimeError("rejected 4096 bytes leave no room for original 256 bytes")
            placement = torch.device(device)
            return original

        monkeypatch.setattr(original, "to", move_original)
        monkeypatch.setattr(
            family_pipeline.Qwen3VLForConditionalGeneration,
            "from_pretrained",
            lambda *args, **kwargs: FailingEncoder(),
        )

        caller_error, stream = saved_request_error
        try:
            raise caller_error
        except ValueError:
            message = "checkpoint forward failed" if stages else "checkpoint loading failed"
            with pytest.raises(RuntimeError, match=message) as raised:
                pipeline._encode_text_tokens([1, 2], {"pixel_values": torch.ones(1)})
        if stages:
            assert isinstance(raised.value.__cause__, IndexError)
        assert next(stream) == "caller diagnostic"
        assert placement == execution_device
        assert pipeline.text_encoder is original
        pipeline._device = torch.device("cpu")
        torch.testing.assert_close(
            pipeline._encode_text_tokens([1, 2], {}),
            torch.tensor([[[2.0], [3.0]]], dtype=torch.bfloat16),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("has_text_encoder", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_h3_offload_components_and_stage_reuse(has_text_encoder: bool, grouped: bool) -> None:
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._device = torch.device("cpu")
    pipeline._cuda_graph_runners = {}
    stages = [["text_encoder", "vae"], "transformer", "audio_vae"] if grouped else None
    pipeline.pipeline_config = SimpleNamespace(
        cpu_offload_config=SimpleNamespace(enable=True, stages=stages, pin_memory=False)
    )
    pipeline.offloader = PipelineOffloader(pipeline)
    pipeline.text_encoder = torch.nn.Linear(3, 3) if has_text_encoder else None
    pipeline.transformer = torch.nn.Linear(3, 3)
    pipeline.vae = torch.nn.Linear(3, 3)
    pipeline.audio_vae = torch.nn.Linear(3, 3)
    components = pipeline.offload_pipeline_components()
    assert set(components) == {"transformer", "vae", "audio_vae"} | (
        {"text_encoder"} if has_text_encoder else set()
    )
    inputs = torch.ones(1, 3)
    expected = {name: module(inputs).detach().clone() for name, module in components.items()}
    pipeline.initialize_offload_pipeline()
    manager = pipeline.offloader.offload_pipeline.manager
    for _ in range(2):
        for name, module in components.items():
            with pipeline.offloader.context_if_requested(name):
                assert name in manager.active_stage_name.split("+")
                torch.testing.assert_close(module(inputs), expected[name], rtol=0, atol=0)


def test_h3_offload_materializes_whole_transformer_on_cpu() -> None:
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = torch.nn.Linear(3, 3)
    pipeline.pipeline_config = SimpleNamespace(
        cpu_offload_config=SimpleNamespace(enable=True, stages=None)
    )
    pipeline.offloader = PipelineOffloader(pipeline)
    loader = PipelineLoader.__new__(PipelineLoader)
    assert loader._get_load_time_cpu_offload_modules(pipeline) == [pipeline.transformer]


def test_h3_condition_encoder_enters_vae_offload_context() -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    active = []

    @contextmanager
    def context(name: str):
        active.append(name)
        yield
        active.pop()

    def encode(pixels: torch.Tensor):
        assert active == ["vae"]
        return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda generator: pixels[:, :2]))

    pipeline.offloader.context_if_requested = context
    pipeline.vae.config.latents_mean = [0.0, 0.0]
    pipeline.vae.config.latents_std = [1.0, 1.0]
    pipeline.vae.encode = encode
    result = pipeline._encode_visual_condition(torch.zeros(1, 3, 1, 4, 4, dtype=torch.uint8))
    assert result.shape == (1, 2, 1, 4, 4)
    assert not active


@pytest.mark.parametrize("tp_size", [1, 2])
def test_h3_text_encoder_enters_offload_context(tp_size: int) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline.pipeline_config.torch_dtype = torch.bfloat16
    pipeline.text_encoder_tp_size = tp_size
    active = []

    @contextmanager
    def context(name: str):
        active.append(name)
        yield
        active.pop()

    def encode(ids: torch.Tensor) -> torch.Tensor:
        assert active == ["text_encoder"]
        return torch.ones(1, ids.numel(), 4)

    pipeline.offloader.context_if_requested = context
    pipeline.text_encoder = SimpleNamespace(
        encode=encode,
        config=SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=64)),
        model=lambda input_ids, **kwargs: SimpleNamespace(hidden_states=[encode(input_ids)] * 51),
    )
    pipeline.processor = SimpleNamespace(create_mm_token_type_ids=lambda ids: [[0, 0]])
    result = pipeline._encode_text_tokens([1, 2], {})
    assert result.shape == (1, 2, 4)
    assert not active


def test_h3_audio_decoder_enters_offload_context(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    active = []

    @contextmanager
    def context(name: str):
        active.append(name)
        yield
        active.pop()

    def decode(latents, return_dict):
        assert active == ["audio_vae"]
        return (latents,)

    pipeline.offloader.context_if_requested = context
    pipeline.audio_vae.config.latents_mean = [0.0, 0.0, 0.0]
    pipeline.audio_vae.config.latents_std = [1.0, 1.0, 1.0]
    pipeline.audio_vae.decode = decode
    monkeypatch.setattr(h3_vae, "unpack_audio_tokens", lambda rows, count: rows)
    result = MiniMaxH3Pipeline._decode_audio(pipeline, torch.ones(2, 3, 4), 4)
    assert result.shape == (3, 2, 4)
    assert not active


def _ulysses_mapping(world_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        world_size=world_size,
        tp_size=1,
        cfg_size=1,
        ulysses_size=world_size,
        cp_size=1,
        ring_size=1,
        attn2d_row_size=1,
        attn2d_col_size=1,
    )


@pytest.mark.parametrize("ignore_linear", [False, True])
def test_pipeline_reuses_static_context_across_joint_denoise_steps(ignore_linear: bool) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    quantized = pipeline.transformer
    bf16 = _FakeMiniMaxH3Transformer() if ignore_linear else None
    if bf16 is not None:
        schedule = TransformerQuantSchedule(linear=frozenset({1}))
        dispatcher = TransformerQuantDispatcher(schedule)
        dispatcher.add(False, quantized)
        dispatcher.add(True, bf16)
        pipeline._transformer_quant_dispatchers = torch.nn.ModuleDict({"transformer": dispatcher})
        pipeline._transformer_quant_schedules = {"transformer": schedule}

    output = pipeline.forward(
        prompt="a synthetic prompt",
        seed=42,
        height=32,
        width=32,
        num_frames=124,
        frame_rate=24.0,
        num_inference_steps=4,
    )

    assert quantized.static_context_calls == 1
    assert quantized.forward_calls == (2 if ignore_linear else 3)
    assert output.video.shape == (1, 124, 32, 32, 3)
    assert output.video.dtype == torch.uint8
    assert output.audio.shape[0:2] == (1, 2)
    assert output.audio_sample_rate == 32000
    assert output.frame_rate == 24.0
    actual_times = torch.cat(quantized.attention_timesteps)
    expected_times = 1.0 - torch.minimum(
        pipeline.scheduler.timesteps, pipeline.audio_scheduler.timesteps
    )
    if bf16 is not None:
        assert bf16.static_context_calls == 1
        torch.testing.assert_close(torch.cat(bf16.attention_timesteps), expected_times[1:2])
        expected_times = expected_times[[0, 2]]
    torch.testing.assert_close(actual_times, expected_times)
    assert bool(((actual_times >= 0) & (actual_times <= 1)).all())
    assert bool((actual_times[1:] <= actual_times[:-1]).all())


def test_pipeline_passes_step_context_explicitly_across_dispatcher_variants() -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
        H3AttentionRuntime,
        H3StepContext,
    )

    pipeline = _SyntheticMiniMaxH3Pipeline()
    shared_runtime = H3AttentionRuntime()
    pipeline.attention_runtime = shared_runtime
    quantized = pipeline.transformer
    bf16 = _FakeMiniMaxH3Transformer()
    quantized.attention_runtime = shared_runtime
    bf16.attention_runtime = shared_runtime

    observed_prepare_contexts: list[tuple[str, object]] = []
    observed_forward_contexts: list[tuple[str, object]] = []
    for name, model in (("quantized", quantized), ("bf16", bf16)):
        orig_prepare = model.prepare_static_context
        orig_forward = model.forward

        def _wrap_prepare(*args, _name=name, _orig=orig_prepare, **kwargs):
            observed_prepare_contexts.append((_name, kwargs.get("step_context")))
            return _orig(*args, **kwargs)

        def _wrap_forward(*args, _name=name, _orig=orig_forward, **kwargs):
            observed_forward_contexts.append((_name, kwargs.get("step_context")))
            return _orig(*args, **kwargs)

        model.prepare_static_context = _wrap_prepare
        model.forward = _wrap_forward

    # Final step (index 2 of 3) runs on bf16 while denoise() restores quantized onto pipeline.transformer.
    schedule = TransformerQuantSchedule(linear=frozenset({2}))
    dispatcher = TransformerQuantDispatcher(schedule)
    dispatcher.add(False, quantized)
    dispatcher.add(True, bf16)
    pipeline._transformer_quant_dispatchers = torch.nn.ModuleDict({"transformer": dispatcher})
    pipeline._transformer_quant_schedules = {"transformer": schedule}

    for _ in range(2):
        pipeline.forward(
            prompt="a synthetic prompt",
            seed=42,
            height=32,
            width=32,
            num_frames=124,
            frame_rate=24.0,
            num_inference_steps=4,
        )
        assert pipeline.transformer is quantized
        assert not hasattr(pipeline.attention_runtime, "denoise_step")

    expected_req = [
        ("quantized", H3StepContext(denoise_step=(0, 3))),
        ("quantized", H3StepContext(denoise_step=(1, 3))),
        ("bf16", H3StepContext(denoise_step=(2, 3))),
    ]
    assert observed_forward_contexts == expected_req + expected_req
    assert all(ctx is None for _, ctx in observed_prepare_contexts)


def test_shared_denoise_refreshes_cache_state_per_request() -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    refreshed = []
    pipeline.cache_accelerator = SimpleNamespace(
        is_enabled=lambda: True, refresh=refreshed.append, get_stats=lambda: None
    )
    for _ in range(2):
        pipeline.forward(
            prompt="test",
            seed=42,
            height=32,
            width=32,
            num_frames=124,
            frame_rate=24.0,
            num_inference_steps=4,
        )
    assert refreshed == [3, 3]


def test_pipeline_runs_generation_in_inference_mode() -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()

    pipeline.forward(
        prompt="a synthetic prompt",
        seed=42,
        height=32,
        width=32,
        num_frames=124,
        frame_rate=24.0,
        num_inference_steps=2,
    )

    assert pipeline.transformer.inference_modes == [True]


@pytest.mark.parametrize("request_mode", ["text", "keyframe", "sparse", "disabled", "error"])
def test_h3_seacache_request_scope(monkeypatch: pytest.MonkeyPatch, request_mode: str) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline._seacache_config = SeaCacheConfig(
        max_warmup_steps=1,
        max_continuous_cached_steps=0 if request_mode == "disabled" else 1,
    )
    active = request_mode in ("text", "error")
    if request_mode == "sparse":
        pipeline.pipeline_config.primary_model_config.attention.sparse_attention_config = (
            SolAttentionConfig()
        )
    keyframes = [Image.new("RGB", (32, 32))] if request_mode == "keyframe" else []
    observed_sigmas = []
    released = []

    class ObservedController(family_pipeline.SeaCacheController):
        def step(
            self,
            step: int,
            sigma: float,
            latents: torch.Tensor,
            stack_input: torch.Tensor,
            run_stack: Callable[[torch.Tensor], torch.Tensor],
        ) -> torch.Tensor:
            assert latents.ndim == 5 and latents.shape[:2] == (1, 2)
            observed_sigmas.append(sigma)
            return super().step(step, sigma, latents, stack_input, run_stack)

        def release(self) -> None:
            assert self.get_stats()["total"] == len(observed_sigmas)
            super().release()
            assert not self._state.history
            released.append(True)

    forward = pipeline.transformer.forward

    def observe_forward(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        stack_cache = kwargs.pop("stack_cache", None)
        assert (stack_cache is not None) == active
        if stack_cache is not None:
            stack_cache(kwargs["hidden_states"], torch.clone)
        if request_mode == "error":
            raise RuntimeError("synthetic denoising error")
        return forward(**kwargs)

    monkeypatch.setattr(family_pipeline, "SeaCacheController", ObservedController)
    monkeypatch.setattr(pipeline.transformer, "forward", observe_forward)
    request = dict(
        prompt="a synthetic prompt",
        seed=42,
        height=32,
        width=32,
        num_frames=124,
        frame_rate=24.0,
        num_inference_steps=5,
        keyframes=keyframes,
    )
    if request_mode == "error":
        with pytest.raises(RuntimeError, match="synthetic denoising error"):
            pipeline.forward(**request)
    else:
        pipeline.forward(**request)

    expected = torch.rsub(pipeline.scheduler.timesteps, 1.0).tolist() if active else []
    assert observed_sigmas == (expected[:1] if request_mode == "error" else expected)
    assert released == ([True] if active else [])


def test_h3_seacache_skips_stack_and_advances_both_schedulers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline._seacache_config = SeaCacheConfig(
        threshold=0.15, max_warmup_steps=2, max_continuous_cached_steps=1
    )
    monkeypatch.setattr(
        seacache, "build_indicator", lambda latents, sigma: torch.ones_like(latents)
    )

    video_step = Mock(wraps=pipeline.scheduler.step)
    audio_step = Mock(wraps=pipeline.audio_scheduler.step)
    monkeypatch.setattr(pipeline.scheduler, "step", video_step)
    monkeypatch.setattr(pipeline.audio_scheduler, "step", audio_step)

    full_stack_steps = []
    forward = pipeline.transformer.forward

    def run_stack(hidden_states: torch.Tensor) -> torch.Tensor:
        full_stack_steps.append(pipeline.transformer.forward_calls)
        return hidden_states.clone()

    def forward_with_stack_cache(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        stack_cache = kwargs.pop("stack_cache")
        stack_cache(kwargs["hidden_states"], run_stack)
        return forward(**kwargs)

    monkeypatch.setattr(pipeline.transformer, "forward", forward_with_stack_cache)
    pipeline.forward(
        prompt="a synthetic prompt",
        height=32,
        width=32,
        num_frames=124,
        frame_rate=24.0,
        num_inference_steps=6,
        seed=42,
    )

    assert full_stack_steps == [0, 1, 3, 4]
    assert [
        float(call.args[1]) for call in video_step.call_args_list
    ] == pipeline.scheduler.timesteps.tolist()
    assert [
        float(call.args[1]) for call in audio_step.call_args_list
    ] == pipeline.audio_scheduler.timesteps.tolist()


@pytest.mark.parametrize("override", [False, True])
def test_shared_denoise_stream_schedules(override: bool) -> None:
    """L2/T1: paired scheduler latents vs a manual loop, with per-stream time overrides."""
    pipeline = _SyntheticMiniMaxH3Pipeline()

    class Scheduler:
        def __init__(self, timesteps: torch.Tensor) -> None:
            self.timesteps = timesteps
            self.seen: list[float] = []

        def step(self, noise: torch.Tensor, t: torch.Tensor, latents: torch.Tensor, **kwargs):
            self.seen.append(float(t))
            return (latents - t * noise,)

    times = torch.tensor([0.9, 0.6, 0.2])
    audio_times = torch.tensor([0.8, 0.4, 0.1]) if override else times
    video_scheduler, audio_scheduler = Scheduler(times), Scheduler(audio_times)
    initial = torch.arange(1, 9, dtype=torch.float32).reshape(1, 4, 2)
    indices = []

    def predict(video, extra, index, timestep, embeds, extras):
        indices.append(index)
        return video * 0.1, {"audio": extra["audio"] * 0.2}

    video, extra = pipeline.denoise(
        initial.clone(),
        video_scheduler,
        torch.ones(1, 2, 4),
        1.0,
        predict,
        extra_streams={"audio": (initial.clone(), audio_scheduler)},
        extra_stream_timesteps={"audio": audio_times} if override else None,
    )
    expected_video, expected_audio = initial.clone(), initial.clone()
    for t, audio_t in zip(times, audio_times):
        expected_video = expected_video - t * (expected_video * 0.1)
        expected_audio = expected_audio - audio_t * (expected_audio * 0.2)
    assert indices == [0, 1, 2]
    assert video_scheduler.seen == times.tolist()
    assert audio_scheduler.seen == audio_times.tolist()
    for actual, expected in ((video, expected_video), (extra["audio"], expected_audio)):
        relative_l2 = (actual - expected).norm() / expected.norm()
        cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
        max_error = (actual - expected).abs().max()
        print(f"scheduler T1: relative_l2={relative_l2}, cosine={cosine}, max_abs={max_error}")
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        assert relative_l2 <= 1e-2 and cosine >= 0.9999


@pytest.mark.parametrize(
    "schedule", [{"missing": torch.ones(3)}, {"audio": torch.ones(2)}, {"audio": torch.ones(3, 1)}]
)
def test_shared_denoise_rejects_invalid_stream_schedule(schedule) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline.scheduler.set_timesteps(4)
    with pytest.raises(ValueError, match="schedule"):
        pipeline.denoise(
            torch.ones(1, 4, 2),
            pipeline.scheduler,
            torch.ones(1, 2, 4),
            1.0,
            lambda *args: pytest.fail("Invalid schedule reached the transformer"),
            extra_streams={"audio": (torch.ones(1, 4, 3), pipeline.audio_scheduler)},
            extra_stream_timesteps=schedule,
        )


def test_h3_shared_loop_matches_native_scheduler_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    """L2/T1: both H3 latent streams vs the former unbatched native scheduler rollout."""
    pipeline = _SyntheticMiniMaxH3Pipeline()
    original_denoise = pipeline.denoise
    checked = []

    def compare_rollout(**kwargs):
        video = kwargs["latents"][0].clone()
        audio = kwargs["extra_streams"]["audio"][0][0].clone()
        video_scheduler = MiniMaxH3Scheduler(shift=12.0)
        audio_scheduler = MiniMaxH3Scheduler(shift=3.0)
        video_scheduler.set_timesteps(4)
        audio_scheduler.set_timesteps(4)
        # The fake joint transformer emits ones; use the exact same initial latents.
        for video_t, audio_t in zip(video_scheduler.timesteps, audio_scheduler.timesteps):
            video = video_scheduler.step(torch.ones_like(video), video_t, video, return_dict=False)[
                0
            ]
            audio = audio_scheduler.step(torch.ones_like(audio), audio_t, audio, return_dict=False)[
                0
            ]
        actual_video, actual_extra = original_denoise(**kwargs)
        for actual, expected in ((actual_video[0], video), (actual_extra["audio"][0], audio)):
            relative_l2 = (actual - expected).norm() / expected.norm()
            cosine = torch.nn.functional.cosine_similarity(
                actual.flatten(), expected.flatten(), dim=0
            )
            max_error = (actual - expected).abs().max()
            print(f"H3 rollout T1: relative_l2={relative_l2}, cosine={cosine}, max_abs={max_error}")
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
            assert relative_l2 <= 1e-2 and cosine >= 0.9999
        checked.append(True)
        return actual_video, actual_extra

    monkeypatch.setattr(pipeline, "denoise", compare_rollout)
    pipeline.forward(
        prompt="test",
        seed=42,
        height=32,
        width=32,
        num_frames=124,
        frame_rate=24.0,
        num_inference_steps=4,
    )
    assert checked == [True]


def test_request_generator_preserves_released_cpu_rng_contract() -> None:
    generator = MiniMaxH3Pipeline._request_generator(123)

    assert generator.device.type == "cpu"
    assert torch.equal(
        torch.randn(8, generator=generator),
        torch.randn(8, generator=torch.Generator().manual_seed(123)),
    )


def test_pipeline_unwraps_component_scoped_transformer_weights() -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    captured: dict[str, object] = {}
    expected_weights = {"proj_in.weight": torch.ones(1)}
    pipeline.transformer.load_weights = lambda weights: captured.update(weights=weights)

    pipeline.load_weights({PipelineComponent.TRANSFORMER: expected_weights})

    assert captured["weights"] is expected_weights
    assert not pipeline.transformer.training


def test_pipeline_keeps_torch_compile_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        family_pipeline.BasePipeline,
        "__init__",
        lambda self, config: torch.nn.Module.__init__(self),
    )

    def _config(torch_compile: TorchCompileConfig) -> SimpleNamespace:
        return SimpleNamespace(
            device="cuda",
            extra_attrs={},
            mapping=SimpleNamespace(world_size=1, tp_size=1),
            visual_gen_mapping=None,
            parallel=ParallelConfig(),
            attention=SimpleNamespace(backend="VANILLA"),
            cache=None,
            cpu_offload_config=SimpleNamespace(enable=False),
            cuda_graph=SimpleNamespace(enable=False),
            torch_compile=torch_compile,
        )

    # Exercise the pipeline constructor so the test covers how H3 uses the requested
    # torch.compile setting as well as its CUDA graph validation.
    for torch_compile in (TorchCompileConfig(), TorchCompileConfig(enable=True)):
        config = _config(torch_compile)
        MiniMaxH3Pipeline(config)
        assert config.torch_compile.enable, "pipeline disabled torch.compile"

    disabled = _config(TorchCompileConfig(enable=False))
    MiniMaxH3Pipeline(disabled)
    assert not disabled.torch_compile.enable, "pipeline force-enabled torch.compile"

    rejected = _config(TorchCompileConfig(enable=True))
    rejected.cuda_graph = SimpleNamespace(enable=True)
    with pytest.raises(NotImplementedError, match="CUDA graphs"):
        MiniMaxH3Pipeline(rejected)


@pytest.mark.parametrize(
    ("pipeline_cls", "backend", "world_size", "offload", "ignore_steps", "vc_recipe", "error"),
    [
        (MiniMaxH3Pipeline, None, 4, True, [0], None, None),
        (MiniMaxH3Pipeline, "seacache", 1, False, [], None, None),
        (MiniMaxH3Pipeline, "seacache", 4, False, [], None, "requires one GPU"),
        (MiniMaxH3Pipeline, "seacache", 1, True, [], None, "requires resident model weights"),
        (MiniMaxH3Pipeline, "seacache", 1, False, [0], None, "per-step Linear precision"),
        (MiniMaxH3Pipeline, "teacache", 1, False, [], None, "cache_backend='teacache'"),
        (MiniMaxH3Pipeline, "cache_dit", 1, False, [], None, "cache_backend='cache_dit'"),
        (FastH3Pipeline, "seacache", 1, False, [], None, "cache_backend='seacache'"),
        (MiniMaxH3Pipeline, None, 1, False, [], VCQuantAttentionConfig(), None),
        (MiniMaxH3Pipeline, "seacache", 1, False, [], VCQuantAttentionConfig(), "V grouping"),
        (
            MiniMaxH3Pipeline,
            "seacache",
            1,
            False,
            [],
            VCQuantAttentionConfig(repair_budget=0.1),
            None,
        ),
    ],
)
def test_h3_seacache_startup_is_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    pipeline_cls: type[family_pipeline.H3PipelineBase],
    backend: str | None,
    world_size: int,
    offload: bool,
    ignore_steps: list[int],
    vc_recipe: VCQuantAttentionConfig | None,
    error: str | None,
) -> None:
    monkeypatch.setattr(
        family_pipeline.BasePipeline,
        "__init__",
        lambda self, config: torch.nn.Module.__init__(self),
    )
    base_cache_setup = Mock()
    monkeypatch.setattr(family_pipeline.BasePipeline, "_setup_cache_acceleration", base_cache_setup)
    monkeypatch.setattr(family_pipeline, "resolve_h3_attention_cls", lambda _attention: None)
    monkeypatch.setattr("tensorrt_llm.visual_gen.args.get_sm_version", lambda: 100)
    args = {"cache_config": {"cache_backend": backend}} if backend is not None else {}
    visual_gen_args = VisualGenArgs(model="MiniMax-H3", **args)
    cache = visual_gen_args.cache_config
    config = SimpleNamespace(
        device="cuda",
        extra_attrs={},
        mapping=SimpleNamespace(world_size=world_size, tp_size=world_size),
        visual_gen_mapping=SimpleNamespace(
            world_size=world_size,
            cfg_size=1,
            cp_size=1,
            ring_size=1,
            attn2d_row_size=1,
            attn2d_col_size=1,
            ulysses_size=1,
        ),
        parallel=ParallelConfig(),
        attention=AttentionConfig(
            backend="VANILLA" if vc_recipe is None else "TRTLLM",
            quant_attention_config=vc_recipe,
        ),
        primary_model_config=SimpleNamespace(
            quant_config=SimpleNamespace(ignore_steps=ignore_steps)
        ),
        cache=cache,
        seacache=visual_gen_args.seacache,
        cpu_offload_config=SimpleNamespace(enable=offload),
        cuda_graph=SimpleNamespace(enable=False),
    )
    if error is not None:
        with pytest.raises(NotImplementedError, match=error):
            pipeline_cls(config)
    else:
        pipeline = pipeline_cls(config)
        assert pipeline._seacache_config is cache
        pipeline._setup_cache_acceleration()
        assert base_cache_setup.call_count == int(cache is None)


def test_modular_manifest_discovers_h3_pipeline_and_transformer_config(tmp_path: Path) -> None:
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text(
        json.dumps({"hidden_size": 32}),
        encoding="utf-8",
    )
    (tmp_path / "modular_model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "MiniMaxH3ModularPipeline",
                "transformer": ["diffusers", "MiniMaxH3Transformer3DModel"],
            }
        ),
        encoding="utf-8",
    )

    components = discover_pipeline_components(tmp_path)

    assert components == {"transformer": tmp_path / "transformer" / "config.json"}
    assert AutoPipeline._detect_from_checkpoint(str(tmp_path)) == ("MiniMaxH3ModularPipeline")


def test_public_visual_gen_lists_minimax_h3() -> None:
    from tensorrt_llm import VisualGen

    assert "MiniMaxAI/MiniMax-H3" in VisualGen.supported_models()
    assert "FastVideo/FastVideo-FastH3-8-Step-V2" in VisualGen.supported_models()


def test_modular_manifest_preserves_pipeline_metadata(tmp_path: Path) -> None:
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text('{"hidden_size": 32}')
    (tmp_path / "modular_model_index.json").write_text(
        json.dumps(
            {
                "transformer": ["diffusers", "WanTransformer3DModel"],
                "transformer_2": ["diffusers", "WanTransformer3DModel"],
                "boundary_ratio": 0.9,
                "expand_timesteps": True,
            }
        )
    )
    config = DiffusionPipelineConfig.from_pretrained(str(tmp_path))
    assert config.primary_pretrained_config.boundary_ratio == 0.9
    assert config.primary_pretrained_config.expand_timesteps is True


@pytest.mark.parametrize("capability", [(8, 9), (9, 0), (10, 1), (12, 0)])
def test_trtllm_attention_rejects_unvalidated_gpu(
    monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: capability)
    config = SimpleNamespace(
        device="cuda",
        extra_attrs={},
        mapping=SimpleNamespace(world_size=1, tp_size=1),
        visual_gen_mapping=None,
        parallel=ParallelConfig(),
        attention=SimpleNamespace(backend="TRTLLM"),
    )
    with pytest.raises(NotImplementedError, match="SM100"):
        MiniMaxH3Pipeline(config)


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
def test_trtllm_attention_accepts_supported_gpu(
    monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: capability)
    monkeypatch.setattr(
        family_pipeline.BasePipeline,
        "__init__",
        lambda self, config: torch.nn.Module.__init__(self),
    )
    config = SimpleNamespace(
        device="cuda",
        extra_attrs={},
        mapping=SimpleNamespace(world_size=1, tp_size=1),
        visual_gen_mapping=None,
        parallel=ParallelConfig(),
        attention=SimpleNamespace(backend="TRTLLM"),
        cache=None,
        cpu_offload_config=SimpleNamespace(enable=False),
        cuda_graph=SimpleNamespace(enable=False),
    )
    MiniMaxH3Pipeline(config)


def test_trtllm_sol_attention_uses_shared_device_check_when_device_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        family_pipeline.BasePipeline,
        "__init__",
        lambda self, config: torch.nn.Module.__init__(self),
    )
    config = SimpleNamespace(
        extra_attrs={},
        mapping=SimpleNamespace(world_size=1, tp_size=1),
        visual_gen_mapping=None,
        parallel=ParallelConfig(),
        attention=AttentionConfig(
            backend="TRTLLM",
            sparse_attention_config=SolAttentionConfig(),
        ),
        cache=None,
        cpu_offload_config=SimpleNamespace(enable=False),
        cuda_graph=SimpleNamespace(enable=False),
    )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
    with pytest.raises(
        NotImplementedError,
        match=r"MiniMax-H3 currently restricts TRTLLM attention to SM100 or SM103",
    ) as exc_info:
        MiniMaxH3Pipeline(config)
    assert "FastH3 TRTLLM" not in str(exc_info.value)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (10, 0))
    MiniMaxH3Pipeline(config)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda *_args, **_kwargs: pytest.fail(
            "get_device_capability must not be called when CUDA is unavailable"
        ),
    )
    MiniMaxH3Pipeline(config)


def test_trtllm_attention_validates_configured_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        family_pipeline.BasePipeline,
        "__init__",
        lambda self, config: torch.nn.Module.__init__(self),
    )

    def _cfg(device: str) -> SimpleNamespace:
        return SimpleNamespace(
            device=device,
            extra_attrs={},
            mapping=SimpleNamespace(world_size=1, tp_size=1),
            visual_gen_mapping=None,
            parallel=ParallelConfig(),
            attention=SimpleNamespace(backend="TRTLLM"),
            cache=None,
            cpu_offload_config=SimpleNamespace(enable=False),
            cuda_graph=SimpleNamespace(enable=False),
        )

    queried: list[object] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for capability in ((10, 0), (10, 3)):
        queried.clear()
        monkeypatch.setattr(
            torch.cuda,
            "get_device_capability",
            lambda dev=None, _cap=capability: queried.append(dev) or _cap,
        )
        MiniMaxH3Pipeline(_cfg("cuda:1"))
        assert queried == ["cuda:1"]

    queried.clear()
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda dev=None: queried.append(dev) or (12, 0),
    )
    with pytest.raises(NotImplementedError, match="SM100"):
        MiniMaxH3Pipeline(_cfg("cuda:1"))
    assert queried == ["cuda:1"]

    def _forbid_query(*_args: object, **_kwargs: object) -> None:
        pytest.fail("get_device_capability must not be called for CPU or unavailable CUDA")

    monkeypatch.setattr(torch.cuda, "get_device_capability", _forbid_query)
    MiniMaxH3Pipeline(_cfg("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    MiniMaxH3Pipeline(_cfg("cuda:1"))


def test_text_encoder_residency_skips_non_owner_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        family_pipeline.BasePipeline,
        "__init__",
        lambda self, config: torch.nn.Module.__init__(self),
    )
    monkeypatch.setattr(MiniMaxH3Pipeline, "rank", property(lambda self: 1))
    monkeypatch.setattr(MiniMaxH3Pipeline, "world_size", property(lambda self: 2))
    config = SimpleNamespace(
        extra_attrs={},
        mapping=SimpleNamespace(world_size=2, tp_size=1),
        visual_gen_mapping=_ulysses_mapping(2),
        parallel=ParallelConfig(ulysses_size=2, text_encoder_tp_size=1),
        attention=SimpleNamespace(backend="VANILLA"),
        cache=None,
        cpu_offload_config=SimpleNamespace(enable=False),
        cuda_graph=SimpleNamespace(enable=False),
    )
    pipeline = MiniMaxH3Pipeline(config)

    pipeline.pipeline_config = config
    pipeline.offloader = PipelineOffloader(pipeline)
    pipeline.load_standard_components(
        "/tmp/checkpoint",
        torch.device("cpu"),
        skip_components=[
            PipelineComponent.TOKENIZER,
            PipelineComponent.PROCESSOR,
            PipelineComponent.VAE,
            PipelineComponent.AUDIO_VAE,
            PipelineComponent.SCHEDULER,
            PipelineComponent.AUDIO_SCHEDULER,
        ],
    )

    assert pipeline.text_encoder is None


def test_subset_tensor_parallel_text_encoder_loads_on_participant_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(h3_pipeline, "mpi_disabled", lambda: True)
    monkeypatch.setattr(
        family_pipeline.BasePipeline,
        "__init__",
        lambda self, config: torch.nn.Module.__init__(self),
    )
    monkeypatch.setattr(MiniMaxH3Pipeline, "rank", property(lambda self: 1))
    monkeypatch.setattr(MiniMaxH3Pipeline, "world_size", property(lambda self: 4))
    sentinel = object()
    calls = []

    def load_text_encoder(self, checkpoint_dir: str, device: torch.device) -> object:
        calls.append((checkpoint_dir, device))
        return sentinel

    monkeypatch.setattr(
        MiniMaxH3Pipeline,
        "_load_tensor_parallel_text_encoder",
        load_text_encoder,
    )
    config = SimpleNamespace(
        extra_attrs={},
        mapping=SimpleNamespace(world_size=4, tp_size=1),
        visual_gen_mapping=_ulysses_mapping(4),
        parallel=ParallelConfig(ulysses_size=4, text_encoder_tp_size=2),
        attention=SimpleNamespace(backend="VANILLA"),
        cache=None,
        cpu_offload_config=SimpleNamespace(enable=False),
        cuda_graph=SimpleNamespace(enable=False),
    )
    pipeline = MiniMaxH3Pipeline(config)

    pipeline.pipeline_config = config
    pipeline.offloader = PipelineOffloader(pipeline)
    pipeline.load_standard_components(
        "/tmp/checkpoint",
        torch.device("cpu"),
        skip_components=[
            PipelineComponent.TOKENIZER,
            PipelineComponent.PROCESSOR,
            PipelineComponent.VAE,
            PipelineComponent.AUDIO_VAE,
            PipelineComponent.SCHEDULER,
            PipelineComponent.AUDIO_SCHEDULER,
        ],
    )

    assert pipeline.text_encoder is sentinel
    assert calls == [("/tmp/checkpoint", torch.device("cpu"))]


@pytest.mark.parametrize(
    "world_size, expected_prefetch",
    [(2, True), (4, False)],
)
def test_tensor_parallel_text_encoder_loader_prefetch_matches_rank_residency(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    expected_prefetch: bool,
) -> None:
    monkeypatch.setattr(
        family_pipeline.BasePipeline,
        "__init__",
        lambda self, config: torch.nn.Module.__init__(self),
    )
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    monkeypatch.setattr(MiniMaxH3Pipeline, "rank", property(lambda self: 1))
    monkeypatch.setattr(MiniMaxH3Pipeline, "world_size", property(lambda self: world_size))
    calls = []

    class FakeTextEncoder:
        def load_weights(self, weights: dict) -> None:
            self.weights = weights

        def eval(self) -> "FakeTextEncoder":
            return self

    def from_pretrained_config(checkpoint_dir, mapping, device):
        calls.append(("config", checkpoint_dir, mapping, device))
        return FakeTextEncoder()

    class FakeWeightLoader:
        def __init__(self, components) -> None:
            self.components = components

        def load_weights(self, checkpoint_dir, mapping, **kwargs):
            calls.append(("weights", checkpoint_dir, mapping, kwargs))
            return {"weight": torch.ones(1)}

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline import (
        text_encoder_tp,
    )

    monkeypatch.setattr(
        text_encoder_tp.MiniMaxH3TensorParallelTextEncoder,
        "from_pretrained_config",
        from_pretrained_config,
    )
    monkeypatch.setattr(h3_pipeline, "WeightLoader", FakeWeightLoader)
    config = SimpleNamespace(
        extra_attrs={},
        mapping=SimpleNamespace(world_size=world_size, tp_size=1),
        visual_gen_mapping=_ulysses_mapping(world_size),
        parallel=ParallelConfig(ulysses_size=world_size, text_encoder_tp_size=2),
        attention=SimpleNamespace(backend="VANILLA"),
        cache=None,
        cpu_offload_config=SimpleNamespace(enable=False),
        cuda_graph=SimpleNamespace(enable=False),
    )
    pipeline = MiniMaxH3Pipeline(config)

    text_encoder = pipeline._load_tensor_parallel_text_encoder(
        "/tmp/checkpoint", torch.device("cpu")
    )

    assert isinstance(text_encoder, FakeTextEncoder)
    _, _, mapping, kwargs = calls[1]
    assert mapping.world_size == 2
    assert mapping.tp_size == 2
    assert kwargs == {"prefetch": expected_prefetch}


def test_subset_tensor_parallel_text_encoder_skips_nonparticipant_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(h3_pipeline, "mpi_disabled", lambda: True)
    monkeypatch.setattr(
        family_pipeline.BasePipeline,
        "__init__",
        lambda self, config: torch.nn.Module.__init__(self),
    )
    monkeypatch.setattr(MiniMaxH3Pipeline, "rank", property(lambda self: 3))
    monkeypatch.setattr(MiniMaxH3Pipeline, "world_size", property(lambda self: 4))
    config = SimpleNamespace(
        extra_attrs={},
        mapping=SimpleNamespace(world_size=4, tp_size=1),
        visual_gen_mapping=_ulysses_mapping(4),
        parallel=ParallelConfig(ulysses_size=4, text_encoder_tp_size=2),
        attention=SimpleNamespace(backend="VANILLA"),
        cache=None,
        cpu_offload_config=SimpleNamespace(enable=False),
        cuda_graph=SimpleNamespace(enable=False),
    )
    pipeline = MiniMaxH3Pipeline(config)

    pipeline.pipeline_config = config
    pipeline.offloader = PipelineOffloader(pipeline)
    pipeline.load_standard_components(
        "/tmp/checkpoint",
        torch.device("cpu"),
        skip_components=[
            PipelineComponent.TOKENIZER,
            PipelineComponent.PROCESSOR,
            PipelineComponent.VAE,
            PipelineComponent.AUDIO_VAE,
            PipelineComponent.SCHEDULER,
            PipelineComponent.AUDIO_SCHEDULER,
        ],
    )

    assert pipeline.text_encoder is None


@pytest.mark.parametrize("rank", range(4))
def test_subset_text_encoder_tp_rejects_mpi_before_group_creation(
    monkeypatch: pytest.MonkeyPatch, rank: int
) -> None:
    monkeypatch.setattr(h3_pipeline, "mpi_disabled", lambda: False)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)

    def unexpected_group_creation(*args, **kwargs):
        pytest.fail("Unsupported MPI subset must fail before creating a process group")

    monkeypatch.setattr(dist, "new_group", unexpected_group_creation)
    config = SimpleNamespace(
        mapping=SimpleNamespace(world_size=4, tp_size=1, rank=rank),
        visual_gen_mapping=_ulysses_mapping(4),
        parallel=ParallelConfig(ulysses_size=4, text_encoder_tp_size=2),
        attention=SimpleNamespace(backend="VANILLA"),
    )
    with pytest.raises(RuntimeError, match="TLLM_DISABLE_MPI=1"):
        MiniMaxH3Pipeline(config)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("mesh_initialized", [False, True])
def test_text_encoder_reduces_over_explicit_tp_group(
    monkeypatch: pytest.MonkeyPatch, rank: int, mesh_initialized: bool
) -> None:
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    monkeypatch.setattr(
        DeviceMeshTopologyImpl, "device_mesh", object() if mesh_initialized else None
    )
    group = SimpleNamespace(rank=lambda: rank)

    def unexpected_mesh_access(*args, **kwargs):
        pytest.fail("Explicit encoder group must bypass the VisualGen device mesh")

    monkeypatch.setattr(DeviceMeshTopologyImpl, "build_mesh", unexpected_mesh_access)
    monkeypatch.setattr(DeviceMeshTopologyImpl, "_get_mesh_dim_by_name", unexpected_mesh_access)
    mapping = TensorParallelSubgroup(size=2, rank=rank, group=group)
    assert mapping.tp_group_pg is group
    assert mapping.tp_rank == rank
    assert mapping.tp_group == [0, 1]

    def sum_on_subgroup(result, *, group):
        assert group is mapping.tp_group_pg
        result.add_(1)

    monkeypatch.setattr(dist, "all_reduce", sum_on_subgroup)
    x = torch.tensor([rank])
    total = TensorParallelSum(mapping, AllReduceStrategy.NCCL, x.dtype)(x)
    assert x.item() == rank
    assert total.item() == rank + 1


@pytest.mark.parametrize("rank", range(4))
def test_tp_keyframes_rejected_before_encode_or_broadcast(
    monkeypatch: pytest.MonkeyPatch, rank: int
) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline.text_encoder_tp_size = 2
    monkeypatch.setattr(MiniMaxH3Pipeline, "rank", property(lambda self: rank))
    monkeypatch.setattr(MiniMaxH3Pipeline, "world_size", property(lambda self: 4))

    def unexpected_call(*args, **kwargs):
        pytest.fail("Unsupported keyframes must be rejected before encoding or broadcasting")

    monkeypatch.setattr(pipeline, "_encode_prompt_local", unexpected_call)
    monkeypatch.setattr(pipeline, "_broadcast_tensor_from_rank0", unexpected_call)
    with pytest.raises(NotImplementedError, match="text_encoder_tp_size=1"):
        MiniMaxH3Pipeline._encode_prompt(pipeline, "test", [Image.new("RGB", (16, 16))])


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("encoder_tp,with_keyframe", [(2, False), (1, True)])
def test_prompt_encoding_keeps_supported_owner_and_broadcast_paths(
    monkeypatch: pytest.MonkeyPatch, rank: int, encoder_tp: int, with_keyframe: bool
) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline.pipeline_config.torch_dtype = torch.float32
    pipeline.text_encoder_tp_size = encoder_tp
    monkeypatch.setattr(MiniMaxH3Pipeline, "rank", property(lambda self: rank))
    monkeypatch.setattr(MiniMaxH3Pipeline, "world_size", property(lambda self: 4))
    keyframes = [Image.new("RGB", (16, 16))] if with_keyframe else []
    embeds = torch.ones(1, 2, 4)
    tags = torch.zeros(2, dtype=torch.long)
    encoded = []
    broadcasts = []
    broadcast_dtypes = []

    def encode(prompt, images):
        encoded.append((prompt, images))
        return embeds, tags

    def broadcast(tensor, *, dtype):
        broadcasts.append(tensor)
        broadcast_dtypes.append(dtype)
        return tags if dtype == torch.long else embeds

    monkeypatch.setattr(pipeline, "_encode_prompt_local", encode)
    monkeypatch.setattr(pipeline, "_broadcast_tensor_from_rank0", broadcast)
    actual_embeds, actual_tags = MiniMaxH3Pipeline._encode_prompt(pipeline, "test", keyframes)
    assert encoded == ([("test", keyframes)] if rank < encoder_tp else [])
    assert len(broadcasts) == 2
    assert broadcast_dtypes == [torch.float32, torch.long]
    assert broadcasts[0] is (embeds if rank < encoder_tp else None)
    assert broadcasts[1] is (tags if rank < encoder_tp else None)
    torch.testing.assert_close(actual_embeds, embeds)
    torch.testing.assert_close(actual_tags, tags)


def test_single_rank_keyframe_encoding_does_not_broadcast(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline.text_encoder_tp_size = 1
    monkeypatch.setattr(MiniMaxH3Pipeline, "world_size", property(lambda self: 1))
    keyframes = [Image.new("RGB", (16, 16))]
    expected = (torch.ones(1, 2, 4), torch.zeros(2, dtype=torch.long))
    calls = []

    def encode(prompt, images):
        calls.append((prompt, images))
        return expected

    def unexpected_broadcast(*args, **kwargs):
        pytest.fail("Single-rank prompt encoding must not broadcast")

    monkeypatch.setattr(pipeline, "_encode_prompt_local", encode)
    monkeypatch.setattr(pipeline, "_broadcast_tensor_from_rank0", unexpected_broadcast)
    assert MiniMaxH3Pipeline._encode_prompt(pipeline, "test", keyframes) is expected
    assert calls == [("test", keyframes)]


def _text_encoder_failure_worker(rank: int, init_method: str) -> None:
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=4, timeout=timedelta(seconds=60)
    )
    try:
        pipeline = _SyntheticMiniMaxH3Pipeline()
        pipeline.pipeline_config.torch_dtype = torch.float32
        original_broadcast = pipeline._broadcast_tensor_from_rank0
        expected = torch.full((1, 2, 4), 3.0)
        tags = torch.zeros(2, dtype=torch.long)

        for reference_path in (False, True):
            for encoder_tp, failing_rank in ((1, 0), (2, 1)):
                pipeline.text_encoder_tp_size = encoder_tp
                local_error = ValueError("injected encoder failure")
                failing = True
                encode_calls = []
                broadcast_calls = []

                def encode(*args):
                    encode_calls.append(rank)
                    if failing and rank == failing_rank:
                        raise local_error
                    return expected if reference_path else (expected, tags)

                def broadcast(tensor, *, dtype):
                    broadcast_calls.append(dtype)
                    return original_broadcast(tensor, dtype=dtype)

                pipeline._encode_prompt_local = encode
                pipeline._encode_text_tokens = encode
                pipeline._broadcast_tensor_from_rank0 = broadcast

                def run_encode():
                    if reference_path:
                        return pipeline._encode_reference_text_tokens([11, 12], {})
                    return MiniMaxH3Pipeline._encode_prompt(pipeline, "test", [])[0]

                with pytest.raises(
                    RuntimeError, match=f"text encoding failed on rank {failing_rank}"
                ) as error:
                    run_encode()
                assert error.value.__cause__ is (local_error if rank == failing_rank else None)
                assert not broadcast_calls
                assert encode_calls == ([rank] if rank < encoder_tp else [])

                # Request handling catches the error and keeps workers alive.
                # A second request must complete on the same process group.
                failing = False
                torch.testing.assert_close(run_encode(), expected)
                assert broadcast_calls == (
                    [torch.float32] if reference_path else [torch.float32, torch.long]
                )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_text_encoder_failures_reach_all_ranks_and_allow_next_request(tmp_path: Path) -> None:
    mp.spawn(
        _text_encoder_failure_worker,
        args=((tmp_path / "encoder-error-group").as_uri(),),
        nprocs=4,
        join=True,
    )


def test_single_rank_text_encoder_error_is_preserved() -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    error = ValueError("injected tokenizer failure")
    with pytest.raises(ValueError) as raised:
        with pipeline._coordinate_text_encoder_errors():
            raise error
    assert raised.value is error


def test_tensor_parallel_text_encoder_encode_does_not_require_hf_config() -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline.pipeline_config.torch_dtype = torch.float32
    pipeline.text_encoder_tp_size = 2
    calls = []

    class FakeTensorParallelTextEncoder:
        def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
            calls.append(input_ids.clone())
            return torch.ones(1, input_ids.numel(), 4)

    pipeline.text_encoder = FakeTensorParallelTextEncoder()

    encoded = pipeline._encode_text_tokens([11, 12], {})

    assert encoded.shape == (1, 2, 4)
    assert torch.equal(calls[0], torch.tensor([[11, 12]]))


def test_tensor_parallel_text_encoder_rejects_qwen_vision_inputs() -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline.pipeline_config.torch_dtype = torch.float32
    pipeline.text_encoder_tp_size = 2
    pipeline.text_encoder = SimpleNamespace(encode=lambda input_ids: torch.ones(1, 1, 4))

    with pytest.raises(NotImplementedError, match="vision inputs"):
        pipeline._encode_text_tokens([11], {"pixel_values": torch.zeros(1)})


def test_ref2va_text_encoding_uses_broadcast_on_non_owner_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline.pipeline_config.torch_dtype = torch.float32
    pipeline.text_encoder_tp_size = 1
    sentinel = torch.full((1, 2, 4), 3.0)
    calls = []

    monkeypatch.setattr(MiniMaxH3Pipeline, "rank", property(lambda self: 1))
    monkeypatch.setattr(MiniMaxH3Pipeline, "world_size", property(lambda self: 2))
    monkeypatch.setattr(
        pipeline,
        "_encode_text_tokens",
        lambda token_ids, vision_inputs: calls.append((token_ids, vision_inputs)),
    )

    def broadcast(tensor: torch.Tensor | None, *, dtype: torch.dtype) -> torch.Tensor:
        calls.append(("broadcast", tensor, dtype))
        return sentinel

    monkeypatch.setattr(pipeline, "_broadcast_tensor_from_rank0", broadcast)

    encoded = pipeline._encode_reference_text_tokens([11, 12], {})

    assert encoded is sentinel
    assert calls == [("broadcast", None, torch.float32)]


def test_ref2va_tensor_parallel_text_encoder_rejects_vision_inputs() -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline.pipeline_config.torch_dtype = torch.float32
    pipeline.text_encoder_tp_size = 2

    with pytest.raises(NotImplementedError, match="Ref2VA"):
        pipeline._encode_reference_text_tokens([11], {"pixel_values": torch.zeros(1)})


def test_default_schedule_runs_49_joint_denoising_updates() -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    params = pipeline.default_generation_params
    assert params["num_inference_steps"] == 50
    params.update(height=32, width=32)
    pipeline.forward(prompt="a synthetic prompt", seed=42, **params)

    assert pipeline.transformer.forward_calls == 49
    for scheduler in (pipeline.scheduler, pipeline.audio_scheduler):
        assert len(scheduler.sigmas) == 50
        assert scheduler.sigmas[-1].item() == 0.0


def test_hf_download_is_scoped_to_the_supported_h3_components(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}
    model = "FastVideo/FastVideo-FastH3-8-Step-V2"
    revision = "3da2ddf"

    def _capture_partial_download(
        model: str,
        allow_patterns: list[str],
        revision: str | None = None,
    ) -> Path:
        captured.update(
            model=model,
            allow_patterns=allow_patterns,
            revision=revision,
        )
        return tmp_path

    def _reject_full_download(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("MiniMax-H3 checkpoints must not download the full repository")

    monkeypatch.setattr(
        "tensorrt_llm._torch.visual_gen.pipeline_loader.download_hf_partial",
        _capture_partial_download,
        raising=False,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.visual_gen.pipeline_loader.download_hf_model",
        _reject_full_download,
    )
    loader = PipelineLoader(VisualGenArgs(model=model, revision=revision), device="cpu")

    resolved = loader._resolve_checkpoint_dir(model)

    assert resolved == str(tmp_path)
    assert captured == {
        "model": model,
        "allow_patterns": [
            "modular_model_index.json",
            "fastvideo_inference.json",
            "checkpoint_content.json",
            "checkpoint_metadata.json",
            "LICENSE",
            "README.md",
            "transformer/*",
            "transformer_ref/*",
            "text_encoder/*",
            "tokenizer/*",
            "processor/*",
            "vae/*",
            "audio_vae/*",
            "scheduler/*",
            "audio_scheduler/*",
        ],
        "revision": revision,
    }


def test_infer_supports_a_last_frame_without_a_first_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    captured: dict[str, object] = {}
    marker = Image.new("RGB", (40, 30))

    def _return_marker(*args: object, **kwargs: object) -> Image.Image:
        del args, kwargs
        return marker

    monkeypatch.setattr(family_pipeline, "load_image", _return_marker)

    def _capture_forward(**kwargs: object) -> str:
        captured.update(kwargs)
        return "output"

    pipeline.forward = _capture_forward
    request = SimpleNamespace(
        prompt="finish at this frame",
        params=SimpleNamespace(
            negative_prompt=None,
            num_images_per_prompt=1,
            image_reference=[
                SimpleNamespace(content="/tmp/last.png", format="path", role="last_frame")
            ],
            extra_params=None,
            seed=42,
            height=768,
            width=1344,
            num_frames=124,
            frame_rate=24.0,
            num_inference_steps=4,
        ),
    )

    assert pipeline.infer(request) == "output"
    assert len(captured["keyframes"]) == 1
    assert captured["keyframes"][0].size == (40, 30)
    assert captured["keyframe_anchors"] == ("last",)


@pytest.mark.parametrize(
    "extra_params,expected",
    [(None, "pt"), ({"output_type": None}, "pt"), ({"output_type": "latent"}, "latent")],
)
def test_infer_unwraps_the_executor_single_prompt_list(
    extra_params: dict | None, expected: str
) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    captured: dict[str, object] = {}

    def _capture_forward(**kwargs: object) -> str:
        captured.update(kwargs)
        return "output"

    pipeline.forward = _capture_forward
    request = SimpleNamespace(
        prompt=["one public API prompt"],
        prepared_inputs={"keyframes": [], "keyframe_anchors": ()},
        params=SimpleNamespace(
            negative_prompt=None,
            num_images_per_prompt=1,
            image_reference=None,
            extra_params=extra_params,
            seed=0,
            height=128,
            width=128,
            num_frames=124,
            frame_rate=24.0,
            num_inference_steps=2,
        ),
    )

    assert pipeline.infer(request) == "output"
    assert captured["prompt"] == "one public API prompt"
    assert captured["output_type"] == expected


def test_prepare_request_derives_default_canvas_from_last_only_keyframe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    last_frame = Image.new("RGB", (512, 1024))

    def _return_last_frame(*args: object, **kwargs: object) -> Image.Image:
        del args, kwargs
        return last_frame

    monkeypatch.setattr(family_pipeline, "load_image", _return_last_frame)
    request = SimpleNamespace(
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(content="/tmp/portrait.png", format="path", role="last_frame")
            ],
            height=None,
            width=None,
            extra_params=None,
        ),
        prepared_inputs={},
    )

    pipeline.prepare_request(request)

    assert (request.params.height, request.params.width) == resolve_canvas_size(512, 1024)
    assert request.prepared_inputs["keyframes"] == [last_frame]
    assert request.prepared_inputs["keyframe_anchors"] == ("last",)


def test_prepare_request_uses_default_t2va_canvas_and_preserves_explicit_size() -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    default_request = SimpleNamespace(
        params=SimpleNamespace(
            image_reference=None,
            height=None,
            width=None,
            extra_params=None,
        ),
        prepared_inputs={},
    )
    explicit_request = SimpleNamespace(
        params=SimpleNamespace(
            image_reference=None,
            height=512,
            width=768,
            extra_params=None,
        ),
        prepared_inputs={},
    )

    pipeline.prepare_request(default_request)
    pipeline.prepare_request(explicit_request)

    assert (default_request.params.height, default_request.params.width) == resolve_canvas_size(
        16, 9
    )
    assert (explicit_request.params.height, explicit_request.params.width) == (512, 768)
    assert pipeline.default_generation_params["height"] is None
    assert pipeline.default_generation_params["width"] is None


def test_prepare_request_rejects_partial_canvas_override() -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    request = SimpleNamespace(
        params=SimpleNamespace(
            image_reference=None,
            height=768,
            width=None,
            extra_params=None,
        ),
        prepared_inputs={},
    )

    with pytest.raises(ValueError, match="height and width must be set together"):
        pipeline.prepare_request(request)


def test_prepare_request_applies_exif_orientation_for_implicit_canvas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    from io import BytesIO

    from tensorrt_llm.inputs import media_io as inputs_media_io
    from tensorrt_llm.inputs import utils as inputs_utils

    pipeline = _SyntheticMiniMaxH3Pipeline()

    def _asymmetric_image(
        mode: str, size: tuple[int, int], *, transparent_bottom_left: bool = False
    ) -> Image.Image:
        bg = (0, 0, 255, 255) if mode == "RGBA" else (0, 0, 255)
        marker = (255, 0, 0, 255) if mode == "RGBA" else (255, 0, 0)
        image = Image.new(mode, size, color=bg)
        for y in range(12):
            for x in range(12):
                image.putpixel((x, y), marker)
        if transparent_bottom_left and mode == "RGBA":
            for y in range(size[1] - 12, size[1]):
                for x in range(12):
                    image.putpixel((x, y), (0, 0, 0, 0))
        return image

    def _encode_image(
        mode: str,
        size: tuple[int, int],
        fmt: str,
        orientation: int | None = None,
        *,
        transparent_bottom_left: bool = False,
    ) -> bytes:
        buf = BytesIO()
        image = _asymmetric_image(
            mode, size, transparent_bottom_left=transparent_bottom_left
        )
        save_kwargs: dict[str, Any] = {"format": fmt}
        if orientation is not None:
            exif = image.getexif()
            exif[0x0112] = orientation
            save_kwargs["exif"] = exif
        image.save(buf, **save_kwargs)
        return buf.getvalue()

    def _assert_top_right_red_only(image: Image.Image) -> None:
        w, h = image.size
        dx = max(1, w // 10)
        dy = max(1, h // 10)
        tr = image.getpixel((w - 1 - dx, dy))
        tl = image.getpixel((dx, dy))
        bl = image.getpixel((dx, h - 1 - dy))
        br = image.getpixel((w - 1 - dx, h - 1 - dy))
        assert tr[0] > 200 and tr[1] < 50 and tr[2] < 50
        for corner in (tl, bl, br):
            assert corner[2] > 200 and corner[0] < 50 and corner[1] < 50

    exif_rotated_bytes = _encode_image("RGB", (40, 30), "JPEG", orientation=6)
    ordinary_bytes = _encode_image("RGB", (40, 30), "JPEG")
    rgba_png_path = tmp_path / "rotated_rgba.png"
    rgba_png_path.write_bytes(_encode_image("RGBA", (40, 30), "PNG", orientation=6))
    rgba_transparent_png_bytes = _encode_image(
        "RGBA", (40, 30), "PNG", orientation=6, transparent_bottom_left=True
    )
    rgba_data_url = (
        "data:image/png;base64," + base64.b64encode(rgba_transparent_png_bytes).decode("ascii")
    )

    implicit_exif_request = SimpleNamespace(
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(content=exif_rotated_bytes, format="bytes", role="first_frame")
            ],
            height=None,
            width=None,
            extra_params=None,
        ),
        prepared_inputs={},
    )
    implicit_ordinary_request = SimpleNamespace(
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(content=ordinary_bytes, format="bytes", role="first_frame")
            ],
            height=None,
            width=None,
            extra_params=None,
        ),
        prepared_inputs={},
    )
    explicit_exif_request = SimpleNamespace(
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(content=exif_rotated_bytes, format="bytes", role="first_frame")
            ],
            height=512,
            width=768,
            extra_params=None,
        ),
        prepared_inputs={},
    )
    pil_exif_request = SimpleNamespace(
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(
                    content=Image.open(BytesIO(exif_rotated_bytes)),
                    format="pil",
                    role="first_frame",
                )
            ],
            height=None,
            width=None,
            extra_params=None,
        ),
        prepared_inputs={},
    )
    pil_rgba_request = SimpleNamespace(
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(
                    content=Image.open(BytesIO(rgba_transparent_png_bytes)),
                    format="pil",
                    role="first_frame",
                )
            ],
            height=None,
            width=None,
            extra_params=None,
        ),
        prepared_inputs={},
    )
    rgba_file_uri_request = SimpleNamespace(
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(content=rgba_png_path.as_uri(), format="url", role="first_frame")
            ],
            height=None,
            width=None,
            extra_params=None,
        ),
        prepared_inputs={},
    )
    rgba_path_request = SimpleNamespace(
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(content=str(rgba_png_path), format="path", role="first_frame")
            ],
            height=None,
            width=None,
            extra_params=None,
        ),
        prepared_inputs={},
    )
    rgba_data_url_request = SimpleNamespace(
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(content=rgba_data_url, format="url", role="first_frame")
            ],
            height=None,
            width=None,
            extra_params=None,
        ),
        prepared_inputs={},
    )

    pipeline.prepare_request(implicit_exif_request)
    pipeline.prepare_request(implicit_ordinary_request)
    pipeline.prepare_request(explicit_exif_request)
    pipeline.prepare_request(pil_exif_request)
    pipeline.prepare_request(pil_rgba_request)
    pipeline.prepare_request(rgba_file_uri_request)
    pipeline.prepare_request(rgba_path_request)
    pipeline.prepare_request(rgba_data_url_request)

    portrait_canvas = resolve_canvas_size(30, 40)
    landscape_canvas = resolve_canvas_size(40, 30)

    # EXIF orientation-6 JPEG bytes: 90 deg CW (top-left red -> top-right red) and no double rotation
    exif_frame = implicit_exif_request.prepared_inputs["keyframes"][0]
    assert exif_frame.size == (30, 40)
    _assert_top_right_red_only(exif_frame)
    assert (
        implicit_exif_request.params.height,
        implicit_exif_request.params.width,
    ) == portrait_canvas
    prepared_frames = pipeline._prepare_keyframes(
        implicit_exif_request.prepared_inputs["keyframes"],
        implicit_exif_request.prepared_inputs["keyframe_anchors"],
        implicit_exif_request.params.height,
        implicit_exif_request.params.width,
    )
    assert prepared_frames[0].size == (portrait_canvas[1], portrait_canvas[0])
    _assert_top_right_red_only(prepared_frames[0])

    # Ordinary 40x30 JPEG without EXIF
    assert implicit_ordinary_request.prepared_inputs["keyframes"][0].size == (40, 30)
    assert (
        implicit_ordinary_request.params.height,
        implicit_ordinary_request.params.width,
    ) == landscape_canvas

    # Explicit height/width preserved on EXIF-rotated JPEG
    assert explicit_exif_request.prepared_inputs["keyframes"][0].size == (30, 40)
    assert (explicit_exif_request.params.height, explicit_exif_request.params.width) == (512, 768)

    # EXIF-oriented PIL.Image input
    pil_frame = pil_exif_request.prepared_inputs["keyframes"][0]
    assert pil_frame.size == (30, 40)
    _assert_top_right_red_only(pil_frame)
    assert (pil_exif_request.params.height, pil_exif_request.params.width) == portrait_canvas

    # EXIF-oriented RGBA PNG file path preserves EXIF before RGB conversion
    rgba_frame = rgba_path_request.prepared_inputs["keyframes"][0]
    assert rgba_frame.size == (30, 40)
    _assert_top_right_red_only(rgba_frame)
    assert (rgba_path_request.params.height, rgba_path_request.params.width) == portrait_canvas

    # EXIF-oriented RGBA PNG base64 data URL preserves EXIF and composites alpha onto white
    data_url_frame = rgba_data_url_request.prepared_inputs["keyframes"][0]
    assert data_url_frame.size == (30, 40)
    assert (
        rgba_data_url_request.params.height,
        rgba_data_url_request.params.width,
    ) == portrait_canvas
    assert data_url_frame.getpixel((27, 2)) == (255, 0, 0)
    assert data_url_frame.getpixel((2, 2)) == (255, 255, 255)
    assert data_url_frame.getpixel((2, 37)) == (0, 0, 255)
    assert data_url_frame.getpixel((27, 37)) == (0, 0, 255)

    # EXIF-oriented transparent RGBA PNG PIL.Image input composites alpha onto white
    pil_rgba_frame = pil_rgba_request.prepared_inputs["keyframes"][0]
    assert pil_rgba_frame.size == (30, 40)
    assert (pil_rgba_request.params.height, pil_rgba_request.params.width) == portrait_canvas
    assert pil_rgba_frame.tobytes() == data_url_frame.tobytes()

    # EXIF-oriented RGBA PNG file:// URI preserves EXIF before RGB conversion
    file_uri_frame = rgba_file_uri_request.prepared_inputs["keyframes"][0]
    assert file_uri_frame.size == (30, 40)
    _assert_top_right_red_only(file_uri_frame)
    assert (
        rgba_file_uri_request.params.height,
        rgba_file_uri_request.params.width,
    ) == portrait_canvas

    # Exercise real HTTP image decoding, including alpha compositing.
    http_images = {
        "https://example.com/rotated.jpg": exif_rotated_bytes,
        "https://example.com/rotated.png": rgba_transparent_png_bytes,
    }

    def _fake_safe_request_get(url: str, **kwargs: object) -> object:
        del kwargs
        return SimpleNamespace(content=http_images[url])

    monkeypatch.setattr(inputs_media_io, "_safe_request_get", _fake_safe_request_get)
    http_exif_request = SimpleNamespace(
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(
                    content="https://example.com/rotated.jpg", format="url", role="first_frame"
                )
            ],
            height=None,
            width=None,
            extra_params=None,
        ),
        prepared_inputs={},
    )
    pipeline.prepare_request(http_exif_request)
    http_frame = http_exif_request.prepared_inputs["keyframes"][0]
    assert http_frame.size == (30, 40)
    _assert_top_right_red_only(http_frame)
    assert (
        http_exif_request.params.height,
        http_exif_request.params.width,
    ) == portrait_canvas
    assert portrait_canvas == (1024, 768)
    http_prepared = pipeline._prepare_keyframes(
        http_exif_request.prepared_inputs["keyframes"],
        http_exif_request.prepared_inputs["keyframe_anchors"],
        http_exif_request.params.height,
        http_exif_request.params.width,
    )
    assert http_prepared[0].size == (portrait_canvas[1], portrait_canvas[0])
    _assert_top_right_red_only(http_prepared[0])

    # The existing loader behavior is unchanged unless orientation is requested.
    png_url = "https://example.com/rotated.png"
    assert inputs_utils.load_image(png_url).size == (40, 30)
    http_exif_request.params.image_reference[0].content = png_url
    http_exif_request.params.height = None
    http_exif_request.params.width = None
    http_exif_request.prepared_inputs = {}
    pipeline.prepare_request(http_exif_request)
    http_png_frame = http_exif_request.prepared_inputs["keyframes"][0]
    assert http_png_frame.size == (30, 40)
    assert (http_exif_request.params.height, http_exif_request.params.width) == portrait_canvas
    assert http_png_frame.tobytes() == data_url_frame.tobytes()
    http_png_prepared = pipeline._prepare_keyframes(
        http_exif_request.prepared_inputs["keyframes"],
        http_exif_request.prepared_inputs["keyframe_anchors"],
        http_exif_request.params.height,
        http_exif_request.params.width,
    )
    assert http_png_prepared[0].size == (portrait_canvas[1], portrait_canvas[0])
    expected_png = data_url_frame.resize(
        (portrait_canvas[1], portrait_canvas[0]), Image.Resampling.LANCZOS
    )
    assert http_png_prepared[0].tobytes() == expected_png.tobytes()


@pytest.mark.parametrize(
    ("velocity", "match"),
    [
        (torch.zeros(1, 4, 2), "all zeros"),
        (torch.full((1, 4, 2), float("nan")), "not finite"),
        (torch.full((1, 4, 2), float("inf")), "not finite"),
    ],
)
def test_denoise_step_rejects_unusable_velocity(velocity: torch.Tensor, match: str) -> None:
    """A blank or non-finite velocity must fail loudly, not decode to black."""
    with pytest.raises(RuntimeError, match=match):
        family_pipeline._check_denoise_step(velocity, "video", 3)


def test_denoise_step_accepts_a_normal_velocity() -> None:
    family_pipeline._check_denoise_step(torch.randn(1, 4, 2), "video", 3)


@pytest.mark.parametrize("generated_value,condition_value", [(0.0, 1.0), (1.0, float("nan"))])
def test_denoise_validates_only_generated_rows(
    monkeypatch: pytest.MonkeyPatch, generated_value: float, condition_value: float
) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    # A 32x32 image becomes 16x16 latents, or 64 rows of 2x2 patches.
    condition_rows = 64
    monkeypatch.setattr(pipeline, "_encode_keyframes", lambda *args: torch.zeros(condition_rows, 8))

    class ConditionedTransformer(_FakeMiniMaxH3Transformer):
        def forward(
            self,
            *,
            hidden_states: torch.Tensor,
            audio_hidden_states: torch.Tensor,
            **kwargs: object,
        ):
            video = torch.full_like(hidden_states, generated_value)
            video[:, :condition_rows] = condition_value
            return video, torch.ones_like(audio_hidden_states)

    pipeline.transformer = ConditionedTransformer()
    request = dict(
        prompt="test",
        seed=42,
        height=32,
        width=32,
        num_frames=124,
        frame_rate=24.0,
        num_inference_steps=2,
        keyframes=[Image.new("RGB", (32, 32))],
        keyframe_anchors=("first",),
    )
    if generated_value == 0:
        with pytest.raises(RuntimeError, match="all zeros"):
            pipeline.forward(**request)
    else:
        assert pipeline.forward(**request).video.shape[1] == 124


def _png_bytes(color: tuple[int, int, int] = (10, 20, 30)) -> bytes:
    """A real PNG payload, matching what prepare_reference_slots hands a worker."""
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def test_keyframes_decode_resolved_reference_bytes() -> None:
    """References reach the worker as bytes, not paths.

    ``prepare_reference_slots`` rewrites every reference to ``format="bytes"``
    before the request is broadcast, so decoding must not route through the
    URL/path loader.
    """
    payload = _png_bytes()
    req = SimpleNamespace(
        prompt="a test prompt",
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(content=payload, format="bytes", role="first_frame"),
                SimpleNamespace(content=payload, format="bytes", role="last_frame"),
            ],
            extra_params=None,
        ),
    )
    pipeline = _SyntheticMiniMaxH3Pipeline()
    keyframes, anchors = pipeline._load_request_keyframes(req)

    assert anchors == ("first", "last")
    assert [image.size for image in keyframes] == [(64, 64), (64, 64)]
    assert all(image.mode == "RGB" for image in keyframes)


@pytest.mark.parametrize(
    ("roles", "expected_anchors"),
    [
        ((), ()),
        (("first_frame",), ("first",)),
        (("last_frame",), ("last",)),
        (("first_frame", "last_frame"), ("first", "last")),
        # Declaration order must not change the emitted anchor order: the first
        # keyframe is stretched and the rest cropped (`stretch=index == 0`).
        (("last_frame", "first_frame"), ("first", "last")),
    ],
)
def test_every_supported_keyframe_combination(
    roles: tuple[str, ...], expected_anchors: tuple[str, ...]
) -> None:
    """T2VA, first-only, last-only and first+last are all reachable."""
    payload = _png_bytes()
    req = SimpleNamespace(
        prompt="a test prompt",
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(content=payload, format="bytes", role=role) for role in roles
            ]
            or None,
            extra_params=None,
        ),
    )
    keyframes, anchors = _SyntheticMiniMaxH3Pipeline()._load_request_keyframes(req)

    assert anchors == expected_anchors
    assert len(keyframes) == len(expected_anchors)


def test_keyframe_reference_requires_an_explicit_role() -> None:
    """Both roles are optional, so upstream validation cannot infer one.

    There is no positional fallback: an unroled reference is rejected rather
    than silently treated as the first frame.
    """
    req = SimpleNamespace(
        prompt="a test prompt",
        params=SimpleNamespace(
            image_reference=[SimpleNamespace(content=_png_bytes(), format="bytes", role=None)],
            extra_params=None,
        ),
    )
    with pytest.raises(ValueError, match="requires role"):
        _SyntheticMiniMaxH3Pipeline()._load_request_keyframes(req)


def test_keyframe_reference_rejects_a_duplicate_role() -> None:
    payload = _png_bytes()
    req = SimpleNamespace(
        prompt="a test prompt",
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(content=payload, format="bytes", role="last_frame"),
                SimpleNamespace(content=payload, format="bytes", role="last_frame"),
            ],
            extra_params=None,
        ),
    )
    with pytest.raises(ValueError, match="single last_frame"):
        _SyntheticMiniMaxH3Pipeline()._load_request_keyframes(req)


def test_keyframe_reference_role_must_be_a_keyframe_slot() -> None:
    req = SimpleNamespace(
        prompt="a test prompt",
        params=SimpleNamespace(
            image_reference=[
                SimpleNamespace(content=_png_bytes(), format="bytes", role="reference")
            ],
            extra_params=None,
        ),
    )
    with pytest.raises(ValueError, match="first_frame"):
        _SyntheticMiniMaxH3Pipeline()._load_request_keyframes(req)


@pytest.mark.parametrize("workflow", ["fl2va", "ref2va"])
def test_h3_workflow_reference_slots(workflow: str) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline.workflow = workflow
    slots = pipeline.ref_slot_specs
    if workflow == "ref2va":
        assert set(slots) == {"image_reference", "video_reference", "audio_reference"}
        assert slots["image_reference"].roles[0].max == 9
        assert slots["video_reference"].roles[0].max == 3
        assert "reference_order" in pipeline.extra_param_specs
    else:
        assert set(slots) == {"image_reference"}
        assert set(pipeline.extra_param_specs) == {"output_type"}


@pytest.mark.parametrize(
    "order",
    ["image:0", ["image"], ["image:-1"], ["image:00"], ["image:0", "image:0"], ["unknown:0"], [1]],
)
def test_ref2va_invalid_reference_order(order: object) -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.ref2va import (
        validate_reference_order,
    )

    with pytest.raises(ValueError):
        validate_reference_order(order)


@pytest.mark.parametrize("order", [None, ["video:0", "image:1", "audio:0", "image:0"]])
def test_ref2va_cross_modality_order(
    monkeypatch: pytest.MonkeyPatch, order: list[str] | None
) -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline import ref2va

    params = SimpleNamespace(
        image_reference=[
            SimpleNamespace(role="reference", content="a"),
            SimpleNamespace(role="reference", content="b"),
        ],
        video_reference=[SimpleNamespace(role="reference", content="v")],
        audio_reference=[SimpleNamespace(role="reference", content="s")],
        extra_params={"reference_order": order},
    )
    monkeypatch.setattr(ref2va, "_decode_reference", lambda kind, content: (kind, content))
    actual = ref2va.load_references(params)
    expected = [("image", "a"), ("image", "b"), ("video", "v"), ("audio", "s")]
    if order:
        expected = [expected[i] for i in (2, 1, 3, 0)]
    assert actual == expected
    params.extra_params = {"reference_order": ["image:0"]}
    with pytest.raises(ValueError, match="every supplied"):
        ref2va.load_references(params)


def test_ref2va_image_bytes() -> None:
    from io import BytesIO

    from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.ref2va import (
        load_references,
    )

    stream = BytesIO()
    Image.new("RGB", (32, 64), "red").save(stream, format="PNG")
    params = SimpleNamespace(
        image_reference=[SimpleNamespace(role="reference", content=stream.getvalue())],
        extra_params={},
    )
    refs = load_references(params)
    ref = refs[0]
    assert isinstance(ref, MiniMaxH3ImageReference)
    image = ref.image
    assert isinstance(image, Image.Image)
    assert image.size == (32, 64)
    assert image.getpixel((0, 0)) == (255, 0, 0)


def test_ref2va_groups_vae_stages_preserving_reference_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline import ref2va

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._device = torch.device("cpu")
    pipeline._cuda_graph_runners = {}
    pipeline.pipeline_config = SimpleNamespace(
        cpu_offload_config=SimpleNamespace(enable=True, stages=None, pin_memory=False)
    )
    pipeline.text_encoder = None
    pipeline.transformer = torch.nn.Linear(1, 1)
    pipeline.transformer.config = SimpleNamespace(patch_size=(1, 1))
    pipeline.vae = torch.nn.Linear(1, 1)
    pipeline.vae.spatial_compression_ratio = 8
    pipeline.audio_vae = torch.nn.Linear(1, 1)
    pipeline.audio_vae.config = SimpleNamespace(
        sampling_rate=32000, latent_channels=2, latents_mean=[0.0, 0.0], latents_std=[1.0, 1.0]
    )
    pipeline.processor = pipeline.tokenizer = None
    pipeline.offloader = PipelineOffloader(pipeline)
    pipeline.initialize_offload_pipeline()
    manager = pipeline.offloader.offload_pipeline.manager
    stage = manager.stage
    transitions = []
    visual_order, audio_order = [], []

    def record_stage(name: str) -> None:
        if manager.active_stage_name != name:
            transitions.append(name)
        stage(name)

    def encode_visual(pixels: torch.Tensor) -> torch.Tensor:
        with pipeline.offloader.context_if_requested("vae"):
            assert manager.active_stage_name == "vae"
            value = float(pixels[0, 0, 0, 0, 0].item())
            visual_order.append(value)
            return torch.full((1, 2, 1, 2, 2), value)

    def encode_audio(audio: torch.Tensor, return_dict: bool) -> tuple:
        assert manager.active_stage_name == "audio_vae"
        value = audio[0, 0, 0].item()
        audio_order.append(value)
        return (SimpleNamespace(mode=lambda: torch.full((1, 2, 3), value)),)

    monkeypatch.setattr(manager, "stage", record_stage)
    pipeline._encode_visual_condition = encode_visual
    pipeline.audio_vae.encode = encode_audio
    pipeline._encode_reference_text_tokens = lambda ids, vision: torch.ones(1, 2, 4)
    pipeline._prepare_condition_rows = lambda latents, generator: torch.cat(latents)
    monkeypatch.setattr(ref2va, "normalize_references", lambda refs, *args: refs)
    monkeypatch.setattr(ref2va, "_gather_vision_features", lambda *args: ({}, [], [], []))
    monkeypatch.setattr(ref2va, "_build_presentation", lambda *args: ([1, 2], [0, 0]))
    layouts = []
    monkeypatch.setattr(ref2va, "build_reference_sequence", lambda *args: layouts.append(args))
    references = [
        SimpleNamespace(
            kind="video",
            has_audio=True,
            frames=torch.full((4, 16, 16, 3), value, dtype=torch.uint8).numpy(),
            audio=torch.full((2, 4), float(value)),
        )
        for value in (2, 1)
    ]
    try:
        _, _, visual, audio = ref2va.prepare_references(
            pipeline, references, "prompt", 128, 128, 124, torch.Generator()
        )
        assert transitions == ["vae", "audio_vae"]
        assert visual_order == audio_order == [2, 1]
        torch.testing.assert_close(visual[:, 0, 0, 0, 0], torch.tensor([2.0, 1.0]))
        torch.testing.assert_close(audio, torch.tensor([[2.0, 2.0]] * 3 + [[1.0, 1.0]] * 3))
        assert layouts[0][1] == [("video", True), ("video", True)]
        assert layouts[0][2:4] == ([(1, 2, 2), (1, 2, 2)], [3, 3])
    finally:
        pipeline.offloader.cleanup()


def test_ref2va_freezes_audio_and_video_conditions(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.packing import (
        MiniMaxH3PackedSequence,
    )

    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline.workflow = "ref2va"
    pipeline._seacache_config = SeaCacheConfig()
    captured = []
    layouts = []
    row_timesteps = []

    def prepare(
        pipeline: _SyntheticMiniMaxH3Pipeline,
        refs: list,
        prompt: str,
        height: int,
        width: int,
        frames: int,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, MiniMaxH3PackedSequence, torch.Tensor, torch.Tensor]:
        # Synthetic target geometry is deliberately small, with one frozen row
        # in each modality. Layout indices need only match that row schedule.
        layout = MiniMaxH3PackedSequence(
            sequence_length=5,
            position_ids=torch.zeros(5, 3, dtype=torch.float64),
            token_tags=torch.tensor([1, 0, 2, 2, 0]),
            video_indices=torch.tensor([1, 4]),
            audio_indices=torch.tensor([2, 3]),
            text_indices=torch.tensor([0]),
            num_condition_video_rows=1,
            num_condition_audio_rows=1,
        )
        layouts.append(layout)
        return torch.ones(1, 1, 4), layout, torch.full((1, 8), 7.0), torch.full((1, 3), 9.0)

    monkeypatch.setattr(h3_pipeline, "prepare_references", prepare)
    original = _FakeMiniMaxH3Transformer.forward

    def observe(
        self: _FakeMiniMaxH3Transformer, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert "stack_cache" not in kwargs
        captured.append(
            (kwargs["hidden_states"][:, :1].clone(), kwargs["audio_hidden_states"][:, :1].clone())
        )
        row_timesteps.append((kwargs["conditioning_timesteps"], kwargs["timestep_indices"]))
        return original(self, **kwargs)

    monkeypatch.setattr(_FakeMiniMaxH3Transformer, "forward", observe)
    pipeline.forward(
        prompt="subject",
        seed=42,
        height=32,
        width=32,
        num_frames=124,
        frame_rate=24.0,
        num_inference_steps=4,
        references=[object()],
    )
    assert len(captured) > 1
    for video, audio in captured:
        assert (video == 7).all()
        assert (audio == 9).all()
    # Condition rows keep their own times: video at max(t, noise augmentation), audio at 1.
    (layout,) = layouts
    for (values, indices), video_time, audio_time in zip(
        row_timesteps, pipeline.scheduler.timesteps, pipeline.audio_scheduler.timesteps, strict=True
    ):
        expected_values, expected_indices = build_row_timesteps(
            layout,
            float(video_time),
            float(audio_time),
            max(float(video_time), MINIMAX_H3_KEYFRAME_NOISE_AUG),
            1.0,
        )
        assert values.numpy().tobytes() == expected_values.numpy().tobytes()
        assert indices.numpy().tobytes() == expected_indices.numpy().tobytes()


@pytest.mark.parametrize("workflow,hidden_size", [("fl2va", 32), ("ref2va", 64)])
def test_ref2va_selects_its_own_transformer_config(
    tmp_path: Path, workflow: str, hidden_size: int
) -> None:
    for name, size in (("transformer", 32), ("transformer_ref", 64)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps({"hidden_size": size}))
    (tmp_path / "modular_model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "MiniMaxH3ModularPipeline",
                "transformer": ["diffusers", "MiniMaxH3Transformer3DModel"],
                "transformer_ref": ["diffusers", "MiniMaxH3Transformer3DModel"],
            }
        )
    )
    config = DiffusionPipelineConfig.from_pretrained(
        str(tmp_path), pipeline_config={"workflow": workflow}
    )
    assert config.primary_pretrained_config.hidden_size == hidden_size
    assert config.extra_attrs["workflow"] == workflow


def test_ref2va_requires_correct_partition(tmp_path: Path) -> None:
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text('{"hidden_size": 32}')
    (tmp_path / "modular_model_index.json").write_text(
        json.dumps(
            {
                "transformer": ["diffusers", "MiniMaxH3Transformer3DModel"],
            }
        )
    )
    with pytest.raises(ValueError, match="transformer_ref checkpoint"):
        DiffusionPipelineConfig.from_pretrained(
            str(tmp_path), pipeline_config={"workflow": "ref2va"}
        )
    with pytest.raises(ValueError, match="workflow"):
        DiffusionPipelineConfig.from_pretrained(str(tmp_path), pipeline_config={"workflow": "typo"})


def test_ref2va_loads_ref_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline.workflow = "ref2va"
    pipeline.mapping = object()
    captured = {}

    def load(
        loader: h3_pipeline.WeightLoader, checkpoint: str, mapping: object
    ) -> dict[str, torch.Tensor]:
        captured.update(components=loader.components, checkpoint=checkpoint, mapping=mapping)
        return {"sentinel": torch.ones(1)}

    monkeypatch.setattr(h3_pipeline.WeightLoader, "load_weights", load)
    result = pipeline.load_transformer_weights("checkpoint")
    assert captured == {
        "components": ["transformer_ref"],
        "checkpoint": "checkpoint",
        "mapping": pipeline.mapping,
    }
    assert "sentinel" in result


@pytest.mark.parametrize(
    "kinds",
    [
        [],
        ["audio"],
        ["image"] * 10,
        ["video"] * 4,
        ["image"] + ["audio"] * 4,
        ["image"] * 9 + ["video"] * 3 + ["audio"],
    ],
)
def test_ref2va_rejects_invalid_reference_combinations(kinds: list[str]) -> None:
    from diffusers.modular_pipelines.minimax_h3.references import (
        MiniMaxH3AudioReference,
        MiniMaxH3ImageReference,
        MiniMaxH3VideoReference,
    )

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.ref2va import (
        normalize_references,
    )

    refs = {
        "image": MiniMaxH3ImageReference(Image.new("RGB", (32, 32))),
        "video": MiniMaxH3VideoReference(frames=[]),
        "audio": MiniMaxH3AudioReference(torch.zeros(2, 32000), 32000),
    }
    with pytest.raises(ValueError):
        normalize_references([refs[kind] for kind in kinds], 124, 32000)


@pytest.mark.parametrize(
    "order", itertools.permutations(("image", "audio", "video", "video_audio"))
)
def test_ref2va_native_layout_matches_diffusers(order: tuple[str, ...]) -> None:
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3Ref2VAPrepareLayoutStep,
    )

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.packing import (
        build_reference_sequence,
    )

    refs = [
        SimpleNamespace(
            kind="video" if kind == "video_audio" else kind,
            has_audio=kind in ("audio", "video_audio"),
        )
        for kind in order
    ]
    visuals = [
        torch.empty(1, 2, 1 if ref.kind == "image" else 17, 8, 12)
        for ref in refs
        if ref.kind != "audio"
    ]
    audios = [torch.empty(42, 3) for ref in refs if ref.has_audio]
    tags = torch.tensor([1, 0, 1])
    actual = build_reference_sequence(
        tags,
        [(ref.kind, ref.has_audio) for ref in refs],
        [tuple(x.shape[2:]) for x in visuals],
        [x.shape[0] for x in audios],
        37,
        8,
        12,
        207,
        (1, 2, 2),
    )
    expected = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
        tags, refs, visuals, audios, 37, 8, 12, 207, (1, 2, 2), 2, 2, 0
    )
    for name, value in zip(
        ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices"),
        expected[:5],
    ):
        torch.testing.assert_close(getattr(actual, name), value, rtol=0, atol=0)
    assert (actual.num_condition_video_rows, actual.num_condition_audio_rows) == expected[5:]


def _ulysses_pipeline_config(world_size: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        mapping=SimpleNamespace(world_size=1, tp_size=1),
        parallel=SimpleNamespace(parallel_vae_size=1),
        visual_gen_mapping=_ulysses_mapping(world_size),
        attention=SimpleNamespace(backend="VANILLA", quant_attention_config=None),
        cache=None,
        cpu_offload_config=SimpleNamespace(enable=False),
        cuda_graph=SimpleNamespace(enable=False),
        extra_attrs={},
    )


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_pipeline_accepts_pure_ulysses(monkeypatch: pytest.MonkeyPatch, world_size: int) -> None:
    initialized = []

    def initialize(self, config):
        torch.nn.Module.__init__(self)
        initialized.append(config)

    monkeypatch.setattr(family_pipeline.BasePipeline, "__init__", initialize)
    config = _ulysses_pipeline_config(world_size)
    MiniMaxH3Pipeline(config)
    assert initialized == [config]


@pytest.mark.parametrize(
    "field,value",
    [
        ("cfg_size", 2),
        ("ulysses_size", 4),
        ("cp_size", 2),
        ("ring_size", 2),
        ("attn2d_row_size", 2),
        ("attn2d_col_size", 2),
        ("missing_mapping", True),
    ],
)
def test_pipeline_rejects_unsupported_ulysses_topology(field: str, value: int) -> None:
    config = _ulysses_pipeline_config()
    if field == "missing_mapping":
        config.visual_gen_mapping = None
        config.mapping.world_size = 8
    else:
        setattr(config.visual_gen_mapping, field, value)
        if field != "ulysses_size":
            config.visual_gen_mapping.world_size *= value
    with pytest.raises(NotImplementedError, match="tensor parallelism and Ulysses"):
        MiniMaxH3Pipeline(config)


def _recipe(deco_attention: bool) -> BaseQuantAttentionConfig:
    if deco_attention:
        return DeCoQuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8")
    return QuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8")


@pytest.mark.parametrize(
    ("backend", "recipe"),
    [
        ("CUTEDSL", QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8")),
        ("CUDNN", None),
        ("FLASHINFER", _recipe(False)),
    ],
    ids=["quantized-CUTEDSL", "CUDNN", "quantized-FLASHINFER"],
)
def test_pipeline_rejects_unvalidated_ulysses_attention(
    backend: str, recipe: BaseQuantAttentionConfig | None
) -> None:
    config = _ulysses_pipeline_config()
    config.attention.backend = backend
    config.attention.quant_attention_config = recipe
    with pytest.raises(NotImplementedError, match="VANILLA"):
        MiniMaxH3Pipeline(config)


@pytest.mark.parametrize(
    ("backend", "world_size", "recipe"),
    [
        (
            "CUTEDSL",
            1,
            QuantAttentionConfig(
                qk_dtype="fp8", v_dtype="fp8", ignore=["transformer_blocks.0.attn"]
            ),
        ),
        ("CUTEDSL", 1, QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8", ignore_steps=[0])),
        (
            "CUTEDSL",
            2,
            DeCoQuantAttentionConfig(
                qk_dtype="nvfp4",
                v_dtype="fp8",
                ignore=["transformer_blocks.0.attn"],
            ),
        ),
        (
            "CUTEDSL",
            2,
            DeCoQuantAttentionConfig(
                qk_dtype="nvfp4",
                v_dtype="fp8",
                ignore_steps=[0],
            ),
        ),
    ],
    ids=["ignore", "ignore_steps", "deco-ulysses-ignore", "deco-ulysses-ignore-steps"],
)
def test_pipeline_accepts_attention_quant_exclusions(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    world_size: int,
    recipe: QuantAttentionConfig | DeCoQuantAttentionConfig,
) -> None:
    initialized = []
    monkeypatch.setattr(
        family_pipeline.BasePipeline,
        "__init__",
        lambda self, cfg: (torch.nn.Module.__init__(self), initialized.append(cfg))[1],
    )
    config = _ulysses_pipeline_config(world_size)
    config.attention.backend = backend
    config.attention.quant_attention_config = recipe
    MiniMaxH3Pipeline(config)
    assert initialized == [config]


def test_h3_forward_prepares_unquantized_static_context_for_ignore_steps() -> None:
    """When attention ignore_steps is active, refiner static_context tracks step_context."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
        H3ScheduledQuantAttention,
        H3StepContext,
        H3VanillaAttention,
    )
    from tensorrt_llm._torch.visual_gen.quantization.transformer_quant_dispatcher import (
        TransformerQuantSchedule,
    )

    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline._transformer_quant_schedules = {
        "transformer": TransformerQuantSchedule(attention=frozenset({0}))
    }
    quant_child = H3VanillaAttention(num_heads=2, head_dim=16)
    unquant_child = H3VanillaAttention(num_heads=2, head_dim=16)
    scheduled = H3ScheduledQuantAttention(quantized=quant_child, unquantized=unquant_child)
    observed_active: list[object] = []
    observed_contexts: list[object] = []
    orig_forward = pipeline.transformer.forward

    def _recording_forward(**kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        step_ctx = kwargs.get("step_context")
        assert isinstance(step_ctx, H3StepContext)
        observed_contexts.append(step_ctx)
        observed_active.append(scheduled.resolve_adapter(step_ctx))
        return orig_forward(**kwargs)

    pipeline.transformer.forward = _recording_forward  # type: ignore[method-assign]

    pipeline.forward(
        prompt="a sunny park",
        seed=0,
        height=32,
        width=32,
        num_frames=124,
        frame_rate=24.0,
        num_inference_steps=3,
    )
    # Static context was prepared once quantized (False) and once unquantized (True), and each
    # step received the context prepared for its exact attention_quant_ignored flag.
    assert pipeline.transformer.static_context_calls == 2
    assert pipeline.transformer.static_context_ignored_flags == [False, True]
    assert len(pipeline.transformer.seen_static_contexts) == 2
    assert (
        pipeline.transformer.seen_static_contexts[0]
        is pipeline.transformer.prepared_static_contexts[True]
    )
    assert (
        pipeline.transformer.seen_static_contexts[1]
        is pipeline.transformer.prepared_static_contexts[False]
    )
    assert (
        pipeline.transformer.prepared_static_contexts[True]
        is not pipeline.transformer.prepared_static_contexts[False]
    )
    assert observed_active == [unquant_child, quant_child]
    assert observed_contexts == [
        H3StepContext(denoise_step=(0, 2), attention_quant_ignored=True),
        H3StepContext(denoise_step=(1, 2), attention_quant_ignored=False),
    ]


def test_h3_forward_combined_linear_and_attention_ignore_steps_and_releases_before_decode() -> None:
    """Overlapping Linear + attention ignore_steps prepares, attaches, routes, and releases contexts."""
    import gc
    import weakref

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
        H3StepContext,
    )
    from tensorrt_llm._torch.visual_gen.quantization.transformer_quant_dispatcher import (
        TransformerQuantDispatcher,
        TransformerQuantSchedule,
    )

    class _TrackableContext:
        def __init__(self, variant: str, ignored: bool) -> None:
            self.variant = variant
            self.ignored = ignored
            self.layout_attached = False

    pipeline = _SyntheticMiniMaxH3Pipeline()
    quantized = pipeline.transformer
    bf16 = _FakeMiniMaxH3Transformer()

    # Overlap schedule across 3 denoising updates (num_inference_steps=4):
    # step 0 -> quantized + attention ignored (True)
    # step 1 -> bf16      + attention ignored (True)
    # step 2 -> bf16      + attention quantized (False)
    schedule = TransformerQuantSchedule(linear=frozenset({1, 2}), attention=frozenset({0, 1}))
    dispatcher = TransformerQuantDispatcher(schedule)
    dispatcher.add(False, quantized)
    dispatcher.add(True, bf16)
    pipeline._transformer_quant_dispatchers = torch.nn.ModuleDict({"transformer": dispatcher})
    pipeline._transformer_quant_schedules = {"transformer": schedule}

    prepared_refs: list[weakref.ref[_TrackableContext]] = []
    step_records: list[tuple[str, bool, bool, bool]] = []

    def _attach_layout_info(ctx: _TrackableContext, **_kwargs: object) -> None:
        ctx.layout_attached = True

    for name, model in (("quantized", quantized), ("bf16", bf16)):
        model.attach_layout_info = _attach_layout_info

        def _make_prepare(
            _name: str, _model: _FakeMiniMaxH3Transformer
        ) -> Callable[..., _TrackableContext]:
            def _prepare(
                encoder_hidden_states: torch.Tensor,
                position_ids: torch.Tensor,
                *,
                step_context: H3StepContext | None = None,
            ) -> _TrackableContext:
                del encoder_hidden_states, position_ids
                ignored = (
                    step_context.attention_quant_ignored if step_context is not None else False
                )
                ctx = _TrackableContext(_name, ignored)
                prepared_refs.append(weakref.ref(ctx))
                _model.static_context_calls += 1
                _model.static_context_ignored_flags.append(ignored)
                return ctx

            return _prepare

        def _make_forward(_name: str) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
            def _forward(
                *,
                hidden_states: torch.Tensor,
                audio_hidden_states: torch.Tensor,
                static_context: _TrackableContext,
                step_context: H3StepContext | None = None,
                **_kwargs: object,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                assert step_context is not None
                active_ignored = step_context.attention_quant_ignored
                step_records.append(
                    (
                        _name,
                        active_ignored,
                        static_context.variant == _name
                        and static_context.ignored == active_ignored,
                        static_context.layout_attached,
                    )
                )
                return torch.ones_like(hidden_states), torch.ones_like(audio_hidden_states)

            return _forward

        model.prepare_static_context = _make_prepare(name, model)
        model.forward = _make_forward(name)

    decode_alive_counts: list[int] = []
    orig_decode_latents = pipeline.decode_latents

    def _checking_decode_latents(*args: object, **kwargs: object) -> object:
        gc.collect()
        decode_alive_counts.append(sum(ref() is not None for ref in prepared_refs))
        return orig_decode_latents(*args, **kwargs)

    pipeline.decode_latents = _checking_decode_latents  # type: ignore[method-assign]

    pipeline.forward(
        prompt="a sunny park",
        seed=0,
        height=32,
        width=32,
        num_frames=124,
        frame_rate=24.0,
        num_inference_steps=4,
    )

    assert quantized.static_context_ignored_flags == [False, True]
    assert bf16.static_context_ignored_flags == [False, True]
    assert len(prepared_refs) == 4
    assert step_records == [
        ("quantized", True, True, True),
        ("bf16", True, True, True),
        ("bf16", False, True, True),
    ]
    assert decode_alive_counts == [0]


@pytest.mark.parametrize("size", [0, 9])
def test_h3_rejects_out_of_range_vae_groups(size: int) -> None:
    config = _ulysses_pipeline_config(8)
    config.parallel.parallel_vae_size = size
    with pytest.raises(ValueError, match="parallel_vae_size"):
        MiniMaxH3Pipeline(config)


@pytest.mark.parametrize("size", [2, 3, 4])
@pytest.mark.parametrize("rank", range(4))
def test_h3_uses_shared_vae_group(monkeypatch: pytest.MonkeyPatch, size: int, rank: int) -> None:
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    group = object()
    pipeline.pipeline_config = _ulysses_pipeline_config(4)
    pipeline.pipeline_config.parallel.parallel_vae_size = size
    pipeline.pipeline_config.visual_gen_mapping.vae_ranks = list(range(size))
    pipeline.pipeline_config.visual_gen_mapping.vae_group = group if rank < size else None
    monkeypatch.setattr(MiniMaxH3Pipeline, "rank", property(lambda self: rank))
    calls = []
    pipeline.vae = SimpleNamespace(configure_parallel=lambda group: calls.append(group))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: size)
    pipeline.setup_parallel_vae()
    assert calls == ([group] if rank < size else [])
    assert pipeline._parallel_vae_enabled


def test_h3_parallel_vae_allows_skipped_vae() -> None:
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = _ulysses_pipeline_config(2)
    pipeline.pipeline_config.parallel.parallel_vae_size = 2
    pipeline.vae = None
    pipeline._parallel_vae_enabled = False
    pipeline.setup_parallel_vae()
    assert not pipeline._parallel_vae_enabled


@pytest.mark.parametrize("size", range(1, 9))
def test_h3_accepts_vae_groups_up_to_ulysses_size(
    monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    initialized = []

    def initialize(self, config):
        torch.nn.Module.__init__(self)
        initialized.append(config)

    monkeypatch.setattr(family_pipeline.BasePipeline, "__init__", initialize)
    config = _ulysses_pipeline_config(8)
    config.parallel.parallel_vae_size = size
    config.visual_gen_mapping = VisualGenMapping(
        world_size=8, rank=0, ulysses_size=8, parallel_vae_size=size
    )
    config.mapping = config.visual_gen_mapping.to_llm_mapping()
    assert config.mapping.world_size == 1
    MiniMaxH3Pipeline(config)
    assert initialized == [config]


@pytest.mark.parametrize("size", [1, 2, 3, 4])
@pytest.mark.parametrize("rank", range(4))
def test_h3_forward_decodes_only_on_vae_ranks(
    monkeypatch: pytest.MonkeyPatch, size: int, rank: int
) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    pipeline._parallel_vae_enabled = size > 1
    pipeline.pipeline_config.visual_gen_mapping = VisualGenMapping(
        world_size=4, rank=rank, ulysses_size=4, parallel_vae_size=size
    )
    monkeypatch.setattr(MiniMaxH3Pipeline, "rank", property(lambda self: rank))
    calls = []
    video_decode, audio_decode = pipeline._decode_video, pipeline._decode_audio

    def decode_video(*args):
        calls.append("video")
        return video_decode(*args)

    def decode_audio(*args):
        calls.append("audio")
        return audio_decode(*args)

    monkeypatch.setattr(pipeline, "_decode_video", decode_video)
    monkeypatch.setattr(pipeline, "_decode_audio", decode_audio)
    output = pipeline.forward(
        prompt="a synthetic prompt",
        seed=42,
        height=32,
        width=32,
        num_frames=124,
        frame_rate=24.0,
        num_inference_steps=2,
    )
    assert calls == (["video", "audio"] if rank < size else [])
    assert (output.video is not None) == (rank < size)
    assert (output.audio is not None) == (rank < size)


def test_pipeline_accepts_fa4_ulysses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        family_pipeline.BasePipeline,
        "__init__",
        lambda self, config: torch.nn.Module.__init__(self),
    )
    config = _ulysses_pipeline_config(2)
    config.attention.backend = "FA4"
    MiniMaxH3Pipeline(config)


@pytest.mark.parametrize("tp_size,ulysses_size", [(2, 1), (4, 1), (2, 2)])
def test_pipeline_accepts_tp(
    monkeypatch: pytest.MonkeyPatch, tp_size: int, ulysses_size: int
) -> None:
    initialized = []

    def initialize(self, config):
        torch.nn.Module.__init__(self)
        initialized.append(config)

    monkeypatch.setattr(family_pipeline.BasePipeline, "__init__", initialize)
    config = _ulysses_pipeline_config(tp_size * ulysses_size)
    config.mapping.tp_size = tp_size
    config.visual_gen_mapping.ulysses_size = ulysses_size
    MiniMaxH3Pipeline(config)
    assert initialized == [config]


@pytest.mark.parametrize(
    ("backend", "recipe"),
    [("TRTLLM", None), ("FLASHINFER", None), ("CUTEDSL", _recipe(True))],
    ids=["TRTLLM", "FLASHINFER", "DeCo"],
)
def test_pipeline_accepts_masked_ulysses_backends(
    monkeypatch: pytest.MonkeyPatch, backend: str, recipe: BaseQuantAttentionConfig | None
) -> None:
    monkeypatch.setattr(
        family_pipeline.BasePipeline,
        "__init__",
        lambda self, config: torch.nn.Module.__init__(self),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    config = _ulysses_pipeline_config(2)
    config.attention.backend = backend
    config.attention.quant_attention_config = recipe
    MiniMaxH3Pipeline(config)


def test_h3_pipeline_owns_shared_attention_runtime_and_cleans_up_in_order() -> None:
    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
        H3CudnnCache,
        H3FlashInferCache,
        H3TrtllmWorkspaceCache,
    )
    from tensorrt_llm.models.modeling_utils import QuantAlgo
    from tensorrt_llm.visual_gen.args import LinearQuantConfig

    pretrained = SimpleNamespace(
        num_attention_heads=2,
        attention_head_dim=128,
        hidden_size=256,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=32,
        in_channels=2,
        audio_in_channels=3,
        patch_size=(1, 1, 1),
        text_dim=5,
        freq_dim=8,
        time_embed_hidden_dim=12,
        time_embed_dim=6,
        rope_freq_dim=16,
        rope_theta=10000.0,
        norm_eps=1e-5,
        qk_norm_eps=1e-5,
        final_norm_eps=1e-5,
    )
    quant_cfg = LinearQuantConfig(quant_algo=QuantAlgo.FP8, ignore_steps=[0])
    model_cfg = DiffusionModelConfig(
        pretrained_config=pretrained,
        attention=AttentionConfig(backend="CUDNN"),
        quant_config=quant_cfg,
        dynamic_weight_quant=True,
        attention_metadata_state=None,
        skip_create_weights_in_init=True,
    )
    pipeline_cfg = DiffusionPipelineConfig(
        model_configs={"transformer": model_cfg},
        attention=model_cfg.attention,
        quant_config=quant_cfg,
        dynamic_weight_quant=True,
        device="cpu",
        skip_create_weights_in_init=True,
    )
    pipeline = MiniMaxH3Pipeline(pipeline_cfg)
    assert model_cfg.attention_metadata_state is None
    variants = [model for _, model in pipeline.transformer_quant_models()]
    assert len(variants) == 2
    for variant in variants:
        assert variant.attention_runtime is pipeline.attention_runtime
        assert (
            variant.token_refiner.refiner_blocks[0].attn.attn.runtime is pipeline.attention_runtime
        )
        assert variant.transformer_blocks[0].attn.attn.runtime is pipeline.attention_runtime
        assert variant.transformer_blocks[1].attn.attn.runtime is pipeline.attention_runtime

    assert not hasattr(pipeline.attention_runtime, "denoise_step")
    cudnn_cache = pipeline.attention_runtime.find_resource(H3CudnnCache)
    assert cudnn_cache is not None
    assert pipeline.attention_runtime.find_resource(H3TrtllmWorkspaceCache) is None
    assert pipeline.attention_runtime.find_resource(H3FlashInferCache) is None
    cudnn_cache.graphs[("k",)] = object()
    pipeline._sleep_manager = SimpleNamespace(
        sleep=lambda *, on_drained=None: on_drained() if on_drained is not None else None
    )
    pipeline._check_sleep_world_size = lambda: None
    pipeline.sleep()
    assert not cudnn_cache.graphs

    events: list[str] = []
    orig_runtime_cleanup = pipeline.attention_runtime.cleanup

    def _record_runtime_cleanup() -> None:
        events.append("attention_runtime")
        orig_runtime_cleanup()

    pipeline.attention_runtime.cleanup = _record_runtime_cleanup
    thop_cache = pipeline.attention_runtime.get_resource(H3TrtllmWorkspaceCache)
    w_tmp = thop_cache.get(torch.device("cpu"), 1, 32)
    w_tmp.scratch = torch.zeros(4)
    pipeline._profiler = SimpleNamespace(close_window=lambda: events.append("profiler"))
    pipeline.offloader = SimpleNamespace(cleanup=lambda: events.append("offloader"))
    pipeline._cuda_graph_runners = {
        "transformer": SimpleNamespace(
            _get_pool=lambda: None, clear=lambda: events.append("cuda_graphs")
        )
    }
    pipeline.cleanup()
    assert w_tmp.scratch is None
    assert not thop_cache.workspaces
    assert events == ["profiler", "offloader", "cuda_graphs", "attention_runtime"]


def test_h3_sleep_drains_active_generation_before_releasing_attention_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from contextlib import nullcontext

    from tensorrt_llm._torch.visual_gen import sleep as sleep_mod
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
        H3AttentionRuntime,
        H3TrtllmWorkspaceCache,
    )

    monkeypatch.setattr(sleep_mod.torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(sleep_mod.torch.cuda, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(sleep_mod.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(sleep_mod.virtual_memory, "scope", lambda _tag, _mode: nullcontext())
    monkeypatch.setattr(sleep_mod.virtual_memory, "release_with_tag", lambda _tag: 1)

    manager = sleep_mod.PipelineSleepManager("CPU", torch.device("cpu"))
    with manager.loading():
        pass
    runtime = H3AttentionRuntime()
    thop_cache = runtime.get_resource(H3TrtllmWorkspaceCache)
    workspace = thop_cache.get(torch.device("cpu"), 1, 64)
    workspace.scratch = torch.zeros(4)

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.attention_runtime = runtime
    pipeline.transformer = None
    pipeline._sleep_manager = manager
    pipeline._check_sleep_world_size = lambda: None

    workspace_acquired = threading.Event()
    allow_forward_finish = threading.Event()
    errors: list[BaseException] = []

    def active_generation() -> None:
        try:
            with manager.generation():
                ws = thop_cache.get(torch.device("cpu"), 1, 64)
                workspace_acquired.set()
                assert allow_forward_finish.wait(timeout=5.0)
                assert ws.scratch is not None
        except BaseException as exc:  # pragma: no cover - surfaced on main thread
            errors.append(exc)

    def run_sleep() -> None:
        try:
            pipeline.sleep()
        except BaseException as exc:  # pragma: no cover - surfaced on main thread
            errors.append(exc)

    gen_thread = threading.Thread(target=active_generation)
    gen_thread.start()
    assert workspace_acquired.wait(timeout=5.0)

    sleep_thread = threading.Thread(target=run_sleep)
    sleep_thread.start()
    with manager._condition:
        assert manager._condition.wait_for(lambda: manager._state == "sleeping", timeout=5.0)
    assert workspace.scratch is not None
    with pytest.raises(RuntimeError, match="sleeping"):
        manager.ensure_awake()

    allow_forward_finish.set()
    gen_thread.join(timeout=5.0)
    sleep_thread.join(timeout=5.0)
    assert not gen_thread.is_alive()
    assert not sleep_thread.is_alive()
    assert not errors
    assert pipeline.is_sleeping
    assert workspace.scratch is None
    assert not thop_cache.workspaces


@pytest.mark.parametrize("conditioned", [False, True])
def test_h3_final_latent_output_skips_decoders(
    monkeypatch: pytest.MonkeyPatch, conditioned: bool
) -> None:
    pipeline = _SyntheticMiniMaxH3Pipeline()
    final: dict[str, torch.Tensor] = {}
    denoise = pipeline.denoise

    def capture(**kwargs: object) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        video, streams = denoise(**kwargs)
        final["video"] = video.clone()
        final["audio"] = streams["audio"].clone()
        return video, streams

    def fail_decode(*args: object, **kwargs: object) -> None:
        raise AssertionError("Latent output must not decode either modality")

    monkeypatch.setattr(pipeline, "denoise", capture)
    monkeypatch.setattr(pipeline, "decode_latents", fail_decode)
    kwargs = dict(
        prompt="a synthetic prompt",
        seed=42,
        height=32,
        width=32,
        num_frames=124,
        frame_rate=24.0,
        num_inference_steps=2,
        output_type="latent",
    )
    if conditioned:
        condition_rows = 64
        monkeypatch.setattr(
            pipeline,
            "_encode_keyframes",
            lambda *args: torch.full((condition_rows, 8), 12345.0),
        )
        kwargs.update(
            keyframes=[Image.new("RGB", (32, 32))],
            keyframe_anchors=("first",),
        )
    output = pipeline.forward(**kwargs)
    torch.testing.assert_close(output.video, final["video"], rtol=0, atol=0)
    torch.testing.assert_close(output.audio, final["audio"], rtol=0, atol=0)
    assert output.video.shape[0] == output.audio.shape[0] == 1
    assert output.frame_rate is None
    assert output.audio_sample_rate is None


def test_h3_rejects_invalid_latent_output_type() -> None:
    from tensorrt_llm.visual_gen import VisualGenParams
    from tensorrt_llm.visual_gen.params import validate_visual_gen_params

    pipeline = _SyntheticMiniMaxH3Pipeline()
    with pytest.raises(ValueError, match="output_type"):
        validate_visual_gen_params(
            VisualGenParams(extra_params={"output_type": "latents"}),
            declared_defaults=pipeline.default_generation_params,
            extra_param_specs=pipeline.extra_param_specs,
        )
    with pytest.raises(ValueError, match="got 'latents'"):
        pipeline.forward(
            prompt="fox",
            seed=42,
            height=32,
            width=32,
            num_frames=124,
            frame_rate=24.0,
            num_inference_steps=2,
            output_type="latents",
        )


@pytest.mark.cpu_only
def test_h3_pipeline_cleanup_releases_async_ulysses_group_after_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
        H3AttentionRuntime,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
        MiniMaxH3Pipeline,
    )

    events: list[str] = []
    boxed_group = object()
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._device = torch.device("cuda", 0)
    pipeline._profiler = SimpleNamespace(close_window=lambda: events.append("profiler"))
    pipeline.offloader = SimpleNamespace(cleanup=lambda: events.append("offloader"))
    pipeline._cuda_graph_runners = {}
    pipeline._ulysses_ce_context = None
    pipeline.attention_runtime = H3AttentionRuntime()
    pipeline.transformer = None
    pipeline.pipeline_config = SimpleNamespace(
        visual_gen_mapping=SimpleNamespace(
            ulysses_size=2,
            ulysses_group=SimpleNamespace(boxed=lambda: boxed_group),
        ),
        parallel=SimpleNamespace(async_ulysses=True),
    )

    released: list[object] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: events.append("sync"))
    monkeypatch.setattr(
        torch.ops.trtllm,
        "ulysses_a2a_async_release",
        lambda pg: (events.append("release"), released.append(pg)),
        raising=False,
    )

    pipeline.cleanup()
    assert released == [boxed_group]
    assert events.index("sync") < events.index("release")
