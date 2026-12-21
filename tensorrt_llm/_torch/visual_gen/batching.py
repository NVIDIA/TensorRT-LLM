# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Request-level batching for the diffusion worker's rank-zero receive loop."""

from __future__ import annotations

import json
import queue
import time
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

import torch
from diffusers.utils.torch_utils import randn_tensor

if TYPE_CHECKING:
    from tensorrt_llm.visual_gen.args import AttentionConfig

    from .executor import DiffusionRequest
    from .output import PipelineOutput


@dataclass(frozen=True)
class BatchInfo:
    """Original request boundaries and RNG streams in a merged pipeline call."""

    request_ids: tuple[int, ...]
    sample_counts: tuple[int, ...]
    seeds: tuple[int, ...]


def has_unsupported_batch_quantization(
    module: torch.nn.Module, attention_config: AttentionConfig
) -> bool:
    """Detect activation quantization that requires independent requests."""
    from tensorrt_llm.visual_gen.args import QuantAttentionConfig

    from ..modules.linear import FP8QDQLinearMethod

    attention_quant = attention_config.quant_attention_config
    if attention_quant is not None and (
        (attention_config.backend == "CUDNN" and attention_quant.qk_dtype == "fp8")
        or attention_config.backend in ("FLASHINFER", "CUTEDSL")
        or (
            # The TRTLLM recipes of this class are the per-tensor PrimTS ones.
            attention_config.backend == "TRTLLM"
            and isinstance(attention_quant, QuantAttentionConfig)
        )
    ):
        # These attention recipes derive global scales from the merged Q/K/V.
        return True

    for layer in module.modules():
        method = getattr(layer, "quant_method", None)
        if getattr(method, "quantizes_nvfp4_activations", False):
            return True
        quantizes_fp8 = isinstance(method, FP8QDQLinearMethod) and not getattr(
            method, "requires_unquantized_activation", False
        )
        if quantizes_fp8 and (
            getattr(layer, "input_scale", None) is None
            or getattr(layer, "force_dynamic_quantization", False)
        ):
            return True
    return False


def request_sample_count(req: DiffusionRequest) -> int:
    """Count generated samples, including prompt lists and per-prompt multiplicity."""
    return len(req.prompt) * req.params.num_images_per_prompt


def request_batch_key(req: DiffusionRequest) -> str | None:
    """Compare all sampling parameters except the independently sampled seed.

    Reference-conditioned requests and prepared tensors require pipeline-specific
    collation and are kept as singleton calls. Unsupported extra-parameter types
    also opt out instead of being dropped from the compatibility key.
    """
    params = req.params
    if (
        params is None
        or params.seed is None
        or not -(1 << 63) <= params.seed < (1 << 64)
        or not req.prompt
        or params.num_images_per_prompt < 1
        or params.image_reference
        or params.video_reference
        or params.audio_reference
        or req.prepared_inputs
        or req.ref_handles
        or req.batch_info is not None
        or req._batching_finalized
    ):
        return None
    try:
        return json.dumps(
            (
                params.model_dump(exclude={"seed"}),
                sorted(params.model_fields_set - {"seed"}),
            ),
            sort_keys=True,
            allow_nan=False,
        )
    except (TypeError, ValueError):
        return None


def _merge_requests(requests: list[DiffusionRequest]) -> DiffusionRequest:
    if len(requests) == 1:
        return requests[0]
    first = requests[0]
    return replace(
        first,
        prompt=[prompt for req in requests for prompt in req.prompt],
        params=first.params.model_copy(deep=True),
        prepared_inputs={},
        batch_info=BatchInfo(
            request_ids=tuple(req.request_id for req in requests),
            sample_counts=tuple(request_sample_count(req) for req in requests),
            seeds=tuple(req.params.seed for req in requests),
        ),
    )


class DynamicBatchScheduler:
    """Collect compatible FIFO requests within a bounded waiting window.

    Only rank zero owns this scheduler. A mismatching request is retained for
    the next call, preserving arrival order even for mixed workloads. A shutdown
    sentinel flushes the current batch before stopping the worker.
    """

    def __init__(
        self,
        max_batch_size: int = 1,
        max_queue_delay_ms: float = 0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_batch_size = max_batch_size
        self.max_queue_delay = max_queue_delay_ms / 1000
        self._clock = clock
        self._pending: tuple[DiffusionRequest, float] | None = None
        self._stopped = False

    def next_request(
        self,
        receive: Callable[[], DiffusionRequest | None],
        poll: Callable[[float], bool],
        *,
        enabled: bool,
    ) -> DiffusionRequest | None:
        """Return one original or merged request; poll timeouts are in seconds."""
        if self._stopped:
            return None
        if self._pending is None:
            first = receive()
            received_at = self._clock()
        else:
            first, received_at = self._pending
            self._pending = None
        if first is None:
            self._stopped = True
            return None
        if not enabled or self.max_batch_size == 1:
            return first
        key = request_batch_key(first)
        if key is None:
            return first

        requests = [first]
        samples = request_sample_count(first)
        deadline = received_at + self.max_queue_delay
        while samples < self.max_batch_size:
            # A zero delay still drains requests already waiting in the socket.
            if not poll(max(0.0, deadline - self._clock())):
                break
            candidate = receive()
            if candidate is None:
                self._stopped = True
                break
            candidate_at = self._clock()
            candidate_key = request_batch_key(candidate)
            if candidate_key != key:
                self._pending = (candidate, candidate_at)
                break
            candidate_samples = request_sample_count(candidate)
            if samples + candidate_samples > self.max_batch_size:
                self._pending = (candidate, candidate_at)
                break
            requests.append(candidate)
            samples += candidate_samples

        return _merge_requests(requests)


class NonBlockingBatchCollector:
    """Form a worker batch without delaying the coordinator's response loop."""

    def __init__(
        self,
        max_batch_size: int,
        max_queue_delay_ms: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_batch_size = max_batch_size
        self.max_queue_delay = max_queue_delay_ms / 1000
        self._clock = clock
        self._pending: tuple[DiffusionRequest | None, float] | None = None
        self._requests: list[DiffusionRequest] = []
        self._key: str | None = None
        self._samples = 0
        self._deadline = 0.0

    @property
    def queued_request_count(self) -> int:
        """Original requests held outside the coordinator queue."""
        pending = self._pending
        return len(self._requests) + int(pending is not None and pending[0] is not None)

    def try_next_request(
        self, receive_nowait: Callable[[], DiffusionRequest | None]
    ) -> tuple[bool, DiffusionRequest | None]:
        """Return ``(ready, request)``; a ready ``None`` is the shutdown sentinel."""
        if not self._requests:
            try:
                if self._pending is not None:
                    first, received_at = self._pending
                    self._pending = None
                else:
                    first = receive_nowait()
                    received_at = self._clock()
            except queue.Empty:
                return False, None
            if first is None:
                return True, None
            key = request_batch_key(first)
            if key is None or self.max_batch_size == 1:
                return True, replace(first, _batching_finalized=True)
            self._requests = [first]
            self._key = key
            self._samples = request_sample_count(first)
            self._deadline = received_at + self.max_queue_delay

        while self._samples < self.max_batch_size:
            try:
                candidate = receive_nowait()
            except queue.Empty:
                if self._clock() < self._deadline:
                    return False, None
                break
            candidate_at = self._clock()
            if candidate is None:
                self._pending = (None, candidate_at)
                break
            if request_batch_key(candidate) != self._key:
                self._pending = (candidate, candidate_at)
                break
            candidate_samples = request_sample_count(candidate)
            if self._samples + candidate_samples > self.max_batch_size:
                self._pending = (candidate, candidate_at)
                break
            self._requests.append(candidate)
            self._samples += candidate_samples

        requests, self._requests = self._requests, []
        self._key = None
        return True, replace(_merge_requests(requests), _batching_finalized=True)

    def drain_unsent(self) -> list[DiffusionRequest]:
        """Release requests retained outside the coordinator queue on failure."""
        requests, self._requests = self._requests, []
        if self._pending is not None and self._pending[0] is not None:
            requests.append(self._pending[0])
        self._pending = None
        return requests


def randn_tensor_for_batch(
    shape: tuple[int, ...],
    *,
    generator: torch.Generator | None,
    device: torch.device | str,
    dtype: torch.dtype,
    batch_info: BatchInfo | None = None,
) -> torch.Tensor:
    """Sample noise with each request's original shape and RNG stream.

    Sampling one tensor per original request preserves the stream for prompt
    lists and ``num_images_per_prompt > 1``, including CUDA's shape-dependent
    random-number generation. The generator's device also preserves CPU-RNG mode.
    """
    if batch_info is None:
        return randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    if sum(batch_info.sample_counts) != shape[0]:
        raise ValueError("Dynamic batch sample counts do not match the latent batch dimension")
    if generator is None:
        raise ValueError("Dynamic batching requires an explicitly seeded noise generator")
    return torch.cat(
        [
            randn_tensor(
                (count, *shape[1:]),
                generator=torch.Generator(device=generator.device).manual_seed(seed),
                device=device,
                dtype=dtype,
            )
            for count, seed in zip(batch_info.sample_counts, batch_info.seeds, strict=True)
        ],
        dim=0,
    )


def split_batch_output(output: PipelineOutput, batch_info: BatchInfo) -> list[PipelineOutput]:
    """Split every media tensor before IPC, retaining each request's batch axis.

    A dict of tensors (``lidar``) has each of its tensors split."""
    tensors = {
        f.name: getattr(output, f.name)
        for f in fields(output)
        if isinstance(getattr(output, f.name), torch.Tensor)
    }
    tensor_dicts = {
        f.name: getattr(output, f.name)
        for f in fields(output)
        if isinstance(getattr(output, f.name), dict)
    }
    total = sum(batch_info.sample_counts)
    checked = list(tensors.items()) + [
        (f"{field}[{name!r}]", tensor)
        for field, values in tensor_dicts.items()
        for name, tensor in values.items()
    ]
    for name, tensor in checked:
        if tensor.ndim == 0 or tensor.shape[0] != total:
            raise ValueError(f"{name} batch dimension does not match dynamic batch size {total}")
    outputs = []
    offset = 0
    for count in batch_info.sample_counts:
        outputs.append(
            replace(
                output,
                **{
                    name: tensor[offset : offset + count].clone()
                    for name, tensor in tensors.items()
                },
                **{
                    field: {
                        name: tensor[offset : offset + count].clone()
                        for name, tensor in values.items()
                    }
                    for field, values in tensor_dicts.items()
                },
            )
        )
        offset += count
    return outputs
