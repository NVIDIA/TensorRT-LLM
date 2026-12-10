# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
"""Internal pipeline output dataclass for visual generation models.

This module defines :class:`PipelineOutput`, the dataclass each
``BasePipeline.infer()`` returns. It is internal and serialized over
ZMQ to the client process where it is converted to the public
:class:`tensorrt_llm.visual_gen.VisualGenOutput`.

The :class:`CudaPhaseTimer` helper records ``torch.cuda.Event(enable_timing=True)``
markers at the three phase boundaries (pre-denoise / denoise / post-denoise)
without adding host syncs in the hot path; the implicit sync from
``event.elapsed_time`` is amortized into the executor-side sync that already
occurs when the response is consumed.
"""

import atexit
import threading
from collections import OrderedDict
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch

from tensorrt_llm._torch.shared_tensor import SharedTensorContainer


class _IpcMappingCache:
    """Keep the consumer's mapping of each producer segment open across requests.

    torch opens a CUDA IPC handle (``cudaIpcOpenMemHandle`` of the producer's whole
    caching-allocator segment) when it rebuilds a storage, and closes it when the last
    storage of that handle dies, i.e. at the end of every ``restore_from_handles``. The
    worker's image blocks come from a few long-lived segments, so the same segment handles
    repeat request after request.

    This keeps the last request's rebuilt view of each segment alive (at most
    ``MAX_HANDLES`` segments, LRU) instead of dropping it right after the clone; torch's
    ``getIpcDevPtr`` cache then reuses the open mapping for the next block of that segment.
    The kept view is an ordinary rebuilt storage, so it holds its producer ref-count:
    the producer cannot release that block, hence cannot ``cudaFree`` its segment, while
    the consumer still has the segment mapped. Each shared block is still released exactly
    once (when its view is replaced, evicted or cleared), just one request later; the
    producer keeps at most one extra image block per cached segment.
    """

    MAX_HANDLES = 4
    _anchors: "OrderedDict[bytes, torch.Tensor]" = OrderedDict()
    _lock = threading.Lock()

    @classmethod
    def keep(cls, segment_handle: bytes, view: torch.Tensor) -> None:
        """Hold ``view`` as the live storage of its segment, releasing the one it replaces."""
        released = []
        with cls._lock:
            previous = cls._anchors.pop(segment_handle, None)
            if previous is not None:
                released.append(previous)
            cls._anchors[segment_handle] = view
            while len(cls._anchors) > cls.MAX_HANDLES:
                released.append(cls._anchors.popitem(last=False)[1])
        # Released outside the lock: a storage's deleter may touch the producer's counter.
        del released

    @classmethod
    def clear(cls) -> None:
        with cls._lock:
            anchors = list(cls._anchors.values())
            cls._anchors.clear()
        del anchors


atexit.register(_IpcMappingCache.clear)


def _ipc_segment_handle(name: str, v: Dict[str, Any], c: SharedTensorContainer) -> Optional[bytes]:
    """The producer segment handle of a CUDA-IPC image field, else None (not cached)."""
    from tensorrt_llm._torch.shared_tensor.shared_tensor import _SharedTensorRebuildMethodRegistry

    if name != "image" or v.get("method_key") != _SharedTensorRebuildMethodRegistry.REBUILD_CUDA:
        return None
    # torch.multiprocessing.reductions.rebuild_cuda_tensor arguments: index 7 is the
    # storage (segment) handle.
    handle = c.tensor_handle[7]
    return handle if isinstance(handle, bytes) else None


if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.executor import DiffusionResponse
    from tensorrt_llm.visual_gen.output import VisualGenOutput


@dataclass
class PipelineOutput:
    """Internal per-pipeline output.

    Each pipeline ``infer()`` populates the media tensor it produces plus
    the metadata it owns (``frame_rate``, ``audio_sample_rate``) and the
    three CUDA-event-measured timing phases that decompose ``pipeline.infer()``.

    Attributes:
        image: Generated image as ``torch.Tensor`` shape ``(B, H, W, C)``,
            dtype ``uint8``. Populated by Flux pipelines. The leading batch
            dim is always present, even for single-prompt requests (size 1).
        video: Generated video as ``torch.Tensor`` shape ``(B, T, H, W, C)``,
            dtype ``uint8``. Populated by Wan and LTX-2. The leading batch
            dim is always present, even for single-prompt requests (size 1).
        audio: Generated audio as ``torch.Tensor`` shape
            ``(B, channels, T_audio)``, dtype ``float32``. Populated by LTX-2.
            The leading batch dim is always present, even for single-prompt
            requests (size 1).
        action: Predicted or refined action trajectory as ``torch.Tensor``
            shape ``(B, T_action, D_raw)``, dtype ``float32``. Populated by
            Cosmos3 action generation (``policy`` / ``forward_dynamics`` /
            ``inverse_dynamics``), already sliced to the embodiment's real
            degrees of freedom, so ``D_raw`` states them; no VAE decode.
            ``None`` when action generation was not requested.
        frame_rate: Video frame rate in fps. Populated by video pipelines
            (Wan T2V/I2V emit ``16.0``; LTX-2 emits ``params.frame_rate``).
            ``None`` for image-only pipelines.
        audio_sample_rate: Audio sample rate in Hz. Populated by LTX-2 from
            its audio config (no hard-coded literal). ``None`` for pipelines
            without audio.
        pre_denoise: Wall-clock GPU-stream time (seconds) before the
            denoising loop (text encoding, latent prep, conditioning),
            measured by CUDA events. ``0.0`` if not measured.
        denoise: Wall-clock GPU-stream time (seconds) of the denoising
            loop, measured by CUDA events. For LTX-2's two-stage pipeline
            this tracks only the first stage; the second stage rolls into
            ``post_denoise``.
        post_denoise: Wall-clock GPU-stream time (seconds) after the
            denoising loop (VAE decode, format conversion, audio decode),
            measured by CUDA events. ``0.0`` if not measured.
    """

    image: Optional[torch.Tensor] = None
    video: Optional[torch.Tensor] = None
    audio: Optional[torch.Tensor] = None
    action: Optional[torch.Tensor] = None
    frame_rate: Optional[float] = None
    audio_sample_rate: Optional[int] = None
    pre_denoise: float = 0.0
    denoise: float = 0.0
    post_denoise: float = 0.0

    def to_handle(self, local: bool = False) -> None:
        """Replace media tensors with handle dicts in place (avoids pickling the full blob over IPC).

        ``local=True`` (producer and consumer share a process, e.g. external launch)
        keeps the tensor in-process instead of using cross-process CUDA IPC."""
        for f in fields(self):
            t = getattr(self, f.name)
            if isinstance(t, torch.Tensor):
                setattr(
                    self, f.name, SharedTensorContainer.from_tensor(t, local=local).dump_to_dict()
                )

    def to_tensor(self) -> None:
        """Rebuild media tensors from handle dicts, in place. ``clone()`` so the client
        owns the data and the producer's shared block releases via the refcount.
        """
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, dict) and "method_key" in v:
                c = SharedTensorContainer.from_dict(v)
                view = c.get_local_view()
                setattr(self, f.name, view.clone())
                segment = _ipc_segment_handle(f.name, v, c)
                if segment is not None:
                    # Keep this producer segment mapped (and held) for the next request.
                    _IpcMappingCache.keep(segment, view)
                del view


class CudaPhaseTimer:
    """Record ``torch.cuda.Event`` markers at the three pipeline phase boundaries.

    Usage from a pipeline's ``forward()``::

        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        # ...text encoding, latent prep, conditioning...
        timer.mark_denoise_start()
        # ...denoising loop...
        timer.mark_post_start()
        # ...VAE decode, format conversion...
        timer.mark_end()
        return timer.fill(PipelineOutput(...))

    On non-CUDA runs (CPU only) the markers are no-ops and the timing fields
    on ``PipelineOutput`` keep their ``0.0`` defaults.

    Timing methodology: ``fill`` synchronizes on the final ``_end`` event
    before reading ``Event.elapsed_time`` — without this, ``cudaEventElapsedTime``
    raises ``cudaErrorNotReady`` whenever the GPU stream still has pending work
    (which happens whenever the pipeline returns the output tensor while it is
    still resident on the device). Because the four events are recorded on the
    default stream in order, syncing on ``_end`` waits for all earlier events
    too. The sync cost is amortized into the executor-side device→host transfer
    that already follows ``fill``.
    """

    def __init__(self) -> None:
        if torch.cuda.is_available():
            self._enabled = True
            mk = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731
            self._pre_start = mk()
            self._denoise_start = mk()
            self._post_start = mk()
            self._end = mk()
        else:
            self._enabled = False

    def mark_pre_start(self) -> None:
        if self._enabled:
            self._pre_start.record()

    def mark_denoise_start(self) -> None:
        if self._enabled:
            self._denoise_start.record()

    def mark_post_start(self) -> None:
        if self._enabled:
            self._post_start.record()

    def mark_end(self) -> None:
        if self._enabled:
            self._end.record()

    def fill(self, output: "PipelineOutput") -> "PipelineOutput":
        """Populate the three sub-phase fields (in seconds); safe on non-CUDA.

        ``cuda.Event.elapsed_time`` returns milliseconds; we divide by 1000
        once at this boundary so the field on ``PipelineOutput`` and every
        downstream type carries seconds throughout.
        """
        if not self._enabled:
            return output
        # elapsed_time raises if the events have not yet completed on the GPU;
        # syncing the last event also covers the earlier ones (same stream).
        self._end.synchronize()
        ms_to_s = 1.0 / 1000.0
        output.pre_denoise = float(self._pre_start.elapsed_time(self._denoise_start)) * ms_to_s
        output.denoise = float(self._denoise_start.elapsed_time(self._post_start)) * ms_to_s
        output.post_denoise = float(self._post_start.elapsed_time(self._end)) * ms_to_s
        return output


def to_visual_gen_output(resp: "DiffusionResponse") -> "VisualGenOutput":
    """Convert an internal :class:`DiffusionResponse` into a public :class:`VisualGenOutput`.

    On error, ``image``/``video``/``audio``/``metrics`` are left at their
    defaults and ``error`` carries ``resp.error_msg``. On success, all media
    and rate fields are taken from ``resp.output`` (a :class:`PipelineOutput`)
    and ``metrics`` carries the four timings.
    """
    from tensorrt_llm.visual_gen.output import VisualGenMetrics, VisualGenOutput

    if resp.error_msg is not None:
        return VisualGenOutput(
            request_id=resp.request_id,
            error=resp.error_msg,
        )
    out = resp.output
    metrics = VisualGenMetrics(
        generation=resp.generation,
        pre_denoise=out.pre_denoise,
        denoise=out.denoise,
        post_denoise=out.post_denoise,
    )
    return VisualGenOutput(
        request_id=resp.request_id,
        image=out.image,
        video=out.video,
        audio=out.audio,
        action=out.action,
        frame_rate=out.frame_rate,
        audio_sample_rate=out.audio_sample_rate,
        metrics=metrics,
    )


def split_visual_gen_output(resp: "DiffusionResponse", batch_size: int) -> List["VisualGenOutput"]:
    """Fan out a batched :class:`DiffusionResponse` into per-item outputs.

    On error, returns ``batch_size`` outputs each carrying ``resp.error_msg``
    so the caller can iterate and check ``out.error`` per item. On success,
    slices each present media tensor along dim 0 to produce per-item
    unbatched tensors and shares the metrics object across items (a single
    batched inference produced one set of timings).

    Slicing uses tensor views by default; switch to ``.clone().contiguous()``
    if a downstream consumer reports an aliasing issue.
    """
    from tensorrt_llm.visual_gen.output import VisualGenMetrics, VisualGenOutput

    if resp.error_msg is not None:
        return [
            VisualGenOutput(
                request_id=resp.request_id,
                error=resp.error_msg,
            )
            for _ in range(batch_size)
        ]
    out = resp.output
    # Enforce the batched-shape contract loudly so a pipeline that returns
    # an unbatched tensor fails here instead of silently corrupting per-item
    # outputs by indexing along the wrong dim.
    if out.image is not None:
        assert out.image.shape[0] == batch_size, (
            f"image leading dim {out.image.shape[0]} != batch_size {batch_size}"
        )
    if out.video is not None:
        assert out.video.shape[0] == batch_size, (
            f"video leading dim {out.video.shape[0]} != batch_size {batch_size}"
        )
    if out.audio is not None:
        assert out.audio.shape[0] == batch_size, (
            f"audio leading dim {out.audio.shape[0]} != batch_size {batch_size}"
        )
    if out.action is not None:
        assert out.action.shape[0] == batch_size, (
            f"action leading dim {out.action.shape[0]} != batch_size {batch_size}"
        )
    metrics = VisualGenMetrics(
        generation=resp.generation,
        pre_denoise=out.pre_denoise,
        denoise=out.denoise,
        post_denoise=out.post_denoise,
    )
    results: List["VisualGenOutput"] = []
    for i in range(batch_size):
        results.append(
            VisualGenOutput(
                request_id=resp.request_id,
                image=out.image[i] if out.image is not None else None,
                video=out.video[i] if out.video is not None else None,
                audio=out.audio[i] if out.audio is not None else None,
                action=out.action[i] if out.action is not None else None,
                frame_rate=out.frame_rate,
                audio_sample_rate=out.audio_sample_rate,
                metrics=metrics,
            )
        )
    return results
