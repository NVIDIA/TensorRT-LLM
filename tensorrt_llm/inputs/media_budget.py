# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resource limits for media decoded during request preparation."""

import asyncio
import threading
from dataclasses import dataclass
from typing import Any

from .multimodal_data import AudioData, ImageData

# TODO(TRTLLM-18642): make these limits adjustable.
_MAX_CONCURRENT_MEDIA_LOADS = 8


@dataclass(frozen=True)
class _MediaPolicy:
    """Fixed request limits and the OpenEngine preparation count.

    Count raw items across messages. Allow twice the retained bytes during
    conversion. Only OpenEngine can override the preparation count.
    """

    max_media_items: int = 64
    max_decoded_media_bytes: int = 4 * 1024**3
    max_media_preparations: int = 4

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    def check_items(self, count: int) -> None:
        if count > self.max_media_items:
            raise ValueError(
                f"at most {self.max_media_items} media items are supported per request, got {count}"
            )

    def admission(self) -> asyncio.Semaphore:
        return asyncio.Semaphore(self.max_media_preparations)


class _DecodedMediaReservation:
    def __init__(self, budget: "_DecodedMediaBudget", peak_bytes: int, retained_bytes: int) -> None:
        self._budget = budget
        self._peak_bytes = peak_bytes
        self._retained_bytes = retained_bytes
        self._active = True

    def cancel(self) -> None:
        self._budget.cancel()

    def check_cancelled(self) -> None:
        # Cancellation is permanent. Only accounting updates need the condition lock.
        if self._budget._cancelled:
            raise ValueError("decoded media loading was cancelled")

    def shrink(self, retained_bytes: int) -> None:
        if not self._active or not 0 <= retained_bytes <= self._retained_bytes:
            raise ValueError("invalid decoded-media reservation shrink")
        self._budget._shrink(self._peak_bytes, self._retained_bytes, retained_bytes)
        self._peak_bytes = self._retained_bytes = retained_bytes

    def commit(self, retained_bytes: int) -> None:
        if not self._active:
            raise RuntimeError("decoded-media reservation is no longer active")
        try:
            self._budget._settle(self._peak_bytes, self._retained_bytes, retained_bytes)
        finally:
            self._active = False

    def release(self) -> None:
        if self._active:
            self._budget._settle(self._peak_bytes, self._retained_bytes, 0)
            self._active = False


class _DecodedMediaBudget:
    """Thread-safe shared budget for all decoded media in one request."""

    def __init__(self, limit: int, peak_limit: int | None = None) -> None:
        self._limit = limit
        # Conversion buffers have a separate allowance from retained output.
        self._peak_limit = peak_limit if peak_limit is not None else 2 * limit
        self._retained = 0
        self._attachments = 0
        self._items = 0
        self._reserved_retained = 0
        self._used = 0
        self._condition = threading.Condition()
        self._cancelled = False

    @property
    def peak_limit(self) -> int:
        return self._peak_limit

    def loader_options(self, modality: str, options: dict | None) -> dict:
        kwargs = dict(options or {})
        if modality == "video":
            requested = kwargs.get("max_decoded_frame_bytes")
            kwargs["max_decoded_frame_bytes"] = (
                self.peak_limit if requested is None else min(self.peak_limit, requested)
            )
        kwargs["decoded_memory_reserver"] = self.reserve
        return kwargs

    def _limit_error(self, amount: int) -> ValueError:
        return ValueError(
            f"decoded media exceeds the per-request limit of {self._limit} bytes: "
            f"{amount} bytes requested"
        )

    def add_item(self, policy: _MediaPolicy) -> None:
        policy.check_items(self._items + 1)
        self._items += 1

    def charge_attachment(self, size: int, limit: int) -> int:
        with self._condition:
            while True:
                if self._cancelled:
                    raise ValueError("decoded media loading was cancelled")
                total = self._attachments + size
                if total > limit:
                    return total
                retained = self._retained + self._reserved_retained + size
                if retained > self._limit or self._retained + size > self._peak_limit:
                    raise self._limit_error(retained)
                if self._used + size <= self._peak_limit:
                    break
                self._condition.wait()
            self._attachments = total
            self._used += size
            self._retained += size
            return total

    def reserve(self, peak_bytes: int, retained_bytes: int) -> _DecodedMediaReservation:
        if not 0 <= retained_bytes <= peak_bytes:
            raise ValueError("decoded media sizes must satisfy 0 <= retained <= peak")
        with self._condition:
            while True:
                if self._cancelled:
                    raise ValueError("decoded media loading was cancelled")
                if self._retained + self._reserved_retained + retained_bytes > self._limit:
                    raise self._limit_error(
                        self._retained + self._reserved_retained + retained_bytes
                    )
                if self._retained + peak_bytes > self._peak_limit:
                    raise ValueError(
                        f"decoded media exceeds the peak buffer limit of {self._peak_limit} bytes: "
                        f"{self._retained + peak_bytes} bytes requested"
                    )
                if self._used + peak_bytes <= self._peak_limit:
                    break
                self._condition.wait()
            self._used += peak_bytes
            self._reserved_retained += retained_bytes
        return _DecodedMediaReservation(self, peak_bytes, retained_bytes)

    def _shrink(self, peak_bytes: int, reserved_retained: int, retained_bytes: int) -> None:
        with self._condition:
            self._used -= peak_bytes - retained_bytes
            self._reserved_retained -= reserved_retained - retained_bytes
            self._condition.notify_all()

    def _settle(self, peak_bytes: int, reserved_retained: int, retained_bytes: int) -> None:
        with self._condition:
            self._used -= peak_bytes
            self._reserved_retained -= reserved_retained
            try:
                if self._cancelled:
                    return
                if retained_bytes < 0:
                    raise ValueError("decoded media size cannot be negative")
                if self._retained + self._reserved_retained + retained_bytes > self._limit:
                    raise self._limit_error(
                        self._retained + self._reserved_retained + retained_bytes
                    )
                if self._used + retained_bytes > self._peak_limit:
                    raise self._limit_error(
                        self._retained + self._reserved_retained + retained_bytes
                    )
                self._used += retained_bytes
                self._retained += retained_bytes
            finally:
                self._condition.notify_all()

    def cancel(self) -> None:
        with self._condition:
            self._used -= self._retained
            self._retained = 0
            self._attachments = 0
            self._cancelled = True
            self._condition.notify_all()


def _decoded_image_bytes(image: Any) -> int:
    import numpy as np
    import torch
    from PIL import Image

    if isinstance(image, ImageData):
        # The loader's record: charge the decoded image inside it.
        image = image.image
    if isinstance(image, torch.Tensor):
        return image.numel() * image.element_size()
    if isinstance(image, np.ndarray):
        return image.nbytes
    if isinstance(image, Image.Image):
        return image.width * image.height * len(image.getbands())
    raise TypeError(f"unsupported decoded image type: {type(image).__name__}")


def _decoded_audio_data_bytes(audio: AudioData) -> int:
    import numpy as np
    import torch

    if isinstance(audio.samples, torch.Tensor):
        return audio.samples.numel() * audio.samples.element_size()
    if isinstance(audio.samples, np.ndarray):
        return audio.samples.nbytes
    raise TypeError(f"unsupported decoded audio type: {type(audio.samples).__name__}")


def _decoded_audio_bytes(audio: Any) -> int:
    if isinstance(audio, AudioData):
        return _decoded_audio_data_bytes(audio)
    if not isinstance(audio, tuple) or len(audio) != 2:
        raise TypeError(f"unsupported decoded audio type: {type(audio).__name__}")
    return _decoded_audio_data_bytes(AudioData(samples=audio[0], sample_rate=audio[1]))
