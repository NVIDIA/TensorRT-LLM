# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash capture taps of a carried context step, written by one cast-copy kernel (opt-in).

The built-in decoder layer ends with ``spec_metadata.maybe_capture_hidden_states(layer,
hidden_states, None)``. On a capture layer ``DFlashSpecMetadata.maybe_capture_hidden_states``
converts the FP32 residual into a fresh BF16 tensor (``.to(bfloat16)``) and then moves it into
the layer's columns ``[i * hidden, (i + 1) * hidden)`` of the capture buffer, rows ``[0, M)``,
with ``inplace_slice_copy`` (a ``cudaMemcpy2DAsync`` device-to-device copy). On a context step
of 8,192 rows that is a 128 MiB copy-engine copy after a 128 MiB cast, on every capture layer of
every stage.

With ``TRTLLM_PP_DFLASH_DIRECT_TAP=1`` the stage forward that carries the captures
(``carry.CaptureCarry.forward_stage``) runs its layers with ``direct_taps``: the metadata's tap
is ``direct_capture`` for the duration, which writes the conversion straight into the capture
columns (``Tensor.copy_`` into the column view). ``.to(bfloat16)`` is ``_to_copy``: an empty
BF16 tensor and the same ``copy_`` conversion, so the bytes stored are the built-in tap's, at
the same addresses (a CUDA graph captured with the direct tap stores into the buffer the
built-in tap would have filled). A call the direct tap does not take (a residual to fold, a
buffer or source that is not 2-D, rows past the buffer) runs the built-in tap.

Only a metadata whose class keeps the built-in tap is taken (``refusal``): a class with its
own ``maybe_capture_hidden_states`` keeps it. The switch is read once per stage at install
(``direct_tap_enabled``); it changes no message, so the stages need not agree on it.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, Iterator, Mapping, Optional

import torch

#: The opt-in switch (``"1"``); unset or anything else keeps the built-in tap.
DIRECT_TAP_ENV = "TRTLLM_PP_DFLASH_DIRECT_TAP"


def direct_tap_enabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether ``TRTLLM_PP_DFLASH_DIRECT_TAP`` is ``"1"`` (whitespace-stripped)."""
    env = os.environ if environ is None else environ
    return env.get(DIRECT_TAP_ENV, "0").strip() == "1"


def _builtin_metadata_class() -> type:
    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata

    return DFlashSpecMetadata


def refusal(spec_metadata: Any, builtin: Optional[type] = None) -> Optional[str]:
    """Why ``spec_metadata``'s taps stay the built-in ones (None when the direct tap takes
    them): no metadata, or a class whose ``maybe_capture_hidden_states`` is not the built-in
    ``DFlashSpecMetadata``'s (``builtin``, imported when None)."""
    if spec_metadata is None:
        return "no speculative metadata"
    builtin = _builtin_metadata_class() if builtin is None else builtin
    method = getattr(type(spec_metadata), "maybe_capture_hidden_states", None)
    if method is not getattr(builtin, "maybe_capture_hidden_states", None):
        return f"{type(spec_metadata).__name__} has its own maybe_capture_hidden_states"
    return None


def direct_capture(
    spec_metadata: Any,
    layer_id: int,
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> None:
    """``DFlashSpecMetadata.maybe_capture_hidden_states`` with the conversion stored in place.

    Reads the metadata's buffer and layer map at the call, so a buffer swapped in for the
    duration of a stage forward (``carry._Staging.own_taps``) is the one written.
    """
    buffer = spec_metadata.captured_hidden_states
    if buffer is None:
        return
    index = spec_metadata._layer_to_idx.get(layer_id)
    if index is None:
        return
    hidden = int(spec_metadata.hidden_size)
    rows = hidden_states.shape[0] if hidden_states.dim() == 2 else -1
    if (
        residual is not None
        or buffer.dim() != 2
        or rows < 0
        or rows > buffer.shape[0]
        or hidden_states.shape[1] != hidden
        or (index + 1) * hidden > buffer.shape[1]
    ):
        type(spec_metadata).maybe_capture_hidden_states(
            spec_metadata, layer_id, hidden_states, residual
        )
        return
    buffer[:rows, index * hidden : (index + 1) * hidden].copy_(hidden_states)


@contextlib.contextmanager
def direct_taps(spec_metadata: Any) -> Iterator[None]:
    """``spec_metadata``'s tap is ``direct_capture`` for the duration (an instance attribute
    over the class's method), restored after."""

    def tap(layer_id, hidden_states, residual=None):
        direct_capture(spec_metadata, layer_id, hidden_states, residual)

    held = spec_metadata.__dict__.get("maybe_capture_hidden_states")
    spec_metadata.maybe_capture_hidden_states = tap
    try:
        yield
    finally:
        if held is None:
            del spec_metadata.maybe_capture_hidden_states
        else:
            spec_metadata.maybe_capture_hidden_states = held
