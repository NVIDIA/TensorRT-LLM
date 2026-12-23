# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast path ``capture_fold``: the DFlash capture written by the fused post-FFN boundary kernel.

With DFlash, the built-in decoder layer ends with
``spec_metadata.maybe_capture_hidden_states(layer_idx, hidden_states, None)``.
On the capture layers (the drafter's ``target_layer_ids``) that is a
``float -> bfloat16`` copy kernel of the layer's FP32 updated residual and a
2-D device copy of the result into the capture buffer, columns
``[i * 8192, (i + 1) * 8192)`` of ``DFlashSpecMetadata.captured_hidden_states``
for the capture index ``i``, rows ``[0, M)``. Both run on the main stream
between the layer's post-FFN boundary and the next layer's QKV projection.

On a decode step the fused boundary kernel (``ops/comm/unpool_gather_boundary``)
computes that residual itself, so this fast path hands it the capture view and the
kernel stores the BF16 rounding next to its other outputs (same
round-to-nearest-even conversion as the copy kernel, same bytes, same
addresses). The re-classed decoder layer then makes no capture call for that
layer: it calls the built-in layer without ``spec_metadata`` and calls the
built-in capture itself when the boundary did not store it -- a call the fused
path did not take, a prefill step, or a layer the step does not capture --
right where the built-in layer would have, after its last kernel.

The built-in layer reads ``spec_metadata`` only for that capture call; it
also hands its keywords on to its attention. So on a call whose capture the
boundary stores, the attention of that layer runs without ``spec_metadata``.
No attention class of this target reads it (the built-in attention passes it
on only to sparse-attention hooks, which this model does not use); an
attention class that does read it cannot be combined with this feature
(``test_modeling_v2_musespark_open_capture_fold.py`` checks the classes).

On a decode call of at most 8 rows on a layer ``install`` counted as folded
(``folded_layers``, which ``boundary_early_release`` converts like any other), a capture the
boundary could not store is still made by the built-in cast and copy, after a
boundary that may already have released the next QKV GEMM without the
``dense_gemm_prefetch`` prefetch. The layer then logs why, once per layer and reason.

Decode steps of two to four requests (16, 24 or 32 rows, ``wide_prologue``
with the wide direct transports of ``unpool_into_boundary``). There the captured graph
arms the wide direct transport, whose boundary compiles a capture variant for every
folded layer at those rows. With the ``wide_capture_fold`` lever (``install(...,
wide=True)``, off by default) a call whose layer is armed on that transport takes
the transport's row capacity as its limit (``capture_rows``), so its boundary
stores the capture as at 8 rows; without it the limit stays ``fused_rows`` and
those calls make the built-in cast and copy.

Decode steps of 33..768 rows with the ``multi_request_ffn_join`` lever: a capture layer's join
runs that lever's kernel, which stores the capture of every call it takes (``capture_limit``
hands it the view); a call it declines makes the built-in cast and copy after the layer. The
lever takes only the capture layers' joins; the other layers' joins keep the built-in join.

Every reader of the buffer is the DFlash worker's prepare after the target
forward, on the same stream (or on a stream forked after the last capture
layer), so it still runs after the writer. The buffer address the kernel is
given is the one the built-in copy would have written at the same call, so a
CUDA graph bakes the same address either way.

This rests on built-in code: the decoder layer's forward
(``MuseSparkOpenDecoderLayer.forward``: where the capture call sits, and that
``spec_metadata`` is read only for it) and
``DFlashSpecMetadata.maybe_capture_hidden_states`` (what it stores).
"""

from __future__ import annotations

import os
from typing import Dict, FrozenSet, Optional, Tuple

import torch

from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
from tensorrt_llm.logger import logger

from ...ops.comm import unpool_gather_boundary as _unpool
from ...ops.comm.projection_inbox import MAX_ROWS
from ..projection_gathers.gathers import (
    MuseSparkOpenTepDecoderLayer,
    MuseSparkOpenTepGatedResidual,
    fused_rows,
)

#: The layer keyword ``DecodeTarget`` passes on decode steps.
LAYER_KWARG = "capture_fold"


def capture_rows(join, wide: bool) -> int:
    """The most rows of a call whose capture the post-FFN ``join``'s boundary may store.

    With ``wide`` and the join armed on a direct transport of more than 8 rows
    (``unpool_into_boundary``'s ``_unpool_direct_armed``, set for one captured decode
    forward of 16, 24 or 32 rows), that transport's row capacity; else ``fused_rows``.
    Host-side reads only: under a CUDA graph a per-capture constant.
    """
    armed = getattr(join, "_unpool_direct_armed", None) if wide else None
    if armed is not None and armed[0].max_rows > MAX_ROWS:
        return int(armed[0].max_rows)
    return fused_rows(join)


def capture_limit(join, wide: bool, hidden_states: torch.Tensor) -> int:
    """``capture_rows``, or the call's own row count when ``multi_request_ffn_join`` serves it.

    The multi-request join (the ``_multi_request_join`` op of the post-FFN ``join``) stores the
    capture of every call it takes; ``serves`` reads only the row count and construction-time and
    per-capture host state, so the limit is a per-capture constant under a CUDA graph.
    """
    limit = capture_rows(join, wide)
    # pdlB: a 33..448-row decode step armed on projection_publish: the TEP8 cluster join stores the
    # capture (consume_unpool hands it the view); a call it does not store falls back below.
    published = getattr(join, "_published", None) if _PDLB_FOLD else None
    rows_pub = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    if (
        published is not None
        and published.is_armed
        and rows_pub > limit
        and rows_pub == getattr(published, "_rows", 0)
    ):
        return rows_pub
    joiner = getattr(join, "_multi_request_join", None)
    rows = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    if joiner is not None and rows > limit and joiner.serves(join, rows):
        return rows
    return limit


#: pdlB knobs (read once at import): MUSESPARK_OPEN_PDLB_FOLD=1 lets the TEP8 cluster join store the capture of armed
#: projection_publish steps (unset: the default behaviour).
_PDLB_FOLD = os.environ.get("MUSESPARK_OPEN_PDLB_FOLD", "") == "1"
_PDLB_SEEN: Dict[int, FrozenSet[int]] = {}


def _pdlb_log_once(rows: int, layer_idx: int) -> None:
    seen = _PDLB_SEEN.get(rows, frozenset())
    if layer_idx in seen:
        return
    seen = seen | {layer_idx}
    _PDLB_SEEN[rows] = seen
    if seen == _FOLDED_LAYERS:
        logger.info(
            f"[musespark_open] PDLB_FOLD: on {rows}-row decode steps the TEP8 cluster join stores the DFlash capture "
            f"of layers {sorted(seen)}"
        )


#: The row counts above 8 whose first capture stored by the wide direct boundary was logged.
_LOGGED_WIDE_ROWS: FrozenSet[int] = frozenset()


def _log_wide_once(rows: int) -> None:
    global _LOGGED_WIDE_ROWS
    if rows in _LOGGED_WIDE_ROWS:
        return
    _LOGGED_WIDE_ROWS = _LOGGED_WIDE_ROWS | {rows}
    logger.info(
        f"[musespark_open] capture_fold: on {rows}-row decode steps the wide direct boundary writes "
        "the DFlash capture"
    )


#: ``install``'s folded layers (``folded_layers``): the capture layers a step's joins store.
_FOLDED_LAYERS: FrozenSet[int] = frozenset()
#: Per row count above ``capture_rows``: the folded layers whose capture ``multi_request_ffn_join``
#: stored (host-side; under a CUDA graph, at capture).
_JOINED_ROWS: Dict[int, FrozenSet[int]] = {}


def _log_joined_once(rows: int, layer_idx: int) -> None:
    """Log once per row count, when ``multi_request_ffn_join`` stored the capture of every folded layer."""
    seen = _JOINED_ROWS.get(rows, frozenset())
    if layer_idx in seen:
        return
    seen = seen | {layer_idx}
    _JOINED_ROWS[rows] = seen
    if seen == _FOLDED_LAYERS:
        logger.info(
            f"[musespark_open] capture_fold: on {rows}-row decode steps multi_request_ffn_join stores "
            f"the DFlash capture of layers {sorted(seen)}"
        )


def capture_layers(spec_config) -> Tuple[int, ...]:
    """The target layers a DFlash drafter captures, from the speculative config.

    DFlash only: ``destination`` folds ``DFlashSpecMetadata``'s capture and no
    other mode's.

    Raises:
        ValueError: if there is no DFlash drafter, or it names no capture layers.
    """
    mode = getattr(spec_config, "spec_dec_mode", None)
    dflash = mode is not None and mode.is_dflash()
    layers = getattr(spec_config, "target_layer_ids", None) if dflash else None
    if not layers:
        raise ValueError(
            "[musespark_open] capture_fold writes the DFlash capture from the post-FFN boundary; it needs a "
            "DFlash speculative config with target_layer_ids"
        )
    return tuple(sorted(int(layer) for layer in layers))


def destination(
    spec_metadata, layer_idx: int, hidden_states: torch.Tensor, max_rows: int = MAX_ROWS
):
    """The view the built-in capture of ``layer_idx`` would write this call, or ``None``.

    ``None`` whenever the built-in capture would not cast the FP32 residual into
    a BF16 buffer of this layout (no DFlash metadata, no buffer, a layer the
    step does not capture, another dtype or width, more rows than the fused
    boundary takes: ``max_rows``). Host-side reads only: under a CUDA graph each is a
    per-capture constant.
    """
    return _destination(spec_metadata, layer_idx, hidden_states, max_rows)[0]


def _destination(
    spec_metadata, layer_idx: int, hidden_states: torch.Tensor, max_rows: int = MAX_ROWS
) -> Tuple[Optional[torch.Tensor], Optional[str]]:
    """``destination``'s view, or why there is none when the built-in capture still writes.

    ``(view, None)`` when the boundary can store the capture. ``(None, None)``
    when the built-in capture writes nothing the fused boundary could have
    written: no metadata, no buffer, a layer the step does not capture, or more
    rows than the fused boundary takes (its built-in path then runs as well).
    ``(None, reason)`` when the built-in capture writes, through its cast and
    copy, a capture the boundary does not store.
    """
    if spec_metadata is None:
        return None, None
    if (
        type(spec_metadata).maybe_capture_hidden_states
        is not DFlashSpecMetadata.maybe_capture_hidden_states
    ):
        return None, (f"{type(spec_metadata).__name__} has its own maybe_capture_hidden_states")
    buffer = getattr(spec_metadata, "captured_hidden_states", None)
    index = getattr(spec_metadata, "_layer_to_idx", {}).get(layer_idx)
    if buffer is None or index is None:
        return None, None
    rows = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    if hidden_states.dim() == 2 and not 1 <= rows <= max_rows:
        return None, None
    hidden = _unpool.HIDDEN
    if not (
        hidden_states.dim() == 2
        and getattr(spec_metadata, "hidden_size", None) == hidden
        and hidden_states.dtype == torch.float32
        and hidden_states.shape[-1] == hidden
        and buffer.dtype == torch.bfloat16
        and buffer.dim() == 2
        and buffer.is_contiguous()
        and buffer.device == hidden_states.device
        and rows <= buffer.shape[0]
        and (index + 1) * hidden <= buffer.shape[1]
    ):
        return None, (
            f"residual {tuple(hidden_states.shape)} {hidden_states.dtype} on "
            f"{hidden_states.device}, capture buffer {tuple(buffer.shape)} {buffer.dtype} "
            f"on {buffer.device}, hidden_size {getattr(spec_metadata, 'hidden_size', None)}"
        )
    view = buffer[:rows, index * hidden : (index + 1) * hidden]
    if not _unpool.capture_fits(view, rows, hidden_states.device):
        return None, (
            f"capture view {tuple(view.shape)} stride {tuple(view.stride())} does not fit "
            "the boundary's store"
        )
    return view, None


class MuseSparkOpenTepCaptureDecoderLayer(MuseSparkOpenTepDecoderLayer):
    """The projection-gather decoder layer, whose post-FFN boundary may also write the DFlash capture.

    ``_capture_folded``: ``install`` counted this layer as folded (``folded_layers``).
    ``_capture_fold_fallbacks``: the reasons already logged for this layer.
    ``_capture_fold_wide``: ``install``'s ``wide`` (see ``capture_rows``).
    """

    _capture_folded: bool = False
    _capture_fold_fallbacks: frozenset = frozenset()
    _capture_fold_wide: bool = False

    def forward(
        self,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        attn_metadata,
        precomputed_attn_input=None,
        next_layer_norm=None,
        sp_num_tokens: Optional[int] = None,
        capture_fold: bool = False,
        **kwargs,
    ):
        spec_metadata = kwargs.get("spec_metadata")
        view, reason = (
            _destination(
                spec_metadata,
                self.layer_idx,
                hidden_states,
                capture_limit(self.add_ffn, self._capture_fold_wide, hidden_states),
            )
            if capture_fold
            else (None, None)
        )
        if view is not None and next_layer_norm is None:
            view, reason = None, "the call has no next-layer norm, so no fused boundary"
        elif view is not None and sp_num_tokens is not None:
            view, reason = None, "a sequence-parallel call"
        if view is None:
            if reason is not None:
                self._capture_fold_fallback(reason)
            return super().forward(
                position_ids,
                hidden_states,
                attn_metadata,
                precomputed_attn_input=precomputed_attn_input,
                next_layer_norm=next_layer_norm,
                sp_num_tokens=sp_num_tokens,
                **kwargs,
            )
        join = self.add_ffn
        join._capture_fold = view
        join._capture_stored = False
        try:
            result = super().forward(
                position_ids,
                hidden_states,
                attn_metadata,
                precomputed_attn_input=precomputed_attn_input,
                next_layer_norm=next_layer_norm,
                sp_num_tokens=sp_num_tokens,
                **{key: value for key, value in kwargs.items() if key != "spec_metadata"},
            )
            stored = join._capture_stored
        finally:
            join._capture_fold = None
            join._capture_stored = False
        updated = result[0] if isinstance(result, tuple) else result
        if stored and view.shape[0] > MAX_ROWS:
            if view.shape[0] <= capture_rows(join, self._capture_fold_wide):
                _log_wide_once(int(view.shape[0]))
            else:
                pub = getattr(join, "_published", None)
                if _PDLB_FOLD and pub is not None and pub.is_armed:
                    _pdlb_log_once(int(view.shape[0]), self.layer_idx)
                else:
                    _log_joined_once(int(view.shape[0]), self.layer_idx)
        if not stored:
            # The boundary took the built-in path: the built-in capture, where the
            # built-in layer makes it (after its last kernel).
            self._capture_fold_fallback("the post-FFN join did not take its fused boundary")
            spec_metadata.maybe_capture_hidden_states(self.layer_idx, updated, None)
        return result

    def _capture_fold_fallback(self, reason: str) -> None:
        """Log, once per reason, a built-in capture on a layer ``install`` counted as folded.

        Host-side only (under a CUDA graph: at capture). Such a call runs the
        built-in cast and copy after the boundary, which ``boundary_early_release`` (when installed)
        set to release the next QKV GEMM at entry and whose ``dense_gemm_prefetch`` prefetch it
        dropped, as for a folded layer.
        """
        if not self._capture_folded or reason in self._capture_fold_fallbacks:
            return
        self._capture_fold_fallbacks = self._capture_fold_fallbacks | {reason}
        logger.warning(
            f"[musespark_open] capture_fold: layer {self.layer_idx}'s DFlash capture falls back to the built-in "
            f"cast and copy on a decode call ({reason}); the layer was installed as folded, "
            "so with boundary_early_release those copies follow a boundary that released the next QKV early"
        )


def folded_layers(model, spec_config) -> frozenset:
    """The capture layers whose post-FFN boundary writes the capture once ``install`` ran.

    Every capture layer but the last decoder layer (which has no fused boundary).
    ``boundary_early_release`` converts these layers' QKV edges like any other: no plain copy follows
    their boundary any more.
    """
    last = len(model.layers) - 1
    return frozenset(layer for layer in capture_layers(spec_config) if 0 <= layer < last)


def install(model, spec_config, wide: bool = False) -> dict:
    """Re-class every decoder layer for ``capture_fold``; the layer keyword ``DecodeTarget`` passes.

    Run after ``projection_gathers.install`` fused the unpool site. ``wide`` (the
    ``wide_capture_fold`` lever) lets a call armed on the wide direct transport store its
    capture too (``capture_rows``).

    Raises:
        ValueError: without a DFlash drafter's capture layers, or when a layer is
            not the projection-gather decoder layer with its fused post-FFN join.
    """
    global _FOLDED_LAYERS
    layers = capture_layers(spec_config)
    for layer in model.layers:
        if type(layer) is not MuseSparkOpenTepDecoderLayer or not isinstance(
            layer.add_ffn, MuseSparkOpenTepGatedResidual
        ):
            raise ValueError(
                "[musespark_open] capture_fold writes the capture from the fused post-FFN boundary; layer "
                f"{layer.layer_idx} is {type(layer).__name__} with {type(layer.add_ffn).__name__}"
            )
    folded = sorted(folded_layers(model, spec_config))
    _FOLDED_LAYERS = frozenset(folded)
    logger.info(f"[musespark_open] PDLB capture fold: fold={_PDLB_FOLD}")
    wide = bool(wide)
    for layer in model.layers:
        layer.__class__ = MuseSparkOpenTepCaptureDecoderLayer
        layer._capture_folded = layer.layer_idx in folded
        layer._capture_fold_fallbacks = frozenset()
        layer._capture_fold_wide = wide
    logger.info(
        f"[musespark_open] capture_fold: the post-FFN boundary writes the DFlash capture of layers {folded} "
        f"on decode steps of at most {MAX_ROWS} rows"
        + (
            "; with wide_capture_fold also on the decode steps of 16/24/32 rows armed on "
            "unpool_into_boundary's wide direct transport"
            if wide
            else ""
        )
        + (
            f"; layers {sorted(set(layers) - set(folded))} keep the built-in copy"
            if len(folded) < len(layers)
            else ""
        )
    )
    return {LAYER_KWARG: True}
