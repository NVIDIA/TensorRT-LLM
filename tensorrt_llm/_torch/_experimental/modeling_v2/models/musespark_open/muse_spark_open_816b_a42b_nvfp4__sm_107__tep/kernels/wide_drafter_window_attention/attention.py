# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""This target's drafter window attention on decode steps of 33..1024 rows (``wide_drafter_window_attention``).

``drafter_block_decode``'s written-out block decode (``windowed_block_decode``)
calls ``ops/spec/dflash_window_attention`` once per drafter layer, whose split
geometry is the one-request tuning (65 one-tile splits per request and KV head).
With this fast path installed, a block decode of ``MIN_ROWS``..``MAX_ROWS`` rows
(5 to 128 requests at K = 7) calls ``ops/spec/dflash_window_attention_wide``
instead: the same attention and the same fused append, cut into a few pipelined
splits per request. Block decodes of fewer rows (one request, and the two to
four requests of the 9..32-row band) keep the one-request op, its geometry and its
PDL merge trigger.

The install binds a ``WideWindowAttention`` to the drafter
(``draft_model._wide_window_attention``), which the block decode asks per call
(``takes``): a pure function of the call's row count, the same on every rank.
It needs ``drafter_block_decode``'s block decode bound to the drafter, and every
drafter layer's attention geometry one the wide op takes.
"""

from __future__ import annotations

import types
from typing import Optional

import torch
from torch import nn

from tensorrt_llm.logger import logger

from ...ops.spec.dflash_window_attention import MAX_SPLITS
from ...ops.spec.dflash_window_attention_wide import (
    dflash_window_attention_wide,
    split_keys_for,
    wide_geometry_unsupported_reason,
    wide_window_attention_launch,
)

#: Fewest rows (block rows x requests) a block decode sends to the wide op: five
#: requests at K = 7. Fewer rows are the one-request path and the 9..32-row band.
MIN_ROWS = 33
#: Most rows: 128 requests at K = 7, the widest step the op is certified on.
MAX_ROWS = 1024
#: The drafter attribute the block decode reads.
ATTRIBUTE = "_wide_window_attention"


#: ``tep8_drafter_wide_gemms__WIDE_WINDOW_*`` (``install_tep8``): the key-tile width of the TP8 geometry.
TEP8_BLOCK_N = 64


class WideWindowAttention:
    """The wide window attention, for block decodes of ``min_rows``..``MAX_ROWS`` rows.

    ``splits`` (0: ``wide_launch_config``'s TP4-tuned table): cut every request's window into at most
    this many pipelined splits of ``TEP8_BLOCK_N``-key tiles, ``num_warps`` warps and ``stages`` loads
    in flight per program (the TP8 geometry of ``install_tep8``; one KV head per rank, so the split
    grid is half the TP4 one at the same request count).
    """

    def __init__(
        self, min_rows: int = MIN_ROWS, splits: int = 0, num_warps: int = 8, stages: int = 2
    ) -> None:
        self.min_rows = int(min_rows)
        self.splits = int(splits)
        self.num_warps = int(num_warps)
        self.stages = int(stages)

    def takes(self, rows: int) -> bool:
        """Whether a block decode of ``rows`` rows calls this instead of the one-request op."""
        return self.min_rows <= rows <= MAX_ROWS

    def settings(self) -> tuple:
        return (self.min_rows, self.splits, self.num_warps, self.stages)

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cache_batch_idx: torch.Tensor,
        window_size: tuple[int, int],
        enable_pdl: bool,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        page_table: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """``dflash_window_attention_wide`` with the block decode's arguments (default scale)."""
        if self.splits:
            span = window_size[0] + q.shape[1]
            split_keys = max(
                split_keys_for(span, TEP8_BLOCK_N, self.splits),
                split_keys_for(span, TEP8_BLOCK_N, MAX_SPLITS),
            )
            return wide_window_attention_launch(
                q,
                k_cache,
                v_cache,
                cache_seqlens,
                cache_batch_idx,
                window_size,
                None,
                enable_pdl,
                k_new,
                v_new,
                block_n=TEP8_BLOCK_N,
                split_keys=split_keys,
                num_warps=self.num_warps,
                stages=self.stages,
                merge_warps=4,
                page_table=page_table,
            )
        return dflash_window_attention_wide(
            q,
            k_cache,
            v_cache,
            cache_seqlens,
            cache_batch_idx,
            window_size,
            None,
            enable_pdl,
            k_new,
            v_new,
            page_table,
        )


def unsupported_reason(draft_model: Optional[nn.Module]) -> Optional[str]:
    """Why the wide window attention cannot be installed on ``draft_model``, or None."""
    from ..drafter_block_decode.block_decode import windowed_block_decode

    if draft_model is None:
        return "no drafter"
    bound = draft_model.__dict__.get("dflash_forward")
    if not (isinstance(bound, types.MethodType) and bound.__func__ is windowed_block_decode):
        return "the drafter does not run drafter_block_decode's block decode"
    block_size = getattr(draft_model, "block_size", None)
    if not block_size:
        return "the drafter declares no block size"
    reason = wide_geometry_unsupported_reason(int(block_size))
    if reason is not None:
        return reason
    return None


def install(draft_model: Optional[nn.Module]) -> bool:
    """Bind the wide window attention to the drafter's block decode. Idempotent.

    Call after ``drafter_block_decode``'s install. Returns whether this call
    changed the drafter.

    Raises:
        ValueError: when the drafter cannot take it (``unsupported_reason``).
    """
    reason = unsupported_reason(draft_model)
    if reason is not None:
        raise ValueError(
            f"[musespark_open] wide_drafter_window_attention cannot run here: {reason}"
        )
    if isinstance(draft_model.__dict__.get(ATTRIBUTE), WideWindowAttention):
        return False
    setattr(draft_model, ATTRIBUTE, WideWindowAttention())
    logger.info(
        "[musespark_open] wide_drafter_window_attention: drafter window attention of "
        f"{MIN_ROWS}..{MAX_ROWS}-row block decodes on the multi-request split geometry"
    )
    return True


def install_tep8(
    draft_model: Optional[nn.Module], min_rows: int, splits: int, num_warps: int, stages: int
) -> bool:
    """Bind the wide window attention to a TP8 drafter's block decode for ``min_rows``..``MAX_ROWS``-row
    calls on the TP8 split geometry (``WideWindowAttention``; ``tep8_drafter_wide_gemms__WIDE_WINDOW_*``).

    Idempotent for the same settings. The split boundaries differ from the one-request op's, so the
    drafter's attention output is not bitwise that op's (the same error gate; drafter numerics only).

    Raises:
        ValueError: when the drafter cannot take it (``unsupported_reason``), or a wide window
            attention with other settings is already bound.
    """
    reason = unsupported_reason(draft_model)
    if reason is not None:
        raise ValueError(
            f"[musespark_open] tep8_drafter_wide_gemms__WIDE_WINDOW_MIN_ROWS cannot run here: {reason}"
        )
    wanted = WideWindowAttention(min_rows, splits, num_warps, stages)
    bound = draft_model.__dict__.get(ATTRIBUTE)
    if isinstance(bound, WideWindowAttention):
        if bound.settings() != wanted.settings():
            raise ValueError(
                "[musespark_open] tep8_drafter_wide_gemms__WIDE_WINDOW_*: a wide window attention with "
                f"settings {bound.settings()} is already bound (asked {wanted.settings()})"
            )
        return False
    setattr(draft_model, ATTRIBUTE, wanted)
    logger.info(
        "[musespark_open] tep8_drafter_wide_gemms__WIDE_WINDOW_MIN_ROWS: drafter window attention of "
        f"{min_rows}..{MAX_ROWS}-row block decodes on the multi-request split geometry (splits "
        f"{splits or 'table'}, {num_warps} warps, {stages} stages)"
    )
    return True


#: TEP8 (knob ``MUSESPARK_OPEN_SM107_TEP8_DRAFTER_WIDE_WINDOW`` in drafter.py, default off): the
#: wide op on TP8 block decodes of ``TEP8_MIN_ROWS``..``TEP8_MAX_ROWS`` rows, whose served path is
#: ``dflash_window_attention``'s one-request geometry (65 one-tile splits per request + the merge). Same numerics class
#: (split boundaries; the op's error gate); the appended K/V bytes are the served op's. Fewer rows keep the served op.
#: The floor: ``MUSESPARK_OPEN_SM107_TEP8_DRAFTER_WIDE_WINDOW__MIN_REQUESTS`` (unset: 17 requests; an
#: integer 2..32, anything else raises at import, the main knob on or off).
_TEP8_MIN_RAW = (
    __import__("os")
    .environ.get("MUSESPARK_OPEN_SM107_TEP8_DRAFTER_WIDE_WINDOW__MIN_REQUESTS", "")
    .strip()
)
if not _TEP8_MIN_RAW:
    TEP8_MIN_REQUESTS = 17  # X + 1 (the dflash_window_attention_kf band below it)
elif _TEP8_MIN_RAW.isdigit() and 2 <= int(_TEP8_MIN_RAW) <= 32:
    TEP8_MIN_REQUESTS = int(_TEP8_MIN_RAW)
else:
    raise ValueError(
        "MUSESPARK_OPEN_SM107_TEP8_DRAFTER_WIDE_WINDOW__MIN_REQUESTS is unset (17) or an integer 2..32, got "
        + repr(_TEP8_MIN_RAW)
    )
#: The ceiling: ``MUSESPARK_OPEN_SM107_TEP8_DRAFTER_WIDE_WINDOW__MAX_REQUESTS`` (unset: 32 requests = 256 rows; an integer
#: 32..128, anything else raises at import). Above 32 requests the wide op replaces the one-request geometry the block
#: decode falls back to there (the same numerics class as at 17..32; the op is certified to ``MAX_ROWS``).
_TEP8_MAX_RAW = (
    __import__("os")
    .environ.get("MUSESPARK_OPEN_SM107_TEP8_DRAFTER_WIDE_WINDOW__MAX_REQUESTS", "")
    .strip()
)
if not _TEP8_MAX_RAW:
    TEP8_MAX_REQUESTS = 32
elif _TEP8_MAX_RAW.isdigit() and 32 <= int(_TEP8_MAX_RAW) <= 128:
    TEP8_MAX_REQUESTS = int(_TEP8_MAX_RAW)
else:
    raise ValueError(
        "MUSESPARK_OPEN_SM107_TEP8_DRAFTER_WIDE_WINDOW__MAX_REQUESTS is unset (32) or an integer 32..128, got "
        + repr(_TEP8_MAX_RAW)
    )
TEP8_BLOCK_ROWS = 8
TEP8_MIN_ROWS, TEP8_MAX_ROWS = (
    TEP8_BLOCK_ROWS * TEP8_MIN_REQUESTS,
    TEP8_BLOCK_ROWS * TEP8_MAX_REQUESTS,
)
#: The split geometry at TP8 (rows as ``WIDE_GEOMETRY``'s: min requests, block_n, splits, warps, stages); None = WIDE_GEOMETRY.
TEP8_GEOMETRY = ((1, 64, 11, 8, 3),)
_TEP8_LOGGED = set()


class Tep8WideWindowAttention(WideWindowAttention):
    """The wide window attention on TEP8 block decodes of ``TEP8_MIN_ROWS``..``TEP8_MAX_ROWS`` rows."""

    def takes(self, rows: int) -> bool:
        return TEP8_MIN_ROWS <= rows <= TEP8_MAX_ROWS

    def __call__(
        self,
        q,
        k_cache,
        v_cache,
        cache_seqlens,
        cache_batch_idx,
        window_size,
        enable_pdl,
        k_new,
        v_new,
        page_table,
    ):
        from ...ops.spec.dflash_window_attention_wide import (
            WIDE_GEOMETRY,
            wide_launch_config,
            wide_window_attention_launch,
        )

        rows = q.shape[0] * q.shape[1]
        config = wide_launch_config(
            q.shape[0], window_size[0] + q.shape[1], TEP8_GEOMETRY or WIDE_GEOMETRY
        )
        if rows not in _TEP8_LOGGED:
            _TEP8_LOGGED.add(rows)
            logger.info(
                f"[musespark_open] tep8_drafter_wide_window: block decodes of {rows} rows ({q.shape[0]} requests) run "
                f"dflash_window_attention_wide (band {TEP8_MIN_ROWS}-{TEP8_MAX_ROWS} rows; block_n {config['block_n']}, "
                f"split_keys {config['split_keys']}, warps {config['num_warps']}, stages {config['stages']})"
            )
        return wide_window_attention_launch(
            q,
            k_cache,
            v_cache,
            cache_seqlens,
            cache_batch_idx,
            window_size,
            None,
            enable_pdl,
            k_new,
            v_new,
            **config,
            page_table=page_table,
        )


def install_tep8_wide_band(draft_model: Optional[nn.Module]) -> bool:
    """Bind the TEP8 wide window attention to the drafter's block decode (1 KV head per rank). Idempotent.

    ``MUSESPARK_OPEN_SM107_TEP8_DRAFTER_WIDE_WINDOW``'s band (``TEP8_GEOMETRY``); ``install_tep8`` is the
    ``tep8_drafter_wide_gemms__WIDE_WINDOW_*`` lever's install."""
    reason = unsupported_reason(draft_model)
    if reason is None:
        attn0 = draft_model.model.layers[0].self_attn
        if int(attn0.num_key_value_heads) != 1 or int(attn0.num_heads) != 8:
            reason = f"{attn0.num_heads} query / {attn0.num_key_value_heads} KV heads per rank (the TEP8 drafter has 8 / 1)"
        elif int(draft_model.block_size) != TEP8_BLOCK_ROWS:
            reason = f"block size {draft_model.block_size} (the floor is in {TEP8_BLOCK_ROWS}-row blocks)"
    if reason is not None:
        raise ValueError(f"[musespark_open] tep8_drafter_wide_window cannot run here: {reason}")
    if isinstance(draft_model.__dict__.get(ATTRIBUTE), WideWindowAttention):
        return False
    setattr(draft_model, ATTRIBUTE, Tep8WideWindowAttention())
    logger.info(
        "[musespark_open] tep8_drafter_wide_window: drafter window attention of "
        f"{TEP8_MIN_ROWS}..{TEP8_MAX_ROWS}-row TEP8 block decodes on dflash_window_attention_wide "
        f"(geometry {'WIDE_GEOMETRY' if TEP8_GEOMETRY is None else TEP8_GEOMETRY})"
    )
    return True


# ---- the combined TEP8 dispatcher -------------------------------------------------------------------------------------------
#: ``MUSESPARK_OPEN_SM107_TEP8_DRAFTER_KF_WINDOW`` (on / off, default off): the cluster kernel (ops/spec/dflash_window_attention_kf)
#: on TEP8 block decodes of 2..``KF_MAX_REQUESTS`` requests (``..._KF_WINDOW__MAX_REQUESTS``, default 16, an integer 2..32).
#: ``MUSESPARK_OPEN_SM107_TEP8_DRAFTER_WIDE_WINDOW`` (on / off): C1-tp8 (above) from ``TEP8_MIN_REQUESTS`` (its
#: ``__MIN_REQUESTS``, default 17) to 32 requests. The cluster kernel first where both take a width. Order-only vs the served op (both
#: gated against an fp64 reference with the op's own error gate); the appended K/V bytes are the served op's.
def _knob(name):
    v = __import__("os").environ.get(name, "").strip().lower()
    if v in ("", "0", "off"):
        return False
    if v != "on":
        raise ValueError(f"{name} is unset, 0, off or on, got {v!r}")
    return True


TEP8_KF_ON = _knob("MUSESPARK_OPEN_SM107_TEP8_DRAFTER_KF_WINDOW")
TEP8_WIDE_ON = _knob("MUSESPARK_OPEN_SM107_TEP8_DRAFTER_WIDE_WINDOW")
_KF_MAX_RAW = (
    __import__("os")
    .environ.get("MUSESPARK_OPEN_SM107_TEP8_DRAFTER_KF_WINDOW__MAX_REQUESTS", "")
    .strip()
)
if not _KF_MAX_RAW:
    KF_MAX_REQUESTS = 16
elif _KF_MAX_RAW.isdigit() and 2 <= int(_KF_MAX_RAW) <= 32:
    KF_MAX_REQUESTS = int(_KF_MAX_RAW)
else:
    raise ValueError(
        "MUSESPARK_OPEN_SM107_TEP8_DRAFTER_KF_WINDOW__MAX_REQUESTS is unset (16) or an integer 2..32, got "
        + repr(_KF_MAX_RAW)
    )
KF_MIN_REQUESTS = 2
_KF_WARNED = set()


class Tep8DrafterWindow(Tep8WideWindowAttention):
    """The cluster kernel on 2..KF_MAX requests, C1-tp8 on TEP8_MIN_REQUESTS..32 (each only with its knob), on TEP8 block decodes."""

    def _kf_band(self, rows):
        return (
            TEP8_KF_ON
            and TEP8_BLOCK_ROWS * KF_MIN_REQUESTS <= rows <= TEP8_BLOCK_ROWS * KF_MAX_REQUESTS
        )

    def takes(self, rows: int) -> bool:
        return self._kf_band(rows) or (TEP8_WIDE_ON and TEP8_MIN_ROWS <= rows <= TEP8_MAX_ROWS)

    def __call__(
        self,
        q,
        k_cache,
        v_cache,
        cache_seqlens,
        cache_batch_idx,
        window_size,
        enable_pdl,
        k_new,
        v_new,
        page_table,
    ):
        rows = q.shape[0] * q.shape[1]
        if self._kf_band(rows):
            from ...ops.spec import dflash_window_attention_kf as _kf

            why = _kf.ineligible(
                q,
                k_cache,
                v_cache,
                cache_seqlens,
                cache_batch_idx,
                window_size,
                k_new,
                v_new,
                page_table,
            )
            if why is None and not _kf.compiled():
                if torch.cuda.is_current_stream_capturing():
                    why = "first call inside a CUDA-graph capture (the KF window kernel compiles on an eager call)"
                else:
                    _kf.compile_all()
                    logger.info(
                        f"[musespark_open] tep8_drafter_window: the KF window kernel compiled (cp.async shim {_kf.SHIM_USED})"
                    )
            if why is None:
                if ("kf", rows) not in _TEP8_LOGGED:
                    _TEP8_LOGGED.add(("kf", rows))
                    logger.info(
                        f"[musespark_open] tep8_drafter_window: block decodes of {rows} rows ({q.shape[0]} requests) run "
                        f"the KF window kernel (band {TEP8_BLOCK_ROWS * KF_MIN_REQUESTS}-{TEP8_BLOCK_ROWS * KF_MAX_REQUESTS} rows)"
                    )
                return _kf.kf_window_attention(
                    q, k_cache, v_cache, cache_seqlens, cache_batch_idx, page_table
                )
            if why not in _KF_WARNED:
                _KF_WARNED.add(why)
                logger.warning(
                    f"[musespark_open] tep8_drafter_window: the KF window kernel keeps the served path ({why})"
                )
            from ...ops.spec.dflash_window_attention import dflash_window_attention

            return dflash_window_attention(
                q,
                k_cache,
                v_cache,
                cache_seqlens,
                cache_batch_idx,
                window_size,
                None,
                enable_pdl,
                k_new,
                v_new,
                False,
                page_table,
                False,
            )
        return super().__call__(
            q,
            k_cache,
            v_cache,
            cache_seqlens,
            cache_batch_idx,
            window_size,
            enable_pdl,
            k_new,
            v_new,
            page_table,
        )


def install_tep8_window(draft_model) -> bool:
    """Bind the combined TEP8 dispatcher (``install_tep8_wide_band``'s checks). Idempotent."""
    reason = unsupported_reason(draft_model)
    if reason is None:
        attn0 = draft_model.model.layers[0].self_attn
        if int(attn0.num_key_value_heads) != 1 or int(attn0.num_heads) != 8:
            reason = f"{attn0.num_heads} query / {attn0.num_key_value_heads} KV heads per rank (the TEP8 drafter has 8 / 1)"
        elif int(draft_model.block_size) != TEP8_BLOCK_ROWS:
            reason = f"block size {draft_model.block_size} (the bands are in {TEP8_BLOCK_ROWS}-row blocks)"
    if reason is not None:
        raise ValueError(f"[musespark_open] tep8_drafter_window cannot run here: {reason}")
    if isinstance(draft_model.__dict__.get(ATTRIBUTE), Tep8DrafterWindow):
        return False
    setattr(draft_model, ATTRIBUTE, Tep8DrafterWindow())
    if TEP8_KF_ON:
        # compile at install (eager, before any graph capture); the first eager call in the band is only the fallback
        from ...ops.spec import dflash_window_attention_kf as _kf

        _kf.compile_all()
        logger.info(
            f"[musespark_open] tep8_drafter_window: the KF window kernel compiled (cp.async shim {_kf.SHIM_USED})"
        )
    kf = (
        f"the KF window kernel at {TEP8_BLOCK_ROWS * KF_MIN_REQUESTS}..{TEP8_BLOCK_ROWS * KF_MAX_REQUESTS} rows"
        if TEP8_KF_ON
        else "the KF window kernel off"
    )
    wide = (
        f"dflash_window_attention_wide at {TEP8_MIN_ROWS}..{TEP8_MAX_ROWS} rows"
        if TEP8_WIDE_ON
        else "wide off"
    )
    logger.info(
        f"[musespark_open] tep8_drafter_window: TEP8 drafter window attention: {kf}; {wide} "
        f"(geometry {TEP8_GEOMETRY}); KF first where both take a width"
    )
    return True
