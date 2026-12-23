# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""tp4attn O2 at TEP8: the overlapped two-head swa_t5 (ops/attention/swa_t5_o2.py, HKV 2 build) on TEP8 SWA decode steps of R_MIN..R_MAX
requests.

Knob ``MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5_O2=1`` (default off; read once at import; standalone: it does NOT need
``MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5``). Band params (read at import, validated at install):
``..._O2__R_MIN`` (default 24) and ``..._O2__R_MAX`` (default 46), 17 <= R_MIN <= R_MAX <= 46 (46 = one wave of O2 at HKV 2).

On a TEP8 rank (2 KV / 16 query heads) a sliding-window layer's pure-generation decode step of R_MIN..R_MAX sequences of 8 rows each
runs O2 HKV 2 (prep + RoPE + E4M3 K/V append + window attention + merge + norm-gate, one launch, grid (4, 1, R)) INSTEAD OF the served
chain that runs those steps today (multi_request_prep_append + built-in trtllm-gen FMHA + norm-gate): the served TEP8 swa_t5 (bddf)
and the CL8 TEP8 block take at most 16 requests. On a routed step ``multi_request_prep_append`` stands down on that layer.

NUMERICS: ORDER-ONLY vs the served chain (swa_t5-class: the served swa_cl8f / cl8 rounding points, MMA accumulation order and merge
association differ); BITWISE vs bddf at the same request count. Validate TEP8 accuracy before enabling it.

Pure host logic, no torch / tensorrt_llm import (CPU unit-tested).
"""

from __future__ import annotations

import os
from typing import Callable, Optional, Tuple

KNOB = "MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5_O2"
ENABLED = os.environ.get(KNOB, "") == "1"
R_MIN_KNOB, R_MAX_KNOB = KNOB + "__R_MIN", KNOB + "__R_MAX"
R_MIN_DEFAULT, R_MAX_DEFAULT = 24, 46
#: 17 (above every served TEP8 block path) .. 46 (one wave of O2 at HKV 2: 46 co-resident clusters).
R_LIMITS = (17, 46)
#: SWA_ONEWAVE OT (knob ``..._O2__TAIL=1``, default off = served bits): R_MAX may reach TAIL_MAX (64); a step of # codespell:ignore
#: R > ONE_WAVE requests runs O2 on its first ONE_WAVE requests (one O2 wave) and then the served TEP8 swa_t5 bddf on the other
#: R - ONE_WAVE (<= 18 <= 23: one bddf wave), two launches on the stream instead of two O2 waves. Both kernels are BITWISE vs
#: bddf per request (rows, appended K/V and output are per request), so the step is bitwise to bddf and to O2.
TAIL = ENABLED and os.environ.get(KNOB + "__TAIL", "") == "1"
ONE_WAVE, TAIL_MAX = 46, 64
if TAIL:
    R_LIMITS = (17, TAIL_MAX)
KV_HEADS, Q_HEADS = 2, 16
ROWS_PER_REQUEST = 8


def parse_band(environ=None) -> Tuple[int, int]:
    """(R_MIN, R_MAX) from ``environ`` (default os.environ). Raises ValueError for a non-integer or out-of-range value."""
    env = os.environ if environ is None else environ
    vals = []
    for name, default in ((R_MIN_KNOB, R_MIN_DEFAULT), (R_MAX_KNOB, R_MAX_DEFAULT)):
        raw = str(env.get(name, "")).strip()
        try:
            vals.append(int(raw) if raw else default)
        except ValueError:
            raise ValueError(f"[musespark_open] {name}={raw!r} is not an integer") from None
    lo, hi = vals
    if not (R_LIMITS[0] <= lo <= hi <= R_LIMITS[1]):
        raise ValueError(
            f"[musespark_open] swa_t5o2_tep8 band {lo}..{hi} (tail {TAIL}): needs {R_LIMITS[0]} <= {R_MIN_KNOB} <= {R_MAX_KNOB} <= "
            f"{R_LIMITS[1]}"
        )
    return lo, hi


try:
    BAND: Optional[Tuple[int, int]] = parse_band()
    BAND_ERROR: Optional[str] = None
except ValueError as _e:  # reported (raised) at install, only when the knob is on
    BAND, BAND_ERROR = None, str(_e)


def in_band(
    requests: int,
    num_kv_heads: int,
    enabled: Optional[bool] = None,
    band: Optional[Tuple[int, int]] = None,
) -> bool:
    """Whether a step of ``requests`` sequences on a layer of ``num_kv_heads`` KV heads is the knob's by its shape alone."""
    on = ENABLED if enabled is None else bool(enabled)
    b = BAND if band is None else band
    return bool(on and b is not None and num_kv_heads == KV_HEADS and b[0] <= requests <= b[1])


def _host_values(seq_lens, n: int):
    if seq_lens is None or bool(getattr(seq_lens, "is_cuda", False)):
        return None
    try:
        values = seq_lens[:n]
        values = values.tolist() if hasattr(values, "tolist") else list(values)
    except Exception:  # noqa: BLE001
        return None
    return [int(v) for v in values] if len(values) >= n else None


def route(
    *,
    num_kv_heads: int,
    num_q_heads: int,
    sliding: bool,
    num_seqs: int,
    num_generations: int,
    num_contexts: int,
    beam_width: int,
    rows: int,
    seq_lens,
    ready: Callable[[], bool],
    static_why: Optional[str] = None,
    enabled: Optional[bool] = None,
    band: Optional[Tuple[int, int]] = None,
) -> Tuple[bool, Optional[str]]:
    """``(routed, reason)`` of one layer's step: ``(True, None)`` O2 HKV 2; ``(False, None)`` not the knob's step by shape (silent;
    the served path); ``(False, reason)`` an in-band step the knob declines (logged once per reason)."""
    if not (sliding and in_band(num_seqs, num_kv_heads, enabled, band)):
        return False, None
    if static_why is not None:
        return False, static_why
    if num_q_heads != Q_HEADS:
        return False, f"{num_q_heads} query heads per rank (needs {Q_HEADS})"
    if num_contexts != 0 or num_generations != num_seqs:
        return False, "not a pure generation step"
    if beam_width != 1:
        return False, "beam search"
    if rows <= 0 or rows % num_seqs:
        return False, f"{rows} rows over {num_seqs} sequences (uneven)"
    per = rows // num_seqs
    if per != ROWS_PER_REQUEST:
        return False, f"{per} rows per request (O2: {ROWS_PER_REQUEST})"
    values = _host_values(seq_lens, num_seqs)
    if values is None:
        return False, "no host seq_lens"
    if any(v != per for v in values):
        return False, "sequences of different row counts"
    if not ready():
        return False, "the O2 HKV 2 build is not compiled and a CUDA-graph capture is running"
    return True, None


__all__ = [
    "BAND",
    "BAND_ERROR",
    "ENABLED",
    "ONE_WAVE",
    "TAIL",
    "KNOB",
    "KV_HEADS",
    "Q_HEADS",
    "in_band",
    "parse_band",
    "route",
]
