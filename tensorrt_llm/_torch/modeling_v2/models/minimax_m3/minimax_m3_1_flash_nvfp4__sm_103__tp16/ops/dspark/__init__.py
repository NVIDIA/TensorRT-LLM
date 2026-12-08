# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Speculative-decoding entries: the drafter's own ops."""

# Programmatic dependent launch (PDL) of the drafter step's own Triton kernels in this package
# (``_qk_norm_rope_kernel``,
# ``_inputs_kernel``, ``_ctx_store_kernel``, ``_advance_kernel``, ``_indices_kernel``, ``_refresh_kernel_2d``). Off by
# default; a target turns it on with ``enable_launch_pdl`` before it captures its graphs. When on, each of those
# launches carries the programmatic stream serialization attribute and its kernel runs ``griddepcontrol.wait`` before
# its first
# global load or store, then releases its own dependents at once (they still wait for this grid to complete before
# reading its outputs). Same arithmetic either way; only the launch overlap changes.
_LAUNCH_PDL = [False]


def enable_launch_pdl(enabled: bool = True) -> bool:
    """Launch the drafter step kernels above with PDL (process-wide; call before graph capture)."""
    _LAUNCH_PDL[0] = bool(enabled)
    return _LAUNCH_PDL[0]


def launch_pdl_kwargs() -> dict:
    """The extra launch arguments of a kernel above: ``USE_PDL`` (its wait / release prologue) and Triton's
    ``launch_pdl``, or nothing (the stock launch) when PDL is off."""
    return {"USE_PDL": True, "launch_pdl": True} if _LAUNCH_PDL[0] else {}
