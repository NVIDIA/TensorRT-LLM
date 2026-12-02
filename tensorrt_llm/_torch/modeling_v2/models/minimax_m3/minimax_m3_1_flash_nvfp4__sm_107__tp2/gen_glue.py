# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GEN_NATIVE_GLUE: no Triton kernel on the TP2 generation step.

The item bundles three native paths of the TP4 / TP8 targets:

* ``FSEL``: the shared two-head FSEL top-16 block select (``m31_decode_fsel``).
* ``NATIVE_GLUE``: the drafter's native SwiGLU installer (``ops/native_swiglu``), the C++ drafter SiLU on the generic
  drafter MLP too (``ops/spec/m3_draft_silu``), and the ordered native step-input scatter for warm-up and eager
  flushes (``RuntimeHooks.pack_cpp_scatter``).
* ``SWQ_CPP``: the C++ SwiGLU + MXFP8 producer at every SWQ row (17..32), Triton ``_swq_kernel`` only as fallback.
"""

_LOGGED: list = []


def log_engagement(logger, rank: int, **parts) -> None:
    """One line per process naming each part's state, so served / MB logs prove what ran."""
    if _LOGGED:
        return
    _LOGGED.append(True)
    state = ", ".join(f"{k}={v}" for k, v in parts.items())
    logger.info(f"[M3.1 TP2] GEN_NATIVE_GLUE engaged on rank {rank}: {state}")
