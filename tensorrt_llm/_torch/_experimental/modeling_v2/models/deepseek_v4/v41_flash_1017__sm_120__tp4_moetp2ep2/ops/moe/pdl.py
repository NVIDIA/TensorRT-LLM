# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PDL edges of the captured decode routed-MoE chain.

Adapted from cz-inference-engine 04989526 recipes/deepseek_v41/kernels/moe_pdl.py and kernels/pdl.py. The
engine's switches are fixed at their shipped values: CZIE_PDL=1, CZIE_PDL_TRIGGER=1, CZIE_PDL_MOE=1,
CZIE_PDL_OFF empty; the only remaining input is the caller's ``enable_pdl`` (TensorRT-LLM's own PDL switch,
read by the caller, never here).

Per decode MoE layer:

    [pred] -> _gate_gemm -> _gate_splitk | _gate_route -> route_decode_q -> _persist -> _pair_reduce -> [AR]

  E_GATE    pred -> _gate_gemm        off (TABLE): the predecessor would need an early trigger; _gate_gemm
                                      therefore launches WITHOUT the programmatic attribute, which orders it
                                      (and everything after it) behind every earlier kernel of the stream.
  E_EPI     _gate_gemm -> _gate_splitk (or _gate_route when the gate folds the routing)
  E_ROUTE   _gate_splitk -> route_decode_q
  E_PERSIST route_decode_q (or _gate_route) -> _persist
  E_REDUCE  _persist -> _pair_reduce
The edge out of _pair_reduce (the MoE all-reduce / the shared-partial add) has no attribute.

Only captured launches (torch.cuda.is_current_stream_capturing()) at T in a TABLE bucket take an edge; eager
launches are the engine's non-PDL launches byte for byte. Every successor waits (griddepcontrol.wait) as the
FIRST statement of every program, before any activation read, counter access or store (rules R1, R2); a
predecessor's trigger only lets the dependent launch sooner, the wait still returns only after the whole
predecessor grid completed. The persistent kernel's control words are reset by the previous layer's persist
launch; that is ordered because every kernel between them either has no programmatic attribute or waits
unconditionally in every CTA (TensorRT-LLM kernels launched with PDL between two MoE layers must keep that
property: no CTA may exit without griddepcontrol.wait).
"""

from __future__ import annotations

import torch

E_GATE = 1
E_EPI = 2
E_ROUTE = 4
E_PERSIST = 8
E_REDUCE = 16
E_ALL = E_EPI | E_ROUTE | E_PERSIST | E_REDUCE

# (T lo, T hi, edge mask) per captured decode bucket (engine moe_pdl.TABLE; stage-0 job 2826: every edge
# -0.14..-0.64% per layer at b = 8..128, bitwise main's outputs). T outside every row: no edge.
TABLE = ((8, 8, E_ALL), (9, 16, E_ALL), (17, 32, E_ALL), (33, 128, E_ALL))


def is_capturing(capturing=None) -> bool:
    """The call's capture state: ``capturing`` when given (warm-up compiles the captured variants eagerly; tests),
    else torch.cuda.is_current_stream_capturing()."""
    return torch.cuda.is_current_stream_capturing() if capturing is None else bool(capturing)


def edges(t: int, enable_pdl: bool, capturing=None) -> int:
    """Edge mask for a launch at T rows (host-side, no sync)."""
    if not enable_pdl or not is_capturing(capturing):
        return 0
    for lo, hi, m in TABLE:
        if lo <= t <= hi:
            return m
    return 0


def wait_kw(m: int, bit: int) -> dict:
    """Successor side of edge ``bit``: the programmatic attribute and the entry wait."""
    return {"USE_PDL": True, "launch_pdl": True} if m & bit else {}


def trig(m: int, bit: int) -> bool:
    """Predecessor side of edge ``bit``: its early-trigger constexpr."""
    return bool(m & bit)
