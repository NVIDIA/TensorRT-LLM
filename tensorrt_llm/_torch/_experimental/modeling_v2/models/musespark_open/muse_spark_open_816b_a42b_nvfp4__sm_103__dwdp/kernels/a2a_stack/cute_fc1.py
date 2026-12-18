# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen lever ``cute_fc1``: the a2a_stack round's FC1 on the CuTe DSL gather grouped GEMM, FC2 on TRTLLM-Gen.

Each NVFP4 layer's ``StackProtocol`` gets a ``CuteFc1Call`` (``StackProtocol.cute_fc1``). A round whose expert tactic
has tile 128 (the DEP16 verify step's [128, 5]; the dispatch then writes tile-128 CTA tables) and at least
``MIN_ROWS_ENV`` dispatched rows runs ``ops/moe/cute_fc1_prerouted.fc1`` into the stack's ``gemm1_output`` buffers and
``prerouted_experts.prerouted_gemm2`` (TRTLLM-Gen's FC2 of the same config) on them; every other round runs the
served ``prerouted_experts``. The choice is per call from agreed host facts (the round's rows -> tactic), so it is
baked into each CUDA graph; there is no per-rank or per-layer table: on one B300 the CuTe FC1 is no slower than
TRTLLM-Gen's on a cold rank and faster on a hot one (``ops/moe/cute_fc1_prerouted``), so every rank takes it.

Diagnostics: ``CHECK_ENV`` = N runs, for the first N eager CuTe rounds of the process, the served
``prerouted_experts`` on the same rows into scratch buffers and compares every routed (row, slot)'s FC2 row bitwise
(same metadata, same permuted positions); a mismatch raises. One INFO line per layer at its first eager CuTe round.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import torch

#: Diagnostic: bitwise-check the first N eager CuTe rounds of the process against the served experts (0: off).
CHECK_ENV = "MUSESPARK_OPEN_DEP8_CUTE_FC1_CHECK"
#: Rounds with fewer dispatched rows keep the served experts (default 0: every tile-128 round takes CuTe).
MIN_ROWS_ENV = "MUSESPARK_OPEN_DEP8_CUTE_FC1_MIN_ROWS"
#: The GPU the FC1 was measured on.
SERVED_CAPABILITY = (10, 3)


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _int_env(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


class _Shared:
    """Per-process state of the lever: check budget, scratch buffers, the INFO emitter."""

    def __init__(self, emit) -> None:
        self.check_left = _int_env(CHECK_ENV, 0)
        self.checked = 0
        self.scratch: Optional[Dict[str, torch.Tensor]] = None
        self.emit = emit


class CuteFc1Call:
    """One NVFP4 layer's CuTe FC1 (the leaf's tensors read per call, the alpha pair copied when it changes)."""

    def __init__(
        self, backend: Any, layer: int, shared: _Shared, device: torch.device, min_rows: int
    ) -> None:
        from ...ops.moe.cute_fc1_prerouted import TILE

        self.TILE = TILE
        self.backend = backend
        self.layer = int(layer)
        self.shared = shared
        self.min_rows = int(min_rows)
        e = int(backend.expert_size_per_partition)
        self.local_experts = e
        self.fc1_alpha = torch.zeros(2 * e, dtype=torch.float32, device=device)
        self.sf_operand = torch.ones(1, dtype=torch.float32, device=device)
        self._key = None
        self.logged = False
        #: Eager CuTe rounds of this layer (tests).
        self.calls = 0

    def takes(self, tile: int, rows: int) -> bool:
        """Whether a round of ``rows`` dispatched rows at the tactic's ``tile`` runs the CuTe FC1."""
        return int(tile) == self.TILE and int(rows) >= self.min_rows

    def _alphas(self, capturing: bool) -> None:
        be = self.backend
        tensors = (be.fc31_alpha, be.fc31_scale_c)
        key = tuple((t.data_ptr(), None if t.is_inference() else t._version) for t in tensors)
        if key == self._key:
            return
        e = self.local_experts
        torch.cat(
            (be.fc31_alpha.reshape(e).float(), be.fc31_scale_c.reshape(e).float()),
            out=self.fc1_alpha,
        )
        if not capturing:  # a captured copy runs at replay only: refill on the next eager call
            self._key = key

    def experts(
        self, x_fp4, x_sf, ids, scales, metadata, arguments, tile, config, meta, sizes
    ) -> torch.Tensor:
        """FC1 (CuTe) + FC2 (TRTLLM-Gen) of the round; returns ``gemm2_output`` as ``prerouted_experts`` does."""
        from ...ops.moe import cute_fc1_prerouted as op
        from ...ops.moe.prerouted_experts import prerouted_gemm2

        capturing = _capturing()
        self._alphas(capturing)
        be = self.backend
        op.check_buffers(meta, sizes[0])
        op.fc1(
            x_fp4,
            x_sf,
            metadata,
            be.w3_w1_weight,
            be.w3_w1_weight_scale,
            self.fc1_alpha,
            self.sf_operand,
            meta["gemm1_output"],
            meta["gemm1_output_scale"],
            sizes[0],
        )
        total = max(sizes[1], sizes[2])
        gemm2 = prerouted_gemm2(
            x_fp4,
            x_sf.reshape(-1),
            ids,
            scales,
            metadata,
            arguments,
            tile,
            config,
            meta,
            total,
            sizes[2],
        )
        if not capturing:
            self.calls += 1
            if not self.logged:
                self.logged = True
                from ...dispatch import TAG

                self.shared.emit(
                    f"{TAG} dep8 gen lever cute_fc1: layer {self.layer} first eager CuTe FC1 round: "
                    f"{int(x_fp4.shape[0])} dispatched rows, tactic [{tile}, {config}], "
                    f"m {op.permuted_rows(sizes[0])}"
                )
            if self.shared.check_left > 0:
                self.shared.check_left -= 1
                self._check(
                    gemm2,
                    x_fp4,
                    x_sf,
                    ids,
                    scales,
                    metadata,
                    arguments,
                    tile,
                    config,
                    meta,
                    sizes,
                    total,
                )
        return gemm2

    def _check(
        self, gemm2, x_fp4, x_sf, ids, scales, metadata, arguments, tile, config, meta, sizes, total
    ) -> None:
        """The served experts on the same rows into scratch buffers; every routed (row, slot)'s FC2 row bitwise."""
        from ...ops.moe.prerouted_experts import prerouted_experts

        sh = self.shared
        if sh.scratch is None or any(sh.scratch[k].numel() < meta[k].numel() for k in sh.scratch):
            sh.scratch = {
                k: torch.empty_like(meta[k])
                for k in (
                    "gemm1_output",
                    "gemm1_output_scale",
                    "gemm2_output",
                    "bmm1_workspace",
                    "bmm2_workspace",
                )
            }
        ref = prerouted_experts(
            x_fp4,
            x_sf.reshape(-1),
            ids,
            scales,
            metadata,
            arguments,
            tile,
            config,
            sh.scratch,
            total,
            sizes[2],
        )
        rows = int(x_fp4.shape[0])
        idx = metadata[0][: rows * 8].long()
        idx = idx[idx >= 0]
        same = bool(torch.equal(gemm2[idx], ref[idx]))
        sh.checked += 1
        from ...dispatch import TAG

        msg = (
            f"{TAG} dep8 gen lever cute_fc1 check {sh.checked}: layer {self.layer}, {rows} dispatched rows, "
            f"{int(idx.numel())} routed (row, slot) FC2 rows: {'bitwise the served experts' if same else 'DIFFER'}"
        )
        sh.emit(msg)
        if not same:
            diff = (gemm2[idx].view(torch.int16) != ref[idx].view(torch.int16)).any(dim=1)
            raise RuntimeError(f"{msg}: {int(diff.sum())} rows differ")
        if sh.check_left == 0:
            sh.scratch = None


def refusal(moe: Any, ep_size: int) -> Optional[str]:
    """Why this NVFP4 layer cannot take the CuTe FC1, or None (construction facts only)."""
    from ...ops.moe.cute_fc1_prerouted import HIDDEN, INTERMEDIATE, NUM_EXPERTS

    be = getattr(getattr(moe, "experts", None), "backend", None)
    if be is None:
        return "no expert leaf"
    reasons = []
    if (getattr(moe, "expert_hidden_size", None), getattr(moe, "top_k", None)) != (HIDDEN, 8):
        reasons.append(
            f"expert hidden {getattr(moe, 'expert_hidden_size', None)} / top-{getattr(moe, 'top_k', None)}"
        )
    e = int(getattr(be, "expert_size_per_partition", 0) or 0)
    if int(getattr(be, "num_slots", 0) or 0) != NUM_EXPERTS or not e or e * ep_size != NUM_EXPERTS:
        reasons.append(
            f"{getattr(be, 'num_slots', None)} slots / {e} local experts at EP {ep_size}"
        )
    w1 = getattr(be, "w3_w1_weight", None)
    if w1 is None or tuple(w1.shape) != (e, 2 * INTERMEDIATE, HIDDEN // 2):
        reasons.append(f"FC1 weight {None if w1 is None else tuple(w1.shape)}")
    for name in ("fc31_alpha", "fc31_scale_c", "w3_w1_weight_scale"):
        if getattr(be, name, None) is None:
            reasons.append(f"no {name}")
    if getattr(be, "bias", False):
        reasons.append("the experts carry biases")
    if getattr(be, "is_situ_activation", False):
        reasons.append("SiTu activation (the runner is built for the plain SwiGLU epilogue)")
    return "; ".join(reasons) or None


def install(layers: List[Any], ep: int, emit, device: Optional[torch.device] = None) -> List[str]:
    """Give each ``(index, moe, comm, protocol)`` of ``layers`` its ``CuteFc1Call`` and grow the shared stack buffers
    for the band's tile-128 rounds; compile the kernel (outside any capture). Returns the grown-buffer notes.

    Raises:
        ValueError: a layer refuses, the device is not sm103, or the band has no tile-128 round.
    """
    from ...ops.moe import cute_fc1_prerouted as op
    from ...ops.moe._prerouted import library as moe_library
    from .. import a2a_stack as _stack
    from ..flat_moe import expert_arguments

    capability = tuple(torch.cuda.get_device_capability())
    if capability != SERVED_CAPABILITY:
        raise ValueError(
            f"gen lever cute_fc1 is measured on sm103 only, not sm{capability[0]}{capability[1]}"
        )
    if not layers:
        raise ValueError(
            "gen lever cute_fc1 needs the a2a_stack protocol (sm103_expert_stack, installed before it)"
        )
    refused = [
        f"layer {i}: {r}" for i, m, _, _ in layers for r in [refusal(m, ep)] if r is not None
    ]
    if refused:
        raise ValueError("gen lever cute_fc1 cannot serve: " + " | ".join(refused[:4]))
    moe_lib = moe_library.library()
    _, moe0, _, _ = layers[0]
    arguments = expert_arguments(moe0.experts.backend)
    _need, configs, _outside = _stack.band_tactics(moe0, ep, moe_lib)
    pads = [
        moe_lib.sizes(
            t,
            int(arguments["act_type"]),
            rows,
            8,
            4096,
            int(arguments["intermediate_size"]),
            int(arguments["num_experts"]),
            int(arguments["local_expert_offset"]),
            int(arguments["local_num_experts"]),
            c,
        )[0]
        for rows, (t, c) in configs.items()
        if t == op.TILE
    ]
    if not pads:
        raise ValueError("gen lever cute_fc1: no round of the a2a_stack band has tile 128")
    for rows, (t, c) in configs.items():
        if t == op.TILE:
            moe_lib.gemm2_config(
                t, int(arguments["act_type"]), c
            )  # raises when the glue cannot name the FC2 config
    states = {id(p.state): p.state for _, _, _, p in layers}
    grown = []
    for state in states.values():
        grown += op.grow(state.buffers, max(pads))
    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    op.prepare(dev, int(moe0.experts.backend.expert_size_per_partition))
    shared = _Shared(emit)
    min_rows = _int_env(MIN_ROWS_ENV, 0)
    for index, moe, _, proto in layers:
        proto.cute_fc1 = CuteFc1Call(moe.experts.backend, index, shared, dev, min_rows)
    return grown
