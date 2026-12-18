# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ctx_cute_experts`` (ctx lever, GB300 sm103): the flat MoE chain's expert call of a large prefill round on the
SM100-family CuTe DSL grouped GEMMs.

The flat chain's expert step (``moe.Dep8MoE._d8_experts``, through its ``_d8_cute`` hook) at a round of
``MIN_TOKENS_PER_RANK`` .. ``MAX_TOKENS_PER_RANK`` tokens per rank runs ``ops/moe/cute_experts_sm103`` (moe_sort tile
256 + the gather / SwiGLU / NVFP4 FC1 + the grouped FC2, on the leaf's served tensors: the measured chain
``t256_fc1n256_fc2n256c1``) and hands the finalize the same ``(gemm2_output, -, expanded_idx_to_permuted_idx)``
triple; every other round keeps the TRTLLM-Gen runner (the ctx autotuner's tactic). Bitwise per (token, slot) row, so
``finalize_c14`` and ``finalize_skip`` read the same rows and the same local slots (index -1 on both sides).

* **Threshold (measured).** EP8, TRTLLM-Gen at its best of [256, 0] / [128, 4] /
  its autotuner per size: the chain is slower at 256 / 512 tokens per rank (1.258x / 1.092x; 2,045 / 4,120 local rows)
  and faster from 1,024 (0.960x at 8,236 local rows; 0.970x / 0.956x / 0.931x at 2,048 / 4,096 / 8,192). The host
  cannot see a rank's local rows without a device sync, so the rule uses the agreed dispatched rows: ``ep_size x``
  the round's tokens per rank (the bucket under a prefill graph; every rank engages together). At top-8 a rank's local
  rows are about 8 x the tokens per rank under EP8 and EP4 alike (EP x T x 8 x (256 / EP) / 256), so 1,024 tokens per
  rank is the measured 8,236-row crossover for both.
* **Build at construction.** Both kernels are compiled (``prepare``) and the per-layer device buffers (the FC1 alpha
  pair, FC2's alpha, FC1's unread ``global_sf``) allocated at construction with the torch dispatch modes off: the
  engine constructs the model under ``MetaInitMode`` (``torch.empty`` -> a meta tensor with a null data pointer, which
  the kernels would write through). Each buffer is checked non-meta. A rank that cannot build refuses; the refusal is
  agreed over the TP group.
* **Alphas.** The leaf's final scales exist only after load: each layer's call copies ``[fc31_alpha | fc31_scale_c]``
  and ``fc2_alpha`` into its buffers when their tensors change (host check of data pointer / version; a copy issued
  during a CUDA-graph capture is captured and refilled on the next eager call).
* **Engagement.** One INFO line per layer at its first eager use of each path (``CuTe`` / ``TRTLLM-Gen below the
  threshold``, with rows and tokens per rank), and per rank one counter line at the first call at least
  ``COUNTER_PERIOD_S`` after the last: CuTe and TRTLLM-Gen calls in that window, the fewest tokens per rank of a CuTe
  call and the most of a declined one (host-visible calls: eager calls and captures; a graph replay runs no host code).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

#: The band, in tokens per rank: from the measured crossover to the per-rank ``max_num_tokens``.
MIN_TOKENS_PER_RANK = 1024
MAX_TOKENS_PER_RANK = 8192
#: The band start per EP size, from each geometry's measured crossover: EP8 (32 local experts) 1,024 tokens per rank
#: (measured); EP4 (64 local experts: the same local rows, half the rows per expert) 2,048 (GPU-only
#: timing calibrated on EP8: CuTe / best TRTLLM-Gen 1.064 at 1,024, 0.930 at 2,048, 0.94-0.95 at
#: 4,096-8,192).
MIN_TOKENS_PER_RANK_BY_EP = {8: MIN_TOKENS_PER_RANK, 4: 2048}
#: The crossover measured in local rows (sweep, EP8, 1,024 tokens per rank).
CROSSOVER_LOCAL_ROWS = 8236
#: The counter line's period (seconds).
COUNTER_PERIOD_S = 60.0
#: The GPU the chain was measured on.
SERVED_CAPABILITY = (10, 3)


def tokens_per_rank(rows: int, ep_size: int) -> Optional[int]:
    """A round's tokens per rank from its dispatched rows (an agreed fact), or None when the rows are not ``ep_size x``
    a count."""
    if rows <= 0 or ep_size <= 0 or rows % ep_size:
        return None
    return rows // ep_size


def min_tokens_per_rank(ep_size: int) -> int:
    """The band start at EP ``ep_size`` (``MIN_TOKENS_PER_RANK_BY_EP``; EP8's for a size it does not list, which the
    lever's refusal keeps out of service anyway)."""
    return MIN_TOKENS_PER_RANK_BY_EP.get(int(ep_size), MIN_TOKENS_PER_RANK)


def engaged(rows: int, ep_size: int) -> bool:
    """Whether a round of ``rows`` dispatched rows runs the CuTe chain."""
    t = tokens_per_rank(rows, ep_size)
    return t is not None and min_tokens_per_rank(ep_size) <= t <= MAX_TOKENS_PER_RANK


class Counter:
    """Per-rank call counter: one INFO line at the first call at least ``period`` seconds after the window opened."""

    def __init__(
        self,
        emit: Callable[[str], None],
        clock: Callable[[], float] = time.monotonic,
        period: float = COUNTER_PERIOD_S,
        threshold: int = MIN_TOKENS_PER_RANK,
    ):
        self.emit, self.clock, self.period = emit, clock, float(period)
        self.threshold = int(threshold)
        self._reset(self.clock())

    def _reset(self, now: float) -> None:
        self.t0 = now
        self.cute = self.trtllm = 0
        self.cute_min_tpr: Optional[int] = None
        self.trtllm_max_tpr: Optional[int] = None

    def add(self, cute: bool, tpr: Optional[int]) -> None:
        if cute:
            self.cute += 1
            if tpr is not None:
                self.cute_min_tpr = (
                    tpr if self.cute_min_tpr is None else min(self.cute_min_tpr, tpr)
                )
        else:
            self.trtllm += 1
            if tpr is not None:
                self.trtllm_max_tpr = (
                    tpr if self.trtllm_max_tpr is None else max(self.trtllm_max_tpr, tpr)
                )
        now = self.clock()
        if now - self.t0 >= self.period:
            from ...dispatch import TAG

            self.emit(
                f"{TAG} dep8 ctx lever ctx_cute_experts last {now - self.t0:.1f} s: CuTe calls "
                f"{self.cute} (fewest tokens "
                f"per rank {self.cute_min_tpr}), TRTLLM-Gen calls {self.trtllm} (most tokens per rank "
                f"{self.trtllm_max_tpr}); threshold {self.threshold} tokens per rank (host-visible calls: eager and "
                "captures)"
            )
            self._reset(now)


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _meta_free(*tensors: torch.Tensor) -> None:
    for t in tensors:
        if t.is_meta or t.data_ptr() == 0:
            from ...dispatch import TAG

            raise RuntimeError(
                f"{TAG} dep8 ctx lever ctx_cute_experts: a device buffer was allocated as a meta tensor"
            )


class CtxCuteCall:
    """One flat-chain layer's ``_d8_cute`` (the hook ``Dep8MoE._d8_experts`` asks): ``forms(rows)`` is the entry when
    the round engages the CuTe chain, else None (the TRTLLM-Gen call follows); a call returns ``[gemm2_output, None,
    index]``. The leaf's tensors are read per call (views); the alphas are copied into this layer's buffers when they
    change."""

    def __init__(
        self,
        backend: Any,
        ep_size: int,
        op: Any,
        layer: int,
        counter: Counter,
        device: torch.device,
        emit: Callable[[str], None],
    ):
        from torch.utils._python_dispatch import _disable_current_modes

        from ...ops.moe.cute_experts_sm103 import ENTRY

        #: The chain's name, what ``forms`` returns for an engaged round.
        self.entry = ENTRY
        self.backend = backend
        self.ep_size = int(ep_size)
        self.op = op
        self.layer = int(layer)
        self.counter = counter
        self.emit = emit
        self.offset = int(backend.slot_start)
        self.local_experts = int(backend.expert_size_per_partition)
        e = self.local_experts
        with _disable_current_modes():  # MetaInitMode at construction: real CUDA buffers
            self.fc1_alpha = torch.zeros(2 * e, dtype=torch.float32, device=device)
            self.fc2_alpha = torch.zeros(e, dtype=torch.float32, device=device)
            self.sf_operand = torch.ones(1, dtype=torch.float32, device=device)
        _meta_free(self.fc1_alpha, self.fc2_alpha, self.sf_operand)
        self._key = None
        #: The paths this layer logged its first eager use of ("cute", "trtllm").
        self.logged: set = set()
        #: Eager CuTe calls (tests and the smoke).
        self.calls = 0

    def forms(self, rows: int) -> Optional[str]:
        if engaged(int(rows), self.ep_size):
            return self.entry
        self._note("trtllm", int(rows), tokens_per_rank(int(rows), self.ep_size), _capturing())
        return None

    def _alphas(self, capturing: bool) -> None:
        be = self.backend
        tensors = (be.fc31_alpha, be.fc31_scale_c, be.fc2_alpha)
        key = tuple((t.data_ptr(), None if t.is_inference() else t._version) for t in tensors)
        if key == self._key:
            return
        e = self.local_experts
        torch.cat(
            (be.fc31_alpha.reshape(e).float(), be.fc31_scale_c.reshape(e).float()),
            out=self.fc1_alpha,
        )
        self.fc2_alpha.copy_(be.fc2_alpha.reshape(e).float())
        if not capturing:  # a captured copy runs at replay only: refill on the next eager call
            self._key = key

    def __call__(self, x_fp4, x_sf, ids, scales, forms) -> List[Optional[torch.Tensor]]:
        be = self.backend
        capturing = _capturing()
        self._alphas(capturing)
        gemm2_output, index = self.op(
            x_fp4,
            x_sf,
            ids,
            scales,
            be.w3_w1_weight,
            be.w3_w1_weight_scale,
            be.w2_weight,
            be.w2_weight_scale,
            self.fc1_alpha,
            self.fc2_alpha,
            self.offset,
            self.sf_operand,
        )
        rows = int(x_fp4.shape[0])
        if not capturing:
            self.calls += 1
        self._note("cute", rows, tokens_per_rank(rows, self.ep_size), capturing)
        return [gemm2_output, None, index]

    def _note(self, path: str, rows: int, tpr: Optional[int], capturing: bool = False) -> None:
        """The counter, and this layer's first-use line of ``path`` (host ints only; no device read, no sync)."""
        self.counter.add(path == "cute", tpr)
        if path in self.logged or capturing:
            return
        self.logged.add(path)
        from ...dispatch import TAG

        what = (
            f"CuTe chain {self.entry}"
            if path == "cute"
            else f"TRTLLM-Gen (below the threshold {min_tokens_per_rank(self.ep_size)} tokens per rank)"
        )
        self.emit(
            f"{TAG} dep8 ctx lever ctx_cute_experts: layer {self.layer} first use: {what}, "
            f"{rows} dispatched rows "
            f"({tpr} tokens per rank)"
        )


def refusal(moe: Any, ep_size: int) -> Optional[str]:
    """Why this flat-chain layer cannot take the CuTe call, or None (construction facts only: shapes, not values)."""
    from ...ops.moe.cute_experts_sm103 import (
        HIDDEN,
        INTERMEDIATE,
        LOCAL_EXPERT_COUNTS,
        NUM_EXPERTS,
        TOP_K,
    )

    be = getattr(getattr(moe, "experts", None), "backend", None)
    if be is None:
        return "no expert leaf"
    reasons = []
    if (getattr(moe, "expert_hidden_size", None), getattr(moe, "top_k", None)) != (HIDDEN, TOP_K):
        reasons.append(
            f"expert hidden {getattr(moe, 'expert_hidden_size', None)} / top-{getattr(moe, 'top_k', None)}"
        )
    e = int(getattr(be, "expert_size_per_partition", 0) or 0)
    if (
        int(getattr(be, "num_slots", 0) or 0) != NUM_EXPERTS
        or e not in LOCAL_EXPERT_COUNTS
        or e * ep_size != NUM_EXPERTS
    ):
        reasons.append(
            f"{getattr(be, 'num_slots', None)} slots / {e} local experts at EP {ep_size} (served: "
            f"{LOCAL_EXPERT_COUNTS} local = EP8 / EP4)"
        )
    w1, w2 = getattr(be, "w3_w1_weight", None), getattr(be, "w2_weight", None)
    if w1 is None or tuple(w1.shape) != (e, 2 * INTERMEDIATE, HIDDEN // 2):
        reasons.append(f"FC1 weight {None if w1 is None else tuple(w1.shape)}")
    if w2 is None or tuple(w2.shape) != (e, HIDDEN, INTERMEDIATE // 2):
        reasons.append(f"FC2 weight {None if w2 is None else tuple(w2.shape)}")
    for name in (
        "fc31_alpha",
        "fc31_scale_c",
        "fc2_alpha",
        "w3_w1_weight_scale",
        "w2_weight_scale",
    ):
        if getattr(be, name, None) is None:
            reasons.append(f"no {name}")
    if e and int(getattr(be, "slot_start", -1)) % e:
        reasons.append(f"window at {getattr(be, 'slot_start', None)}")
    if getattr(moe, "_d8_cute", None) is not None:
        reasons.append(
            "the layer already has a CuTe expert call (the sm107 cute_experts fast path)"
        )
    return "; ".join(reasons) or None


def install(
    moes: List[Tuple[int, Any]],
    mapping: Any,
    ep_size: int,
    emit: Callable[[str], None],
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Give every flat-chain layer its ``CtxCuteCall`` (``Dep8MoE._d8_cute``), both kernels compiled on this rank first,
    every device buffer real (not meta); collective (agreed over the TP group). ``device``: the current CUDA device
    (None) -- the CPU tests pass the CPU.

    Raises:
        ValueError: on every rank alike when some rank is not sm103, has no flat-chain layer, refuses a layer, or cannot
            build the kernels.
    """
    from torch.utils._python_dispatch import _disable_current_modes

    from ... import dispatch as _dispatch
    from ...ops.moe.cute_experts_sm103 import cute_experts_sm103 as op

    def build() -> Dict[str, Any]:
        capability = tuple(torch.cuda.get_device_capability())
        if capability != SERVED_CAPABILITY:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever ctx_cute_experts is measured on sm103 only, not "
                f"sm{capability[0]}{capability[1]}"
            )
        if not moes:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever ctx_cute_experts: no layer runs the flat MoE chain"
            )
        refused = [
            f"layer {i}: {r}" for i, m in moes for r in [refusal(m, ep_size)] if r is not None
        ]
        if refused:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever ctx_cute_experts cannot serve "
                + " | ".join(refused[:4])
            )
        be0 = moes[0][1].experts.backend
        dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        local_experts = int(be0.expert_size_per_partition)
        try:
            with (
                _disable_current_modes()
            ):  # MetaInitMode at construction: the compile's operands are real
                op.prepare(dev, local_experts, int(be0.slot_start))
                torch.cuda.synchronize()
                torch.cuda.empty_cache()  # the compile call's transient buffers, before the KV cache is sized
        except Exception as error:  # noqa: BLE001 - a build failure must reach the agreement
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever ctx_cute_experts could not build its kernels: "
                f"{error!r}"
            ) from error
        counter = Counter(emit, threshold=min_tokens_per_rank(ep_size))
        calls = [
            (moe, CtxCuteCall(moe.experts.backend, ep_size, op, index, counter, dev, emit))
            for index, moe in moes
        ]
        return {"calls": calls, "local_experts": local_experts}

    built = _dispatch.agreed_install(mapping, build)
    for moe, call in built["calls"]:
        moe._d8_cute = call
    return built
