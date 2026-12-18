# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The BF16-expert layers' finalize fallback: ``moe.WorkspaceFinalize`` hands a round it cannot finalize in the
workspace (``workspace_round`` 0, or operands the op does not take) to the module's own finalize -- the built-in
``post_expert_norm_combine`` and its two Triton kernels (``modeling_musespark_open``:
``_post_expert_norm_combine_kernel``, and ``_post_expert_norm_combine_sparse_kernel`` under
``MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE`` from 160 tokens). A run that never takes the fallback never compiles
them, so the first fallback while serving would compile one.

* The fallback's record (always on): ``FALLBACK.note`` counts every fallback -- eager and inside a CUDA graph capture
  apart (a graph replay runs what its capture decided and calls nothing here) -- with its reason; the first one logs a
  warning (once per process), and the stats line
  ``<TAG> dep8 finalize_in_workspace fallback: <n> calls since start (<e> eager, <c> in captures); by reason {...}``
  goes out at each of the first ``LINE_FIRST`` fallbacks, then at most every ``LINE_EVERY_S`` seconds (cumulative
  counts: the readout takes the last line before the server's ready line and the last line of the log). Install
  logs ``... fallback counter armed on layers [...]`` (a log without it ran other code). No fallback, no line.
* The start-up warm-up (``WARMUP_ENV``, default off): the first eager ``WorkspaceFinalize`` call of a process on a
  device (the executor's warm-up forward; never under a CUDA graph capture or torch.compile) launches the built-in
  finalize's kernels once per Triton specialization a fallback can ask for, on scratch tensors of the call's own dtypes,
  row stride and pointer alignment, outputs discarded: gemm2 rows ``WARM_ROWS`` (Triton specializes an integer argument
  by == 1 and by divisibility by 16; ``gemm2_num_rows`` is the one that varies), the tile kernel at 8 warps (and 4
  under ``MUSESPARK_OPEN_LARGE_FINALIZE_4WARPS``), the sparse kernel when ``MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE`` is
  on. A cached specialization still loads its module at its first use in a process; this loads it at start-up too.

Nothing here touches ``modeling_musespark_open.py`` (a kernel's def line is part of its Triton cache key).
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Callable, Dict, Optional, Set

#: ``1`` (default off): the start-up warm-up of the built-in finalize's kernels.
WARMUP_ENV = "TLLM_MUSESPARK_FINALIZE_WARMUP"
#: gemm2 row counts of the warm-up's launches: Triton's integer classes (1, a multiple of 16, neither).
WARM_ROWS = (1, 32, 33)
#: The stats line: at each of the first LINE_FIRST fallbacks, then at most every LINE_EVERY_S seconds.
LINE_FIRST = 10
LINE_EVERY_S = 60.0
#: Triton's pointer specialization: 16-byte alignment.
ALIGN = 16


def warmup_enabled(environ=os.environ) -> bool:
    raw = (environ.get(WARMUP_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{WARMUP_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


class FallbackRecord:
    """Every fallback of this process (both BF16-expert layers): counts, reasons, the warning and the stats line."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self.total = self.eager = self.captured = 0
        self.reasons: Dict[str, int] = {}
        self._lines = 0
        self._line_at: Optional[float] = None

    def note(
        self, reason: str, rows: int, layer: Any, capturing: bool, log: Any = None, tag: str = ""
    ) -> Optional[str]:
        """One fallback; returns the stats line it logged (None: none this time)."""
        with self._lock:
            self.total += 1
            if capturing:
                self.captured += 1
            else:
                self.eager += 1
            self.reasons[reason] = self.reasons.get(reason, 0) + 1
            first = self.total == 1
            now = self._clock()
            due = (
                self._lines < LINE_FIRST
                or self._line_at is None
                or now - self._line_at >= LINE_EVERY_S
            )
            line = None
            if due:
                self._lines += 1
                self._line_at = now
                line = (
                    f"{tag} dep8 finalize_in_workspace fallback: {self.total} calls since "
                    f"start ({self.eager} eager, "
                    f"{self.captured} in captures); by reason {json.dumps(self.reasons, sort_keys=True)}"
                )
        if log is not None:
            if first:
                log.warning_once(
                    f"{tag} dep8 finalize_in_workspace: layer {layer}'s finalize fell back to the module's finalize "
                    f"(the built-in post_expert_norm_combine kernels): {reason}, {rows} rows, "
                    f"{'inside a CUDA graph capture' if capturing else 'eager'}",
                    key="musespark_open.dep8.finalize_in_workspace.fallback",
                )
            if line is not None:
                log.info(line)
        return line


#: The process's record (layers 0 and 61 alike).
FALLBACK = FallbackRecord()
#: Devices whose built-in finalize kernels this process warmed.
_WARMED: Set[Any] = set()


def warm_pending(gemm2_output: Any, capturing: bool, compiling: bool) -> bool:
    """Whether a WorkspaceFinalize call under WARMUP_ENV warms now: on CUDA, eager, not done on this device."""
    return (
        bool(getattr(gemm2_output, "is_cuda", False))
        and not capturing
        and not compiling
        and gemm2_output.device.index not in _WARMED
    )


def _scratch_like(torch: Any, src: Any, shape, fill: float):
    """A tensor of ``shape`` with ``src``'s dtype and device whose data pointer has ``src``'s alignment mod ALIGN."""
    elt = src.element_size()
    numel = 1
    for n in shape:
        numel *= int(n)
    pad = ALIGN // elt
    flat = torch.full((numel + pad,), fill, dtype=src.dtype, device=src.device)
    want = src.data_ptr() % ALIGN
    offset = next(k for k in range(pad) if (flat.data_ptr() + k * elt) % ALIGN == want)
    return flat[offset : offset + numel].view(*shape)


def warm_builtin_finalize(
    moe: Any,
    gemm2_output: Any,
    index: Any,
    weights: Any,
    *,
    builtin: Any = None,
    torch: Any = None,
    log: Any = None,
    tag: str = "",
) -> int:
    """WARMUP_ENV: launch the built-in finalize's kernels once per specialization a fallback can ask for (module
    note); returns the launches. Marks the device warmed first (a failure is not retried)."""
    if torch is None:
        import torch
    if builtin is None:
        from tensorrt_llm._torch.models import modeling_musespark_open as builtin
    _WARMED.add(gemm2_output.device.index)
    started = time.monotonic()
    top_k, hidden = int(moe.top_k), int(moe.expert_hidden_size)
    stride, width = int(gemm2_output.stride(0)), int(gemm2_output.shape[-1])
    warps = [8] + (
        [4]
        if getattr(moe, "_large_finalize_4warps", False) and hidden == 4096 and top_k == 8
        else []
    )
    sparse = bool(getattr(moe, "_large_finalize_sparse", False))
    launches = 0
    for rows in WARM_ROWS:
        gemm2 = _scratch_like(torch, gemm2_output, (rows, stride), 0.0)[:, :width]
        idx = _scratch_like(torch, index, (rows * top_k,), -1)
        w = _scratch_like(torch, weights, (rows, top_k), 0.0)
        args = (gemm2, idx, w, moe.post_expert_norm_weight, moe.post_expert_norm_eps)
        for num_warps in warps:
            builtin._fused_post_expert_norm_combine(
                *args, num_tokens=rows, top_k=top_k, hidden_size=hidden, num_warps=num_warps
            )
            launches += 1
        if sparse:
            builtin._sparse_post_expert_norm_combine(
                *args, num_tokens=rows, top_k=top_k, hidden_size=hidden
            )
            launches += 1
    if log is not None:
        log.info(
            f"{tag} dep8 finalize warm-up: {launches} launches of the built-in finalize's kernels (gemm2 rows "
            f"{list(WARM_ROWS)}, warps {warps}{', sparse' if sparse else ''}) in "
            f"{time.monotonic() - started:.2f} s "
            f"on cuda:{gemm2_output.device.index}"
        )
    return launches
