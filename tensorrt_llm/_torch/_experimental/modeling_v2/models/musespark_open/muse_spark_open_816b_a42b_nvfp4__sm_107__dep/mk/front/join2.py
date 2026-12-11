# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host side of ``join2.cuh``: the decode gated residual join + next Gemma prenorm as a latency kernel.

``Join2(has_gain, norm_fp32, feed)`` is one compiled variant of ``dep_mk_join2`` (one CTA of 512
threads per row of 8192). ``__call__`` returns ``(updated FP32 residual, BF16 next input)`` exactly
as ``_gated_residual_after_rmsnorm_kernel`` with ``FUSE_NEXT_NORM`` (out of place), and with
``feed`` also writes the next input widened to FP32 (``router_feed.gated_residual_feed_kernel``).

``prove(join, ...)`` runs the variant and the built-in Triton kernel on the same inputs and returns
the row counts whose outputs differ (empty = bitwise). Compile and prove before any CUDA-graph
capture; ``__call__`` allocates its outputs with ``torch.empty`` only (capture-safe).
"""

from __future__ import annotations

import ctypes
import functools
import os
from typing import Iterable, List, Optional, Tuple

import torch

from .gemm_core import compile_cubin, launch_raw, load_function

_HERE = os.path.dirname(os.path.abspath(__file__))

HIDDEN = 8192
THREADS = 512


@functools.lru_cache(maxsize=None)
def source() -> str:
    parts = []
    for name in ("join_row.cuh", "join2.cuh"):
        with open(os.path.join(_HERE, name)) as f:
            parts.append(f.read())
    return "\n".join(parts)


@functools.lru_cache(maxsize=None)
def _compiled(defines: Tuple[str, ...], device_index: int):
    cubin = compile_cubin(source(), defines, name=b"dep_mk_join2.cu")
    return load_function(cubin, "dep_mk_join2", 0, device_index)


class Join2:
    """One variant of ``dep_mk_join2``. ``lean`` / ``prewait`` / ``trigger``: see ``join2.cuh``."""

    def __init__(
        self,
        has_gain: bool,
        norm_fp32: bool,
        feed: bool = False,
        lean: bool = True,
        prewait: bool = True,
        trigger: bool = True,
        pdl: bool = True,
        device_index: Optional[int] = None,
    ) -> None:
        self.has_gain, self.norm_fp32, self.feed, self.pdl = has_gain, norm_fp32, feed, pdl
        self.defines = (
            f"DEP_MK_JOIN_HAS_GAIN={int(has_gain)}",
            f"DEP_MK_JOIN_NORM_FP32={int(norm_fp32)}",
            f"DEP_MK_J2_FEED={int(feed)}",
            f"DEP_MK_J2_LEAN={int(lean)}",
            f"DEP_MK_J2_PREWAIT={int(prewait)}",
            f"DEP_MK_J2_TRIGGER={int(trigger)}",
        )
        dev = torch.cuda.current_device() if device_index is None else device_index
        self._module, self._fn, self.attrs = _compiled(self.defines, dev)
        self.name = "j2_" + "_".join(d.split("=")[1] for d in self.defines)

    def __call__(
        self,
        residual: torch.Tensor,
        branch: torch.Tensor,
        gain: Optional[torch.Tensor],
        alpha: torch.Tensor,
        beta: torch.Tensor,
        eps: float,
        next_weight: torch.Tensor,
        next_eps: float,
        feed: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        next_out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rows = residual.shape[0]
        if out is None:
            out = torch.empty_like(residual)
        if next_out is None:
            next_out = torch.empty_like(branch)
        if self.feed and feed is None:
            raise ValueError("dep_mk_join2: the feed variant needs its feed tensor")
        if rows == 0:
            return out, next_out
        g = gain if gain is not None else next_weight
        params = (
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(residual.data_ptr()),
            ctypes.c_void_p(branch.data_ptr()),
            ctypes.c_void_p(g.data_ptr()),
            ctypes.c_void_p(alpha.data_ptr()),
            ctypes.c_void_p(beta.data_ptr()),
            ctypes.c_float(eps),
            ctypes.c_void_p(next_out.data_ptr()),
            ctypes.c_void_p(next_weight.data_ptr()),
            ctypes.c_float(next_eps),
            ctypes.c_void_p(feed.data_ptr() if feed is not None else 0),
        )
        launch_raw(self._fn, rows, THREADS, 0, 1, self.pdl, params, torch.cuda.current_stream())
        return out, next_out


def triton_reference(
    residual, branch, gain, alpha, beta, eps, next_weight, next_eps, norm_fp32: bool, feed: bool
):
    """The built-in kernel the variant replaces (``router_feed``'s for the feed form)."""
    import triton

    out = torch.empty_like(residual)
    nxt = torch.empty_like(branch)
    if feed:
        from ...router_feed import gated_residual_feed_kernel

        fd = torch.empty(branch.shape, dtype=torch.float32, device=branch.device)
        gated_residual_feed_kernel[(residual.shape[0],)](
            out,
            residual,
            branch,
            gain if gain is not None else alpha,
            alpha,
            beta,
            eps,
            nxt,
            next_weight,
            next_eps,
            fd,
            HIDDEN=HIDDEN,
            BLOCK_H=triton.next_power_of_2(HIDDEN),
            HAS_GAIN=gain is not None,
            NORM_FP32_RESIDUAL=norm_fp32,
            num_warps=16,
        )
        return out, nxt, fd
    from tensorrt_llm._torch.models.modeling_musespark_open import (
        _gated_residual_after_rmsnorm_kernel,
    )

    _gated_residual_after_rmsnorm_kernel[(residual.shape[0],)](
        out,
        residual,
        branch,
        gain if gain is not None else alpha,
        alpha,
        beta,
        eps,
        nxt,
        next_weight,
        next_eps,
        HIDDEN=HIDDEN,
        BLOCK_H=triton.next_power_of_2(HIDDEN),
        HAS_GAIN=gain is not None,
        FUSE_NEXT_NORM=True,
        NORM_FP32_RESIDUAL=norm_fp32,
        num_warps=16,
    )
    return out, nxt, None


def proof_inputs(rows: int, gen: torch.Generator, heavy: bool, has_gain: bool, device="cuda"):
    """Seeded inputs of the join's shapes; ``heavy`` adds massive channels and a zero branch row."""
    branch = torch.randn(rows, HIDDEN, generator=gen, device=device).to(torch.bfloat16)
    if heavy:
        cols = torch.randint(0, HIDDEN, (8,), generator=gen, device=device)
        branch[:, cols] = (branch[:, cols].float() * 300.0).to(torch.bfloat16)
        branch[0] = 0
    residual = torch.randn(rows, HIDDEN, generator=gen, device=device) * 3.0
    gain = (
        (1.0 + 0.1 * torch.randn(HIDDEN, generator=gen, device=device)).to(torch.bfloat16)
        if has_gain
        else None
    )
    alpha = 1.0 + 0.05 * torch.randn(HIDDEN, generator=gen, device=device)
    beta = 0.5 + 0.05 * torch.randn(HIDDEN, generator=gen, device=device)
    nw = (0.1 * torch.randn(HIDDEN, generator=gen, device=device)).to(torch.bfloat16)
    return residual, branch, gain, alpha, beta, nw


def prove(join: Join2, rows_list: Iterable[int], params=None, seed: int = 0) -> List[str]:
    """The cases (rows, input kind) where ``join`` differs from the built-in kernel; empty = bitwise.

    ``params`` = (gain, alpha, beta, next_weight, eps, next_eps) of a loaded layer, else seeded ones.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    bad = []
    for rows in rows_list:
        for heavy in (False, True):
            residual, branch, gain, alpha, beta, nw = proof_inputs(rows, gen, heavy, join.has_gain)
            eps, neps = 1e-6, 1e-6
            if params is not None:
                gain, alpha, beta, nw, eps, neps = params
            fd = (
                torch.empty(branch.shape, dtype=torch.float32, device=branch.device)
                if join.feed
                else None
            )
            out, nxt = join(residual, branch, gain, alpha, beta, eps, nw, neps, feed=fd)
            r_out, r_nxt, r_fd = triton_reference(
                residual, branch, gain, alpha, beta, eps, nw, neps, join.norm_fp32, join.feed
            )
            torch.cuda.synchronize()
            ok = torch.equal(out.view(torch.int32), r_out.view(torch.int32)) and torch.equal(
                nxt.view(torch.int16), r_nxt.view(torch.int16)
            )
            if join.feed:
                ok = ok and torch.equal(fd.view(torch.int32), r_fd.view(torch.int32))
            if not ok:
                bad.append(f"rows {rows} {'heavy' if heavy else 'normal'}")
    return bad
