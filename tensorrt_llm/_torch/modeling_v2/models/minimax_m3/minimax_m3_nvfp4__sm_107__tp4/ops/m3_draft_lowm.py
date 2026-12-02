# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kept separate: its split-K tactics compile the M3 split-K kernel (kernels/gemm/m3_lowm_splitk) and push through this
# ModelCore's ops/m3_mc_allreduce; the M3.1 copies compile the M3.1 split-K copy (kernels/m3_lowm_splitk) and push
# through their own kernels/m3_mc_allreduce.
"""The Eagle3 drafter's BF16 linears on FlashInfer's fixed-tactic low-M kernels (``DRAFT_LOWM``).

The drafter's bias-free BF16 projections (qkv, o_proj, gate_up, down, the fc; not the head) run through the family
op ``ops/gemm/m3_draft_linear``: a covered row count runs ``ops/gemm/m3_draft_lowm`` at the tactic of its (N, K)
table, every other call the plain GEMM. ``prebuild`` compiles every covered call (and the split-K push variant)
before the executor's warmup, so a forward never compiles one; ``installed`` says which weights it covers.
"""

from __future__ import annotations

from typing import FrozenSet, Iterable, Set, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

from ..ops.gemm.m3_draft_lowm import m3_draft_lowm, tactic_for

# ((N, K), M) of every call the target covers (its DRAFT_LOWM keys), set by prebuild.
_KEYS: FrozenSet[Tuple[Tuple[int, int], int]] = frozenset()
# (N, K, M, PDL) of every call prebuild compiled.
_BUILT: Set[Tuple[int, int, int, bool]] = set()


def installed(weight: torch.Tensor) -> bool:
    """Whether the target covers ``weight`` (bias-free BF16 [N, K]) at some row count (``prebuild``'s keys)."""
    if weight.dtype != torch.bfloat16 or weight.dim() != 2:
        return False
    return any(nk == tuple(weight.shape) for nk, _ in _KEYS)


def prebuild(weights: Iterable[torch.Tensor], keys: Iterable[Tuple[Tuple[int, int], int]]) -> int:
    """Take the target's covered ((N, K), M) ``keys``, then compile (and run once) every covered row count of every
    covered drafter weight, outside capture, on the current stream. Returns the number of calls compiled."""
    global _KEYS
    _KEYS = frozenset(keys)
    use_pdl = get_env_enable_pdl()
    built = 0
    shapes = {tuple(weight.shape): weight for weight in weights if installed(weight)}
    for (n, k), weight in sorted(shapes.items()):
        for nk, m in sorted(key for key in _KEYS if key[0] == (n, k)):
            if (n, k, m, use_pdl) in _BUILT:
                continue
            kind, tactic = tactic_for(n, k, m)
            x = torch.zeros(m, k, dtype=torch.bfloat16, device=weight.device)
            out = torch.empty(m, n, dtype=torch.bfloat16, device=weight.device)
            m3_draft_lowm(x, weight, out, kind, tactic, use_pdl, True)
            if kind == "s":
                # The push variant a boundary all-reduce may arm (o_proj / down): compiled only, never run here
                # (its pushes need the all-reduce's exchange and a matching call).
                from ...kernels.gemm.m3_lowm_splitk import compile_push

                compile_push(x, weight.t(), out, use_pdl, tactic)
            _BUILT.add((n, k, m, use_pdl))
            built += 1
    return built
