# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax2 top-4 routing of the MoE as its own small kernel.

The trtllm-gen NVFP4 MoE runner then takes the top-4 as `topk_ids` / `topk_weights`
instead of routing the router logits itself. Per token, over 128 experts:

* Sigmoid: `s_e = fma(0.5, tanh(0.5 * logit_e), 0.5)`.
* Key: `k_e = s_e + bias_e`.
* Select: the 4 largest keys, descending. Equal keys go to the lower expert id.
* Weight: `sig_j = k_j - bias_j` and `total = (sig_0 + sig_2) + (sig_1 + sig_3)`.
  Then `w_j = bf16_rn(div_rn(sig_j * 2.0, total + 1e-20))`.

The factor 2.0 is the model's routed_scaling_factor. The ModelCore refuses a checkpoint with
another one at load.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as _libdevice
from triton.language.extra.cuda import gdc_launch_dependents

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

NUM_EXPERTS = 128  # MiniMax-M3.1's routed experts
TOP_K = 4  # MiniMax-M3.1's experts per token


@triton.jit
def _pick(vals, offs, idx):
    """vals[idx] as a scalar (one non-zero term; x + 0 is exact)."""
    return tl.sum(tl.where(offs == idx, vals, 0.0), axis=0)


# The bias is loaded before griddepcontrol.wait (a constant), so the launch and the prologue
# overlap the router's tail. The wait has a memory clobber, so no later load moves above it.
# The dependents (the runner's routing from the top-k ids) are released right after the grid wait.
# They wait for this grid to complete in their own grid dependency.
@triton.jit
def _m3_front_topk_kernel(
    logits_ptr,
    bias_ptr,
    ids_ptr,
    w_ptr,
    stride_row,
    E: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, E)
    bias = tl.load(bias_ptr + offs)  # a constant: before the grid dependency
    gdc_wait_with_memory_clobber()
    gdc_launch_dependents()
    raw = tl.load(logits_ptr + row * stride_row + offs)
    sg = tl.fma(_libdevice.tanh(raw * 0.5), 0.5, 0.5)
    key = sg + bias

    big = E + 1
    neg = float("-inf")
    # round 0
    m0 = tl.max(key, axis=0)
    i0 = tl.min(tl.where(key == m0, offs, big), axis=0)
    rest1 = tl.where(offs == i0, neg, key)
    # round 1
    m1 = tl.max(rest1, axis=0)
    i1 = tl.min(tl.where(rest1 == m1, offs, big), axis=0)
    rest2 = tl.where(offs == i1, neg, rest1)
    # round 2
    m2 = tl.max(rest2, axis=0)
    i2 = tl.min(tl.where(rest2 == m2, offs, big), axis=0)
    rest3 = tl.where(offs == i2, neg, rest2)
    # round 3
    m3 = tl.max(rest3, axis=0)
    i3 = tl.min(tl.where(rest3 == m3, offs, big), axis=0)

    s0 = m0 - _pick(bias, offs, i0)
    s1 = m1 - _pick(bias, offs, i1)
    s2 = m2 - _pick(bias, offs, i2)
    s3 = m3 - _pick(bias, offs, i3)
    total = (s0 + s2) + (s1 + s3)
    den = total + 1e-20
    w0 = tl.math.div_rn(s0 * 2.0, den)
    w1 = tl.math.div_rn(s1 * 2.0, den)
    w2 = tl.math.div_rn(s2 * 2.0, den)
    w3 = tl.math.div_rn(s3 * 2.0, den)

    base = row * 4
    tl.store(ids_ptr + base + 0, i0.to(tl.int32))
    tl.store(ids_ptr + base + 1, i1.to(tl.int32))
    tl.store(ids_ptr + base + 2, i2.to(tl.int32))
    tl.store(ids_ptr + base + 3, i3.to(tl.int32))
    tl.store(w_ptr + base + 0, w0.to(tl.bfloat16))
    tl.store(w_ptr + base + 1, w1.to(tl.bfloat16))
    tl.store(w_ptr + base + 2, w2.to(tl.bfloat16))
    tl.store(w_ptr + base + 3, w3.to(tl.bfloat16))


class M3FrontTopk(OpWrapper):
    """MiniMax2 top-4 of fp32 router logits [M, 128] with the fp32 correction bias [128].

    Returns `(topk_ids, topk_weights)`: int32 [M, 4] global expert ids and bf16 [M, 4]
    weights, contiguous, the layout in which the trtllm-gen runner reads them. One
    program per token on one warp; with `pdl` a programmatic dependent launch.

    The logits must be finite. A NaN logit may not route as the runner does, and a row
    of NaN logits gets an expert id outside 0..127.
    """

    ARCHS = frozenset({Arch.SM_103})

    # The target routes 16..48 rows here, with PDL; the plain launch is driven at the ends.
    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"{m} rows with PDL: a MoE row count the target routes here",
                spec=dict(m=m, pdl=True),
            )
            for m in range(16, 49)
        ),
        Cell(why="16 rows, plain launch", spec=dict(m=16, pdl=False)),
        Cell(why="48 rows, plain launch", spec=dict(m=48, pdl=False)),
    )

    def __call__(
        self, logits: torch.Tensor, bias: torch.Tensor, pdl: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = logits.shape[0]
        ids = torch.empty(rows, TOP_K, dtype=torch.int32, device=logits.device)
        wts = torch.empty(rows, TOP_K, dtype=torch.bfloat16, device=logits.device)
        _m3_front_topk_kernel[(rows,)](
            logits,
            bias,
            ids,
            wts,
            logits.stride(0),
            E=NUM_EXPERTS,
            num_warps=1,
            launch_pdl=pdl,
        )
        return ids, wts

    def reference(
        self, logits: torch.Tensor, bias: torch.Tensor, pdl: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The same routing in torch: a stable descending sort, ties to the lower expert id.

        `pdl` does not enter the arithmetic.
        """
        sig = (0.5 * torch.tanh(0.5 * logits.float()).double() + 0.5).float()
        keys = sig + bias
        ids = torch.sort(keys, dim=-1, descending=True, stable=True).indices[:, :TOP_K]
        sk = keys.gather(1, ids) - bias[ids]
        total = (sk[:, 0] + sk[:, 2]) + (sk[:, 1] + sk[:, 3])
        w = (sk * 2.0) / (total + 1e-20).unsqueeze(1)
        return ids.to(torch.int32), w.to(torch.bfloat16)

    def is_valid(self, logits: torch.Tensor, bias: torch.Tensor, pdl: bool) -> None:
        assert logits.dtype == torch.float32 and logits.dim() == 2, "fp32 [M, 128] logits"
        assert logits.shape[1] == NUM_EXPERTS and logits.stride(1) == 1, (
            f"logits must be [M, {NUM_EXPERTS}] with contiguous rows, got {tuple(logits.shape)}"
        )
        assert bias.dtype == torch.float32 and tuple(bias.shape) == (NUM_EXPERTS,), (
            f"bias must be fp32 [{NUM_EXPERTS}], got {bias.dtype} {tuple(bias.shape)}"
        )
        assert bias.is_contiguous(), "bias must be contiguous"
        assert bias.device == logits.device, "bias and logits must be on one device"
        # Finite logits are the caller's contract (see the class docstring).


m3_front_topk = M3FrontTopk()
