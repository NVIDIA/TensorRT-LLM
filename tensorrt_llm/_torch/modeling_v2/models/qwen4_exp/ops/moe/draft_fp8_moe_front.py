# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused draft FP8 MoE front end for Qwen3.8-Flash-Next NVFP4 MTP draft steps (`M = 1..16`).

At small decode/draft batch sizes (`b = 1..4`, `M = 1..16`), `_mtp_moe_block` in the stock path
issues three front-end launches before `fp8_block_scale_moe_runner`:
  1. `cublas_mm(x, M.router)` -> BF16 router logits `[M, 512]`
  2. `renorm_moe_routing_op(logits, topk=10, output_dtype=bf16)` -> `(topk_ids, topk_weights)`
  3. `fp8_quantize_1x128(x, use_ue8m0=False)` -> `(xq, xsf)`

This module fuses the BF16 router projection and 1x128 E4M3 activation quantization (bitwise exact
to `fp8_quantize_1x128(x, use_ue8m0=False)`) into one PDL-aware Triton launch
(`draft_fp8_moe_front`), allowing `fp8_block_scale_moe_runner` to perform Renormalize top-10
routing directly from `logits` (`routing_logits=logits, topk_ids=None, topk_weights=None`, which
is bitwise identical to `renorm_moe_routing_op` + pre-routed runner).

Default OFF via `DRAFT_FP8_MOE_FRONT_ENV` (`TRTLLM_QWEN4_EXP_DRAFT_FP8_MOE_FRONT=1` to opt in).
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

#: Opt-in environment switch (default OFF = "0").
DRAFT_FP8_MOE_FRONT_ENV = "TRTLLM_QWEN4_EXP_DRAFT_FP8_MOE_FRONT"

#: Columns per activation scale block (1x128 FP8 block-scale).
QUANT_BLOCK = 128
#: Largest finite E4M3 magnitude.
E4M3_MAX = 448.0
#: `fp8_quantize_1x128`'s amax floor, compared in bf16: bfloat16(1e-10).
AMAX_FLOOR = float(torch.tensor(1e-10, dtype=torch.bfloat16))
#: Largest row count the fused draft front accepts (b=1..16 draft / verify steps).
MAX_ROWS = 16
#: Qwen3.8-Flash-Next draft MoE geometry: E=512 experts, top-10, hidden=2560.
EXPERTS = 512
TOPK = 10
HIDDEN = 2560


def draft_fp8_moe_front_enabled() -> bool:
    """Whether the fused draft FP8 MoE front opt-in switch is enabled (default False)."""
    return os.environ.get(DRAFT_FP8_MOE_FRONT_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


@triton.jit
def _scales(amax):
    """`(448 / amax, 1 / (448 / amax))` as IEEE round-to-nearest divisions, bitwise `fp8_quantize_1x128`."""
    quant = tl.math.div_rn(tl.full(amax.shape, 448.0, tl.float32), amax)
    dequant = tl.math.div_rn(tl.full(amax.shape, 1.0, tl.float32), quant)
    return quant, dequant


@triton.jit
def _draft_fp8_moe_front_kernel(
    x_ptr,
    w_ptr,
    logits_ptr,
    xq_ptr,
    xsf_ptr,
    rows,
    ROWS_PAD: tl.constexpr,
    HIDDEN_: tl.constexpr,
    CHUNK: tl.constexpr,
    EXPERTS_: tl.constexpr,
    QBLOCK: tl.constexpr,
    AMAX_MIN: tl.constexpr,
    SEPARATE_QUANT: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """One expert per router CTA (`512` router CTAs) + 1x128 E4M3 quantization.

    When `SEPARATE_QUANT=True` (used at `M=1` on SM103), the `20 * rows` quantization blocks run
    in dedicated CTAs (`pid >= 512`) so they execute in parallel with router CTAs without creating
    a serial tail on router CTAs `0..19`. Static router weights are hoisted ahead of the PDL wait.
    """
    tl.static_assert(HIDDEN_ == 5 * CHUNK)
    pid = tl.program_id(0)
    nblocks: tl.constexpr = HIDDEN_ // QBLOCK

    if SEPARATE_QUANT and pid >= EXPERTS_:
        if USE_PDL:
            gdc_wait_with_memory_clobber()
            tl.extra.cuda.gdc_launch_dependents()
        qid = pid - EXPERTS_
        row = qid // nblocks
        blk = qid - row * nblocks
        offs_q = blk * QBLOCK + tl.arange(0, QBLOCK)
        xb = tl.load(x_ptr + row * HIDDEN_ + offs_q).to(tl.float32)
        amax = tl.zeros([QBLOCK], tl.float32) + tl.max(tl.abs(xb), axis=0)
        quant, dequant = _scales(tl.maximum(amax, AMAX_MIN))
        tl.store(xq_ptr + row * HIDDEN_ + offs_q, (xb * quant).to(tl.float8e4nv))
        lane = tl.arange(0, QBLOCK)
        tl.store(xsf_ptr + blk * rows + row + lane * 0, dequant, mask=lane == 0)
        return

    router_program = pid < EXPERTS_
    offs_k = tl.arange(0, CHUNK)[None, :]
    offs_r = tl.arange(0, ROWS_PAD)[:, None]
    wmask = (offs_k < CHUNK) & router_program
    w_row = w_ptr + pid * HIDDEN_ + offs_k
    # Static router weights hoisted ahead of the PDL wait.
    w0 = tl.load(w_row, mask=wmask, other=0.0)
    w1 = tl.load(w_row + CHUNK, mask=wmask, other=0.0)
    w2 = tl.load(w_row + 2 * CHUNK, mask=wmask, other=0.0)
    w3 = tl.load(w_row + 3 * CHUNK, mask=wmask, other=0.0)
    w4 = tl.load(w_row + 4 * CHUNK, mask=wmask, other=0.0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
        tl.extra.cuda.gdc_launch_dependents()
    xmask = (offs_r < rows) & router_program
    x_rows = x_ptr + offs_r * HIDDEN_ + offs_k
    acc = tl.load(x_rows, mask=xmask, other=0.0).to(tl.float32) * w0.to(tl.float32)
    acc += tl.load(x_rows + CHUNK, mask=xmask, other=0.0).to(tl.float32) * w1.to(tl.float32)
    acc += tl.load(x_rows + 2 * CHUNK, mask=xmask, other=0.0).to(tl.float32) * w2.to(tl.float32)
    acc += tl.load(x_rows + 3 * CHUNK, mask=xmask, other=0.0).to(tl.float32) * w3.to(tl.float32)
    acc += tl.load(x_rows + 4 * CHUNK, mask=xmask, other=0.0).to(tl.float32) * w4.to(tl.float32)
    dot = tl.sum(acc, axis=1)
    r = tl.arange(0, ROWS_PAD)
    tl.store(logits_ptr + r * EXPERTS_ + pid, dot.to(tl.bfloat16), mask=(r < rows) & router_program)
    if not SEPARATE_QUANT:
        if pid < rows * nblocks:
            row = pid // nblocks
            blk = pid - row * nblocks
            offs_q = blk * QBLOCK + tl.arange(0, QBLOCK)
            xb = tl.load(x_ptr + row * HIDDEN_ + offs_q).to(tl.float32)
            amax = tl.zeros([QBLOCK], tl.float32) + tl.max(tl.abs(xb), axis=0)
            quant, dequant = _scales(tl.maximum(amax, AMAX_MIN))
            tl.store(xq_ptr + row * HIDDEN_ + offs_q, (xb * quant).to(tl.float8e4nv))
            lane = tl.arange(0, QBLOCK)
            tl.store(xsf_ptr + blk * rows + row + lane * 0, dequant, mask=lane == 0)


@functools.cache
def _sm_ge_90(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index)[0] >= 9


def _pdl(device_index: int) -> bool:
    return bool(get_env_enable_pdl()) and _sm_ge_90(device_index)


#: Tuned (num_warps, separate_quant) per padded row count on GB300 (SM103):
#: M=1 -> (4, True) = 2.05 us vs 2.73 us fused; M=2 -> (4, False) = 2.73 us;
#: M=4/8/16 -> (2, False) = 2.74 / 3.42 / 4.78 us.
_LAUNCH_CFG = {
    1: (4, True),
    2: (4, False),
    4: (2, False),
    8: (2, False),
    16: (2, False),
}


def _launch(
    x: torch.Tensor,
    router_rows: torch.Tensor,
    logits: torch.Tensor,
    xq: torch.Tensor,
    xsf: torch.Tensor,
    *,
    num_warps: int,
    separate_quant: bool,
    pdl: bool,
) -> None:
    rows = x.shape[0]
    nblocks = HIDDEN // QUANT_BLOCK
    grid = (EXPERTS + rows * nblocks,) if separate_quant else (max(EXPERTS, rows * nblocks),)
    _draft_fp8_moe_front_kernel[grid](
        x,
        router_rows,
        logits,
        xq,
        xsf,
        rows,
        ROWS_PAD=triton.next_power_of_2(rows),
        HIDDEN_=HIDDEN,
        CHUNK=HIDDEN // 5,
        EXPERTS_=EXPERTS,
        QBLOCK=QUANT_BLOCK,
        AMAX_MIN=AMAX_FLOOR,
        SEPARATE_QUANT=separate_quant,
        USE_PDL=pdl,
        num_warps=num_warps,
        **(dict(launch_pdl=True) if pdl else {}),
    )


def _draft_front_cells() -> tuple[Cell, ...]:
    rows = (1, 2, 3, 4, 8, 16)
    eager = tuple(
        Cell(
            why=f"draft FP8 MoE front at {r} rows (E=512, topk=10, H=2560)",
            spec=dict(rows=r, capture=False),
        )
        for r in rows
    )
    captured = tuple(
        Cell(
            why=f"captured draft FP8 MoE front at {r} rows, replayed over two steps",
            spec=dict(rows=r, capture=True),
        )
        for r in (1, 4, 16)
    )
    return eager + captured


class DraftFp8MoeFront(OpWrapper):
    """`(logits, xq, xsf) = draft_fp8_moe_front(x, router_rows)` over draft step rows `M = 1..16`.

    `x` is the draft MoE input `[M, 2560]` contiguous bf16; `router_rows` is the checkpoint
    row-major `[512, 2560]` bf16 router weight (in `_mtp_moe_block`, `M.router.t()`).
    Returns:
      - `logits` `[M, 512]` bf16: `x @ router_rows.T` accumulated in FP32 and rounded once to bf16,
        ready for `fp8_block_scale_moe_runner(routing_logits=logits, routing_method_type=1)`.
      - `xq` `[M, 2560]` float8_e4m3fn and `xsf` `[20, M]` float32: bitwise identical to
        `fp8_quantize_1x128(x, use_ue8m0=False)`.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = _draft_front_cells()

    note = """
    Source: PDL-aware Triton kernel for E=512, topk=10, H=2560, M=1..16. Replaces the 3-launch
    front (`cublas_mm` + `renorm_moe_routing_op` + `fp8_quantize_1x128`) with 1 launch when paired
    with `fp8_block_scale_moe_runner(routing_logits=logits, topk_ids=None, topk_weights=None)`.
    Default OFF (`TRTLLM_QWEN4_EXP_DRAFT_FP8_MOE_FRONT=1` to opt in). Stateless, CUDA-graph safe.
    """

    def __call__(
        self, x: torch.Tensor, router_rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = x.shape[0]
        if not (1 <= rows <= MAX_ROWS):
            raise ValueError(f"draft_fp8_moe_front expects 1 <= rows <= {MAX_ROWS}, got {rows}")
        logits = torch.empty([rows, EXPERTS], dtype=torch.bfloat16, device=x.device)
        xq = torch.empty([rows, HIDDEN], dtype=torch.float8_e4m3fn, device=x.device)
        xsf = torch.empty([HIDDEN // QUANT_BLOCK, rows], dtype=torch.float32, device=x.device)
        num_warps, separate_quant = _LAUNCH_CFG[triton.next_power_of_2(rows)]
        _launch(
            x,
            router_rows,
            logits,
            xq,
            xsf,
            num_warps=num_warps,
            separate_quant=separate_quant,
            pdl=_pdl(x.device.index),
        )
        return logits, xq, xsf

    def reference(
        self, x: torch.Tensor, router_rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """FP32 logits rounded once to bf16; exact 1x128 E4M3 quantization with IEEE divisions."""
        with true_fp32_matmul():
            logits = (x.float() @ router_rows.float().t()).to(torch.bfloat16)
        t, h = x.shape
        blocks = x.float().reshape(t, h // QUANT_BLOCK, QUANT_BLOCK)
        amax = blocks.abs().amax(dim=2).clamp(min=AMAX_FLOOR)
        quant = E4M3_MAX / amax
        xq = (blocks * quant.unsqueeze(2)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        return logits, xq.reshape(t, h), (1.0 / quant).t().contiguous()

    def is_valid(self, x: torch.Tensor, router_rows: torch.Tensor) -> None:
        assert x.dtype == torch.bfloat16 and router_rows.dtype == torch.bfloat16, (
            x.dtype,
            router_rows.dtype,
        )
        assert x.is_contiguous() and router_rows.is_contiguous(), (
            "x and router_rows must be contiguous row-major (pass M.router.t() for [512, 2560])"
        )
        assert x.dim() == 2 and x.shape[1] == HIDDEN and 1 <= x.shape[0] <= MAX_ROWS, tuple(x.shape)
        assert tuple(router_rows.shape) == (EXPERTS, HIDDEN), tuple(router_rows.shape)


draft_fp8_moe_front = DraftFp8MoeFront()

__all__ = [
    "AMAX_FLOOR",
    "DRAFT_FP8_MOE_FRONT_ENV",
    "E4M3_MAX",
    "EXPERTS",
    "HIDDEN",
    "MAX_ROWS",
    "QUANT_BLOCK",
    "TOPK",
    "DraftFp8MoeFront",
    "draft_fp8_moe_front",
    "draft_fp8_moe_front_enabled",
]
