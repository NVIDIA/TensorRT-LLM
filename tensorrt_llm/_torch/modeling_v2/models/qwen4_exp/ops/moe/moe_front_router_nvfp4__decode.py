# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A decode step's NVFP4 MoE front end in one Triton launch: the router's bf16 logits and the
NVFP4 quantization of the same rows (bitwise `fp4_quantize(x, global_scale, 16, False, False)`,
linear scales); the runner routes from the logits itself (`RoutingMethodType::Renormalize`).
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.kernels.nvfp4_quant import _e2m1x2, _rcp_approx_ftz
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

#: Columns per NVFP4 scale.
SF_VEC = 16
#: Columns one program quantizes (eight NVFP4 blocks of one row).
QUANT_COLS = 128
#: Largest row count the entry takes.
MAX_ROWS = 16
#: The routers the kernel serves, (experts, hidden): Qwen4-35B-A3B's 256 over 2048.
ROUTERS = ((256, 2048),)
#: Columns of one chunk of a weight row: hidden 2048 is four chunks.
CHUNK = 512


@triton.jit(do_not_specialize=["rows"])
def _moe_front_nvfp4_kernel(
    x_ptr,
    w_ptr,
    gs_ptr,
    logits_ptr,
    xq_ptr,
    xsf_ptr,
    rows,
    ROWS_PAD: tl.constexpr,
    HIDDEN_: tl.constexpr,
    CHUNK_: tl.constexpr,
    EXPERTS_: tl.constexpr,
    QCOLS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    # One expert a program: the weight row's four `[1, CHUNK]` tiles broadcast over the rows'
    # `[ROWS_PAD, CHUNK]` tiles, reduced once per row at the end.
    tl.static_assert(HIDDEN_ == 4 * CHUNK_)
    pid = tl.program_id(0)
    router_program = pid < EXPERTS_
    offs_k = tl.arange(0, CHUNK_)[None, :]
    offs_r = tl.arange(0, ROWS_PAD)[:, None]
    # Nothing in the step writes the router weight, so its row is in flight before the PDL wait.
    wmask = (offs_k < CHUNK_) & router_program
    w_row = w_ptr + pid * HIDDEN_ + offs_k
    w0 = tl.load(w_row, mask=wmask, other=0.0)
    w1 = tl.load(w_row + CHUNK_, mask=wmask, other=0.0)
    w2 = tl.load(w_row + 2 * CHUNK_, mask=wmask, other=0.0)
    w3 = tl.load(w_row + 3 * CHUNK_, mask=wmask, other=0.0)
    gs = tl.load(gs_ptr)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
        tl.extra.cuda.gdc_launch_dependents()
    xmask = (offs_r < rows) & router_program
    x_rows = x_ptr + offs_r * HIDDEN_ + offs_k
    acc = tl.load(x_rows, mask=xmask, other=0.0).to(tl.float32) * w0.to(tl.float32)
    acc += tl.load(x_rows + CHUNK_, mask=xmask, other=0.0).to(tl.float32) * w1.to(tl.float32)
    acc += tl.load(x_rows + 2 * CHUNK_, mask=xmask, other=0.0).to(tl.float32) * w2.to(tl.float32)
    acc += tl.load(x_rows + 3 * CHUNK_, mask=xmask, other=0.0).to(tl.float32) * w3.to(tl.float32)
    dot = tl.sum(acc, axis=1)
    r = tl.arange(0, ROWS_PAD)
    tl.store(logits_ptr + r * EXPERTS_ + pid, dot.to(tl.bfloat16), mask=(r < rows) & router_program)
    # One QCOLS-wide piece of one row per program, `cvt_warp_fp16_to_fp4`'s arithmetic.
    pieces: tl.constexpr = HIDDEN_ // QCOLS
    nb: tl.constexpr = QCOLS // 16
    if pid < rows * pieces:
        row = pid // pieces
        piece = pid - row * pieces
        cols = piece * QCOLS + tl.arange(0, QCOLS)
        xb = tl.load(x_ptr + row * HIDDEN_ + cols).to(tl.float32)
        blocks = tl.reshape(xb, (nb, 16))
        pairs = tl.reshape(tl.abs(blocks), (nb, 8, 2))
        even, odd = tl.split(pairs)
        even_max = tl.max(even, axis=1)
        odd_max = tl.max(odd, axis=1)
        vec_max = tl.where(even_max > odd_max, even_max, odd_max)
        rcp_six = _rcp_approx_ftz(tl.full((), 6.0, tl.float32))
        rcp_gs = _rcp_approx_ftz(gs)
        sf = (gs * (vec_max * rcp_six)).to(tl.float8e4nv)
        sf_value = sf.to(tl.float32)
        out_scale = tl.where(vec_max != 0, _rcp_approx_ftz(sf_value * rcp_gs), 0.0)
        scaled = tl.reshape(blocks * out_scale[:, None], (QCOLS // 2, 2))
        lo, hi = tl.split(scaled)
        q_cols = piece * (QCOLS // 2) + tl.arange(0, QCOLS // 2)
        tl.store(xq_ptr + row * (HIDDEN_ // 2) + q_cols, _e2m1x2(lo, hi).to(tl.uint8))
        sf_cols = piece * nb + tl.arange(0, nb)
        tl.store(xsf_ptr + row * (HIDDEN_ // 16) + sf_cols, sf.to(tl.uint8, bitcast=True))


@functools.cache
def _pdl(device_index: int) -> bool:
    return get_env_enable_pdl() and torch.cuda.get_device_capability(device_index)[0] >= 9


#: Warps a program runs with, by padded row count.
_NUM_WARPS = {1: 4, 2: 4, 4: 4, 8: 4, 16: 2}


def _launch(x, router_rows, global_scale, logits, xq, xsf, num_warps: int, pdl: bool) -> None:
    rows, hidden = x.shape
    experts = router_rows.shape[0]
    # One program per expert, and at least one per QUANT_COLS piece of the activation.
    grid = (max(experts, rows * (hidden // QUANT_COLS)),)
    _moe_front_nvfp4_kernel[grid](
        x,
        router_rows,
        global_scale,
        logits,
        xq,
        xsf,
        rows,
        ROWS_PAD=triton.next_power_of_2(rows),
        HIDDEN_=hidden,
        CHUNK_=CHUNK,
        EXPERTS_=experts,
        QCOLS=QUANT_COLS,
        USE_PDL=pdl,
        num_warps=num_warps,
        **(dict(launch_pdl=True) if pdl else {}),
    )


class MoeFrontRouterNvfp4(OpWrapper):
    """`(logits, xq, xsf) = moe_front_router_nvfp4(x, router_rows, global_scale)` over a decode
    step's rows.

    `x` is the MoE site's bf16 `[T, H]` mixer output, `router_rows` the router weight as the
    checkpoint stores it, `[E, H]` bf16 row-major (pass the target's `router.t()`), (E, H) one of
    `ROUTERS`, `global_scale` the experts' one-element fp32 input scale. Returns:

    - `logits` `[T, E]` bf16: `x @ router_rows.T`, a SIMT dot accumulated in fp32 in the
      kernel's own order and rounded once (the router projection's value, not its bits);
    - `xq` `[T, H / 2]` uint8 and `xsf` `[T * H / 16]` uint8: bitwise `fp4_quantize(x,
      global_scale, 16, False, False)` (packed e2m1, linear e4m3 scales).
    """

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"Qwen4-35B-A3B NVFP4 decode MoE front end at {r} rows"
            + (", captured and replayed over two steps" if capture else ""),
            spec=dict(rows=r, capture=capture, router=(256, 2048)),
        )
        for r, capture in ((1, False), (3, False), (4, True), (8, False), (16, False))
    )

    note = """
    Source: one Triton kernel (`_moe_front_nvfp4_kernel`), JIT-compiled per padded row count
    (1, 2, 4, 8, 16); the row count itself is not specialized. The engine's warmup forward
    compiles it before capture. Stateless; runs on the ambient stream; PDL per
    `TRTLLM_ENABLE_PDL` on sm_90+. Preconditions, refused by `is_valid`: `x` contiguous bf16
    `[T, H]`, `1 <= T <= MAX_ROWS`; `router_rows` the contiguous `[E, H]` checkpoint layout of
    one of `ROUTERS`; `global_scale` a one-element fp32 tensor.
    """

    def __call__(
        self, x: torch.Tensor, router_rows: torch.Tensor, global_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows, hidden = x.shape
        experts = router_rows.shape[0]
        logits = torch.empty([rows, experts], dtype=torch.bfloat16, device=x.device)
        xq = torch.empty([rows, hidden // 2], dtype=torch.uint8, device=x.device)
        xsf = torch.empty([rows * hidden // SF_VEC], dtype=torch.uint8, device=x.device)
        _launch(
            x,
            router_rows,
            global_scale,
            logits,
            xq,
            xsf,
            _NUM_WARPS[triton.next_power_of_2(rows)],
            _pdl(x.device.index),
        )
        return logits, xq, xsf

    def reference(
        self, x: torch.Tensor, router_rows: torch.Tensor, global_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """fp32 logits rounded once to bf16; the quantization as `fp4_quantize`'s reference."""
        with true_fp32_matmul():
            logits = (x.float() @ router_rows.float().t()).to(torch.bfloat16)
        xq, xsf = fp4_quantize.reference(x, global_scale, SF_VEC, False, False)
        return logits, xq, xsf

    def is_valid(
        self, x: torch.Tensor, router_rows: torch.Tensor, global_scale: torch.Tensor
    ) -> None:
        assert x.dtype == torch.bfloat16 and router_rows.dtype == torch.bfloat16, (
            x.dtype,
            router_rows.dtype,
        )
        assert x.is_contiguous() and router_rows.is_contiguous(), (
            "x and router_rows are read as dense row-major; pass the checkpoint's [experts, hidden] "
            "router (the target's `router.t()`), not its transposed view"
        )
        assert tuple(router_rows.shape) in ROUTERS, tuple(router_rows.shape)
        assert x.dim() == 2 and x.shape[1] == router_rows.shape[1], tuple(x.shape)
        assert 1 <= x.shape[0] <= MAX_ROWS, tuple(x.shape)
        assert global_scale.dtype == torch.float32 and global_scale.numel() == 1


moe_front_router_nvfp4 = MoeFrontRouterNvfp4()
