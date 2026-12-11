# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-head QK RMSNorm + interleaved RoPE of a BF16 block's packed QKV, in place, as one
token-tiled Triton kernel that reproduces ``torch.ops.trtllm.fused_dit_qk_norm_rope`` bitwise.

The target's BF16 blocks (``content_mode_blocks.image.0``, ``single_blocks.24-27`` and the text
blocks) run the QKV GEMM, then ``fused_dit_qk_norm_rope`` in place on the BF16 rows
[S, 3 * H * 128] (``fusedDiTQKNormRopeKernel<128, true>``: one warp per (token, q/k head), 256
threads per CTA, cos/sin read with scalar loads by each of a token's 48 warps). This kernel
takes ``BLOCK_T`` tokens x ``HG`` heads per program, loads each token's cos/sin rows once for
its ``HG`` heads, and issues every load of the tile before the arithmetic.

Arithmetic: the CUDA kernel's (``cpp/tensorrt_llm/kernels/fusedDiTQKNormRopeKernel.cu``), per
(token, head), x the head's 128 BF16 values widened to FP32. The ``:N`` references below are
line numbers of the cited files at this change's base commit; they move with upstream edits, and
the kernel names they point into (``fusedDiTQKNormRopeKernel``, ``warpReduceSum``) do not:

- Sum of squares in the CUDA kernel's order (:103-117). CUDA lane l owns x[4l .. 4l + 3] and
  sums them in order from 0: ``s = x0^2``, then ``s += x1^2``, ``s += x2^2``, ``s += x3^2``. A
  BF16 value's square is exact in FP32, so the FMA nvcc contracts each step into rounds once,
  like the separate add here. The 32 lane sums then go through ``warpReduceSum``'s xor
  butterfly with masks 16, 8, 4, 2, 1 (``common/reduceKernelUtils.cuh:86-93``). That is the
  pairwise tree ``t1[j] = s[j] + s[j + 16]``, ``t2[j] = t1[j] + t1[j + 8]``, ..., which every
  lane ends with bit-identically, since FP addition commutes. The kernel replays that tree with
  size-2 reductions.
- ``r = rsqrt.approx.f32(ss * 2^-7 + eps)`` (``rsqrtf``, :118). The division by 128 is exact
  as a multiplication by 2^-7. ``eps`` is the FP32 rounding of the op's double ``eps``, as the
  C++ op casts it.
- ``y = x * (r * w)`` (:135-140), with w the BF16 ``norm_q`` / ``norm_k`` weight as FP32. The
  call passes no add-weights and ``num_txt_tokens = -1``, so every token uses the primary
  weights.
- Interleaved RoPE per pair (2p, 2p + 1), with the FP32 tables' own entries at both columns
  (:151-164): ``e = y0 * cos[2p] + (-y1) * sin[2p]`` and
  ``o = y1 * cos[2p + 1] + y0 * sin[2p + 1]``.
- One round-to-nearest to BF16 per element (``__float22bfloat162_rn``, :197-206). V is not
  touched.

The one freedom nvcc had is how it contracts each RoPE sum of two products into an FMA. TRT-LLM
builds with nvcc's default ``-fmad=true`` and without ``--use_fast_math`` (``FAST_MATH`` is OFF,
``cpp/CMakeLists.txt:62``, :528). The three forms are:

- form 0: ``fma(a, b, c * d)``, the first product fused (LLVM's choice for two single-use
  products);
- form 1: ``fma(c, d, a * b)``;
- form 2: no contraction.

The kernel compiles with ``enable_fp_fusion=False`` and spells out the selected form. Before
its first Triton call, the op picks the form once per process, separately for even and odd
outputs (``_select_modes``). It compares the three forms against the CUDA op on copies of rows
of that call. If no form matches bitwise, or anything else fails, every call runs the CUDA op
(``_STATE["disabled"]`` says why). ``tests/unittest/_torch/visual_gen/modeling_v2/models/flux3/
flux3_klein_nvfp4__sm_107__tp1/test_flux3_klein_sm107_qk_norm_rope_bf16.py`` compares the forms,
the op and its CUDA-op fallback against the CUDA op and one FP64 reference on the FLUX.3 shapes.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor

from tensorrt_llm.logger import logger

from . import OP_NAMESPACE

#: The head width the kernel takes (FLUX.3: 24 heads of 128).
HEAD_DIM = 128
#: Calls with fewer rows stay on the CUDA op. These are the text blocks (80-512 tokens, about
#: 2.5 us per call at 80), where tiling has nothing to gain and the C++ launch is cheaper.
MIN_ROWS = 1024

#: Default tile: tokens per program, heads per program (a power of 2 that divides the head
#: count), warps. 2 x 8 x 128 = 2048 elements per program, 32 per thread; close to the in-tree
#: MiniMax-H3 QK-norm + RoPE Triton kernel's choice, one token x 8 heads on one warp
#: (``visual_gen/models/minimax_h3/fused_rope.py``).
_BLOCK_T = 2
_HEADS_PER_PROGRAM = 8
_NUM_WARPS = 2
#: The RoPE contraction forms the self-check tries, in preference order (see the module doc).
_ROPE_FORMS = (0, 1, 2)
#: The number of rows, spread over the first call, that the one-time self-check compares
#: against the CUDA op.
_CHECK_ROWS = 1024

_STATE = {
    # Compare every RoPE form against the CUDA op once, before the first Triton call. If False,
    # the first form in _ROPE_FORMS is used unchecked.
    "self_check": True,
    # The (even, odd) RoPE forms, once selected.
    "modes": None,
    # The reason the Triton path is off for this process, or None.
    "disabled": None,
    # The self-check's result (compare_forms).
    "check": None,
    # Whether the one-time INFO line of the first Triton call was logged.
    "logged": False,
}


# ---------------------------------------------------------------------------------------------
# The kernel.
# ---------------------------------------------------------------------------------------------


@triton.jit
def _rsqrt_approx(x):
    # rsqrtf without --use_fast_math compiles to PTX rsqrt.approx.f32, the CUDA op's instruction.
    return tl.inline_asm_elementwise(
        "rsqrt.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _two_products(a, b, c, d, FORM: tl.constexpr):
    # a * b + c * d in contraction form FORM: 0 fma(a, b, c * d), 1 fma(c, d, a * b), 2 two
    # rounded products and a rounded add. The kernel compiles with FP fusion off, so nothing
    # else is contracted.
    if FORM == 0:
        out = tl.fma(a, b, c * d)
    elif FORM == 1:
        out = tl.fma(c, d, a * b)
    else:
        out = a * b + c * d
    return out


@triton.jit
def _bf16_qk_norm_rope_sm107_kernel(
    qkv_ptr,  # [S, 3 * HEADS * HEAD_DIM] bf16, unit column stride: q heads, k heads, v heads
    wq_ptr,  # [HEAD_DIM] bf16 (norm_q)
    wk_ptr,  # [HEAD_DIM] bf16 (norm_k)
    cos_ptr,  # [S, HEAD_DIM] fp32, contiguous
    sin_ptr,  # [S, HEAD_DIM] fp32, contiguous
    S,
    qkv_row_stride,
    eps,  # fp32
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HG: tl.constexpr,
    ROPE_E: tl.constexpr,
    ROPE_O: tl.constexpr,
):
    tl.static_assert(HEAD_DIM == 128)
    tl.static_assert(HEADS % HG == 0)
    HALF: tl.constexpr = HEAD_DIM // 2  # rotary pairs per head
    LANES: tl.constexpr = HEAD_DIM // 4  # the CUDA warp's lanes, 4 elements each
    W: tl.constexpr = HG * HEAD_DIM

    pid_t = tl.program_id(0)
    group = tl.program_id(1)
    rows = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    row_ok = rows < S
    rows64 = rows.to(tl.int64)
    mask = row_ok[:, None]

    # The program's HG heads are contiguous: the q heads fill columns [0, H * D) and the k heads
    # [H * D, 2 * H * D), and HG divides H, so a group is all q or all k.
    cols = group * W + tl.arange(0, W)
    x_ptrs = qkv_ptr + rows64[:, None] * qkv_row_stride + cols[None, :]
    t_offs = rows64[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)  # [BLOCK_T, W]
    cos = tl.load(cos_ptr + t_offs, mask=mask, other=0.0)  # [BLOCK_T, HEAD_DIM]
    sin = tl.load(sin_ptr + t_offs, mask=mask, other=0.0)
    wq = tl.load(wq_ptr + tl.arange(0, HEAD_DIM)).to(tl.float32)
    wk = tl.load(wk_ptr + tl.arange(0, HEAD_DIM)).to(tl.float32)

    # Even and odd elements, the rotary pairs (2p, 2p + 1).
    xe, xo = tl.split(tl.reshape(x, [BLOCK_T, W // 2, 2]))
    xe = tl.reshape(xe, [BLOCK_T, HG, HALF])  # x[2p]
    xo = tl.reshape(xo, [BLOCK_T, HG, HALF])  # x[2p + 1]

    # ---- Sum of squares in the CUDA kernel's order ----
    x0, x2 = tl.split(tl.reshape(xe, [BLOCK_T, HG, LANES, 2]))  # x[4l], x[4l + 2]
    x1, x3 = tl.split(tl.reshape(xo, [BLOCK_T, HG, LANES, 2]))  # x[4l + 1], x[4l + 3]
    ss = x0 * x0
    ss = ss + x1 * x1
    ss = ss + x2 * x2
    ss = ss + x3 * x3  # [BLOCK_T, HG, LANES]: lane l's sum
    # warpReduceSum: s[j] + s[j + 16], then + 8, + 4, + 2, + 1 (each a sum of two elements).
    ss = tl.sum(tl.reshape(ss, [BLOCK_T, HG, 2, LANES // 2]), axis=2)
    ss = tl.sum(tl.reshape(ss, [BLOCK_T, HG, 2, LANES // 4]), axis=2)
    ss = tl.sum(tl.reshape(ss, [BLOCK_T, HG, 2, LANES // 8]), axis=2)
    ss = tl.sum(tl.reshape(ss, [BLOCK_T, HG, 2, LANES // 16]), axis=2)
    ss = tl.sum(ss, axis=2)  # [BLOCK_T, HG]
    r = _rsqrt_approx(ss * 0.0078125 + eps)  # ss / 128, exact

    # ---- RMSNorm weight: x * (r * w) ----
    w = tl.where(group < HEADS // HG, wq, wk)
    we, wo = tl.split(tl.reshape(w, [HALF, 2]))
    rr = r[:, :, None]
    ye = xe * (rr * we[None, None, :])
    yo = xo * (rr * wo[None, None, :])

    # ---- Interleaved RoPE with the tables' even and odd entries ----
    # tl.fma does not broadcast, so every operand is brought to [BLOCK_T, HG, HALF].
    ce, co = tl.split(tl.reshape(cos, [BLOCK_T, HALF, 2]))
    se, so = tl.split(tl.reshape(sin, [BLOCK_T, HALF, 2]))
    ce = tl.broadcast_to(ce[:, None, :], [BLOCK_T, HG, HALF])
    co = tl.broadcast_to(co[:, None, :], [BLOCK_T, HG, HALF])
    se = tl.broadcast_to(se[:, None, :], [BLOCK_T, HG, HALF])
    so = tl.broadcast_to(so[:, None, :], [BLOCK_T, HG, HALF])
    oe = _two_products(ye, ce, -yo, se, ROPE_E)
    oo = _two_products(yo, co, ye, so, ROPE_O)

    out = tl.reshape(tl.join(oe, oo), [BLOCK_T, W])
    tl.store(x_ptrs, out.to(tl.bfloat16), mask=mask)


# ---------------------------------------------------------------------------------------------
# Host side.
# ---------------------------------------------------------------------------------------------


def _launch(
    qkv: Tensor,
    norm_q: Tensor,
    norm_k: Tensor,
    cos: Tensor,
    sin: Tensor,
    heads: int,
    eps: float,
    modes,
    block_t: int = _BLOCK_T,
    heads_per_program: int = _HEADS_PER_PROGRAM,
    num_warps: int = _NUM_WARPS,
):
    """Run the kernel in place on ``qkv`` (inputs as ``_kernel_ok`` takes them). Returns
    Triton's compiled-kernel handle, or None for zero rows."""
    rows = qkv.shape[0]
    if heads_per_program & (heads_per_program - 1) or heads % heads_per_program:
        raise ValueError(
            f"heads_per_program {heads_per_program} must be a power of 2 dividing {heads}"
        )
    if block_t & (block_t - 1):
        raise ValueError(f"block_t {block_t} must be a power of 2")
    if rows == 0:
        return None
    grid = (triton.cdiv(rows, block_t), 2 * heads // heads_per_program)
    return _bf16_qk_norm_rope_sm107_kernel[grid](
        qkv,
        norm_q,
        norm_k,
        cos,
        sin,
        rows,
        qkv.stride(0),
        float(eps),
        HEADS=heads,
        HEAD_DIM=HEAD_DIM,
        BLOCK_T=block_t,
        HG=heads_per_program,
        ROPE_E=int(modes[0]),
        ROPE_O=int(modes[1]),
        num_warps=num_warps,
        num_stages=1,
        enable_fp_fusion=False,
    )


def _stock(
    qkv: Tensor, norm_q: Tensor, norm_k: Tensor, cos: Tensor, sin: Tensor, heads: int, eps: float
) -> None:
    """The target's call of the CUDA op, as ``_bf16_attention_mlp`` makes it."""
    torch.ops.trtllm.fused_dit_qk_norm_rope(
        qkv,
        heads,
        heads,
        heads,
        qkv.shape[-1] // (3 * heads),
        eps,
        norm_q,
        norm_k,
        None,
        None,
        cos,
        sin,
        -1,
        True,
        0,
    )


def _kernel_ok(
    qkv: Tensor, norm_q: Tensor, norm_k: Tensor, cos: Tensor, sin: Tensor, heads: int
) -> bool:
    """Whether the kernel takes these inputs. qkv must be contiguous BF16 CUDA [S, 3 * heads * 128],
    and ``heads`` a multiple of the tile's head count. norm_q and norm_k must be contiguous BF16
    [128], and cos and sin contiguous FP32 [S, 128], one table row per qkv row, with no
    broadcast over a batch. Everything must be on qkv's device."""
    if not (qkv.is_cuda and qkv.dtype == torch.bfloat16 and qkv.dim() == 2):
        return False
    if heads <= 0 or heads % _HEADS_PER_PROGRAM or qkv.shape[1] != 3 * heads * HEAD_DIM:
        return False
    if not qkv.is_contiguous():
        return False
    for weight in (norm_q, norm_k):
        if (
            weight.dtype != torch.bfloat16
            or weight.device != qkv.device
            or tuple(weight.shape) != (HEAD_DIM,)
            or not weight.is_contiguous()
        ):
            return False
    for table in (cos, sin):
        if (
            table.dtype != torch.float32
            or table.device != qkv.device
            or table.dim() != 2
            or table.shape[0] != qkv.shape[0]
            or table.shape[1] != HEAD_DIM
            or not table.is_contiguous()
        ):
            return False
    return True


def can_route(head_dim: int, eps: float) -> bool:
    """Trace-time routing of a BF16 block's QK-norm + RoPE call: True takes this op for every
    row count, False the CUDA op. It reads no tensor and no shape, so the traced graph is the
    same for every sequence length. A shape-dependent branch here would give the image and
    single blocks their own compiled graph, in which Inductor can pick another LayerNorm launch
    configuration than V1's graph, and so change the image. The row-count and input checks run
    inside the op, per call."""
    return (
        head_dim == HEAD_DIM
        and isinstance(eps, (int, float))
        and not isinstance(eps, bool)
        and math.isfinite(eps)
        and eps > 0.0
    )


def _bits(t: Tensor) -> Tensor:
    return t.view(torch.int16)


def compare_forms(
    qkv: Tensor,
    norm_q: Tensor,
    norm_k: Tensor,
    cos: Tensor,
    sin: Tensor,
    heads: int,
    eps: float,
    rows: int | None = None,
    forms=_ROPE_FORMS,
    **config,
) -> dict:
    """Run the CUDA op and each RoPE form of the kernel on copies of ``rows`` evenly spaced rows of
    ``qkv``, or all rows if None. Reports the number of BF16 bit mismatches per form in the q/k
    even and odd columns, whether V stayed untouched, and the first form that is bitwise in each
    parity. Leaves ``qkv`` unchanged."""
    total = qkv.shape[0]
    if rows is not None and 0 < rows < total:
        index = torch.arange(rows, device=qkv.device) * (total // rows)
        probe = qkv.index_select(0, index)
        probe_cos = cos.index_select(0, index)
        probe_sin = sin.index_select(0, index)
    else:
        probe, probe_cos, probe_sin = qkv.clone(), cos, sin
    ref = probe.clone()
    _stock(ref, norm_q, norm_k, probe_cos, probe_sin, heads, eps)
    qk = 2 * heads * HEAD_DIM
    result = {"rows": int(probe.shape[0]), "even": None, "odd": None, "v_untouched": True}
    mismatches = {}
    for form in forms:
        out = probe.clone()
        _launch(out, norm_q, norm_k, probe_cos, probe_sin, heads, eps, (form, form), **config)
        even = int((_bits(out[:, 0:qk:2]) != _bits(ref[:, 0:qk:2])).sum().item())
        odd = int((_bits(out[:, 1:qk:2]) != _bits(ref[:, 1:qk:2])).sum().item())
        mismatches[int(form)] = [even, odd]
        result["v_untouched"] = result["v_untouched"] and bool(
            torch.equal(_bits(out[:, qk:]), _bits(probe[:, qk:]))
        )
        if result["even"] is None and even == 0:
            result["even"] = int(form)
        if result["odd"] is None and odd == 0:
            result["odd"] = int(form)
    result["mismatches"] = mismatches
    return result


def _disable(reason: str) -> None:
    _STATE["disabled"] = reason
    logger.warning(
        "FLUX.3 sm_107 target: the Triton BF16 QK RMSNorm + RoPE kernel is disabled "
        f"({reason}); every BF16 block runs fused_dit_qk_norm_rope."
    )


def _select_modes(qkv, norm_q, norm_k, cos, sin, heads, eps):
    """The (even, odd) RoPE forms, chosen once per process (see the module doc). Returns None and
    disables the Triton path if no form matches bitwise."""
    if not _STATE["self_check"]:
        _STATE["modes"] = (_ROPE_FORMS[0], _ROPE_FORMS[0])
        return _STATE["modes"]
    try:
        result = compare_forms(qkv, norm_q, norm_k, cos, sin, heads, eps, rows=_CHECK_ROWS)
    except Exception as error:  # noqa: BLE001
        # A Triton compile or launch error (synchronous) has no common exception type.
        _disable(f"self-check failed: {type(error).__name__}: {error}")
        return None
    _STATE["check"] = result
    if result["even"] is None or result["odd"] is None or not result["v_untouched"]:
        _disable(
            "no RoPE contraction form matches fused_dit_qk_norm_rope bitwise on "
            f"{result['rows']} rows: {result}"
        )
        return None
    _STATE["modes"] = (result["even"], result["odd"])
    return _STATE["modes"]


@torch.library.custom_op(
    f"{OP_NAMESPACE}::qk_norm_rope_bf16", mutates_args=("qkv",), device_types="cuda"
)
def qk_norm_rope_bf16(
    qkv: Tensor,
    norm_q: Tensor,
    norm_k: Tensor,
    cos: Tensor,
    sin: Tensor,
    heads: int,
    eps: float,
) -> None:
    """In place on BF16 ``qkv`` [S, 3 * heads * 128] (q heads, k heads, v heads): per-head RMSNorm
    of q and k with ``norm_q`` / ``norm_k``, then interleaved RoPE with FP32 ``cos`` / ``sin``
    [S, 128]. This is ``fused_dit_qk_norm_rope(qkv, heads, heads, heads, 128, eps, norm_q, norm_k,
    None, None, cos, sin, -1, True, 0)``, bitwise. Inputs the kernel does not take, a capture
    before the forms are chosen, and a disabled kernel all run that call instead."""
    if (
        _STATE["disabled"] is None
        and qkv.dim() == 2
        and qkv.shape[0] >= MIN_ROWS
        and _kernel_ok(qkv, norm_q, norm_k, cos, sin, heads)
    ):
        modes = _STATE["modes"]
        if modes is None and not torch.cuda.is_current_stream_capturing():
            modes = _select_modes(qkv, norm_q, norm_k, cos, sin, heads, eps)
        if modes is not None:
            try:
                _launch(qkv, norm_q, norm_k, cos, sin, heads, eps, modes)
            except Exception as error:  # noqa: BLE001
                # A Triton compile or launch error (synchronous) has no common exception type.
                # A failed launch writes nothing: the CUDA op below sees the original rows.
                _disable(f"launch failed: {type(error).__name__}: {error}")
            else:
                if not _STATE["logged"]:
                    _STATE["logged"] = True
                    check = _STATE["check"]
                    checked = (
                        f"self-check bitwise vs fused_dit_qk_norm_rope on {check['rows']} rows"
                        if check
                        else "self-check off"
                    )
                    logger.info(
                        "FLUX.3 sm_107 target: BF16 QK RMSNorm + RoPE run as one Triton kernel "
                        f"(_bf16_qk_norm_rope_sm107_kernel, first call S={qkv.shape[0]}, tile "
                        f"{_BLOCK_T} tokens x {_HEADS_PER_PROGRAM} heads, {_NUM_WARPS} warps, "
                        f"RoPE forms (even, odd) = {tuple(modes)}, {checked})."
                    )
                return
    _stock(qkv, norm_q, norm_k, cos, sin, heads, eps)


@qk_norm_rope_bf16.register_fake
def _qk_norm_rope_bf16_fake(qkv, norm_q, norm_k, cos, sin, heads, eps) -> None:
    return None
