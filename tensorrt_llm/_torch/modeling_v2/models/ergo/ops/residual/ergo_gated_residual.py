# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo's residual stream: the pre-norm a sublayer reads and the gated join it ends with.

Each sublayer (attention, feed-forward) ends the same way, on an fp32 residual stream:

    n   = weight * branch / rms(branch)                    (eps)
    out = sigmoid(s) * n + g(s) * residual

where `s` is the sublayer's learned per-channel `scale` and `g(s) = sqrt(1 - sigmoid(s)^2)`, so the
two coefficients keep the stream's variance. `g` is evaluated as
`sigmoid(s) * sqrt(2 exp(-s) + exp(-2 s))` for `s >= 1`, where `1 - sigmoid(s)^2` cancels.

The coefficients depend on the weights only, so a ModelCore computes them once
(`gate_coefficients`) and passes them at every call.

The next sublayer reads `rmsnorm(out)` rounded to the activation dtype, so the join and that
pre-norm are one kernel: a program holds one row of the model's width, reads it once and writes
both. Three entries share it:

* `ergo_prenorm`: the pre-norm alone, for the first sublayer's input;
* `ergo_gated_residual`: a join and the pre-norm after it;
* `ergo_feed_forward_join`: the same for a MoE layer, whose branch is the routed experts' sum
  plus the normalized shared expert, `routed + rmsnorm(shared)`, rounded to the activation dtype.

Every kernel does its arithmetic in fp32 and rounds where the composition of torch ops rounds, so
it differs from that composition only in the order a reduction sums its terms and in the fused
multiply-adds the compiler forms.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.paged_verify_launch import QUERY_ROWS
from ._persistent_gated_residual import _store_expert_input, persistent_gated_residual

# Warps per program. One program holds one row of the model's width.
_ROW_WARPS = 16
PERSISTENT_JOIN_MIN_ROWS = 1024


def gate_coefficients(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`(sigmoid(s), g(s))` for a sublayer's `scale` `[H]`, both fp32."""
    scale = scale.float()
    s = torch.sigmoid(scale)
    g = torch.where(
        scale < 1.0,
        torch.sqrt(1.0 - s * s),
        s * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
    )
    return s, g


def _rmsnorm_fp64(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.double()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.double()


@triton.jit
def _start_row(pdl: tl.constexpr):
    """Wait for embedding or TP writes before reading the row. Dependent projections wait for this grid to finish."""
    if pdl:
        # The memory clobber keeps input loads after the wait.
        tl.inline_asm_elementwise(
            "griddepcontrol.wait; // dummy $0",
            "=r,~{memory}",
            [],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _prenorm_kernel(
    out_ptr,  # [T, HIDDEN] activation dtype
    x_ptr,  # [T, HIDDEN] fp32
    weight_ptr,  # [HIDDEN] fp32
    eps,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """`weight * x / rms(x)` of one row, rounded to the output dtype."""
    _start_row(USE_PDL)
    # 64-bit: `row * HIDDEN` passes 2**31 elements from 262145 rows.
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    x = tl.load(x_ptr + row * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
    mean_square = tl.sum(x * x, axis=0) / HIDDEN
    weight = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * HIDDEN + offs, x * tl.rsqrt(mean_square + eps) * weight, mask=mask)


@triton.jit
def _gated_residual_kernel(
    out_ptr,  # [T, HIDDEN] fp32: the next residual stream
    next_ptr,  # [T, HIDDEN] activation dtype: the next sublayer's normalized input
    branch_ptr,  # [T, HIDDEN]: the sublayer's output (or its routed part with HAS_SHARED)
    shared_ptr,  # [T, HIDDEN] activation dtype; read only with HAS_SHARED
    residual_ptr,  # [T, HIDDEN] fp32
    shared_weight_ptr,  # [HIDDEN] fp32; read only with HAS_SHARED
    norm_weight_ptr,  # [HIDDEN] fp32: the post-norm
    branch_coeff_ptr,  # [HIDDEN] fp32
    residual_coeff_ptr,  # [HIDDEN] fp32
    next_weight_ptr,  # [HIDDEN] fp32: the next pre-norm
    eps,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    expert_data,
    expert_scales,
    WRITE_MXFP8: tl.constexpr,
    USE_PDL: tl.constexpr,
    shared_peer_ptr,
):
    """One residual join and the pre-norm that follows it, for one row.

    `out = branch_coeff * rmsnorm(branch) + residual_coeff * residual` in fp32, and
    `next = rmsnorm(out)` rounded to the activation dtype. With `HAS_SHARED` the branch is
    the feed-forward output `routed + rmsnorm(shared)`, rounded to the activation dtype first,
    as the composition rounds it.
    """
    _start_row(USE_PDL)
    # 64-bit: `row * HIDDEN` passes 2**31 elements from 262145 rows.
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    base = row * HIDDEN + offs

    raw = tl.load(branch_ptr + base, mask=mask, other=0.0)
    branch = raw.to(tl.float32)
    if HAS_SHARED:
        shared = tl.load(shared_ptr + base, mask=mask, other=0.0).to(tl.float32)
        if shared_peer_ptr is not None:
            peer = tl.load(shared_peer_ptr + base, mask=mask, other=0.0).to(tl.float32)
            # Preserve the BF16 rounding between the FP32 sum and the shared RMSNorm.
            shared = (shared + peer).to(raw.dtype).to(tl.float32)
        shared_ms = tl.sum(shared * shared, axis=0) / HIDDEN
        shared_weight = tl.load(shared_weight_ptr + offs, mask=mask, other=0.0)
        shared = shared * tl.rsqrt(shared_ms + eps) * shared_weight
        branch = (branch + shared).to(raw.dtype).to(tl.float32)

    branch_ms = tl.sum(branch * branch, axis=0) / HIDDEN
    norm_weight = tl.load(norm_weight_ptr + offs, mask=mask, other=0.0)
    normed = branch * tl.rsqrt(branch_ms + eps) * norm_weight
    residual = tl.load(residual_ptr + base, mask=mask, other=0.0)
    branch_coeff = tl.load(branch_coeff_ptr + offs, mask=mask, other=0.0)
    residual_coeff = tl.load(residual_coeff_ptr + offs, mask=mask, other=0.0)
    updated = branch_coeff * normed + residual_coeff * residual
    tl.store(out_ptr + base, updated, mask=mask)

    updated_ms = tl.sum(updated * updated, axis=0) / HIDDEN
    next_weight = tl.load(next_weight_ptr + offs, mask=mask, other=0.0)
    nxt = (updated * tl.rsqrt(updated_ms + eps) * next_weight).to(next_ptr.dtype.element_ty)
    tl.store(next_ptr + base, nxt, mask=mask)
    if WRITE_MXFP8:
        _store_expert_input(nxt, expert_data, expert_scales, row, HIDDEN)


class ErgoPrenorm(OpWrapper):
    """`x` `[T, H]` fp32, `weight` `[H]` fp32 -> `weight * x / rms(x)` rounded to `out_dtype`,
    `[T, H]`: the residual stream as a sublayer reads it."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a prefill step: the model's width, rows of very different scales",
            spec=dict(tokens=257, hidden=8192, out_dtype=torch.bfloat16),
        ),
        Cell(
            why="one decode token",
            spec=dict(tokens=1, hidden=8192, out_dtype=torch.bfloat16),
        ),
    )

    note = """
    One Triton program a row. The first sublayer of a step reads the embedding through this;
    every later pre-norm comes out of the join before it (`ergo_gated_residual`).
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
        *,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        hidden = x.shape[-1]
        out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
        _prenorm_kernel[(x.shape[0],)](
            out,
            x,
            weight,
            eps,
            HIDDEN=hidden,
            BLOCK_H=triton.next_power_of_2(hidden),
            num_warps=_ROW_WARPS,
            USE_PDL=enable_pdl,
            launch_pdl=enable_pdl,
        )
        return out

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
        *,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        """fp64 throughout, rounded once to `out_dtype`."""
        return _rmsnorm_fp64(x, weight, eps).to(out_dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
        *,
        enable_pdl: bool = False,
    ) -> None:
        assert x.dtype == torch.float32 and x.dim() == 2 and x.is_contiguous(), (
            "the residual stream is a contiguous fp32 [T, H]: the kernel reads fp32 rows"
        )
        assert weight.dtype == torch.float32 and weight.shape == (x.shape[1],), (
            "the norm weight is fp32 [H] in the checkpoint"
        )
        assert weight.is_contiguous(), "the kernel reads the norm weight as adjacent elements"


def _launch_gated_residual(
    prefill_sms: int,
    out: torch.Tensor,
    nxt: torch.Tensor,
    branch: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    shared_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    branch_coeff: torch.Tensor,
    residual_coeff: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    *,
    has_shared: bool,
    enable_pdl: bool,
    expert_input: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    rows, hidden = residual.shape
    operands = (
        out,
        nxt,
        branch,
        shared,
        residual,
        shared_weight,
        norm_weight,
        branch_coeff,
        residual_coeff,
        next_weight,
        eps,
    )
    launch = dict(
        HIDDEN=hidden,
        BLOCK_H=triton.next_power_of_2(hidden),
        HAS_SHARED=has_shared,
        num_warps=_ROW_WARPS,
    )
    data, scales = (nxt, nxt) if expert_input is None else expert_input
    if (
        prefill_sms > 0
        and rows >= PERSISTENT_JOIN_MIN_ROWS
        and hidden == 8192
        and not (has_shared and shared.ndim == 3)
    ):
        persistent_gated_residual[(min(rows, prefill_sms),)](
            *operands, rows, data, scales, WRITE_MXFP8=expert_input is not None, **launch
        )
    else:
        _gated_residual_kernel[(rows,)](
            *operands,
            expert_data=data,
            expert_scales=scales,
            shared_peer_ptr=shared[1] if has_shared and shared.ndim == 3 else None,
            WRITE_MXFP8=expert_input is not None,
            USE_PDL=enable_pdl,
            launch_pdl=enable_pdl,
            **launch,
        )


class ErgoGatedResidual(OpWrapper):
    """`branch` `[T, H]` bf16, `residual` `[T, H]` fp32, `norm_weight`,
    `branch_coeff`, `residual_coeff`, `next_weight` `[H]` fp32 ->
    `(stream [T, H] fp32, next [T, H] next_dtype)`: the next residual stream and its pre-norm
    with `next_weight`, the input of the sublayer that follows."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a long prefill spanning several waves with a partial final wave",
            spec=dict(tokens=1025, hidden=8192, branch_dtype=torch.bfloat16, persistent=True),
        ),
        Cell(
            why="a prefill step: the model's width, enough rows to cover both tails of the gate",
            spec=dict(tokens=257, hidden=8192, branch_dtype=torch.bfloat16),
        ),
        Cell(
            why="one decode token, the attention sublayer's join",
            spec=dict(tokens=1, hidden=8192, branch_dtype=torch.bfloat16),
        ),
    )

    note = """
    One Triton program a row, fp32 arithmetic. The residual stream must stay fp32: rounding it
    to bf16 between sublayers changes the model's output. `next` is the pre-norm of the stream
    the kernel just wrote, so the sublayer after a join costs no extra pass over the row.
    """

    def __call__(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        branch_coeff: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        next_dtype: torch.dtype,
        *,
        prefill_sms: int = 0,
        enable_pdl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.empty_like(residual)
        nxt = torch.empty(residual.shape, dtype=next_dtype, device=residual.device)
        _launch_gated_residual(
            prefill_sms,
            out,
            nxt,
            branch,
            branch,  # unread without HAS_SHARED; a pointer argument still needs a tensor
            residual,
            norm_weight,
            norm_weight,
            branch_coeff,
            residual_coeff,
            next_weight,
            eps,
            has_shared=False,
            enable_pdl=enable_pdl,
        )
        return out, nxt

    def reference(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        branch_coeff: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        next_dtype: torch.dtype,
        *,
        prefill_sms: int = 0,
        enable_pdl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """fp64 throughout: the stream rounded once to fp32, and the pre-norm of that fp32
        stream rounded once to `next_dtype`."""
        n = _rmsnorm_fp64(branch, norm_weight, eps)
        stream = (branch_coeff.double() * n + residual_coeff.double() * residual.double()).float()
        return stream, _rmsnorm_fp64(stream, next_weight, eps).to(next_dtype)

    def is_valid(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        branch_coeff: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        next_dtype: torch.dtype,
        *,
        prefill_sms: int = 0,
        enable_pdl: bool = False,
    ) -> None:
        assert residual.dtype == torch.float32, "the residual stream is fp32"
        assert branch.shape == residual.shape and branch.is_contiguous(), (
            "branch is a contiguous [T, H]: the kernel indexes it by row"
        )
        assert residual.is_contiguous(), "residual is a contiguous [T, H]"
        assert norm_weight.dtype == torch.float32 and next_weight.dtype == torch.float32, (
            "the norm weights are fp32 in the checkpoint"
        )
        assert branch_coeff.dtype == torch.float32 and residual_coeff.dtype == torch.float32, (
            "the gate coefficients are fp32 (gate_coefficients)"
        )
        for name, vector in (
            ("norm_weight", norm_weight),
            ("next_weight", next_weight),
            ("branch_coeff", branch_coeff),
            ("residual_coeff", residual_coeff),
        ):
            assert vector.shape == (residual.shape[-1],) and vector.is_contiguous(), (
                f"{name} is a contiguous [H]: the kernel reads it as adjacent elements"
            )


class VerifyResidualPlan:
    """A precompiled PDL join for uniform DEP16 verification with paired shared experts."""

    rows = range(6 * QUERY_ROWS, 11 * QUERY_ROWS, QUERY_ROWS)

    def __init__(self, device: torch.device) -> None:
        import cutlass.cute as cute
        from cuda.bindings import driver
        from cutlass import Float32, Int32, Int64

        from ...kernels.collective_residual import ErgoVerifyResidualKernel

        self.device = device
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Cannot prepare the verification join during CUDA graph capture")
            major, minor = torch.cuda.get_device_capability(device)
            if (major, minor) != (10, 3):
                raise RuntimeError(f"The verification join requires SM103, got SM{major}{minor}")
            self._run = cute.compile(
                ErgoVerifyResidualKernel(),
                *([Int64(0)] * 10),
                Float32(1e-6),
                Int32(1),
                driver.CUstream(torch.cuda.current_stream(device).cuda_stream),
            )

    def supports(
        self, branch: torch.Tensor, residual: torch.Tensor, weights: tuple[torch.Tensor, ...]
    ) -> bool:
        return (
            branch.ndim == 2
            and branch.shape[1] == 8192
            and branch.shape[0] in self.rows
            and branch.dtype == torch.bfloat16
            and residual.shape == branch.shape
            and residual.dtype == torch.float32
            and all(w.dtype == torch.float32 and w.shape == (8192,) for w in weights)
            and all(
                t.device == self.device and t.is_contiguous() and t.data_ptr() % 16 == 0
                for t in (branch, residual, *weights)
            )
        )

    def launch(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        weights: tuple[torch.Tensor, ...],
        outputs: tuple[torch.Tensor, ...],
        eps: float,
    ) -> None:
        from cuda.bindings import driver
        from cutlass import Float32, Int32, Int64

        self._run(
            *(Int64(t.data_ptr()) for t in (branch, residual, *weights, *outputs)),
            Float32(eps),
            Int32(branch.shape[0]),
            driver.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
        )


class ErgoGatedResidualForExperts(OpWrapper):
    """Return the FP32 stream, BF16 pre-norm, and its linear MXFP8 expert data and scales.

    The DEP16 verification plan uses PDL. The target sets ``enable_pdl`` for the Triton fallback.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="a short prefill with one program per row and dependent launch",
            spec=dict(tokens=32, hidden=8192, branch_dtype=torch.bfloat16, pdl=True),
        ),
        Cell(
            why="nine verification requests with a four-CTA join",
            spec=dict(tokens=81, hidden=8192, branch_dtype=torch.bfloat16, verify=True, pdl=True),
        ),
        Cell(
            why="six fused verification requests: the four-CTA join writes the expert workspace",
            spec=dict(
                tokens=54,
                hidden=8192,
                branch_dtype=torch.bfloat16,
                verify=True,
                direct=True,
                pdl=True,
            ),
        ),
        Cell(
            why="a partial wave writing directly to the expert exchange buffers",
            spec=dict(tokens=1025, hidden=8192, branch_dtype=torch.bfloat16, direct=True),
        ),
    )

    def __call__(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        branch_coeff: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        prefill_sms: int,
        *,
        enable_pdl: bool = False,
        expert_output: tuple[torch.Tensor, torch.Tensor] | None = None,
        verify_plan: VerifyResidualPlan | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = torch.empty_like(residual)
        nxt = torch.empty_like(branch)
        if expert_output is None:
            data = torch.empty_like(branch, dtype=torch.float8_e4m3fn)
            scales = torch.empty(branch.numel() // 32, device=branch.device, dtype=torch.uint8)
        else:
            data, scales = expert_output
        if verify_plan is not None:
            weights = (norm_weight, branch_coeff, residual_coeff, next_weight)
            # A normal epsilon keeps rsqrt inputs normal even on a zero row.
            if eps >= 2.0**-126 and verify_plan.supports(branch, residual, weights):
                verify_plan.launch(branch, residual, weights, (out, nxt, data, scales), eps)
                return out, nxt, data, scales
        _launch_gated_residual(
            prefill_sms,
            out,
            nxt,
            branch,
            branch,
            residual,
            norm_weight,
            norm_weight,
            branch_coeff,
            residual_coeff,
            next_weight,
            eps,
            has_shared=False,
            enable_pdl=enable_pdl,
            expert_input=(data, scales),
        )
        return out, nxt, data, scales

    def reference(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        branch_coeff: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        prefill_sms: int,
        *,
        enable_pdl: bool = False,
        expert_output: tuple[torch.Tensor, torch.Tensor] | None = None,
        verify_plan: VerifyResidualPlan | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out, nxt = ergo_gated_residual.reference(
            branch,
            residual,
            norm_weight,
            branch_coeff,
            residual_coeff,
            next_weight,
            eps,
            torch.bfloat16,
        )
        blocks = nxt.float().view(nxt.shape[0], -1, 32)
        mantissa, exponent = torch.frexp(blocks.abs().amax(dim=-1).double() / 448.0)
        # Code zero is the quantizer's zero-block encoding, including underflow.
        codes = (exponent + 127 - (mantissa == 0.5).int()).clamp(0, 254)
        codes = torch.where(mantissa == 0, 0, codes)
        inv = torch.where(codes == 0, 0.0, torch.exp2(127.0 - codes))
        data = (blocks * inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return out, nxt, data.view_as(nxt), codes.byte().flatten()

    def is_valid(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        branch_coeff: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        prefill_sms: int,
        *,
        enable_pdl: bool = False,
        expert_output: tuple[torch.Tensor, torch.Tensor] | None = None,
        verify_plan: VerifyResidualPlan | None = None,
    ) -> None:
        ergo_gated_residual.is_valid(
            branch,
            residual,
            norm_weight,
            branch_coeff,
            residual_coeff,
            next_weight,
            eps,
            torch.bfloat16,
        )
        assert (
            prefill_sms > 0 and branch.ndim == 2 and branch.shape[0] > 0 and branch.shape[1] == 8192
        )
        assert branch.dtype == torch.bfloat16 and branch.device == residual.device
        if expert_output is not None:
            data, scales = expert_output
            assert data.shape == branch.shape and data.dtype == torch.float8_e4m3fn
            assert scales.shape == (branch.numel() // 32,) and scales.dtype == torch.uint8
            assert data.device == scales.device == branch.device
            assert data.is_contiguous() and scales.is_contiguous()
        for w in (norm_weight, branch_coeff, residual_coeff, next_weight):
            assert w.shape == (8192,) and w.is_contiguous() and w.device == branch.device


class ErgoFeedForwardJoin(OpWrapper):
    """A MoE layer's tail. `routed`, `shared` `[T, H]` in the activation dtype, `shared_weight`
    `[H]` fp32, then `ergo_gated_residual`'s operands ->
    `(stream [T, H] fp32, next [T, H] activation dtype)` for the branch
    `(routed + rmsnorm(shared, shared_weight)).to(activation dtype)`."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a long prefill spanning several waves with a partial final wave",
            spec=dict(tokens=1025, hidden=8192, dtype=torch.bfloat16, persistent=True),
        ),
        Cell(
            why="a prefill step at the model's width",
            spec=dict(tokens=257, hidden=8192, dtype=torch.bfloat16),
        ),
        Cell(
            why="two shared expert partials before normalization",
            spec=dict(tokens=72, hidden=8192, dtype=torch.bfloat16, paired=True),
        ),
        Cell(
            why="one decode token",
            spec=dict(tokens=1, hidden=8192, dtype=torch.bfloat16),
        ),
    )

    note = """
    Under attention TP `routed` and `shared` are the two row ranges of one all-reduced message;
    under attention DP `shared` can also be the two BF16 contributions [2, T, H] to this
    rank's rows. The join adds them in FP32 and rounds to BF16 before normalization.
    Neither is copied before the kernel reads it. The branch is rounded to the activation dtype before its
    norm, as the feed-forward's output is; a sum that sits on a rounding boundary can land one
    unit away from the composition's, which moves that element of the stream by the same unit
    times its coefficient.
    """

    def __call__(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        shared_weight: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        branch_coeff: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        *,
        prefill_sms: int = 0,
        enable_pdl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.empty_like(residual)
        nxt = torch.empty(residual.shape, dtype=routed.dtype, device=residual.device)
        _launch_gated_residual(
            prefill_sms,
            out,
            nxt,
            routed,
            shared,
            residual,
            shared_weight,
            norm_weight,
            branch_coeff,
            residual_coeff,
            next_weight,
            eps,
            has_shared=True,
            enable_pdl=enable_pdl,
        )
        return out, nxt

    def reference(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        shared_weight: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        branch_coeff: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        *,
        prefill_sms: int = 0,
        enable_pdl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """fp64 throughout, rounded at the composition's three rounding points: the branch to
        the activation dtype, the stream to fp32, the pre-norm to the activation dtype."""
        if shared.ndim == 3:
            shared = shared.sum(0, dtype=torch.float32).to(shared.dtype)
        branch = (routed.double() + _rmsnorm_fp64(shared, shared_weight, eps)).to(routed.dtype)
        n = _rmsnorm_fp64(branch, norm_weight, eps)
        stream = (branch_coeff.double() * n + residual_coeff.double() * residual.double()).float()
        return stream, _rmsnorm_fp64(stream, next_weight, eps).to(routed.dtype)

    def is_valid(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        shared_weight: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        branch_coeff: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        *,
        prefill_sms: int = 0,
        enable_pdl: bool = False,
    ) -> None:
        assert residual.dtype == torch.float32 and residual.is_contiguous(), (
            "the residual stream is a contiguous fp32 [T, H]"
        )
        assert routed.dtype == shared.dtype and routed.dtype != torch.float32, (
            "routed and shared arrive in the activation dtype: the kernel rounds their sum to "
            "the dtype it reads `routed` in"
        )
        assert routed.shape == residual.shape
        if shared.ndim == 3:
            assert shared.shape == (2, *residual.shape) and shared.dtype == torch.bfloat16
            assert prefill_sms == 0
        else:
            assert shared.shape == residual.shape
        assert routed.is_contiguous() and shared.is_contiguous(), (
            "each is a contiguous row range: the kernel indexes it by row"
        )
        for name, weight in (
            ("shared_weight", shared_weight),
            ("norm_weight", norm_weight),
            ("next_weight", next_weight),
            ("branch_coeff", branch_coeff),
            ("residual_coeff", residual_coeff),
        ):
            assert weight.dtype == torch.float32, f"{name} is fp32"
            assert weight.shape == (residual.shape[-1],) and weight.is_contiguous(), (
                f"{name} is a contiguous [H]: the kernel reads it as adjacent elements"
            )


ergo_prenorm = ErgoPrenorm()
ergo_gated_residual = ErgoGatedResidual()
ergo_gated_residual_for_experts = ErgoGatedResidualForExperts()
ergo_feed_forward_join = ErgoFeedForwardJoin()
