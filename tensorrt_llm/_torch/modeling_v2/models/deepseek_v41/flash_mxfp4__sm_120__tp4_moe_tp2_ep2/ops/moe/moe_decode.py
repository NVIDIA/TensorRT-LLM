# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE sub-layer's decode ops at 1..128 rows, the two units ``_Layer._ffn`` runs side by side:

* ``dsv4_fused_router_sm12x_moe`` (main stream): the router and this rank's routed experts in two launches, the fused
  router (``csrc/dsv4FusedRouter.cu``) and the persistent fc1 + fc2 kernel (``kernels/moe/routed_decode.py``).
* ``shared_decode_fp8_1x128`` (side stream): this rank's piece of the shared expert in three small Triton launches
  (``kernels/moe/shared_decode.py``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ... import native_ops
from ...kernels.moe.shared_decode import COUNTER_WORDS as SHARED_COUNTER_WORDS
from ...kernels.moe.shared_decode import MAX_TOKENS, shapes_fit, shared_decode_mlp
from .cutlass_w4a8_mxfp4_moe import dequant_mxfp4_prepared
from .dsv4_gate_route import dsv4_gate_route

# ======================================================================================================================
# Router and routed experts
# ======================================================================================================================
# The router and this rank's routed experts at 1..128 rows in two launches: the fused router
# (``csrc/dsv4FusedRouter.cu``: the bf16 router GEMV over 8 K slices and the top-6 sqrt-softplus gate with
# ``gate_forward``'s arithmetic, on the last CTAs to arrive), whose gate CTAs also write the route and the rows' MXFP8
# q0 of FlashInfer's SM12x MXFP8 x MXFP4 decode chain (what its Triton route writes on its decode branch, for this
# rank's window, and the zero fill of the chain's buffer), then the chain's persistent fc1 + clamped SwiGLU + MXFP8 q1 +
# fc2 + routing-weight scatter launch (``kernels/moe/routed_decode.py``, on the experts' storage as
# ``moe_weights.load_routed_experts`` prepares it, read in place). Two kernels that run as one unit, so one op.


MAX_ROWS = 128
ROUTER_COUNTER_WORDS = 3  # the router's arrival, meeting and exit words


# The kernels' counters and scratch memory, one set per GPU, made and zeroed once on first use and kept here. The
# kernels count finished pieces of work in these int32 counters; a launch cannot zero them at its start (its CTAs start
# at different times), so every launch puts its counters back to 0 at its end and the next launch reuses them. The
# shared expert runs on its own stream at the same time as the routed experts, so it has counters of its own.
# Calls of one op on one GPU must therefore run one after another in stream order, as the target's forward runs them
# (one model per GPU, eager steps and graph replays on one stream; the layer joins the shared expert's side stream
# before its next call): two calls running at the same time on independent streams would share the counters.
_ROUTED_SCRATCH: dict = {}
_SHARED_SCRATCH: dict = {}


def _zeros(n: int, device: torch.device) -> torch.Tensor:
    assert not torch.cuda.is_current_stream_capturing(), (
        "the MoE decode ops make their counters on their first (eager) call, before any CUDA graph capture"
    )
    return torch.zeros(n, dtype=torch.int32, device=device)


def routed_scratch(device: torch.device) -> dict:
    """The router + routed-expert op's reused memory on `device`: ``router_counter`` (the router's arrival, meeting
    and exit words), ``sync`` (the fused fc1 + fc2 kernel's counters), ``split_scratch`` / ``split_counters`` (fc1
    split-K)."""
    key = torch.device(device).index
    if key not in _ROUTED_SCRATCH:
        from ...kernels.moe.routed_decode import make_scratch

        _ROUTED_SCRATCH[key] = dict(
            router_counter=_zeros(ROUTER_COUNTER_WORDS, device), **make_scratch(device)
        )
    return _ROUTED_SCRATCH[key]


# The route the router writes and the fused kernel reads lives in memory kept here, not in buffers made per call: the
# fused kernel is still reading it when the op returns (it runs under PDL, and the stack's MoE all-reduce starts before
# it ends), so memory freed at the return could be handed to a later kernel and overwritten while it is being read.
_ROUTE_MEMORY: dict = {}


def route_memory(device: torch.device, local: int, hidden: int) -> tuple:
    """The route's buffer pair on `device`, sized for MAX_ROWS rows of `local` experts and `hidden` columns."""
    key = torch.device(device).index
    if key not in _ROUTE_MEMORY:
        from ...kernels.moe.routed_decode import make_route_memory

        assert not torch.cuda.is_current_stream_capturing(), (
            "the MoE decode ops make their memory on their first (eager) call, before any CUDA graph capture"
        )
        _ROUTE_MEMORY[key] = make_route_memory(MAX_ROWS, local, hidden, 6, device)
    return _ROUTE_MEMORY[key]


def shared_counters(device: torch.device) -> torch.Tensor:
    """The shared expert's split-K tile counters on `device`."""
    key = torch.device(device).index
    if key not in _SHARED_SCRATCH:
        _SHARED_SCRATCH[key] = _zeros(SHARED_COUNTER_WORDS, device)
    return _SHARED_SCRATCH[key]


_ROUTED_GEOMETRY = dict(
    hidden=5120, inter=1152, experts=384, local=192, top_k=6, limit=10.0, scale=1.5
)


def mxfp8_round_trip(t: torch.Tensor) -> torch.Tensor:
    """The chain's activation quantize-dequantize along the last dim, in fp32: E4M3 with one UE8M0 scale per 128
    columns (amax / 448 rounded up to a power of two, amax floored at 1e-4), as the router writes q0 and the fc1
    epilogue writes q1 (FlashInfer's ``GRANK_A``)."""
    g = t.float().unflatten(-1, (-1, 128))
    bits = (g.abs().amax(-1).clamp_min(1e-4) / 448.0).view(torch.int32)
    exp = (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()).clamp(1, 254)
    scale = (exp << 23).view(torch.float32).unsqueeze(-1)
    return ((g / scale).to(torch.float8_e4m3fn).float() * scale).flatten(-2)


def routed_reference(
    x, topk_ids, topk_weights, w31, w31_sf, w2, w2_sf, swiglu_limit, slot_start
) -> torch.Tensor:
    """bf16 `[n, H]`: sum over the picks of this rank's window `[slot_start, slot_start + E)` of
    `w * W2_e mxfp8(act(W31_e mxfp8(x)))`, `act(up | gate) = silu(min(gate, limit)) * clamp(up, -limit, limit)`, the
    weights dequantized exactly, fp64 products, fp32 values between them."""
    local, inter = w31.shape[0], w31.shape[1] // 2
    xq = mxfp8_round_trip(x).double()
    out = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    rel = topk_ids.long() - slot_start
    for e in rel[(rel >= 0) & (rel < local)].unique().tolist():
        tok, slot = (rel == e).nonzero(as_tuple=True)
        h = (xq[tok] @ dequant_mxfp4_prepared(w31[e], w31_sf[e]).double().t()).float()
        up, gate = h[:, :inter], h[:, inter:]
        act = torch.nn.functional.silu(gate.clamp(max=swiglu_limit)) * up.clamp(
            -swiglu_limit, swiglu_limit
        )
        y = mxfp8_round_trip(act).double() @ dequant_mxfp4_prepared(w2[e], w2_sf[e]).double().t()
        out.index_add_(0, tok, y * topk_weights[tok, slot].double().unsqueeze(1))
    return out.to(torch.bfloat16)


class Dsv4FusedRouterSm12xMoe(OpWrapper):
    """`(ids int32 [n, 6], weights fp32 [n, 6], routed bf16 [n, H])` of the MoE input `x` bf16 `[n, 5120]`
    (1 <= n <= 128): router logits `x @ gate_weight^T` (bf16 `[384, 5120]`, fp32 accumulation), `scores =
    sqrt(softplus(logits))`, the six experts of the largest `scores + gate_bias` (fp32 `[384]`, the checkpoint's
    `ffn.gate.bias`) as global ids, their unbiased scores normalized to sum 1 (`+ 1e-20`) times `route_scale`; and
    `routed` this rank's partial sum `sum_k w[t, k] * W2_e(mxfp8(act(W31_e mxfp8(x_t))))` over the picks `e` inside its
    window `[slot_start, slot_start + E)` (other picks contribute nothing), `act(up | gate) = silu(min(gate, limit)) *
    clamp(up, -limit, limit)`, `mxfp8` E4M3 with one UE8M0 scale per 128 columns rounded up, on the experts as
    `moe_weights.load_routed_experts` stores them. The kernels' counters and scratch are this file's
    (`routed_scratch`)."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="one row on EP rank 0: a one-request decode step",
            spec=dict(n=1, slot_start=0, **_ROUTED_GEOMETRY),
        ),
        Cell(
            why="two rows on EP rank 0: one gate CTA routes both",
            spec=dict(n=2, slot_start=0, **_ROUTED_GEOMETRY),
        ),
        Cell(
            why="three rows on EP rank 1 (the upper expert window): the most one gate CTA routes",
            spec=dict(n=3, slot_start=192, **_ROUTED_GEOMETRY),
        ),
        Cell(
            why="eight rows on EP rank 0: eight gate CTAs, one per row",
            spec=dict(n=8, slot_start=0, **_ROUTED_GEOMETRY),
        ),
        Cell(
            why="nine rows on EP rank 1: one row group, nine gate CTAs",
            spec=dict(n=9, slot_start=192, **_ROUTED_GEOMETRY),
        ),
        Cell(
            why="24 rows on EP rank 0: two row groups, twelve gate CTAs of two rows",
            spec=dict(n=24, slot_start=0, **_ROUTED_GEOMETRY),
        ),
        Cell(
            why="64 rows on EP rank 1: two row groups, sixteen gate CTAs of four rows",
            spec=dict(n=64, slot_start=192, **_ROUTED_GEOMETRY),
        ),
        Cell(
            why="a hundred rows on EP rank 0: three row groups, the last partial; thirteen gate CTAs of eight rows",
            spec=dict(n=100, slot_start=0, **_ROUTED_GEOMETRY),
        ),
        Cell(
            why="128 rows on EP rank 1: the largest decode step, three full row groups, sixteen gate CTAs",
            spec=dict(n=128, slot_start=192, **_ROUTED_GEOMETRY),
        ),
    )
    note = (
        "Experts whose biased scores tie within the fp32 logits' rounding may be picked in another order or swapped "
        "for the next one (the test compares the rows without such a near-tie), and fc2 scatter-adds a row's picks "
        "with atomics."
    )

    def __call__(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        route_scale: float,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        swiglu_limit: float,
        slot_start: int,
    ) -> tuple:
        from ...kernels.moe.routed_decode import out_buffers, route_buffers, run_fc12

        m, hidden = x.shape
        local, inter = w31.shape[0], w31.shape[1] // 2
        zeroed, q1, sf1, out = out_buffers(m, 6, local, inter, hidden, x.device)
        ws = routed_scratch(x.device)
        r = route_buffers(x, 6, local, route_memory(x.device, local, hidden))
        ids, weights, _ = native_ops.dsv4_fused_router_route(
            x, gate_weight, gate_bias, ws["router_counter"], route_scale, slot_start, local, r.offsets, r.token_map,
            r.token_weights, r.dst_rows, r.scale_dst_rows, r.q_out, r.scale_out, zeroed,
        )  # fmt: skip
        route = (r.offsets, r.token_map, r.token_weights, r.q_out, r.scale_out)
        run_fc12(
            route,
            w31,
            w31_sf,
            w2,
            w2_sf,
            m,
            q1,
            sf1,
            out,
            swiglu_limit,
            ws["sync"],
            ws["split_scratch"],
            ws["split_counters"],
        )
        return ids, weights, out

    def reference(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        route_scale: float,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        swiglu_limit: float,
        slot_start: int,
    ) -> tuple:
        """fp64 router logits -> `dsv4_gate_route`'s reference (the same routing) -> `routed_reference`."""
        logits = x.double() @ gate_weight.double().t()
        ids, weights = dsv4_gate_route.reference(logits, gate_bias, 6, route_scale)
        routed = routed_reference(x, ids, weights, w31, w31_sf, w2, w2_sf, swiglu_limit, slot_start)
        return ids, weights, routed

    def is_valid(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        route_scale: float,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        swiglu_limit: float,
        slot_start: int,
    ) -> None:
        # Non-zero counters hand work to the wrong CTA.
        assert 1 <= x.shape[0] <= MAX_ROWS
        ws = routed_scratch(x.device)
        rc = ws["router_counter"]
        assert rc.numel() >= ROUTER_COUNTER_WORDS and not bool(rc.any()), (
            "the router's arrival words must be zero"
        )
        assert not bool(ws["sync"].any()) and not bool(ws["split_counters"].any()), (
            "the kernel's control words must be zero"
        )


dsv4_fused_router_sm12x_moe = Dsv4FusedRouterSm12xMoe()


# ======================================================================================================================
# Shared expert
# ======================================================================================================================
# This rank's piece of the shared expert at 1..128 rows (``kernels/moe/shared_decode.py``): three small PDL-chained
# Triton launches (x quantization; gate | up, split over K where the token tile's configuration says so; SwiGLU +
# requantization + down) on the same weights and the same 1x128 activation quantization as ``shared_expert_fp8_1x128``,
# sized to co-reside with the routed experts.


K_BLOCK = 128
# DeepSeek-V4.1-Flash at tp4: hidden 5120, the shared expert's intermediate 2304 split four ways (576 per rank),
# padded to the K block (640), SwiGLU limit 10.
_SHARED_GEOMETRY = dict(hidden=5120, part=576, part_p=640, limit=10.0)


def qdq_rows_1x128(x: torch.Tensor) -> torch.Tensor:
    """Per row and 128 columns: E4M3 with the power-of-two scale `2^ceil(log2(max(amax, 1e-10) / 448))`, dequantized
    (per_token_quant_and_transform's quantization), in fp32."""
    v = x.float().unflatten(-1, (-1, K_BLOCK))
    s = torch.exp2(torch.ceil(torch.log2(v.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0)))
    return ((v / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s).flatten(-2)


class SharedDecodeFp81x128(OpWrapper):
    """`y = W2 qdq(bf16(silu(min(g, limit)) * clamp(u, -limit, limit)))`, `(g | u) = bf16(W13 qdq(x))`, bf16 `[n, H]`
    in and out (1 <= n <= 128), on this rank's piece of the intermediate width: `w13` E4M3 `[2P, H]` the piece's w1
    (gate) rows then its w3 (up) rows, `w2` E4M3 `[H, P]` the same piece as columns, `P` a multiple of 128 (zero rows
    and columns past the real piece add exactly zero); `s13` fp32 `[2P, H/128]` / `s2` fp32 `[H, P/128]` their
    per-row power-of-two scales (``moe_weights.load_shared_expert``). `qdq` is the 1x128 E4M3 quantization with a
    rounded-up power-of-two scale; `limit` the checkpoint's SwiGLU limit (0: unclamped). A split gate | up launch
    counts its tiles in this file's `shared_counters`."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(why="one row: a one-request decode step", spec=dict(n=1, **_SHARED_GEOMETRY)),
        Cell(why="8 rows: the 16-row token tile", spec=dict(n=8, **_SHARED_GEOMETRY)),
        Cell(why="9 rows: the 16-row token tile", spec=dict(n=9, **_SHARED_GEOMETRY)),
        Cell(
            why="32 rows: the 32-row token tile, gate | up split four ways",
            spec=dict(n=32, **_SHARED_GEOMETRY),
        ),
        Cell(
            why="48 rows: the 64-row token tile, partly filled", spec=dict(n=48, **_SHARED_GEOMETRY)
        ),
        Cell(
            why="100 rows: the 128-row token tile, partly filled",
            spec=dict(n=100, **_SHARED_GEOMETRY),
        ),
        Cell(why="128 rows: the largest decode step", spec=dict(n=128, **_SHARED_GEOMETRY)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        limit: float,
    ) -> torch.Tensor:
        return shared_decode_mlp(x, w13, s13, w2, s2, limit, shared_counters(x.device))

    def reference(
        self,
        x: torch.Tensor,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        limit: float,
    ) -> torch.Tensor:
        """fp64 products of the exactly dequantized weights and the quantized activations, rounding where the kernel
        stores (bf16 gate | up, bf16 activation)."""
        p = w2.shape[1]
        w13f = w13.float().double() * s13.double().repeat_interleave(K_BLOCK, dim=1)
        w2f = w2.float().double() * s2.double().repeat_interleave(K_BLOCK, dim=1)
        gu = (qdq_rows_1x128(x).double() @ w13f.t()).float().bfloat16().float()
        gate, up = gu[:, :p], gu[:, p:]
        if limit > 0:
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        h = (F.silu(gate) * up).bfloat16()
        return (qdq_rows_1x128(h).double() @ w2f.t()).to(torch.bfloat16)

    def is_valid(
        self,
        x: torch.Tensor,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        limit: float,
    ) -> None:
        # The token tile holds MAX_TOKENS rows; the kernels read whole 128-column blocks of the piece and dense rows.
        assert x.dtype == torch.bfloat16 and x.dim() == 2 and 0 < x.shape[0] <= MAX_TOKENS
        assert x.stride(1) == 1 and w13.is_contiguous() and w2.is_contiguous()
        p = w2.shape[1]
        h = x.shape[1]
        assert p % K_BLOCK == 0 and w13.shape == (2 * p, h) and w2.shape[0] == h
        # The launch for these rows must cover the shape with whole tiles: a remainder would be dropped or read twice.
        assert shapes_fit(x.shape[0], h, p), (
            f"no whole-tile launch of {x.shape[0]} rows for hidden {h}, piece {p}"
        )
        # The kernels index the scales as dense rows of one fp32 per 128 columns.
        assert s13.dtype == s2.dtype == torch.float32, "per-row fp32 power-of-two scales"
        assert s13.shape == (2 * p, h // K_BLOCK) and s13.stride(1) == 1
        assert s2.shape == (h, p // K_BLOCK) and s2.stride(1) == 1
        counters = shared_counters(x.device)
        assert (
            counters.dtype == torch.int32
            and counters.numel() >= SHARED_COUNTER_WORDS
            and not bool(counters.any())
        )


shared_decode_fp8_1x128 = SharedDecodeFp81x128()
