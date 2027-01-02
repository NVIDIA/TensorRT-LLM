# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-token KDA decode on the live conv and recurrent-state pools (CuTe DSL ``KdaDecodeT1``)."""

from typing import Dict

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ... import fgs
from ...kernels.kda.fused_decode import kda_decode_t1, unsupported
from ..gemm import k3_cute_gemm

#: Kimi K3's KDA heads and head width at attention DP (every rank runs all heads).
HEADS, HEAD_DIM = 96, 128
#: Output width of the o_proj GEMM that reads the core's output.
O_PROJ_N = 7168
#: Rows of the persistent, head-ordered chained core: one wave of PERSISTENT_CTAS_PER_SM CTAs per SM, which leaves
#: one o_proj CTA room on each SM, with the FIRST_HEADS heads the qkvg GEMM publishes first taken first.
PERSISTENT_ROWS = (9, 16)
PERSISTENT_CTAS_PER_SM = 4
FIRST_HEADS = 70
#: Rows where every head ends in the last wave: the software input check and 16-byte stores measure faster than
#: TMA report_valid loads and TMA stores.
SW_CHECK_ROWS = (32, 64)

_head_orders: Dict[tuple, torch.Tensor] = {}


def _head_order(heads: int, split: int, device: torch.device) -> torch.Tensor:
    """int32 [heads]: the head of each core group position. Heads ``[0, FIRST_HEADS)`` then the rest, each part
    interleaved over ``split`` equal head ranges (``h mod (heads / split)`` major). Built on the first (eager)
    call."""
    key = (heads, FIRST_HEADS, split, str(device))
    if key not in _head_orders:
        span = heads // split
        order = [
            h
            for part in (range(FIRST_HEADS), range(FIRST_HEADS, heads))
            for h in sorted(part, key=lambda h: (h % span, h // span))
        ]
        _head_orders[key] = torch.tensor(order, dtype=torch.int32, device=device)
    return _head_orders[key]


def _o_proj_split(rows: int, heads: int) -> int:
    """Split-K of the o_proj FGS consumer at ``rows``: 1 where the GEMM table runs the ``rubin`` build."""
    entries = k3_cute_gemm.GEMM_TABLE.get((O_PROJ_N, heads * HEAD_DIM))
    if entries is not None and k3_cute_gemm.select(entries, rows)[0] == "rubin":
        return 1
    return next((t[1][2] for t in k3_cute_gemm.FGS_TACTICS if rows <= t[0]), 3)


def _fgs_build(
    rows: int, output: torch.Tensor, producer: bool, consumer: bool
) -> Dict[str, object]:
    """The kernel build for ``rows``: the sync form, and the persistent grid for the chained core."""
    tma = not SW_CHECK_ROWS[0] <= rows <= SW_CHECK_ROWS[1]
    build: Dict[str, object] = {}
    if producer:
        build.update(fgs_producer=True, fgs_tma_store=tma)
    if consumer:
        build.update(
            fgs_consumer=True, fgs_input_check="tma" if tma else "sw", fgs_spin_limit=fgs.SPIN_LIMIT
        )
    if producer and consumer and PERSISTENT_ROWS[0] <= rows <= PERSISTENT_ROWS[1]:
        heads = output.shape[1]
        split = _o_proj_split(rows, heads)
        sms = torch.cuda.get_device_properties(output.device).multi_processor_count
        build.update(
            fgs_head_group=split,
            fgs_head_order=_head_order(heads, split, output.device),
            fgs_smem_carveout=k3_cute_gemm.VSPLITK_CARVEOUT,
            fgs_persistent=True,
            fgs_ctas=PERSISTENT_CTAS_PER_SM * sms,
            fgs_prefetch_next=True,
            max_regs=0,
            fgs_late_gate=True,
        )
    return build


def _cell(why: str, rows: int, producer: bool = False, consumer: bool = False, **spec) -> Cell:
    return Cell(why=why, spec=dict(rows=rows, producer=producer, consumer=consumer, **spec))


class KdaDecode(OpWrapper):
    """Return ``output`` [B, H, 128]: one KDA decode step per row, state and conv window updated in place.

    Row b reads slot ``s = state_indices[b]``: the causal width-4 convolution of ``conv_state[s]`` and the row's raw
    ``x`` (q | k | v), SiLU, L2-normalized q (times ``scale``) and k, the decay
    ``exp(lower_bound * sigmoid(exp(A_log) * (raw_gate + dt_bias)))`` and ``beta = sigmoid(raw_beta)``, the delta rule
    on ``state[s]`` (V-first FP32 ``[H, V, K]``), and the gated RMSNorm
    ``o * rsqrt(mean(o^2) + norm_eps) * norm_weight * sigmoid(output_gate)``. ``conv_state[s]`` then holds the last
    three raw inputs. A negative slot writes zeros and updates nothing.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            _cell(f"{rows} rows: FGS off, and FGS on outside the KDA chain window", rows)
            for rows in (1, 2, 3, 4, 7, 16, 33, 65, 128)
        ),
        *(
            _cell(f"{rows} rows, V2 slot padding of both pools", rows, state_pad=64, conv_pad=4)
            for rows in (1, 16)
        ),
        _cell("negative slots write zeros and leave the pools", 5, negative_slots=True),
        *(
            _cell(
                f"{rows} rows: FGS producer into the persistent buffer ({store} store)",
                rows,
                producer=True,
            )
            for rows, store in ((8, "TMA"), (24, "TMA"), (32, "16-B"), (64, "16-B"))
        ),
        *(
            _cell(
                f"{rows} rows: chained core, {check} input check and {store} store",
                rows,
                producer=True,
                consumer=True,
            )
            for rows, check, store in (
                (8, "TMA", "TMA"),
                (17, "TMA", "TMA"),
                (31, "TMA", "TMA"),
                (32, "software", "16-B"),
                (48, "software", "16-B"),
                (64, "software", "16-B"),
            )
        ),
        *(
            _cell(
                f"{rows} rows: chained persistent core, 4 CTAs per SM, head-ordered groups, late gate",
                rows,
                producer=True,
                consumer=True,
            )
            for rows in (9, 12, 16)
        ),
    )
    note = """
    x is the [B, 3 H 128] q | k | v slice of the qkvg projection (any row stride);
    output_gate the [B, H, 128] view of its gate slice. conv_weight is FP32
    [3, 4, H 128] (pack_conv_weight of the tap-major conv weights). conv_state
    [slots, 3 H 128, 3] BF16 and state [slots, H, 128, 128] FP32 are the live
    pools; their slot stride may carry V2 manager padding. state_indices int32
    [B], unique non-negative slots or -1.

    The default build waits for its producers through PDL. fgs_producer stores
    the output in whole 16-B chunks, -0.0 mapped to +0.0, and releases its
    dependents at entry. fgs_consumer reads x, output_gate, raw_gate and
    raw_beta as fine-grained-sync slots armed with -0.0. The op picks the
    sync form by rows: TMA report_valid loads and TMA stores, or at
    SW_CHECK_ROWS a software poll and 16-B stores. A producer that is also a
    consumer at PERSISTENT_ROWS runs one persistent wave over head groups,
    split as the o_proj split-K. Every build computes the same values;
    results are bit-identical between builds.

    SiLU, sigmoid and exp use fast-math forms; the delta rule and the norm
    accumulate in FP32 in a fixed order. ARCHS lists sm_107 only: the FGS
    builds need TMA report_valid and the tuning is Rubin's.
    """

    def __call__(
        self,
        x: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        raw_gate: torch.Tensor,
        raw_beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state_indices: torch.Tensor,
        state: torch.Tensor,
        output_gate: torch.Tensor,
        norm_weight: torch.Tensor,
        output: torch.Tensor,
        *,
        lower_bound: float,
        norm_eps: float,
        scale: float,
        fgs_producer: bool = False,
        fgs_consumer: bool = False,
    ) -> torch.Tensor:
        return kda_decode_t1(
            x,
            conv_weight,
            conv_state,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_indices,
            state,
            output_gate,
            norm_weight,
            output,
            lower_bound=lower_bound,
            norm_eps=norm_eps,
            scale=scale,
            **_fgs_build(x.shape[0], output, fgs_producer, fgs_consumer),
        )

    def reference(
        self,
        x: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        raw_gate: torch.Tensor,
        raw_beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state_indices: torch.Tensor,
        state: torch.Tensor,
        output_gate: torch.Tensor,
        norm_weight: torch.Tensor,
        output: torch.Tensor,
        *,
        lower_bound: float,
        norm_eps: float,
        scale: float,
        fgs_producer: bool = False,
        fgs_consumer: bool = False,
    ) -> torch.Tensor:
        """FP32 decode into ``output``, pools updated in place; the ``fgs_*`` arguments only schedule."""
        B = x.shape[0]
        heads = x.shape[1] // (3 * HEAD_DIM)
        d = heads * HEAD_DIM
        slots = state_indices.long()
        live = slots >= 0
        out = torch.zeros(B, heads, HEAD_DIM, dtype=torch.float32, device=x.device)
        if live.any():
            rows = live.nonzero().squeeze(1)
            sl = slots[rows]
            window = torch.cat((conv_state[sl].float(), x[rows].float().unsqueeze(-1)), -1)
            weight = conv_weight.float().permute(0, 2, 1).reshape(3 * d, 4)
            acc = (window * weight).sum(-1)
            act = (acc * torch.sigmoid(acc)).view(-1, 3, heads, HEAD_DIM)
            q, k, v = act[:, 0], act[:, 1], act[:, 2]
            q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * scale
            k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            rate = torch.exp(A_log.float())[None, :, None]
            g = raw_gate[rows].float().view(-1, heads, HEAD_DIM) + dt_bias.float().view(
                heads, HEAD_DIM
            )
            decay = torch.exp(lower_bound * torch.sigmoid(rate * g))
            beta = torch.sigmoid(raw_beta[rows].float())
            S = state[sl].float() * decay[:, :, None, :]
            u = (v - (S * k[:, :, None, :]).sum(-1)) * beta[..., None]
            S = S + k[:, :, None, :] * u[..., None]
            o = (S * q[:, :, None, :]).sum(-1)
            y = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + norm_eps) * norm_weight.float()
            out[rows] = y * torch.sigmoid(output_gate[rows].float())
            state[sl] = S.to(state.dtype)
            conv_state[sl] = window[..., 1:].to(conv_state.dtype)
        output.copy_(out.to(output.dtype))
        return output

    def is_valid(
        self,
        x: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        raw_gate: torch.Tensor,
        raw_beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state_indices: torch.Tensor,
        state: torch.Tensor,
        output_gate: torch.Tensor,
        norm_weight: torch.Tensor,
        output: torch.Tensor,
        *,
        lower_bound: float,
        norm_eps: float,
        scale: float,
        fgs_producer: bool = False,
        fgs_consumer: bool = False,
    ) -> None:
        reason = unsupported(
            x,
            conv_weight,
            conv_state,
            raw_gate,
            raw_beta,
            A_log,
            dt_bias,
            state_indices,
            state,
            output_gate,
            norm_weight,
            output,
        )
        assert reason is None, f"unsupported {reason} layout"
        live = [slot for slot in state_indices.tolist() if slot >= 0]
        # Two rows on one slot race on its state and conv window.
        assert len(set(live)) == len(live), "state_indices must name unique slots"
        assert all(slot < min(state.shape[0], conv_state.shape[0]) for slot in live), (
            "state slot out of range"
        )


kda_decode = KdaDecode()
