# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-token KDA decode on the live conv and recurrent-state pools (CuTe DSL ``KdaDecodeT1``)."""

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.kda.fused_decode import kda_decode_t1, unsupported

#: Kimi K3's KDA heads and head width at attention DP (every rank runs all heads).
HEADS, HEAD_DIM = 96, 128
#: Rows of the persistent, head-ordered core build (``fgs_persistent``) and its head group.
PERSISTENT_ROWS = (9, 16)


def _cell(why: str, rows: int, build: str = "default", **spec) -> Cell:
    return Cell(why=why, spec=dict(rows=rows, build=build, **spec))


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
                "producer",
                tma_store=store == "TMA",
            )
            for rows, store in ((8, "TMA"), (24, "TMA"), (32, "16-B"), (64, "16-B"))
        ),
        *(
            _cell(
                f"{rows} rows: chained core, {check} input check and {store} store",
                rows,
                "chain",
                input_check=check,
                tma_store=store == "TMA",
            )
            for rows, check, store in (
                (8, "tma", "TMA"),
                (17, "tma", "TMA"),
                (31, "tma", "TMA"),
                (32, "sw", "16-B"),
                (48, "sw", "16-B"),
                (64, "sw", "16-B"),
            )
        ),
        *(
            _cell(
                f"{rows} rows: chained persistent core, 4 CTAs per SM, head-ordered groups, late gate",
                rows,
                "persistent",
                input_check="tma",
                tma_store=True,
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
    raw_beta as fine-grained-sync slots armed with -0.0: TMA report_valid
    (input_check tma) or a software poll (sw). The persistent build runs one
    wave of fgs_ctas CTAs over head groups in fgs_head_order. Every build
    computes the same values; results are bit-identical between builds.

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
        fgs_input_check: str = "tma",
        fgs_tma_store: bool = False,
        fgs_persistent: bool = False,
        fgs_head_group: Optional[int] = None,
        fgs_head_order: Optional[torch.Tensor] = None,
        fgs_ctas: Optional[int] = None,
        fgs_prefetch_next: bool = False,
        fgs_smem_carveout: Optional[int] = None,
        max_regs: int = 0,
        fgs_late_gate: bool = False,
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
            fgs_producer=fgs_producer,
            fgs_consumer=fgs_consumer,
            fgs_input_check=fgs_input_check,
            fgs_tma_store=fgs_tma_store,
            fgs_persistent=fgs_persistent,
            fgs_head_group=fgs_head_group,
            fgs_head_order=fgs_head_order,
            fgs_ctas=fgs_ctas,
            fgs_prefetch_next=fgs_prefetch_next,
            fgs_smem_carveout=fgs_smem_carveout,
            max_regs=max_regs,
            fgs_late_gate=fgs_late_gate,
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
        fgs_input_check: str = "tma",
        fgs_tma_store: bool = False,
        fgs_persistent: bool = False,
        fgs_head_group: Optional[int] = None,
        fgs_head_order: Optional[torch.Tensor] = None,
        fgs_ctas: Optional[int] = None,
        fgs_prefetch_next: bool = False,
        fgs_smem_carveout: Optional[int] = None,
        max_regs: int = 0,
        fgs_late_gate: bool = False,
    ) -> torch.Tensor:
        """FP32 decode into ``output``, pools updated in place; the ``fgs_*`` and ``max_regs`` arguments only
        schedule."""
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
        fgs_input_check: str = "tma",
        fgs_tma_store: bool = False,
        fgs_persistent: bool = False,
        fgs_head_group: Optional[int] = None,
        fgs_head_order: Optional[torch.Tensor] = None,
        fgs_ctas: Optional[int] = None,
        fgs_prefetch_next: bool = False,
        fgs_smem_carveout: Optional[int] = None,
        max_regs: int = 0,
        fgs_late_gate: bool = False,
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
        if fgs_head_order is not None:
            assert sorted(fgs_head_order.tolist()) == list(range(output.shape[1])), (
                "fgs_head_order must be a permutation of the heads"
            )


kda_decode = KdaDecode()
