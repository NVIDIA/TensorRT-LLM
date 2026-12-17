# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for the fused gdp_conv_replay speculative decode kernel."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modules.nemotron_shortcut.gdp_replay_state import get_gdp_replay_kernels

_ENABLE_PDL = bool(get_env_enable_pdl())


def _resolve_gdp_replay_op():
    try:
        gdp_op, _ = get_gdp_replay_kernels()
        return gdp_op
    except ImportError:
        return None


_GDP_OP = _resolve_gdp_replay_op()


def _l2_normalize(x: torch.Tensor) -> torch.Tensor:
    val = x.float()
    return val * torch.rsqrt(val.square().sum(-1, keepdim=True) + 1e-6)


class GdpReplayDecode(OpWrapper):
    """Fused conv + gate + replay recurrence + gated RMSNorm decode op."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="MTP speculative replay decode with active and inactive (-1) slots",
            spec=dict(batch=2, tokens=3, heads=4),
        ),
    )

    def __call__(
        self,
        conv_in: torch.Tensor,
        ab: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_ring: torch.Tensor,
        gate_params: torch.Tensor,
        checkpoint: torch.Tensor,
        k_ring: torch.Tensor,
        u_ring: torch.Tensor,
        g_ring: torch.Tensor,
        slots: torch.Tensor,
        base: torch.Tensor,
        hist_len: torch.Tensor,
        ring_bank: torch.Tensor,
        valid_len: torch.Tensor,
        rand_seed: torch.Tensor | None,
        scale: float,
        flush_min: int,
        workspace: torch.Tensor,
        z: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        lower_bound: float | None,
        out: torch.Tensor,
        launch_dependents: bool = True,
    ) -> torch.Tensor:
        assert _GDP_OP is not None, "gdp_conv_replay_kernels is not available"
        _GDP_OP.gdp_conv_replay(
            conv_in,
            ab,
            conv_weight,
            conv_ring,
            slots,
            gate_params,
            checkpoint,
            k_ring,
            u_ring,
            g_ring,
            slots,
            base,
            hist_len,
            valid_len,
            rand_seed,
            scale=float(scale),
            flush_min=int(flush_min),
            stochastic_rounding=None,
            out=out,
            zero_inactive_out=True,
            hist_bank=ring_bank,
            enable_pdl=_ENABLE_PDL,
            workspace=workspace,
            gated_norm=(z, norm_weight, float(eps)),
            launch_dependents=bool(launch_dependents),
            lower_bound=lower_bound,
        )
        return out

    def reference(
        self,
        conv_in: torch.Tensor,
        ab: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_ring: torch.Tensor,
        gate_params: torch.Tensor,
        checkpoint: torch.Tensor,
        k_ring: torch.Tensor,
        u_ring: torch.Tensor,
        g_ring: torch.Tensor,
        slots: torch.Tensor,
        base: torch.Tensor,
        hist_len: torch.Tensor,
        ring_bank: torch.Tensor,
        valid_len: torch.Tensor,
        rand_seed: torch.Tensor | None,
        scale: float,
        flush_min: int,
        workspace: torch.Tensor,
        z: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        lower_bound: float | None,
        out: torch.Tensor,
        launch_dependents: bool = True,
    ) -> torch.Tensor:
        """Pure PyTorch reference for fresh-history (hist_len == 0) replay decode and zero padding."""
        del k_ring, u_ring, g_ring, ring_bank, rand_seed, flush_min, workspace, launch_dependents
        batch, tokens, heads, dv = out.shape
        dk = checkpoint.shape[-1]
        m = (ab.shape[1] // heads) - 1
        v_width = m * heads * dv
        k_width = m * heads * dk
        a_log, dt_bias = gate_params[0].float(), gate_params[1].float()
        out.zero_()
        for r in range(batch):
            slot = int(slots[r].item())
            n_valid = int(valid_len[r].item())
            if slot < 0 or n_valid <= 0:
                continue
            assert int(hist_len[r].item()) == 0, "reference covers zero-history verification steps"
            r_base = int(base[r].item())
            ring_rows = conv_ring.shape[1]
            hist = torch.stack(
                [conv_ring[slot, (r_base + i) % ring_rows].float() for i in range(3)], dim=1
            )
            seq = conv_in[r * tokens : r * tokens + n_valid].float().T
            inp = torch.cat((hist, seq), dim=1)
            conv_y = sum(
                conv_weight[:, tap : tap + 1].float() * inp[:, tap : tap + n_valid]
                for tap in range(4)
            )
            conv_y = F.silu(conv_y).T
            state = checkpoint[slot].float().clone()
            for t in range(n_valid):
                row_idx = r * tokens + t
                row_y = conv_y[t]
                v_t = row_y[:v_width].view(m, heads, dv)
                k_t = row_y[v_width : v_width + k_width].view(m, heads, dk)
                q_t = row_y[v_width + k_width :].view(heads, dk)
                ab_t = ab[row_idx].float()
                beta_t = torch.sigmoid(ab_t[: m * heads]).view(m, heads)
                a_t = ab_t[m * heads :]
                log_alpha = -torch.exp(a_log) * F.softplus(a_t + dt_bias)
                if lower_bound is not None:
                    log_alpha = torch.clamp(log_alpha, min=float(lower_bound))
                state = state * torch.exp(log_alpha)[:, None, None]
                for sub in range(m):
                    key = _l2_normalize(k_t[sub])
                    upd = v_t[sub] - (state * key[:, None]).sum(-1)
                    upd = upd * beta_t[sub][:, None]
                    state = state + upd[:, :, None] * key[:, None]
                query = _l2_normalize(q_t) * float(scale)
                raw_o = (state * query[:, None]).sum(-1)
                z_t = z[row_idx].view(heads, dv).float()
                gated = raw_o * F.silu(z_t)
                inv = torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + float(eps))
                out[r, t] = (gated * inv * norm_weight.view(heads, dv).float()).to(out.dtype)
        return out

    def is_valid(
        self,
        conv_in: torch.Tensor,
        ab: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_ring: torch.Tensor,
        gate_params: torch.Tensor,
        checkpoint: torch.Tensor,
        k_ring: torch.Tensor,
        u_ring: torch.Tensor,
        g_ring: torch.Tensor,
        slots: torch.Tensor,
        base: torch.Tensor,
        hist_len: torch.Tensor,
        ring_bank: torch.Tensor,
        valid_len: torch.Tensor,
        rand_seed: torch.Tensor | None,
        scale: float,
        flush_min: int,
        workspace: torch.Tensor,
        z: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        lower_bound: float | None,
        out: torch.Tensor,
        launch_dependents: bool = True,
    ) -> None:
        del (
            conv_ring,
            k_ring,
            u_ring,
            g_ring,
            base,
            hist_len,
            ring_bank,
            valid_len,
            rand_seed,
            scale,
            workspace,
            launch_dependents,
        )
        assert conv_in.is_cuda and out.is_cuda and out.ndim == 4
        batch, tokens, heads, dv = out.shape
        assert conv_in.shape[0] == batch * tokens and ab.shape[0] == batch * tokens
        assert (
            ab.stride(0) == conv_in.stride(0)
            and ab.stride(1) == 1
            and ab.untyped_storage().data_ptr() == conv_in.untyped_storage().data_ptr()
        )
        assert slots.numel() == batch and z.shape == (batch * tokens, heads * dv)
        assert conv_weight.shape == (conv_in.shape[1], 4)
        assert gate_params.shape == (2, heads) and norm_weight.shape == (heads * dv,)
        assert checkpoint.shape[1] == heads and checkpoint.shape[2] == dv
        assert isinstance(flush_min, int) and not isinstance(flush_min, bool)
        assert eps >= 0.0
        if lower_bound is not None:
            assert lower_bound < 0.0


gdp_replay_decode_op = GdpReplayDecode()

__all__ = ["GdpReplayDecode", "gdp_replay_decode_op"]
