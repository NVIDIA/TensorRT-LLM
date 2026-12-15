# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ultra MTP candidate convolution and state verification share one history window."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from flashinfer.mamba import selective_state_update as flashinfer_ssu

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modules.mamba.causal_conv1d_triton import (
    causal_conv1d_update as verify_conv1d,
)
from tensorrt_llm._torch.modules.mamba.replay_selective_state_update import (
    replay_selective_state_update,
)
from tensorrt_llm._torch.modules.mamba.selective_state_update import (
    selective_state_update as verify_ssm,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata

_PAD_SLOT_ID = -1


def rounding_seeds(
    bound, num_layers: int, phases: int, device: torch.device
) -> torch.Tensor | None:
    if not bound.stochastic_rounding:
        return None
    # CUDA Graph replays advance PyTorch's CUDA generator. Each rank has a
    # separate seed range, and each layer and writeback phase gets its own draw.
    return torch.randint(
        bound.seed_base,
        bound.seed_base + (1 << 60),
        (num_layers, phases),
        dtype=torch.int64,
        device=device,
    )


def _rounding_args(rand_seed: torch.Tensor | None, philox_rounds: int) -> dict:
    if rand_seed is None:
        return {}
    return {"rand_seed": rand_seed, "philox_rounds": philox_rounds}


class VerifyMamba(OpWrapper):
    """Write candidate conv windows and SSM history without committing rejected tokens."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(why="TEP4 intermediate candidate states", spec=dict(heads=64, width=2, replay=False)),
        Cell(why="DEP4 FP16 stochastic verify", spec=dict(heads=256, width=6, replay=False)),
        Cell(why="TEP4 replay with one accepted token", spec=dict(heads=64, width=6, replay=True)),
    )

    def __call__(
        self,
        xbc: torch.Tensor,
        dt: torch.Tensor,
        layer,
        bound,
        layer_idx: int,
        state_indices: torch.Tensor,
        attn_metadata: AttentionMetadata,
        out: torch.Tensor,
        dims,
        rand_seed: torch.Tensor | None,
    ) -> None:
        """Verify the candidate tokens and record state for the next accepted prefix."""
        batch = state_indices.numel()
        if not batch or xbc.shape[0] % batch:
            raise ValueError("Mamba verification requires equal positive row widths")
        width = xbc.shape[0] // batch
        cache = bound.verify_states[layer_idx]
        intermediate_slots = bound.cm.intermediate_state_indices[:batch]
        xbc = verify_conv1d(
            xbc.reshape(batch, width, dims.conv_r).transpose(1, 2),
            bound.conv[layer_idx],
            layer.conv_w,
            layer.conv_b,
            activation="silu",
            conv_state_indices=state_indices,
            intermediate_conv_window=cache.intermediate_conv_window,
            intermediate_state_indices=intermediate_slots,
            pad_slot_id=_PAD_SLOT_ID,
        ).transpose(1, 2)
        intermediate_ssm = cache.intermediate_ssm
        if rand_seed is not None and intermediate_ssm is not None:
            # FlashInfer's verify kernels require dense channel dimensions.
            xbc = xbc.contiguous()
            # FlashInfer requires dt, D and dt_bias to share a dtype.
            dt = dt.to(layer.D.dtype)
        inner, group_width = dims.d_inner_r, dims.gn_r
        heads, head_dim = dims.heads_r, dims.head_dim_ssm
        groups, state_size = dims.groups_r, dims.ssm_state
        x = xbc[..., :inner].reshape(batch, width, heads, head_dim)
        dt = dt.reshape(batch, width, heads, 1).expand(batch, width, heads, head_dim)
        b = xbc[..., inner : inner + group_width].reshape(batch, width, groups, state_size)
        c = xbc[..., inner + group_width :].reshape(batch, width, groups, state_size)
        out = out.view(batch, width, heads, head_dim)
        state = bound.ssm[layer_idx]
        if intermediate_ssm is None:
            # Replay work items are already packed by generation row. The replay slots
            # can come from a separate pool, even when the recurrent state is shared.
            mm = attn_metadata.mamba_metadata
            nc = attn_metadata.num_contexts
            replay_selective_state_update(
                state,
                cache.old_x,
                cache.old_B,
                cache.old_dt,
                cache.old_dA_cumsum,
                cache.cache_buf_idx,
                cache.prev_num_accepted_tokens,
                x,
                dt,
                layer.A_hd,
                b,
                c,
                out,
                n_writes=mm.replay_n_writes,
                replay_work_items=mm.replay_work_items[:batch],
                state_batch_indices=state_indices,
                replay_batch_indices=mm.replay_state_indices[nc : nc + batch],
                D=layer.D_hd,
                dt_bias=layer.dt_bias_hd,
                dt_softplus=True,
                rand_seed=rand_seed,
                philox_rounds=bound.philox_rounds,
            )
            return

        update = verify_ssm if rand_seed is None else flashinfer_ssu
        update(
            state,
            x,
            dt,
            layer.A_hd,
            b,
            c,
            D=layer.D_hd,
            dt_bias=layer.dt_bias_hd,
            dt_softplus=True,
            state_batch_indices=state_indices,
            pad_slot_id=_PAD_SLOT_ID,
            out=out,
            disable_state_update=True,
            intermediate_states_buffer=intermediate_ssm,
            intermediate_state_indices=intermediate_slots,
            cache_steps=intermediate_ssm.shape[1],
            **_rounding_args(rand_seed, bound.philox_rounds),
        )

    def is_valid(
        self, xbc, dt, layer, bound, layer_idx, state_indices, attn_metadata, out, dims, rand_seed
    ):
        rows, channels = xbc.shape
        batch = state_indices.numel()
        assert batch > 0 and rows % batch == 0 and 2 <= rows // batch <= 6
        assert channels == dims.conv_r == dims.d_inner_r + 2 * dims.gn_r
        assert dt.shape == (rows, dims.heads_r)
        assert out.numel() == rows * dims.d_inner_r
        assert bound.verify_states[layer_idx].intermediate_conv_window.shape[1] >= rows // batch

    def reference(
        self, xbc, dt, layer, bound, layer_idx, state_indices, attn_metadata, out, dims, rand_seed
    ):
        """Compute the candidate outputs and intermediate windows without mutating the pools."""
        batch = state_indices.numel()
        width = xbc.shape[0] // batch
        heads, size, groups = dims.heads_r, dims.head_dim_ssm, dims.groups_r
        cache = bound.verify_states[layer_idx]
        # Padding has no pool entry. Python indexing with -1 would read the
        # last live sequence and propagate its values into the reference.
        live = state_indices != _PAD_SLOT_ID

        def gather_live(pool):
            rows = pool.new_zeros((batch, *pool.shape[1:]))
            rows[live] = pool[state_indices[live].long()]
            return rows

        conv = gather_live(bound.conv[layer_idx])
        raw = xbc.reshape(batch, width, -1)
        sequence = torch.cat((conv, raw.transpose(1, 2)), dim=-1)
        windows = sequence.unfold(-1, 4, 1).transpose(1, 2)
        # The update kernel multiplies BF16 taps before adding them to its
        # FP32 accumulator. Widening the operands changes the recurrent input.
        filtered = torch.zeros_like(windows[..., 0], dtype=torch.float32)
        if layer.conv_b is not None:
            filtered += layer.conv_b.float()
        for tap in range(4):
            filtered += windows[..., tap] * layer.conv_w[:, tap]
        x, b, c = (
            (filtered / (1 + torch.exp(-filtered)))
            .to(xbc.dtype)
            .float()
            .split([dims.d_inner_r, dims.gn_r, dims.gn_r], dim=-1)
        )
        x = x.view(batch, width, heads, size)
        b = b.view(batch, width, groups, -1)
        c = c.view(batch, width, groups, -1)
        steps = torch.nn.functional.softplus(
            dt.float().view(batch, width, heads) + layer.dt_bias.float()
        )

        def advance(state, x, b, delta):
            decay = torch.exp(delta * layer.A.float())
            increment = (x * delta[..., None])[..., None]
            return state * decay[..., None, None] + increment * b.repeat_interleave(
                heads // groups, dim=-2
            ).unsqueeze(-2)

        state = gather_live(bound.ssm[layer_idx]).float()
        if cache.intermediate_ssm is None:
            mm = attn_metadata.mamba_metadata
            nc = attn_metadata.num_contexts
            for row, slot in enumerate(mm.replay_state_indices[nc : nc + batch].tolist()):
                if not live[row] or slot == _PAD_SLOT_ID:
                    continue
                buf = int(cache.cache_buf_idx[slot])
                for pos in range(int(cache.prev_num_accepted_tokens[slot])):
                    state[row] = advance(
                        state[row],
                        cache.old_x[slot, buf, pos].float(),
                        cache.old_B[slot, buf, pos].float(),
                        cache.old_dt[slot, buf, :, pos],
                    )
        candidates, outputs = [], []
        for pos in range(width):
            state = advance(state, x[:, pos], b[:, pos], steps[:, pos])
            candidates.append(state)
            readout = c[:, pos].repeat_interleave(heads // groups, dim=1)
            outputs.append((state * readout.unsqueeze(2)).sum(-1) + x[:, pos] * layer.D_hd)
        result = torch.stack(outputs, dim=1)
        history = windows[..., 1:].contiguous()
        states = torch.stack(candidates, dim=1)
        result[~live] = 0
        history[~live] = 0
        states[~live] = 0
        return result.reshape_as(out).to(out.dtype), history, states


verify_mamba = VerifyMamba()
