# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Backbone layers of Praxis-1: zero-centred norms, gated attention, dense and MoE feed-forwards.

Parameter names are the checkpoint key suffixes, so a checkpoint loads with ``strict=True``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..ops.moe import MoEImpl, RoutedExpertBanks, moe_feed_forward, pack_routed_experts
from ..ops.rope import RotaryTable, apply_rope
from ..ops.window_attention import FlexBackend, window_attention
from ..ops.window_layout import WindowLayout


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """``x * scale + shift`` in float32, rounded to the dtype of ``x``."""
    out = x.float() * scale.float() + shift.float()
    return out.to(x.dtype)


class Fp32RMSNorm(nn.Module):
    """Zero-centred RMSNorm (scale ``1 + weight``) that computes in float32."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.normalized_shape = (dim,)
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        weight = 1 + self.weight.float()
        out = F.rms_norm(x.float(), self.normalized_shape, weight=weight, eps=self.eps)
        return out.to(x.dtype)


class ZeroCenteredRMSNorm(nn.Module):
    """Zero-centred RMSNorm in the dtype of the input."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (self.dim,), weight=1 + self.weight, eps=self.eps)


class QKVProjection(nn.Module):
    """Separate bias-free q, k and v projections of the backbone attention."""

    def __init__(self, dim: int, head_dim: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.q_weight = nn.Parameter(torch.empty(num_heads * head_dim, dim))
        self.k_weight = nn.Parameter(torch.empty(num_kv_heads * head_dim, dim))
        self.v_weight = nn.Parameter(torch.empty(num_kv_heads * head_dim, dim))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return (
            F.linear(x, self.q_weight),
            F.linear(x, self.k_weight),
            F.linear(x, self.v_weight),
        )


class GatedAttention(nn.Module):
    """Grouped-query attention over a chunk-causal window with a sigmoid gate per head.

    The order is project, rotate q and k, RMS-normalize q and k per head, attend, gate, project out.
    """

    def __init__(
        self, *, dim: int, head_dim: int, num_kv_heads: int, flex_backend: FlexBackend
    ) -> None:
        super().__init__()
        self.flex_backend = flex_backend
        self.head_dim = head_dim
        self.num_heads = dim // head_dim
        self.in_proj = QKVProjection(dim, head_dim, self.num_heads, num_kv_heads)
        self.gate_proj = nn.Linear(dim, self.num_heads, bias=False)
        self.q_norm = Fp32RMSNorm(head_dim)
        self.k_norm = Fp32RMSNorm(head_dim)
        self.out_proj = nn.Linear(self.num_heads * head_dim, dim)

    def forward(self, x: Tensor, *, rope: Tensor, layout: WindowLayout) -> Tensor:
        """Attend over ``x`` ``[B, N, C]`` with the rotary table ``[B, N, D // 2, 2]``."""
        b, s, _ = x.shape
        q, k, v = self.in_proj(x)
        gate = self.gate_proj(x).sigmoid().permute(0, 2, 1).reshape(b, -1, s, 1)

        def heads(t: Tensor) -> Tensor:
            return t.reshape(b, s, -1, self.head_dim).permute(0, 2, 1, 3)

        q = self.q_norm(apply_rope(heads(q), rope))
        k = self.k_norm(apply_rope(heads(k), rope))
        out = window_attention(q, k, heads(v), layout, flex_backend=self.flex_backend)
        return self.out_proj((out * gate).permute(0, 2, 1, 3).reshape(b, s, -1))


class SwiGLUProjection(nn.Module):
    """The two bias-free input projections of a SwiGLU: ``a`` (activated) and ``b``."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.a_weight = nn.Parameter(torch.empty(hidden, dim))
        self.b_weight = nn.Parameter(torch.empty(hidden, dim))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return F.linear(x, self.a_weight), F.linear(x, self.b_weight)


class SwiGLU(nn.Module):
    """``silu(a(x)) * b(x)``."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.linear = SwiGLUProjection(dim, hidden)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.linear(x)
        return F.silu(a) * b


class SwiGLUFeedForward(nn.Sequential):
    """Dense feed-forward: ``[0]`` is the SwiGLU, ``[1]`` projects out."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__(SwiGLU(dim, hidden), nn.Linear(hidden, dim, bias=False))


class RoutedExperts(nn.Module):
    """Expert banks as stored in the checkpoint: gate|up ``[E, C, 2H]``, down ``[E, H, C]``."""

    def __init__(self, num_experts: int, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate_up_weight = nn.Parameter(torch.empty(num_experts, dim, 2 * hidden))
        self.down_weight = nn.Parameter(torch.empty(num_experts, hidden, dim))


class SharedExpert(nn.Module):
    """The always-on expert, a dense SwiGLU with packed gate|up ``[C, 2H]`` and down ``[H, C]``."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate_up = nn.Parameter(torch.empty(dim, 2 * hidden))
        self.down = nn.Parameter(torch.empty(hidden, dim))


class MoEFeedForward(nn.Module):
    """One shared expert plus the top ``top_k`` of ``num_experts`` routed experts.

    The routing bias ``expert_bias`` is a float32 buffer that keeps its dtype under module casts.
    :meth:`prepare_experts` must run after the weights load (see :func:`pack_routed_experts`).
    """

    # The routed banks in a kernel layout: non-persistent buffers that prepare_experts() registers.
    gate_up_packed: Tensor
    down_packed: Tensor

    def __init__(
        self,
        *,
        dim: int,
        hidden: int,
        num_experts: int,
        top_k: int,
        routed_scaling_factor: float,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.routed_scaling_factor = routed_scaling_factor
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.routed = RoutedExperts(num_experts, dim, hidden)
        self.shared = SharedExpert(dim, hidden)
        self.register_buffer("expert_bias", torch.zeros(num_experts, dtype=torch.float32))
        self._impl: MoEImpl | None = None

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> nn.Module:
        bias = self.expert_bias
        super()._apply(fn, recurse)
        applied = self.expert_bias
        if applied.dtype != bias.dtype:
            # A module dtype cast must not round the routing bias: move the original instead.
            self.expert_bias = (
                torch.empty_like(bias, device=applied.device)
                if bias.is_meta
                else bias.to(applied.device)
            )
        return self

    def prepare_experts(self) -> None:
        """Lay the routed banks out for the MoE implementation; run once after the weights load.

        The torch reference reads the checkpoint layout, so its banks are the parameters. A kernel
        layout is a copy on the GPU, held in the non-persistent buffers ``gate_up_packed`` and
        ``down_packed`` that :meth:`forward` reads: ``buffers()`` counts them, and the state dict
        keeps the checkpoint layout. The routed parameters are then released (left empty): the
        published checkpoints' routed experts take about 51 GB in bf16, and two copies do not fit
        one 96 GB GPU. A released model cannot pack or save its routed experts again; build and
        load it anew instead.
        """
        gate_up, down = self.routed.gate_up_weight, self.routed.down_weight
        if gate_up.numel() == 0 or down.numel() == 0:
            raise RuntimeError(
                "the routed expert banks were released by an earlier prepare_experts(); "
                "build the model and load the checkpoint again"
            )
        experts = pack_routed_experts(gate_up, down, top_k=self.top_k)
        if experts.impl != "torch":
            self.register_buffer("gate_up_packed", experts.gate_up, persistent=False)
            self.register_buffer("down_packed", experts.down, persistent=False)
            for param in (gate_up, down):
                param.data = param.data.new_empty(0)
        self._impl = experts.impl

    @property
    def impl(self) -> MoEImpl | None:
        """The MoE implementation :meth:`forward` runs; None before :meth:`prepare_experts`."""
        return self._impl

    def forward(self, x: Tensor) -> Tensor:
        impl = self._impl
        if impl is None:
            raise RuntimeError("prepare_experts() must run after the weights load")
        if impl == "torch":
            experts = RoutedExpertBanks(impl, self.routed.gate_up_weight, self.routed.down_weight)
        else:
            experts = RoutedExpertBanks(impl, self.gate_up_packed, self.down_packed)
        shape = x.shape
        out = moe_feed_forward(
            x.reshape(-1, shape[-1]),
            router_weight=self.router.weight,
            expert_bias=self.expert_bias,
            experts=experts,
            shared_gate_up=self.shared.gate_up,
            shared_down=self.shared.down,
            top_k=self.top_k,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        return out.reshape(shape)


class TransformerBlock(nn.Module):
    """Pre-norm block: ``x + attn(norm(x) * s)``, then ``x + ffn(norm(x) * s)``.

    ``s = 1 / sqrt(layer)`` is a checkpoint buffer, so it takes the model dtype.
    """

    def __init__(
        self,
        *,
        ffn: nn.Module,
        dim: int,
        head_dim: int,
        num_kv_heads: int,
        layer_index: int,
        flex_backend: FlexBackend,
    ) -> None:
        super().__init__()
        self.register_buffer("s", torch.tensor(1 / (layer_index**0.5)))
        self.ln_in = Fp32RMSNorm(dim)
        self.mha = GatedAttention(
            dim=dim, head_dim=head_dim, num_kv_heads=num_kv_heads, flex_backend=flex_backend
        )
        self.ln_out = Fp32RMSNorm(dim)
        self.ffn = ffn

    def forward(self, x: Tensor, *, rope: Tensor, layout: WindowLayout) -> Tensor:
        x = x + self.mha(self.ln_in(x) * self.s, rope=rope, layout=layout)
        return x + self.ffn(self.ln_out(x) * self.s)


class Transformer(nn.Module):
    """A stack of blocks with a shared rotary table.

    The first ``num_dense`` blocks have a dense feed-forward, the rest a mixture of experts. With
    ``mod_dim`` set, each block first modulates its input with a linear map of the per-token
    conditioning.
    """

    def __init__(
        self,
        *,
        depth: int,
        num_dense: int,
        dim: int,
        head_dim: int,
        num_kv_heads: int,
        dense_hidden: int,
        expert_hidden: int,
        num_experts: int,
        top_k: int,
        routed_scaling_factor: float,
        mod_dim: int | None,
        rope_effective_dim: int,
        rope_base: int,
        rope_table_size: int,
        flex_backend: FlexBackend,
    ) -> None:
        super().__init__()
        self.rope = RotaryTable(
            dim=head_dim,
            effective_dim=rope_effective_dim,
            base=rope_base,
            table_size=rope_table_size,
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(
                ffn=(
                    SwiGLUFeedForward(dim, dense_hidden)
                    if i < num_dense
                    else MoEFeedForward(
                        dim=dim,
                        hidden=expert_hidden,
                        num_experts=num_experts,
                        top_k=top_k,
                        routed_scaling_factor=routed_scaling_factor,
                    )
                ),
                dim=dim,
                head_dim=head_dim,
                num_kv_heads=num_kv_heads,
                layer_index=i + 1,
                flex_backend=flex_backend,
            )
            for i in range(depth)
        )
        self.modulators: nn.ModuleList | None = None
        if mod_dim is not None:
            self.modulators = nn.ModuleList(nn.Linear(mod_dim, 2 * dim) for _ in range(depth))

    def forward(
        self,
        x: Tensor,
        *,
        rope_ids: Tensor,
        layout: WindowLayout,
        x_mod: Tensor | None = None,
        tap_blocks: Sequence[int] = (),
    ) -> tuple[Tensor, list[Tensor]]:
        """Run all blocks on ``x``; return the output and the outputs of ``tap_blocks``.

        Args:
            x: ``[B, N, C]`` tokens in the order of ``layout``.
            rope_ids: ``[B, N]`` int64 rotary positions.
            layout: Layout of the ``N`` tokens.
            x_mod: ``[B, N, mod_dim]`` per-token conditioning of the modulators.
            tap_blocks: Blocks whose outputs to return, in this order.
        """
        rope = self.rope(rope_ids)[:, : x.size(-2)]
        taps: dict[int, Tensor] = {}
        for i, block in enumerate(self.blocks):
            if self.modulators is not None:
                shift, scale = self.modulators[i](x_mod).chunk(2, dim=-1)
                x = modulate(x, shift, 1 + scale)
            x = block(x, rope=rope, layout=layout)
            if i in tap_blocks:
                taps[i] = x
        return x, [taps[i] for i in tap_blocks]
