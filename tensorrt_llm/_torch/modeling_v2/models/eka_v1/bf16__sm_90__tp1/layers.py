# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Eager BF16 EKA-1 blocks for packed runtime tokens.

Project each request separately. Different GEMM shapes can change the BF16
rounding, expert choices and greedy continuation of an unrelated request.
"""

import math
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
    from tensorrt_llm._torch.configs.eka_v1 import EkaV1Config
    from tensorrt_llm._torch.model_config import ModelConfig

    from ..cache_manager import EkaHybridCacheManager


def eka_config(model_config: "ModelConfig[EkaV1Config]") -> "EkaV1Config":
    if model_config.pretrained_config is None:
        raise ValueError("EKA-1 requires a pretrained_config")
    return model_config.pretrained_config


def _cache_inputs(
    md: "AttentionMetadata",
) -> tuple["EkaHybridCacheManager", list[int], list[int]]:
    if (
        md.kv_cache_manager is None
        or md.seq_lens is None
        or md.kv_cache_params is None
        or md.kv_cache_params.num_cached_tokens_per_seq is None
    ):
        raise ValueError("EKA-1 requires cache metadata for every request")
    manager = cast("EkaHybridCacheManager", md.kv_cache_manager)
    return manager, md.seq_lens.tolist(), md.kv_cache_params.num_cached_tokens_per_seq


class _RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float, groups: int = 1) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=torch.bfloat16))
        self.eps = eps
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # EKA rounds only after the FP32 scale multiplication.
        values = x.float().unflatten(-1, (self.groups, -1))
        values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return (values.flatten(-2) * self.weight.float()).to(x.dtype)


def _linear(inputs: int, outputs: int) -> nn.Linear:
    return nn.Linear(inputs, outputs, bias=False, dtype=torch.bfloat16)


def _append_pages(
    pool: torch.Tensor, blocks: list[int], rows: torch.Tensor, past: int
) -> torch.Tensor:
    """Append [tokens, latent + rotary] to the layer view and return its valid prefix."""
    size = pool.shape[1]
    end = past + rows.shape[0]
    count = (end + size - 1) // size
    if past < 0 or len(blocks) < count or any(i < 0 or i >= len(pool) for i in blocks[:count]):
        raise ValueError("Invalid EKA attention page table")
    for i in range(past // size, count):
        start = max(past, i * size)
        stop = min(end, (i + 1) * size)
        pool[blocks[i], start - i * size : stop - i * size].copy_(rows[start - past : stop - past])
    if past == 0:
        return rows
    return torch.cat([pool[blocks[i], : end - i * size] for i in range(count)])


class EkaMLA(nn.Module):
    """Store one normalized latent and one rotated key per token."""

    def __init__(self, model_config: "ModelConfig", layer_idx: int) -> None:
        super().__init__()
        cfg = eka_config(model_config)
        self.layer_idx = layer_idx
        self.heads = cfg.num_attention_heads
        self.latent = cfg.kv_lora_rank
        self.rotary = cfg.qk_rope_head_dim
        self.plain = cfg.qk_nope_head_dim
        self.value = cfg.v_head_dim
        self.pre_norm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.linear_q_down_proj = _linear(cfg.hidden_size, cfg.q_lora_rank)
        self.q_layernorm = _RMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps)
        self.linear_q_up_proj = _linear(cfg.q_lora_rank, self.heads * (self.plain + self.rotary))
        self.linear_kv_down_proj = _linear(cfg.hidden_size, self.latent + self.rotary)
        self.kv_layernorm = _RMSNorm(self.latent, cfg.rms_norm_eps)
        self.linear_kv_up_proj = _linear(self.latent, self.heads * (self.plain + self.value))
        self.linear_proj = _linear(self.heads * self.value, cfg.hidden_size)
        rope = cfg.rope_parameters
        self.theta = rope["rope_theta"]
        self.factor = rope["factor"]
        length = rope["original_max_position_embeddings"]
        base = self.rotary / (2 * math.log(self.theta))
        self.low = math.floor(base * math.log(length / (2 * math.pi * rope["beta_fast"])))
        self.high = math.ceil(base * math.log(length / (2 * math.pi * rope["beta_slow"])))
        magnitude = 1.0 + 0.1 * rope["mscale_all_dim"] * math.log(self.factor)
        self.scale = magnitude**2 / math.sqrt(self.plain + self.rotary)

    def rotate(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply EKA YaRN to paired coordinates in [tokens, heads, rotary]."""
        dim = torch.arange(self.rotary // 2, dtype=torch.float32, device=x.device)
        base = self.theta ** (2 * dim / self.rotary)
        # Match HF's CPU FP32 division without rounding a CUDA reciprocal first.
        fraction = ((dim.double() - self.low) / (self.high - self.low)).float()
        mask = 1 - fraction.clamp(0.0, 1.0)
        freqs = (1 / (self.factor * base)) * (1 - mask) + (1 / base) * mask
        angle = torch.outer(positions.flatten().float(), freqs).unsqueeze(1)
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.cat((even * cos - odd * sin, odd * cos + even * sin), dim=-1)

    def _attend(self, query: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        latent, rotary = history.split([self.latent, self.rotary], dim=-1)
        kv = self.linear_kv_up_proj(latent).view(len(history), self.heads, -1)
        key, value = kv.split([self.plain, self.value], dim=-1)
        key = torch.cat((key, rotary[:, None].expand(-1, self.heads, -1)), dim=-1)
        key = key.permute(1, 2, 0).float()
        value = value.transpose(0, 1)
        past = len(history) - len(query)
        # Trimming future columns changes the softmax and BF16 reduction order.
        outputs = []
        for start in range(0, len(query), 2048):
            q = query[start : start + 2048].transpose(0, 1)
            scores = (q.float() @ key).mul_(self.scale)
            if q.shape[1] > 1:
                future = torch.ones(q.shape[1], len(history), device=q.device, dtype=torch.bool)
                scores.masked_fill_(future.triu_(1 + past + start), -torch.inf)
            probs = scores.softmax(dim=-1)
            del scores  # Release the FP32 tile before allocating the BF16 probabilities.
            outputs.append((probs.to(value.dtype) @ value).transpose(0, 1))
            del probs
        return torch.cat(outputs).flatten(1)

    def _project(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.pre_norm(hidden_states)
        query = self.linear_q_up_proj(self.q_layernorm(self.linear_q_down_proj(x)))
        plain, rotary = query.view(len(x), self.heads, -1).split([self.plain, self.rotary], dim=-1)
        query = torch.cat((plain, self.rotate(rotary, position_ids)), dim=-1)
        latent, key = self.linear_kv_down_proj(x).split([self.latent, self.rotary], dim=-1)
        rows = torch.cat(
            (self.kv_layernorm(latent), self.rotate(key[:, None], position_ids)[:, 0]), dim=-1
        )
        return query, rows

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        lora_params: dict | None = None,
    ) -> torch.Tensor:
        """Run attention on packed [tokens, hidden] rows with separate page tables."""
        manager, lengths, past = _cache_inputs(attn_metadata)
        buffers = manager.get_buffers(self.layer_idx)
        if buffers is None or attn_metadata.request_ids is None:
            raise ValueError("EKA-1 requires attention pages and request IDs")
        pool = buffers[:, 0, :, 0, :]
        blocks = manager.get_batch_cache_indices(
            attn_metadata.request_ids, layer_idx=self.layer_idx
        )
        outputs = []
        for hidden, positions, table, offset in zip(
            hidden_states.split(lengths),
            position_ids.flatten().split(lengths),
            blocks,
            past,
            strict=True,
        ):
            q, current = self._project(hidden, positions)
            history = _append_pages(pool, table, current, offset)
            outputs.append(self.linear_proj(self._attend(q, history)))
        return hidden_states + torch.cat(outputs)


class _Expert(nn.Module):
    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.linear_fc1 = _linear(hidden, 2 * intermediate)
        self.linear_fc2 = _linear(intermediate, hidden)

    def forward(self, x: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        gate, up = self.linear_fc1(x).chunk(2, dim=-1)
        activation = F.silu(gate) * up
        if weights is not None:
            activation = (activation.float() * weights[:, None]).to(x.dtype)
        return self.linear_fc2(activation)


class EkaMoE(nn.Module):
    """Route at full width, evaluate experts at latent width, then add the shared path."""

    def __init__(self, model_config: "ModelConfig", layer_idx: int) -> None:
        super().__init__()
        cfg = eka_config(model_config)
        self.layer_idx = layer_idx
        self.top_k = cfg.num_experts_per_tok
        self.scale = cfg.routed_scaling_factor
        self.pre_norm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.router = _linear(cfg.hidden_size, cfg.n_routed_experts)
        self.router_bias = nn.Parameter(torch.zeros(cfg.n_routed_experts, dtype=torch.float32))
        latent = cfg.moe_latent_size
        self.fc1_latent_proj = _linear(cfg.hidden_size, latent)
        self.fc1_latent_norm = _RMSNorm(latent, cfg.rms_norm_eps)
        self.experts = nn.ModuleList(
            _Expert(latent, cfg.moe_intermediate_size) for _ in range(cfg.n_routed_experts)
        )
        self.fc2_latent_norm = _RMSNorm(latent, cfg.rms_norm_eps)
        self.fc2_latent_proj = _linear(latent, cfg.hidden_size)
        self.shared_experts = _Expert(
            cfg.hidden_size, cfg.n_shared_experts * cfg.moe_intermediate_size
        )

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return expert IDs and unbiased FP32 weights in [tokens, top_k] order."""
        scores = F.linear(x.float(), self.router.weight.float()).sigmoid()
        ids = (scores + self.router_bias).topk(self.top_k, dim=-1).indices
        selected = scores.gather(1, ids)
        return ids, selected / (selected.sum(-1, keepdim=True) + 1e-20) * self.scale

    def _forward_request(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = self.pre_norm(hidden_states)
        ids, weights = self.route(x)
        latent = self.fc1_latent_norm(self.fc1_latent_proj(x))
        order = ids.flatten().argsort()
        inputs = latent[order // self.top_k]
        probabilities = weights.flatten()[order]
        outputs = torch.empty_like(inputs)
        counts = torch.bincount(ids.flatten(), minlength=len(self.experts)).tolist()
        offset = 0
        for expert, count in zip(self.experts, counts, strict=True):
            if count:
                span = slice(offset, offset + count)
                outputs[order[span]] = expert(inputs[span], probabilities[span])
                offset += count
        combined = outputs.view(len(x), self.top_k, -1).float().sum(1).to(x.dtype)
        routed = self.fc2_latent_proj(self.fc2_latent_norm(combined))
        shared = self.shared_experts(x)
        return hidden_states + (routed.float() + shared.float()).to(x.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        lora_params: dict | None = None,
    ) -> torch.Tensor:
        """Group expert work within each request in the packed batch."""
        lengths = attn_metadata.seq_lens
        if lengths is None:
            raise ValueError("EKA-1 requires request lengths")
        if len(lengths) == 1:
            return self._forward_request(hidden_states)
        return torch.cat([self._forward_request(x) for x in hidden_states.split(lengths.tolist())])


class EkaMamba2(nn.Module):
    """Run a selective scan with one convolution window and recurrent slot per sequence."""

    def __init__(self, model_config: "ModelConfig", layer_idx: int) -> None:
        super().__init__()
        cfg = eka_config(model_config)
        self.layer_idx = layer_idx
        self.heads = cfg.mamba_num_heads
        self.head_dim = cfg.mamba_head_dim
        self.groups = cfg.n_groups
        self.grouped = self.groups * cfg.ssm_state_size
        self.inner = self.heads * self.head_dim
        self.channels = self.inner + 2 * self.grouped
        self.window = cfg.conv_kernel - 1
        self.chunk_size = cfg.chunk_size
        self.pre_norm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.in_proj = _linear(cfg.hidden_size, self.inner + self.channels + self.heads)
        self.conv1d = nn.Conv1d(
            self.channels,
            self.channels,
            cfg.conv_kernel,
            groups=self.channels,
            dtype=torch.bfloat16,
        )
        self.A = nn.Parameter(-torch.ones(self.heads, dtype=torch.float32))
        self.D = nn.Parameter(torch.ones(self.heads, dtype=torch.bfloat16))
        self.dt_bias = nn.Parameter(torch.zeros(self.heads, dtype=torch.bfloat16))
        self.norm = _RMSNorm(self.inner, 1e-5, self.groups)
        self.out_proj = _linear(self.inner, cfg.hidden_size)

    def _scan(
        self, values: torch.Tensor, dt: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, b, c = values.split([self.inner, self.grouped, self.grouped], dim=-1)
        x = x.view(-1, self.heads, self.head_dim)
        b = b.view(len(x), self.groups, -1).repeat_interleave(self.heads // self.groups, dim=1)
        c = c.view(len(x), self.groups, -1).repeat_interleave(self.heads // self.groups, dim=1)
        delta = F.softplus(dt + self.dt_bias)
        decay = (delta * self.A).exp()
        drive = delta.unsqueeze(-1) * b
        outputs = []
        for i in range(len(x)):
            update = drive[i, :, None, :] * x[i, :, :, None]
            state = (state * decay[i, :, None, None] + update).to(x.dtype)
            outputs.append((state * c[i, :, None, :]).sum(-1) + x[i] * self.D[:, None])
        return torch.stack(outputs, dim=-1).flatten(0, 1), state

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        lora_params: dict | None = None,
    ) -> torch.Tensor:
        """Carry the last unactivated inputs and the BF16 state across decode steps."""
        manager, lengths, history = _cache_inputs(attn_metadata)
        cache = manager.mamba_layer_cache(self.layer_idx)
        if not attn_metadata.mamba_metadata:
            raise ValueError("EKA-1 requires Mamba state indices")
        slots = attn_metadata.mamba_metadata.state_indices[: len(lengths)].long()
        outputs = []
        prompts = attn_metadata.prompt_lens
        if prompts is None:
            raise ValueError("EKA-1 requires the original prompt lengths")
        for hidden, past, prompt, slot in zip(
            hidden_states.split(lengths), history, prompts, slots.split(1), strict=True
        ):
            projected = self.in_proj(self.pre_norm(hidden))
            gate, inputs, times = projected.split([self.inner, self.channels, self.heads], dim=-1)
            if past:
                window = cache.conv.index_select(0, slot)[0]
                # HF pads short prompts and retains that layout for every BF16 reduction.
                if prompt <= self.window:
                    extended = torch.cat((window, inputs.T), dim=1)
                else:
                    extended = torch.cat((window.T, inputs)).T
                state = cache.temporal.index_select(0, slot)[0]
            else:
                extended = F.pad(inputs.T, (self.window, 0))
                state = inputs.new_zeros(cache.temporal.shape[1:])
            cache.conv.index_copy_(0, slot, extended[None, :, -self.window :])
            if past and len(inputs) == 1:
                # EKA decode rounds the four BF16 products before summation.
                values = (extended * self.conv1d.weight[:, 0]).sum(-1) + self.conv1d.bias
                values = values[None]
            else:
                values = self.conv1d(extended).T
            # Bound expanded B and C to one scan chunk, preserving the per-token BF16 state.
            chunks = []
            for block, delta in zip(
                F.silu(values).split(self.chunk_size), times.split(self.chunk_size), strict=True
            ):
                scanned, state = self._scan(block, delta, state)
                chunks.append(scanned)
            cache.temporal.index_copy_(0, slot, state.unsqueeze(0))
            # Match the reference channel-major reduction order in the grouped RMSNorm.
            gated = torch.cat(chunks, dim=1).T * F.silu(gate)
            outputs.append(self.out_proj(self.norm(gated).contiguous()))
        return hidden_states + torch.cat(outputs)


def build_layers(model_config: "ModelConfig") -> nn.ModuleList:
    """Keep global indices for the hybrid cache even on non-attention layers."""
    blocks = {"M": EkaMamba2, "E": EkaMoE, "*": EkaMLA}
    return nn.ModuleList(
        blocks[code](model_config, index)
        for index, code in enumerate(eka_config(model_config).hybrid_override_pattern)
    )
