# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""H3's text-only Qwen3-VL encoder on a tensor-parallel subgroup."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.activation.swiglu import swiglu
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.logger import logger

from ..components.linear import Linear, TensorParallelSubgroup, TensorParallelSum, shard_bounds
from ..h3_pipeline.ops.text_attention import text_causal_attention
from ..h3_pipeline.ops.text_qk_norm_rope import text_qk_norm_rope
from ..packing import MINIMAX_H3_TEXT_ENCODER_LAYER

_TEXT_ENCODER_GRAPH_BUCKETS = (64, 128, 256, 512)


def _select_graph_bucket(seq_len: int) -> int | None:
    for bucket in _TEXT_ENCODER_GRAPH_BUCKETS:
        if seq_len <= bucket:
            return bucket
    return None


def _reduce_inplace(tensor: torch.Tensor, reduce: TensorParallelSum | None) -> torch.Tensor:
    """Reduce a freshly allocated contiguous projection output in place when backed by a PG."""
    if reduce is None:
        return tensor
    pg = reduce.process_group
    if pg is not None and tensor.is_contiguous():
        dist.all_reduce(tensor, group=pg)
        return tensor
    return reduce(tensor)


def _norm(x, residual, weight, eps):
    if IS_FLASHINFER_AVAILABLE:
        if residual is None:
            return flashinfer_rmsnorm(x, weight, eps), x
        return flashinfer_fused_add_rmsnorm(x, residual, weight, eps)
    total = x.float() if residual is None else x.float() + residual.float()
    normalized = total * torch.rsqrt(total.square().mean(dim=-1, keepdim=True) + eps)
    return weight * normalized.to(x.dtype), total.to(x.dtype)


def _rope_scaling(config, rope, rotary_dim, theta):
    if rope.get("rope_type") != "yarn":
        return 1.0, 0.0, 0.0, 1.0

    max_pos = rope.get("original_max_position_embeddings", config.max_position_embeddings)
    factor = (
        config.max_position_embeddings / max_pos
        if "original_max_position_embeddings" in rope
        else rope.get("factor", 1.0)
    )

    def correction_dim(rotations):
        return rotary_dim * math.log(max_pos / (rotations * 2 * math.pi)) / (2 * math.log(theta))

    low = correction_dim(rope.get("beta_fast") or 32)
    high = correction_dim(rope.get("beta_slow") or 1)
    if rope.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, rotary_dim - 1)
    attention_factor = rope.get("attention_factor")
    if attention_factor is None:

        def mscale(value):
            return 1.0 + 0.1 * value * math.log(factor) if factor > 1 else 1.0

        scale, all_dim = rope.get("mscale"), rope.get("mscale_all_dim")
        attention_factor = mscale(scale) / mscale(all_dim) if scale and all_dim else mscale(1)
    return factor, low, high, attention_factor


class _TextBlock(nn.Module):
    def __init__(self, config, mapping, device):
        super().__init__()
        size, rank = mapping.tp_size, mapping.tp_rank
        hidden = config.hidden_size
        n_q, n_kv = config.num_attention_heads, config.num_key_value_heads
        if n_q < 1 or n_q % size:
            raise ValueError(
                f"num_attention_heads ({n_q}) must be positive and divisible by text_encoder_tp_size ({size})."
            )
        if n_kv < 1 or (n_kv % size and size % n_kv):
            raise ValueError(
                f"num_key_value_heads ({n_kv}) and text_encoder_tp_size ({size}) must be positive "
                "and one must divide the other."
            )
        self.dim = getattr(config, "head_dim", None) or hidden // n_q
        self.n_q = n_q // size
        self.n_kv = max(1, n_kv // size)
        self.eps = config.rms_norm_eps
        theta = getattr(config, "rope_theta", None)
        if theta is None:
            params = getattr(config, "rope_parameters", None)
            theta = params.get("rope_theta") if isinstance(params, dict) else None
        self.theta = float(theta) if theta is not None else 10000.0
        self.rotary_dim = int(self.dim * getattr(config, "partial_rotary_factor", 1.0))
        rope = (
            getattr(config, "rope_scaling", None) or getattr(config, "rope_parameters", None) or {}
        )
        self.rope_factor, self.rope_low, self.rope_high, self.rope_attention_factor = _rope_scaling(
            config, rope, self.rotary_dim, self.theta
        )
        self.q_width, self.kv_width = self.n_q * self.dim, self.n_kv * self.dim
        self.q_start = rank * self.q_width
        # When TP exceeds the KV head count, consecutive ranks share one KV head.
        self.kv_start = rank * n_kv // size * self.dim
        self.ff_slice = slice(*shard_bounds(config.intermediate_size, size, rank))
        local_ffn = self.ff_slice.stop - self.ff_slice.start
        attn_bias = bool(getattr(config, "attention_bias", False))
        mlp_bias = bool(getattr(config, "mlp_bias", False))

        def projection(in_features, out_features, bias):
            return Linear(in_features, out_features, bias=bias, dtype=torch.bfloat16).to(device)

        self.qkv_proj = projection(hidden, self.q_width + 2 * self.kv_width, attn_bias)
        self.o_proj = projection(self.q_width, hidden, attn_bias and rank == 0)
        self.gate_up_proj = projection(hidden, 2 * local_ffn, mlp_bias)
        self.down_proj = projection(local_ffn, hidden, mlp_bias and rank == 0)

        def gain(width):
            return nn.Parameter(
                torch.ones(width, device=device, dtype=torch.bfloat16), requires_grad=False
            )

        self.input_norm = gain(hidden)
        self.q_norm = gain(self.dim)
        self.k_norm = gain(self.dim)
        self.post_attn_norm = gain(hidden)

    def forward(self, x, residual, positions, offsets, reduce):
        x, residual = _norm(x, residual, self.input_norm, self.eps)
        qkv = text_qk_norm_rope(
            F.linear(x, self.qkv_proj.weight, self.qkv_proj.bias),
            self.q_norm,
            self.k_norm,
            positions,
            num_heads_q=self.n_q,
            num_heads_kv=self.n_kv,
            head_dim=self.dim,
            rotary_dim=self.rotary_dim,
            eps=self.eps,
            base=self.theta,
            factor=self.rope_factor,
            low=self.rope_low,
            high=self.rope_high,
            attention_factor=self.rope_attention_factor,
        )
        seq_len = x.shape[0]
        q_raw, k_raw, v_raw = qkv.split((self.q_width, self.kv_width, self.kv_width), dim=-1)
        q = q_raw.reshape(seq_len, self.n_q, self.dim).contiguous()
        k = k_raw.reshape(seq_len, self.n_kv, self.dim).contiguous()
        v = v_raw.reshape(seq_len, self.n_kv, self.dim).contiguous()
        x = F.linear(
            text_causal_attention(q, k, v, offsets).flatten(1),
            self.o_proj.weight,
            self.o_proj.bias,
        )
        x = _reduce_inplace(x, reduce)
        x, residual = _norm(x, residual, self.post_attn_norm, self.eps)
        gate_up = F.linear(x, self.gate_up_proj.weight, self.gate_up_proj.bias)
        x = F.linear(swiglu(gate_up), self.down_proj.weight, self.down_proj.bias)
        x = _reduce_inplace(x, reduce)
        return x, residual

    def load_weights(self, weights, prefix):
        def get(key):
            return weights[prefix + key]

        q_rows = slice(self.q_start, self.q_start + self.q_width)
        kv_rows = slice(self.kv_start, self.kv_start + self.kv_width)
        for suffix in ("weight", "bias"):
            qkv = getattr(self.qkv_proj, suffix)
            if qkv is not None:
                for target, name, rows in zip(
                    qkv.split((self.q_width, self.kv_width, self.kv_width)),
                    ("q", "k", "v"),
                    (q_rows, kv_rows, kv_rows),
                    strict=True,
                ):
                    target.copy_(get(f"self_attn.{name}_proj.{suffix}")[rows])
            gate_up = getattr(self.gate_up_proj, suffix)
            if gate_up is not None:
                for target, name in zip(gate_up.chunk(2), ("gate", "up"), strict=True):
                    target.copy_(get(f"mlp.{name}_proj.{suffix}")[self.ff_slice])
        self.o_proj.weight.copy_(get("self_attn.o_proj.weight")[:, q_rows])
        self.down_proj.weight.copy_(get("mlp.down_proj.weight")[:, self.ff_slice])
        for module, name in ((self.o_proj, "self_attn.o_proj"), (self.down_proj, "mlp.down_proj")):
            if module.bias is not None:
                module.bias.copy_(get(name + ".bias")[:])
        self.input_norm.copy_(get("input_layernorm.weight")[:])
        self.q_norm.copy_(get("self_attn.q_norm.weight")[:])
        self.k_norm.copy_(get("self_attn.k_norm.weight")[:])
        self.post_attn_norm.copy_(get("post_attention_layernorm.weight")[:])


class MiniMaxH3TensorParallelTextEncoder(nn.Module):
    """Encode one prompt through the first target_layer Qwen3-VL text blocks."""

    def __init__(
        self,
        text_config: Any,
        mapping: TensorParallelSubgroup,
        device: torch.device,
        *,
        target_layer: int = MINIMAX_H3_TEXT_ENCODER_LAYER,
        max_num_tokens: int | None = None,
    ) -> None:
        super().__init__()
        if text_config.num_hidden_layers <= target_layer:
            raise ValueError(
                "MiniMax-H3 requires the unnormalized hidden state after Qwen3-VL "
                f"layer {target_layer}, but the encoder has {text_config.num_hidden_layers} layers."
            )
        self.target_layer = target_layer
        self.mapping = mapping
        self.device = device
        self.dtype = torch.bfloat16
        self.vocab_size = text_config.vocab_size
        local_vocab = math.ceil(self.vocab_size / mapping.tp_size)
        self.vocab_start = mapping.tp_rank * local_vocab
        self.vocab_stop = min(self.vocab_start + local_vocab, self.vocab_size)
        self.embedding = nn.Parameter(
            torch.empty(local_vocab, text_config.hidden_size, dtype=self.dtype, device=device),
            requires_grad=False,
        )
        self.reduce = TensorParallelSum(mapping, strategy=AllReduceStrategy.NCCL, dtype=self.dtype)
        self.layers = nn.ModuleList(
            _TextBlock(text_config, mapping, device) for _ in range(target_layer)
        )
        self._use_cuda_graph = torch.device(device).type == "cuda"
        self._graphs: dict[
            int,
            tuple[
                torch.cuda.CUDAGraph,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ],
        ] = {}
        self._graph_pool: Any = None
        self._graph_stream: torch.cuda.Stream | None = None
        self._graph_weight_ptr: int | None = None
        self.eval()

    def set_cuda_graph_enabled(self, enabled: bool) -> None:
        self._use_cuda_graph = bool(enabled)
        if not self._use_cuda_graph:
            self.cleanup()

    def cleanup(self) -> None:
        """Release captured bucketed text-encoder CUDA graphs and private pool."""
        self._graphs.clear()
        self._graph_pool = None
        self._graph_stream = None
        self._graph_weight_ptr = None

    @classmethod
    def from_pretrained_config(
        cls,
        checkpoint_dir: str | Path,
        mapping: TensorParallelSubgroup,
        device: torch.device,
        *,
        target_layer: int = MINIMAX_H3_TEXT_ENCODER_LAYER,
    ) -> MiniMaxH3TensorParallelTextEncoder:
        config = AutoConfig.from_pretrained(checkpoint_dir, subfolder="text_encoder")
        if not hasattr(config, "text_config"):
            raise ValueError("MiniMax-H3 text_encoder config must contain text_config.")
        return cls(config.text_config, mapping, device, target_layer=target_layer)

    @torch.no_grad()
    def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
        weights = {
            key.removeprefix("model.").removeprefix("language_model."): value
            for key, value in weights.items()
        }
        rows = weights["embed_tokens.weight"][self.vocab_start : self.vocab_stop]
        self.embedding[: len(rows)].copy_(rows)
        self.embedding[len(rows) :].zero_()
        for i, layer in enumerate(self.layers):
            layer.load_weights(weights, f"layers.{i}.")

    def _forward_layers(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        if self.mapping.tp_size == 1:
            x = F.embedding(input_ids, self.embedding)
            reduce = None
        else:
            valid = (input_ids >= self.vocab_start) & (input_ids < self.vocab_stop)
            ids = (input_ids - self.vocab_start).masked_fill(~valid, 0)
            x = F.embedding(ids, self.embedding).masked_fill_(~valid.unsqueeze(-1), 0)
            x = _reduce_inplace(x, self.reduce)
            reduce = self.reduce
        residual = None
        for block in self.layers:
            x, residual = block(x, residual, positions, offsets, reduce)
        if residual is not None:
            x = x + residual
        return x

    def _encode_cuda_graph(
        self,
        input_ids: torch.Tensor,
        seq_len: int,
        bucket: int,
        device: torch.device,
    ) -> torch.Tensor:
        weight_ptr = self.embedding.data_ptr()
        if self._graph_weight_ptr is not None and self._graph_weight_ptr != weight_ptr:
            self.cleanup()

        entry = self._graphs.get(bucket)
        if entry is None:
            if self._graph_pool is None:
                self._graph_pool = torch.cuda.graph_pool_handle()
            if self._graph_stream is None or self._graph_stream.device != device:
                self._graph_stream = torch.cuda.Stream(device=device)
            static_ids = torch.zeros(bucket, dtype=torch.long, device=device)
            static_ids[:seq_len].copy_(input_ids)
            offsets = torch.tensor([0, bucket], device=device, dtype=torch.int32)
            positions = torch.arange(bucket, device=device, dtype=torch.int32)

            capture_stream = self._graph_stream
            capture_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    _ = self._forward_layers(static_ids, positions, offsets)
            torch.cuda.current_stream(device).wait_stream(capture_stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._graph_pool, stream=capture_stream):
                static_out = self._forward_layers(static_ids, positions, offsets)

            entry = (graph, static_ids, static_out, positions, offsets)
            self._graphs[bucket] = entry
            self._graph_weight_ptr = weight_ptr

        graph, static_ids, static_out, _positions, _offsets = entry
        static_ids[:seq_len].copy_(input_ids)
        if seq_len < bucket:
            static_ids[seq_len:].zero_()
        graph.replay()
        return static_out[:seq_len].clone().unsqueeze(0)

    @torch.inference_mode()
    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        device = self.embedding.device
        input_ids = input_ids.reshape(-1).to(device=device, dtype=torch.long)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        seq_len = int(input_ids.numel())
        bucket = _select_graph_bucket(seq_len) if seq_len > 0 else None
        if (
            device.type == "cuda"
            and self._use_cuda_graph
            and bucket is not None
            and not torch.is_grad_enabled()
        ):
            try:
                return self._encode_cuda_graph(input_ids, seq_len, bucket, device)
            except Exception as exc:
                logger.warning(
                    "MiniMax-H3 text encoder CUDA graph failed (tp_size=%d, bucket=%d); "
                    "falling back to eager execution: %s",
                    self.mapping.tp_size,
                    bucket,
                    exc,
                )
                self.set_cuda_graph_enabled(False)
        offsets = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        positions = torch.arange(seq_len, device=device, dtype=torch.int32)
        return self._forward_layers(input_ids, positions, offsets).unsqueeze(0)
