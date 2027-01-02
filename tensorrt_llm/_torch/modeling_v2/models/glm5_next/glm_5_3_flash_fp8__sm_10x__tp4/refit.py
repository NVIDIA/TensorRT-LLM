# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Incremental HF weight updates for the GLM-5.3-Flash block-FP8 target.

Bind the checkpoint projections to views of the resident operands once, including the
individual parts of fused projections. No view of a reusable receive buffer survives a
reload. The executor keeps requests quiescent until all buckets have been finalized.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from .checkpoint import BLOCK, dequantize_block_fp8
from .dims import TEXT_PREFIX, Dims
from .layers.ffn import DenseMlpWeights, GatedWeights, MoeWeights
from .layers.kda import KdaWeights
from .layers.mla import MlaWeights
from .ops.quantization.fp8_head import quantize_head_into
from .ops.quantization.refit import quantize_into
from .weights import VISION_PREFIX, ModelWeights

_FP8 = torch.float8_e4m3fn
_SCALE = "_scale_inv"


@dataclass(slots=True)
class _Operand:
    weight: torch.Tensor
    axis: int | None = None
    scale: torch.Tensor | None = None


class WeightRefit:
    """Write HF buckets to the live TP shard and refresh derived operands at finalization.

    ``draft_head``: the FP8 copy of ``lm_head`` the draft passes read (``ops/quantization/fp8_head``),
    quantized again in place when ``lm_head.weight`` was written."""

    def __init__(
        self,
        weights: ModelWeights,
        dims: Dims,
        lm_head: torch.Tensor,
        draft_head: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        self.dims = dims
        self._lm_head = lm_head
        self._draft_head = draft_head
        self._head_dirty = False
        self._operands: dict[str, _Operand] = {
            TEXT_PREFIX + "embed_tokens.weight": _Operand(weights.embed),
            TEXT_PREFIX + "norm.weight": _Operand(weights.final_norm),
            "lm_head.weight": _Operand(lm_head, 0),
        }
        self._kv_b: dict[str, MlaWeights] = {}
        self._derived: dict[str, KdaWeights | MlaWeights | MoeWeights] = {}
        self._dirty: dict[int, KdaWeights | MlaWeights | MoeWeights] = {}
        self._pending: dict[str, torch.Tensor] = {}
        for i, layer in enumerate(weights.layers):
            p = dims.layer_prefix(i)
            self._operands[p + "input_layernorm.weight"] = _Operand(layer.input_norm)
            self._operands[p + "post_attention_layernorm.weight"] = _Operand(layer.post_norm)
            for site, hc in (("attn", layer.hc_attn), ("ffn", layer.hc_ffn)):
                self._operands[p + f"hc_{site}_fn"] = _Operand(hc.fn)
                self._operands[p + f"hc_{site}_base"] = _Operand(hc.base)
                self._operands[p + f"hc_{site}_scale"] = _Operand(hc.scale)
            self._bind_layer(p, layer.attention, layer.mlp)
        if weights.mtp is not None:
            m = weights.mtp
            p = dims.layer_prefix(dims.mtp_layer)
            self._operands[p + "enorm.weight"] = _Operand(m.enorm)
            self._operands[p + "hnorm.weight"] = _Operand(m.hnorm)
            self._operands[p + "eh_proj.weight"] = _Operand(m.eh_proj, 1)
            self._operands[p + "shared_head.norm.weight"] = _Operand(m.head_norm)
            self._operands[p + "input_layernorm.weight"] = _Operand(m.input_norm)
            self._operands[p + "post_attention_layernorm.weight"] = _Operand(m.post_norm)
            self._bind_layer(p, m.attention, m.mlp)

    def _bind_layer(
        self, prefix: str, attn: KdaWeights | MlaWeights, mlp: DenseMlpWeights | MoeWeights
    ) -> None:
        a = prefix + "self_attn."
        if isinstance(attn, KdaWeights):
            self._bind_kda(a, attn)
            for key in ("q_conv1d", "k_conv1d", "v_conv1d", "o_norm"):
                self._derived[a + key + ".weight"] = attn
        else:
            self._bind_mla(a, attn)
            for key in ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj"):
                self._derived[a + key + ".weight"] = attn
        p = prefix + "mlp."
        if isinstance(mlp, DenseMlpWeights):
            self._bind_gated(p, mlp.mlp)
            return
        self._operands[p + "gate.weight"] = _Operand(mlp.router)
        self._operands[p + "gate.e_score_correction_bias"] = _Operand(mlp.bias)
        for key in ("gate_proj", "up_proj"):
            self._derived[p + "shared_experts." + key + ".weight"] = mlp
        self._bind_gated(p + "shared_experts.", mlp.shared)
        # Routed experts store [up, gate], the reverse of a dense or shared MLP.
        split = self.dims.moe_ep_size == 1
        for i, expert_id in enumerate(self.dims.expert_ids):
            expert = p + f"experts.{expert_id}."
            up, gate = mlp.w31[i].chunk(2)
            up_s, gate_s = mlp.s31[i].chunk(2)
            self._operands[expert + "up_proj.weight"] = _Operand(up, 0 if split else None, up_s)
            self._operands[expert + "gate_proj.weight"] = _Operand(
                gate, 0 if split else None, gate_s
            )
            self._operands[expert + "down_proj.weight"] = _Operand(
                mlp.w2[i], 1 if split else None, mlp.s2[i]
            )

    def _bind_gated(self, p: str, w: GatedWeights) -> None:
        gate, up = w.gate_up.chunk(2)
        gate_s, up_s = w.gate_up_scale.chunk(2)
        self._operands[p + "gate_proj.weight"] = _Operand(gate, 0, gate_s)
        self._operands[p + "up_proj.weight"] = _Operand(up, 0, up_s)
        self._operands[p + "down_proj.weight"] = _Operand(w.down, 1, w.down_scale)

    def _bind_kda(self, p: str, w: KdaWeights) -> None:
        hd = self.dims.kda_head_dim
        for part, qkv, conv in zip("qkv", w.qkv.chunk(3), w.conv.chunk(3)):
            self._operands[p + part + "_proj.weight"] = _Operand(qkv, 0)
            self._operands[p + part + "_conv1d.weight"] = _Operand(conv.unsqueeze(1), 0)
        for i, (part, proj) in enumerate(zip("fg", w.fb_gb.chunk(2))):
            self._operands[p + part + "_a_proj.weight"] = _Operand(w.fa_ga_b[i * hd : (i + 1) * hd])
            self._operands[p + part + "_b_proj.weight"] = _Operand(proj, 0)
        self._operands[p + "b_proj.weight"] = _Operand(
            w.fa_ga_b[2 * hd : 2 * hd + self.dims.kda_heads_local], 0
        )
        self._operands[p + "o_proj.weight"] = _Operand(w.o_proj, 1)
        self._operands[p + "A_log"] = _Operand(w.a_log, 0)
        self._operands[p + "dt_bias"] = _Operand(w.dt_bias, 0)
        self._operands[p + "o_norm.weight"] = _Operand(w.o_norm)

    def _bind_mla(self, p: str, w: MlaWeights) -> None:
        q = self.dims.q_lora
        self._operands[p + "q_a_proj.weight"] = _Operand(
            w.qkv_a[:q], scale=w.qkv_a_scale[: q // BLOCK]
        )
        self._operands[p + "kv_a_proj_with_mqa.weight"] = _Operand(
            w.qkv_a[q:], scale=w.qkv_a_scale[q // BLOCK :]
        )
        self._operands[p + "q_b_proj.weight"] = _Operand(w.full.q_b, scale=w.full.q_b_scale)
        self._operands[p + "o_proj.weight"] = _Operand(w.full.o, scale=w.full.o_scale)
        self._kv_b[p + "kv_b_proj.weight"] = w
        self._operands[p + "q_a_layernorm.weight"] = _Operand(w.q_norm)
        self._operands[p + "kv_a_layernorm.weight"] = _Operand(w.kv_norm)
        idx = p + "indexer."
        d = self.dims.index_head_dim
        self._operands[idx + "wk.weight"] = _Operand(w.index_kgw[:d])
        self._operands[idx + "index_kpool_compress_gate"] = _Operand(w.index_kgw[d : 2 * d])
        self._operands[idx + "weights_proj.weight"] = _Operand(w.index_kgw[2 * d :])
        self._operands[idx + "wq_b.weight"] = _Operand(w.index_q)
        self._operands[idx + "k_norm.weight"] = _Operand(w.index_k_norm)
        self._operands[idx + "k_norm.bias"] = _Operand(w.index_k_bias)
        self._operands[idx + "index_kpool_compress_ape"] = _Operand(w.index_ape)

    def begin(self) -> None:
        """Discard unpaired tensors left by an aborted transfer.

        A failed transfer may already have written some complete projections.
        Keep their owners dirty until a successful finalize refreshes the copies.
        """
        self._pending.clear()

    def _shard(
        self, name: str, src: torch.Tensor, dst: torch.Tensor, axis: int | None
    ) -> torch.Tensor:
        expected = list(dst.shape)
        if axis is not None:
            expected[axis] *= self.dims.tp_size
        if list(src.shape) != expected:
            raise ValueError(f"{name}: expected {expected}, got {list(src.shape)}")
        if axis is None:
            return src
        width = dst.shape[axis]
        return src.narrow(axis, self.dims.tp_rank * width, width)

    def _copy_kv_b(self, name: str, src: torch.Tensor, w: MlaWeights) -> None:
        d = self.dims
        shape = (d.mla_heads * (d.qk_nope + d.v_head), d.kv_lora)
        if src.shape != shape or src.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"{name}: expected floating point {shape}, got {src.shape} {src.dtype}"
            )
        heads = src.reshape(d.mla_heads, d.qk_nope + d.v_head, d.kv_lora)
        w.full.w_k.copy_(heads[:, : d.qk_nope])
        w.full.w_v_t.copy_(heads[:, d.qk_nope :].transpose(1, 2))

    @torch.inference_mode()
    def load(self, weights: Mapping[str, torch.Tensor], *, partial: bool = True) -> None:
        """Consume one NCCL or IPC bucket with whole HF tensors in arbitrary order."""
        if not partial:
            self.begin()
            missing = (self._operands.keys() | self._kv_b.keys()) - weights.keys()
            if missing:
                raise ValueError(f"Missing GLM-5.3-Flash refit weights: {sorted(missing)[:5]}")
        skip_mtp = self.dims.layer_prefix(self.dims.mtp_layer)
        for key, tensor in weights.items():
            if key.startswith(VISION_PREFIX) or (not self.dims.mtp and key.startswith(skip_mtp)):
                continue
            if key in self._kv_b:
                self._copy_kv_b(key, tensor, self._kv_b[key])
                continue
            name = key.removesuffix(_SCALE)
            op = self._operands.get(name)
            if op is None:
                if self.dims.is_remote_expert(key):
                    continue
                raise ValueError(f"Unrecognized GLM-5.3-Flash refit key {key!r}")
            if key in self._pending:
                raise ValueError(f"Duplicate GLM-5.3-Flash refit tensor {key!r} before pairing")
            if key != name:
                if op.scale is None or tensor.dtype != torch.float32:
                    raise ValueError(f"Unexpected scale {key} of dtype {tensor.dtype}")
                if name in weights:
                    continue
                src_scale = self._shard(key, tensor, op.scale, op.axis)
                src = self._pending.pop(name, None)
                if src is None:
                    self._pending[key] = src_scale.clone()
                    continue
                op.weight.copy_(src)
                op.scale.copy_(src_scale)
            else:
                src = self._shard(name, tensor, op.weight, op.axis)
                if tensor.dtype in (torch.bfloat16, torch.float32):
                    if name + _SCALE in weights or name + _SCALE in self._pending:
                        raise ValueError(f"{name} has both high-precision data and an FP8 scale")
                    if op.scale is not None:
                        quantize_into(src, op.weight, op.scale)
                    else:
                        op.weight.copy_(src)
                elif op.scale is not None and tensor.dtype == _FP8:
                    scale_name = name + _SCALE
                    if scale_name in weights:
                        scale = weights[scale_name]
                        if scale.dtype != torch.float32:
                            raise ValueError(f"{scale_name}: expected FP32, got {scale.dtype}")
                        scales = self._shard(scale_name, scale, op.scale, op.axis)
                    else:
                        scales = self._pending.pop(scale_name, None)
                        if scales is None:
                            self._pending[name] = src.clone()
                            continue
                    op.scale.copy_(scales)
                    op.weight.copy_(src)
                else:
                    raise ValueError(f"Unexpected dtype {tensor.dtype} for {name}")
            owner = self._derived.get(name)
            if owner is not None:
                self._dirty[id(owner)] = owner
            elif name == "lm_head.weight":
                self._head_dirty = True

    @torch.inference_mode()
    def finalize(self) -> None:
        """Refresh copies used by captured forwards after the last bucket."""
        if self._pending:
            incomplete = sorted(self._pending)[:5]
            self._pending.clear()
            raise ValueError(f"Incomplete FP8 refit pairs: {incomplete}")
        for w in self._dirty.values():
            if isinstance(w, KdaWeights):
                w.o_norm_f32.copy_(w.o_norm)
                for taps, transposed, fp32 in zip(w.conv.chunk(3), w.conv_t, w.conv_f32):
                    transposed.copy_(taps.t())
                    fp32.copy_(taps)
            elif isinstance(w, MlaWeights):
                # q_b, w_k and w_v_t are already views. The local output is contiguous.
                rank = self.dims.tp_rank
                w.local.o.copy_(w.full.o.chunk(self.dims.tp_size, 1)[rank])
                w.local.o_scale.copy_(w.full.o_scale.chunk(self.dims.tp_size, 1)[rank])
                w.qkv_a_bf16.copy_(dequantize_block_fp8(w.qkv_a, w.qkv_a_scale))
                w.q_b_bf16.copy_(dequantize_block_fp8(w.local.q_b, w.local.q_b_scale))
                w.o_bf16.copy_(dequantize_block_fp8(w.local.o, w.local.o_scale))
            else:
                for dst, packed in zip(
                    w.shared_decode[:2], (w.shared.gate_up, w.shared.gate_up_scale)
                ):
                    gate, up = packed.chunk(2)
                    first, second = dst.chunk(2)
                    first.copy_(up)
                    second.copy_(gate)
        self._dirty.clear()
        if self._head_dirty and self._draft_head is not None:
            quantize_head_into(self._lm_head, *self._draft_head)
        self._head_dirty = False
