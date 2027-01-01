# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-5 projection epilogues, residual update and DEP token layout."""

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..kernels import step5_elementwise_fusions as kernels


def _normalize(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (weight.float() + 1)


def _rotate(x: torch.Tensor, table: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    width = table.size(-1)
    cos, sin = table[positions.long()].float().unsqueeze(1).chunk(2, dim=-1)
    a, b = x[..., :width].chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos, x[..., width:]), dim=-1)


_DEP_CELLS = (
    Cell("one local token", dict(rows=1)),
    Cell("uneven DEP shard", dict(rows=9)),
)


class QkvNormRope(OpWrapper):
    """Normalize and rotate Q/K, then pad heads or store to BF16 HND pages."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("non-contiguous full rotary projection", dict(width=192, paged=False)),
        Cell("partial rotary projection with scratch padding", dict(width=64, paged=False)),
        Cell("single KV head with a clipped page", dict(width=192, paged=True)),
        Cell("single KV head in 192-wide sliding pages", dict(width=64, paged=True)),
    )

    def __call__(
        self,
        proj: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        qkv_out: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        eps: float = 1e-05,
        *,
        write_pad_zero: bool = False,
        paged_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> bool:
        return kernels.triton_qkv_qk_norm_rope_pad(
            proj,
            q_norm_w,
            k_norm_w,
            cos_sin_cache,
            positions,
            qkv_out,
            num_q_heads,
            num_kv_heads,
            eps,
            write_pad_zero=write_pad_zero,
            paged_kv=paged_kv,
        )

    def is_valid(
        self,
        proj: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        qkv_out: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        eps: float = 1e-05,
        *,
        write_pad_zero: bool = False,
        paged_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        if proj.stride(-1) != 1 or qkv_out.stride(-1) != 1 or not positions.is_contiguous():
            raise ValueError("QKV rows and position IDs need unit inner stride")
        if proj.size(1) < (num_q_heads + 2 * num_kv_heads) * 192 or qkv_out.shape != (
            proj.size(0),
            (num_q_heads + 2 * num_kv_heads) * 256,
        ):
            raise ValueError("expected 192 input and 256 output channels per head")

    def reference(
        self,
        proj: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        qkv_out: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        eps: float = 1e-05,
        *,
        write_pad_zero: bool = False,
        paged_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> bool:
        rows = proj.size(0)
        heads = num_q_heads + 2 * num_kv_heads
        q, k, v = (
            proj[:, : heads * 192]
            .reshape(rows, heads, 192)
            .float()
            .split((num_q_heads, num_kv_heads, num_kv_heads), dim=1)
        )

        # The checkpoint rounds normalized heads to BF16 before applying RoPE.
        def transform(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            return _rotate(
                _normalize(x, weight, eps).to(proj.dtype).float(), cos_sin_cache, positions
            )

        result = torch.cat((transform(q, q_norm_w), transform(k, k_norm_w), v), dim=1).to(
            qkv_out.dtype
        )
        dst = qkv_out.view(rows, heads, 256)
        if paged_kv is not None and num_kv_heads == 1 and rows:
            dst[:, :num_q_heads, :192] = result[:, :num_q_heads]
            if write_pad_zero:
                dst[:, :num_q_heads, 192:] = 0
            key, value, pages = paged_kv
            valid = (pages >= 0) & (pages < key.size(0))
            offsets = positions[valid].long() % key.size(2)
            for i, pool in enumerate((key, value)):
                head = result[valid, num_q_heads + i]
                pool[pages[valid].long(), 0, offsets] = F.pad(head, (0, pool.size(-1) - 192))
            return True
        dst[..., :192] = result
        if write_pad_zero or paged_kv is not None:
            dst[..., 192:] = 0
        return False


class GateSlice(OpWrapper):
    """Apply one sigmoid gate per head to the first 192 attention channels."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("one decode row", dict(rows=1)),
        Cell("trim a padded sliding attention head", dict(rows=9)),
    )

    def __call__(
        self,
        attn: torch.Tensor,
        gate_logits: torch.Tensor,
        num_heads: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return kernels.triton_gate_slice_out(attn, gate_logits, num_heads, out)

    def is_valid(
        self,
        attn: torch.Tensor,
        gate_logits: torch.Tensor,
        num_heads: int,
        out: torch.Tensor | None = None,
    ) -> None:
        if attn.shape != (attn.size(0), num_heads * 256) or gate_logits.shape != (
            attn.size(0),
            num_heads,
        ):
            raise ValueError("expected one gate per padded attention head")

    def reference(
        self,
        attn: torch.Tensor,
        gate_logits: torch.Tensor,
        num_heads: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = attn.view(attn.size(0), num_heads, attn.size(1) // num_heads)[..., :192]
        y = (x.float() * gate_logits.float().sigmoid().unsqueeze(-1)).flatten(1).to(attn.dtype)
        return y if out is None else out.copy_(y)


class IndexQkNormRope(OpWrapper):
    """Normalize indexer Q/K and extract the Z view and scaled scores."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("short index rotation in full attention", dict(width=32, rounded=True)),
        Cell("partial index rotation", dict(width=64, rounded=True)),
        Cell("keep FP32 normalization through rotation", dict(width=64, rounded=False)),
    )

    def __call__(
        self,
        proj: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        k_norm_b: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        num_idx_heads: int,
        weight_scale: float = 0.5,
        eps: float = 1e-05,
        *,
        round_norm_bf16: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return kernels.triton_index_qk_norm_rope_weights(
            proj,
            q_norm_w,
            k_norm_w,
            k_norm_b,
            cos_sin_cache,
            positions,
            num_idx_heads,
            weight_scale,
            eps,
            round_norm_bf16=round_norm_bf16,
        )

    def is_valid(
        self,
        proj: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        k_norm_b: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        num_idx_heads: int,
        weight_scale: float = 0.5,
        eps: float = 1e-05,
        *,
        round_norm_bf16: bool = True,
    ) -> None:
        if proj.shape[1] != (num_idx_heads + 2) * 256 + num_idx_heads or proj.stride(1) != 1:
            raise ValueError("expected packed indexer Q, K, Z and scores within each row")

    def reference(
        self,
        proj: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        k_norm_b: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        num_idx_heads: int,
        weight_scale: float = 0.5,
        eps: float = 1e-05,
        *,
        round_norm_bf16: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, z, w = proj.split((num_idx_heads * 256, 256, 256, num_idx_heads), dim=-1)
        q = _normalize(q.unflatten(1, (num_idx_heads, 256)).float(), q_norm_w, eps)
        k = F.layer_norm(k.float(), (256,), k_norm_w.float(), k_norm_b.float(), eps)
        if round_norm_bf16:
            q, k = q.bfloat16().float(), k.bfloat16().float()
        q = _rotate(q, cos_sin_cache, positions)
        k = _rotate(k.unsqueeze(1), cos_sin_cache, positions).squeeze(1)
        return q.to(proj.dtype), k.to(proj.dtype), z, w.float() * weight_scale


class ResidualRmsNorm(OpWrapper):
    """Update the FP32 residual in place and return zero-centred RMSNorm."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("dense residual update", dict(shared=False)),
        Cell("MoE output plus shared expert", dict(shared=True)),
    )

    def __call__(
        self,
        delta: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-05,
        out: torch.Tensor | None = None,
        shared: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return kernels.triton_add_zero_centred_rmsnorm(delta, residual, weight, eps, out, shared)

    def is_valid(
        self,
        delta: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-05,
        out: torch.Tensor | None = None,
        shared: torch.Tensor | None = None,
    ) -> None:
        if (
            delta.shape != residual.shape
            or residual.dtype != torch.float32
            or weight.numel() != residual.size(1)
        ):
            raise ValueError("expected matching residual rows and one weight per hidden channel")

    def reference(
        self,
        delta: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-05,
        out: torch.Tensor | None = None,
        shared: torch.Tensor | None = None,
    ) -> torch.Tensor:
        update = delta.float() if shared is None else delta.float() + shared.float()
        residual.add_(update)
        y = _normalize(residual.float(), weight, eps).bfloat16()
        return y if out is None else out.copy_(y)


class PackDepTokens(OpWrapper):
    """Pack quantized activations, scale bytes, expert IDs and weights as int32 words."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = _DEP_CELLS

    def __call__(
        self, xq: torch.Tensor, xsf: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        return kernels.triton_pack_dep_fp4_tokens(xq, xsf, ids, weights)

    def is_valid(
        self, xq: torch.Tensor, xsf: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
    ) -> None:
        rows = xq.size(0)
        if (
            xq.shape != (rows, 2048)
            or xsf.numel() * xsf.element_size() != rows * 256
            or ids.shape != (rows, 8)
            or weights.shape != (rows, 8)
            or ids.dtype != torch.int32
            or weights.dtype != torch.float32
        ):
            raise ValueError(
                "expected 2048 activation bytes, 256 scale bytes and eight routes per token"
            )

    def reference(
        self, xq: torch.Tensor, xsf: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        rows = xq.size(0)
        parts = [
            part.contiguous().view(torch.int32).reshape(rows, width)
            for part, width in zip((xq, xsf, ids, weights), (512, 64, 8, 8), strict=True)
        ]
        return torch.cat(parts, dim=1)


class UnpackDepTokens(OpWrapper):
    """Recover activation and routing tensors from 592-word DEP rows."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = _DEP_CELLS

    def __call__(
        self, packed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return kernels.triton_unpack_dep_fp4_tokens(packed)

    def is_valid(self, packed: torch.Tensor) -> None:
        if packed.ndim != 2 or packed.size(1) != 592 or packed.dtype != torch.int32:
            raise ValueError("expected 592 int32 words per token")

    def reference(
        self, packed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xq, sf, ids, weights = packed.split((512, 64, 8, 8), dim=1)
        return (
            xq.contiguous().view(torch.uint8),
            sf.contiguous().view(torch.uint8),
            ids.clone(),
            weights.contiguous().view(torch.float32),
        )


triton_qkv_qk_norm_rope_pad = QkvNormRope()
triton_gate_slice_out = GateSlice()
triton_index_qk_norm_rope_weights = IndexQkNormRope()
triton_add_zero_centred_rmsnorm = ResidualRmsNorm()
triton_pack_dep_fp4_tokens = PackDepTokens()
triton_unpack_dep_fp4_tokens = UnpackDepTokens()
