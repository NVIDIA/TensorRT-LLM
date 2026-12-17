# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""H3 Q/K RMSNorm, rotary embedding and per-tensor FP8 producer."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..kernels import fused_fp8_qk


class Fp8QkvWorkspace:
    """Caller-owned static scales and optional symmetric amax transport.

    Construct at load time on each participating rank. Stop calls and destroy captured graphs
    before cleanup; each independently executing pipeline needs its own workspace.
    """

    def __init__(self, head_dim: int, device: torch.device, group=None):
        self.head_dim = head_dim
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.group_name = None if group is None else group.group_name
        self.static_descale = fused_fp8_qk.qk_static_descale(head_dim, self.device)
        self.transport = (
            fused_fp8_qk._SymmAmax(group, self.device)
            if group is not None and fused_fp8_qk._amax_allreduce_mode() == "symm"
            else None
        )
        self._closed = False

    def next_buffer(self, device, head_dim, group_name):
        if self._closed:
            raise RuntimeError("FP8 QKV workspace has been released")
        if (device, head_dim, group_name) != (self.device, self.head_dim, self.group_name):
            raise ValueError("FP8 QKV workspace device, head dimension or group differs")
        if self.transport is None:
            return None, 0
        return self.transport.next_buffer(), self.transport.rank

    def cleanup(self) -> None:
        if self.transport is not None:
            self.transport.cleanup()
        self.transport = None
        self.static_descale = None
        self._closed = True


def _norm_rope(x, weight, cos, sin, eps):
    xf = x.float()
    inv = torch.rsqrt(xf.square().sum(-1, keepdim=True) / x.shape[-1] + eps)
    norm = (xf * inv).bfloat16().float() * weight.float()
    rotary_dim = cos.shape[-1]
    first, second = norm[..., :rotary_dim].chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    cos_bf16 = cos.bfloat16().float()[None, :, None]
    sin_bf16 = sin.bfloat16().float()[None, :, None]
    rope = norm[..., :rotary_dim] * cos_bf16 + rotated * sin_bf16
    return torch.cat((rope, norm[..., rotary_dim:]), dim=-1).bfloat16()


class H3Fp8QKV(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = tuple(
        Cell(why=f"{mode} scale, {layout}", spec=dict(mode=mode, ulysses=ulysses))
        for mode in ("dynamic", "qkstatic", "static")
        for ulysses, layout in ((0, "separate codes"), (4, "packed send codes"))
    )

    def __call__(
        self,
        qkv,
        weight_q,
        weight_k,
        cos,
        sin,
        static_descale,
        eps,
        num_heads,
        head_dim,
        layer_idx=0,
        valid_len=None,
        ulysses=0,
        scale_mode="qkstatic",
        group_name=None,
        workspace: Fp8QkvWorkspace | None = None,
    ):
        if group_name is not None and workspace is None:
            raise ValueError("Distributed FP8 QKV requires a caller-owned workspace")
        symm_buffer, symm_rank = (None, 0)
        if workspace is not None:
            symm_buffer, symm_rank = workspace.next_buffer(qkv.device, head_dim, group_name)
            if scale_mode == "qkstatic" and static_descale is None:
                static_descale = workspace.static_descale
        if scale_mode == "static":
            symm_buffer = None
        if ulysses > 1:
            return fused_fp8_qk.qk_norm_rope_fp8_packed(
                qkv,
                weight_q,
                weight_k,
                cos,
                sin,
                static_descale,
                eps,
                num_heads,
                head_dim,
                layer_idx,
                valid_len,
                ulysses,
                scale_mode,
                group_name,
                symm_buffer,
                symm_rank,
            )
        return fused_fp8_qk.qk_norm_rope_fp8(
            qkv,
            weight_q,
            weight_k,
            cos,
            sin,
            static_descale,
            eps,
            num_heads,
            head_dim,
            layer_idx,
            valid_len,
            scale_mode,
            group_name,
            symm_buffer,
            symm_rank,
        )

    def reference(
        self,
        qkv,
        weight_q,
        weight_k,
        cos,
        sin,
        static_descale,
        eps,
        num_heads,
        head_dim,
        layer_idx=0,
        valid_len=None,
        ulysses=0,
        scale_mode="qkstatic",
        group_name=None,
        workspace: Fp8QkvWorkspace | None = None,
    ):
        """FP32 formula with producer BF16 rounding; group MAX synchronizes dynamic scales."""
        if workspace is not None and scale_mode == "qkstatic" and static_descale is None:
            static_descale = workspace.static_descale
        b, rows, _ = qkv.shape
        q, k, v = qkv.reshape(b, rows, 3, num_heads, head_dim).unbind(2)
        tensors = (
            _norm_rope(q, weight_q, cos, sin, eps),
            _norm_rope(k, weight_k, cos, sin, eps),
            v,
        )
        amax = torch.stack(
            [
                x.float()
                .abs()
                .masked_fill(
                    torch.arange(rows, device=x.device)[None, :, None, None]
                    >= valid_len[:, None, None, None],
                    0,
                )
                .amax()
                if valid_len is not None
                else x.float().abs().amax()
                for x in tensors
            ]
        )
        if group_name is not None:
            group = torch.distributed.distributed_c10d._resolve_process_group(group_name)
            torch.distributed.all_reduce(amax, op=torch.distributed.ReduceOp.MAX, group=group)
        descales = (amax / 448.0).clamp_min(1 / (448 * 512)).bfloat16().float()
        if scale_mode == "static":
            descales = static_descale.float().clone()
        elif scale_mode == "qkstatic":
            descales[:2] = static_descale[:2]
        codes = [
            (x.float() * descales[i].reciprocal()).clamp(-448, 448).to(torch.float8_e4m3fn)
            for i, x in enumerate(tensors)
        ]
        if ulysses > 1:
            send = torch.stack(codes, dim=2).reshape(
                rows, 3, ulysses, num_heads // ulysses, head_dim
            )
            return send.permute(2, 0, 1, 3, 4).contiguous(), descales
        return *(x.reshape(b, rows, -1) for x in codes), descales

    def is_valid(
        self,
        qkv,
        weight_q,
        weight_k,
        cos,
        sin,
        static_descale,
        eps,
        num_heads,
        head_dim,
        layer_idx=0,
        valid_len=None,
        ulysses=0,
        scale_mode="qkstatic",
        group_name=None,
        workspace: Fp8QkvWorkspace | None = None,
    ):
        assert qkv.dtype == torch.bfloat16 and qkv.ndim == 3
        assert weight_q.shape == weight_k.shape == (head_dim,)
        assert weight_q.is_contiguous() and weight_k.is_contiguous()
        assert cos.ndim == 2 and cos.shape == sin.shape and cos.shape[0] == qkv.shape[1]
        assert 0 < cos.shape[1] <= head_dim and cos.shape[1] % 2 == 0
        assert head_dim & (head_dim - 1) == 0
        assert all(x.device == qkv.device for x in (weight_q, weight_k, cos, sin))
        if valid_len is not None:
            assert valid_len.shape == (qkv.shape[0],) and valid_len.is_contiguous()
            assert valid_len.device == qkv.device and valid_len.dtype in (torch.int32, torch.int64)
        if static_descale is not None:
            assert static_descale.shape == (3,) and static_descale.dtype == torch.float32
            assert static_descale.device == qkv.device
            assert bool((static_descale[:2] > 0).all())
            if scale_mode == "static":
                assert bool((static_descale > 0).all())


fp8_qkv = H3Fp8QKV()
