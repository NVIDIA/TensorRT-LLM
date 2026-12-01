# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ._cudnn_sdpa import CudnnSdpaRunner, fmha_dense_fp8

__all__ = ["CudnnSdpaRunner", "cudnn_sdpa", "fmha_dense_fp8"]


class CudnnSdpa(OpWrapper):
    """Noncausal self-attention with optional per-tensor FP8 or block-scaled MXFP8 operands."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell("Batched BF16 self-attention", dict(quant=None, rows=32)),
        Cell("Per-tensor FP8 attention", dict(quant="fp8", rows=256)),
        Cell("Block-scaled MXFP8 attention", dict(quant="mxfp8", rows=200)),
    )

    def __call__(
        self,
        q,
        k,
        v,
        *,
        runner: CudnnSdpaRunner,
        key_padding_mask=None,
        discard_padded_queries: bool = False,
        fp8_descales=None,
    ):
        return runner.run_dense(
            q,
            k,
            v,
            key_padding_mask=key_padding_mask,
            discard_padded_queries=discard_padded_queries,
            fp8_descales=fp8_descales,
        )

    def reference(
        self,
        q,
        k,
        v,
        *,
        runner,
        key_padding_mask=None,
        discard_padded_queries: bool = False,
        fp8_descales=None,
    ):
        del discard_padded_queries
        if q.dtype == torch.float8_e4m3fn and fp8_descales is not None:
            d = fp8_descales.double().reshape(3)
            inputs = [
                (x.double() * scale).transpose(1, 2)
                for x, scale in zip((q, k, v), (d[0], d[1], d[2]))
            ]
        else:
            inputs = [x.to(runner.dtype).transpose(1, 2).double() for x in (q, k, v)]
        mask = None if key_padding_mask is None else key_padding_mask[:, None, None, :]
        out = torch.nn.functional.scaled_dot_product_attention(
            *inputs, attn_mask=mask, scale=runner.scale
        )
        out = out.transpose(1, 2).to(runner.dtype)
        if key_padding_mask is not None:
            out = out.masked_fill(~key_padding_mask[:, :, None, None], 0)
        return out

    def is_valid(
        self,
        q,
        k,
        v,
        *,
        runner,
        key_padding_mask=None,
        discard_padded_queries: bool = False,
        fp8_descales=None,
    ):
        del key_padding_mask, discard_padded_queries, fp8_descales
        assert q.ndim == 4 and q.shape == k.shape == v.shape
        assert q.device == k.device == v.device
        assert q.shape[2:] == (runner.num_heads, runner.head_dim)


cudnn_sdpa = CudnnSdpa()
