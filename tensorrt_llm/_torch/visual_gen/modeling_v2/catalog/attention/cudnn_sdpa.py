# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell

from ._cudnn_sdpa import CudnnSdpaRunner
from ._key_padding import AttentionOpWrapper
from .sdpa_with_sinks import sdpa_with_sinks

__all__ = ["CudnnSdpaRunner", "cudnn_sdpa"]


class CudnnSdpa(AttentionOpWrapper):
    """Noncausal self-attention with optional per-tensor FP8 or block-scaled MXFP8 operands.

    ``attention_sinks`` holds one learned logit per head. Each adds softmax mass and no value.
    """

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell("Batched BF16 self-attention", dict(quant=None, rows=32)),
        Cell("BF16 self-attention with per-head sinks", dict(quant=None, rows=32, sinks=True)),
        Cell("Per-tensor FP8 attention", dict(quant="fp8", rows=256)),
        Cell("Block-scaled MXFP8 attention", dict(quant="mxfp8", rows=200)),
    )

    def __call__(
        self, q, k, v, *, runner: CudnnSdpaRunner, attention_sinks: torch.Tensor | None = None
    ):
        return runner.run_dense(q, k, v, attention_sinks)

    def reference(self, q, k, v, *, runner, attention_sinks=None):
        if attention_sinks is not None:
            q, k, v = (x.to(runner.dtype) for x in (q, k, v))
            return sdpa_with_sinks.reference(q, k, v, attention_sinks, scale=runner.scale)
        inputs = [x.to(runner.dtype).transpose(1, 2).double() for x in (q, k, v)]
        out = torch.nn.functional.scaled_dot_product_attention(*inputs, scale=runner.scale)
        return out.transpose(1, 2).to(runner.dtype)

    def is_valid(self, q, k, v, *, runner, attention_sinks=None):
        assert q.ndim == 4 and q.shape == k.shape == v.shape
        assert q.device == k.device == v.device
        assert q.shape[2:] == (runner.num_heads, runner.head_dim)
        assert attention_sinks is None or attention_sinks.shape == (runner.num_heads,)


cudnn_sdpa = CudnnSdpa()
