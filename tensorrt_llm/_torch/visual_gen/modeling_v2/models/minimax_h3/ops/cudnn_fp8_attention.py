# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""H3 pre-quantized attention and valid-prefix output writes."""

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention._cudnn_sdpa import CudnnSdpaRunner


class H3CudnnFp8Runner(CudnnSdpaRunner):
    """Reuse catalog graph construction and execution with producer-supplied FP8 codes.

    Own one instance per attention component. The inherited graph and softmax-scale
    caches belong to that component. Inputs and outputs use BSHD; cuDNN sees HND
    views. Output storage must have packed NHD inner strides, including prefix views.
    """

    def __init__(self, *, num_heads, head_dim, dtype=torch.bfloat16, sm_scale=None):
        super().__init__(
            num_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            qk_dtype="fp8",
            v_dtype="fp8",
            graphs={},
            scales={},
            sm_scale=sm_scale,
        )

    def run_prequantized(
        self, q, k, v, descales, *, valid_lengths=None, discard_padded_queries=False, out=None
    ):
        """Attend FP8 BSHD codes with [3] FP32 descales, without another quantize.

        ``valid_lengths`` is a host tuple, one prefix length per batch item, prepared
        before graph capture. Keys and queries after the prefix are excluded; their
        output rows are zero. The caller must declare those queries discarded.
        ``out`` may supply contiguous storage. Prefixes are written directly into it.
        """
        if (
            q.ndim != 4
            or q.shape != k.shape
            or q.shape != v.shape
            or q.shape[2:] != (self.num_heads, self.head_dim)
            or any(x.dtype != torch.float8_e4m3fn or x.device != q.device for x in (q, k, v))
        ):
            raise ValueError("H3 cuDNN FP8 requires matching configured BSHD FP8 Q/K/V.")
        if descales.shape != (3,) or descales.dtype != torch.float32 or descales.device != q.device:
            raise ValueError("H3 cuDNN FP8 requires [3] FP32 Q/K/V descales on the input device.")
        batch, rows = q.shape[:2]
        if valid_lengths is not None:
            if (
                not discard_padded_queries
                or len(valid_lengths) != batch
                or any(type(n) is not int or not 0 <= n <= rows for n in valid_lengths)
            ):
                raise ValueError(
                    "Valid prefixes require one host length per batch and discarded queries."
                )
        if out is None:
            out = torch.empty(q.shape, device=q.device, dtype=self.dtype)
        elif (
            out.shape != q.shape
            or out.dtype != self.dtype
            or out.device != q.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "H3 cuDNN FP8 output must be contiguous BSHD with the configured dtype."
            )

        def execute(q_part, k_part, v_part, output):
            scale_s, descale_s, scale_o = self._softmax_scales(q.device)
            buffers = dict(
                q=q_part.transpose(1, 2),
                k=k_part.transpose(1, 2),
                v=v_part.transpose(1, 2),
                descale_q=descales[0].reshape(1, 1, 1, 1),
                descale_k=descales[1].reshape(1, 1, 1, 1),
                descale_v=descales[2].reshape(1, 1, 1, 1),
                descale_s=descale_s,
                scale_s=scale_s,
                scale_o=scale_o,
            )
            self._execute(buffers, output.transpose(1, 2))

        if valid_lengths is None:
            if rows:
                execute(q, k, v, out)
        else:
            for b, length in enumerate(valid_lengths):
                if length:
                    execute(
                        q[b : b + 1, :length],
                        k[b : b + 1, :length],
                        v[b : b + 1, :length],
                        out[b : b + 1, :length],
                    )
                out[b, length:].zero_()
        return out


class H3CudnnFp8Attention(OpWrapper):
    # Certification waits for the device tests; no architecture is claimed on the VM.
    CELLS = (
        Cell(why="dense producer codes", spec=dict(lengths=None)),
        Cell(why="mixed full and empty prefixes", spec=dict(lengths=(7, 0))),
        Cell(why="different valid prefixes", spec=dict(lengths=(3, 5))),
    )

    def __call__(
        self,
        runner,
        q,
        k,
        v,
        descales,
        *,
        valid_lengths=None,
        discard_padded_queries=False,
        out=None,
    ):
        return runner.run_prequantized(
            q,
            k,
            v,
            descales,
            valid_lengths=valid_lengths,
            discard_padded_queries=discard_padded_queries,
            out=out,
        )

    def reference(
        self,
        runner,
        q,
        k,
        v,
        descales,
        *,
        valid_lengths=None,
        discard_padded_queries=False,
        out=None,
    ):
        """FP32 SDPA over dequantized inputs; ``out`` receives the same prefix writes."""
        result = torch.zeros(q.shape, dtype=runner.dtype, device=q.device) if out is None else out
        lengths = (q.shape[1],) * q.shape[0] if valid_lengths is None else valid_lengths
        for b, length in enumerate(lengths):
            if length:
                inputs = [
                    x[b : b + 1, :length].float().transpose(1, 2) * descales[i]
                    for i, x in enumerate((q, k, v))
                ]
                result[b : b + 1, :length] = (
                    F.scaled_dot_product_attention(*inputs, scale=runner.scale)
                    .transpose(1, 2)
                    .to(runner.dtype)
                )
            result[b, length:].zero_()
        return result


cudnn_fp8_attention = H3CudnnFp8Attention()
