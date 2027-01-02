# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Manifold-constrained hyper-connections (https://arxiv.org/abs/2512.24880) over four streams."""

import math
from collections.abc import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm.deep_gemm import tf32_hc_prenorm_gemm

# Both kernels are compiled for four streams: 4 pre, 4 post and 4 x 4 mixing coefficients.
NUM_STREAMS = 4
NUM_COEFFICIENTS = 24


@torch.library.custom_op(
    "trtllm::visual_gen_v2_hyper_connection_pre", mutates_args=(), device_types="cuda"
)
def _hyper_connection_pre(
    streams: torch.Tensor,
    projections: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    group_rows: Sequence[int],
    norm_eps: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
    post_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, _, hidden = streams.shape
    flat = streams.view(rows, NUM_STREAMS * hidden)
    logits = scale.new_empty((rows, NUM_COEFFICIENTS))
    square_sum = scale.new_empty(rows)
    begin = 0
    for projection, count in zip(projections, group_rows):
        end = begin + count
        if count:
            tf32_hc_prenorm_gemm(
                flat[begin:end], projection, logits[begin:end], square_sum[begin:end]
            )
        begin = end
    post = scale.new_empty((rows, NUM_STREAMS))
    mix = scale.new_empty((rows, NUM_STREAMS, NUM_STREAMS))
    layer_input = streams.new_empty((rows, hidden))
    torch.ops.trtllm.mhc_big_fuse(
        logits,
        square_sum,
        streams,
        scale,
        base,
        post,
        mix,
        layer_input,
        rows,
        NUM_STREAMS * hidden,
        hidden,
        norm_eps,
        0.0,  # added to the pre coefficients
        sinkhorn_eps,
        post_scale,
        sinkhorn_iters,
        1,  # splits of the projection GEMM
        256,  # threads per CTA
    )
    return post, mix, layer_input


@_hyper_connection_pre.register_fake
def _(streams, projections, scale, base, group_rows, *_):
    rows, _, hidden = streams.shape
    return (
        scale.new_empty((rows, NUM_STREAMS)),
        scale.new_empty((rows, NUM_STREAMS, NUM_STREAMS)),
        streams.new_empty((rows, hidden)),
    )


@torch.library.custom_op(
    "trtllm::visual_gen_v2_hyper_connection_post", mutates_args=(), device_types="cuda"
)
def _hyper_connection_post(
    streams: torch.Tensor, layer_output: torch.Tensor, post: torch.Tensor, mix: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(streams)
    torch.ops.trtllm.mhc_post_mapping(streams, layer_output, post, mix, out, *layer_output.shape)
    return out


@_hyper_connection_post.register_fake
def _(streams, layer_output, post, mix):
    return torch.empty_like(streams)


class HyperConnectionPre(OpWrapper):
    """Collapse BF16 [M,4,C] streams into a layer input, with the coefficients for the way back.

    ``projections`` is FP32 [G,24,4C]. Row group ``g`` holds the next ``group_rows[g]`` rows and
    uses ``projections[g]``. ``scale`` is FP32 [3] and ``base`` FP32 [24]::

        y = projection @ flatten(streams) / rms(streams)
        pre = sigmoid(y[0:4] * scale[0] + base[0:4])
        post = sigmoid(y[4:8] * scale[1] + base[4:8]) * post_scale
        mix = sinkhorn(y[8:24] * scale[2] + base[8:24])  # [source stream, target stream]
        layer_input = pre @ streams

    Sinkhorn starts from a softmax over each source row, then alternates column and row
    normalization, and ends on columns. ``sinkhorn_eps`` is added to every softmax entry and to
    every sum. Entries grow over the iterations if the logits differ a lot, so keep it far below
    the smallest entry, for example 1e-30.
    Returns FP32 ``post`` [M,4], FP32 ``mix`` [M,4,4] and BF16 ``layer_input`` [M,C].
    """

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell("One projection for all rows", dict(hidden=3072, group_rows=(7169,))),
        Cell(
            "Row groups with their own projection, one of them empty",
            dict(hidden=3072, group_rows=(513, 0, 70)),
        ),
        Cell(
            "Mixing logits so far apart that Sinkhorn does not converge",
            dict(hidden=3072, group_rows=(1025,), mix_scale=12.0),
        ),
    )

    def __call__(
        self,
        streams: torch.Tensor,
        projections: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        *,
        group_rows: Sequence[int],
        norm_eps: float,
        sinkhorn_iters: int,
        sinkhorn_eps: float,
        post_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _hyper_connection_pre(
            streams,
            projections,
            scale,
            base,
            group_rows,
            norm_eps,
            sinkhorn_iters,
            sinkhorn_eps,
            post_scale,
        )

    def reference(
        self,
        streams,
        projections,
        scale,
        base,
        *,
        group_rows,
        norm_eps,
        sinkhorn_iters,
        sinkhorn_eps,
        post_scale,
    ):
        x = streams.float()
        flat = x.flatten(1)
        flat = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
        with true_fp32_matmul():
            y = torch.cat([r @ p.T for r, p in zip(flat.split(list(group_rows)), projections)])
        pre = torch.sigmoid(y[:, :4] * scale[0] + base[:4])
        post = torch.sigmoid(y[:, 4:8] * scale[1] + base[4:8]) * post_scale
        mix = (y[:, 8:] * scale[2] + base[8:]).view(-1, 4, 4).softmax(-1) + sinkhorn_eps
        mix = mix / (mix.sum(-2, keepdim=True) + sinkhorn_eps)
        for _ in range(sinkhorn_iters - 1):
            mix = mix / (mix.sum(-1, keepdim=True) + sinkhorn_eps)
            mix = mix / (mix.sum(-2, keepdim=True) + sinkhorn_eps)
        return post, mix, torch.einsum("mn,mnc->mc", pre, x).to(streams.dtype)

    def is_valid(
        self,
        streams,
        projections,
        scale,
        base,
        *,
        group_rows,
        norm_eps,
        sinkhorn_iters,
        sinkhorn_eps,
        post_scale,
    ):
        rows, count, hidden = streams.shape
        # DeepGEMM's kernel moves 64 columns at a time and the collapse 8. Neither has a tail.
        assert count == NUM_STREAMS and hidden % 16 == 0 and streams.is_contiguous()
        assert streams.dtype == torch.bfloat16
        assert projections.shape == (len(group_rows), NUM_COEFFICIENTS, NUM_STREAMS * hidden)
        assert projections.dtype == scale.dtype == base.dtype == torch.float32
        assert sum(group_rows) == rows and math.prod(scale.shape) == 3
        assert base.shape == (NUM_COEFFICIENTS,)


class HyperConnectionPost(OpWrapper):
    """``post[:, j] * layer_output + sum_i mix[:, i, j] * streams[:, i]`` as BF16 [M,4,C]."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (Cell("Coefficients of a real pre-mapping", dict(hidden=3072, rows=7169)),)

    def __call__(
        self,
        streams: torch.Tensor,
        layer_output: torch.Tensor,
        post: torch.Tensor,
        mix: torch.Tensor,
    ) -> torch.Tensor:
        return _hyper_connection_post(streams, layer_output, post, mix)

    def reference(self, streams, layer_output, post, mix):
        out = torch.einsum("mij,mic->mjc", mix, streams.float())
        return (out + post[:, :, None] * layer_output.float()[:, None]).to(streams.dtype)

    def is_valid(self, streams, layer_output, post, mix):
        rows, count, hidden = streams.shape
        assert count == NUM_STREAMS and hidden % 8 == 0 and rows > 0
        assert streams.dtype == layer_output.dtype == torch.bfloat16
        assert layer_output.shape == (rows, hidden)
        assert post.shape == (rows, NUM_STREAMS) and mix.shape == (rows, NUM_STREAMS, NUM_STREAMS)
        assert all(x.is_contiguous() for x in (streams, layer_output, post, mix))


hyper_connection_pre = HyperConnectionPre()
hyper_connection_post = HyperConnectionPost()
