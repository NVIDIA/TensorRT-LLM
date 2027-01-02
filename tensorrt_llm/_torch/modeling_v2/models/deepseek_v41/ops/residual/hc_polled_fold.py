# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A MegaMoE launch's polled top-k reduce folded into the next split attention-entry boundary, in one launch (SM107):
the reduce, shared add, post update, collapse, RMSNorm and MXFP8 copy (`kernels/mhc_polled_fold.py`)."""

from __future__ import annotations

import functools

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (
    hc_post_collapse_norm,
)

MAX_ROWS = 1023  # a split attention entry's rows (with a post update)


def hc_polled_fold_device_supported(hidden: int) -> bool:
    """Whether the fold kernel serves rows of `hidden` on this GPU: SM107, the row in 4 x 32 x 8-wide vectors."""
    return (
        hidden % (8 * 4 * 32) == 0
        and hidden // 8 <= 1024
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (10, 7)
    )


def hc_polled_fold_rows(n: int) -> bool:
    """Whether the fold kernel takes a step of `n` rows (1..1023)."""
    return 0 < n <= MAX_ROWS


def hc_polled_fold_supported(n: int, hidden: int) -> bool:
    """Whether the fold kernel takes `n` rows of `hidden` on this GPU."""
    return hc_polled_fold_rows(n) and hc_polled_fold_device_supported(hidden)


def polled_rows_sum(cells: torch.Tensor, topk_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """The polled reduce of a combine plane in plain torch: cells `[n, k, d]` hold inverted BF16 bits, slots routed
    outside `[0, num_experts)` count zero; FP32 sums from +0 in slot order, one rounding to BF16."""
    vals = (~cells.view(torch.int16)).view(torch.bfloat16).float()
    valid = ((topk_ids >= 0) & (topk_ids < num_experts)).unsqueeze(-1)
    acc = torch.zeros(cells.shape[0], cells.shape[2], dtype=torch.float32, device=cells.device)
    for k in range(cells.shape[1]):
        acc = acc + torch.where(valid[:, k], vals[:, k], torch.zeros_like(vals[:, k]))
    return acc.to(torch.bfloat16)


class HcPolledFold(OpWrapper):
    """`-> (residual_cur, h, h_mx)`: `hc_post_collapse_norm(polled_rows_sum(cells, ...) + shared, residual, ...)` with
    the MXFP8 copy, in one launch that polls the plane's cells as they land and clears them (bit for bit)."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="dep16 MID decode rows 255 (cap 51, k4), top-6 of 384",
            spec=dict(n=255, k=6, d=5120),
        ),
        Cell(
            why="dep16 MID decode rows 213, the record's band floor", spec=dict(n=213, k=6, d=5120)
        ),
        Cell(why="one row", spec=dict(n=1, k=6, d=5120)),
        Cell(why="rows 160: below one wave of SMs", spec=dict(n=160, k=6, d=5120)),
        Cell(why="a split attention entry's last row count", spec=dict(n=1023, k=6, d=5120)),
    )
    note = (
        "Consumes the plane: a valid slot's cells are zero after the call (not arrived for the next launch). The "
        "kernel is compiled per (top_k, num_experts, vectors) on first use; the rows are symbolic."
    )

    def __call__(
        self,
        cells: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        shared: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> tuple:
        from tensorrt_llm._torch.modules.mhc.mhc_lowm import _quantized_outputs, _vectors

        n, hc, d = residual.shape
        fn = _compiled_fold(
            d, float(norm_eps), _pdl(), _vectors(n, d), cells.shape[1], int(num_experts)
        )
        res_out = torch.empty((n, hc * d), dtype=torch.bfloat16, device=residual.device)
        out = torch.empty((n, d), dtype=torch.bfloat16, device=residual.device)
        _, quantized, _ = _quantized_outputs(n, d, residual.device, True, None)
        fn(
            shared.reshape(n, d),
            residual.reshape(n, hc * d),
            post_prev.reshape(n, hc).float().contiguous(),
            comb_prev.reshape(n, hc * hc).float().contiguous(),
            pre_mix.reshape(n, hc).float().contiguous(),
            norm_weight.to(torch.bfloat16).contiguous().view(1, d),
            res_out,
            out,
            quantized[0].data_ptr(),
            quantized[1].data_ptr(),
            cells.data_ptr(),
            topk_ids.data_ptr(),
        )
        return res_out.view(n, hc, d), out, quantized

    def reference(
        self,
        cells: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        shared: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> tuple:
        x = torch.add(polled_rows_sum(cells, topk_ids, num_experts), shared).to(torch.bfloat16)
        return hc_post_collapse_norm.reference(
            x, residual, post_prev, comb_prev, pre_mix, norm_weight, norm_eps, mxfp8=True
        )

    def is_valid(
        self,
        cells: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        shared: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> None:
        assert residual.dim() == 3 and residual.shape[1] == 4, "residual is [n, 4, d]"
        n, _, d = residual.shape
        assert hc_polled_fold_supported(n, d), (
            "SM107, 1..1023 rows, the row in 4 x 32 x 8-wide vectors"
        )
        assert residual.dtype == torch.bfloat16 and residual.is_contiguous()
        assert (
            cells.dim() == 3
            and cells.shape[0] == n
            and cells.shape[2] == d
            and cells.element_size() == 2
        )
        assert cells.is_contiguous() and cells.data_ptr() % 16 == 0, (
            "the plane is a contiguous [n, k, d] buffer"
        )
        assert 0 < cells.shape[1] <= 32, "1..32 top-k slots"
        assert (
            topk_ids.dtype == torch.int32
            and topk_ids.shape == cells.shape[:2]
            and topk_ids.is_contiguous()
        )
        assert shared.shape == (n, d) and shared.dtype == torch.bfloat16 and shared.is_contiguous()
        assert shared.data_ptr() % 16 == 0
        assert (
            post_prev.shape == (n, 4) and comb_prev.shape == (n, 4, 4) and pre_mix.shape == (n, 4)
        )
        assert norm_weight.shape == (d,) and norm_weight.dtype == torch.bfloat16


hc_polled_fold = HcPolledFold()


class HcPolledClose(OpWrapper):
    """`-> [n, d]` bf16, the stream close's collapse of the last FFN's rows: `hc_collapse` of the post mapping of the
    polled sum + shared, in one launch that polls and clears the plane as `hc_polled_fold` does (bit for bit)."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="dep16 MID decode close at 255 rows (cap 51, k4), top-6 of 384",
            spec=dict(n=255, k=6, d=5120),
        ),
        Cell(why="one row", spec=dict(n=1, k=6, d=5120)),
        Cell(why="rows 204: a K3 step's rows", spec=dict(n=204, k=6, d=5120)),
        Cell(why="the polled rows' last row count", spec=dict(n=384, k=6, d=5120)),
    )
    note = (
        "Consumes the plane as `hc_polled_fold` does. The kernel is compiled per (top_k, num_experts) on first use; "
        "the rows are symbolic."
    )

    def __call__(
        self,
        cells: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        shared: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
    ) -> torch.Tensor:
        n, hc, d = residual.shape
        fn = _compiled_fold(d, 0.0, _pdl(), 1, cells.shape[1], int(num_experts), close=True)
        res = residual.reshape(n, hc * d)
        out = torch.empty((n, d), dtype=torch.bfloat16, device=residual.device)
        fn(
            shared.reshape(n, d),
            res,
            post_prev.reshape(n, hc).float().contiguous(),
            comb_prev.reshape(n, hc * hc).float().contiguous(),
            pre_mix.reshape(n, hc).float().contiguous(),
            shared.reshape(n, d)[:1],  # (no norm weight: unread)
            res,  # (the updated stream is not stored: unwritten)
            out,
            0,
            0,
            cells.data_ptr(),
            topk_ids.data_ptr(),
        )
        return out

    def reference(
        self,
        cells: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        shared: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
    ) -> torch.Tensor:
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_collapse import (
            hc_collapse,
        )
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (
            hc_post_mapping,
        )

        x = torch.add(polled_rows_sum(cells, topk_ids, num_experts), shared).to(torch.bfloat16)
        return hc_collapse.reference(
            hc_post_mapping.reference(x, residual, post_prev, comb_prev), pre_mix
        )

    def is_valid(
        self,
        cells: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        shared: torch.Tensor,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
    ) -> None:
        hc_polled_fold.is_valid(
            cells,
            topk_ids,
            num_experts,
            shared,
            residual,
            post_prev,
            comb_prev,
            pre_mix,
            torch.empty(residual.shape[2], dtype=torch.bfloat16, device=residual.device),
            0.0,
        )


hc_polled_close = HcPolledClose()


def _pdl() -> bool:
    """`TRTLLM_ENABLE_PDL` as read once at import (kernels/blackwell/utils), not per step."""
    from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

    return TRTLLM_ENABLE_PDL


@functools.lru_cache(maxsize=None)
def _compiled_fold(hidden, norm_eps, use_pdl, order_vectors, top_k, num_experts, close=False):
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.mhc.mhc_boundary import _mat
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.kernels.mhc_polled_fold import (
        MhcPolledFoldKernel,
    )

    kernel = MhcPolledFoldKernel(
        hidden=hidden,
        norm_eps=norm_eps,
        use_pdl=use_pdl,
        top_k=top_k,
        num_experts=num_experts,
        order_vectors=order_vectors,
        quant=None if close else "mxfp8",
        close=close,
    )
    m = cute.sym_int()
    bf16, f32 = cutlass.BFloat16, cutlass.Float32
    return cute.compile(
        kernel,
        _mat(bf16, m, hidden),
        _mat(bf16, m, 4 * hidden),
        _mat(f32, m, 4),
        _mat(f32, m, 16),
        _mat(f32, m, 4),
        _mat(bf16, 1, hidden),
        _mat(bf16, m, 4 * hidden),
        _mat(bf16, m, hidden),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@functools.lru_cache(maxsize=1)
def _compiled_relay():
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.mhc.mhc_boundary import _mat
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.kernels.mhc_polled_fold import (
        PdlRelayKernel,
    )

    return cute.compile(
        PdlRelayKernel(),
        _mat(cutlass.Int32, 1, 4),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


_RELAY_ANCHORS: dict = {}


def hc_polled_fold_relay() -> None:
    """A one-warp grid on the current stream that releases its PDL dependents at entry, issued right after the MegaMoE
    launch whose reduce the next boundary folds, so the fold waits for it instead of that tail; none without PDL."""
    if not _pdl():
        return
    dev = torch.cuda.current_device()
    anchor = _RELAY_ANCHORS.get(dev)
    if (
        anchor is None
    ):  # an unused tensor that carries the device and stream into the launch (set at first use)
        anchor = _RELAY_ANCHORS[dev] = torch.zeros((1, 4), dtype=torch.int32, device="cuda")
    _compiled_relay()(anchor)
