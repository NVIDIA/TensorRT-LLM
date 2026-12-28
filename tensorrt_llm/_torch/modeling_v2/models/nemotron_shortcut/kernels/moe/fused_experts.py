# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused NVFP4 routed experts: one sort, a gathered FC1 with the activation fused, an FP32 FC2.

One call per layer and rank runs four kernels:

1. ``fp4_quantize`` of the latent with the layer's FC1 activation scale, which every expert of
   a layer shares (checked once when the expert bank is viewed);
2. ``moe_sort``: this rank's routed rows in per-expert tiles of ``TILE`` rows;
3. FC1 (``gather_up_clamped_relu2``): the gathered up projection, the clamped ReLU2, the slot's
   router weight and the NVFP4 requantization with each expert's FC2 activation scale, at the
   reference's bfloat16 rounding points. The activation of a bfloat16 h is read from a table
   of the reference function (``activation_table``) instead of evaluating tanh; its scheduler
   warp zeroes the FP32 output meanwhile;
4. FC2: main's finalize-fused grouped GEMM with FP32 output and unit token scales, which
   scatter-adds ``alpha * acc`` of every routed row into its token's row.

Calls of at most 256 tokens run steps 2 to 4 as one launch of the small-M engine
(``small_m_experts``), which routes the call from the ids itself, with the same FC1 values
and the same FC2 sum; ``TLLM_SHORTCUT_SMALL_M_EXPERTS=0`` keeps them on the sort and the two
grouped GEMMs.

The result is the rank's FP32 partial sum, as ``grouped_quantized_experts`` returns it. It
differs from that loop's only after FC2: the slot results are not rounded to bfloat16 before
the sum, and FP32 atomics add them in no fixed order.
"""

from __future__ import annotations

import os
import threading

import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from .small_m_experts import auto_max_tokens, small_m_experts, small_m_supported

#: Token tile of both grouped GEMMs; ``moe_sort`` pads each expert's rows to it.
TILE = 128
# Diagnostic A/B switch (default on): route small token counts to SmallMExpertEngine; set "0" to force grouped GEMM.
_SMALL_M = os.environ.get("TLLM_SHORTCUT_SMALL_M_EXPERTS", "1") != "0"
#: MMA N of FC1 (output columns per tile) and of FC2.
FC1_MMA_N = 128
FC2_MMA_N = 128
#: Minimum global tokens to engage Blackwell 2-CTA tcgen05.mma (0 = disabled by default:
#: 2-CTA cluster=(2,1) wins isolated microbench by -1.4ms/step but blocks dual-stream SM co-scheduling
#: with main_stream in overlapped DEP4 mixed_ctx, costing +9.9ms/step E2E; keep opt-in via env).
_MOE_2CTA_MIN_TOKENS = int(os.environ.get("TLLM_SHORTCUT_MOE_2CTA_MIN_TOKENS", "0"))
_SF_VEC = 16

_DOWN_KERNELS: dict = {}
_ACT_TABLES: dict = {}
_ACT_TABLES_LOCK = threading.Lock()
_UNIT_WEIGHTS_LOCK = threading.Lock()
#: Largest activation table FC1 reads; a clamp that needs more runs the tanh epilogue.
_MAX_TABLE = 4096
_MAX_CLUSTERS: dict = {}
_DEVICE_OK: dict = {}
# Unit FC2 token scales. Buffers are never released: captured CUDA graphs read them.
_UNIT_WEIGHTS: list = []
# Diagnostic A/B switches (defaults tuned on SM107): control FC1/FC2 N=256 thresholds and M-rasterization.
_SM107_FC1_N256_MIN_TOKENS = int(os.environ.get("TLLM_SHORTCUT_SM107_FC1_N256_MIN_TOKENS", "1280"))
_SM107_FC1_RASTER_M = os.environ.get("TLLM_SHORTCUT_SM107_FC1_RASTER_M", "1") != "0"
_SM107_FC2_N256_MIN_TOKENS = int(os.environ.get("TLLM_SHORTCUT_SM107_FC2_N256_MIN_TOKENS", "2048"))
_RUBIN_UP_KERNELS: dict = {}


def _device_supported(device: torch.device) -> bool:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _DEVICE_OK:
        from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

        from ..rubin_tcgen05 import is_tcgen05_supported

        _DEVICE_OK[index] = IS_CUTLASS_DSL_AVAILABLE and is_tcgen05_supported(index)
    return _DEVICE_OK[index]


def fused_experts_supported(x: torch.Tensor, up, down) -> bool:
    """Whether ``fused_grouped_experts`` serves these banks; otherwise run the expert loop.

    Online expert placement rewrites the per-slot scales between steps, and a layer whose
    experts disagree on the FC1 activation scale needs one quantization per routed row; both
    stay on the loop.
    """
    width = down.weight.shape[2] * 2
    return (
        x.is_cuda
        and getattr(up, "live_scales", None) is None
        and getattr(down, "live_scales", None) is None
        and up.uniform_input_scale
        and x.shape[1] % 64 == 0
        and up.weight.shape[1] % 128 == 0
        and width % 64 == 0
        and width <= up.weight.shape[1]
        and down.weight.shape[1] % FC2_MMA_N == 0
        and _device_supported(x.device)
    )


def _max_active_clusters(size: int, device: torch.device | None = None) -> int:
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    idx = torch.cuda.current_device() if dev.index is None else dev.index
    key = (idx, size)
    if key not in _MAX_CLUSTERS:
        import cutlass

        with torch.cuda.device(idx):
            _MAX_CLUSTERS[key] = cutlass.utils.HardwareInfo().get_max_active_clusters(size)
    return _MAX_CLUSTERS[key]


def _ptr(dtype, tensor: torch.Tensor, align: int | None = None):
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    if align is None:
        return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem)
    return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _stream(device: torch.device | None = None):
    try:
        from cuda.bindings import driver as cuda
    except ImportError:
        from cuda import cuda

    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


def activation_table(clamp: float, device: torch.device):
    """``(table, first bit pattern, last index)`` of a = bf16(relu(bf16(clamp*tanh(h/clamp)))^2).

    Built from ``clamped_relu2`` itself over every positive finite bfloat16 h: below the first
    entry a == bf16(h * h), and the last entry is the saturated value every larger h takes, so
    the table covers only the h in between. None when that range is too long.
    """
    dev = torch.device(device)
    dev = torch.device("cuda", torch.cuda.current_device() if dev.index is None else dev.index)
    key = (float(clamp), dev)
    if key in _ACT_TABLES:
        return _ACT_TABLES[key]
    with _ACT_TABLES_LOCK:
        if key in _ACT_TABLES:
            return _ACT_TABLES[key]
        with torch.cuda.device(dev):
            if torch.cuda.is_current_stream_capturing():
                return None
            from ...moe import clamped_relu2

            bits = torch.arange(1, 0x7F80, dtype=torch.int32, device=dev)
            h = bits.to(torch.int16).view(torch.bfloat16)
            act = clamped_relu2(h, clamp)
            differ = (act != h.square()).nonzero()
            first = int(differ[0]) if differ.numel() else act.numel() - 1
            unsaturated = (act != act[-1]).nonzero()
            last = int(unsaturated[-1]) + 1 if unsaturated.numel() else first
            table = None
            if first <= last and last - first + 1 <= _MAX_TABLE:
                table = (act[first : last + 1].float().contiguous(), first + 1, last - first)
            torch.cuda.current_stream(dev).synchronize()
            _ACT_TABLES[key] = table
            return table


def _unit_weights(tokens: int, topk: int, device: torch.device) -> torch.Tensor:
    dev = torch.device(device)
    dev = torch.device("cuda", torch.cuda.current_device() if dev.index is None else dev.index)
    need = tokens * topk
    for buf in reversed(_UNIT_WEIGHTS):
        if buf.device == dev and buf.numel() >= need:
            return buf[:need].view(tokens, topk)
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            return torch.ones((tokens, topk), dtype=torch.float32, device=dev)
        with _UNIT_WEIGHTS_LOCK:
            for buf in reversed(_UNIT_WEIGHTS):
                if buf.device == dev and buf.numel() >= need:
                    return buf[:need].view(tokens, topk)
            cap = max(1 << (max(need, 1) - 1).bit_length(), 1 << 18)
            buf = torch.ones((cap,), dtype=torch.float32, device=dev)
            torch.cuda.current_stream(dev).synchronize()
            _UNIT_WEIGHTS.append(buf)
            return buf[:need].view(tokens, topk)


def run_up(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    up,
    tables: tuple,
    norm_const: torch.Tensor,
    scales: torch.Tensor,
    width: int,
    *,
    topk: int,
    clamp: float,
    stage: int | None = None,
    zero: torch.Tensor | None = None,
    mma_n: int = FC1_MMA_N,
    tile: int = TILE,
    cluster: tuple[int, int] = (1, 1),
    table: tuple | None = None,
    weight_evict_first: bool = False,
    raster_along_m: bool = False,
):
    """FC1 over the sorted rows; returns NVFP4 ``(rows, swizzled scales)`` or bfloat16 rows.

    ``x_q`` / ``x_sf`` are the quantized tokens with linear scales, ``tables`` the
    ``(tile expert, tile mn_limit, permuted->expanded, live tiles)`` outputs of ``moe_sort``,
    ``norm_const`` the per-expert FC2 activation multipliers, ``scales`` the router weights
    indexed by expanded row and ``width`` the number of columns FC2 reads. ``table`` (from
    ``activation_table``) selects the table epilogue over the tanh one.
    """
    import cutlass
    import cutlass.cute as cute

    from ..rubin_tcgen05 import is_sm107
    from .rubin_gather_up_clamped_relu2 import OUTPUT_QUANTIZED, RubinGatherUpClampedRelu2Kernel

    stage = OUTPUT_QUANTIZED if stage is None else stage
    t2e, t2lim, p2e, live = tables
    rows = p2e.shape[0]
    quantized = stage == OUTPUT_QUANTIZED
    if quantized:
        out = torch.empty((rows, width // 2), dtype=torch.uint8, device=x_q.device)
        out_sf = torch.empty((rows * width // _SF_VEC,), dtype=torch.uint8, device=x_q.device)
    else:
        out = torch.empty((rows, width), dtype=torch.bfloat16, device=x_q.device)
        out_sf = out
    k_dim = x_q.shape[1] * 2
    n_b = up.weight.shape[1]
    if (
        is_sm107(x_q.device)
        and cluster == (1, 1)
        and tile == 128
        and mma_n in (128, 256)
        and k_dim % 256 == 0
        and n_b % mma_n == 0
        and not weight_evict_first
    ):
        from tensorrt_llm._torch.utils import ActivationType

        r_args = [
            _ptr(cutlass.Float4E2M1FN, x_q, 32),
            _ptr(cutlass.Float4E2M1FN, up.weight, 32),
            _ptr(cutlass.Float8E4M3FN, x_sf, 16),
            _ptr(cutlass.Float8E4M3FN, up.block_scales, 16),
            _ptr(cutlass.Float4E2M1FN if quantized else cutlass.BFloat16, out, 16),
            _ptr(cutlass.Float8E4M3FN, out_sf, 16),
            _ptr(cutlass.Float32, up.alpha),
            _ptr(cutlass.Int32, t2e),
            _ptr(cutlass.Int32, t2lim),
            _ptr(cutlass.Int32, p2e),
            _ptr(cutlass.Int32, live),
            _ptr(cutlass.Float32, norm_const),
            _ptr(cutlass.Float32, scales),
            x_q.shape[0],
            rows,
            n_b,
            width,
            k_dim,
            up.weight.shape[0],
            scales.numel(),
        ]
        r_extra = {}
        if zero is not None:
            r_extra["zero_addr"] = cutlass.Int64(zero.data_ptr())
            r_extra["zero_bytes"] = cutlass.Int64(zero.numel() * zero.element_size())
        stream = _stream(x_q.device)
        r_epi_mode = "fast_tanh"
        dev_ord = x_q.device.index if x_q.device.index is not None else torch.cuda.current_device()
        r_key = (
            dev_ord,
            torch.cuda.get_device_capability(0),
            topk,
            clamp,
            stage,
            mma_n,
            tile,
            cluster,
            zero is not None,
            table is not None,
            raster_along_m,
            r_epi_mode,
        )
        r_compiled = _RUBIN_UP_KERNELS.get(r_key)
        if r_compiled is None:
            with torch.cuda.device(x_q.device):
                r_kernel = RubinGatherUpClampedRelu2Kernel(
                    sf_vec_size=_SF_VEC,
                    mma_inst_shape=(tile, mma_n, 128),
                    mma_tiler=(tile, mma_n, 256),
                    cluster_shape_mn=cluster,
                    raster_along_m=raster_along_m,
                    topk=topk,
                    activation_type=ActivationType.Relu2,
                    a_path="cpasync",
                    vectorized_f32=True,
                    clamp=clamp,
                    output_stage=stage,
                    zero_fill=zero is not None,
                    table_activation=table is not None,
                    epilogue_mode=r_epi_mode,
                )
                r_compiled = cute.compile(
                    r_kernel.wrapper,
                    *r_args,
                    tile_size=tile,
                    scaling_vector_size=_SF_VEC,
                    max_active_clusters=_max_active_clusters(cluster[0] * cluster[1], x_q.device),
                    stream=stream,
                    **r_extra,
                )
            _RUBIN_UP_KERNELS[r_key] = r_compiled
        r_compiled(*r_args, stream=stream, **r_extra)
        return (out, out_sf) if quantized else out
    from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

    from ...moe import clamped_relu2

    if zero is not None:
        zero.zero_()
    out.zero_()
    if quantized:
        out_sf.zero_()
    if rows == 0:
        return (out, out_sf) if quantized else out
    # Reference fallback for non-SM107 or non-(1, 1)/tile!=128 run_up invocations.
    from ...ops.moe.small_m_nvfp4_preq_moe import _dequantize_linear_nvfp4

    x_deq = _dequantize_linear_nvfp4(x_q, x_sf).float()
    n_tiles = int(live.reshape(-1)[0].item())
    t2e_list = t2e[:n_tiles].tolist()
    t2lim_list = t2lim[:n_tiles].tolist()
    nc_flat = norm_const.reshape(-1)
    sf_cols = width // _SF_VEC
    for ti in range(n_tiles):
        e = t2e_list[ti]
        if e < 0 or e >= up.weight.shape[0]:
            continue
        r0 = ti * tile
        r_tile_end = min((ti + 1) * tile, rows)
        r1 = min(t2lim_list[ti], r_tile_end)
        if r1 <= r0:
            continue
        exp_idx = p2e[r0:r1].long()
        valid = exp_idx >= 0
        if not valid.any():
            continue
        inv_s = nc_flat[e : e + 1] if nc_flat.numel() > 1 else nc_flat[:1]
        exp_valid = exp_idx[valid]
        tok_idx = exp_valid // topk
        w_up = nvfp4_gemm._dequantize(up.weight[e], up.block_scales[e])[:width, :]
        h = ((x_deq[tok_idx] @ w_up.T) * up.alpha[e]).to(torch.bfloat16)
        act_bf16 = clamped_relu2(h, clamp)
        weighted = (act_bf16.float() * scales[exp_valid].unsqueeze(-1)).to(torch.bfloat16)
        tile_rows = r_tile_end - r0
        tile_bf16 = torch.zeros((tile_rows, width), dtype=torch.bfloat16, device=x_q.device)
        tile_bf16[: r1 - r0][valid] = weighted
        if quantized:
            q_d, q_s = fp4_quantize(tile_bf16, inv_s, _SF_VEC, False, True)
            out[r0:r_tile_end] = q_d
            out_sf[r0 * sf_cols : r_tile_end * sf_cols] = q_s.reshape(-1)[: tile_rows * sf_cols]
        else:
            out[r0:r_tile_end] = tile_bf16
    return (out, out_sf) if quantized else out


def run_down(
    act: torch.Tensor,
    act_sf: torch.Tensor,
    down,
    out: torch.Tensor,
    tables: tuple,
    unit: torch.Tensor,
    *,
    mma_n: int = FC2_MMA_N,
    tile: int = TILE,
    cluster: tuple[int, int] = (1, 1),
) -> None:
    """FC2 over FC1's rows, adding ``alpha * acc`` into ``out`` (FP32, zeroed by the caller)."""
    import cutlass
    import cutlass.cute as cute

    from ..rubin_tcgen05 import is_sm107

    sm107 = is_sm107(act.device)
    t2e, t2lim, p2e, live = tables
    args = [
        _ptr(cutlass.Float4E2M1FN, act, 32),
        _ptr(cutlass.Float4E2M1FN, down.weight, 32),
        _ptr(cutlass.Float8E4M3FN, act_sf, 16),
        _ptr(cutlass.Float8E4M3FN, down.block_scales, 16),
        _ptr(cutlass.Float32, out, 16),
        _ptr(cutlass.Float32, down.alpha),
        _ptr(cutlass.Int32, t2e),
        _ptr(cutlass.Int32, t2lim),
        _ptr(cutlass.Int32, p2e),
        _ptr(cutlass.Int32, live),
        _ptr(cutlass.Float32, unit),
        act.shape[0],
        down.weight.shape[1],
        act.shape[1] * 2,
        down.weight.shape[0],
        out.shape[0],
        unit.shape[1],
    ]
    stream = _stream(act.device)
    dkey = (sm107, mma_n, tile, cluster, unit.shape[1] if sm107 else 0)
    compiled = _DOWN_KERNELS.get(dkey)
    if sm107:
        if compiled is None:
            from tensorrt_llm._torch.moe.kernels.rubin.rubin_contiguous_grouped_blockscaled_gemm_finalize_fusion import (  # noqa: E501
                Sm107BlockScaledContiguousGroupedGemmFinalizeFusionKernel as RubinFinalize,
            )

            kernel = RubinFinalize(
                sf_vec_size=_SF_VEC,
                mma_inst_shape=(tile, mma_n, 128),
                mma_tiler=(tile, mma_n, 256),
                cluster_shape_mn=cluster,
                topK=unit.shape[1],
            )
            compiled = cute.compile(
                kernel.wrapper,
                *args,
                tile_size=tile,
                scaling_vector_size=_SF_VEC,
                max_active_clusters=_max_active_clusters(cluster[0] * cluster[1], act.device),
                stream=stream,
                c_stride_row=cutlass.Int64(0),
            )
            _DOWN_KERNELS[dkey] = compiled
        compiled(*args, stream=stream, c_stride_row=cutlass.Int64(0))
    else:
        sm100_args = [*args, 0]
        if compiled is None:
            from tensorrt_llm._torch.moe.kernels.blackwell.blockscaled_contiguous_grouped_gemm_finalize_fusion import (  # noqa: E501
                Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel as Finalize,
            )

            kernel = Finalize(
                sf_vec_size=_SF_VEC, mma_tiler_mn=(tile, mma_n), cluster_shape_mn=cluster
            )
            compiled = cute.compile(
                kernel.wrapper,
                *sm100_args,
                tile_size=tile,
                scaling_vector_size=_SF_VEC,
                max_active_clusters=_max_active_clusters(cluster[0] * cluster[1], act.device),
                stream=stream,
            )
            _DOWN_KERNELS[dkey] = compiled
        compiled(*sm100_args, stream=stream)


def sort_rows(
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    num_local: int,
    ep_rank: int,
    num_slots: int,
    *,
    tile: int = TILE,
):
    """``moe_sort`` of this rank's routed rows; returns the four tables FC1 and FC2 read."""
    with torch.cuda.device(expert_ids.device):
        t2e, t2lim, _, p2e, _, live = torch.ops.trtllm.moe_sort(
            token_selected_experts=expert_ids,
            token_final_scales=scores,
            num_experts=num_slots,
            top_k=expert_ids.shape[1],
            local_expert_offset=ep_rank * num_local,
            local_num_experts=num_local,
            tile_tokens_dim=tile,
        )
    return t2e, t2lim, p2e, live


def fused_grouped_experts(
    x, expert_ids, scores, up, down, ep_rank, clamp, num_slots, *, x_fp4=None
):
    """The rank's FP32 expert partial ``[T, latent]``; see the module docstring.

    ``expert_ids`` are global slot ids in ``[0, num_slots)``, of which this rank holds
    ``[ep_rank * E, (ep_rank + 1) * E)`` with ``E`` the bank's expert count.
    ``x_fp4``: optional pre-quantized ``(packed_e2m1 [T, L/2] uint8, linear_sf [T*L/16] uint8)``
    matching ``fp4_quantize(x, up.inverse_input_scale[:1], 16, False, False)``.
    """
    ntokens, topk = expert_ids.shape
    lat = x_fp4[0].shape[1] * 2 if x_fp4 is not None else x.shape[1]
    out_f = int(getattr(down, "out_features", down.weight.shape[1]))
    device = x_fp4[0].device if x_fp4 is not None else x.device
    if ntokens == 0:
        return torch.empty((0, out_f), dtype=torch.float32, device=device)
    ids = expert_ids.to(torch.int32).contiguous()
    weights = scores.to(torch.float32).contiguous()
    # Building the table synchronizes; graph capture follows eager warmup, which built it.
    dev = torch.device(device)
    dev = torch.device("cuda", torch.cuda.current_device() if dev.index is None else dev.index)
    with torch.cuda.device(dev):
        capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        table = _ACT_TABLES.get((float(clamp), dev))
    else:
        table = activation_table(clamp, dev)
    small = (
        _SMALL_M
        and ntokens <= auto_max_tokens(dev)
        and (ntokens * topk <= 2048 or num_slots > 2048)
        and table is not None
        and out_f == lat
        and small_m_supported(ntokens, topk, lat, up, down)
    )
    if small:
        with torch.cuda.device(dev):
            if x_fp4 is not None:
                x_q, x_sf = x_fp4
            else:
                x_q, x_sf = fp4_quantize(
                    x.contiguous(), up.inverse_input_scale[:1], _SF_VEC, False, False
                )
            out = torch.empty((ntokens, lat), dtype=torch.float32, device=dev)
            return small_m_experts(x_q, x_sf, ids, weights, up, down, out, table, ep_rank=ep_rank)
    from ..rubin_tcgen05 import is_sm107

    sm107 = is_sm107(dev)
    use_2cta = (
        not sm107
        and _MOE_2CTA_MIN_TOKENS > 0
        and ntokens >= _MOE_2CTA_MIN_TOKENS
        and up.weight.shape[1] % 256 == 0
        and down.weight.shape[1] % 256 == 0
        and not capturing
    )
    tile = 256 if use_2cta else TILE
    cluster = (2, 1) if use_2cta else (1, 1)
    with torch.cuda.device(dev):
        tables = sort_rows(ids, weights, up.weight.shape[0], ep_rank, num_slots, tile=tile)
        if x_fp4 is not None:
            x_q, x_sf = x_fp4
            if not x_q.is_contiguous() or x_q.data_ptr() % 32 != 0:
                x_q = x_q.clone(memory_format=torch.contiguous_format)
            if not x_sf.is_contiguous() or x_sf.data_ptr() % 16 != 0:
                x_sf = x_sf.clone(memory_format=torch.contiguous_format)
        else:
            x_q, x_sf = fp4_quantize(
                x.contiguous(), up.inverse_input_scale[:1], _SF_VEC, False, False
            )
        out = torch.empty((ntokens, down.weight.shape[1]), dtype=torch.float32, device=dev)
    fc1_mma_n = (
        256
        if (
            use_2cta
            or (
                up.weight.shape[1] % 256 == 0
                and (
                    (not sm107 and ntokens >= 1024)
                    or (sm107 and ntokens >= _SM107_FC1_N256_MIN_TOKENS)
                )
            )
        )
        else FC1_MMA_N
    )
    fc2_mma_n = (
        256
        if (
            use_2cta
            or (
                sm107
                and _SM107_FC2_N256_MIN_TOKENS > 0
                and ntokens >= _SM107_FC2_N256_MIN_TOKENS
                and down.weight.shape[1] % 256 == 0
            )
        )
        else FC2_MMA_N
    )
    up_rm = sm107 and _SM107_FC1_RASTER_M and fc1_mma_n == 256 and not use_2cta
    act, act_sf = run_up(
        x_q,
        x_sf,
        up,
        tables,
        down.inverse_input_scale,
        weights.view(-1),
        down.weight.shape[2] * 2,
        topk=topk,
        clamp=clamp,
        zero=out,
        mma_n=fc1_mma_n,
        tile=tile,
        cluster=cluster,
        table=table,
        raster_along_m=up_rm,
    )
    run_down(
        act,
        act_sf,
        down,
        out,
        tables,
        _unit_weights(ntokens, topk, device),
        mma_n=fc2_mma_n,
        tile=tile,
        cluster=cluster,
    )
    return out if out.shape[1] == out_f else out[:, :out_f]
