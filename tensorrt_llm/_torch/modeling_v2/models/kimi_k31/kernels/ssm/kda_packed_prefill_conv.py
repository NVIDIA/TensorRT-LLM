# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack the work tiles of a ragged, full-width SM103 KDA prefill convolution."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_tensor

from tensorrt_llm._torch.attention.kernels.blackwell.kimi_k3_kda.fused_prefill_conv import KdaConv
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.rubin_fused_prefill_conv import (
    SLOT,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.rubin_fused_prefill_conv import (
    KdaConv as RetainedKdaConv,
)

_HEADS = 96
_DIM = _HEADS * 128
_TOKENS_PER_WARP = 32
_kernels = {}


class _PackedKdaConv(KdaConv):
    @cute.jit
    def runs(
        self,
        seq,
        channel,
        run,
        grid_y,
        tid,
        ring_warp,
        src,
        weight,
        state,
        starts,
        slots,
        has_init,
        q,
        k,
        v,
    ):
        requests = slots.shape[0]
        tile = run * requests + seq
        request = cutlass.Int32(0)
        local_tile = tile
        first_tile = cutlass.Int32(0)
        begin = starts[0]
        for j in cutlass.range_constexpr(1, requests):
            end = starts[j]
            count = (end - begin + self.RUN - 1) // self.RUN
            # Run zero also owns the state update of an empty sequence.
            first_tile += count if count > 0 else cutlass.Int32(1)
            if tile >= first_tile:
                request = cutlass.Int32(j)
                local_tile = tile - first_tile
            begin = end

        begin, length, slot, init = self.meta(request, state, starts, slots, has_init)
        # Give the convolution tile a view based at the selected pool row. The slot pitch
        # can vary by cache layout without specializing the kernel. -1 skips state.
        offset = cutlass.Int64(slot if slot >= 0 else 0) * state.stride[0]
        row = cute.make_tensor(state.iterator + offset, state.layout)
        row_index = cutlass.Int32(0) if slot >= 0 else cutlass.Int32(-1)
        self.tile(
            local_tile,
            channel,
            tid,
            ring_warp,
            begin,
            length,
            row_index,
            init,
            src,
            weight,
            row,
            q,
            k,
            v,
        )


class PackedKdaRetainedConv(RetainedKdaConv):
    """Keep eight tokens' FP32 accumulators until the warp selects their SiLU formula."""

    runs = _PackedKdaConv.runs

    @cute.kernel
    def kernel(self, src, weight, state, starts, slots, has_init, q, k, v):
        tid, _, _ = cute.arch.thread_idx()
        channel, run, seq = cute.arch.block_idx()
        _, grid_y, _ = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()
        ring = smem.allocate_tensor(cutlass.Int8, cute.make_layout(self.D * SLOT), 16)
        self.runs(
            seq,
            channel,
            run,
            grid_y,
            tid,
            cutlass.Int32(ring.iterator.toint()),
            src,
            weight,
            state,
            starts,
            slots,
            has_init,
            q,
            k,
            v,
        )


PackedKdaRetainedConv.kernel.set_name_prefix(
    PackedKdaRetainedConv.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def _compile(requests: int, warps: int, stream: cuda.CUstream):
    def bf16(shape, stride):
        return make_fake_tensor(cutlass.BFloat16, shape, stride=stride, assumed_align=16)

    def vector(dtype, size, align):
        return make_fake_tensor(dtype, (size,), stride=(1,), assumed_align=align)

    # Starts and grid_y carry the live extents; the row strides are the same at every capacity.
    rows = cute.sym_int()
    qkv = bf16((1, rows, _HEADS, 128), (rows * _DIM, _DIM, 128, 1))
    # Keep the packed grid's 64-token run for skewed near-full steps. One warp
    # owns the whole run and applies the SiLU vote to the same eight-token groups.
    retained = requests >= 3 and warps == 2
    conv_type = PackedKdaRetainedConv if retained else _PackedKdaConv
    options = {"retain_accumulators": True} if retained else {}
    conv = conv_type(
        heads=_HEADS,
        tokens_per_warp=2 * _TOKENS_PER_WARP if retained else _TOKENS_PER_WARP,
        unroll=8,
        src_vec=True,
        w_vec=True,
        out_vec=True,
        row_stride=4 * _DIM,
        state_stride=(9 * _DIM, 3, 1),
        seq_loop=False,
        depth=8,
        warps=1 if retained else warps,
        st_vec=True,
        **options,
    )
    # Both launch bounds leave enough registers for the four convolution taps and ring history.
    conv.MB = 6 if conv.W == 2 else 8
    return cute.compile(
        conv,
        bf16((rows, 4 * _DIM), (4 * _DIM, 1)),
        bf16((3 * _DIM, 4), (4, 1)),
        bf16((cute.sym_int(), 3 * _DIM, 3), (cute.sym_int(), 3, 1)),
        vector(cutlass.Int32, requests + 1, 4),
        vector(cutlass.Int32, requests, 4),
        vector(cutlass.Boolean, requests, 1),
        qkv,
        qkv,
        qkv,
        cutlass.Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )


def try_packed_prefill_conv(
    src: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    starts: torch.Tensor,
    slots: torch.Tensor,
    has_init: torch.Tensor,
    max_seqlen: int,
    *,
    prefer_retained: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return Q/K/V for the aligned DEP layout, or None to use the general convolution."""
    tokens, requests = src.shape[0], slots.numel()
    if not (
        src.is_cuda
        and torch.cuda.get_device_capability(src.device) == (10, 3)
        and all(t.device == src.device for t in (weight, state, starts, slots, has_init))
        and (
            tokens in (4096, 12288)
            or 8128 <= tokens <= 8192
            or (prefer_retained and 8192 < tokens <= 16384)
        )
        and 1 <= requests <= 5
        and src.shape == (tokens, 4 * _DIM)
        and weight.shape == (3 * _DIM, 4)
        and state.ndim == 3
        and state.shape[0] > 0
        and state.shape[1:] == (3 * _DIM, 3)
        and state.stride()[1:] == (3, 1)
        and state.stride(0) >= 9 * _DIM
        and state.stride(0) % 8 == 0
        and (state.shape[0] - 1) * state.stride(0) + 9 * _DIM <= 2**31
        and src.dtype == weight.dtype == state.dtype == torch.bfloat16
        and starts.shape == (requests + 1,)
        and slots.shape == has_init.shape == (requests,)
        and starts.dtype == slots.dtype == torch.int32
        and has_init.dtype == torch.bool
        and all(t.is_contiguous() for t in (src, weight, starts, slots, has_init))
        and (src.data_ptr() | weight.data_ptr() | state.data_ptr()) % 16 == 0
    ):
        return None
    pool_address = state.untyped_storage().data_ptr()
    if any(
        t.untyped_storage().data_ptr() == pool_address
        for t in (src, weight, starts, slots, has_init)
    ):
        return None
    # The longer run keeps the FP32 accumulators until the SiLU vote.
    skewed = requests * max_seqlen - tokens >= max(8192, tokens)
    warps = 2 if requests >= 3 and (prefer_retained or skewed) else 1
    key = (src.device, requests, warps)
    with torch.cuda.device(src.device):
        stream = cuda.CUstream(torch.cuda.current_stream(src.device).cuda_stream)
        kernel = _kernels.get(key)
        if kernel is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            kernel = _kernels[key] = _compile(requests, warps, stream)
        q, k, v = (src.new_empty((1, tokens, _HEADS, 128)) for _ in range(3))
        # Rounding each request separately adds at most requests - 1 tiles.
        run = warps * _TOKENS_PER_WARP
        tiles = (tokens + run - 1) // run + requests - 1
        grid_y = (tiles + requests - 1) // requests
        kernel(src, weight, state, starts, slots, has_init, q, k, v, grid_y, stream)
        return q, k, v
