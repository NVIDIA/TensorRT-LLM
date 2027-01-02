# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Layer 0's attention entry from the token ids in one CuTe DSL launch (one CTA per row): the embedding row stacked
``HC`` times and its collapse norm by the split boundary's own code, the bits of the separate launches."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, const_expr

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.kernels.blackwell.mhc.mhc_boundary import _mat, l2_policy, stg_v4_u32_l2
from tensorrt_llm._torch.kernels.blackwell.mhc.mhc_split_boundary import (
    HC,
    VEC,
    MhcPostCollapseNormKernel,
)
from tensorrt_llm._torch.kernels.blackwell.utils import griddepcontrol_wait

_ENABLE_PDL = get_env_enable_pdl()


class HcEmbedCollapseNormKernel(MhcPostCollapseNormKernel):
    """``res_out[t, j] = table[ids[t]]`` for every copy ``j`` (zeros for an id outside the table) and
    ``out[t] = rmsnorm(sum_j pre[t, j] * res_out[t, j], weight)``, one vector of each row per thread."""

    def __init__(self, hidden: int, norm_eps: float, use_pdl: bool):
        super().__init__(
            hidden=hidden, norm_eps=norm_eps, use_pdl=use_pdl, post_update=False, l2_residual=True
        )

    @cute.jit
    def __call__(
        self,
        gIds: cute.Tensor,
        gTable: cute.Tensor,
        gPre: cute.Tensor,
        gW: cute.Tensor,
        gResOut: cute.Tensor,
        gOut: cute.Tensor,
        stream,
    ) -> None:
        copy_bf16 = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS,
        )
        copy_f32 = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            Float32,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS,
        )
        store_bf16 = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
        )
        self.embed_kernel(
            gIds, gTable, gPre, gW, gResOut, gOut, copy_bf16, copy_f32, store_bf16
        ).launch(
            grid=[cute.size(gIds, mode=[0]), 1, 1],
            block=[self.threads, 1, 1],
            smem=self._smem_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def embed_kernel(
        self,
        gIds: cute.Tensor,
        gTable: cute.Tensor,
        gPre: cute.Tensor,
        gW: cute.Tensor,
        gResOut: cute.Tensor,
        gOut: cute.Tensor,
        copy_bf16: cute.CopyAtom,
        copy_f32: cute.CopyAtom,
        store_bf16: cute.CopyAtom,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        tok, _, _ = cute.arch.block_idx()
        w_bf = cute.make_rmem_tensor(cute.make_layout((VEC,)), BFloat16)
        cute.copy(copy_bf16, cute.logical_divide(gW, (None, VEC))[0, (None, tidx)], w_bf)
        if const_expr(self.use_pdl):
            griddepcontrol_wait()
        # the step's own launches may have written the ids: read after the wait
        vocab = cute.size(gTable, mode=[0])
        index = Int64(gIds[tok])
        valid = (index >= 0) & (index < vocab)
        row = Int32(0)
        if valid:
            row = Int32(index)
        e_bf = cute.make_rmem_tensor(cute.make_layout((VEC,)), BFloat16)
        e_bf.fill(0)
        if valid:
            cute.copy(copy_bf16, cute.logical_divide(gTable, (None, VEC))[row, (None, tidx)], e_bf)
        r_bf = cute.make_rmem_tensor(cute.make_layout((HC, VEC), stride=(VEC, 1)), BFloat16)
        for j in cutlass.range_constexpr(HC):
            for v in cutlass.range_constexpr(VEC):
                r_bf[j, v] = e_bf[v]
        words = cute.recast_tensor(e_bf, Int32)
        dst = gResOut.iterator.toint() + (Int64(tok) * (HC * self.hidden) + Int64(tidx) * VEC) * 2
        last = l2_policy("evict_last")  # the coefficient half reads the residual next
        for j in cutlass.range_constexpr(HC):
            stg_v4_u32_l2(dst + j * self.hidden * 2, [words[i] for i in range(VEC // 2)], last)
        gPre_v = cute.logical_divide(gPre, (None, 4))
        pre, post, comb = self._load_coefficients(tok, gPre_v, gPre_v, gPre_v, copy_f32)
        self._boundary(
            tok,
            tidx,
            tidx,
            1,
            e_bf,
            r_bf,
            w_bf,
            pre,
            post,
            comb,
            cute.logical_divide(gResOut, (None, VEC)),
            cute.logical_divide(gOut, (None, VEC)),
            store_bf16,
            self.use_pdl,
            Int64(0),
            Int64(0),
            Float32(0.0),
        )


HcEmbedCollapseNormKernel.embed_kernel.set_name_prefix(
    HcEmbedCollapseNormKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)

_KERNELS: dict = {}


def _compile(vocab: int, hidden: int, norm_eps: float):
    m = cute.sym_int()
    return cute.compile(
        HcEmbedCollapseNormKernel(hidden, norm_eps, _ENABLE_PDL),
        cute.runtime.make_fake_compact_tensor(cutlass.Int32, (m,), stride_order=(0,)),
        _mat(cutlass.BFloat16, vocab, hidden),
        _mat(cutlass.Float32, m, HC),
        _mat(cutlass.BFloat16, 1, hidden),
        _mat(cutlass.BFloat16, m, HC * hidden),
        _mat(cutlass.BFloat16, m, hidden),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def hc_embed_collapse_norm_fits(vocab: int, hidden: int) -> bool:
    """Whether a table of `vocab` rows of `hidden` takes the kernel: one 8-wide vector per thread, 32-bit offsets."""
    return hidden % (32 * VEC) == 0 and hidden // VEC <= 1024 and vocab * hidden < 2**31


def hc_embed_collapse_norm_prime(vocab: int, hidden: int, norm_eps: float) -> None:
    """Compile the kernel for a table shape on the current device (load time, never under graph capture)."""
    key = (vocab, hidden, float(norm_eps))
    if key not in _KERNELS:
        _KERNELS[key] = _compile(*key)


def hc_embed_collapse_norm_sm107(
    input_ids: torch.Tensor,
    table: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(residual [n, HC, hidden], layer_input [n, hidden])` BF16 from int32 `input_ids [n]`, the BF16 `table`, FP32
    `pre_mix [n, HC]` and the BF16 `norm_weight [hidden]`; all contiguous and 16-byte aligned on one device."""
    n = input_ids.shape[0]
    vocab, hidden = table.shape
    res = torch.empty((n, HC, hidden), dtype=torch.bfloat16, device=table.device)
    out = torch.empty((n, hidden), dtype=torch.bfloat16, device=table.device)
    if n:
        key = (vocab, hidden, float(norm_eps))
        if key not in _KERNELS:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Build the embedding entry kernel before CUDA graph capture")
            hc_embed_collapse_norm_prime(*key)
        _KERNELS[key](
            input_ids, table, pre_mix, norm_weight.view(1, hidden), res.view(n, HC * hidden), out
        )
    return res, out


__all__ = [
    "hc_embed_collapse_norm_fits",
    "hc_embed_collapse_norm_prime",
    "hc_embed_collapse_norm_sm107",
]
