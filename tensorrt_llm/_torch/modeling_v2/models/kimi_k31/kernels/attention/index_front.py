# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cluster-split BF16 index projection and E4M3 index-cache publication for eight verification rows."""

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
    dsa_fp8_decode_prologue as fp,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import mla_vb_gate as vb
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode import (
    _mapa_shared_cluster_addr,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.norm import attn_res as norm
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.norm import q_norm_release as qnorm_mod


@dsl_user_op
def _matrix_words(addr, count, *, loc=None, ip=None):
    ty = T.i32()
    regs = ", ".join(f"${i}" for i in range(count))
    op = f"ldmatrix.sync.aligned.m8n8.x{count}.shared.b16 {{{regs}}}, [${count}];"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * count),
        [addr.ir_value()],
        op,
        ",".join(["=r"] * count + ["r"]),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip)) for i in range(count))


@dsl_user_op
def _accumulate(w, x, acc, *, loc=None, ip=None):
    ty = T.f32()
    args = [v.ir_value() for v in (*w, *x, *acc)]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 4),
        args,
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip)) for i in range(4))


def is_available() -> bool:
    """True when the optional FlashInfer CuTe reduction helper is available."""
    return bool(qnorm_mod.IS_AVAILABLE and hasattr(qnorm_mod, "row_reduce_sum_multirow"))


@dsl_user_op
def _bulk(dst, src, n, bar, *, loc=None, ip=None):
    vb._asm(
        None,
        [vb._iv(dst, loc=loc, ip=ip), vb._lv(src, loc=loc, ip=ip), vb._iv(bar, loc=loc, ip=ip)],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0],[$1],"
        + str(n)
        + ",[$2];",
        "r,l,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _send(dst, src, n, bar, *, loc=None, ip=None):
    vb._asm(
        None,
        [vb._iv(dst, loc=loc, ip=ip), vb._iv(src, loc=loc, ip=ip), vb._iv(bar, loc=loc, ip=ip)],
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [$0],[$1],"
        + str(n)
        + ",[$2];",
        "r,r,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _proxy(*, loc=None, ip=None):
    vb._asm(None, [], "fence.proxy.async.shared::cta;", "", True, loc=loc, ip=ip)


@dsl_user_op
def _store4(addr, words, *, loc=None, ip=None):
    vb._asm(
        None,
        [vb._iv(addr, loc=loc, ip=ip)] + [vb._iv(v, loc=loc, ip=ip) for v in words],
        "st.shared.v4.b32 [$0],{$1,$2,$3,$4};",
        "r,r,r,r,r",
        True,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _key(
    packed,
    stride,
    token,
    lane,
    nw,
    nb,
    key_eps,
    k_out,
    s_out,
    cache,
    pstride,
    logical,
    slots,
    scales,
):
    words = fp._ld_v4_b32(packed + Int64(token * stride + 2112 + lane * 8) * 2)
    ks = fp._ld_relaxed_s64(slots + Int64(token) * 8)
    ss = fp._ld_relaxed_s64(scales + Int64(token) * 8)
    scale, low, high = fp._norm_quant_row(
        words, nw + Int64(lane) * 32, nb + Int64(lane) * 32, key_eps
    )
    fp._st_v2_b32(k_out + Int64(token * 128 + lane * 8), low, high)
    if lane == 0:
        fp._st_f32(s_out + Int64(token) * 4, scale)
    if ks >= 0 and ss >= 0:
        pg = ks // logical
        dst = cache + pg * pstride + (ks - pg * logical) + Int64(lane) * 8
        fp._st_b32(dst, low)
        fp._st_b32(dst + 4, high)
        if lane == 0:
            pg = ss // logical
            fp._st_f32(cache + pg * pstride + (ss - pg * logical), scale)


class K31IndexFrontKernel:
    """Four K partitions per 128-channel head group, with twelve K tiles in registers."""

    parts = 4
    width = 384
    owned = 2
    reg = 12

    @cute.jit
    def __call__(
        self,
        raw: Int64,
        weight: Int64,
        gamma: Int64,
        nw: Int64,
        nb: Int64,
        cache: Int64,
        slots: Int64,
        scales: Int64,
        index_query_out: Int64,
        index_key_out: Int64,
        key_scale_out: Int64,
        head_weight_out: Int64,
        qb: Int64,
        latent: Int64,
        kv_weight: Int64,
        stride: Int32,
        pstride: Int64,
        logical: Int64,
        eps: Float32,
        key_eps: Float32,
        alpha: Float32,
        kv_eps: Float32,
        stream: cuda.CUstream,
    ):
        width = self.width
        parts = self.parts

        @cute.struct
        class Storage:
            weight: cute.struct.Align[
                cute.struct.MemRange[Int32, max(1, 128 * (width // 16 - self.reg) * 8)], 128
            ]
            x: cute.struct.Align[cute.struct.MemRange[Int32, 8 * width // 2], 128]
            sums: cute.struct.MemRange[Float32, parts * 8]
            partial: cute.struct.Align[cute.struct.MemRange[Float32, 8 * 128], 128]
            recv: cute.struct.Align[cute.struct.MemRange[Float32, 8 * 128], 128]
            ready_w: cutlass.Int64
            ready_sq: cutlass.Int64
            ready_out: cutlass.Int64

        self.storage = Storage
        self.kernel(
            raw,
            weight,
            gamma,
            nw,
            nb,
            cache,
            slots,
            scales,
            index_query_out,
            index_key_out,
            key_scale_out,
            head_weight_out,
            qb,
            latent,
            kv_weight,
            stride,
            pstride,
            logical,
            eps,
            key_eps,
            alpha,
            kv_eps,
        ).launch(
            grid=(parts, 41, 1),
            block=(256, 1, 1),
            cluster=(parts, 1, 1),
            smem=Storage.size_in_bytes(),
            use_pdl=True,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        raw: Int64,
        weight: Int64,
        gamma: Int64,
        nw: Int64,
        nb: Int64,
        cache: Int64,
        slots: Int64,
        scales: Int64,
        index_query_out: Int64,
        index_key_out: Int64,
        key_scale_out: Int64,
        head_weight_out: Int64,
        qb: Int64,
        latent: Int64,
        kv_weight: Int64,
        stride: Int32,
        pstride: Int64,
        logical: Int64,
        eps: Float32,
        key_eps: Float32,
        alpha: Float32,
        kv_eps: Float32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        shard, head, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        mem = utils.SmemAllocator().allocate(self.storage)
        shard_width = self.width
        partitions = self.parts
        owned = self.owned
        weight_smem = mem.weight.data_ptr()
        input_smem = mem.x.data_ptr()
        squares = cute.make_tensor(mem.sums.data_ptr(), cute.make_layout((partitions * 8,)))
        partial = cute.make_tensor(mem.partial.data_ptr(), cute.make_layout((1024,)))
        received = cute.make_tensor(mem.recv.data_ptr(), cute.make_layout((1024,)))
        if thread == 0:
            cute.arch.mbarrier_init(mem.ready_w, 1)
            cute.arch.mbarrier_arrive_and_expect_tx(
                mem.ready_w, (shard_width // 16 - self.reg) * 4096
            )
            cute.arch.mbarrier_init(mem.ready_sq, 1)
            cute.arch.mbarrier_arrive_and_expect_tx(mem.ready_sq, partitions * 8 * 4)
            cute.arch.mbarrier_init(mem.ready_out, 1)
            cute.arch.mbarrier_arrive_and_expect_tx(mem.ready_out, 8 * 128 * 4)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        cute.arch.cluster_arrive_relaxed()
        kt = cutlass.const_expr(shard_width // 16)
        weight_registers = cute.make_rmem_tensor((max(1, self.reg), 4), Int32)
        weight_base = (
            weight + Int64((head * partitions + shard) * 8 * kt * 32 + warp * 32 + lane) * 16
        )
        for z in cutlass.range_constexpr(self.reg):
            wa = norm._ldg_v4(weight_base + Int64(z) * 4096, True)
            for jj in cutlass.range_constexpr(4):
                weight_registers[z, jj] = wa[jj]
        if thread == 0:
            _bulk(
                weight_smem.toint(),
                weight + Int64((head * partitions + shard) * kt + self.reg) * 4096,
                (kt - self.reg) * 4096,
                mem.ready_w.toint(),
            )
        vcount = cutlass.const_expr((shard_width // 8 + 31) // 32)
        gains = cute.make_rmem_tensor((vcount, 8), Float32)
        vals = cute.make_rmem_tensor((vcount, 8), Float32)
        for j in cutlass.range_constexpr(vcount):
            vi = 32 * j + lane
            if vi < shard_width // 8:
                gamma_words = fp._ld_v4_b32(gamma + Int64(shard * shard_width + vi * 8) * 2)
                for z in cutlass.range_constexpr(4):
                    gains[j, z * 2], gains[j, z * 2 + 1] = norm._unpack_bf16x2(gamma_words[z])
        # Immutable weight transfers can overlap the producing projection.
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        total = Float32(0.0)
        for j in cutlass.range_constexpr(vcount):
            vi = 32 * j + lane
            if vi < shard_width // 8:
                x_words = fp._ld_v4_b32(
                    raw + Int64(warp * stride + shard * shard_width + vi * 8) * 2
                )
                for z in cutlass.range_constexpr(4):
                    va, vb_ = norm._unpack_bf16x2(x_words[z])
                    vals[j, 2 * z] = va
                    vals[j, 2 * z + 1] = vb_
                    total = norm._fma(va, va, total)
                    total = norm._fma(vb_, vb_, total)
        total = norm._warp_sum(total)
        cute.arch.cluster_wait()
        if lane < partitions:
            norm._st_async_b32(
                (mem.sums.data_ptr() + shard * 8 + warp).toint(), lane, mem.ready_sq.toint(), total
            )
        cute.arch.mbarrier_wait(mem.ready_sq, 0)
        total = Float32(0.0)
        for peer in cutlass.range_constexpr(partitions):
            total += squares[peer * 8 + warp]
        inv = cute.math.rsqrt(total / Float32(1536.0) + eps, fastmath=True)
        for j in cutlass.range_constexpr(vcount):
            vi = 32 * j + lane
            if vi < shard_width // 8:
                normalized_words = [
                    norm._pack_bf16x2(
                        vals[j, 2 * z] * inv * gains[j, 2 * z],
                        vals[j, 2 * z + 1] * inv * gains[j, 2 * z + 1],
                    )
                    for z in range(4)
                ]
                xi = vi // 2 * 8 * 8 + warp * 8 + vi % 2 * 4
                _store4((input_smem + xi).toint(), normalized_words)
        # One cluster also publishes the normalized latent and its unmodified rotary tail.
        if (shard == 0) & (head == 31):
            values = cute.make_rmem_tensor((16,), Float32)
            kv_gains = cute.make_rmem_tensor((16,), Float32)
            for chunk in cutlass.range_constexpr(2):
                idx = chunk * 256 + lane * 8
                xw = fp._ld_v4_b32(raw + Int64(warp * stride + 1536 + idx) * 2)
                ww = fp._ld_v4_b32(kv_weight + Int64(idx) * 2)
                for jj in cutlass.range_constexpr(4):
                    values[8 * chunk + 2 * jj], values[8 * chunk + 2 * jj + 1] = (
                        norm._unpack_bf16x2(xw[jj])
                    )
                    kv_gains[8 * chunk + 2 * jj], kv_gains[8 * chunk + 2 * jj + 1] = (
                        norm._unpack_bf16x2(ww[jj])
                    )
            xv = values.load()
            from_sum = qnorm_mod.row_reduce_sum_multirow(xv * xv, 32, None, None, 1)
            rinv = cute.math.rsqrt(from_sum / Float32(512.0) + kv_eps, fastmath=True)
            for chunk in cutlass.range_constexpr(2):
                idx = chunk * 256 + lane * 8
                normalized_kv = [
                    norm._pack_bf16x2(
                        values[chunk * 8 + 2 * jj] * rinv * kv_gains[chunk * 8 + 2 * jj],
                        values[chunk * 8 + 2 * jj + 1] * rinv * kv_gains[chunk * 8 + 2 * jj + 1],
                    )
                    for jj in range(4)
                ]
                fp._st_v4_b32(latent + Int64(warp * 576 + idx) * 2, normalized_kv)
            if lane < 8:
                rotary = fp._ld_v4_b32(raw + Int64(warp * stride + 2048 + lane * 8) * 2)
                fp._st_v4_b32(latent + Int64(warp * 576 + 512 + lane * 8) * 2, rotary)
        if (shard == 0) & (head < 4) & (warp == 0):
            _key(
                raw,
                stride,
                head * 2 + lane // 16,
                lane % 16,
                nw,
                nb,
                key_eps,
                index_key_out,
                key_scale_out,
                cache,
                pstride,
                logical,
                slots,
                scales,
            )
        cute.arch.mbarrier_wait(mem.ready_w, 0)
        cute.arch.barrier()
        a = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
        for kk in cutlass.range_constexpr(shard_width // 16):
            if cutlass.const_expr(kk < self.reg):
                av = tuple((weight_registers[kk, jj] for jj in range(4)))
            else:
                idx = ((kk - self.reg) * 256 + warp * 32 + lane) * 4
                av = norm._lds_v4_b32((weight_smem + idx).toint())
            bi = kk * 64 + lane % 8 * 8 + lane // 8 % 2 * 4
            bv = _matrix_words((input_smem + bi).toint(), 2)
            a = _accumulate(av, bv, a)
        for z in cutlass.range_constexpr(4):
            row = warp * 16 + lane // 4 + z // 2 * 8
            tok = lane % 4 * 2 + z % 2
            partial[tok * 128 + row] = a[z]
        _proxy()
        cute.arch.barrier()
        if thread < partitions:
            dst = _mapa_shared_cluster_addr(
                (mem.recv.data_ptr() + shard * owned * 128).toint(), thread
            )
            bar = _mapa_shared_cluster_addr(mem.ready_out.toint(), thread)
            _send(
                dst, (mem.partial.data_ptr() + thread * owned * 128).toint(), owned * 128 * 4, bar
            )
        cute.arch.mbarrier_wait(mem.ready_out, 0)
        if warp < (owned + 1) // 2:
            pair = thread // 16
            local_token = pair % owned
            tok = shard * owned + local_token
            col = lane % 16 * 8
            words = cute.make_rmem_tensor((4,), Int32)
            for z in cutlass.range_constexpr(4):
                v0 = Float32(0.0)
                v1 = Float32(0.0)
                for peer in cutlass.range_constexpr(partitions):
                    base = (peer * owned + local_token) * 128 + col + 2 * z
                    v0 += received[base]
                    v1 += received[base + 1]
                words[z] = norm._pack_bf16x2(v0, v1)
            if head < 32:
                scale, low, high = fp._quant_row(tuple((words[z] for z in range(4))))
                if pair < owned:
                    fp._st_v2_b32(index_query_out + Int64((tok * 32 + head) * 128 + col), low, high)
                    if col == 0:
                        wv = fp._ld_bf16_as_f32(raw + Int64(tok * stride + 2240 + head) * 2)
                        fp._st_f32(
                            head_weight_out + Int64(tok * 32 + head) * 4,
                            fp._weight(wv, scale, alpha),
                        )
            elif pair < owned:
                fp._st_v4_b32(
                    qb + Int64(tok * 1152 + (head - 32) * 128 + col) * 2,
                    tuple((words[z] for z in range(4))),
                )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()


K31IndexFrontKernel.kernel.set_name_prefix(
    K31IndexFrontKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def pack_weight(weight: torch.Tensor) -> torch.Tensor:
    """Group each head's 128 output rows into four K quarters and eight MMA warps."""
    return (
        weight.reshape(41, 8, 2, 8, 4, 24, 2, 4, 2).permute(0, 4, 5, 1, 3, 7, 6, 2, 8).contiguous()
    )


def pack_weight_into(
    index_weight: torch.Tensor, query_weight: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Pack ``[index_weight; query_weight]`` into ``out`` in place when given, else allocate."""
    packed = pack_weight(torch.cat((index_weight, query_weight), dim=0))
    if out is None:
        return packed
    out.copy_(packed)
    return out


def unpack_weight(packed: torch.Tensor) -> torch.Tensor:
    """Invert :func:`pack_weight` back to ``[5248, 1536]`` (4096 index + 1152 MLA query rows)."""
    return packed.permute(0, 3, 7, 4, 1, 2, 6, 5, 8).contiguous().reshape(5248, 1536)


@functools.cache
def _compiled(device):
    with torch.cuda.device(device):
        return cute.compile(
            K31IndexFrontKernel(),
            *[Int64(1 << 24)] * 15,
            Int32(3040),
            Int64(8448),
            Int64(8448),
            Float32(1e-06),
            Float32(1e-06),
            Float32(1.0),
            Float32(1e-06),
            cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
        )


def run(
    raw,
    weight,
    gamma,
    key_weight,
    key_bias,
    cache,
    slots,
    scale_slots,
    eps,
    key_eps,
    alpha,
    kv_weight,
    kv_eps,
):
    queries = raw.new_empty((8, 32, 128), dtype=torch.float8_e4m3fn)
    keys = raw.new_empty((8, 128), dtype=queries.dtype)
    key_scales = raw.new_empty((8, 1), dtype=torch.float32)
    head_weights = raw.new_empty((8, 32), dtype=torch.float32)
    mla_query = raw.new_empty((8, 1152))
    latent = raw.new_empty((8, 576))
    tensors = (
        raw,
        weight,
        gamma,
        key_weight,
        key_bias,
        cache,
        slots,
        scale_slots,
        queries,
        keys,
        key_scales,
        head_weights,
        mla_query,
        latent,
        kv_weight,
    )
    _compiled(raw.device)(
        *[Int64(t.data_ptr()) for t in tensors],
        Int32(raw.stride(0)),
        Int64(cache.stride(0)),
        Int64(cache.shape[1] * 132),
        Float32(eps),
        Float32(key_eps),
        Float32(alpha),
        Float32(kv_eps),
        cuda.CUstream(torch.cuda.current_stream(raw.device).cuda_stream),
    )
    return ([queries, keys, key_scales, head_weights], mla_query, latent)
