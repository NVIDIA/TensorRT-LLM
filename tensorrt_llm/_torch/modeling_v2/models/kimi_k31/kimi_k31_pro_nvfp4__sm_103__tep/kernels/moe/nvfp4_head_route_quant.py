# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 NVFP4 TEP sharded MoE head above the front's rows: the head all-gather and the NVFP4 MoE prologue in one
launch (patch 63).

Above the MoE front's 32 rows the NVFP4 TEP MoE runs, before its routed experts, the sharded head's slice GEMM, the head
all-gather (:class:`MoeHeadGatherKernel`: gathered ``logits [M, 896]`` FP32 and ``latent [M, 3584]`` BF16 in global
memory), then the NVFP4 MoE prologue (:class:`Nvfp4MoePrologueKernel`: the top-16 with the runner's weights at unit
scale and NVFP4 group-16 quantization, reading them back) and the experts' runner sort: four launches, each waiting for
the previous grid. The MXFP4 target folds its MXFP8 prologue into the all-gather (:class:`MoeHeadRouteQuantKernel`);
these are the NVFP4 counterparts:

* :class:`MoeHeadRouteQuantNvfp4Kernel`: :class:`MoeHeadRouteQuantKernel`'s workers, slices, Lamport protocol and
  routing (``select_token`` on the polled logits, the runner's weights, unit scale) with the NVFP4 prologue's
  quantization: one thread per 16-element block polls its two vectors (one rank's slice: ``3584 / W`` is whole
  blocks) and quantizes them in registers with :func:`_nvfp4_quant_block`'s instructions (E4M3FN scale of ``amax *
  rcp(6) * global scale``, E2M1 round to nearest even, linear row-major scales), one row per quantization CTA;
* :class:`MoeHeadPollRouteQuantNvfp4Kernel`: the same on slices the push GEMM (:class:`HeadShardPushGemm`) multicast
  itself, with :class:`MoeHeadPollRouteQuantKernel`'s ordering (workers start without waiting; the updater waits).

Bits. The gather stores the polled (sanitized) words verbatim into ``logits`` / ``latent`` and the prologue routes and
quantizes exactly those values with the same selection code and the same quantization instructions, so the outputs are
the gather followed by ``k31_nvfp4_moe_prologue(logits, bias, 1.0, latent, global_scale, runner_weights=True)`` bit
for bit (``-0.0`` words arrive as ``+0.0`` in both).
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cutlass_dsl import dsl_user_op

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm import lamport_ar as _lam
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.moe_head_shard import (  # noqa: E501
    _UNIT_SCALE_BITS,
    LATENT_ROWS,
    MoeHeadRouteQuantKernel,
    _gather_args,
    gather_bytes,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.route_ptx import (
    _asm,
    _fv,
    _iv,
    _lv,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.route_tail import (
    _WIDE_BIAS_WORDS,
    NUM_EXPERTS,
    TOP_K,
    _ld_nc_v4_f32,
    _rcp_approx_ftz,
    _st_global_b16,
    _st_global_b32,
    _sts_v4_f32,
)

from . import nvfp4_prologue as _np

#: NVFP4 block (one E4M3FN scale per 16 elements).
NVFP4_BLOCK = _np.NVFP4_SF_VEC_SIZE
#: NVFP4 blocks of a latent row.
ROW_BLOCKS = LATENT_ROWS // NVFP4_BLOCK
#: Rows a quantization CTA owns (one block per thread).
QUANT_ROWS = 1

_LD_PAIR = "ld.global.v4.b32 {w0, w1, w2, w3}, [$0];\nld.global.v4.b32 {w4, w5, w6, w7}, [$0+16];"
_BLOCK_PTX = _np._nvfp4_block_ptx()
if _LD_PAIR not in _BLOCK_PTX:  # pragma: no cover - the prologue's PTX changed shape
    raise RuntimeError(
        "nvfp4_head_route_quant: the NVFP4 prologue's block PTX no longer loads two vectors"
    )
#: :func:`_nvfp4_quant_block`'s PTX with the 8 words as operands ``$6..$13`` instead of loads from ``[$0]``: every
#: other instruction (amax, scale, E4M3 / E2M1 conversions, stores) is the prologue's text, so the same bits.
_REGS_PTX = _BLOCK_PTX.replace(_LD_PAIR, "\n".join(f"mov.b32 w{i}, ${6 + i};" for i in range(8)))


@dsl_user_op
def _nvfp4_quant_regs(words, dst, sf_dst, rcp6, sf_scale, rcp_sf_scale, *, loc=None, ip=None):
    """:func:`_nvfp4_quant_block` of 16 BF16 values held in registers: ``words`` are their 8 words (element ``2 i`` in
    the low half of word ``i``), the same arithmetic and stores (8 packed E2M1 bytes at ``dst``, one E4M3FN scale
    byte at ``sf_dst``)."""
    _asm(
        None,
        [
            _lv(Int64(0), loc=loc, ip=ip),
            _lv(dst, loc=loc, ip=ip),
            _lv(sf_dst, loc=loc, ip=ip),
            _fv(rcp6, loc=loc, ip=ip),
            _fv(sf_scale, loc=loc, ip=ip),
            _fv(rcp_sf_scale, loc=loc, ip=ip),
        ]
        + [_iv(w, loc=loc, ip=ip) for w in words],
        _REGS_PTX,
        "l,l,l,f,f,f" + ",r" * 8,
        loc=loc,
        ip=ip,
    )


class MoeHeadRouteQuantNvfp4Kernel(MoeHeadRouteQuantKernel):
    """The head all-gather and the NVFP4 MoE prologue in one launch: ``topk_ids [m, 16]``, the runner's
    ``topk_weights [m, 16]`` BF16, ``x_fp4 [m, 1792]`` packed E2M1 and ``x_sf [m, 224]`` linear E4M3FN of every row,
    straight from the Lamport buffer (see the module docstring). Grid: ``ceil(m / 8)`` route CTAs, ``m`` quantization
    CTAs (one row each, one 16-element block per thread), the updater CTA."""

    def __init__(
        self,
        world: int,
        router_pad: int,
        latent_pad: int,
        use_pdl: bool,
        router_planes: int = 1,
        latent_planes: int = 1,
    ):
        super().__init__(world, router_pad, latent_pad, use_pdl, router_planes, latent_planes)
        if self.g.lw % NVFP4_BLOCK:
            raise ValueError(f"world {world}: a rank's latent slice is not whole NVFP4 blocks")
        self.quant_rows = QUANT_ROWS
        self.row_blocks = ROW_BLOCKS
        self.push_rounds_latent = -(-self.quant_rows * self.latent_vecs // self.threads)
        if self.quant_rows * self.row_blocks > self.threads:
            raise ValueError("a quantization CTA holds one NVFP4 block per thread")

    @cute.jit
    def __call__(
        self,
        router_in: Int64,
        latent_in: Int64,
        uc_local: Int64,
        mc_base: Int64,
        flags: Int64,
        bias_addr: Int64,
        ids_addr: Int64,
        vals_addr: Int64,
        xq_addr: Int64,
        xsf_addr: Int64,
        gs_addr: Int64,
        m: Int32,
        rank: Int32,
        stream: cuda.CUstream,
    ):
        scratch_words = self.topk_words
        stage_words = self.tokens * NUM_EXPERTS

        @cute.struct
        class SharedStorage:
            scratch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, scratch_words], 16]
            stage: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, stage_words], 16]

        self.shared_storage = SharedStorage
        route_ctas = (m + (self.tokens - 1)) // self.tokens
        quant_ctas = (m + (self.quant_rows - 1)) // self.quant_rows
        self.kernel(
            router_in,
            latent_in,
            uc_local,
            mc_base,
            flags,
            bias_addr,
            ids_addr,
            vals_addr,
            xq_addr,
            xsf_addr,
            gs_addr,
            m,
            rank,
            route_ctas,
        ).launch(
            grid=(route_ctas + quant_ctas + 1, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def quant_nvfp4(
        self,
        uc: Int64,
        r_begin: Int32,
        r_end: Int32,
        xq_addr: Int64,
        xsf_addr: Int64,
        rcp6: Float32,
        sf_scale: Float32,
        rcp_sf_scale: Float32,
        tidx: Int32,
    ):
        """NVFP4 block ``tidx % 224`` of row ``r_begin + tidx // 224``: its 2 vectors (one rank's slice) polled
        together (both loaded again until each has arrived), quantized in registers."""
        if tidx < (r_end - r_begin) * self.row_blocks:
            rl = tidx // self.row_blocks
            blk = tidx - rl * self.row_blocks
            row = r_begin + rl
            v0 = blk * NVFP4_BLOCK
            q = v0 // self.g.lw
            addr = (
                uc
                + Int64(row) * (self.g.vecs * 16)
                + Int64(q * self.g.own_vecs + self.g.rv + (v0 - q * self.g.lw) // 8) * 16
            )
            words = []
            for k in cutlass.range_constexpr(2):
                v = _lam.ld_volatile_v4(addr + Int64(16 * k))
                words.extend([v[0], v[1], v[2], v[3]])
            pending = (_lam.clean4(*words[0:4]) & _lam.clean4(*words[4:8])) == 0
            while pending:
                words = []
                for k in cutlass.range_constexpr(2):
                    v = _lam.ld_volatile_v4(addr + Int64(16 * k))
                    words.extend([v[0], v[1], v[2], v[3]])
                pending = (_lam.clean4(*words[0:4]) & _lam.clean4(*words[4:8])) == 0
            _nvfp4_quant_regs(
                words,
                xq_addr + Int64(row) * Int64(LATENT_ROWS // 2) + Int64(blk * 8),
                xsf_addr + Int64(row) * Int64(self.row_blocks) + Int64(blk),
                rcp6,
                sf_scale,
                rcp_sf_scale,
            )

    @cute.jit
    def route_tokens(
        self,
        uc: Int64,
        t_begin: Int32,
        t_end: Int32,
        stage: Int32,
        bias_smem: Int32,
        ids_addr: Int64,
        vals_addr: Int64,
        tidx: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Poll tokens ``[t_begin, t_end)``'s logits into the stage and route them (MoeHeadRouteQuantKernel's code)."""
        self.gather_logits(uc, t_begin, t_end, stage, tidx)
        cute.arch.barrier()
        cand_all = bias_smem + _WIDE_BIAS_WORDS * 4
        top_all = cand_all + self.cand_words * 4
        team = warp
        cand_smem = cand_all + team * (self.region_slots * 16)
        top_smem = top_all + team * (TOP_K * 8)
        # select_token's logits_addr: the stage, offset by the CTA's first token (see load_logits)
        logits = Int64(stage) - Int64(t_begin) * Int64(NUM_EXPERTS * 4)
        for token in cutlass.range(t_begin + team, t_end, self.teams, unroll=1):
            expert, weight = self.select_token(
                token,
                lane,
                logits,
                bias_smem,
                Int64(_UNIT_SCALE_BITS),
                cand_smem,
                top_smem,
            )
            if lane < TOP_K:
                out = token * TOP_K + lane
                _st_global_b32(ids_addr + Int64(out * 4), expert)
                _st_global_b16(vals_addr + Int64(out * 2), weight)

    @cute.kernel
    def kernel(
        self,
        router_in: Int64,
        latent_in: Int64,
        uc_local: Int64,
        mc_base: Int64,
        flags: Int64,
        bias_addr: Int64,
        ids_addr: Int64,
        vals_addr: Int64,
        xq_addr: Int64,
        xsf_addr: Int64,
        gs_addr: Int64,
        m: Int32,
        rank: Int32,
        route_ctas: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        workers = route_ctas + (m + (self.quant_rows - 1)) // self.quant_rows
        arrivals = _lam.arrivals_addr(flags)
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        bias_smem = storage.scratch.data_ptr().toint()
        stage = storage.stage.data_ptr().toint()
        routes = cta < route_ctas
        if routes:
            # The bias is a weight: stage it before waiting on the previous grid.
            for e4 in cutlass.range(tidx, NUM_EXPERTS // 4, self.threads, unroll=1):
                v = _ld_nc_v4_f32(bias_addr + Int64(e4 * 16))
                _sts_v4_f32(bias_smem + e4 * 16, v[0], v[1], v[2], v[3])
        # The GEMM outputs and the rotation state are the previous grids' (the previous call's included).
        if cutlass.const_expr(self.use_pdl):
            _lam.griddepcontrol_wait()
        if cta == workers:
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_launch_dependents()
            if tidx == 0:
                cur, _, nbytes, _, _, _, _, _ = _lam.lamport_state(flags)
                arrived = _lam.ld_acquire_u32(arrivals)
                while arrived < workers:
                    arrived = _lam.ld_acquire_u32(arrivals)
                _lam.st_v4(flags, (cur + 1) % _lam.NUM_BUFFERS, cur, nbytes, Int32(1))
                _lam.st_v4(flags + Int64(16), m * (self.g.vecs * 16), Int32(0), Int32(0), Int32(0))
                _lam.st_u32(arrivals, Int32(0))
        else:
            cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(flags)
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_launch_dependents()
            cute.arch.barrier()
            if tidx == 0:
                _lam.red_release_add(arrivals, Int32(1))
            uc = _lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes)
            mc = _lam.stage_addr(mc_base, cur, Int32(0), 1, nbytes)
            if routes:
                t_begin = cta * self.tokens
                t_end = t_begin + self.tokens
                if t_end > m:
                    t_end = m
                self.push_own(
                    router_in, latent_in, mc, m, rank, t_begin, t_end - t_begin, True, tidx
                )
                self.route_tokens(
                    uc, t_begin, t_end, stage, bias_smem, ids_addr, vals_addr, tidx, warp, lane
                )
            else:
                r_begin = (cta - route_ctas) * self.quant_rows
                r_end = r_begin + self.quant_rows
                if r_end > m:
                    r_end = m
                self.push_own(
                    router_in, latent_in, mc, m, rank, r_begin, r_end - r_begin, False, tidx
                )
                rcp6 = _rcp_approx_ftz(Float32(6.0))
                sf_scale = _np._ld_global_nc_f32(gs_addr)
                rcp_sf_scale = _rcp_approx_ftz(sf_scale)
                self.quant_nvfp4(
                    uc, r_begin, r_end, xq_addr, xsf_addr, rcp6, sf_scale, rcp_sf_scale, tidx
                )
            # Re-arm the previous call's buffer (every stage it used).
            _lam.clear_dirty_stages(
                uc_local,
                dirty,
                nbytes,
                dstages,
                c0,
                c1,
                c2,
                c3,
                cta * self.threads + tidx,
                workers * self.threads,
            )


MoeHeadRouteQuantNvfp4Kernel.kernel.set_name_prefix(
    MoeHeadRouteQuantNvfp4Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class MoeHeadPollRouteQuantNvfp4Kernel(MoeHeadRouteQuantNvfp4Kernel):
    """:class:`MoeHeadRouteQuantNvfp4Kernel` for slices the push GEMM multicast itself (:class:`HeadShardPushGemm`,
    the multi-accumulator configs): the same workers, routing and NVFP4 quantization on the polled rows, without the
    push, and :class:`MoeHeadPollRouteQuantKernel`'s ordering (workers start without waiting for the GEMM; the
    updater alone waits for it, then for the workers, and advances the rotation state)."""

    @cute.kernel
    def kernel(
        self,
        router_in: Int64,
        latent_in: Int64,
        uc_local: Int64,
        mc_base: Int64,
        flags: Int64,
        bias_addr: Int64,
        ids_addr: Int64,
        vals_addr: Int64,
        xq_addr: Int64,
        xsf_addr: Int64,
        gs_addr: Int64,
        m: Int32,
        rank: Int32,
        route_ctas: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        workers = route_ctas + (m + (self.quant_rows - 1)) // self.quant_rows
        arrivals = _lam.arrivals_addr(flags)
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        bias_smem = storage.scratch.data_ptr().toint()
        stage = storage.stage.data_ptr().toint()
        routes = cta < route_ctas
        if routes:
            for e4 in cutlass.range(tidx, NUM_EXPERTS // 4, self.threads, unroll=1):
                v = _ld_nc_v4_f32(bias_addr + Int64(e4 * 16))
                _sts_v4_f32(bias_smem + e4 * 16, v[0], v[1], v[2], v[3])
        if cta == workers:
            # The updater alone waits for the GEMM: its CTAs read the state after their own wait, so the state may
            # only change once it has completed.
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_launch_dependents()
                _lam.griddepcontrol_wait()
            if tidx == 0:
                cur, _, nbytes, _, _, _, _, _ = _lam.lamport_state(flags)
                arrived = _lam.ld_acquire_u32(arrivals)
                while arrived < workers:
                    arrived = _lam.ld_acquire_u32(arrivals)
                _lam.st_v4(flags, (cur + 1) % _lam.NUM_BUFFERS, cur, nbytes, Int32(1))
                _lam.st_v4(flags + Int64(16), m * (self.g.vecs * 16), Int32(0), Int32(0), Int32(0))
                _lam.st_u32(arrivals, Int32(0))
        else:
            # Resident only once the GEMM's token warps have passed their wait: the state is this call's.
            cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(flags)
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_launch_dependents()
            cute.arch.barrier()
            if tidx == 0:
                _lam.red_release_add(arrivals, Int32(1))
            # Re-arm the previous call's buffer (every stage it used) while the GEMM still runs.
            _lam.clear_dirty_stages(
                uc_local,
                dirty,
                nbytes,
                dstages,
                c0,
                c1,
                c2,
                c3,
                cta * self.threads + tidx,
                workers * self.threads,
            )
            uc = _lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes)
            if routes:
                t_begin = cta * self.tokens
                t_end = t_begin + self.tokens
                if t_end > m:
                    t_end = m
                self.route_tokens(
                    uc, t_begin, t_end, stage, bias_smem, ids_addr, vals_addr, tidx, warp, lane
                )
            else:
                r_begin = (cta - route_ctas) * self.quant_rows
                r_end = r_begin + self.quant_rows
                if r_end > m:
                    r_end = m
                rcp6 = _rcp_approx_ftz(Float32(6.0))
                sf_scale = _np._ld_global_nc_f32(gs_addr)
                rcp_sf_scale = _rcp_approx_ftz(sf_scale)
                self.quant_nvfp4(
                    uc, r_begin, r_end, xq_addr, xsf_addr, rcp6, sf_scale, rcp_sf_scale, tidx
                )


MoeHeadPollRouteQuantNvfp4Kernel.kernel.set_name_prefix(
    MoeHeadPollRouteQuantNvfp4Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compiled(world: int, router_pad: int, latent_pad: int, use_pdl: bool, router_planes: int,
              latent_planes: int, poll: bool):  # fmt: skip
    cls = MoeHeadPollRouteQuantNvfp4Kernel if poll else MoeHeadRouteQuantNvfp4Kernel
    kernel = cls(world, router_pad, latent_pad, use_pdl, router_planes, latent_planes)
    a = Int64(1 << 20)
    return cute.compile(
        kernel,
        *([a] * 11),
        Int32(1),
        Int32(0),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


#: Compiled variants: ``(world, router_pad, latent_pad, use_pdl, router_planes, latent_planes, poll)``.
_COMPILED_KEYS: set = set()


def _key(
    world: int, out_router: torch.Tensor, out_latent: torch.Tensor, use_pdl: bool, poll: bool
) -> tuple:
    rp, lp, rn, ln = _gather_args(out_router, out_latent)
    return (world, rp, lp, bool(use_pdl), rn if not poll else 1, ln if not poll else 1, bool(poll))


def compile_nvfp4_head_route_quant(
    world: int,
    out_router: torch.Tensor,
    out_latent: torch.Tensor,
    use_pdl: bool,
    poll: bool = False,
) -> None:
    """Compile the fused all-gather + NVFP4 prologue (``poll``: its push-GEMM variant) of a group of ``world`` ranks
    for these GEMM output planes (before CUDA-graph capture), without launching it."""
    key = _key(world, out_router, out_latent, use_pdl, poll)
    _compiled(*key)
    _COMPILED_KEYS.add(key)


def is_nvfp4_head_route_quant_compiled(
    world: int,
    out_router: torch.Tensor,
    out_latent: torch.Tensor,
    use_pdl: bool,
    poll: bool = False,
) -> bool:
    return _key(world, out_router, out_latent, use_pdl, poll) in _COMPILED_KEYS


def run_nvfp4_head_route_quant(
    ws: "_lam.LamportWorkspace",
    out_router: torch.Tensor,
    out_latent: torch.Tensor,
    bias: torch.Tensor,
    global_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    x_fp4: torch.Tensor,
    x_sf: torch.Tensor,
    use_pdl: bool = True,
    poll: bool = False,
) -> None:
    """Gather every rank's head slice (``poll``: the slices the push GEMM right before it multicast) and run the NVFP4
    MoE prologue on it in one launch: ``topk_ids [M, 16]`` int32, ``topk_weights [M, 16]`` BF16 (the runner's
    weights, unit scale), ``x_fp4 [M, 1792]`` uint8 and ``x_sf [M, 224]`` uint8 (linear E4M3FN) from the GEMM output
    planes (:func:`head_planes`), the FP32 correction ``bias [896]`` and the FP32 ``global_scale [1]``."""
    m = topk_ids.shape[0]
    need = gather_bytes(m, ws.world)
    if need > ws.bytes_per_buffer:
        raise ValueError(f"Lamport buffer of {ws.bytes_per_buffer} B too small for {m} head rows")
    key = _key(ws.world, out_router, out_latent, use_pdl, poll)
    fn = _compiled(*key)
    _COMPILED_KEYS.add(key)
    fn(
        Int64(0 if poll else out_router.data_ptr()),
        Int64(0 if poll else out_latent.data_ptr()),
        Int64(ws.uc_local),
        Int64(ws.mc_base),
        Int64(ws.flags.data_ptr()),
        Int64(bias.data_ptr()),
        Int64(topk_ids.data_ptr()),
        Int64(topk_weights.data_ptr()),
        Int64(x_fp4.data_ptr()),
        Int64(x_sf.data_ptr()),
        Int64(global_scale.data_ptr()),
        Int32(m),
        Int32(ws.rank),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


__all__ = [
    "MoeHeadPollRouteQuantNvfp4Kernel",
    "MoeHeadRouteQuantNvfp4Kernel",
    "NVFP4_BLOCK",
    "ROW_BLOCKS",
    "compile_nvfp4_head_route_quant",
    "is_nvfp4_head_route_quant_compiled",
    "run_nvfp4_head_route_quant",
]
