# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 GB300 MXFP4 W4A8 MegaMoE CuteDSL kernel runner and symmetric workspace for Kimi K3.1 DEP.

Runs ``quant_kind="mxfp4_mxfp8"`` (W4A8: native MXFP4 weights x MXFP8 UE8M0 activations, BF16
combine; lossless) with the measured SM103 GB300 tactics per bucket, one-round NVLink push dispatch
for decode buckets (<=256 tokens/rank, EP >= 16), and FC1 weight L2 prefetch during dispatch.
"""

from __future__ import annotations

import dataclasses
import weakref
from typing import Any, NamedTuple, Optional, Sequence, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cutlass_dsl import Boolean, Int32, extract_mlir_attributes

from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
    _SF_PADDING_BLOCK,
    _cute_launch_helpers,
    _launch_cluster_configuration,
    _megamoe_barrier_reset_slices,
    _megamoe_tmp_buffer_span,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.api import ImplDesc, ProblemDesc
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.utils import ceil_div, round_up
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.quant_def import CombineFormat, QuantKind
from tensorrt_llm._torch.moe.kernels.megamoe_kernels import BlackwellInferenceMegaMoE
from tensorrt_llm.logger import logger

_DECODE_RUNGS = (16, 40, 56, 80, 108, 120, 138, 160, 192, 256, 384, 512)
_PREFILL_RUNGS = (256, 384, 512, 1024, 2048, 4096)
_REGION_ALIGN = 128

_COMPILED_KERNELS: dict = {}
_LOCAL_WORKSPACES: dict = {}
_FENCED_KEYS: set = set()
_FENCED_REFS: dict = {}
_CAPTURED_SHARED: set = set()


def _pad_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def _current_cu_stream() -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


class _WeightCopyWithPrefetch(cute.CopyAtom):
    """Wrap the FC1 weight TMA copy atom with raw GMEM pointers for dispatch-time L2 prefetch."""

    def __init__(self, copy, weights, scales, packed):
        super().__init__(copy.op, copy._trait)
        self.fields = (copy, weights, scales, packed)

    def __extract_mlir_values__(self):
        return cutlass.extract_mlir_values(self.fields)

    def __extract_mlir_attributes__(self):
        return extract_mlir_attributes(self.fields)

    def __new_from_mlir_values__(self, values):
        return type(self)(*cutlass.new_from_mlir_values(self.fields, values))


class _PrefetchingMainloop:
    """Issue TMA bulk prefetch for the first ``pf_experts`` local experts before FC1 waits on dispatch."""

    def __init__(
        self,
        mainloop,
        gate_up: int,
        hidden: int,
        sf_vec_size: int,
        cluster_width: int,
        cta_count: int,
        pf_experts: int,
    ):
        self.mainloop = mainloop
        self.gate_up = gate_up
        self.hidden = hidden
        self.weight_bytes = gate_up * hidden // 2
        self.scale_bytes = round_up(gate_up, 128) * round_up(hidden // sf_vec_size, 4)
        self.cluster_width = cluster_width
        self.cta_count = cta_count
        self.pf_experts = pf_experts
        self.packed_scales = None

    def __getattr__(self, name):
        return getattr(self.mainloop, name)

    @cute.jit
    def prepare_tma_load_params(self, *, fc1_a, fc1_sfa, **operands):
        params = self.mainloop.prepare_tma_load_params(fc1_a=fc1_a, fc1_sfa=fc1_sfa, **operands)
        packed = self.packed_scales & (
            (fc1_a.stride[0] == self.hidden)
            & (fc1_a.stride[1] == 1)
            & (fc1_a.stride[2] == self.hidden * self.gate_up)
        )
        fc1_copy = _WeightCopyWithPrefetch(
            params[1], fc1_a.iterator, fc1_sfa.iterator, Boolean(packed)
        )
        return (params[0], fc1_copy, *params[2:])

    @cute.jit
    def run_tma_a(self, *, fc1_tma_a_atom, **operands):
        copy, weights, scales, packed = fc1_tma_a_atom.fields
        if packed:
            block = cute.arch.block_idx()
            cta = block[0] + block[2] * Int32(self.cluster_width)
            if cute.arch.lane_idx() == 0:
                for pointer, expert_bytes in (
                    (weights, self.weight_bytes),
                    (scales, self.scale_bytes),
                ):
                    total = self.pf_experts * expert_bytes
                    bytes_per_cta = round_up(ceil_div(total, self.cta_count), 256)
                    base = cute.recast_ptr(pointer, dtype=cutlass.Uint8)
                    for chunk in cutlass.range_constexpr(ceil_div(bytes_per_cta, 32768)):
                        offset = cta * bytes_per_cta + chunk * 32768
                        if offset < total:
                            length = min(32768, bytes_per_cta - chunk * 32768)
                            size = cutlass.min(Int32(length), total - offset)
                            nvvm.cp_async_bulk_prefetch((base + offset).llvm_ptr, size.ir_value())
        self.mainloop.run_tma_a(fc1_tma_a_atom=copy, **operands)


class K31Mxfp4MegaMoEKernel(BlackwellInferenceMegaMoE):
    """Blackwell MegaMoE specialized for Kimi K3.1 MXFP4/W4A8 with one-round push dispatch."""

    def __init__(self, problem, impl, *, enable_one_round: bool = False, pf_experts: int = 0):
        self._enable_one_round = enable_one_round
        self._pf_experts = pf_experts
        super().__init__(problem, impl)

    def _validate_ring_workspace(self) -> None:
        if self.requested_ring_token_blocks:
            # Ring slots retire after the peer drain, which resets the workspace counters.
            self.tail_parity = False
        super()._validate_ring_workspace()

    def _resolve_schedule_hint(self):
        super()._resolve_schedule_hint()
        if (
            self._enable_one_round
            and self.world_size >= 16
            and self.max_tokens_per_rank <= 256
            and not self.internode
            and not self.fc1_activation_per_token_scale
        ):
            self.one_round_dispatch = True

    def _build_mainloop_and_smem(self, problem_desc, resolved_impl_desc):
        mainloop, smem = super()._build_mainloop_and_smem(problem_desc, resolved_impl_desc)
        if self._pf_experts > 0:
            mainloop = _PrefetchingMainloop(
                mainloop,
                self.intermediate_gateup_size,
                self.hidden_size,
                self.sf_vec_size,
                self.cluster_shape_mn[0],
                self.mixed_cga_config.total_cta_cnt,
                self._pf_experts,
            )
        return mainloop, smem

    def name(self):
        n = super().name()
        return f"{n}_k31pf{self._pf_experts}" if self._pf_experts > 0 else n


class K31Mxfp4PrefetchMegaMoEKernel(K31Mxfp4MegaMoEKernel):
    """Capture FC1 scale strides before the engine remaps them so prefetch runs only on packed weights."""

    @cute.jit
    def __call__(
        self,
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        topk_indices: cute.Tensor,
        topk_scores: cute.Tensor,
        fc1_weight: cute.Tensor,
        fc1_weight_sf: cute.Tensor,
        fc2_weight: cute.Tensor,
        fc2_weight_sf: cute.Tensor,
        output_activation: cute.Tensor,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        tmp_buffer: Optional[cute.Pointer],
        peer_rank_ptr_mapper_host,
        stream: cuda.CUstream,
        fc1_alpha=None,
        fc2_alpha=None,
        fc1_norm_const=None,
    ):
        self._mainloop.packed_scales = (fc1_weight_sf.stride[0] == self._mainloop.scale_bytes) & (
            fc1_weight_sf.stride[1] == 1
        )
        super().__call__(
            activation,
            activation_sf,
            topk_indices,
            topk_scores,
            fc1_weight,
            fc1_weight_sf,
            fc2_weight,
            fc2_weight_sf,
            output_activation,
            local_workspace,
            shared_workspace,
            tmp_buffer,
            peer_rank_ptr_mapper_host,
            stream,
            fc1_alpha=fc1_alpha,
            fc2_alpha=fc2_alpha,
            fc1_norm_const=fc1_norm_const,
        )
        self._mainloop.packed_scales = None


@dataclasses.dataclass(frozen=True)
class Mxfp4MegaMoeTactic:
    mma_tiler_mnk: Tuple[int, int, int]
    cluster_shape_mn: Tuple[int, int]
    schedule_policy: Tuple[str, Optional[int]]
    work_id_mode: str
    token_back_mode: str
    fc2_tma_stages: int
    token_in_flag_batch: int
    epi_flag_batches: Tuple[int, int]
    one_round: bool
    pf_experts: int
    weight_evict_first: bool = True
    ring_token_blocks: int = 0
    non_epilogue_registers: Optional[int] = None
    compile_o2: bool = False


def select_tactic(
    quant_kind: str, max_tokens: int, world_size: int, local_experts: int
) -> Mxfp4MegaMoeTactic:
    """Return the measured fastest SM103 GB300 tactic for this quant kind and token bucket."""
    pf = min(8, local_experts)
    one_rd = world_size >= 16 and max_tokens <= 256
    # Use mma_n=64 when average tokens/expert is very low; at DEP16 M>=108 (1728+ tokens) mma_n=128 is faster.
    low_tpe = max_tokens * world_size <= 1280
    # For M=257..512 (2-round high-concurrency decode), keep mma_n=128 while expected tpe
    # (16 * max_tokens / local_experts) <= 112 so per-expert Poisson load fits in one 128-token tile;
    # switch to mma_n=256 above that knee to avoid re-reading weights across two N-tiles.
    single_tile_n128 = max_tokens <= 7 * local_experts
    if quant_kind != "mxfp4_mxfp8":
        raise ValueError(
            f"Kimi MXFP4 DEP MegaMoE supports only mxfp4_mxfp8 (W4A8), got {quant_kind!r}"
        )
    if max_tokens <= 256:
        return Mxfp4MegaMoeTactic(
            mma_tiler_mnk=(256, 64 if low_tpe else 128, 128),
            cluster_shape_mn=(2, 1),
            schedule_policy=("phase_interleave", None),
            work_id_mode="atomic_counter",
            token_back_mode="epi_warps",  # nosec B106
            fc2_tma_stages=1,
            token_in_flag_batch=1,
            epi_flag_batches=(1, 1),
            one_round=one_rd,
            pf_experts=pf if one_rd else 0,
        )
    if max_tokens <= 512:
        if single_tile_n128:
            return Mxfp4MegaMoeTactic(
                mma_tiler_mnk=(256, 128, 128),
                cluster_shape_mn=(2, 1),
                schedule_policy=("phase_interleave", None),
                work_id_mode="atomic_counter",
                token_back_mode="epi_warps",  # nosec B106
                fc2_tma_stages=1,
                token_in_flag_batch=1,
                epi_flag_batches=(1, 1),
                one_round=False,
                pf_experts=pf,
            )
        return Mxfp4MegaMoeTactic(
            mma_tiler_mnk=(256, 256, 128),
            cluster_shape_mn=(2, 1),
            schedule_policy=("grouped", 512),
            work_id_mode="grid_stride",
            token_back_mode="epi_warps",  # nosec B106
            fc2_tma_stages=1,
            token_in_flag_batch=1,
            epi_flag_batches=(1, 1),
            one_round=False,
            pf_experts=pf,
        )
    return Mxfp4MegaMoeTactic(
        mma_tiler_mnk=(256, 256, 128),
        cluster_shape_mn=(2, 1),
        schedule_policy=("phase_interleave", None),
        work_id_mode="atomic_counter",
        token_back_mode="reuse_dispatch_warps",  # nosec B106
        fc2_tma_stages=2,
        token_in_flag_batch=4,
        epi_flag_batches=(2, 4),
        one_round=False,
        pf_experts=0,
    )


def _build_kernel(
    quant_kind: str,
    world_size: int,
    local_experts: int,
    hidden: int,
    intermediate: int,
    top_k: int,
    max_tokens: int,
    situ: Tuple[float, float],
    tactic: Mxfp4MegaMoeTactic,
):
    cluster3 = (tactic.cluster_shape_mn[0], tactic.cluster_shape_mn[1], 1)
    launch_clusters, pref_clusters, fb_clusters, _ = _launch_cluster_configuration(
        cluster3, None, 103
    )
    problem = ProblemDesc(
        dict(
            expert_count=world_size * local_experts,
            intermediate_gateup_size=2 * intermediate,
            hidden_size=hidden,
            quant_kind=quant_kind,
            a_major_mode=OperandMajorMode.K,
            b_major_mode=OperandMajorMode.K,
            combine_format=CombineFormat.parse("bf16"),
            gate_up_clamp=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            situ_beta=situ[0],
            situ_linear_beta=situ[1],
            world_size=world_size,
            topk=top_k,
            topk_index_dtype=cutlass.Int64,
            max_tokens_per_rank=max_tokens,
            apply_topk_at_fc1=False,
        )
    )
    impl = ImplDesc(
        dict(
            mma_tiler_mnk=tactic.mma_tiler_mnk,
            cluster_shape_mn=tactic.cluster_shape_mn,
            use_2cta_instrs=bool(tactic.mma_tiler_mnk[0] == 256),
            schedule_policy=tactic.schedule_policy,
            token_padding_block=64,
            sf_padding_block=_SF_PADDING_BLOCK,
            work_id_mode=tactic.work_id_mode,
            fc2_use_bulk=True,
            epi_flag_batches=tactic.epi_flag_batches,
            helper_expert_count=0,
            launch_cluster_count=launch_clusters,
            fallback_cluster_shape_mn=None,
            preferred_cluster_count=pref_clusters,
            fallback_cluster_count=fb_clusters,
            token_in_flag_batch=tactic.token_in_flag_batch,
            token_back_mode=tactic.token_back_mode,
            token_back_ready_granularity="expert",  # nosec B106
            reduce_topk_in_kernel=False,
            fc2_tma_stages=tactic.fc2_tma_stages,
            weight_evict_first=tactic.weight_evict_first,
            ring_token_blocks=tactic.ring_token_blocks,
        )
    )
    cls = K31Mxfp4PrefetchMegaMoEKernel if tactic.pf_experts > 0 else K31Mxfp4MegaMoEKernel
    kernel = cls(problem, impl, enable_one_round=tactic.one_round, pf_experts=tactic.pf_experts)
    registers = 104 if tactic.ring_token_blocks else tactic.non_epilogue_registers
    if registers is not None:
        # The scheduler shares a warpgroup with the TMA and MMA warps.
        kernel.scheduler_register_count = kernel.other_warp_register_count = registers
    return kernel


class Mxfp4MegaMoeBucket(NamedTuple):
    max_tokens: int
    quant_kind: str
    base_buf: torch.Tensor
    symm_handle: Any
    activation: torch.Tensor  # [max_tokens, hidden] float8_e4m3fn or [max_tokens, hidden//2] uint8
    activation_sf: torch.Tensor  # [max_tokens, sf_cols] uint8 (UE8M0)
    topk_idx: torch.Tensor  # [max_tokens, top_k] int64 (local)
    topk_weights: torch.Tensor  # [max_tokens, top_k] float32 (symmetric)
    combine_output: torch.Tensor  # [max_tokens, hidden] bfloat16 (symmetric)
    shared_workspace: torch.Tensor  # [shared_ws_bytes] uint8 (symmetric)
    local_workspace: torch.Tensor  # [local_ws_bytes + tmp] uint8 (local)
    tmp_buffer: Optional[
        torch.Tensor
    ]  # [tmp_bytes] uint8 slice behind local_workspace (128B aligned)
    peer_offsets: Tuple[int, ...]
    kernel: Any
    tactic: Mxfp4MegaMoeTactic
    cute_views: dict


class Mxfp4MegaMoeWorkspace(NamedTuple):
    buckets: Tuple[Mxfp4MegaMoeBucket, ...]
    quant_kind: str
    ep_rank: int
    ep_size: int
    num_local_experts: int
    hidden: int
    intermediate: int
    top_k: int
    chunk_tokens: int
    situ: Tuple[float, float]


def _bucket_ladder(
    max_num_tokens: int,
    ep_size: int,
    rungs: Optional[Sequence[int]] = None,
    *,
    role: Optional[str] = None,
) -> Tuple[int, Tuple[int, ...]]:
    """Return ``(chunk_tokens, ladder)`` for symmetric MegaMoE bucket allocation."""
    is_prefill = max_num_tokens > 512
    # Cap prefill chunk so total local workspace stays compact (~11 GiB/rank) on both EP16 and EP32.
    max_chunk = 2048 if ep_size >= 32 else 4096
    chunk_tokens = min(max_num_tokens, max_chunk) if is_prefill else max_num_tokens
    if rungs is None:
        if is_prefill:
            if role is None:
                from ....ops.attention.dsa_prefill_share import disagg_role

                role = disagg_role()
            if role == "context":
                base_rungs = (256, max_chunk)
            else:
                base_rungs = (40, 80, 120, 256, 384, 512, max_chunk)
        else:
            base_rungs = _DECODE_RUNGS
        ladder = tuple(sorted({b for b in base_rungs if b < chunk_tokens} | {chunk_tokens}))
    else:
        ladder = tuple(sorted({int(b) for b in rungs if int(b) <= chunk_tokens} | {chunk_tokens}))
    return chunk_tokens, ladder


def _workspace_plan(
    quant_kind: str,
    ep_size: int,
    num_local_experts: int,
    hidden: int,
    intermediate: int,
    top_k: int,
    max_num_tokens: int,
    rungs: Optional[Sequence[int]],
    role: Optional[str],
    online_experts: Optional[int] = None,
) -> tuple[int, list[tuple[int, Mxfp4MegaMoeTactic]]]:
    """Chunk size and per-bucket tactics for a symmetric workspace."""
    chunk_tokens, ladder = _bucket_ladder(max_num_tokens, ep_size, rungs, role=role)
    ctx_ring = (
        role == "context"
        and rungs is None
        and quant_kind == "mxfp4_mxfp8"
        and ep_size in (16, 20, 24, 28, 32)
        and (
            online_experts == 896
            if online_experts is not None
            else (
                num_local_experts * ep_size == 896
                or (ep_size in (20, 24) and num_local_experts == -(-896 // ep_size))
            )
        )
        and (hidden, intermediate, top_k) == (3584, 3072, 16)
        and max_num_tokens >= 4096
    )
    if ctx_ring and chunk_tokens < 4096:
        chunk_tokens = 4096
        ladder = (*ladder, chunk_tokens)

    # A nearly full 8K context step can route and combine in a single ring launch.
    wide_prefill = ctx_ring and ep_size == 32 and online_experts is None and max_num_tokens == 8192
    if wide_prefill:
        ladder = (*ladder, 8192)

    uniform_w4a8 = (
        online_experts is None and quant_kind == "mxfp4_mxfp8" and ep_size in (20, 24, 28)
    )
    plan = []
    for max_t in ladder:
        tactic = select_tactic(quant_kind, max_t, ep_size, num_local_experts)
        if uniform_w4a8 and max_t > 512:
            tactic = dataclasses.replace(tactic, compile_o2=True)
        elif uniform_w4a8 or (
            online_experts is not None and quant_kind == "mxfp4_mxfp8" and tactic.one_round
        ):
            # Keep the decode scheduler's dispatch state in registers.
            tactic = dataclasses.replace(tactic, non_epilogue_registers=104)
        if ctx_ring and max_t >= 2048:
            tactic = dataclasses.replace(
                tactic,
                token_back_mode="epi_warps",  # nosec B106
                ring_token_blocks=32,
                weight_evict_first=(ep_size, num_local_experts) != (16, 56),
            )
        if wide_prefill and max_t == 8192:
            tactic = dataclasses.replace(tactic, weight_evict_first=False, fc2_tma_stages=1)
        plan.append((max_t, tactic))
    return chunk_tokens, plan


def build_mxfp4_megamoe_workspace(
    group: Any,
    ep_rank: int,
    ep_size: int,
    num_local_experts: int,
    hidden: int,
    intermediate: int,
    top_k: int,
    max_num_tokens: int,
    device: torch.device,
    *,
    quant_kind: str = "mxfp4_mxfp8",
    situ: Tuple[float, float] = (4.0, 25.0),
    rungs: Optional[Sequence[int]] = None,
    online_experts: Optional[int] = None,
) -> Mxfp4MegaMoeWorkspace:
    """Collectively allocate symmetric buckets for ``quant_kind`` in ladder order."""
    from ....ops.attention.dsa_prefill_share import disagg_role

    qk = QuantKind(quant_kind)
    chunk_tokens, plan = _workspace_plan(
        quant_kind,
        ep_size,
        num_local_experts,
        hidden,
        intermediate,
        top_k,
        max_num_tokens,
        rungs,
        disagg_role(),
        online_experts,
    )
    buckets = []
    for max_t, tactic in plan:
        kernel = _build_kernel(
            quant_kind, ep_size, num_local_experts, hidden, intermediate, top_k, max_t, situ, tactic
        )
        local_ws_bytes, shared_ws_bytes = kernel.get_workspace_sizes()
        act_row_bytes = hidden // 2 if qk.activation_dtype is cutlass.Float4E2M1FN else hidden
        sf_cols = _pad_up(ceil_div(hidden, qk.sf_vec_size), 4)
        topkw_row_bytes = top_k * 4
        combine_row_bytes = hidden * 2

        act_sz = _pad_up(max_t * act_row_bytes, _REGION_ALIGN)
        sf_sz = _pad_up(max_t * sf_cols, _REGION_ALIGN)
        tw_sz = _pad_up(max_t * topkw_row_bytes, _REGION_ALIGN)
        comb_sz = _pad_up(max_t * combine_row_bytes, _REGION_ALIGN)
        sh_sz = _pad_up(shared_ws_bytes, _REGION_ALIGN)
        total = act_sz + sf_sz + tw_sz + comb_sz + sh_sz

        if ep_size > 1:
            base = symm_mem.empty(total, dtype=torch.uint8, device=device)
            base.zero_()
            handle = symm_mem.rendezvous(base, group=group)
            local_ptr = int(base.data_ptr())
            peer_offsets = tuple(int(p) - local_ptr for p in handle.buffer_ptrs)
        else:
            base = torch.zeros(total, dtype=torch.uint8, device=device)
            handle = None
            peer_offsets = (0,)

        off = 0
        act_raw = base[off : off + max_t * act_row_bytes].view(max_t, act_row_bytes)
        act_t = (
            act_raw
            if qk.activation_dtype is cutlass.Float4E2M1FN
            else act_raw.view(torch.float8_e4m3fn)
        )
        off += act_sz
        sf_t = base[off : off + max_t * sf_cols].view(max_t, sf_cols)
        off += sf_sz
        tw_t = base[off : off + max_t * topkw_row_bytes].view(torch.float32).view(max_t, top_k)
        off += tw_sz
        comb_t = (
            base[off : off + max_t * combine_row_bytes].view(torch.bfloat16).view(max_t, hidden)
        )
        off += comb_sz
        sh_t = base[off : off + shared_ws_bytes]

        topk_idx = torch.full((max_t, top_k), -1, dtype=torch.int64, device=device)
        tmp_offset, tmp_bytes = _megamoe_tmp_buffer_span(kernel)
        local_alloc = tmp_offset + tmp_bytes if tmp_bytes else local_ws_bytes
        local_ws = torch.empty(local_alloc, dtype=torch.uint8, device=device)
        if local_ws.data_ptr() % _REGION_ALIGN != 0:
            raise RuntimeError("K31 MXFP4 MegaMoE: local_workspace must be 128-byte aligned")
        local_ws[:local_ws_bytes].zero_()
        tmp_buf = local_ws[tmp_offset:] if tmp_bytes else None
        buckets.append(
            Mxfp4MegaMoeBucket(
                max_tokens=max_t,
                quant_kind=quant_kind,
                base_buf=base,
                symm_handle=handle,
                activation=act_t,
                activation_sf=sf_t,
                topk_idx=topk_idx,
                topk_weights=tw_t,
                combine_output=comb_t,
                shared_workspace=sh_t,
                local_workspace=local_ws,
                tmp_buffer=tmp_buf,
                peer_offsets=peer_offsets,
                kernel=kernel,
                tactic=tactic,
                cute_views={},
            )
        )
    if buckets[-1].max_tokens > chunk_tokens:
        # A full-size warmup now visits the wide ring. Fence the ordinary
        # chunk ring as well so a later graph capture can use either shape.
        for bucket in buckets:
            if bucket.max_tokens >= chunk_tokens:
                _fence_if_needed(bucket, ep_size)
    ladder = tuple(bucket.max_tokens for bucket in buckets)
    logger.info_once(
        f"Kimi K3.1 MXFP4 MegaMoE ({quant_kind}): EP{ep_size} ({num_local_experts} experts/rank), "
        f"buckets={ladder}, chunk_tokens={chunk_tokens}",
        key=("k31_mxfp4_megamoe_ws", quant_kind, ep_size, ladder),
    )
    return Mxfp4MegaMoeWorkspace(
        buckets=tuple(buckets),
        quant_kind=quant_kind,
        ep_rank=ep_rank,
        ep_size=ep_size,
        num_local_experts=num_local_experts,
        hidden=hidden,
        intermediate=intermediate,
        top_k=top_k,
        chunk_tokens=chunk_tokens,
        situ=situ,
    )


def select_bucket(ws: Mxfp4MegaMoeWorkspace, chunk_max_tokens: int) -> Mxfp4MegaMoeBucket:
    if chunk_max_tokens <= 0:
        return ws.buckets[0]
    for b in ws.buckets:
        if chunk_max_tokens <= b.max_tokens:
            return b
    raise RuntimeError(
        f"K31 MXFP4 MegaMoE: chunk_max_tokens={chunk_max_tokens} > max bucket {ws.buckets[-1].max_tokens}"
    )


def _fence_if_needed(bucket: Mxfp4MegaMoeBucket, ep_size: int) -> None:
    bc_off, bc_n, sig_off, sig_n, proto = _megamoe_barrier_reset_slices(bucket.kernel)
    fkey = (
        int(bucket.local_workspace.data_ptr()),
        int(bucket.shared_workspace.data_ptr()),
        ep_size,
        proto,
    )
    refs = _FENCED_REFS.get(fkey)
    live = (
        fkey in _FENCED_KEYS
        and refs is not None
        and refs[0]() is bucket.local_workspace.untyped_storage()
        and refs[1]() is bucket.shared_workspace.untyped_storage()
    )
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        if not live:
            raise RuntimeError("K31 MXFP4 MegaMoE: CUDA-graph capture reached an unfenced bucket")
        _CAPTURED_SHARED.add(fkey[1])
        return
    if live:
        return
    if fkey[1] in _CAPTURED_SHARED:
        raise RuntimeError("K31 MXFP4 MegaMoE: eager fence attempted on captured shared workspace")
    torch.cuda.current_stream().synchronize()
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    bucket.local_workspace[bc_off : bc_off + bc_n].zero_()
    bucket.shared_workspace[sig_off : sig_off + sig_n].zero_()
    torch.cuda.current_stream().synchronize()
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    _FENCED_KEYS.add(fkey)
    _FENCED_REFS[fkey] = (
        weakref.ref(bucket.local_workspace.untyped_storage()),
        weakref.ref(bucket.shared_workspace.untyped_storage()),
    )


def _compile_bucket(cute_mod, bucket, args):
    if bucket.tactic.ring_token_blocks or bucket.tactic.compile_o2:
        # O2 keeps the communication addresses in registers for these prefill schedules.
        return cute_mod.compile(bucket.kernel, **args, options="--opt-level 2")
    return cute_mod.compile(bucket.kernel, **args)


def precompile_workspace(
    ws: Mxfp4MegaMoeWorkspace,
    fc1_weight: torch.Tensor,
    fc1_weight_sf: torch.Tensor,
    fc2_weight: torch.Tensor,
    fc2_weight_sf: torch.Tensor,
) -> None:
    """Compile every bucket in ``ws`` eagerly at model load so no JIT stalls occur during serving."""
    to_cute, to_cute_ptr, SymBufferHost, cute_mod = _cute_launch_helpers()
    fc1_c = to_cute(fc1_weight.view(torch.float4_e2m1fn_x2).transpose(1, 2), 16)
    fc1_sf_c = to_cute(fc1_weight_sf.view(torch.float8_e8m0fnu), 16)
    fc2_c = to_cute(fc2_weight.view(torch.float4_e2m1fn_x2).transpose(1, 2), 16)
    fc2_sf_c = to_cute(fc2_weight_sf.view(torch.float8_e8m0fnu), 16)
    stream = _current_cu_stream()
    for bucket in ws.buckets:
        ckey = (
            bucket.quant_kind,
            ws.ep_size,
            ws.num_local_experts,
            ws.hidden,
            ws.intermediate,
            ws.top_k,
            bucket.max_tokens,
            ws.situ,
            bucket.tactic,
            int(bucket.activation.device.index),
        )
        if ckey in _COMPILED_KERNELS:
            continue
        act_typed = bucket.activation.view(torch.float8_e4m3fn)
        rkwargs = dict(
            activation=to_cute(act_typed, 16),
            activation_sf=to_cute(bucket.activation_sf.view(torch.float8_e8m0fnu), 16),
            fc1_weight=fc1_c,
            fc1_weight_sf=fc1_sf_c,
            fc2_weight=fc2_c,
            fc2_weight_sf=fc2_sf_c,
            fc1_alpha=None,
            fc2_alpha=None,
            fc1_norm_const=None,
            output_activation=to_cute(bucket.combine_output, 16),
            local_workspace=to_cute_ptr(bucket.local_workspace, 128),
            shared_workspace=to_cute_ptr(bucket.shared_workspace, 128),
            tmp_buffer=(
                to_cute_ptr(bucket.tmp_buffer, 128) if bucket.tmp_buffer is not None else None
            ),
            stream=stream,
            topk_indices=to_cute(bucket.topk_idx, 16),
            topk_scores=to_cute(bucket.topk_weights, 16),
            peer_rank_ptr_mapper_host=SymBufferHost(
                base_address=int(bucket.activation.untyped_storage().data_ptr()),
                offsets=bucket.peer_offsets,
                rank=ws.ep_rank,
                max_ranks=ws.ep_size,
            ),
        )
        _COMPILED_KERNELS[ckey] = _compile_bucket(cute_mod, bucket, rkwargs)


def run_bucket(
    ws: Mxfp4MegaMoeWorkspace,
    bucket: Mxfp4MegaMoeBucket,
    fc1_weight: torch.Tensor,
    fc1_weight_sf: torch.Tensor,
    fc2_weight: torch.Tensor,
    fc2_weight_sf: torch.Tensor,
    weight_cache: dict,
    num_tokens: int,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch a staged bucket. A full-size output slice can receive the local Top-K reduction directly."""
    _fence_if_needed(bucket, ws.ep_size)
    to_cute, to_cute_ptr, SymBufferHost, cute_mod = _cute_launch_helpers()

    bv = bucket.cute_views
    if not bv:
        act_typed = bucket.activation.view(torch.float8_e4m3fn)
        bv["activation"] = to_cute(act_typed, 16)
        bv["activation_sf"] = to_cute(bucket.activation_sf.view(torch.float8_e8m0fnu), 16)
        bv["topk_indices"] = to_cute(bucket.topk_idx, 16)
        bv["topk_scores"] = to_cute(bucket.topk_weights, 16)
        bv["output_activation"] = to_cute(bucket.combine_output, 16)
        bv["local_workspace"] = to_cute_ptr(bucket.local_workspace, 128)
        bv["shared_workspace"] = to_cute_ptr(bucket.shared_workspace, 128)
        bv["tmp_buffer"] = (
            to_cute_ptr(bucket.tmp_buffer, 128) if bucket.tmp_buffer is not None else None
        )
        bv["peer_mapper"] = SymBufferHost(
            base_address=int(bucket.activation.untyped_storage().data_ptr()),
            offsets=bucket.peer_offsets,
            rank=ws.ep_rank,
            max_ranks=ws.ep_size,
        )

    if not weight_cache:
        weight_cache["fc1_weight"] = to_cute(
            fc1_weight.view(torch.float4_e2m1fn_x2).transpose(1, 2), 16
        )
        weight_cache["fc1_weight_sf"] = to_cute(fc1_weight_sf.view(torch.float8_e8m0fnu), 16)
        weight_cache["fc2_weight"] = to_cute(
            fc2_weight.view(torch.float4_e2m1fn_x2).transpose(1, 2), 16
        )
        weight_cache["fc2_weight_sf"] = to_cute(fc2_weight_sf.view(torch.float8_e8m0fnu), 16)

    ckey = (
        bucket.quant_kind,
        ws.ep_size,
        ws.num_local_experts,
        ws.hidden,
        ws.intermediate,
        ws.top_k,
        bucket.max_tokens,
        ws.situ,
        bucket.tactic,
        int(bucket.activation.device.index),
    )
    rkwargs = dict(
        activation=bv["activation"],
        activation_sf=bv["activation_sf"],
        fc1_weight=weight_cache["fc1_weight"],
        fc1_weight_sf=weight_cache["fc1_weight_sf"],
        fc2_weight=weight_cache["fc2_weight"],
        fc2_weight_sf=weight_cache["fc2_weight_sf"],
        fc1_alpha=None,
        fc2_alpha=None,
        fc1_norm_const=None,
        output_activation=bv["output_activation"] if output is None else to_cute(output, 16),
        local_workspace=bv["local_workspace"],
        shared_workspace=bv["shared_workspace"],
        tmp_buffer=bv["tmp_buffer"],
        stream=_current_cu_stream(),
        topk_indices=bv["topk_indices"],
        topk_scores=bv["topk_scores"],
        peer_rank_ptr_mapper_host=bv["peer_mapper"],
    )
    compiled = _COMPILED_KERNELS.get(ckey)
    if compiled is None:
        compiled = _compile_bucket(cute_mod, bucket, rkwargs)
        _COMPILED_KERNELS[ckey] = compiled
    compiled(**rkwargs)
    return bucket.combine_output[:num_tokens] if output is None else output
