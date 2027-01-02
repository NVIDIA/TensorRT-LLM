# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure CuTe-DSL 1-kernel histogram-exchange ISS-4/8/16 decode Top-K & shard metadata ops.

For TP4/TEP4/TP8/TEP8/TP16 MNNVL decode batches (``B = 1..16``, ``next_n in {1, 4}``,
``rows <= 64``), each sequence's indexer keys are sharded across ranks when ``kv_len > l_thresh``
and kept unsharded locally when ``kv_len <= l_thresh`` inside the exact same captured CUDA graph:

1. ``cute_hist_shard_meta`` builds per-sequence ``shard_ctx`` and ``shard_block_table`` (full
   unsharded view when ``kv_len <= l_thresh``, contiguous rank shard when ``kv_len > l_thresh``).
2. ``cute_dsl_fp8_paged_mqa_logits`` scores up to ``max_shard_for_world(world_size)`` keys per
   sequence (``262,272`` on W=4, ``131,200`` on W=8/16, covering full 1,048,576 + 8 contexts).
3. ``cute_hist_topk`` runs ``Ml4DsaHistTopkKernel``: local cluster radix when
   ``kv_len <= l_thresh`` (zero MNNVL traffic) and 1-kernel 3-level histogram exchange across all
   ranks when ``kv_len > l_thresh``, yielding bit-identical exact global Top-2048 on every rank.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._hist_topk_decode_kernel import (
    BASE_MAX_SHARD,
    BOUNDARY_CAP,
    CTAS_PER_ROW,
    MAX_RANKS,
    MAX_ROWS,
    SHARD_ALIGN,
    TOP_K,
    Ml4DsaHistTopkKernel,
    max_shard_for_world,
    state_words,
    workspace_words,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._lamport import (
    ensure_process_group,
)
from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata as _deep_gemm_paged_metadata

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping

#: TP world sizes enabling ISS-4/8/16 by default on SM103.
ISS_WORLD_SIZES: tuple[int, ...] = (4, 8, 16)
#: Maximum decode batch size (B=1..16 -> up to 64 verify rows with persistent single-wave clusters).
ISS_MAX_BATCH_SIZE: int = 16
#: Default device-side bypass cutoff: kv_len <= l_thresh runs purely local with zero MNNVL.
ISS_DEFAULT_L_THRESH: int = BASE_MAX_SHARD
#: Per-world-size default bypass cutoff (keep 131,072 on W=8/16; W=4 tuned on 4G NVSwitch).
ISS_DEFAULT_L_THRESH_BY_WORLD: dict[int, int] = {
    4: 32768,
    8: BASE_MAX_SHARD,
    16: BASE_MAX_SHARD,
}
#: Batch-aware bypass cutoffs for W=8/16.
ISS_B1_L_THRESH_TP8: int = 49152
ISS_B1_L_THRESH_TP16: int = 65536
ISS_B2_L_THRESH: int = 49152
ISS_B3_L_THRESH: int = 16384
#: Row count threshold above which 4-CTA clusters keep total CTAs compact on 152-SM SM103.
ISS_COMPACT_CLUSTER_MIN_ROWS: int = 9
#: DeepGEMM paged MQA logits schedule block granularity.
DG_SCHEDULE_BLOCK_KV: int = 64
#: Keys per unit of DeepGEMM paged MQA schedule work on SM100-family GPUs.
DG_SCHEDULE_SPLIT_KV: int = 256

_TOKEN_BITS = 21


def default_l_thresh(world_size: int) -> int:
    """Default device-side bypass cutoff for ``world_size``."""
    return ISS_DEFAULT_L_THRESH_BY_WORLD.get(int(world_size), ISS_DEFAULT_L_THRESH)


def iss_l_thresh(world_size: int, num_seqs: int) -> int:
    """Batch- and world-size-aware device-side bypass threshold for ISS decode Top-K."""
    if world_size in (8, 16):
        if num_seqs >= 3:
            return ISS_B3_L_THRESH
        if num_seqs >= 2:
            return ISS_B2_L_THRESH
        return ISS_B1_L_THRESH_TP16 if world_size == 16 else ISS_B1_L_THRESH_TP8
    return default_l_thresh(world_size)


def shard_size(kv_len: int, group_size: int) -> int:
    """Keys per rank for ``kv_len`` keys across ``group_size`` ranks, aligned to ``SHARD_ALIGN``."""
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    per_rank = -(-max(kv_len, 0) // group_size)
    return -(-per_rank // SHARD_ALIGN) * SHARD_ALIGN


def shard_capacity(max_seq_len: int, group_size: int) -> int:
    """Maximum shard width for contexts up to ``max_seq_len``."""
    return shard_size(max_seq_len, group_size)


def hist_topk_logits_width(max_ctx_len: int, tp_size: int) -> int:
    """128-aligned logits width for ``cute_hist_topk``, capped at ``max_shard_for_world``."""
    return min(shard_capacity(max_ctx_len, 1), max_shard_for_world(tp_size))


def should_use_iss(
    max_ctx_len: int,
    num_seqs: int,
    rows: int,
    tp_size: int,
    tokens_per_block: int,
    *,
    has_workspace: bool,
    skip_gen: bool = False,
    supported_world_sizes: tuple[int, ...] = ISS_WORLD_SIZES,
) -> bool:
    """Static shape eligibility for the unified ISS + device-bypass decode indexer path."""
    if (
        not has_workspace
        or skip_gen
        or tp_size not in supported_world_sizes
        or not (2 <= tp_size <= MAX_RANKS)
        or not (1 <= num_seqs <= ISS_MAX_BATCH_SIZE)
        or not (1 <= rows <= MAX_ROWS)
        or rows % num_seqs != 0
        or (rows // num_seqs) not in (1, 4)
        or tokens_per_block <= 0
        or SHARD_ALIGN % tokens_per_block != 0
    ):
        return False
    return shard_capacity(max_ctx_len, tp_size) <= max_shard_for_world(tp_size)


def canonical_rows(rows: torch.Tensor) -> torch.Tensor:
    """Sort each row's selected tokens ascending with -1 pads last."""
    largest = torch.iinfo(rows.dtype).max
    keyed = torch.where(rows < 0, torch.full_like(rows, largest), rows)
    ordered = keyed.sort(dim=1).values
    return torch.where(ordered == largest, torch.full_like(ordered, -1), ordered)


def ordered_keys(logits: torch.Tensor) -> torch.Tensor:
    """Order-preserving 32-bit key of each FP32 logit (as int64), clamped below 0xFFFFFFFF."""
    bits = logits.contiguous().view(torch.int32).long() & 0xFFFFFFFF
    keys = torch.where(bits >= 0x80000000, (~bits) & 0xFFFFFFFF, bits | 0x80000000)
    return keys.clamp(max=0xFFFFFFFE)


@triton.jit
def _hist_shard_meta_kernel(
    kv_lens_ptr,
    bt_ptr,
    bt_stride_row,
    bt_width,
    shard_ctx_ptr,
    shard_bt_ptr,
    shard_bt_stride_row,
    shard_bt_width,
    world_size,
    rank,
    tokens_per_block,
    l_thresh,
    BLOCK: tl.constexpr,
    SHARD_ALIGN_C: tl.constexpr,
):
    seq = tl.program_id(0)
    kv_len = tl.load(kv_lens_ptr + seq).to(tl.int32)
    kv_pos = tl.maximum(kv_len, 0)
    is_iss = kv_pos > l_thresh
    per_rank = (kv_pos + world_size - 1) // world_size
    s_aligned = ((per_rank + SHARD_ALIGN_C - 1) // SHARD_ALIGN_C) * SHARD_ALIGN_C
    base = tl.where(is_iss, rank * s_aligned, 0)
    n_iss = tl.minimum(tl.maximum(kv_pos - base, 0), s_aligned)
    n = tl.where(is_iss, n_iss, kv_pos)
    tl.store(shard_ctx_ptr + seq, tl.maximum(n, 1))

    first_page = base // tokens_per_block
    pages = (n + tokens_per_block - 1) // tokens_per_block
    src_row = bt_ptr + seq.to(tl.int64) * bt_stride_row
    dst_row = shard_bt_ptr + seq.to(tl.int64) * shard_bt_stride_row

    offs = tl.arange(0, BLOCK)
    j = 0
    while j < shard_bt_width:
        idx = j + offs
        in_dst = idx < shard_bt_width
        src_idx = first_page + idx
        valid = in_dst & (idx < pages) & (src_idx < bt_width)
        val = tl.load(src_row + src_idx, mask=valid, other=0)
        tl.store(dst_row + idx, val, mask=in_dst)
        j += BLOCK


class CuteHistShardMeta(OpWrapper):
    """Build per-sequence ``shard_ctx`` and ``shard_block_table`` with device-side bypass."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP8 B=4 ragged mix of bypass (<=131K) and sharded (>131K) sequences",
            spec=dict(
                group_size=8, rank=3, tokens_per_block=32, kv_lens=(32768, 131072, 355000, 1048576)
            ),
        ),
        Cell(
            why="TP16 B=2 full 1M context on last rank",
            spec=dict(group_size=16, rank=15, tokens_per_block=32, kv_lens=(1048576, 575000)),
        ),
    )

    def __call__(
        self,
        kv_lens: torch.Tensor,
        block_table: torch.Tensor,
        shard_ctx: torch.Tensor,
        shard_block_table: torch.Tensor,
        group_size: int,
        rank: int,
        tokens_per_block: int,
        l_thresh: int = ISS_DEFAULT_L_THRESH,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_seqs = int(kv_lens.shape[0])
        bt = block_table.view(num_seqs, -1)
        sbt = shard_block_table.view(num_seqs, -1)
        _hist_shard_meta_kernel[(num_seqs,)](
            kv_lens,
            bt,
            bt.stride(0),
            bt.shape[1],
            shard_ctx,
            sbt,
            sbt.stride(0),
            sbt.shape[1],
            int(group_size),
            int(rank),
            int(tokens_per_block),
            int(l_thresh),
            BLOCK=1024,
            SHARD_ALIGN_C=SHARD_ALIGN,
            num_warps=8,
        )
        return shard_ctx, shard_block_table

    def reference(
        self,
        kv_lens: torch.Tensor,
        block_table: torch.Tensor,
        shard_ctx: torch.Tensor,
        shard_block_table: torch.Tensor,
        group_size: int,
        rank: int,
        tokens_per_block: int,
        l_thresh: int = ISS_DEFAULT_L_THRESH,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_seqs = int(kv_lens.shape[0])
        bt = block_table.view(num_seqs, -1)
        sbt_w = shard_block_table.view(num_seqs, -1).shape[1]
        ctxs = []
        rows = []
        for b in range(num_seqs):
            kv_len = max(int(kv_lens[b]), 0)
            if kv_len > l_thresh:
                size = shard_size(kv_len, group_size)
                base = rank * size
                n = min(max(kv_len - base, 0), size)
            else:
                base = 0
                n = kv_len
            first_page = base // tokens_per_block
            pages = -(-n // tokens_per_block)
            src = bt[b].tolist()
            row = [
                src[first_page + j] if j < pages and first_page + j < len(src) else 0
                for j in range(sbt_w)
            ]
            ctxs.append(max(n, 1))
            rows.append(row)
        ctx = torch.tensor(ctxs, dtype=torch.int32, device=shard_ctx.device)
        out = torch.tensor(rows, dtype=torch.int32, device=shard_block_table.device).view(
            shard_block_table.shape
        )
        return ctx, out

    def is_valid(
        self,
        kv_lens: torch.Tensor,
        block_table: torch.Tensor,
        shard_ctx: torch.Tensor,
        shard_block_table: torch.Tensor,
        group_size: int,
        rank: int,
        tokens_per_block: int,
        l_thresh: int = ISS_DEFAULT_L_THRESH,
    ) -> None:
        assert kv_lens.ndim == 1 and 1 <= kv_lens.shape[0] <= MAX_ROWS
        assert tokens_per_block > 0 and SHARD_ALIGN % tokens_per_block == 0


cute_hist_shard_meta = CuteHistShardMeta()


_COMPILED_KERNELS: dict[tuple[int, int, int, int, bool, int, int, int], object] = {}


def compile_hist_topk_kernel(
    device_id: int,
    *,
    next_n: int,
    world_size: int,
    rank: int,
    use_pdl: bool | None = None,
    ctas_per_row: int = CTAS_PER_ROW,
    max_rows: int = MAX_ROWS,
    max_clusters: int | None = None,
) -> object:
    """Precompile ``Ml4DsaHistTopkKernel`` with symbolic row/column dims before CG capture."""
    pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
    if max_clusters is None:
        sm_count = torch.cuda.get_device_properties(device_id).multi_processor_count
        max_clusters = max(1, sm_count // int(ctas_per_row))
    key = (
        int(device_id),
        int(next_n),
        int(world_size),
        int(rank),
        pdl,
        int(ctas_per_row),
        int(max_rows),
        int(max_clusters),
    )
    compiled = _COMPILED_KERNELS.get(key)
    if compiled is not None:
        return compiled
    with torch.cuda.device(device_id):
        sym_rows = cute.sym_int()
        sym_cols = cute.sym_int()
        sym_batch = cute.sym_int()
        sym_stride = cute.sym_int64()
        fake_logits = make_fake_tensor(
            cutlass.Float32, (sym_rows, sym_cols), stride=(sym_stride, 1), assumed_align=16
        )
        fake_kv_lens = make_fake_compact_tensor(cutlass.Int32, (sym_batch,), assumed_align=4)
        fake_out = make_fake_compact_tensor(
            cutlass.Int32, (sym_rows, TOP_K), stride_order=(1, 0), assumed_align=16
        )
        fake_local_bnd = make_fake_compact_tensor(
            cutlass.Int32, (max_rows, BOUNDARY_CAP * 2), stride_order=(1, 0), assumed_align=16
        )
        fake_state = make_fake_compact_tensor(
            cutlass.Int32, (state_words(max_rows),), assumed_align=8
        )
        fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        kernel = Ml4DsaHistTopkKernel(
            next_n=next_n,
            world_size=world_size,
            rank=rank,
            use_pdl=pdl,
            ctas_per_row=ctas_per_row,
            max_rows=max_rows,
            max_clusters=max_clusters,
        )
        compiled = cute.compile(
            kernel,
            fake_logits,
            fake_kv_lens,
            fake_out,
            fake_local_bnd,
            fake_state,
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int32(default_l_thresh(world_size)),
            fake_stream,
            options="--enable-tvm-ffi",
        )
    _COMPILED_KERNELS[key] = compiled
    return compiled


def _compile_workspace_variants(
    device_id: int,
    *,
    next_n_variants: tuple[int, ...],
    world_size: int,
    rank: int,
    use_pdl: bool | None,
    max_rows: int = MAX_ROWS,
) -> dict[tuple[int, int], object]:
    compiled: dict[tuple[int, int], object] = {}
    for nn in next_n_variants:
        compiled[(nn, 8)] = compile_hist_topk_kernel(
            device_id,
            next_n=nn,
            world_size=world_size,
            rank=rank,
            use_pdl=use_pdl,
            ctas_per_row=8,
            max_rows=max_rows,
        )
        if nn * ISS_MAX_BATCH_SIZE >= ISS_COMPACT_CLUSTER_MIN_ROWS:
            compiled[(nn, 4)] = compile_hist_topk_kernel(
                device_id,
                next_n=nn,
                world_size=world_size,
                rank=rank,
                use_pdl=use_pdl,
                ctas_per_row=4,
                max_rows=max_rows,
            )
    return compiled


@dataclass(frozen=True)
class HistTopkWorkspace:
    """Symmetric-memory workspace, device state, and precompiled launchers for ``cute_hist_topk``."""

    rank: int
    world_size: int
    device_id: int
    comm_buffer: torch.Tensor | None
    handle: Any
    mc_ptr: int
    uc_ptr: int
    state: torch.Tensor
    local_bnd: torch.Tensor
    compiled: dict[tuple[int, int], object]
    max_rows: int = MAX_ROWS


def hist_topk_supported(mapping: "Mapping") -> bool:
    """Whether pure CuTe-DSL ISS-4/8/16 can serve ``mapping`` (TP/TEP NVLink/MNNVL, no CP/ADP)."""
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce

    if not (
        mapping.tp_size in ISS_WORLD_SIZES
        and mapping.world_size == mapping.tp_size
        and not mapping.has_cp()
        and not mapping.enable_attention_dp
    ):
        return False
    if mapping.is_multi_node():
        return MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16)
    return MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16, explicitly_requested=True) or (
        torch.cuda.is_available() and MnnvlMemory.supports_mnnvl()
    )


def build_local_hist_topk_workspace(
    device_id: int,
    *,
    next_n_variants: tuple[int, ...] = (1, 4),
    use_pdl: bool | None = None,
    max_rows: int = MAX_ROWS,
) -> HistTopkWorkspace:
    """Single-rank local-bypass workspace (``mc_ptr=0``) for unit testing without MNNVL."""
    dev = torch.device("cuda", device_id)
    state = torch.zeros(state_words(max_rows), dtype=torch.int32, device=dev)
    local_bnd = torch.empty((max_rows, BOUNDARY_CAP * 2), dtype=torch.int32, device=dev)
    compiled = _compile_workspace_variants(
        device_id,
        next_n_variants=next_n_variants,
        world_size=1,
        rank=0,
        use_pdl=use_pdl,
        max_rows=max_rows,
    )
    return HistTopkWorkspace(
        rank=0,
        world_size=1,
        device_id=device_id,
        comm_buffer=None,
        handle=None,
        mc_ptr=0,
        uc_ptr=0,
        state=state,
        local_bnd=local_bnd,
        compiled=compiled,
        max_rows=max_rows,
    )


def build_hist_topk_workspace(
    rank: int,
    world_size: int,
    *,
    next_n_variants: tuple[int, ...] = (1, 4),
    use_pdl: bool | None = None,
    group: Any = None,
    max_rows: int = MAX_ROWS,
) -> HistTopkWorkspace | None:
    """Collectively allocate the 3-slot symm_mem workspace and compile ``Ml4DsaHistTopkKernel``.

    Returns ``None`` if MNNVL multicast is unavailable on any rank in the group.
    """
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    if not (2 <= world_size <= MAX_RANKS):
        return None
    ensure_process_group(rank, world_size)
    dev_idx = torch.cuda.current_device()
    dev = torch.device("cuda", dev_idx)
    pg = dist.group.WORLD if group is None else group
    group_name = getattr(pg, "group_name", pg)

    ws_words = workspace_words(world_size, max_rows)
    comm_buffer = symm_mem.empty((ws_words,), dtype=torch.int32, device=dev)
    comm_buffer.fill_(-1)
    handle = symm_mem.rendezvous(comm_buffer, group=group_name)
    try:
        mc_ptr = int(getattr(handle, "multicast_ptr", 0) or 0)
    except Exception:  # noqa: BLE001 -- fabric without multicast falls back cleanly
        mc_ptr = 0
    agreed = torch.tensor([1 if mc_ptr != 0 else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=pg)
    if not bool(agreed.item()):
        return None

    uc_ptr = int(comm_buffer.data_ptr())
    state = torch.zeros(state_words(max_rows), dtype=torch.int32, device=dev)
    local_bnd = torch.empty((max_rows, BOUNDARY_CAP * 2), dtype=torch.int32, device=dev)
    compiled = _compile_workspace_variants(
        dev_idx,
        next_n_variants=next_n_variants,
        world_size=world_size,
        rank=rank,
        use_pdl=use_pdl,
        max_rows=max_rows,
    )
    torch.cuda.synchronize(dev)
    dist.barrier(group=pg)
    return HistTopkWorkspace(
        rank=rank,
        world_size=world_size,
        device_id=dev_idx,
        comm_buffer=comm_buffer,
        handle=handle,
        mc_ptr=mc_ptr,
        uc_ptr=uc_ptr,
        state=state,
        local_bnd=local_bnd,
        compiled=compiled,
        max_rows=max_rows,
    )


class CuteHistTopk(OpWrapper):
    """Exact global Top-2048 over key-sharded decode logits via 1-kernel histogram exchange."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="local bypass B=1 32K context, 4 verify rows",
            spec=dict(group_size=1, kv_lens=(32768,), next_n=4, pattern="randn"),
        ),
        Cell(
            why="local bypass B=4 ragged 2K-131K context, 4 verify rows",
            spec=dict(
                group_size=1, kv_lens=(2051, 32768, 65536, 131072), next_n=4, pattern="randn"
            ),
        ),
        Cell(
            why="TP8 B=1 355K context, 4 verify rows",
            spec=dict(group_size=8, kv_lens=(355000,), next_n=4, pattern="randn"),
        ),
        Cell(
            why="TP8 B=4 355K ragged context with device-side bypass + ISS in one launch",
            spec=dict(
                group_size=8, kv_lens=(32768, 131072, 355000, 575000), next_n=4, pattern="randn"
            ),
        ),
        Cell(
            why="TP8 B=1 native 1,048,576 context, 4 verify rows",
            spec=dict(group_size=8, kv_lens=(1048576,), next_n=4, pattern="randn"),
        ),
    )

    def __call__(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        out: torch.Tensor,
        workspace: HistTopkWorkspace,
        next_n: int,
        l_thresh: int = ISS_DEFAULT_L_THRESH,
    ) -> torch.Tensor:
        rows = int(logits.shape[0])
        ctas = (
            4
            if rows >= ISS_COMPACT_CLUSTER_MIN_ROWS and (next_n, 4) in workspace.compiled
            else CTAS_PER_ROW
        )
        launcher = workspace.compiled.get((next_n, ctas))
        if launcher is None:
            raise ValueError(
                f"cute_hist_topk: (next_n={next_n}, ctas={ctas}) was not compiled in workspace"
            )
        launcher(
            logits,
            kv_lens,
            out,
            workspace.local_bnd,
            workspace.state,
            workspace.mc_ptr,
            workspace.uc_ptr,
            int(l_thresh),
        )
        return out

    def reference(
        self,
        shard_logits: Sequence[torch.Tensor],
        kv_lens: torch.Tensor,
        out: torch.Tensor,
        next_n: int,
        group_size: int,
        l_thresh: int = ISS_DEFAULT_L_THRESH,
    ) -> torch.Tensor:
        """Exact canonical Top-2048 over full or key-sharded logits across ``group_size`` ranks."""
        assert len(shard_logits) == group_size
        num_seqs = int(kv_lens.shape[0])
        rows = int(out.shape[0])
        assert rows == num_seqs * next_n
        expected = torch.full((rows, TOP_K), -1, dtype=torch.int32, device=out.device)
        for b in range(num_seqs):
            kv_len = max(int(kv_lens[b]), 0)
            r0 = b * next_n
            r1 = r0 + next_n
            if kv_len > l_thresh and group_size > 1:
                size = shard_size(kv_len, group_size)
                parts = []
                for r, shard in enumerate(shard_logits):
                    n = min(max(kv_len - r * size, 0), size)
                    parts.append(shard[r0:r1, :n].to(out.device))
                full_b = torch.cat(parts, dim=1)
            else:
                full_b = shard_logits[0][r0:r1, :kv_len].to(out.device)
            for sub in range(next_n):
                row = r0 + sub
                window = kv_len - next_n + sub + 1
                if window <= TOP_K:
                    cnt = max(window, 0)
                    expected[row, :cnt] = torch.arange(cnt, dtype=torch.int32, device=out.device)
                    continue
                tokens = torch.arange(window, dtype=torch.int64, device=out.device)
                composite = (ordered_keys(full_b[sub, :window]) << _TOKEN_BITS) | tokens
                top = composite.topk(TOP_K).values & ((1 << _TOKEN_BITS) - 1)
                expected[row] = top.sort().values.int()
        return expected

    def is_valid(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        out: torch.Tensor,
        workspace: HistTopkWorkspace,
        next_n: int,
        l_thresh: int = ISS_DEFAULT_L_THRESH,
    ) -> None:
        assert logits.ndim == 2 and logits.dtype == torch.float32 and logits.is_cuda
        assert logits.data_ptr() % 16 == 0 and logits.stride(0) % 4 == 0 and logits.stride(1) == 1
        assert kv_lens.ndim == 1 and kv_lens.dtype == torch.int32 and kv_lens.is_cuda
        assert out.shape == (logits.shape[0], TOP_K) and out.dtype == torch.int32
        assert logits.shape[0] == kv_lens.shape[0] * next_n and 1 <= logits.shape[0] <= MAX_ROWS


cute_hist_topk = CuteHistTopk()


class PagedMqaLogitsMetadata(OpWrapper):
    """Stateless OpWrapper for DeepGEMM's per-SM paged MQA logits schedule on ISS shard lengths.

    Writes the persistent-CTA schedule ``int32 [num_sms + 1, 2]`` into ``out`` so its device
    address remains fixed across CUDA graph replays and returns ``out``.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="page and split-KV boundaries (1, 32, 64, 255, 256, 257, 2048, 2049 keys)",
            spec=dict(
                shard_lens=(1, 32, 64, 255, 256, 257, 2048, 2049),
                block_kv=DG_SCHEDULE_BLOCK_KV,
            ),
        ),
        Cell(
            why="TP8 B=1 355K uneven last-rank shard (44088 keys)",
            spec=dict(shard_lens=(44088,), block_kv=DG_SCHEDULE_BLOCK_KV),
        ),
        Cell(
            why="TP8 B=4 ragged bypass and uneven ISS shards including 1-key tail",
            spec=dict(shard_lens=(32768, 131072, 44088, 1), block_kv=DG_SCHEDULE_BLOCK_KV),
        ),
        Cell(
            why="TP4 B=4 ragged uneven shards crossing 256-key splits up to 262144",
            spec=dict(shard_lens=(255, 256, 257, 262144), block_kv=DG_SCHEDULE_BLOCK_KV),
        ),
        Cell(
            why="TP16 B=16 max ISS batch with mixed bypass, page edges, and uneven tail shards",
            spec=dict(
                shard_lens=(
                    1,
                    31,
                    32,
                    64,
                    255,
                    256,
                    257,
                    2048,
                    2049,
                    16384,
                    16385,
                    32768,
                    44088,
                    65536,
                    65544,
                    131072,
                ),
                block_kv=DG_SCHEDULE_BLOCK_KV,
            ),
        ),
    )

    def __call__(
        self,
        context_lens: torch.Tensor,
        block_kv: int,
        num_sms: int,
        out: torch.Tensor,
    ) -> torch.Tensor:
        out.copy_(_deep_gemm_paged_metadata(context_lens, block_kv, num_sms), non_blocking=True)
        return out

    def reference(
        self,
        context_lens: torch.Tensor,
        block_kv: int,
        num_sms: int,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Exact per-SM schedule partition in plain Python integers; ``block_kv`` is ignored."""
        del block_kv
        num_requests, next_n = context_lens.shape
        lens = context_lens[:, next_n - 1].tolist()
        prefix: list[int] = []
        total = 0
        for length in lens:
            total += -(-max(int(length), 0) // DG_SCHEDULE_SPLIT_KV) * next_n
            prefix.append(total)
        quota, rem = divmod(total, num_sms)
        rows: list[tuple[int, int]] = []
        for sm in range(num_sms + 1):
            w = sm * quota + min(sm, rem)
            lo, hi = 0, num_requests
            while lo < hi:
                mid = (lo + hi) // 2
                if prefix[mid] <= w:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < num_requests:
                first = prefix[lo - 1] if lo else 0
                rows.append((lo * next_n, (w - first) // next_n))
            else:
                rows.append((num_requests * next_n, 0))
        return torch.tensor(rows, dtype=torch.int32, device=out.device)

    def is_valid(
        self,
        context_lens: torch.Tensor,
        block_kv: int,
        num_sms: int,
        out: torch.Tensor,
    ) -> None:
        if (
            context_lens.ndim != 2
            or context_lens.dtype != torch.int32
            or context_lens.shape[0] <= 0
            or context_lens.shape[1] <= 0
        ):
            raise ValueError(
                "paged_mqa_logits_metadata: context_lens must be non-empty 2-D int32, "
                f"got {context_lens.dtype} {tuple(context_lens.shape)}"
            )
        if block_kv <= 0 or block_kv % 32 != 0:
            raise ValueError(
                f"paged_mqa_logits_metadata: block_kv must be a positive multiple of 32, got {block_kv}"
            )
        if num_sms <= 0:
            raise ValueError(f"paged_mqa_logits_metadata: num_sms must be positive, got {num_sms}")
        if context_lens.is_cuda:
            dev = context_lens.device.index if context_lens.device.index is not None else 0
            sms = torch.cuda.get_device_properties(dev).multi_processor_count
            if num_sms != sms:
                raise ValueError(
                    f"paged_mqa_logits_metadata: num_sms={num_sms} differs from device SM count {sms}"
                )
        if out.dtype != torch.int32 or out.shape != (num_sms + 1, 2):
            raise ValueError(
                f"paged_mqa_logits_metadata: out must be int32 ({num_sms + 1}, 2), "
                f"got {out.dtype} {tuple(out.shape)}"
            )


paged_mqa_logits_metadata = PagedMqaLogitsMetadata()
