# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Die-local split-KV decode attention of the global (NoPE) layers over the co-located FP8 cache.

A VR GPU is two dies; every granule of HBM belongs to one of them, by a hash of its physical address.
A head pair's K granule and its V granule sit on one die only when V = K + 2^17
(``kv_slot_colocate``'s slot order; the image's V = K + 2^15 puts them on opposite dies). This entry
reads every granule from an SM of the die that owns it: ``k2::k_attnK`` is a persistent grid (one CTA per SM, two pipes
of one bulk-copy producer warp and eight HMMA consumer warps) whose work items are (request, chunk of 128 blocks,
head-pair class c, die role s); a CTA takes items from its own die's ticket queue (and steals the other's when it runs
dry), and its producer keeps the blocks whose K page label is c ^ s, so roles 0 and 1 together cover every (block, head
pair) exactly once whatever the labels are: a wrong SM table changes only the speed; a wrong page-parity table also
moves blocks between the two roles' partials, a different grouping of the same sums (not bitwise, the same error class).
Q is converted exactly from BF16 to f16 (pre-scaled by the softmax scale in log2 units), K and V exactly from e4m3 to
f16, P is f16; the partials (O, max, sum) of each item go to a workspace. When both pipes of a CTA are done (every item
claimed), the CTA merges in an epilogue: it draws (request, head) tasks, waits on the per-(request, class) arrival
counter, stages the <= 72 partials in its stage shared memory and combines them with ``k_merge11<5>``'s per-element
arithmetic in the same fixed order, so the output is bitwise the two-kernel form (``k_attnD`` + the PDL merge
``k_merge11<5>``). ``prefetch`` 2 makes the producer warp issue
``prefetch.global.L2`` for the K and V granules two blocks ahead of the stage it issues (it changes when bytes reach L2,
never which bytes are read or the order of any sum: bitwise the ``prefetch`` 0 kernel); the target chooses it per GPU
from the board part number (``kernels.global_decode_dielocal.board``). Determinism holds per allocation only: the output
is a deterministic function of the inputs, the die tables and the blocks' physical placement (repeated calls on one pool
are bitwise equal, so is learning twice on one allocation). The role split follows the physical 2 MiB pages, so the same
KV content in another allocation (another boot or rank) or in other slots groups the sums differently: 8,612 of 262,144
output elements differed (rel-L2 3.9e-4) when one pool's content was copied to a second allocation, within the same
error class against fp64. No check may expect identical bits across boots or ranks of this path.

``__call__`` launches one layer as one kernel node (a plain launch: a full dependency on its
predecessor, which wrote the step's K/V and Q; no memset node, no merge kernel, no PDL attribute). Its
counters (the workspace's ``tickets``, ``done`` and ``fm``) must be zero before the first launch
(``make_workspace`` zeros them) and every completed launch leaves them zero again, so the launches of
the 16 layers and of every CUDA-graph replay need no reset; a launch that does not complete (a device
fault) leaves them undefined. It is CUDA-graph capturable; the die tables (``DieTables``) and the
workspace (``Workspace``) are device tensors the caller keeps.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Optional

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: The head geometry the kernel is written for (the checkpoint's under attention DP).
HEADS, KV_HEADS, HEAD_DIM = 128, 16, 64
#: Tokens per KV page (the kernel's 32-token blocks).
PAGE = 32
#: Bytes of one K (or V) page: [16 heads][32 tokens][64] e4m3.
PAGE_BYTES = KV_HEADS * PAGE * HEAD_DIM
#: Blocks per work item (``chunk``): the compact block list's limit.
CHUNK = 128
#: Partials per (request, head class) the merge holds: 2 roles x chunks <= 72, so at most 36
#: chunks of 128 blocks = 4,608 blocks = 147,456 tokens per request.
MAX_PARTIALS = 72
MAX_BLOCKS = MAX_PARTIALS // 2 * CHUNK
#: Requests the counters and partials of a ``Workspace`` are sized for (the decode CUDA graphs' 1..32).
MAX_BATCH = 32
#: Address bits of the die hash (bit 12 and up), with the 2 MiB page parity of ``DieTables.par``.
GMASK_BITS = (1 << 12) | (1 << 13) | (1 << 15) | (1 << 16) | (1 << 18) | (1 << 19) | (1 << 20)
#: V - K of the co-located slot order: one die per head pair.
COLOCATED_VOFF = 1 << 17
#: The producer's L2 prefetch distances (blocks ahead) the library instantiates: 0 (none) and 2.
PREFETCH_DISTANCES = (0, 2)
#: ``Workspace.fm``: [0] the epilogue's task counter, [1] its exit counter, [FM_WAITS + 2 r + c] the
#: passed-wait count of (request r, head class c).
FM_WAITS = 64


@dataclasses.dataclass(frozen=True)
class DieTables:
    """The die of every 2 MiB page of one pool (``par``) and of every SM id (``dtab``), learned on
    this GPU for the pool at ``base`` of ``nbytes`` bytes (whole 2 MiB pages; ``kernels.global_decode_dielocal``).
    The kernel reads ``par[(address >> 21) - (base >> 21)]`` with no bound, so ``par`` holds one entry
    per 2 MiB page any block can touch: a pool of an odd number of 1 MiB slots ends in a half page,
    labelled by the entry after the learned ones (the learner's tables carry that spare entry, 0)."""

    par: torch.Tensor  # uint8 [(nbytes >> 21) + 1] from the learner, device
    dtab: torch.Tensor  # uint8 [1024], device
    base: int
    nbytes: int


@dataclasses.dataclass(frozen=True)
class Workspace:
    """Device buffers of one launch at up to ``max_batch`` requests and ``nbcap`` blocks per request;
    one per device serves every layer (each launch is a full edge after the previous layer's)."""

    tickets: torch.Tensor  # int64 [96]
    done: torch.Tensor  # int32 [2 * max_batch]
    err: torch.Tensor  # int32 [1]: 1 once a length beyond nbcap * 32 was clamped
    fm: torch.Tensor  # int32 [FM_WAITS + 2 * max_batch]: the merge epilogue's counters
    part_o: torch.Tensor  # fp32
    part_ml: torch.Tensor  # fp32
    max_batch: int
    nbcap: int


def make_workspace(device: Any, nbcap: int = MAX_BLOCKS, max_batch: int = MAX_BATCH) -> Workspace:
    """A ``Workspace`` for ``max_batch`` requests of up to ``nbcap`` blocks (85 MB at 32 x 4,608); its
    counters zeroed (the kernel's precondition at its first launch)."""
    nchunks = -(-nbcap // CHUNK)
    items = max_batch * nchunks * 2 * 2 * 8
    return Workspace(
        tickets=torch.zeros(96, dtype=torch.int64, device=device),
        done=torch.zeros(2 * max_batch, dtype=torch.int32, device=device),
        err=torch.zeros(1, dtype=torch.int32, device=device),
        fm=torch.zeros(FM_WAITS + 2 * max_batch, dtype=torch.int32, device=device),
        part_o=torch.empty(items * 512, dtype=torch.float32, device=device),
        part_ml=torch.empty(items * 16, dtype=torch.float32, device=device),
        max_batch=max_batch,
        nbcap=nbcap,
    )


def _layout(table: torch.Tensor) -> int:
    """The block table's row stride (elements), the kernel's ``row_stride``."""
    return int(table.stride(0))


class GlobalDecodeDielocal(OpWrapper):
    """Decode attention of one global layer, die-local, over the paged FP8 pool in place.

    ``pool`` is the KV pool as a flat uint8 tensor from its base (2 MiB aligned); ``table`` the
    requests' ``[B, >= nbcap]`` int32 K block entries (any row stride, unit column stride: in
    serving ``kv_cache_block_offsets[pool][:B, 0]``); block ``b`` of request ``r`` has its K page at
    byte ``table[r, b] * entry_bytes + koff`` of the pool and its V page ``voff`` bytes later, each
    ``[16 heads][32 tokens][64]`` e4m3. ``kv_lens`` holds the int32 lengths including this step's
    token; ``q`` the BF16 queries ``[B, 128, 64]`` (contiguous, query head = 8 x KV head + group);
    ``out`` the BF16 output ``[B, 128 * 64]`` (contiguous). ``tables`` are the pool's ``DieTables``,
    ``workspace`` a ``Workspace`` of at least ``B`` requests and ``nbcap`` blocks; ``nbcap`` the
    block capacity per request (``ceil(max_seq_len / 32)``); ``sm_scale`` the softmax scale; ``mode``
    0 die-local (served), 1 die-agnostic (one queue: the boot self-test's control); ``prefetch`` the
    producer's L2 prefetch distance in blocks, 0 or 2 (the same output bits either way). Returns ``out``.

    Fusion boundary: the K/V append and the query copy (``decode_append_q8`` with a BF16 query
    buffer) before it, the output gate after it; the partials' merge is inside (the kernel's epilogue).
    """

    ARCHS = frozenset({Arch.SM_107})
    #: The shapes, each for both prefetch distances (the served kernel is one of the two per GPU).
    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"{why}; L2 prefetch {'off' if prefetch == 0 else f'{prefetch} blocks ahead'}",
            spec=dict(spec, prefetch=prefetch),
        )
        for prefetch in PREFETCH_DISTANCES
        for why, spec in (
            (
                "one request at the workload's 141,632 tokens (36 chunks; the smallest batch)",
                dict(batch=1, lengths="uniform", kv=141632),
            ),
            (
                "8 requests at 65,536 tokens (a page boundary at every length)",
                dict(batch=8, lengths="uniform", kv=65536),
            ),
            (
                "16 requests at 8,192 tokens (2 chunks: most items of the capacity empty)",
                dict(batch=16, lengths="uniform", kv=8192),
            ),
            (
                "the served shape: 32 requests at 141,632 tokens",
                dict(batch=32, lengths="uniform", kv=141632),
            ),
            (
                "32 requests of served-like lengths 137,500..142,076 (partial last pages, the served maximum)",
                dict(batch=32, lengths="served", kv=142076),
            ),
            (
                "32 requests at edge lengths: 1, 31, 32, 33, 4,095, 4,097 and up to the capacity 147,456",
                dict(batch=32, lengths="edges", kv=147456),
            ),
            (
                "17 requests of random lengths 1..147,456 (an odd batch; varlen)",
                dict(batch=17, lengths="random", kv=147456),
            ),
        )
    )

    note = """
    Numerics: f16 Q (exact from BF16), f16 K/V (exact from e4m3), f16 P, fp32 accumulation and
    softmax state, a fixed merge order; not bitwise to the split-KV path (e4m3 Q, fp8 P, another
    reduction order), so served behind the GSM8K gate. Bitwise the two-kernel form (k_attnD +
    k_merge11<5>) with either prefetch distance. Its error against an fp64
    reference with the exact BF16 queries was measured at 0.1766 % pooled / 0.2307 % worst request
    (synthetic, 32 x 141,632, q RMS 5.47) and 0.1774 / 0.2203 % (served tables); the same kernel
    family's die-agnostic and anti-local modes are bitwise the die-local one.
    V rows at or past the length in a request's last page are zeroed before P.V, so e4m3 NaN
    bytes in unwritten page tails cannot reach the output; K rows there are masked to -inf.
    A length of 0 gives a non-finite row (no key); a decode step always has at least one.
    """

    def __call__(
        self,
        pool: torch.Tensor,
        table: torch.Tensor,
        kv_lens: torch.Tensor,
        q: torch.Tensor,
        out: torch.Tensor,
        tables: DieTables,
        workspace: Workspace,
        koff: int,
        voff: int,
        entry_bytes: int,
        nbcap: int,
        sm_scale: float,
        mode: int,
        prefetch: int,
    ) -> torch.Tensor:
        from ._dielocal.library import DlArgs, library

        lib = library()
        batch = q.shape[0]
        args = DlArgs(
            pool=pool.data_ptr(),
            table=table.data_ptr(),
            kv_lens=kv_lens.data_ptr(),
            q=q.data_ptr(),
            out=out.data_ptr(),
            par=tables.par.data_ptr(),
            dtab=tables.dtab.data_ptr(),
            tickets=workspace.tickets.data_ptr(),
            done=workspace.done.data_ptr(),
            err=workspace.err.data_ptr(),
            fm=workspace.fm.data_ptr(),
            part_o=workspace.part_o.data_ptr(),
            part_ml=workspace.part_ml.data_ptr(),
            entry_bytes=int(entry_bytes),
            koff=int(koff),
            voff=int(voff),
            part_o_numel=workspace.part_o.numel(),
            part_ml_numel=workspace.part_ml.numel(),
            done_numel=workspace.done.numel(),
            tickets_numel=workspace.tickets.numel(),
            fm_numel=workspace.fm.numel(),
            gmask_bits=GMASK_BITS,
            sm_scale=float(sm_scale),
            B=batch,
            row_stride=_layout(table),
            nbcap=int(nbcap),
            chunk=CHUNK,
            mode=int(mode),
            steal=1,
            hint=1,
            pf=int(prefetch),
        )
        if lib.lib.dep8_dielocal_attn(args, torch.cuda.current_stream().cuda_stream):
            raise RuntimeError(f"dep8 global_decode_dielocal: {lib.error()}")
        return out

    def reference(
        self,
        pool: torch.Tensor,
        table: torch.Tensor,
        kv_lens: torch.Tensor,
        q: torch.Tensor,
        out: torch.Tensor,
        tables: DieTables,
        workspace: Workspace,
        koff: int,
        voff: int,
        entry_bytes: int,
        nbcap: int,
        sm_scale: float,
        mode: int,
        prefetch: int,
    ) -> torch.Tensor:
        """fp64 softmax attention over the same e4m3 pages with the exact BF16 queries, request by
        request and KV head by KV head; ``[B, 128 * 64]`` float64 (``out`` is not written)."""
        batch = q.shape[0]
        pages = pool.view(-1, PAGE_BYTES)
        result = torch.empty(batch, HEADS, HEAD_DIM, dtype=torch.float64, device=q.device)
        for r in range(batch):
            length = int(kv_lens[r])
            nb = -(-length // PAGE)
            entries = table[r, :nb].long() * int(entry_bytes)
            k_idx = (entries + int(koff)) // PAGE_BYTES
            v_idx = (entries + int(koff) + int(voff)) // PAGE_BYTES
            k_pages = pages[k_idx].view(nb, KV_HEADS, PAGE, HEAD_DIM)
            v_pages = pages[v_idx].view(nb, KV_HEADS, PAGE, HEAD_DIM)
            for h in range(KV_HEADS):
                k = (
                    k_pages[:, h]
                    .reshape(nb * PAGE, HEAD_DIM)[:length]
                    .view(torch.float8_e4m3fn)
                    .double()
                )
                v = (
                    v_pages[:, h]
                    .reshape(nb * PAGE, HEAD_DIM)[:length]
                    .view(torch.float8_e4m3fn)
                    .double()
                )
                qh = q[r, h * 8 : (h + 1) * 8].double()
                scores = (qh @ k.T) * float(sm_scale)
                p = torch.softmax(scores, dim=-1)
                result[r, h * 8 : (h + 1) * 8] = p @ v
        return result.reshape(batch, HEADS * HEAD_DIM)

    def is_valid(
        self,
        pool: torch.Tensor,
        table: torch.Tensor,
        kv_lens: torch.Tensor,
        q: torch.Tensor,
        out: torch.Tensor,
        tables: DieTables,
        workspace: Workspace,
        koff: int,
        voff: int,
        entry_bytes: int,
        nbcap: int,
        sm_scale: float,
        mode: int,
        prefetch: int,
    ) -> None:
        """Inputs answered wrongly without an error: a length beyond the capacity (clamped, the
        workspace's error word set), a used block outside the pool or past the page-parity table's
        last entry (its label would be read beyond the table), a block table narrower than the
        capacity or not unit-strided, die tables of another pool (wrong page parity index), queries
        or output not the contiguous ``[B, 128, 64]`` / ``[B, 8192]`` BF16 rows, more requests or
        blocks than the workspace holds, and merge counters (``Workspace.fm``) too short for the batch.
        A prefetch distance the library does not instantiate is refused by the library itself."""
        batch = q.shape[0]
        if not (
            q.dtype == torch.bfloat16
            and q.dim() == 3
            and tuple(q.shape[1:]) == (HEADS, HEAD_DIM)
            and q.is_contiguous()
        ):
            raise ValueError(
                f"global_decode_dielocal: q must be contiguous BF16 [B, 128, 64], got {tuple(q.shape)}"
            )
        if not (
            out.dtype == torch.bfloat16
            and out.is_contiguous()
            and out.numel() == batch * HEADS * HEAD_DIM
        ):
            raise ValueError("global_decode_dielocal: out must be contiguous BF16 [B, 8192]")
        if not (
            1 <= batch <= workspace.max_batch and nbcap <= workspace.nbcap and nbcap <= MAX_BLOCKS
        ):
            raise ValueError(
                f"global_decode_dielocal: batch {batch} / nbcap {nbcap} beyond the workspace "
                f"({workspace.max_batch} / {workspace.nbcap}) or the merge's {MAX_BLOCKS} blocks"
            )
        if not (
            table.dtype == torch.int32
            and table.dim() == 2
            and table.stride(1) == 1
            and table.shape[0] >= batch
            and table.shape[1] >= nbcap
        ):
            raise ValueError(
                "global_decode_dielocal: the block table must be int32 [B, >= nbcap], unit column stride"
            )
        if pool.dtype != torch.uint8 or pool.dim() != 1 or pool.data_ptr() % (2 << 20):
            raise ValueError(
                "global_decode_dielocal: the pool must be a flat uint8 tensor from a 2 MiB aligned base"
            )
        if (
            tables.base != pool.data_ptr()
            or tables.nbytes > pool.numel()
            or tables.par.numel() < tables.nbytes >> 21
        ):
            raise ValueError("global_decode_dielocal: die tables learned for another pool")
        if koff % PAGE_BYTES or voff % PAGE_BYTES or entry_bytes % PAGE_BYTES or entry_bytes <= 0:
            raise ValueError(
                "global_decode_dielocal: koff, voff and entry_bytes must be 32 KiB multiples"
            )
        lens = kv_lens[:batch].long()
        if bool((lens < 1).any()) or bool((lens > nbcap * PAGE).any()):
            raise ValueError(
                "global_decode_dielocal: a length outside 1..nbcap * 32 (clamped by the kernel)"
            )
        used = -(-int(lens.max()) // PAGE)
        rows = table[:batch, :used].long()
        live = (
            torch.arange(used, device=rows.device)[None, :] < ((lens + PAGE - 1) // PAGE)[:, None]
        )
        end = rows * int(entry_bytes) + int(koff) + max(int(voff), 0) + PAGE_BYTES
        covered = min(pool.numel(), tables.par.numel() << 21)
        if bool((rows[live] < 0).any()) or bool((end[live] > covered).any()):
            raise ValueError(
                "global_decode_dielocal: a used block outside the pool or the page-parity table"
            )
        if mode not in (0, 1):
            raise ValueError("global_decode_dielocal: mode 0 (die-local) or 1 (die-agnostic)")
        if prefetch not in PREFETCH_DISTANCES:
            raise ValueError(
                f"global_decode_dielocal: prefetch {prefetch} not in {PREFETCH_DISTANCES}"
            )
        fm = workspace.fm
        if not (
            fm.dtype == torch.int32 and fm.is_contiguous() and fm.numel() >= FM_WAITS + 2 * batch
        ):
            raise ValueError(
                "global_decode_dielocal: the workspace's merge counters must be int32 [64 + 2 B]"
            )


global_decode_dielocal = GlobalDecodeDielocal()


def nbcap_for(max_seq_len: int) -> int:
    """Block capacity per request of a deployment: ``ceil(max_seq_len / 32)``."""
    return -(-int(max_seq_len) // PAGE)


def fits_merge(nbcap: int) -> bool:
    """Whether ``nbcap`` blocks fit the merge's 72 partials per (request, class)."""
    return 1 <= nbcap and 2 * math.ceil(nbcap / CHUNK) <= MAX_PARTIALS


def describe(tables: Optional[DieTables], record: Dict[str, Any]) -> str:
    """The die tables' record, for the log line."""
    keys = (
        "sm_die0",
        "sm_die1",
        "validate_agree_sm0",
        "validate_agree_die1",
        "probe_agree_k",
        "probe_agree_v",
        "kv_same_die",
        "selftest_m0_us",
        "selftest_m1_us",
        "selftest_ratio",
        "t_total_s",
    )
    parts = [
        f"{k} {record[k]:.4g}" if isinstance(record.get(k), float) else f"{k} {record.get(k)}"
        for k in keys
        if k in record
    ]
    where = (
        f"pool 0x{tables.base:x} ({tables.nbytes >> 21} pages of 2 MiB)"
        if tables is not None
        else "no pool"
    )
    return f"{where}: " + ", ".join(parts)
