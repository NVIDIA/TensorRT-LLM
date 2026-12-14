# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the rubin_fp8_paged_mqa_logits entry (family FP8 paged MQA logits, Rubin).

The keys live on random physical pages of a [pages, P, 1, 132] cache view; the schedule comes from
DeepGEMM's schedule builder. Only each row's causal keys are compared. Each sampled cell is gated against
the entry's reference: bit for bit on integer data, within the fp32 accumulation band otherwise.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.rubin_die_locality import (
    DIE_CHUNK_BYTES,
    die_alternating_copy,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_die_logits_schedule import (  # noqa: E501
    SPLIT_KV,
    allocate_die_logits_schedule,
    build_rubin_die_logits_schedule,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_fp8_paged_mqa_logits import (  # noqa: E501
    rubin_fp8_paged_mqa_logits as op,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

__extra_import_path__ = ["../../../..", ".", "../.."]
import _k31_dsa_inputs as inputs  # noqa: E402
from _k31_utils import sample_cells  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="the Rubin family entries are certified on sm_107",
)

#: A boundary and a typical cell of ``op.CELLS``.
_CELLS = sample_cells(op.CELLS, size_key="batch")[:2]
#: The die-aware build also on real-valued data, where a key computed from the wrong page or a
#: second writer to its column shows up as a different value instead of the same integer.
_DIE_CELLS = list(_CELLS) + [c for c in op.CELLS if c.spec["data"] == "randn"][-1:]


_SENTINEL = 12345.0
_ROW_ALIGN = 256


def _out(rows: int, max_context_len: int, row_stride: int | None = None) -> torch.Tensor:
    """A sentinel-filled caller buffer with one spare row, and the [rows, max_context_len] view."""
    stride = -(-max_context_len // _ROW_ALIGN) * _ROW_ALIGN if row_stride is None else row_stride
    base = torch.full((rows + 1, stride), _SENTINEL, dtype=torch.float32, device="cuda")
    return base[:rows, :max_context_len]


def _build(spec, seed: int, lens: list[int] | None = None) -> dict:
    """``lens``: the key count of every request instead of the spec's random draw."""
    gen = torch.Generator().manual_seed(seed)
    batch, next_n = spec["batch"], spec["next_n"]
    lo, hi = spec["context_lens"]
    if lens is None:
        lens = torch.randint(lo, hi + 1, (batch,), generator=gen, dtype=torch.int32)
    else:
        batch, lens = len(lens), torch.tensor(lens, dtype=torch.int32)
    kv_cache, table = inputs.paged_cache(
        lens.tolist(), spec["tokens_per_block"], spec["data"], gen, spec["page_stride_pad"]
    )
    schedule = get_paged_mqa_logits_metadata(
        lens.reshape(-1, 1).cuda(), inputs.SCHEDULE_BLOCK_KV, inputs.num_sms()
    )
    q = inputs.queries(batch * next_n, spec["data"], gen).view(
        batch, next_n, inputs.NUM_INDEX_HEADS, inputs.HEAD_DIM
    )
    return dict(
        q=q,
        kv_cache=kv_cache,
        weights=inputs.weights(batch * next_n, spec["data"], gen),
        context_lens=lens.cuda(),
        block_table=table,
        schedule_meta=schedule,
        max_context_len=spec["max_context_len"],
        kv_evict_first=spec["kv_evict_first"],
        out=_out(batch * next_n, spec["max_context_len"]),
    )


@pytest.mark.parametrize("cell", _CELLS, ids=[c.why[:48] for c in _CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    args = _build(cell.spec, inputs.seed_of(cell))
    first = op(**args).clone()
    flipped = op(**dict(args, kv_evict_first=not args["kv_evict_first"], out=_out(*first.shape)))
    ref = op.reference(**args)
    torch.cuda.synchronize()
    causal = torch.isfinite(ref)
    assert torch.equal(first[causal], flipped[causal]), "the L2 policy changed the logits"
    if cell.spec["data"] == "int":
        assert torch.equal(first[causal], ref[causal])
        return
    inputs.check_paged_logits(first, ref, args, args["q"].shape[1], args["context_lens"])


def _homes(batch: int, layout: str, gen: torch.Generator) -> torch.Tensor:
    if layout == "random":
        return torch.randint(0, 2, (batch,), generator=gen, dtype=torch.int32)
    return torch.full((batch,), int(layout == "ones"), dtype=torch.int32)


def _schedule(args: dict, home: torch.Tensor, split_kv: int = SPLIT_KV):
    """A die-aware schedule over ``args``' requests with homes ``home``; the rows past the batch
    hold the other home, which the kernel must not read."""
    batch = args["q"].shape[0]
    schedule = allocate_die_logits_schedule(batch + 3, torch.cuda.current_device(), split_kv)
    schedule.home[:batch].copy_(home)
    schedule.home[batch:].fill_(1 - int(home[-1]))
    build_rubin_die_logits_schedule(args["context_lens"], schedule)
    return schedule


def _rule_placed(args: dict, home: torch.Tensor, misplaced: float, gen: torch.Generator):
    """``args``' pool copied into die-alternating memory, every page of split s of request b on die
    (s + home[b]) % 2 but a ``misplaced`` share of them on the other die, and the block table of
    the copy; None on a device without two locality domains."""
    kv, table = args["kv_cache"], args["block_table"].cpu()
    page, row = kv.shape[1], kv.shape[1] * kv.shape[3]
    pages = [-(-int(n) // page) for n in args["context_lens"].tolist()]
    num = 2 * sum(pages) + 1024
    pool = die_alternating_copy(torch.zeros(num, row, dtype=torch.uint8, device="cuda"))
    if pool is None:
        return None
    start = pool.data_ptr() + torch.arange(num, dtype=torch.int64) * row
    die0, die1 = (start // DIE_CHUNK_BYTES) % 2, ((start + row - 1) // DIE_CHUNK_BYTES) % 2
    free = [torch.nonzero((die0 == die1) & (die0 == d)).flatten().tolist() for d in (0, 1)]
    placed = torch.zeros_like(table)
    for b, n in enumerate(pages):
        for j in range(n):
            die = (j * page // SPLIT_KV + int(home[b])) % 2
            if torch.rand(1, generator=gen).item() < misplaced:
                die ^= 1
            placed[b, j] = free[die].pop()
    valid = torch.arange(table.shape[1])[None, :] < torch.tensor(pages)[:, None]
    pool[placed[valid].long().cuda()] = kv.reshape(kv.shape[0], -1)[table[valid].long().cuda()]
    return dict(args, kv_cache=pool.view(num, page, 1, kv.shape[3]), block_table=placed.cuda())


def _causal(lens: torch.Tensor, next_n: int, max_context_len: int) -> torch.Tensor:
    """Row b * next_n + t's causal keys: the first lens[b] - next_n + t + 1 columns."""
    ends = lens.long().repeat_interleave(next_n) - next_n + 1
    ends = ends + torch.arange(next_n, device=lens.device).repeat(lens.shape[0])
    return torch.arange(max_context_len, device=lens.device)[None, :] < ends[:, None]


@pytest.mark.parametrize("placement", ["pool", "rule", "rule_misplaced"])
@pytest.mark.parametrize("home", ["random", "ones"])
@pytest.mark.parametrize("cell", _DIE_CELLS, ids=[c.why[:48] for c in _DIE_CELLS])
def test_die_aware_matches_plain(cell, home, placement, certifying):  # noqa: F811
    """Placement only steers which die reads a split: the pool's random pages, pages placed by the
    rule and pages a quarter of them off the rule all give the plain logits, for any homes."""
    certifying(op)
    args = _build(cell.spec, inputs.seed_of(cell))
    plain = op(**args).clone()
    gen = torch.Generator().manual_seed(inputs.seed_of(cell) + 1)
    homes = _homes(args["q"].shape[0], home, gen)
    if placement != "pool":
        args = _rule_placed(args, homes, 0.25 if placement == "rule_misplaced" else 0.0, gen)
        if args is None:
            pytest.skip("die-alternating memory needs two locality domains")
    schedule = _schedule(args, homes.cuda())
    causal = torch.isfinite(op.reference(**args))
    # Once per ticket slot, each twice: a launch's last CTA rearms its slot for the next one.
    for slot in (0, 1, 0, 1):
        die_aware = op(**dict(args, out=_out(*plain.shape), die_schedule=schedule, die_slot=slot))
        torch.cuda.synchronize()
        assert torch.equal(die_aware[causal], plain[causal])
    assert int(schedule.die_state[:, :3].abs().sum()) == 0, "the ticket counters were not rearmed"


@pytest.mark.parametrize("split_kv", [SPLIT_KV, 2 * SPLIT_KV])
@pytest.mark.parametrize("next_n", [1, 4])
def test_die_aware_split_edges(next_n, split_kv, certifying):  # noqa: F811
    """Requests of one split (scored on both dies), of a split and one key, and at every split
    edge up to four splits, beside one long request; also with 512-key placement splits."""
    certifying(op)
    lens = [1, 100, 255, 256, 257, 300, 511, 512, 513, 767, 768, 769, 1023, 1024, 1025, 2049, 9000]
    spec = dict(op.CELLS[0].spec, next_n=next_n, max_context_len=9216, data="int")
    args = _build(spec, seed=next_n, lens=lens)
    plain = op(**args).clone()
    causal = torch.isfinite(op.reference(**args))
    for home in ("zeros", "ones", "random"):
        homes = _homes(len(lens), home, torch.Generator().manual_seed(next_n))
        schedule = _schedule(args, homes.cuda(), split_kv)
        die_aware = op(**dict(args, out=_out(*plain.shape), die_schedule=schedule))
        torch.cuda.synchronize()
        assert torch.equal(die_aware[causal], plain[causal]), home


def test_die_aware_refuses_rows_shorter_than_whole_splits():
    """A 4352-key context with 512-key splits stores up to column 4608, past an exact-width row."""
    spec = dict(op.CELLS[0].spec, next_n=1, max_context_len=4352, data="int")
    args = _build(spec, seed=0, lens=[4352, 300])
    schedule = _schedule(args, torch.zeros(2, dtype=torch.int32, device="cuda"), 2 * SPLIT_KV)
    exact = _out(2, 4352, row_stride=4352)
    with validating(op), pytest.raises(AssertionError, match="whole 512-key splits"):
        op(**dict(args, out=exact, die_schedule=schedule))


def test_die_aware_pdl_alternating_slots():
    """Back-to-back PDL launches on alternate ticket slots, with no host synchronization between
    them, each give the plain logits and leave both slots rearmed."""
    cell = _CELLS[-1]
    args = _build(cell.spec, inputs.seed_of(cell))
    plain = op(**args).clone()
    homes = _homes(args["q"].shape[0], "random", torch.Generator().manual_seed(7))
    schedule = _schedule(args, homes.cuda())
    causal = _causal(args["context_lens"], args["q"].shape[1], args["max_context_len"])
    outs = [_out(*plain.shape) for _ in range(6)]
    for k, out in enumerate(outs):
        op(**dict(args, out=out, pdl=True, die_schedule=schedule, die_slot=k & 1))
    torch.cuda.synchronize()
    for out in outs:
        assert torch.equal(out[causal], plain[causal])
    assert int(schedule.die_state[:, :3].abs().sum()) == 0, "the ticket counters were not rearmed"


def test_die_aware_cuda_graph():
    """The schedule build and the die-aware launch captured in one CUDA graph: replays after new
    context lengths and homes are written in place give the plain logits of those lengths."""
    lens = [9000, 3000, 700, 256, 5000, 8000]
    spec = dict(op.CELLS[0].spec, next_n=4, max_context_len=9216, data="int")
    args = _build(spec, seed=3, lens=lens)
    batch, next_n = len(lens), 4
    schedule = _schedule(args, torch.zeros(batch, dtype=torch.int32, device="cuda"))
    ctx_lens = args["context_lens"]
    out = _out(batch * next_n, args["max_context_len"])

    def step():
        build_rubin_die_logits_schedule(ctx_lens, schedule)
        op(**dict(args, context_lens=ctx_lens, out=out, die_schedule=schedule))

    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    gen = torch.Generator().manual_seed(11)
    for _ in range(3):
        new = torch.tensor([int(torch.randint(1, n + 1, (1,), generator=gen)) for n in lens])
        ctx_lens.copy_(new.to(torch.int32))
        schedule.home[:batch].copy_(_homes(batch, "random", gen))
        graph.replay()
        plain_args = dict(
            args,
            context_lens=new.to(torch.int32).cuda(),
            schedule_meta=get_paged_mqa_logits_metadata(
                new.to(torch.int32).reshape(-1, 1).cuda(),
                inputs.SCHEDULE_BLOCK_KV,
                inputs.num_sms(),
            ),
            out=_out(batch * next_n, args["max_context_len"]),
        )
        plain = op(**plain_args)
        torch.cuda.synchronize()
        causal = _causal(new.cuda(), next_n, args["max_context_len"])
        assert torch.equal(out[causal], plain[causal])
