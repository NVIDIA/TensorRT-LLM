# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 Rubin indexer logits, plain vs die-aware, on one VR200 GPU.

One index-K pool of 64-token pages lives in die-alternating memory (2 MiB chunks alternating
between the two dies, ``die_alternating_copy``); pages that straddle a chunk boundary are never
handed out. Each request gets a random home die, and its 256-key split s takes pages of die
(s + home) % 2, as the KV cache places them. The plain kernel reads the pool as shipped, and also
a copy of it in default memory; the die-aware build lets each die walk its own splits. All are
timed as CUDA-graph replays with L2 flushed before each launch, the per-step schedule apart, and
the die-aware logits are compared with the plain ones on every row's causal keys. No weights
needed.

    python tests/microbenchmarks/kimi_k31_rubin_die_aware_logits.py \
        --batch 16 --context 131072 --next-n 4
"""

import argparse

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
    rubin_fp8_paged_mqa_logits,
)
from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

HEADS, DIM, PAGE = 32, 128, 64
PAGE_BYTES = PAGE * (DIM + 4)


def _graph(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph.replay


def _time_us(fn, iters: int) -> float:
    """Median of ``iters`` launches, each after an L2 flush that the events leave out."""
    flush = torch.empty(
        2 * torch.cuda.get_device_properties(0).L2_cache_size, dtype=torch.uint8, device="cuda"
    )
    times = []
    for _ in range(iters):
        flush.zero_()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    return sorted(times)[len(times) // 2]


def _rule_table(placed: torch.Tensor, batch: int, pages: int, home: list[int], gen):
    """Block table of whole-die pages of ``placed``: split s of request b on die (s + home[b]) % 2."""
    num_pages = placed.shape[0]
    start = placed.data_ptr() + torch.arange(num_pages, dtype=torch.int64) * PAGE_BYTES
    die0, die1 = (start // DIE_CHUNK_BYTES) % 2, ((start + PAGE_BYTES - 1) // DIE_CHUNK_BYTES) % 2
    free = []
    for d in (0, 1):
        ids = torch.nonzero((die0 == die1) & (die0 == d)).flatten()
        free.append(ids[torch.randperm(ids.numel(), generator=gen)].tolist())
    table = torch.zeros(batch, pages, dtype=torch.int32)
    for b in range(batch):
        for j in range(pages):
            table[b, j] = free[(j * PAGE // SPLIT_KV + home[b]) % 2].pop()
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--context", type=int, default=131072, help="Keys per request.")
    parser.add_argument("--next-n", type=int, default=4, help="Query rows per request (1-8).")
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()

    batch, next_n, gen = args.batch, args.next_n, torch.Generator().manual_seed(0)
    pages = -(-args.context // PAGE)
    num_pages = 2 * batch * pages + 1024
    plain = torch.randint(0, 0x38, (num_pages, PAGE_BYTES), dtype=torch.uint8, device="cuda")
    plain[:, PAGE * DIM :].view(torch.float32).fill_(1.0)
    placed = die_alternating_copy(plain)
    if placed is None:
        raise SystemExit("needs a two-die GPU (Rubin)")
    home = torch.randint(0, 2, (batch,), generator=gen, dtype=torch.int32)
    table = _rule_table(placed, batch, pages, home.tolist(), gen).cuda()
    lens = torch.full((batch,), args.context, dtype=torch.int32, device="cuda")

    q = (torch.randn(batch, next_n, HEADS, DIM, generator=gen) * 0.5).to(torch.float8_e4m3fn).cuda()
    weights = (torch.rand(batch * next_n, HEADS, generator=gen) / HEADS).cuda()
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    schedule_meta = get_paged_mqa_logits_metadata(lens.view(-1, 1), 64, sms)
    stride = -(-args.context // 256) * 256
    outs = [torch.zeros(batch * next_n, stride, device="cuda")[:, : args.context] for _ in range(3)]

    schedule = allocate_die_logits_schedule(batch, torch.cuda.current_device())
    schedule.home[:batch].copy_(home)
    build = _graph(lambda: build_rubin_die_logits_schedule(lens, schedule))
    build()

    def logits(kv, out, die_schedule):
        return lambda: rubin_fp8_paged_mqa_logits(
            q,
            kv.view(num_pages, PAGE, 1, DIM + 4),
            weights,
            lens,
            table,
            schedule_meta,
            args.context,
            next_n > 1,
            out,
            die_schedule=die_schedule,
        )

    default_us = _time_us(_graph(logits(plain, outs[0], None)), args.iters)
    plain_us = _time_us(_graph(logits(placed, outs[1], None)), args.iters)
    die_us = _time_us(_graph(logits(placed, outs[2], schedule)), args.iters)
    build_us = _time_us(build, args.iters)
    torch.cuda.synchronize()
    exact = all(
        torch.equal(
            outs[0][r, : args.context - next_n + r % next_n + 1],
            outs[2][r, : args.context - next_n + r % next_n + 1],
        )
        for r in range(batch * next_n)
    )
    keys = batch * pages * PAGE
    print(
        f"batch {batch} context {args.context} next_n {next_n}: default memory {default_us:.1f} us "
        f"({keys * (DIM + 4) / default_us / 1e6:.2f} TB/s), rule-placed plain {plain_us:.1f} us "
        f"({plain_us / default_us:.3f}x), die-aware {die_us:.1f} us ({die_us / default_us:.3f}x), "
        f"schedule {build_us:.1f} us per step, bit-exact {exact}"
    )


if __name__ == "__main__":
    main()
