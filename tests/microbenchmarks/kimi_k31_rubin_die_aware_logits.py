# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 Rubin indexer logits, plain vs die-aware, on one VR200 GPU.

One index-K pool of 64-token pages, each request on random pages, is copied into die-alternating
memory (2 MiB chunks alternating between the two dies, ``die_alternating_copy``). The plain kernel
reads it as shipped; the die-aware build scores every page on the die that holds it, with the
per-die plan built from the pages' addresses. Both are timed as CUDA-graph replays with L2 flushed
before each launch, and their logits are compared on every row's causal keys. No weights needed.

    python tests/microbenchmarks/kimi_k31_rubin_die_aware_logits.py \
        --batch 16 --context 131072 --next-n 4
"""

import argparse

import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.rubin_die_locality import (
    DIE_CHUNK_BYTES,
    die_alternating_copy,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_die_logits_plan import (
    allocate_plan,
    build_rubin_die_logits_plan,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_fp8_paged_mqa_logits import (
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--context", type=int, default=131072, help="Keys per request.")
    parser.add_argument("--next-n", type=int, default=4, help="Query rows per request (1-8).")
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()

    batch, next_n, gen = args.batch, args.next_n, torch.Generator().manual_seed(0)
    pages = -(-args.context // PAGE)
    num_pages = batch * pages + 8
    table = torch.randperm(num_pages, generator=gen)[: batch * pages].to(torch.int32)
    table = table.view(batch, pages).cuda()
    lens = torch.full((batch,), args.context, dtype=torch.int32, device="cuda")

    plain = torch.randint(0, 0x38, (num_pages, PAGE_BYTES), dtype=torch.uint8, device="cuda")
    plain[:, PAGE * DIM :].view(torch.float32).fill_(1.0)
    placed = die_alternating_copy(plain)
    if placed is None:
        raise SystemExit("needs a two-die GPU (Rubin)")
    # Chunk i of a die-alternating range is on die i % 2: a page's die is its middle byte's chunk.
    middle = placed.data_ptr() + torch.arange(num_pages) * PAGE_BYTES + PAGE_BYTES // 2
    page_die = ((middle // DIE_CHUNK_BYTES) % 2).to(torch.int32).cuda()

    q = (torch.randn(batch, next_n, HEADS, DIM, generator=gen) * 0.5).to(torch.float8_e4m3fn).cuda()
    weights = (torch.rand(batch * next_n, HEADS, generator=gen) / HEADS).cuda()
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    schedule = get_paged_mqa_logits_metadata(lens.view(-1, 1), 64, sms)
    stride = -(-args.context // 256) * 256
    outs = [torch.zeros(batch * next_n, stride, device="cuda")[:, : args.context] for _ in range(2)]

    plan = allocate_plan(batch, pages, torch.cuda.current_device())
    build = _graph(lambda: build_rubin_die_logits_plan(table, lens, page_die, PAGE, plan))
    build()

    def logits(kv, out, die_plan):
        return lambda: rubin_fp8_paged_mqa_logits(
            q,
            kv.view(num_pages, PAGE, 1, DIM + 4),
            weights,
            lens,
            table,
            schedule,
            args.context,
            next_n > 1,
            out,
            die_plan=die_plan,
        )

    plain_us = _time_us(_graph(logits(placed, outs[0], None)), args.iters)
    die_us = _time_us(_graph(logits(placed, outs[1], plan)), args.iters)
    build_us = _time_us(build, args.iters)
    torch.cuda.synchronize()
    exact = all(
        torch.equal(
            outs[0][r, : args.context - next_n + r % next_n + 1],
            outs[1][r, : args.context - next_n + r % next_n + 1],
        )
        for r in range(batch * next_n)
    )
    keys = batch * pages * PAGE
    print(
        f"batch {batch} context {args.context} next_n {next_n}: plain {plain_us:.1f} us "
        f"({keys * (DIM + 4) / plain_us / 1e6:.2f} TB/s), die-aware {die_us:.1f} us "
        f"({die_us / plain_us:.3f}x), plan {build_us:.1f} us per step, "
        f"pages on die 0 {int((page_die == 0).sum())}/{num_pages}, bit-exact {exact}"
    )


if __name__ == "__main__":
    main()
