# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certification matrix for the FP8 target's gather + widening of the vocab-parallel `lm_head`'s
logits over the TP group (`logits_allgather__lm_head`): every output bitwise the NCCL all-gather
in rank order widened by `.float()`, over long mixed sequences of row counts (both slots), with a
rank launching late, eagerly and replayed from a CUDA graph, plus the build's self-check."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

assert torch.cuda.is_available(), "the logits gather requires CUDA devices"

DEADLINE_S = 900
_MODELING_V2_TESTS = Path(__file__).resolve().parents[4]

lg = entry = MPI_RANK = None
RANK = WORLD = COLS = 0
ROWS: tuple = ()


def _shard(rows: int, seed: int, special: bool) -> torch.Tensor:
    """This rank's `[rows, COLS]` bf16 shard: the entry's bit-class payload or plain logits."""
    if special:
        return entry.check_shard(rows, COLS, RANK, seed, "cuda")
    g = torch.Generator(device="cuda").manual_seed(seed * 131 + RANK)
    return (torch.randn(rows, COLS, generator=g, device="cuda") * 6).to(torch.bfloat16)


def _nccl(shard: torch.Tensor) -> torch.Tensor:
    """The stock result: NCCL's all-gather in rank order, concatenated along the vocab, widened."""
    import torch.distributed as dist

    parts = [torch.empty_like(shard) for _ in range(WORLD)]
    dist.all_gather(parts, shard)
    return torch.cat(parts, dim=-1).float()


def _ensure_process_group() -> None:
    """A process group for the NCCL reference, from the environment or a port rank 0 broadcasts."""
    import torch.distributed as dist

    if dist.is_initialized():
        return
    if not all(os.environ.get(k) for k in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE")):
        addr = None
        if RANK == 0:
            import socket

            with socket.socket() as sock:
                sock.bind(("", 0))
                addr = (socket.gethostbyname(socket.gethostname()), sock.getsockname()[1])
        host, port = MPI_RANK.comm.bcast(addr, root=0)
        os.environ["MASTER_ADDR"] = host
        os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        backend="nccl",
        rank=RANK,
        world_size=WORLD,
        device_id=torch.device("cuda", torch.cuda.current_device()),
    )


def _same(got: torch.Tensor, want: torch.Tensor, what: str) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype == torch.float32, what
    differ = int((got.view(torch.int32) != want.view(torch.int32)).sum())
    assert differ == 0, f"{what}: {differ} words differ from NCCL's gather + widening"


def _sequence() -> list[int]:
    """Row counts of served steps: each cell's rows, then 1..max_rows, in a mixed order."""
    seq = list(ROWS) + list(range(1, lg.max_rows + 1))
    g = torch.Generator().manual_seed(77)
    return [seq[i] for i in torch.randperm(len(seq), generator=g).tolist()]


def check_build_self_check_is_clean() -> None:
    """`self_check` (what the target runs at load) against the NCCL gather sees no difference."""
    got = entry.self_check(lg, _nccl, MPI_RANK.mapping)
    assert not any(got["stock"]) and not any(got["reference"]), got


def check_eager_mixed_sequences_are_bitwise_nccl() -> None:
    """Every call of three passes over a mixed sequence (bit classes and plain logits) equals
    NCCL's while the slots alternate; the call counter ends the same on every rank."""
    for p in range(3):
        for i, rows in enumerate(_sequence()):
            shard = _shard(rows, 1000 * p + i, special=(i + p) % 2 == 0)
            _same(entry.logits_allgather(shard, lg), _nccl(shard), f"pass {p} call {i} ({rows})")
    torch.cuda.synchronize()
    assert MPI_RANK.same_on_ranks(lg.state[:2])


def check_a_late_rank_still_gathers_bitwise() -> None:
    """Each rank in turn launches 5 ms late; the others poll until its packets land."""
    for late in range(WORLD):
        for rows in (1, 4, lg.max_rows):
            shard = _shard(rows, 5000 + 17 * late + rows, special=True)
            MPI_RANK.late(late)
            _same(entry.logits_allgather(shard, lg), _nccl(shard), f"rank {late} late, {rows}")
    torch.cuda.synchronize()


def check_graph_replays_are_bitwise_nccl() -> None:
    """A captured decode-like sequence (the target's verify rows, then draft rows) replayed with
    new shards, with eager calls of other row counts between replays."""
    seq = [r for r in ROWS] + [1, 1, 1, lg.max_rows]
    shards = [torch.zeros((r, COLS), dtype=torch.bfloat16, device="cuda") for r in seq]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for s_ in shards:
            entry.logits_allgather(s_, lg)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    MPI_RANK.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [entry.logits_allgather(s_, lg) for s_ in shards]
    torch.cuda.synchronize()
    MPI_RANK.barrier()
    for rep in range(6):
        for j, s_ in enumerate(shards):
            s_.copy_(_shard(s_.shape[0], 9000 + 100 * rep + j, special=(rep + j) % 2 == 0))
        torch.cuda.synchronize()
        MPI_RANK.barrier()
        graph.replay()
        torch.cuda.synchronize()
        for j, (s_, o) in enumerate(zip(shards, outs)):
            _same(o, _nccl(s_), f"replay {rep}, call {j} ({s_.shape[0]} rows)")
        eager = _shard(2 + rep, 9900 + rep, special=False)
        _same(entry.logits_allgather(eager, lg), _nccl(eager), f"eager after replay {rep}")
        MPI_RANK.barrier()
    del graph
    torch.cuda.synchronize()
    assert MPI_RANK.same_on_ranks(lg.state[:2])


CHECKS = (
    check_build_self_check_is_clean,
    check_eager_mixed_sequences_are_bitwise_nccl,
    check_a_late_rank_still_gathers_bitwise,
    check_graph_replays_are_bitwise_nccl,
)


def _run_one_rank() -> int:
    global lg, entry, MPI_RANK, RANK, WORLD, COLS, ROWS
    os.environ.pop("TLLM_DISABLE_MPI", None)
    os.environ.setdefault("TRTLLM_ENABLE_PDL", "1")
    sys.path.insert(0, str(_MODELING_V2_TESTS / "comm"))
    import _lockstep

    MPI_RANK = _lockstep.Rank(_lockstep.parse_args(sys.argv[1:]))
    RANK, WORLD = MPI_RANK.rank, MPI_RANK.world
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.comm import (  # noqa: E501
        logits_allgather__lm_head as entry_module,
    )

    entry = entry_module
    cells = [c.spec for c in entry.logits_allgather.CELLS if c.spec["world"] == WORLD]
    assert cells, f"no cell at world {WORLD}"
    assert len({s["shard_cols"] for s in cells}) == 1, cells
    COLS = cells[0]["shard_cols"]
    ROWS = tuple(s["rows"] for s in cells)
    # The buffers' handles travel over MPI (the engine's TP communicator); the NCCL reference
    # needs a torch process group.
    lg = entry.build(MPI_RANK.mapping, COLS, max(16, max(ROWS)))
    _ensure_process_group()
    code = _lockstep.run_checks(MPI_RANK, list(CHECKS))
    torch.cuda.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    import torch.distributed as dist

    dist.barrier()
    dist.destroy_process_group()
    MPI_RANK.MPI.Finalize()
    os._exit(code)


if __name__ == "__main__":
    sys.path.insert(0, str(_MODELING_V2_TESTS / "comm"))
    import _lockstep

    args = _lockstep.parse_args(sys.argv[1:])
    if args.rank_worker:
        sys.exit(_run_one_rank())
    import _launch  # beside this file

    world = args.world_size or len(_launch.visible_devices())
    worker = [_lockstep.WORKER_FLAG, "--world-size", str(world)]
    _launch.mpirun_ranks(
        __file__, world, worker + ["--fabric-handle", args.fabric_handle], DEADLINE_S
    )
    print("OK: lm_head logits gather")
