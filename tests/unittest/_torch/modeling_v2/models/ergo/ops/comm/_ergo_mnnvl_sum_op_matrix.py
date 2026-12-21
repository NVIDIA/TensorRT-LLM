# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify the family's `ergo_mnnvl_sum` over a TP group that spans GB300 trays.

Run as one srun task per rank, as `comm/_mnnvl_allreduce_op_matrix.py` is: the cells are world
8 over two trays, and a launcher on one node cannot reach the second. Each task runs

    MASTER_ADDR=<first node> MASTER_PORT=<port> \\
        python _ergo_mnnvl_sum_op_matrix.py --srun

under ``srun --ntasks=8 --ntasks-per-node=4 --kill-on-bad-exit=1``.

Not a pytest module: the `check_*` bodies are one ordered sequence inside one job and read
rank state that only `_run_one_rank` binds. Rank 0 prints each cell's measured error as
``[measure]`` lines.
"""

import functools
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

_MV2_TESTS = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_MV2_TESTS / "comm"))
import _rank_job  # noqa: E402
from _allreduce_op_matrix import _payload  # noqa: E402

GPUS_PER_NODE = 4
"""A GB300 tray. The mapping needs it to see the group span two nodes."""

MAX_ROWS = 2 * 16384
"""The row budget the ModelCore builds its workspace for: the routed and the shared partial
sums of a full step."""

GRAPH_BATCH_SIZES = (1, 2, 18, 144)
"""One and two rows a request, and a DSpark step's nine rows a request at batch 1 and 8,
doubled for a MoE layer's message."""

ELEMENT_ULP = 1.0
RMS_ULP = 0.5
"""The band, in bf16 ulp: per element against the row scale, and relative RMS. The kernel
sums in fp32 and rounds once, as the reference does, so the two can differ by the order the
ranks are added in: at most one bf16 rounding step on an element. Measured on two GB300
trays (world 8, 1 to 4096 rows, five seeds): 0.00 ulp per element and 0.000 ulp RMS."""

ergo_mnnvl_sum: Any = None
entry: Any = None
validating: Any = None
WORKSPACE_ARGS: dict = {}
RANK = 0
WORLD = 1
HIDDEN = 8192


def _ulp_stats(out, ref):
    """Worst element error against the row scale, and relative RMS, in bf16 ulp."""
    ulp = 2.0**-8
    o, r = out.float(), ref.float()
    row = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    elem = ((o - r).abs() / row).max().item() / ulp
    rms = ((o - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt().clamp_min(1e-9)).item() / ulp
    return elem, rms


def _compare(out, ref) -> None:
    assert out.dtype == ref.dtype and out.shape == ref.shape, (out.dtype, out.shape, ref.shape)
    elem, rms = _ulp_stats(out, ref)
    assert elem <= ELEMENT_ULP and rms <= RMS_ULP, (
        f"{elem:.2f} ulp per element (limit {ELEMENT_ULP}), {rms:.3f} ulp RMS (limit {RMS_ULP})"
    )


def _reference(rows, seed):
    return entry.ergo_mnnvl_sum.reference([_payload(r, rows, HIDDEN, seed) for r in range(WORLD)])


def check_certified_cells() -> None:
    """Every cell, inside `validating`, against the reference and the band. Rank 0 also
    reports the error it measured over several seeds."""
    cells = [c for c in entry.ergo_mnnvl_sum.CELLS if c.spec["world"] == WORLD]
    assert cells, f"no cell is certified at world size {WORLD}"
    for i, cell in enumerate(cells):
        rows = cell.spec["rows"]
        worst = [0.0, 0.0]
        for s in range(5):
            seed = 7000 + 17 * i + 1000 * s
            x = _payload(RANK, rows, HIDDEN, seed)
            with validating(entry.ergo_mnnvl_sum):
                out = ergo_mnnvl_sum(x)
            ref = _reference(rows, seed)
            elem, rms = _ulp_stats(out, ref)
            worst = [max(worst[0], elem), max(worst[1], rms)]
            try:
                _compare(out, ref)
            except AssertionError as exc:
                raise AssertionError(f"{cell.why}: {exc}") from exc
            dist.barrier()
        if RANK == 0:
            print(
                f"[measure] world={WORLD} hidden={HIDDEN} rows={rows} "
                f"elem={worst[0]:.2f} rms={worst[1]:.3f} (ulp, 5 seeds)",
                flush=True,
            )


def check_the_input_is_untouched_and_the_output_is_fresh() -> None:
    x = _payload(RANK, 64, HIDDEN, 21)
    x0 = x.clone()
    out = ergo_mnnvl_sum(x)
    torch.cuda.synchronize()
    assert torch.equal(x, x0), "the call wrote its input"
    assert out.data_ptr() != x.data_ptr(), "the call returned its input"
    dist.barrier()


def check_cuda_graph_replay_at_engine_batch_sizes() -> None:
    """Captured once per decode message size, refilled and replayed: the Lamport buffers
    rotate across calls, and a replay must still read fresh data."""
    for rows in GRAPH_BATCH_SIZES:
        x = _payload(RANK, rows, HIDDEN, 31)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                ergo_mnnvl_sum(x)
        torch.cuda.current_stream().wait_stream(stream)
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = ergo_mnnvl_sum(x)
        for rep in range(3):
            seed = 31 + 100 * (rep + 1) + rows
            x.copy_(_payload(RANK, rows, HIDDEN, seed))
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            try:
                _compare(out, _reference(rows, seed))
            except AssertionError as exc:
                raise AssertionError(f"graph replay rows={rows} rep={rep}: {exc}") from exc
        dist.barrier()


def check_the_band_discriminates_a_wrong_sum() -> None:
    """A reference missing one rank must fail the band."""
    rows = 64
    out = ergo_mnnvl_sum(_payload(RANK, rows, HIDDEN, 81))
    short = [_payload(r, rows, HIDDEN, 81) for r in range(WORLD - 1)]
    try:
        _compare(out, entry.ergo_mnnvl_sum.reference(short))
    except AssertionError:
        pass
    else:
        raise AssertionError("the band accepted a sum that is missing one rank")
    dist.barrier()


def check_the_guard_refuses_a_call_past_the_workspace() -> None:
    """The kernel never checks the row count against its buffer; the guard must. Presented a
    buffer view too small for the call, it refuses before the op runs, so no rank enters
    the collective."""
    x = _payload(RANK, 2048, HIDDEN, 91)
    small = WORKSPACE_ARGS["comm_buffer"][:, :1024]
    try:
        with validating(entry.ergo_mnnvl_sum):
            entry.ergo_mnnvl_sum(
                x,
                comm_buffer=small,
                buffer_flags=WORKSPACE_ARGS["buffer_flags"],
                world=WORKSPACE_ARGS["world"],
            )
    except AssertionError as exc:
        assert "workspace" in str(exc), exc
    else:
        raise AssertionError("the guard admitted a call larger than the workspace")
    dist.barrier()


CHECKS = (
    check_certified_cells,
    check_the_input_is_untouched_and_the_output_is_fresh,
    check_cuda_graph_replay_at_engine_batch_sizes,
    check_the_band_discriminates_a_wrong_sum,
    check_the_guard_refuses_a_call_past_the_workspace,
)


def _run_one_rank(device: int) -> int:
    """Body of one srun task. `device` is the node-local index the srun step gave this task
    (see `_rank_job.adopt_srun_env`)."""
    global RANK, WORLD, WORKSPACE_ARGS, ergo_mnnvl_sum, entry, validating
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(device)
    dist.init_process_group(
        "cuda:nccl,cpu:gloo", init_method="env://", device_id=torch.device("cuda", device)
    )
    RANK, WORLD = rank, world

    from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import mnnvl_workspace_args
    from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm import ergo_mnnvl_sum as entry
    from tensorrt_llm.mapping import Mapping

    mapping = Mapping(world_size=world, rank=rank, gpus_per_node=GPUS_PER_NODE, tp_size=world)
    assert mapping.is_multi_node(), "these cells certify a group that spans trays"
    # What the ModelCore does at construction: one workspace, sized for its largest message.
    workspace = mnnvl_workspace_args(
        mapping, max_rows=MAX_ROWS, hidden=HIDDEN, dtype=torch.bfloat16
    )
    WORKSPACE_ARGS = dict(
        comm_buffer=workspace["comm_buffer"],
        buffer_flags=workspace["buffer_flags"],
        world=workspace["world"],
    )
    ergo_mnnvl_sum = functools.partial(entry.ergo_mnnvl_sum, **WORKSPACE_ARGS)

    sys.path.insert(0, str(_MV2_TESTS))
    from _validating import validating as _validating_cm

    validating = _validating_cm

    for check in CHECKS:
        try:
            check()
        except BaseException:
            import traceback

            print(f"[rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(13)
    dist.barrier()
    torch.cuda.synchronize()
    print(f"[rank {RANK}] {len(CHECKS)} checks passed", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    assert "--srun" in sys.argv, "run one rank per srun task: see the module docstring"
    sys.exit(_run_one_rank(device=_rank_job.adopt_srun_env()))
