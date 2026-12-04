# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification matrix for the allreduce catalog entry.

Same shape as the allgather and reducescatter matrices beside it: run plainly,
this script is its own launcher. It spawns one rank per device named in
CUDA_VISIBLE_DEVICES and kills the whole process group on the first failure
or at the deadline, because a broken collective hangs rather than raising.

    CUDA_VISIBLE_DEVICES=0,1,2,3 python _allreduce_op_matrix.py
    CUDA_VISIBLE_DEVICES=0,1 python _allreduce_op_matrix.py

The world size is the number of visible devices, and a run certifies the cells
whose `world` matches it. The collected entry point runs both sizes.

Not a pytest module, for the same reason as its siblings: the `check_*`
bodies are one ordered sequence inside one job and read rank state that only
`_run_one_rank` binds.

The IPC workspace needs one host-side exchange of memory handles across the
TP group. The engine does that through `Distributed.get(mapping)`, which under
MPI-disabled mode is `TorchDist` and requires Ray. These ranks rendezvous
through torch.distributed alone, so `_HostExchange` below stands in for it
with a gloo group. It carries only that exchange; the allreduce itself runs on
the real NCCL communicator and the real IPC buffers.

`TorchDist` also registers the world and node-local process groups with the
C++ side (`init_pg`). The `_pg` symbol reads both on its first call to find
which ranks share a node, and dereferences null when they are missing. The
rank body registers them the same way, with the backend pair a Ray worker uses.
"""

import functools
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, List

import torch
import torch.distributed as dist

assert torch.cuda.is_available(), "allreduce requires CUDA devices"

_WORKER_FLAG = "--rank-worker"
DEADLINE_S = 900

# Bound inside the rank body, never in the launcher: importing the entry pulls
# in tensorrt_llm, and the launcher must carry no CUDA or MPI state.
allreduce: Any = None
entry: Any = None
validating: Any = None
GROUP_ARGS: dict = {}
RANK = 0
WORLD = 1
HOST_GROUP: Any = None
# The entry's own cells, then each target's (`_target_cells`).
CELLS: tuple = ()

# Decode graph batch sizes a served default engine captures, sampled: the
# smallest, a power of two, a size that is not one, and the cap.
GRAPH_BATCH_SIZES = (1, 8, 13, 128)


def _target_cells() -> dict:
    """`TARGET_CELLS`: the shapes each shipped target calls this entry with, by
    target directory under `models/`. The entry's own `CELLS` are the op's
    whoever calls it.

    A function the rank body calls: `Cell` lives in tensorrt_llm, which the
    launcher must not import.
    """
    from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
    from tensorrt_llm.functional import AllReduceFusionOp

    # Ergo under attention TP inside one node: four ranks of a GB300 tray or
    # of a B300 node, or eight of a B300 node. A plain sum (`op=NONE`, no
    # residual, no norm weight) of bf16 partial sums at hidden 8192, twice per
    # layer: `T` rows after the attention output projection or the dense
    # block, and `2 T` rows after a MoE layer, the routed partial sums and
    # then the shared expert's. The row counts span what AUTO picks at this
    # width: the one-shot kernel for a decode step, the two-shot kernel for a
    # prefill chunk, and NCCL for a message past the 64 MiB workspace.
    ergo = dict(
        hidden=8192,
        dtype=torch.bfloat16,
        eps=0.0,
        op=int(AllReduceFusionOp.NONE),
        strategy=entry.AUTO,
    )
    ergo_messages = (
        (1, "attention output, one decode token"),
        (2, "MoE layer, one decode token: routed and shared partial sums"),
        (18, "MoE layer, a DSpark verify step of one request: 2 x 9 rows"),
        (144, "MoE layer, a DSpark verify step of 8 requests: 2 x 72 rows"),
        (2048, "attention output, a 2048-token prefill chunk"),
        (4096, "MoE layer, a 2048-token prefill chunk: a 64 MiB message"),
        (32768, "MoE layer, a max_num_tokens prefill chunk: 2 x 16384 rows"),
    )
    return {
        "ergo/ergo_mxfp4__sm_103__default": tuple(
            Cell(
                why=f"ergo plain sum, {message}, tp{world}"
                + (" in one node" if world == 8 else ""),
                spec=dict(world=world, rows=rows, **ergo),
            )
            for world in (4, 8)
            for rows, message in ergo_messages
        ),
    }


def _outputs(out) -> tuple:
    """The op's outputs as a tuple: the fused form returns `(norm_out,
    residual_out)`, a plain sum one tensor."""
    return out if isinstance(out, tuple) else (out,)


def _compare(out, ref) -> None:
    """5 ulp per element against the row scale, 1.25 ulp relative RMS, on
    every output.

    Measured on GB300 with the gpt-oss payloads (hidden 2880, bf16, 20 seeds,
    1 to 8192 rows):

    - world 2 and 4, up to 2048 rows: at most 2.56 ulp per element and
      0.91 ulp RMS. Two and four ranks measure the same here, so these
      kernels accumulate in fp32.
    - world 4, 8192 rows: 4.00 ulp per element, 0.97 ulp RMS. World 2 at
      8192 rows stays at 2.56. The error grows with the rank count only at
      this size, where AUTO takes the NCCL fallback, consistent with a path
      that rounds to bf16 at each rank's addition.

    The deepseek cells (hidden 7168) run under the same band.

    `norm_out` measures closer to a norm of the fp32 sum than to a norm of
    the bf16-rounded `residual_out`, so the reference's norm reads the fp32
    sum. Most of the RMS is the two bf16 roundings being compared: the
    reference's and the kernel's.

    A dropped or doubled rank moves the result by tens of ulp;
    `check_the_gate_discriminates_a_wrong_reduction` checks the band refuses
    one. World 8 runs only inside one B200 or B300 node, and its cells pass
    this band there; the per-element error was not recorded. Across GB300
    trays every message takes the path whose error grows with the rank
    count, so a cross-tray cell needs a new measurement
    (`comm/mnnvl_allreduce` is the entry for that topology).

    The Ergo cells are a plain sum (`op=NONE`, hidden 8192): one output, the
    sum the fused form adds the residual to. They run under the same band;
    their error was not recorded.
    """
    # Imported here, not at module scope: _validating imports tensorrt_llm,
    # which the launcher must not, and the rank body puts it on sys.path.
    from _validating import assert_within_ulp

    outs, refs = _outputs(out), _outputs(ref)
    assert len(outs) == len(refs), (len(outs), len(refs))
    for o, r in zip(outs, refs):
        assert_within_ulp(o, r, element_ulp=5.0, rms_ulp=1.25)


class _HostExchange:
    """The one call `IpcMemory` makes on `Distributed`: a TP-group allgather of
    host objects."""

    def tp_allgather(self, obj: Any) -> List[Any]:
        gathered: List[Any] = [None] * WORLD
        dist.all_gather_object(gathered, obj, group=HOST_GROUP)
        return gathered


def _payload(rank: int, rows: int, hidden: int, seed: int) -> torch.Tensor:
    """One rank's partial sum: bf16 values of the scale a projection produces.

    Every rank can regenerate every other rank's payload from the seed, which
    is what lets the reference be arithmetic rather than a second collective.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed * 977 + rank + 1)
    return torch.randn(rows, hidden, generator=gen, device="cuda").to(torch.bfloat16)


def _residual_and_weight(rows: int, hidden: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed * 31 + 7)
    residual = torch.randn(rows, hidden, generator=gen, device="cuda").to(torch.bfloat16)
    weight = (1.0 + 0.1 * torch.randn(hidden, generator=gen, device="cuda")).to(torch.bfloat16)
    return residual, weight


def _operands(rows: int, hidden: int, seed: int, op: int):
    """The residual and norm weight a call passes: the fusion's own, or None
    and None for a plain sum, which reads neither."""
    if op != entry.RESIDUAL_RMS_NORM:
        return None, None
    return _residual_and_weight(rows, hidden, seed)


def _call(x, residual, weight, eps, op):
    return allreduce(
        x,
        residual=residual,
        norm_weight=weight,
        scale=None,
        bias=None,
        op=op,
        eps=eps,
        trigger_completion_at_end=False,
    )


def _reference(rows, hidden, seed, residual, weight, eps, op):
    inputs = [_payload(r, rows, hidden, seed) for r in range(WORLD)]
    return entry.allreduce.reference(inputs, residual, weight, eps, op)


def _cells():
    """`entry.allreduce.CELLS` and the targets' cells, at this world size."""
    return [c for c in CELLS if c.spec["world"] == WORLD]


def _each_mode(check):
    """Run `check` once per fusion mode certified at this world size, on the
    spec of that mode's first cell."""

    @functools.wraps(check)
    def run() -> None:
        modes: dict = {}
        for cell in _cells():
            modes.setdefault(cell.spec["op"], cell.spec)
        for spec in modes.values():
            check(spec)

    return run


def check_certified_cells() -> None:
    """Every cell at this world size, inside `validating`, against the entry's
    reference and this file's band."""
    cells = _cells()
    assert cells, f"no cell is certified at world size {WORLD}"
    for i, cell in enumerate(cells):
        spec = cell.spec
        seed = 4000 + 17 * i
        x = _payload(RANK, spec["rows"], spec["hidden"], seed)
        residual, weight = _operands(spec["rows"], spec["hidden"], seed, spec["op"])
        with validating(entry.allreduce):
            out = _call(x, residual, weight, spec["eps"], spec["op"])
        ref = _reference(
            spec["rows"], spec["hidden"], seed, residual, weight, spec["eps"], spec["op"]
        )
        try:
            _compare(out, ref)
        except AssertionError as exc:
            raise AssertionError(f"{cell.why}: {exc}") from exc
        dist.barrier()


@_each_mode
def check_inputs_are_untouched(spec) -> None:
    """The op returns fresh tensors and writes none of its arguments. For the
    fused form that is the opposite contract from flashinfer_fused_add_rmsnorm,
    which a target swaps this entry in for."""
    x = _payload(RANK, 32, spec["hidden"], 61)
    residual, weight = _operands(32, spec["hidden"], 61, spec["op"])
    inputs = {"input": x} if residual is None else {"input": x, "residual": residual}
    before = {name: t.clone() for name, t in inputs.items()}
    outs = _outputs(_call(x, residual, weight, spec["eps"], spec["op"]))
    torch.cuda.synchronize()
    for name, t in inputs.items():
        assert torch.equal(t, before[name]), f"{name} was written"
    pointers = [t.data_ptr() for t in inputs.values()]
    for out in outs:
        assert out.data_ptr() not in pointers, "output aliases an input"
    dist.barrier()


@_each_mode
def check_cuda_graph_replay_at_engine_batch_sizes(spec) -> None:
    """One graph per decode batch size, sharing a pool, replayed after the
    input buffers are refilled: the engine's decode path."""
    hidden, eps, op = spec["hidden"], spec["eps"], spec["op"]
    pool = None
    graphs = {}
    for rows in GRAPH_BATCH_SIZES:
        x = _payload(RANK, rows, hidden, 700 + rows)
        residual, weight = _operands(rows, hidden, 700 + rows, op)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                _call(x, residual, weight, eps, op)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        ctx = torch.cuda.graph(graph) if pool is None else torch.cuda.graph(graph, pool=pool)
        with ctx:
            outs = _outputs(_call(x, residual, weight, eps, op))
        persistent = tuple(o.clone() for o in outs)
        if pool is None:
            pool = graph.pool()
        graphs[rows] = (graph, x, residual, weight, outs, persistent)
        dist.barrier()

    for step, rows in enumerate(reversed(GRAPH_BATCH_SIZES)):
        graph, x, residual, weight, outs, _ = graphs[rows]
        seed = 900 + step
        x.copy_(_payload(RANK, rows, hidden, seed))
        if residual is not None:
            new_residual, _ = _residual_and_weight(rows, hidden, seed)
            residual.copy_(new_residual)
        graph.replay()
        torch.cuda.synchronize()
        ref = _reference(rows, hidden, seed, residual, weight, eps, op)
        try:
            _compare(tuple(o.clone() for o in outs), ref)
        except AssertionError as exc:
            raise AssertionError(f"replay rows={rows}: {exc}") from exc
        dist.barrier()


@_each_mode
def check_the_gate_discriminates_a_wrong_reduction(spec) -> None:
    """A reference that drops one rank's contribution must fail the band;
    otherwise the band passes anything."""
    rows, hidden = 64, spec["hidden"]
    x = _payload(RANK, rows, hidden, 81)
    residual, weight = _operands(rows, hidden, 81, spec["op"])
    out = _call(x, residual, weight, spec["eps"], spec["op"])
    short = [_payload(r, rows, hidden, 81) for r in range(WORLD - 1)]
    wrong = entry.allreduce.reference(short, residual, weight, spec["eps"], spec["op"])
    try:
        _compare(out, wrong)
    except AssertionError:
        pass
    else:
        raise AssertionError("the band accepted a sum that is missing one rank")
    dist.barrier()


def check_wrapper_guards() -> None:
    """The guard refuses a strided input and a missing workspace.

    `is_valid` is called directly rather than through a guarded op call: a
    guard that wrongly admitted the missing workspace would hand the kernel a
    null pointer.
    """
    spec = _cells()[0].spec
    hidden = spec["hidden"]
    wide = _payload(RANK, 8, 2 * hidden, 91)
    strided = wide[:, :hidden]
    residual, weight = _residual_and_weight(8, hidden, 91)
    for bad, match in (
        (dict(input=strided), "contiguous"),
        (dict(workspace=None), "workspace"),
    ):
        kwargs = dict(GROUP_ARGS)
        kwargs.update(
            input=_payload(RANK, 8, hidden, 91),
            residual=residual,
            norm_weight=weight,
            scale=None,
            bias=None,
            op=spec["op"],
            eps=spec["eps"],
            trigger_completion_at_end=False,
        )
        kwargs.update(bad)
        try:
            entry.allreduce.is_valid(**kwargs)
        except AssertionError as exc:
            assert match in str(exc), (match, str(exc))
        else:
            raise AssertionError(f"is_valid accepted {sorted(bad)}")
    dist.barrier()


CHECKS = (
    check_certified_cells,
    check_inputs_are_untouched,
    check_cuda_graph_replay_at_engine_batch_sizes,
    check_the_gate_discriminates_a_wrong_reduction,
    check_wrapper_guards,
)


def _run_one_rank() -> int:
    """Body of one spawned rank: run every check; a failing rank exits nonzero
    and the launcher kills its siblings."""
    global RANK, WORLD, HOST_GROUP, GROUP_ARGS, CELLS, allreduce, entry, validating
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    # The spawned rank owns device `rank`. Never LOCAL_RANK: every spawned
    # rank inherits the launching shell's one value, and NCCL then refuses
    # the group with "invalid usage".
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "cuda:nccl,cpu:gloo", init_method="env://", device_id=torch.device("cuda", rank)
    )
    RANK, WORLD = rank, world
    HOST_GROUP = dist.new_group(backend="gloo")

    from tensorrt_llm._torch.distributed import communicator
    from tensorrt_llm._torch.modeling_v2.catalog.comm import allreduce as entry
    from tensorrt_llm._utils import torch_pybind11_abi
    from tensorrt_llm.bindings.internal.process_group import init_pg
    from tensorrt_llm.mapping import Mapping

    # Every rank is on this one node, so the node-local group is all of them.
    local_group = dist.new_group(ranks=list(range(world)), backend="cuda:nccl,cpu:gloo")
    init_pg(dist.group.WORLD, local_group, torch_pybind11_abi())

    communicator.Distributed.get = staticmethod(lambda mapping: _HostExchange())
    mapping = Mapping(world_size=world, rank=rank, gpus_per_node=world, tp_size=world)
    # What a target does in __init__: build the communicator arguments once.
    # The partial is only the call surface, the way the allgather matrix uses
    # one: the guard is armed on the entry itself, and `reference` and `CELLS`
    # are read off `entry.allreduce` directly.
    GROUP_ARGS = entry.allreduce_group_args(mapping)
    allreduce = functools.partial(entry.allreduce, **GROUP_ARGS)

    # Spawned worker, not a pytest module: reach the sibling helper directly.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from _cells import certified_cells
    from _validating import validating as _validating_cm

    validating = _validating_cm
    CELLS = certified_cells(entry.allreduce, _target_cells())

    for check in CHECKS:
        try:
            check()
        except BaseException:
            import traceback

            print(f"[rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            # A rank that leaves a collective early wedges its siblings; exit
            # hard so the launcher kills them at once.
            os._exit(13)
    dist.barrier()
    torch.cuda.synchronize()
    print(f"[rank {RANK}] {len(CHECKS)} checks passed", flush=True)
    sys.stdout.flush()
    os._exit(0)


def _spawn_ranks() -> None:
    """One worker per visible device, rendezvous over env://, all killed on
    the first nonzero exit or at the deadline."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, "set CUDA_VISIBLE_DEVICES to the devices this run owns"
    world_size = len([d for d in visible.split(",") if d.strip()])
    assert world_size >= 2, f"a collective test needs at least 2 devices, got {world_size}"
    # The launcher hosts the rendezvous store, so the port stays bound until
    # the ranks are reaped. TORCHELASTIC_USE_AGENT_STORE makes every rank,
    # rank 0 included, join it as a client (the switch torchrun sets).
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    port = store.port
    env = dict(
        os.environ,
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(world_size),
        TLLM_DISABLE_MPI="1",
        TORCHELASTIC_USE_AGENT_STORE="True",
    )
    # See the allgather matrix: inheriting the launching srun step's PMI
    # namespace lets one failing rank take the whole step down unreported.
    env = {k: v for k, v in env.items() if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_"))}
    print(f"[launcher] spawning {world_size} ranks, rendezvous on :{port}", flush=True)
    children = [
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), _WORKER_FLAG],
            env=dict(env, RANK=str(r)),
            start_new_session=True,
        )
        for r in range(world_size)
    ]

    def _kill_all() -> None:
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for p in children:
            p.wait()

    deadline = time.monotonic() + DEADLINE_S
    live = set(range(world_size))
    failure = None
    while live and failure is None:
        if time.monotonic() > deadline:
            failure = f"did not finish in {DEADLINE_S}s (wedged)"
            break
        for r in sorted(live):
            code = children[r].poll()
            if code is None:
                continue
            live.discard(r)
            if code != 0:
                failure = f"rank {r} exited {code}"
                break
        time.sleep(0.5)
    if failure is not None:
        _kill_all()
        raise AssertionError(f"the {world_size}-rank run failed: {failure}")


if __name__ == "__main__":
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank())
    _spawn_ranks()
    print("OK")
