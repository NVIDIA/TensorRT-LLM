# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification of OPROJ_PUSH_GEMM's attention boundary, 2 ranks (SM107).

``minimax_m31_ar_prepushed`` is the stock one-shot Lamport AllReduce(RESIDUAL_RMS_NORM) without its push loop, plus the
MXFP8 of the norm. It has no op wrapper (a rule-4 issue in the model code), so its outputs are held to a plain torch
reference over both ranks' inputs (every rank regenerates every rank's inputs from the shared seeds), within the
tolerances derived in ``_check``: the updated residual, the normed rows (against the float64 norm of the op's own
updated rows) and the MXFP8 copy (against the recipe applied to the op's own normed rows: scales exact, codes within
one E4M3 code). Two producers feed it:

1. a test producer doing exactly the stock push: the rank's all-reduce input with every 32-bit word 0x80000000 (-0, the
   Lamport "empty" marker) replaced by +0, stored into this rank's section of every rank's data slot flag % 3. Random,
   -0-word, zero-row and signed-zero inputs at 1..256 rows;
2. the o_proj GEMM with the Lamport-push epilogue (``kernels/lamport_push_gemm``) at its pinned tactics; the reference
   is the float64 GEMM of each rank's dequantized MXFP8 operands, rounded to bf16.

Before each prepushed call the stock AllReduce(ONESHOT) + mxfp8_quantize runs on the same workspace (the one-shot
Lamport kernel the prepushed boundary replaces), so this also checks that the two kernels keep the workspace's
clear-size and flag protocol consistent.

Its own 2-rank launcher, as ``_m3_allreduce_op_matrix.py`` is; the collected entry point is
``test_modeling_v2_m31_ar_prepushed.py``.

    CUDA_VISIBLE_DEVICES=0,1 python _ar_prepushed_op_matrix.py
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.distributed as dist

assert torch.cuda.is_available(), "the one-shot Lamport all-reduce requires CUDA devices"

_WORKER_FLAG = "--rank-worker"
DEADLINE_S = 1200

H = 6144
K = 4096
EPS = 1e-5
NR = 2
PUSH_ROWS = (1, 49, 104, 128, 176, 224, 256)
PUSH_KINDS = ("randn", "neg0_words", "zero_rows", "signed_zeros")
GEMM_ROWS = (49, 64, 100, 128, 200, 256)
NEG_ZERO_WORD = -(2**31)

RANK = 0
WORLD = 1


class _DevBytes:
    """A uint8 view of raw device memory (a Lamport slot section of this rank or of its peer)."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def _inputs(rows: int, kind: str, seed: int, rank: Optional[int] = None):
    rank = RANK if rank is None else rank
    x = torch.randn(rows, H, device="cuda", generator=_gen(seed)) * 2.0
    if rank == 1:
        x = x + torch.randn(rows, H, device="cuda", generator=_gen(seed + 7))
    x = x.to(torch.bfloat16)
    res = (torch.randn(rows, H, device="cuda", generator=_gen(seed + 1)) * 4).to(torch.bfloat16)
    if kind == "neg0_words":
        # words whose high bf16 is -0 and low is +0: the push must store them as +0
        x.view(torch.int32)[:, ::5] = NEG_ZERO_WORD
    elif kind == "zero_rows":
        # both ranks contribute zero rows and the residual is +0 / -0: all-zero normed rows (MXFP8 scale 0)
        x[: rows // 3] = 0
        res[: rows // 4] = 0.0
        res[rows // 4 : rows // 3] = -0.0
    elif kind == "signed_zeros":
        x = torch.where(x > 0, torch.zeros_like(x), -torch.zeros_like(x))
        res[: rows // 2] = -0.0
    return x.contiguous(), res.contiguous()


def _step(*tensors: torch.Tensor) -> torch.Tensor:
    """One bf16 step (2^-7 relative) at the largest magnitude of ``tensors``, element-wise."""
    mag = torch.stack([t.float().abs() for t in tensors]).amax(0)
    _, exponent = torch.frexp(mag)
    return torch.ldexp(torch.ones_like(mag), exponent - 8)


def _dequant(q: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """fp32 [rows, cols] of MXFP8 codes ``q`` under the 128x4-swizzled UE8M0 scales of ``mxfp8_quantize(.., True)``."""
    rows, cols = q.shape
    kb = cols // 32
    r = torch.arange(rows, device=q.device).view(-1, 1)
    c = torch.arange(kb, device=q.device).view(1, -1)
    index = (
        (r // 128) * (kb // 4) * 512
        + (c // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + c % 4
    )
    e = sf.contiguous().view(torch.uint8).reshape(-1)[index].float()
    codes = q.contiguous().view(torch.float8_e4m3fn).float().view(rows, kb, 32)
    return (codes * torch.exp2(e - 127.0)[..., None]).view(rows, cols)


def _check(name: str, got, parts, residual, norm_w, steps: int, bad: Dict[str, str]) -> None:
    """The prepushed outputs (normed, updated, q, sf) against plain torch over every rank's all-reduce input ``parts``.

    Tolerances:
    - updated: ``steps + 1`` bf16 steps at the largest magnitude of the operands, the cross-rank sum and the result.
      The two ranks' fp32 sum commutes; the reference adds the residual in fp32 and rounds once (half a step). A
      kernel that rounds the cross-rank sum to bf16 first adds half a step at the sum's magnitude, which can exceed
      every operand's (two operands add), then rounds the result (half a step): 1.5 steps apart, so 2 on the bf16 grid
      (``steps`` = 1 for the pushed inputs, which are exact bf16 values; a VR200 run measured exactly
      2 steps where the band was 1); 3 for GEMM producers, whose rows are each within one bf16 ulp of the float64 GEMM
      (an fp32 accumulation of exact MXFP8 products, rounded once), plus that one.
    - normed: one bf16 ulp (2^-7 relative) of the float64 norm of the op's own updated rows: the kernel's fp32
      statistic over 6144 squares is within 6144 * 2^-24 < 2^-11 of it, below a bf16 ulp, then one rounding.
    - MXFP8: the UE8M0 scales exactly (the exponent of the exact amax of the op's own normed block over 448, rounded up)
      and the E4M3 codes within one code (2^-3 relative or 2^-9) under that exact scale.
    """
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.comm.m3_mc_allreduce_norm import (
        mxfp8_rows,
        sf_written,
    )

    normed, updated, q, sf = got
    total = torch.stack([p.float() for p in parts]).sum(0)
    want_updated = (total + residual.float()).to(torch.bfloat16)
    diff = (updated.float() - want_updated.float()).abs()
    band = (steps + 1) * _step(updated, want_updated, total, *parts, residual)
    if not bool((diff <= band).all()):
        bad[name] = f"updated: {float((diff - band).max())} past its band"
        return
    h = updated.double()
    want_normed = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + EPS) * norm_w.double()
    diff = (normed.double() - want_normed).abs()
    if not bool((diff <= 2.0**-7 * want_normed.abs()).all()):
        bad[name] = f"normed: max diff {float(diff.max())}"
        return
    want_q, want_sf = mxfp8_rows(normed)
    written = sf_written(normed.shape[0], H // 32, normed.device)
    got_sf = sf.view(torch.uint8).reshape(-1)[: written.numel()]
    if not torch.equal(got_sf[written], want_sf[written]):
        bad[name] = "mxfp8 scales"
        return
    gq = q.view(torch.float8_e4m3fn).float()
    wq = want_q.view(torch.float8_e4m3fn).float()
    if not bool(((gq - wq).abs() <= wq.abs() * 2.0**-3 + 2.0**-9).all()):
        bad[name] = "mxfp8 codes"


def _stock(ar, x, residual, norm_w):
    from tensorrt_llm._torch.distributed import AllReduceFusionOp, AllReduceParams

    normed, updated = ar(
        x,
        all_reduce_params=AllReduceParams(
            fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
            residual=residual,
            norm_weight=norm_w,
            eps=EPS,
            trigger_completion_at_end=False,
        ),
    )[:2]
    q, sf = torch.ops.trtllm.mxfp8_quantize(normed, True)
    return normed, updated, q, sf


def _prepushed(op, ws, shape_like, residual, norm_w):
    rows = residual.shape[0]
    normed, updated = torch.empty_like(residual), torch.empty_like(residual)
    q = torch.empty(rows, H, dtype=torch.uint8, device="cuda")
    sf = torch.empty((rows + 127) // 128 * 128 * (H // 32), dtype=torch.uint8, device="cuda")
    op(RANK, ws, shape_like, residual, updated, normed, norm_w, EPS, False, q, sf)
    return normed, updated, q, sf


def _run_matrix() -> None:
    import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers trtllm::mxfp8_quantize
    from tensorrt_llm._torch.distributed import AllReduce
    from tensorrt_llm._torch.distributed.ops import get_allreduce_workspace
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2 import (  # noqa: E501
        native_ops,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.kernels import (  # noqa: E501
        lamport_push_gemm as lpg,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import (
        mxfp8_cute_pinned_tactics as pin,
    )
    from tensorrt_llm.functional import AllReduceStrategy
    from tensorrt_llm.mapping import Mapping

    _single_node_cluster_info()
    mapping = Mapping(world_size=WORLD, tp_size=WORLD, rank=RANK, gpus_per_node=WORLD)
    ar = AllReduce(mapping=mapping, strategy=AllReduceStrategy.ONESHOT, dtype=torch.bfloat16)
    ws = get_allreduce_workspace(mapping)
    op = native_ops.minimax_m31_ar_prepushed
    read = lpg.read_device_i64
    wsp = [int(v) for v in ws.cpu().tolist()]
    comm_size = read(wsp[NR * 3 + 1] + 8)
    flag_addr = wsp[NR * 3] + 8
    norm_w = (torch.rand(H, device="cuda", generator=_gen(3)) + 0.5).to(torch.bfloat16)
    bad: Dict[str, str] = {}

    # 1. the test producer: the stock push loop
    for rows in PUSH_ROWS:
        for kind in PUSH_KINDS:
            x, r0 = _inputs(rows, kind, 1000 * rows + len(kind))
            xs = [_inputs(rows, kind, 1000 * rows + len(kind), r)[0] for r in range(WORLD)]
            _stock(
                ar, x, r0, norm_w
            )  # the stock one-shot call on the same workspace (flag protocol)
            torch.cuda.synchronize()
            dist.barrier()
            slot = (read(flag_addr) & 0xFFFFFFFF) % 3
            words = x.view(torch.int32).clone()
            words[words == NEG_ZERO_WORD] = 0
            src = words.view(torch.uint8).reshape(-1)
            for dest in range(NR):
                base = wsp[2 * NR + dest] + slot * comm_size + RANK * src.numel()
                # a view on the owning device (the peer's slot is on the peer GPU); as_tensor(device=) would copy it
                torch.as_tensor(_DevBytes(base, src.numel())).copy_(src)
            torch.cuda.synchronize()
            dist.barrier()
            got = _prepushed(op, ws, x, r0, norm_w)
            torch.cuda.synchronize()
            _check(f"push r{rows} {kind}", got, xs, r0, norm_w, 1, bad)
            dist.barrier()

    # 2. the Lamport-push o_proj GEMM as the producer
    def gemm_operands(rows: int, rank: int):
        w_bf16 = (torch.randn(H, K, device="cuda", generator=_gen(11 + rank)) * 0.05).to(
            torch.bfloat16
        )
        x = (torch.randn(rows, K, device="cuda", generator=_gen(rows + 100 * rank)) * 4).to(
            torch.bfloat16
        )
        x[: rows // 8] = 0
        return (
            *torch.ops.trtllm.mxfp8_quantize(x, True),
            *torch.ops.trtllm.mxfp8_quantize(w_bf16, True),
        )

    def gemm_reference(rows: int, rank: int) -> torch.Tensor:
        act, act_sf, w, w_sf = gemm_operands(rows, rank)
        a = _dequant(act.view(rows, K), act_sf).double()
        return (a @ _dequant(w.view(H, K), w_sf).double().T).to(torch.bfloat16)

    w, w_sf = gemm_operands(64, RANK)[2:]
    launcher = lpg.LamportPushGemmLauncher(ws, RANK, H, K, read)
    for rows in GEMM_ROWS:
        tactic = pin.TACTICS[(H, K, max(64, 1 << (rows - 1).bit_length()))]
        r0 = (torch.randn(rows, H, device="cuda", generator=_gen(rows + 1)) * 4).to(torch.bfloat16)
        act, act_sf = gemm_operands(rows, RANK)[:2]
        ys = [gemm_reference(rows, r) for r in range(WORLD)]
        _stock(
            ar, ys[RANK], r0, norm_w
        )  # the stock one-shot call on the same workspace (flag protocol)
        torch.cuda.synchronize()
        dist.barrier()
        shape_like = torch.empty((rows, H), dtype=torch.bfloat16, device="cuda")
        launcher.run(tactic, act, act_sf, w, w_sf, shape_like)
        got = _prepushed(op, ws, shape_like, r0, norm_w)
        torch.cuda.synchronize()
        _check(f"gemm r{rows} {tactic}", got, ys, r0, norm_w, 3, bad)
        dist.barrier()

    assert not bad, f"rank {RANK}: the prepushed boundary is outside its tolerance: {bad}"
    if RANK == 0:
        print(
            f"[ar_prepushed] {len(PUSH_ROWS) * len(PUSH_KINDS)} pushed cells and {len(GEMM_ROWS)} GEMM cells "
            "within their tolerances",
            flush=True,
        )


def _single_node_cluster_info() -> None:
    """``TorchDist`` (the communicator under ``TLLM_DISABLE_MPI``) asks Ray for each rank's node and GPU to build its
    node-local group. These ranks are spawned without Ray on one node, so every rank reports the same node and its
    own device."""
    from tensorrt_llm._torch.distributed.communicator import TorchDist

    def cluster_info(self):
        if self.cluster_info is None:
            self.cluster_info = [("127.0.0.1", r) for r in range(dist.get_world_size())]
        return self.cluster_info

    TorchDist._get_cluster_info = cluster_info


def _run_one_rank() -> int:
    global RANK, WORLD
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl", init_method="env://", device_id=torch.device("cuda", rank)
    )
    RANK, WORLD = rank, world
    assert WORLD == NR, f"the boundary runs at tp2, got {WORLD} ranks"
    try:
        _run_matrix()
    except BaseException:
        import traceback  # only the rank subprocess's failure path needs it

        print(f"[rank {RANK}] FAILED", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(13)
    dist.barrier()
    torch.cuda.synchronize()
    print(f"[rank {RANK}] passed", flush=True)
    sys.stdout.flush()
    os._exit(0)


def _spawn_ranks() -> None:
    """One worker per claimed device, each in its own session; on the first nonzero exit or the deadline every
    session is killed (as ``_m3_allreduce_op_matrix.py`` does)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, "set CUDA_VISIBLE_DEVICES to the 2 devices this run owns"
    world_size = len([d for d in visible.split(",") if d.strip()])
    assert world_size == NR, (
        f"CUDA_VISIBLE_DEVICES names {world_size} device(s); the matrix runs at 2"
    )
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
    env = {k: v for k, v in env.items() if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_"))}
    children: list = []

    def _kill_all() -> None:
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for p in children:
            p.wait()

    failure: Optional[str] = None
    all_passed = False
    try:
        for r in range(world_size):
            children.append(
                subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), _WORKER_FLAG],
                    env=dict(env, RANK=str(r), LOCAL_RANK=str(r)),
                    start_new_session=True,
                )
            )
        deadline = time.monotonic() + DEADLINE_S
        live = set(range(world_size))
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
        all_passed = failure is None
    finally:
        # Any exit other than every rank passing (a failure, the deadline, an interrupt or an error
        # while starting the workers) kills and reaps every session started so far.
        if not all_passed:
            _kill_all()
    if failure is not None:
        raise AssertionError(f"the {world_size}-rank run failed: {failure}")


if __name__ == "__main__":
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank())
    _spawn_ranks()
    print("OK")
