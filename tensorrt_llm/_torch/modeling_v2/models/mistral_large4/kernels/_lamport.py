# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# FORKED_FROM: tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/ops/comm/_lamport.py@9d50cf3c65  # noqa: E501
"""The workspace the TP Lamport all-reduce entries are handed.

The kernel module is `_tp4_allreduce_fused_rms_kernel`, beside this one and
private to the family. `cute_dsl_allreduce_add_rmsnorm`,
`allreduce_add_rmsnorm_nvfp4` and `allreduce_add2_rmsnorm` launch from this
workspace.

`build_workspace` compiles four kernels: the pure all-reduce, the all-reduce
fused with the residual add and RMSNorm (one-shot and two-shot), and the
one-shot fused form that also emits an NVFP4-quantized norm output; on request
a fifth, the one-shot fused form whose partial is the sum of two inputs. They
read and write the same symmetric-memory peer buffers and rotate the same device
slot counter, so every collective of a forward goes through one
`LamportWorkspace`, built once at load by `build_workspace`.

The kernel reads its slot from the counter in device memory and advances it
itself, which is what lets one CUDA graph capture every collective of a
forward and still rotate slots on replay. The peer buffers are three slots x
world x the token budget, so every row count up to the budget fits.

`ensure_process_group` is also how a target's own symmetric-memory workspaces
bring their group up.

Not an entry: it holds what the entries are handed, and no entry owns it.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from dataclasses import dataclass

import cutlass
import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

from . import _tp4_allreduce_fused_rms_kernel as _ar
from ._lamport_topology import check_lamport_topology

_PING_PONG = 3
_SIGNAL_STATE = 6
_TWOSHOT_FLAG_REGIONS = _ar._TWOSHOT_FLAG_REGIONS
_TWOSHOT_ROWS_PER_CTA = _ar._TWOSHOT_ROWS_PER_CTA
# In-band readiness: bitwise bf16 -0.0 marks a slot not yet arrived, as TRT-LLM's own
# Lamport backend does. Separate ready flags double the peer traffic.
_NEG_ZERO_BF16 = -32768
# PDL release points. The module default, `strict`, hangs here: it waits at entry for a
# producer release the flashinfer and torch kernels ahead of it never issue. `entry` on the
# fused ops releases a PDL-launched dependent at the kernel's entry, so it can overlap the
# allreduce's NVLink wait.
_PDL_POLICY = "output_safe"
_FUSED_PDL_POLICY = "entry"
_FUSED_QUANT_PDL_POLICY = "entry"
_FUSED_OPTIONS = dict(
    all_to_all_cluster_reduction=True,
    last_cta_signal_advance=True,
    elide_self_rank=True,
    rotate_peer_order=True,
    rotated_poll_order=True,
)
#: Above this many rows the add+RMSNorm entry runs two-shot: one-shot has every rank pull
#: the whole message from every peer. Below it two-shot measured slower. The choice is a
#: function of the row count alone, and every rank derives the row count from the same
#: batch, so all ranks take the same side.
TWOSHOT_ABOVE = 3072


def _is_loopback_address(addr: str) -> bool:
    """True when ``addr`` is a loopback IP literal or ``localhost``."""
    if addr.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(addr).is_loopback
    except ValueError:
        return False


def _has_matching_launcher_env(rank: int, world: int) -> bool:
    """True when the process environment carries a valid rendezvous for (rank, world)."""
    master_addr = os.environ.get("MASTER_ADDR", "").strip()
    master_port = os.environ.get("MASTER_PORT", "").strip()
    env_rank = os.environ.get("RANK", "").strip()
    env_world = os.environ.get("WORLD_SIZE", "").strip()
    if not (master_addr and master_port and env_rank and env_world):
        return False
    try:
        port = int(master_port)
        parsed_rank = int(env_rank)
        parsed_world = int(env_world)
    except ValueError:
        return False
    return 0 < port <= 65535 and parsed_rank == rank and parsed_world == world


def ensure_process_group(rank: int, world: int) -> None:
    """Bring up `torch.distributed` for this rank if nothing has yet.

    `symm_mem.rendezvous` needs a process group. The engine's ranks are
    MPI-spawned and TRT-LLM's collectives use their own transport, so there may
    be none. Uses `ensure_lamport_torch_distributed` when available, and
    otherwise mirrors its fresh OS-assigned `TCPStore` rendezvous (binding port
    0 on rank 0, preserving a matching launcher `MASTER_ADDR` when present,
    broadcasting over `mpi_comm()`, and never mutating `os.environ`).
    """
    from tensorrt_llm._torch.disaggregation.native.utils import get_local_ip
    from tensorrt_llm._torch.distributed import initialization as dist_init

    ensure_shared = getattr(dist_init, "ensure_lamport_torch_distributed", None)
    if ensure_shared is not None:
        ensure_shared(rank, world, resolve_host=get_local_ip)
        return

    import torch.distributed as dist
    from torch.distributed.constants import default_pg_timeout

    if dist.is_initialized():
        assert dist.get_world_size() == world and dist.get_rank() == rank, (
            f"the process group is rank {dist.get_rank()} of {dist.get_world_size()}; "
            f"the collective was built for rank {rank} of {world}"
        )
        return

    device_id = torch.device("cuda", torch.cuda.current_device())
    from tensorrt_llm._utils import mpi_comm

    comm = mpi_comm()
    if comm.Get_size() == 1 and world > 1 and _has_matching_launcher_env(rank, world):
        dist_init.init_torch_distributed(
            backend="nccl",
            rank=rank,
            world_size=world,
            device_id=device_id,
        )
        return

    if comm.Get_size() != world or comm.Get_rank() != rank:
        raise RuntimeError(
            f"[Lamport] configured MPI communicator is rank {comm.Get_rank()} of "
            f"{comm.Get_size()}, expected rank {rank} of {world}."
        )

    store = None
    payload = None
    if rank == 0:
        try:
            launcher_addr = (
                os.environ["MASTER_ADDR"].strip()
                if _has_matching_launcher_env(rank, world)
                else None
            )
            addr = launcher_addr if launcher_addr is not None else get_local_ip()
            loopback = _is_loopback_address(addr)
            store = dist.TCPStore(
                addr,
                0,
                world,
                is_master=True,
                timeout=default_pg_timeout,
                wait_for_workers=False,
            )
            payload = (addr, store.port, loopback, None)
        except Exception as err:
            payload = (None, None, False, repr(err))
    host, port, loopback, error = comm.bcast(payload, root=0)
    if error is not None:
        raise RuntimeError(
            f"[Lamport] rank 0 could not host the torch.distributed rendezvous store: {error}"
        )
    if loopback:
        hostnames = comm.allgather(socket.gethostname())
        if any(name != hostnames[0] for name in hostnames):
            raise RuntimeError(
                f"[Lamport] rank 0's hostname {hostnames[0]!r} does not resolve to an "
                f"address other hosts can reach (got loopback {host}), so it can only "
                f"serve the torch.distributed rendezvous on loopback, but the MPI "
                f"ranks span several hosts ({sorted(set(hostnames))}). "
                f"Map rank 0's hostname to a routable address."
            )
    if store is None:
        store = dist.TCPStore(host, port, world, is_master=False, timeout=default_pg_timeout)
    dist_init.init_torch_distributed(
        backend="nccl",
        store=store,
        rank=rank,
        world_size=world,
        device_id=device_id,
    )


@dataclass(frozen=True)
class LamportWorkspace:
    """One set of peer buffers and compiled kernels serving every collective in the forward.

    Every compiled kernel is symbolic in the row count, so one compile each covers every
    row count up to `max_rows`; the kernel reads the active rows off its input's shape.
    `state` is the device slot counter: every launch of any of the four kernels reads and
    advances it on the device, so the workspace's tensors are shared state even though the
    dataclass is frozen. One workspace per rank per process.
    """

    hidden: int
    eps: float
    max_rows: int
    rank: int
    world: int
    #: This rank's `[3, world, max_rows * hidden]` bf16 symmetric buffer and its
    #: `[3, 2, ceil(max_rows / 4)]` int32 two-shot block-ready flags.
    buffer: torch.Tensor
    flags: torch.Tensor
    #: Every rank's buffer and flags, mapped into this rank, in rank order.
    peer_buffers: list
    peer_flags: list
    #: `[6]` int32: entry counter, current slot, per-slot vector counts, release epoch.
    state: torch.Tensor
    #: The multicast address of `buffer`, or 0 when any rank has none.
    multicast_base: int
    pure: object
    fused: object
    fused_quant: object
    fused_twoshot: object
    #: The one-shot fused kernel over `input + input2`, or None when not built.
    fused_add2: object = None


def build_workspace(
    hidden: int,
    eps: float,
    max_rows: int,
    rank: int,
    world: int,
    add_second_input: bool = False,
) -> LamportWorkspace:
    """Bring up the group, pin the peer buffers, agree multicast, compile the kernels.

    Collective: every rank of the group calls it, with the same `hidden`, `eps` and
    `max_rows`. Allocates `3 * world * max_rows * hidden` bf16 plus
    `3 * 2 * ceil(max_rows / 4)` int32 two-shot ready flags of symmetric memory per
    rank, and compiles four CuTe DSL kernels (pure, fused, fused+quant, fused two-shot)
    for this rank on the current device, and with `add_second_input` a fifth, the
    one-shot fused kernel over two inputs.
    Checks that cross-host ranks can exchange peer memory before their first rendezvous.

    The multicast decision is agreed across the group: a rank compiling the multicast
    variant while a peer did not would wait on a store that never lands.
    """
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    ensure_process_group(rank, world)
    dev = torch.device("cuda", torch.cuda.current_device())
    flag_blocks = max(1, (max_rows + _TWOSHOT_ROWS_PER_CTA - 1) // _TWOSHOT_ROWS_PER_CTA)
    flags = symm_mem.empty(
        (_PING_PONG, _TWOSHOT_FLAG_REGIONS, flag_blocks), dtype=torch.int32, device=dev
    ).zero_()
    check_lamport_topology(flags, world)
    numel = max_rows * hidden
    buffer = symm_mem.empty((_PING_PONG, world, numel), dtype=torch.bfloat16, device=dev)
    # Every slot starts not-ready, or the first exchange reads uninitialized memory as data.
    buffer.view(torch.int16).fill_(_NEG_ZERO_BF16)
    group = dist.group.WORLD
    name = getattr(group, "group_name", group)
    bh = symm_mem.rendezvous(buffer, group=name)
    fh = symm_mem.rendezvous(flags, group=name)
    peer_buffers = [bh.get_buffer(peer, buffer.shape, buffer.dtype) for peer in range(world)]
    peer_flags = [fh.get_buffer(peer, flags.shape, flags.dtype) for peer in range(world)]
    state = torch.zeros(_SIGNAL_STATE, dtype=torch.int32, device=dev)
    try:
        mc = int(getattr(bh, "multicast_ptr", 0) or 0)
    except Exception:  # noqa: BLE001 -- no multicast on this fabric is an answer
        mc = 0
    # Agreed over the process group that `rendezvous` just used, so it needs no MPI:
    # the minimum of every rank's "has multicast" flag.
    agreed = torch.tensor([1 if mc != 0 else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
    use_mc = bool(agreed.item())

    use_pdl = get_env_enable_pdl()
    common = dict(use_ready_flags=False, use_pdl=use_pdl)
    # Parallel-wave peer polling + 8-CTA geometry is validated on SM107; keep SM103 on its
    # baseline fused all-reduce kernel unless SM107 is detected on this device.
    parallel_poll_kw = (
        {} if torch.cuda.get_device_capability(dev) == (10, 7) else {"parallel_poll_peers": False}
    )
    pure = _ar.compile_pure_for_rank(
        rank, world, dev.index, hidden, pdl_release_policy=_PDL_POLICY, **common
    )
    fused = _ar.compile_fused_for_rank(
        rank,
        world,
        dev.index,
        hidden,
        eps=eps,
        pdl_release_policy=_FUSED_PDL_POLICY,
        prefetch_fused_inputs=True,
        multicast_publish=use_mc,
        **parallel_poll_kw,
        **_FUSED_OPTIONS,
        **common,
    )
    # Same transport, slots and signal state as the fused op; only the epilogue differs,
    # so the two interleave.
    fused_quant = _ar.compile_fused_out_quant_for_rank(
        rank,
        world,
        dev.index,
        hidden,
        eps=eps,
        pdl_release_policy=_FUSED_QUANT_PDL_POLICY,
        prefetch_fused_inputs=True,
        multicast_publish=use_mc,
        **parallel_poll_kw,
        **_FUSED_OPTIONS,
        **common,
    )
    # The fused kernel's options and transport over `input + input2`; it interleaves with
    # the others on the same slots and signal state.
    fused_add2 = None
    if add_second_input:
        fused_add2 = _ar.compile_fused_for_rank(
            rank,
            world,
            dev.index,
            hidden,
            eps=eps,
            pdl_release_policy=_FUSED_PDL_POLICY,
            prefetch_fused_inputs=True,
            multicast_publish=use_mc,
            add_second_input=True,
            **parallel_poll_kw,
            **_FUSED_OPTIONS,
            **common,
        )
    fused_twoshot = _ar.compile_fused_twoshot_for_rank(
        rank,
        world,
        dev.index,
        hidden,
        eps=eps,
        use_pdl=use_pdl,
        pdl_release_policy=_PDL_POLICY,
    )
    return LamportWorkspace(
        hidden=hidden,
        eps=eps,
        max_rows=max_rows,
        rank=rank,
        world=world,
        buffer=buffer,
        flags=flags,
        peer_buffers=peer_buffers,
        peer_flags=peer_flags,
        state=state,
        multicast_base=mc if use_mc else 0,
        pure=pure,
        fused=fused,
        fused_quant=fused_quant,
        fused_twoshot=fused_twoshot,
        fused_add2=fused_add2,
    )


def tail(workspace: LamportWorkspace, fused: bool) -> list:
    """The workspace operands every launch ends with. `signal` is dead with device signal
    state on, so it is 0; only the fused signatures carry `multicast_base`."""
    out = [workspace.peer_buffers, workspace.peer_flags, workspace.state]
    if fused:
        out.append(cutlass.Int64(workspace.multicast_base))
    out.append(cutlass.Int64(0))
    out.append(torch.cuda.current_stream().cuda_stream)
    return out


def check_rows(rows: int, workspace: LamportWorkspace) -> None:
    """The kernel takes the row count from its input, so a call above the token budget the
    peer buffers were sized for writes past every peer's buffer."""
    assert rows <= workspace.max_rows, (
        f"{rows} rows exceed the collective's budget of {workspace.max_rows}"
    )
