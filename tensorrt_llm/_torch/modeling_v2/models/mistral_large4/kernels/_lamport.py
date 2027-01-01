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
#: SM103 NVLS two-shot crossover row counts for world in (8, 16) (`rows > cutoff` runs two-shot).
_SM103_NVLS_TWOSHOT_ABOVE = {8: 640, 16: 384}
_SM103_TWOSHOT_MAX_CTAS = 152
#: On SM103 at world >= 8, one-shot fused collectives switch from 8 CTAs/row to 4 CTAs/row
#: x 256 threads/CTA at and above this row count to cut cluster-reduction overhead.
MID_ROWS_MIN = 12
_MID_CTAS_PER_ROW = 4
_MID_THREADS_PER_BLOCK = 256
_TP16_LOW_CTAS_PER_ROW = 8
_TP16_LOW_THREADS_PER_BLOCK = 96


def twoshot_above_for_world(world: int, *, use_mc: bool, is_sm103: bool) -> int:
    """Row count above which fused collectives switch from one-shot to two-shot."""
    if is_sm103 and use_mc:
        if world >= 16:
            return _SM103_NVLS_TWOSHOT_ABOVE[16]
        if world >= 8:
            return _SM103_NVLS_TWOSHOT_ABOVE[8]
    return TWOSHOT_ABOVE


def _twoshot_compile_opts(
    hidden: int, world: int, *, use_mc: bool, is_sm103: bool
) -> dict[str, object]:
    """Two-shot compile options: 152-SM NVLS SHARP on SM103 world in (8, 16) with multicast."""
    if not (is_sm103 and use_mc and world in (8, 16)):
        return {}
    tpb = _ar._TWOSHOT_THREADS_PER_BLOCK
    for candidate in (768, 384, 256):
        if hidden % (candidate * 8) == 0:
            tpb = candidate
            break
    return dict(
        direct=0,
        max_ctas=_SM103_TWOSHOT_MAX_CTAS,
        consumer_ctas=0,
        rows_per_cta=2,
        threads_per_block=tpb,
        clear_mode=2,
        early_release_sum=True,
    )


def ensure_process_group(rank: int, world: int) -> None:
    """Bring up `torch.distributed` for this rank if nothing has yet.

    `symm_mem.rendezvous` needs a process group. The engine's ranks are
    MPI-spawned and TRT-LLM's collectives use their own transport, so there may
    be none. Delegates to `ensure_lamport_torch_distributed`.
    """
    from tensorrt_llm._torch.disaggregation.native.utils import get_local_ip
    from tensorrt_llm._torch.distributed.initialization import ensure_lamport_torch_distributed

    ensure_lamport_torch_distributed(rank, world, resolve_host=get_local_ip)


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
    #: The one-shot fused kernel whose caller already pushed into the Lamport multicast slot.
    fused_skip_publish: object = None
    #: The one-shot fused kernel for MoE AR-push callers that skip local out.store (`elide_self_rank=False`).
    fused_skip_publish_moe: object = None
    #: The one-shot fused+NVFP4-quant kernel whose caller already pushed into Lamport multicast.
    fused_quant_skip_publish: object = None
    #: The two-shot fused+NVFP4-quant kernel, or None when not built.
    fused_twoshot_quant: object = None
    #: Mid-row (`MID_ROWS_MIN <= rows <= TWOSHOT_ABOVE`) 4-CTA/row one-shot kernels on SM103 world>=8.
    fused_mid: object = None
    fused_quant_mid: object = None
    fused_add2_mid: object = None
    fused_skip_publish_mid: object = None
    fused_quant_skip_publish_mid: object = None
    #: Row count above which fused collectives switch from one-shot to two-shot.
    twoshot_above: int = TWOSHOT_ABOVE


def build_workspace(
    hidden: int,
    eps: float,
    max_rows: int,
    rank: int,
    world: int,
    add_second_input: bool = False,
    parallel_poll_peers: bool | None = None,
    skip_publish: bool = False,
    twoshot_quant: bool = False,
    use_pdl: bool | None = None,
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
    peer_buffers = [bh.get_buffer(peer, buffer.shape, buffer.dtype) for peer in range(world)]
    try:
        mc = int(getattr(bh, "multicast_ptr", 0) or 0)
    except Exception:  # noqa: BLE001 -- no multicast on this fabric is an answer
        mc = 0
    # Agreed over the process group that `rendezvous` just used, so it needs no MPI:
    # the minimum of every rank's "has multicast" flag.
    agreed = torch.tensor([1 if mc != 0 else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
    use_mc = bool(agreed.item())
    cap = torch.cuda.get_device_capability(dev)
    is_sm103 = cap == (10, 3)
    twoshot_opts = _twoshot_compile_opts(hidden, world, use_mc=use_mc, is_sm103=is_sm103)
    twoshot_rows_per_cta = int(twoshot_opts.get("rows_per_cta", _TWOSHOT_ROWS_PER_CTA))
    ws_twoshot_above = twoshot_above_for_world(world, use_mc=use_mc, is_sm103=is_sm103)
    needed_flag_blocks = max(1, (max_rows + twoshot_rows_per_cta - 1) // twoshot_rows_per_cta)
    if needed_flag_blocks > flag_blocks:
        flags = symm_mem.empty(
            (_PING_PONG, _TWOSHOT_FLAG_REGIONS, needed_flag_blocks),
            dtype=torch.int32,
            device=dev,
        ).zero_()
    fh = symm_mem.rendezvous(flags, group=name)
    peer_flags = [fh.get_buffer(peer, flags.shape, flags.dtype) for peer in range(world)]
    state = torch.zeros(_SIGNAL_STATE, dtype=torch.int32, device=dev)

    use_pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
    common = dict(use_ready_flags=False, use_pdl=use_pdl)
    # Parallel-wave peer polling + L2::evict_first sentinel clearing is enabled for
    # world >= 8 on SM103 (world == 4 stays on standard polling, which is faster at
    # low rows on GB300); SM107 defers to the kernel's world_size >= 8 default.
    if parallel_poll_peers is not None:
        parallel_poll_kw = {"parallel_poll_peers": bool(parallel_poll_peers)}
    elif is_sm103:
        parallel_poll_kw = {"parallel_poll_peers": world >= 8}
    elif cap == (10, 7):
        parallel_poll_kw = {}
    else:
        parallel_poll_kw = {"parallel_poll_peers": False}
    sm103_parallel = is_sm103 and parallel_poll_kw.get("parallel_poll_peers", False)
    low_fused_geom: dict[str, int] = {}
    low_quant_geom: dict[str, int] = {}
    if sm103_parallel and world == 16 and hidden % (_TP16_LOW_CTAS_PER_ROW * 16) == 0:
        low_fused_geom = {
            "ctas_per_row": _TP16_LOW_CTAS_PER_ROW,
            "fused_threads_per_block": _TP16_LOW_THREADS_PER_BLOCK,
        }
        low_quant_geom = {
            "ctas_per_row": _TP16_LOW_CTAS_PER_ROW,
            "threads_per_block": _TP16_LOW_THREADS_PER_BLOCK,
        }
    build_mid = sm103_parallel and world >= 8 and hidden % (_MID_CTAS_PER_ROW * 16) == 0
    mid_fused_geom = {
        "ctas_per_row": _MID_CTAS_PER_ROW,
        "fused_threads_per_block": _MID_THREADS_PER_BLOCK,
    }
    mid_quant_geom = {
        "ctas_per_row": _MID_CTAS_PER_ROW,
        "threads_per_block": _MID_THREADS_PER_BLOCK,
    }
    # Both wo (`ml4_mx_gemv` with `ar_push > 0`) and MoE (`ml4_moe_engine` with `arp`) skip
    # writing local `partial` (`y.store` / `out.store`) and publish solely through the Lamport
    # multicast slot, so every `skip_publish` collective must poll this rank's multicast-written
    # self slot (`elide_self_rank=False`) rather than reading uninitialized `partial`.
    wo_skip_publish_opts = {
        **_FUSED_OPTIONS,
        "elide_self_rank": False,
    }
    moe_skip_publish_opts = {
        **_FUSED_OPTIONS,
        "elide_self_rank": False,
    }
    pure = _ar.compile_pure_for_rank(
        rank,
        world,
        dev.index,
        hidden,
        pure_elide_self_rank=True,
        pdl_release_policy=_PDL_POLICY,
        **common,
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
        **low_fused_geom,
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
        **low_quant_geom,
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
            **low_fused_geom,
            **parallel_poll_kw,
            **_FUSED_OPTIONS,
            **common,
        )
    fused_skip_publish = None
    fused_skip_publish_moe = None
    fused_quant_skip_publish = None
    if skip_publish and use_mc:
        fused_skip_publish = _ar.compile_fused_for_rank(
            rank,
            world,
            dev.index,
            hidden,
            eps=eps,
            pdl_release_policy=_FUSED_PDL_POLICY,
            prefetch_fused_inputs=True,
            multicast_publish=True,
            skip_publish=True,
            **low_fused_geom,
            **parallel_poll_kw,
            **wo_skip_publish_opts,
            **common,
        )
        if wo_skip_publish_opts["elide_self_rank"]:
            fused_skip_publish_moe = _ar.compile_fused_for_rank(
                rank,
                world,
                dev.index,
                hidden,
                eps=eps,
                pdl_release_policy=_FUSED_PDL_POLICY,
                prefetch_fused_inputs=True,
                multicast_publish=True,
                skip_publish=True,
                **low_fused_geom,
                **parallel_poll_kw,
                **moe_skip_publish_opts,
                **common,
            )
        else:
            fused_skip_publish_moe = fused_skip_publish
        fused_quant_skip_publish = _ar.compile_fused_out_quant_for_rank(
            rank,
            world,
            dev.index,
            hidden,
            eps=eps,
            pdl_release_policy=_FUSED_QUANT_PDL_POLICY,
            prefetch_fused_inputs=True,
            multicast_publish=True,
            skip_publish=True,
            **low_quant_geom,
            **parallel_poll_kw,
            **wo_skip_publish_opts,
            **common,
        )
    fused_mid = None
    fused_quant_mid = None
    fused_add2_mid = None
    fused_skip_publish_mid = None
    fused_quant_skip_publish_mid = None
    if build_mid:
        fused_mid = _ar.compile_fused_for_rank(
            rank,
            world,
            dev.index,
            hidden,
            eps=eps,
            pdl_release_policy=_FUSED_PDL_POLICY,
            prefetch_fused_inputs=True,
            multicast_publish=use_mc,
            **mid_fused_geom,
            **parallel_poll_kw,
            **_FUSED_OPTIONS,
            **common,
        )
        fused_quant_mid = _ar.compile_fused_out_quant_for_rank(
            rank,
            world,
            dev.index,
            hidden,
            eps=eps,
            pdl_release_policy=_FUSED_QUANT_PDL_POLICY,
            prefetch_fused_inputs=True,
            multicast_publish=use_mc,
            **mid_quant_geom,
            **parallel_poll_kw,
            **_FUSED_OPTIONS,
            **common,
        )
        if add_second_input:
            fused_add2_mid = _ar.compile_fused_for_rank(
                rank,
                world,
                dev.index,
                hidden,
                eps=eps,
                pdl_release_policy=_FUSED_PDL_POLICY,
                prefetch_fused_inputs=True,
                multicast_publish=use_mc,
                add_second_input=True,
                **mid_fused_geom,
                **parallel_poll_kw,
                **_FUSED_OPTIONS,
                **common,
            )
        if skip_publish and use_mc:
            fused_skip_publish_mid = _ar.compile_fused_for_rank(
                rank,
                world,
                dev.index,
                hidden,
                eps=eps,
                pdl_release_policy=_FUSED_PDL_POLICY,
                prefetch_fused_inputs=True,
                multicast_publish=True,
                skip_publish=True,
                **mid_fused_geom,
                **parallel_poll_kw,
                **wo_skip_publish_opts,
                **common,
            )
            fused_quant_skip_publish_mid = _ar.compile_fused_out_quant_for_rank(
                rank,
                world,
                dev.index,
                hidden,
                eps=eps,
                pdl_release_policy=_FUSED_QUANT_PDL_POLICY,
                prefetch_fused_inputs=True,
                multicast_publish=True,
                skip_publish=True,
                **mid_quant_geom,
                **parallel_poll_kw,
                **wo_skip_publish_opts,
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
        **twoshot_opts,
    )
    fused_twoshot_quant = None
    if twoshot_quant:
        fused_twoshot_quant = _ar.compile_fused_twoshot_out_quant_for_rank(
            rank,
            world,
            dev.index,
            hidden,
            eps=eps,
            use_pdl=use_pdl,
            pdl_release_policy=_PDL_POLICY,
            **twoshot_opts,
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
        fused_skip_publish=fused_skip_publish,
        fused_skip_publish_moe=fused_skip_publish_moe,
        fused_quant_skip_publish=fused_quant_skip_publish,
        fused_twoshot_quant=fused_twoshot_quant,
        fused_mid=fused_mid,
        fused_quant_mid=fused_quant_mid,
        fused_add2_mid=fused_add2_mid,
        fused_skip_publish_mid=fused_skip_publish_mid,
        fused_quant_skip_publish_mid=fused_quant_skip_publish_mid,
        twoshot_above=ws_twoshot_above,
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
