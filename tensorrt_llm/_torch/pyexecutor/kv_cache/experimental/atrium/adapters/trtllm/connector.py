# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""atrium's TensorRT-LLM connector: the implementation of TensorRT-LLM's KV pool hooks
(``tensorrt_llm/_torch/pyexecutor/kv_hooks.py``; preset ``atrium``, ``TRTLLM_KV_HOOKS=atrium`` or ``TRTLLM_ATRIUM=1``).

Hooks, each with its TensorRT-LLM caller (thread) -- what atrium does:

- ``make_hooks``: ``PyExecutor.__init__`` (executor) -- builds the rank (backend, arena, NIC, channel), starts its
  pool thread
- ``on_enqueue``: ``PyExecutor.enqueue_request(s)``, rank 0 (ingress) -- with a staging budget: land now (staging.py)
- ``on_rank_states``: ``PyExecutor._fetch_new_requests`` (executor) -- gen: hand-offs waiting for pages (liveness
  claims), the local reclaim round (free floor, cap); metrics
- ``on_new_requests``: ``PyExecutor._fetch_and_activate_new_requests`` (executor) -- ctx: copies the prompt tokens,
  starts lookups
- ``filter_schedulable``: ``KVCacheV2Scheduler`` (executor) -- ctx: leaves out first chunks whose prefix has not
  landed
- ``before_commit`` / ``after_prefill``: ``KVCacheManagerV2.update_context_resources`` (executor) -- ctx: snapshot
  copies before each commit; FA slots after the last
- ``take_over``: ``KVCacheManagerV2.free_resources`` (executor) -- both: a finished request's cache becomes a hold
  instead of closing
- ``on_kv_received``: ``PyExecutor._prepare_disagg_gen_transmission_complete`` (executor) -- gen: the prompt KV
  arrived: claim it
- ``shutdown``: ``PyExecutor.shutdown``, through ``kv_hooks.shutdown`` (executor) -- stops the rank, closes its
  channel and backend
- ``reclaimable_pages`` (optional): ``PyExecutor._gen_fit_room`` (executor) -- gen: FA pages held at rest count as
  room (they come back on a claim)
- ``on_kv_deficit`` (optional): ``KVCacheV2Scheduler``, the generation-init headroom gate, a failed allocation
  (executor) -- gen: a claim on the directory and the local reclaim of offered pages; ctx: lent offered units dropped
- ``held_prompt_tokens`` (optional): ``KVCacheV2Scheduler._ctx_page_need``, ``adp_router._remaining_ctx_work``
  (executor) -- ctx: the landed prefix (not claimed again, counted as cached)
- ``on_ctx_pass`` (optional): ``KVCacheV2Scheduler``, after each pass (executor) -- metrics: why context requests
  were held
- ``ctx_parked`` (optional): ``adp_router``, late binding and remaining work (executor) -- ctx: an unstarted request
  still waiting on its lookup or landing
- (page holder): the scheduler's deadlock check (executor) -- held pages come back by themselves; the rest
  (``ctx_stage`` / ``ctx_unstage``, ``on_prefix_released``, ``lockstep_payload`` / ``apply_lockstep``): hooks of
  opt-in features
"""

import collections
import os
import sys
import threading
import time
from typing import Optional

import numpy as np

from ...metrics import engine as MXE, schema as MS
from ...platform import cgroup
from .genlanding import request_ref
from .staging import stage_requests, unstage_requests

__all__ = ["AtriumHooks", "make_hooks"]

_active = None


def _log():
    from tensorrt_llm.logger import logger

    return logger


def _dummy(req) -> bool:
    return any(getattr(req, n, False) is True for n in ("is_attention_dp_dummy", "is_dummy_request",
                                                         "is_cuda_graph_dummy", "is_dummy"))


def make_hooks(executor) -> Optional["AtriumHooks"]:
    """The KV pool hooks factory (TensorRT-LLM ``kv_hooks.load``): atrium on this rank, or None for an executor it does
    not join. Raises if it is asked for and cannot run: a deployment with some ranks in and some out of the pool would
    serve wrong placements."""
    rank = _setup(executor)
    return None if rank is None else AtriumHooks(rank, executor)


def _nvml_index(device: int) -> Optional[int]:
    """NVML's index of CUDA device ``device`` of this process (found by its PCI bus id), or None without NVML."""
    try:
        from .fabric import CuDriver

        bus = CuDriver().pci_bus_id(device)
        import pynvml

        pynvml.nvmlInit()
        return int(pynvml.nvmlDeviceGetIndex(pynvml.nvmlDeviceGetHandleByPciBusId(bus)))
    except Exception:  # noqa: BLE001 - no NVML, no driver: the next source
        return None


def physical_gpu(device: int) -> int:
    """This process's GPU as the node numbers it, the same in every process whatever its CUDA_VISIBLE_DEVICES: the
    rank's name, its location at the service and its NIC rail follow it. A single-GPU server's process sees its GPU
    as CUDA device 0 (a DWDP context node: CUDA_VISIBLE_DEVICES = that GPU), a DEP rank sees all of them (the CUDA
    ordinal is the GPU). Sources in order: TRTLLM_ATRIUM_GPU_INDEX (a launcher that knows it); the ordinal when
    CUDA_VISIBLE_DEVICES is unset; its entry for the ordinal when that is an index; NVML's index of the device's PCI
    bus id (an entry that is a UUID); the ordinal."""
    explicit = os.environ.get("TRTLLM_ATRIUM_GPU_INDEX", "").strip()
    if explicit:
        return int(explicit)
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return int(device)
    visible = [x.strip() for x in raw.split(",") if x.strip()]
    if 0 <= int(device) < len(visible) and visible[int(device)].isdigit():
        return int(visible[int(device)])
    idx = _nvml_index(device)
    return int(device) if idx is None else idx


def rank_name(role: str, host: str, gpu: int, rank_id: int) -> str:
    """The rank's name at the service: role, host, physical GPU and the engine's rank (unique on a node)."""
    return f"{role}-{host}-gpu{gpu}-r{rank_id}"


def _own_step_clock(role: str, executor) -> bool:
    """Whether the rank closes its per-step metrics itself, once per scheduler pass: a ctx rank whose engine runs no
    attention-DP rank-state exchange (``on_rank_states``, where a DEP rank closes them), e.g. a single-GPU server."""
    return role == "ctx" and not getattr(executor, "enable_attention_dp", False)


def _setup(executor) -> Optional[object]:
    global _active
    timer = getattr(getattr(executor, "model_engine", None), "_warmup_timer", None)
    if getattr(timer, "purpose", "") == "memory_profiling":
        # the KV-cache estimation pass builds a throw-away executor first (py_executor_creator): atrium joins with the
        # final one only, or the directory would be built with this pass's pools and arena
        _log().info("[atrium] not started for the KV-cache estimation executor")
        return None
    if _active is not None:
        _log().warning("[atrium] a second executor in this process: the previous atrium rank is shut down first")
        shutdown()
    import torch

    from ...platform.topology import hello_facts, host_name
    from ...service.client import ZmqChannel, env_token, resolve_service

    from .rank import AtriumRank, RankConfig

    role = os.environ.get("TRTLLM_ATRIUM_ROLE", "").strip()
    if role not in ("ctx", "gen"):
        raise ValueError(f"atrium needs TRTLLM_ATRIUM_ROLE=ctx|gen, got {role!r}")
    kvcm = getattr(executor, "kv_cache_manager", None)
    if kvcm is None or not hasattr(kvcm, "kv_cache_map") or not hasattr(kvcm, "impl"):
        raise ValueError("atrium needs the KV cache manager v2 (use_kv_cache_manager_v2: true)")
    if role == "ctx" and not getattr(kvcm, "enable_block_reuse", False):
        raise ValueError("TRTLLM_ATRIUM_ROLE=ctx needs enable_block_reuse: true (landings go through the reuse tree)")
    piece = os.environ.get("TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB", "")
    if role == "ctx" and piece != "512":
        _log().warning(f"[atrium] TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB={piece!r}: peer pool mappings need 512")
    device = torch.cuda.current_device()
    gpu = physical_gpu(device)
    host = host_name()
    rank_id = int(getattr(getattr(executor, "dist", None), "rank", 0) or 0)
    name = rank_name(role, host, gpu, rank_id)
    instance = _tp_instance(executor, role, host)
    if instance is False:
        return None
    caps = _capabilities(executor, role, name)
    rewind = int(os.environ.get("TRTLLM_ATRIUM_REWIND_TOKENS", "1024"))
    be, gib, sizing = _create_backend(executor, kvcm, host, device, rewind, role=role, gpu=gpu, caps=caps)
    be.gpu = gpu  # (the NIC rail follows the physical GPU)
    if instance:
        be.members = int(instance["members"])
    _log().info(f"[atrium] {name}: host arena sizing {sizing}")
    if os.environ.get("TRTLLM_ATRIUM_NIC", "1") != "0":
        # RDMA over the NICs: peers read / write this process's arena; a ctx reads gen nodes' hosts into its pools
        try:
            be.nic_open(name, gpu_pools=True)  # gen too: a ctx reads gen HBM over the NIC (gen VRAM pool)
            nic2 = getattr(be, "nic2", None)
            _log().info(f"[atrium] {name}: NIC agent on {be.nic.env['UCX_NET_DEVICES']} in {be.nic_open_s:.2f} s, "
                        f"registered {be.nic.registered_bytes()}, second rail "
                        f"{nic2.env['UCX_NET_DEVICES'] if nic2 is not None else None}, transfers posted by "
                        f"{getattr(be, 'nic_native_why', 'off')}")
        except Exception as exc:  # noqa: BLE001 - without it: no host -> host moves, gen hosts not read
            _log().warning(f"[atrium] {name}: no NIC agent ({exc!r}): gen nodes' hosts are not read, full hosts drop")
            be.nic = None
    keep_logs = _keep_log_handlers(name, nic=be.nic is not None)
    # (a deployment token that is not the address file's raises here: another deployment's directory)
    addr, token = resolve_service(os.environ.get("TRTLLM_ATRIUM_SERVICE", ""), token=env_token())
    ch = ZmqChannel(addr, name)
    cfg = RankConfig(role, name, host, device, rank_id, gpu=gpu,
                     checksum=int(os.environ.get("TRTLLM_ATRIUM_CHECKSUM", "0")),
                     log_s=float(os.environ.get("TRTLLM_ATRIUM_LOG_S", "30")), log=_log(),
                     trace=os.environ.get("TRTLLM_ATRIUM_TRACE", "0") == "1",
                     gen_host_path=os.environ.get("TRTLLM_ATRIUM_GEN_HOST_PATH", "nic"),
                     abandon_s=float(os.environ.get("TRTLLM_ATRIUM_ABANDON_S", "600")), instance=instance or None,
                     token=token, caps=caps, platform=hello_facts(gpu, host, device=device), report_settings=True)
    rank = AtriumRank(be, ch, cfg)
    rank.ps_attach(executor=executor)  # (prefix streaming: the engine's seams and the rank's place, prefixstream.py)
    rank.keep_log_handlers = keep_logs
    if role == "ctx":
        _engine_chunk(rank, executor, name)
    if role == "gen":
        rank.reclaim.engine_reserve_pages = _gen_reserve_pages(executor, be.tokens_per_block)
    if sizing.get("node_first"):  # one process per node: the node's processes by anonymous memory, every 60 s
        infra = sizing.get("node", "worker") != "worker"
        rank.node_report = lambda: _node_procs(infra)
        rank.node_report_s = float(os.environ.get("TRTLLM_ATRIUM_NODE_REPORT_S", "60"))
    rank.admit_timeout_s = float(os.environ.get("TRTLLM_ATRIUM_ADMIT_TIMEOUT_S", "10"))
    try:  # the engine's page budget subtracts what the pool holds of a request's prompt (no double count to allow for)
        from tensorrt_llm._torch.pyexecutor import kv_hooks as _kvh

        rank.engine_held_hook = "held_prompt_tokens" in getattr(_kvh, "OPTIONAL_METHODS", ())
        # the engine's page budget counts reclaimable_pages as available and asks for them before it lacks them
        rank.engine_ctx_reclaimable = "ctx_page_budget_reclaimable" in getattr(_kvh, "CAPABILITIES", ())
    except Exception:  # noqa: BLE001
        rank.engine_held_hook = rank.engine_ctx_reclaimable = False
    sw = _apply_switch_interval()
    _log().info(f"[atrium] {name}: role {role}, service {addr}, host arena {gib:.1f} GiB on NUMA {be.numa} "
                f"({be.arena_slots}), window blocks {be.window_blocks}, copy pacer {getattr(be, 'pacer_desc', '-')}, "
                f"GIL switch interval {sw}, layout {be.describe()}")
    rank.start()
    if _late_unboost_due(sizing, be):
        _start_late_unboost(name, be.numa)
    if token is not None:
        # the directory's answer to the hello: a refusal (another deployment's directory) fails this worker now
        why = rank.wait_hello(float(os.environ.get("TRTLLM_ATRIUM_HELLO_WAIT_S", "60")))
        if why is not None:
            rank.stop()
            raise RuntimeError(f"atrium: the directory at {addr} refused this worker: {why}")
    _active = rank
    sched = getattr(executor, "scheduler", None)
    if sched is not None and hasattr(sched, "set_page_holder"):
        prev = getattr(sched, "_page_holder", None)
        sched.set_page_holder((lambda: rank.holds_pages() or prev()) if prev else rank.holds_pages)
    return rank


def _apply_switch_interval() -> str:
    """TRTLLM_ATRIUM_SWITCH_INTERVAL_US: CPython's GIL switch interval for this worker process (0 = leave CPython's
    5 ms). The executor thread lets the GIL go in every short engine call (the KV cache manager's rewind / grow, CUDA
    waits); the pool thread, which wakes every 2 ms while moves or releases are pending, then keeps it until the
    switch interval forces it back. Measured: 13,981 and 29,845 such executor waits of 5-10 ms in an hour in two
    configurations (rewind / grow calls with wall 5-10 ms and CPU < 1 ms; none without atrium, which runs no pool
    thread), on the critical path before the attention-DP allgather, so the whole gen fleet's step grew. A shorter
    interval bounds each wait. Returns the interval in effect, for the start-up line."""
    us = float(os.environ.get("TRTLLM_ATRIUM_SWITCH_INTERVAL_US", "0") or 0)
    if us > 0:
        sys.setswitchinterval(us / 1e6)
    return f"{sys.getswitchinterval() * 1e6:.0f} us" + ("" if us > 0 else " (CPython default)")


def _gen_reserve_pages(executor, tpb: int) -> int:
    """Pages a generation rank leaves free beyond its low watermark (the local reclaim's cap), by the engine: two
    attention-DP pad dummies (one per iteration in flight), and with TRTLLM_ATRIUM_GEN_INIT_TOKENS=<n> one
    generation-init of n prompt tokens with the scheduler's growth reserve and the draft tokens. The worst
    generation-init a deployment plans for is the directory's gen_rest_reserve (the rank takes the larger of the two):
    sized at max_seq_len (1M tokens, 32 GiB) it cost a 2-node gen DEP4 with small host arenas 25 % of its throughput
    under a burst of arrivals, at 300k tokens 1.8 %."""
    draft = int(getattr(executor, "max_total_draft_tokens", 0) or 0)
    pages = 2 * -(-(1 + draft) // tpb)
    worst = int(os.environ.get("TRTLLM_ATRIUM_GEN_INIT_TOKENS", "0") or 0)
    if worst > 0:
        growth = int(os.environ.get("TRTLLM_SCHED_GEN_GROWTH_RESERVE_TOKENS", "0") or 0)
        pages += -(-(worst + growth + draft) // tpb)
    return pages


def _keep_log_handlers(name: str, nic: bool) -> bool:
    """Unless ``TRTLLM_ATRIUM_KEEP_LOG_HANDLERS=0``: NIXL's logging is configured now, without closing this process's
    handlers (it configures itself once per process, so a later import of NIXL, atrium's or TensorRT-LLM's, cannot
    close them either), and a TensorRT-LLM log handler closed before this is replaced. The rank checks again every log
    period. Either way the handlers' state is logged (a closed asynchronous handler writes on the executor thread)."""
    from ...mover.nic import keep_log_handlers_on, log_handlers_state, nixl_module, reopen_closed_log_handlers

    on = keep_log_handlers_on()
    if on:
        if not nic:  # (the NIC agent imported NIXL already)
            try:
                nixl_module()
            except ImportError:
                pass
        n = reopen_closed_log_handlers()
        if n:
            _log().warning(f"[atrium] {name}: {n} closed TRT-LLM log handler(s) replaced")
    _log().info(f"[atrium] {name}: TRT-LLM log handlers: {log_handlers_state()} "
                f"(TRTLLM_ATRIUM_KEEP_LOG_HANDLERS={int(on)})")
    return on


def _capabilities(executor, role: str, name: str, env=None):
    """This server's capabilities (caps.py), logged with the opt-in switches that engage on it and those that stay
    idle."""
    from . import caps as C

    try:
        from tensorrt_llm._torch.pyexecutor import kv_hooks as _kvh
    except Exception:  # noqa: BLE001 - an engine without the hooks module declares nothing
        _kvh = None
    got = C.read(executor, role, _kvh)
    _log().info(f"[atrium] {name}: capabilities: {C.summary(got, os.environ if env is None else env)}")
    return got


#: the ctx claim reserve in chunks: one chunk and the attention-DP dummy's (atrium's factor; the chunk is the engine's)
CLAIM_RESERVE_CHUNKS = 2


def _engine_chunk(rank, executor, name: str, env=None) -> dict:
    """A context rank's chunk and claim reserve from the engine: the chunk is the executor's
    ``max_num_tokens`` and the claim reserve ``CLAIM_RESERVE_CHUNKS`` chunks. A variable set in the environment still
    wins (the rank read it), and a difference from the engine's value is logged as a warning. Without the engine's
    value the rank keeps what it read (the environment or its defaults). Returns {attribute: (value, source)}."""
    env = os.environ if env is None else env
    try:
        mnt = int(getattr(executor, "max_num_tokens", 0) or 0)
    except (TypeError, ValueError):
        mnt = 0
    out = {}
    rows = (("TRTLLM_ATRIUM_CHUNK_TOKENS", "chunk_tokens", 1),
            ("TRTLLM_ATRIUM_CTX_CLAIM_RESERVE_TOKENS", "ctx_claim_reserve_tokens", CLAIM_RESERVE_CHUNKS))
    for var, attr, chunks in rows:
        have = int(getattr(rank, attr))
        if (env.get(var) or "").strip():
            out[attr] = (have, "environment")
            if mnt > 0 and have != chunks * mnt:
                _log().warning(f"[atrium] {name}: {var}={have} differs from the engine's {chunks * mnt} "
                               f"({chunks} x max_num_tokens {mnt}); the environment's is used")
        elif mnt > 0:
            setattr(rank, attr, chunks * mnt)
            out[attr] = (chunks * mnt, "engine")
        else:
            out[attr] = (have, "default: the engine reports no max_num_tokens")
    _log().info(f"[atrium] {name}: ctx chunk {out['chunk_tokens'][0]} tokens ({out['chunk_tokens'][1]}), claim reserve "
                f"{out['ctx_claim_reserve_tokens'][0]} tokens ({out['ctx_claim_reserve_tokens'][1]})")
    return out


def _tp_instance(executor, role: str, host: str):
    """This rank's attention-TP instance ({"name", "member", "members"}; the same name on every member: the role, rank
    0's host and global rank), None under attention DP or without TP, or False when atrium stays off on this server:
    the engine's kv_hooks have no lockstep channel, or a context server without TRTLLM_ATRIUM_TP_CTX=1."""
    dist = getattr(executor, "dist", None)
    tp = int(getattr(dist, "tp_size", 1) or 1)
    if tp <= 1 or getattr(executor, "enable_attention_dp", False):
        return None
    try:
        from tensorrt_llm._torch.pyexecutor import kv_hooks as _kvh
        lockstep = {"lockstep_payload", "apply_lockstep"} <= set(getattr(_kvh, "OPTIONAL_METHODS", ()))
    except Exception:  # noqa: BLE001
        lockstep = False
    tp_ctx = role != "ctx" or os.environ.get("TRTLLM_ATRIUM_TP_CTX", "0") == "1"
    if not lockstep or getattr(dist, "has_pp", False) or not tp_ctx:
        _log().error(f"[atrium] attention TP {tp} " + ("without the kv_hooks lockstep channel, or with pipeline stages"
                     if tp_ctx else "context server without TRTLLM_ATRIUM_TP_CTX=1") + ": atrium stays off on it")
        return False
    infos = [tuple(x) for x in dist.tp_allgather((host, int(dist.rank)))]
    lead_host, lead_rank = infos[0]
    return {"name": f"{role}-{lead_host}-r{lead_rank}-tp{tp}", "member": int(dist.tp_rank), "members": tp}


def _numa_of_gpu(device: int, gpu: int) -> int:
    """The host NUMA node of this process's CUDA device ``device`` (physical GPU ``gpu``)."""
    from .fabric import CuDriver

    return CuDriver().host_numa_of(device)


def _create_backend(executor, kvcm, host: str, device: int, rewind: int, role: str = "", gpu: Optional[int] = None,
                    caps=None):
    """The backend with this process's host arena, and how the arena was sized. Per NUMA node: its first process
    turns the node's page cache into free memory (all of it, down to the high watermark); then the node's processes
    create their arenas one after another (a TP barrier per turn), each from what is free at its turn once the
    kernel's watermark boost is gone: its share, the last one all of it, less TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB
    (default 24, one value or one per NUMA node; at least the unboosted high watermark + 2 GiB and min watermark +
    16 GiB) for the processes and the kernel. Two earlier schemes reached only 640-719 GiB per node: all processes
    sized from one measurement and created at once (10 % retries; each process reclaimed a share, but they arrived at
    different times so nothing pushed the cache out), and the first turn sized under a boosted watermark (33 GiB left
    per NUMA node). With TRTLLM_ATRIUM_HOST_UNBOOST=1 a NUMA node kswapd gave up on is made reclaimable before its
    page cache is pushed out (``hostmem.revive``), and the last process of each NUMA node clears the watermark boost the
    arenas left before anyone serves: right after its own arena (``_unboost``), or, with
    TRTLLM_ATRIUM_HOST_UNBOOST_AT_END=1, once every arena of the group exists (``_unboost_at_end``). The turns go over
    the server's TP group; single-GPU servers that share a node (no TP group) take them over a node group instead
    (nodegroup.py, TRTLLM_ATRIUM_NODE_PROCS)."""
    from ...platform import unboost
    from ...platform.hostmem import (arena_gib, drop_page_cache, host_reserve, node_infra, numa_free_bytes,
                                         numa_meminfo, numa_watermarks, revive, wait_boost)

    from . import nodegroup
    from .backend import KvcmBackend

    # split arenas (attention-TP members keep them: their host gang; others too with HOST_UNIFIED off): the window
    # pages' share of the arena
    win_frac = float(os.environ.get("TRTLLM_ATRIUM_HOST_WIN_FRAC", "0.25"))
    # unified: one host pool FA blocks and window snapshots share (no static split; win_frac unused); default off, and
    # only where each rank holds whole KV heads (caps.py)
    unified = os.environ.get("TRTLLM_ATRIUM_HOST_UNIFIED", "0") == "1" and (caps is None or caps.unified_host)
    explicit = os.environ.get("TRTLLM_ATRIUM_HOST_GIB", "").strip()
    gpu = int(device) if gpu is None else int(gpu)
    numa = _numa_of_gpu(device, gpu)
    out = {"numa": numa, "mem_start": _mem_gib(numa_meminfo(numa)), "trimmed_gib": _malloc_trim()}
    dist = getattr(executor, "dist", None)
    group = nodegroup.group_for(dist, gpu, role)
    multi = group.kind != "solo"
    out["group"] = group.kind
    mine = (host, numa, group.member)
    infos = [tuple(x) for x in group.allgather(mine)]
    same = sorted(x[2] for x in infos if x[0] == host and x[1] == numa)
    turns = max(collections.Counter((x[0], x[1]) for x in infos).values())
    me = same.index(mine[2])
    out.update(on_numa=len(same), turn=me, node_first=mine[2] == min(x[2] for x in infos if x[0] == host))
    infra = node_infra(host, role, infos)
    out["node"] = infra or "worker"
    paths = [p for p in os.environ.get("TRTLLM_ATRIUM_DROP_CACHE_PATHS", "").split(":") if p]
    if paths:  # the drafter too (its mount was seen holding 9.1 GiB of one NUMA node's cache after the model's drop)
        paths += [p for p in os.environ.get("TRTLLM_ATRIUM_CACHE_SCAN_PATHS", "/dflash2").split(":")
                  if p and p not in paths and os.path.exists(p)]
    if paths and me == 0:
        out["dropped_gib"] = round(drop_page_cache(paths) / (1 << 30), 1)
    reclaim_on = not explicit and os.environ.get("TRTLLM_ATRIUM_RECLAIM", "1") != "0"
    ub = unboost.enabled() and not explicit
    # (TRTLLM_ATRIUM_HOST_UNBOOST_AT_END=1: the clear waits until every arena of the group exists; the growth's clears,
    # if it grows, stay in the turn)
    end = ub and unboost.at_end()
    ub_paths = ([p for p in os.environ.get("TRTLLM_ATRIUM_HOST_UNBOOST_CACHE_PATHS", "").split(":") if p] or paths
                if ub else [])
    # a node's NUMA nodes reclaim one after another, never at once: a reclaim holds its node's free memory at the
    # watermark for a while, and with every NUMA node there at once nothing is left for the other processes' own
    # allocations (when the gen head's two first processes touched ~400 GB each at the same time while the frontend
    # started, the kernel killed them)
    my_numas = sorted({x[1] for x in infos if x[0] == host})
    steps = max(len({x[1] for x in infos if x[0] == h}) for h in {x[0] for x in infos})

    def reclaim_in_turn(mine_now: bool, revive_first: bool = False) -> None:
        for step in range(steps):
            if mine_now and step < len(my_numas) and my_numas[step] == numa:
                revived = revive(numa, ub_paths) if revive_first else None
                out["reclaim"] = _reclaim_numa_all(numa)
                if revived is not None:
                    out["reclaim"]["revived"] = revived
            if multi:
                group.allgather(0)

    # every NUMA node's reclaim is over (its touched memory given back) before any process measures
    reclaim_in_turn(me == 0 and reclaim_on, revive_first=ub)
    be, gib = None, 0.0
    for t in range(turns):
        # the last arena of each NUMA node takes what is left: reclaim again first (cache and slab that came back or
        # that kswapd frees only below its watermarks: measured 7-14 GiB more free per NUMA node right after the last
        # arena than when it was sized)
        reclaim_in_turn(t == me and me > 0 and me == len(same) - 1 and reclaim_on)
        if t == me:
            out["boost_left_gib"] = round(wait_boost(numa) / (1 << 30), 1)
            free = numa_free_bytes(numa)
            reserve = 0
            if explicit:
                gib = arena_gib()
            else:
                reserve, asked = host_reserve(numa, worker=not infra)
                gib = cgroup.cap_arena(arena_gib(free, len(same) - me, reserve_gib=reserve / (1 << 30)), out)
                out["reserve_gib"] = round(reserve / (1 << 30), 1)
                out["reserve_asked"] = asked
            out.update(numa_free_gib=round(free / (1 << 30), 1), planned_gib=round(gib, 1),
                       mem_sized=_mem_gib(numa_meminfo(numa)))
            be = KvcmBackend(kvcm, device, rewind, int(gib * (1 << 30)), numa=numa, win_frac=win_frac,
                             reserve=int(reserve), unified=unified, caps=caps)
            if ub and me == len(same) - 1 and be.arena is not None and (not end or unboost.grows()):
                out["unboost"] = _unboost(be, numa, int(reserve), not infra, ub_paths)
        if multi:
            group.allgather(0)  # the next process of each NUMA node measures after this one's arena exists
    if end:
        _unboost_at_end(out, numa, me == len(same) - 1 and be is not None and be.arena is not None, my_numas, steps,
                        group if multi else None, ub_paths)
    group.close()
    out["created_gib"] = round(be.arena.size / (1 << 30), 1) if be.arena is not None else 0.0
    out["shrunk"] = be.arena_shrunk
    out["mem_after"] = _mem_gib(numa_meminfo(numa))
    out["reserve_summary"] = _reserve_summary(out, numa_watermarks(numa))
    out["top_anon"] = _top_anon()
    return be, gib, out


def _late_unboost_due(sizing: dict, be) -> bool:
    """TRTLLM_ATRIUM_HOST_UNBOOST=1 and _LATE=1, an automatic arena, and this process the last of its NUMA node's
    turns (the one that clears it at the start-up)."""
    from ...platform import unboost as U

    return (U.enabled() and U.late() and not os.environ.get("TRTLLM_ATRIUM_HOST_GIB", "").strip()
            and getattr(be, "arena", None) is not None and "turn" in sizing
            and sizing.get("turn") == int(sizing.get("on_numa", 0)) - 1)


def _start_late_unboost(name: str, numa: int) -> threading.Thread:
    """The clear after the start-up (unboost.late_clear) on a thread of its own, so that a press never holds the pool
    thread; what it finds and does is logged. The page cache it reads comes from the same files as the start-up's."""
    from ...platform import unboost as U
    from ...platform.hostmem import drop_page_cache

    paths = ([p for p in os.environ.get("TRTLLM_ATRIUM_HOST_UNBOOST_CACHE_PATHS", "").split(":") if p]
             or [p for p in os.environ.get("TRTLLM_ATRIUM_DROP_CACHE_PATHS", "").split(":") if p])

    def run():
        try:
            U.late_clear(numa, paths, [n for n in U.memory_nodes() if n != numa], times=U.late_times(),
                         room=U.late_room(), lock=lambda: U.host_lock(U.host_lock_path()),
                         after=lambda: drop_page_cache(paths),
                         log=lambda r: _log().info(f"[atrium] {name}: watermark boost, after the start-up: {r}"))
        except Exception as exc:  # noqa: BLE001 - a failed check must not take the worker down
            _log().warning(f"[atrium] {name}: watermark boost, after the start-up: failed: {exc!r}")

    t = threading.Thread(target=run, name=f"atrium-unboost-late-{numa}", daemon=True)
    t.start()
    return t


def _unboost_at_end(out: dict, numa: int, mine: bool, my_numas: list, steps: int, group, paths: list) -> None:
    """TRTLLM_ATRIUM_HOST_UNBOOST_AT_END=1, every arena of the group made: the last process of each NUMA node clears
    its node (unboost.clear), one NUMA node of a host after another (a barrier per step, as the page-cache reclaim).
    A clear presses its node for a few seconds, which can push its processes' allocations onto the other NUMA node
    and bring that node's boost back, so while any clear of a round pressed its node, another round follows after
    ``unboost.settle_s()`` (``unboost.rechecks()`` at most); a node already clear finds nothing to do, and a node whose
    clear failed is not pressed again. Every member takes part in every step and decides on the next round from every
    member's report, so all take the same barriers. Recorded in ``out["unboost"]`` (``"first"``, ``"again"``: the
    later rounds' results), or in its ``"end"`` when the growth's clears ran in the turn."""
    from ...platform import unboost as U
    from ...platform.hostmem import drop_page_cache

    settle = U.settle_s()
    runs = []
    failed = False
    for k in range(1 + U.rechecks()):
        if k:
            time.sleep(settle)
        pressed = False
        for step in range(steps):
            if mine and not failed and step < len(my_numas) and my_numas[step] == numa:
                r = U.clear(numa, paths)
                drop_page_cache(paths)  # (the page cache the clear read)
                runs.append(r)
                res = str(r.get("result", ""))
                pressed = res != "nothing to do" and not res.startswith("skipped")
                failed = res not in ("cleared", "nothing to do")
            if group is not None:
                group.allgather(0)
        if not (any(group.allgather(pressed)) if group is not None else pressed):
            break
    if not mine:
        return
    rec = {"first": runs[0] if runs else None, "again": runs[1:], "settle_s": settle}
    if isinstance(out.get("unboost"), dict):
        out["unboost"]["end"] = rec
    else:
        out["unboost"] = {**rec, "grow": False, "grown_gib": 0.0, "when": "after every arena"}


def _reserve_summary(out: dict, wm: dict) -> dict:
    """The reserve this process's arena was sized against (GiB): the asked one; with HOST_UNBOOST, when its arena grew,
    less the watermark boost the clear removed (``_unboost``: the kernel no longer holds it as min); the boost the clear
    found; the node's min watermark and free memory after the arenas. None fields: an explicit arena size, no reserve."""
    asked = out.get("reserve_gib")
    ub = out.get("unboost") if isinstance(out.get("unboost"), dict) else {}
    grew = bool(ub.get("grown_gib")) and not ub.get("reverted")
    end = ub.get("end") or {}
    runs = [ub.get("first"), end.get("first"), *(ub.get("again") or []), *(end.get("again") or [])]
    runs = [r for r in runs if isinstance(r, dict)]
    cleared = [float(r.get("before", {}).get("boost", 0.0)) for r in runs if r.get("result") == "cleared"]
    return {"requested_gib": asked,
            "boost_cleared_gib": round(max(cleared), 1) if cleared else 0.0,
            "effective_gib": ub.get("reserve_gib", asked) if grew else asked,
            "min_wm_after_gib": round(wm.get("min", 0) / (1 << 30), 1),
            "free_after_gib": out.get("mem_after", {}).get("MemFree")}


def _unboost(be, numa: int, reserve: int, worker: bool, paths: list) -> dict:
    """TRTLLM_ATRIUM_HOST_UNBOOST=1, the last arena of NUMA node ``numa`` just made: clear the watermark boost the
    arenas' allocation left (unboost.py); once it is gone the kernel holds the unboosted min watermark, so the reserve
    is the asked one less the boost the kernel no longer holds, and the arena is made again that much larger. The new
    allocation boosts the node again, so it is cleared again; if that fails the arena goes back to its first size (the
    room the boosted min needs). A node that cannot be cleared keeps today's arena and its boost. With
    TRTLLM_ATRIUM_HOST_UNBOOST_GROW=0 only the first clear runs and the arena keeps the full reserve: measured, the
    growth and its second clear are what bring the boost back (unboost.grows)."""
    from ...platform import unboost as U
    from ...platform.hostmem import drop_page_cache, host_reserve, numa_free_bytes

    out = {"first": U.clear(numa, paths)}
    drop_page_cache(paths)  # (the page cache the clear read)
    if out["first"]["result"] not in ("cleared", "nothing to do"):
        return out
    if not U.grows():  # (TRTLLM_ATRIUM_HOST_UNBOOST_GROW=0: cleared, the arena keeps the full reserve)
        out["grow"] = False
        out["grown_gib"] = 0.0
        return out
    low, _ = host_reserve(numa, worker, less=U.max_boost(numa))
    out["reserve_gib"] = round(low / (1 << 30), 1)
    extra = numa_free_bytes(numa) - low
    old = be.arena.size
    if extra < (1 << 30):
        out["grown_gib"] = 0.0
        return out
    be.rebuild_arena(old + extra, low)
    out["second"] = U.clear(numa, paths)
    drop_page_cache(paths)
    if out["second"]["result"] not in ("cleared", "nothing to do"):
        be.rebuild_arena(old, reserve)
        out["reverted"] = True
    out["grown_gib"] = round(((be.arena.size if be.arena is not None else 0) - old) / (1 << 30), 1)
    return out


def _reclaim_numa_all(numa: int) -> dict:
    """The NUMA node's page cache becomes free memory, retried harder when it stops with no progress
    (``platform/hostmem.reclaim_numa_all``); the retry's line goes to the engine's logger."""
    from ...platform.hostmem import reclaim_numa_all

    return reclaim_numa_all(numa, warn=lambda line: _log().warning(line))


def _malloc_trim():
    """Heap pages this process freed (e.g. while loading the weights) go back to the kernel: GiB of RssAnon given."""
    import ctypes

    try:
        before = _rss_anon()
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        return round((before - _rss_anon()) / (1 << 30), 2)
    except Exception:  # noqa: BLE001 - not glibc: nothing to trim
        return None


def _rss_anon() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) * 1024
    return 0


def _top_anon(n: Optional[int] = 5, with_name: bool = False, min_bytes: int = 1 << 30) -> list:
    """The node's largest anonymous-memory processes of ``min_bytes`` or more, at most ``n`` (None: all)
    [(name, pid, GiB)] (with_name: [(pid, name, GiB)]): what the arenas cannot have."""
    rows = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/status") as f:
                name, anon = "", 0
                for line in f:
                    if line.startswith("Name:"):
                        name = line.split()[1]
                    elif line.startswith("RssAnon:"):
                        anon = int(line.split()[1]) * 1024
                        break
        except OSError:
            continue
        if anon >= min_bytes:
            rows.append((name, int(pid), round(anon / (1 << 30), 2)))
    rows.sort(key=lambda r: -r[2])
    rows = rows if n is None else rows[:n]
    return [(p, nm, g) for nm, p, g in rows] if with_name else rows


def _node_procs(infra: bool = False) -> dict:
    """The node's processes by anonymous memory, labelled from their command line (the script or -m module,
    trtllm-serve's subcommand): on an infra node (batch host, frontend head, directory, client) every process of 256 MiB
    or more -- the frontend's, the client's and the directory's footprints the hosts' reserve must hold, measured --,
    elsewhere the largest 8 of 1 GiB or more. {"procs": [(label, pid, GiB)], "workers_gib",
    "others_gib"} (workers: TensorRT-LLM's mgmn worker / leader processes)."""
    rows = []
    for pid, name, anon in _top_anon(None if infra else 8, with_name=True,
                                     min_bytes=(256 << 20) if infra else (1 << 30)):
        label = name
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
            rest = argv[1:] if argv and os.path.basename(argv[0]).startswith("python") else argv
            if rest[:1] == ["-m"] and len(rest) > 1:
                label = f"-m {rest[1]}"
            elif rest:
                label = " ".join([os.path.basename(rest[0])] + [a for a in rest[1:2] if not a.startswith("-")])
        except (OSError, IndexError):
            pass
        rows.append((label[:48], pid, anon))
    work = sum(g for lb, _, g in rows if "mgmn_worker_node" in lb or "mgmn_leader_node" in lb)
    out = {"procs": rows, "workers_gib": round(work, 1), "others_gib": round(sum(g for _, _, g in rows) - work, 1)}
    if infra:
        # the node's anonymous memory in all: what the listed processes do not explain runs where this container cannot
        # see it (e.g. the benchmark client's processes in another PID namespace)
        try:
            with open("/proc/meminfo") as f:
                m = {ln.split(":")[0]: int(ln.split()[1]) * 1024 for ln in f if ln.split()[-1:] == ["kB"]}
            anon = m.get("AnonPages", 0) / (1 << 30)
            out.update(node_anon_gib=round(anon, 1), unseen_gib=round(anon - sum(g for _, _, g in rows), 1),
                       node_avail_gib=round(m.get("MemAvailable", 0) / (1 << 30), 1))
        except OSError:
            pass
    return out


def _mem_gib(m: dict) -> dict:
    keys = ("MemTotal", "MemFree", "FilePages", "Mapped", "AnonPages", "Shmem", "Unevictable", "Slab", "PageTables",
            "KernelStack", "HugePages_Total")
    return {k: round(m[k] / (1 << 30), 1) for k in keys if k in m}


def shutdown() -> None:
    global _active
    rank, _active = _active, None
    if rank is not None:
        if rank._mx_steps is not None:
            rank._mx_steps.flush()  # (metrics: the last partial second of step_sec / why_sec)
        rank.stop()
        try:
            rank.ch.close()
        finally:
            rank.be.close()


def _tokens(req) -> np.ndarray:
    view = getattr(req, "get_tokens_view", None)
    if view is not None:
        return np.array(view(0), dtype=np.int32, copy=True)
    return np.asarray(req.get_tokens(0), dtype=np.int32)


def _salt(req):
    """The request's reuse identity besides its tokens (scope and multimodal items: reuse.py) for its chain keys."""
    from .reuse import of_request

    return of_request(req)


def _scope(kvcm, req):
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope

    return ReuseScope(lora_id=getattr(req, "lora_task_id", None),
                      salt=kvcm._derive_reuse_salt(getattr(req, "cache_salt", None)))


def admit(rank, kvcm, req) -> None:
    if _dummy(req) or getattr(req, "is_generation_only_request", False) is True:
        return
    if rank.exec_known(req.py_request_id):
        return
    tokens = _tokens(req)
    prompt_len = int(getattr(req, "prompt_len", len(tokens)) or len(tokens))
    # max_tokens only for this process's metrics (the decode-end forecast rows): with metrics off atrium never sees it,
    # and nothing that decides reads it (the directory never receives it)
    rank.exec_admit(req.py_request_id, request_ref(req), tokens[:prompt_len], prompt_len, _scope(kvcm, req),
                    _salt(req), bool(getattr(req, "is_context_only_request", False)),
                    _max_tokens(req) if rank._mx is not None else 0)


def _enqueue_fields(req, executor):
    """(ref, tokens, prompt length, reuse scope, salt, expect_gen) of an executor request (the ``tllm_executor.Request``
    binding) at enqueue, or None (no disaggregated id: its executor id comes only at activation; anything missing: it
    is admitted at activation). A disaggregated context server's executor takes the request's integer
    ``disagg_request_id`` as its request id, so the ref matches request_ref at activation."""
    try:
        params = getattr(req, "disaggregated_params", None) or getattr(req, "py_disaggregated_params", None)
        ref = getattr(req, "disagg_request_id", None)
        if ref is None and params is not None:
            ref = getattr(params, "disagg_request_id", None)
        toks = getattr(req, "input_token_ids_array", None)  # (fast input tokens: preferred, as the engine does)
        if toks is None:
            toks = getattr(req, "input_token_ids", None)
        if ref is None or toks is None:
            return None
        tokens = np.asarray(toks, dtype=np.int32)
        lora = getattr(getattr(req, "lora_config", None), "task_id", None)
        salt = getattr(req, "cache_salt", None)
        from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope

        from .reuse import of_enqueued

        kvcm = executor.kv_cache_manager
        scope = ReuseScope(lora_id=lora, salt=kvcm._derive_reuse_salt(salt))
        rtype = getattr(req, "request_type", None)
        if rtype is None and params is not None:
            rtype = getattr(params, "request_type", None)
        ctx_only = "context_only" in str(rtype or "").lower()
        return str(ref), tokens, int(tokens.size), scope, of_enqueued(req, lora, salt), bool(ctx_only)
    except Exception:  # noqa: BLE001 - an engine object of another shape: admitted at activation
        return None


def _max_tokens(req) -> int:
    for name in ("py_max_new_tokens", "max_new_tokens", "max_tokens"):
        v = getattr(req, name, None)
        if isinstance(v, int) and v > 0:
            return v
    return 0


def on_new_requests(rank, executor, requests) -> None:
    if rank.role != "ctx":
        return
    kvcm = executor.kv_cache_manager
    for req in requests:
        admit(rank, kvcm, req)


def gate(rank, kvcm, active_requests, ctx_state_value):
    """The scheduler's view of `active_requests` without the first chunks whose prefix is still landing or whose lookup
    has not been answered (the scheduler never waits for one). Every active request is marked seen
    (the sweep abandons only those the engine stopped listing)."""
    cand, seen = [], []
    for r in active_requests:
        if _dummy(r):
            continue
        seen.append(r.py_request_id)
        if (r.state_value == ctx_state_value and r.is_first_context_chunk
                and r.py_request_id not in kvcm.kv_cache_map):
            if not rank.exec_known(r.py_request_id):
                admit(rank, kvcm, r)
            cand.append(r.py_request_id)
    rank.exec_seen(seen)
    if not cand:
        return active_requests
    pending = rank.exec_pending(cand)
    if not pending:
        return active_requests
    return [r for r in active_requests if r.py_request_id not in pending]


def adopt(rank, kvcm, request, kv_cache) -> bool:
    """free_resources: True when atrium keeps the cache (the caller detaches it and does not close it)."""
    if _dummy(request):
        return False
    took = rank.exec_adopt(request.py_request_id, kv_cache)
    if took:
        kvcm.impl.clear_stats_excluded(request.py_request_id)
    return took


def on_received(rank, kvcm, request) -> None:
    if rank.role != "gen" or _dummy(request):
        return
    kv_cache = kvcm.kv_cache_map.get(request.py_request_id)
    if kv_cache is None:
        return
    prompt_len = int(getattr(request, "prompt_len", 0) or 0)
    tokens = salt = None
    if rank.cfg.checksum or rank.trace_keys:
        try:
            tokens, salt = _tokens(request)[:prompt_len], _salt(request)
        except Exception:  # noqa: BLE001 - digests at claim are a diagnostic
            tokens = None
    rank.exec_received(request.py_request_id, request_ref(request), kv_cache, prompt_len, tokens, salt)


class _Chunk:
    """What the metrics meter reads of a context chunk."""

    __slots__ = ("py_request_id", "context_chunk_size")

    def __init__(self, rid, n):
        self.py_request_id, self.context_chunk_size = rid, n


def _chunk_tokens(rank, request, position) -> int:
    """Tokens computed by the context chunk that ends at ``position`` (the hook's, absolute in the prompt):
    TensorRT-LLM's ``py_last_context_chunk`` (start, end), set before the hook runs; else from the end of the request's
    last chunk here, or for its first chunk from the end of its landed prefix (a first chunk starts after the reused
    prefix: counting from 0 made a hit's first chunk count its whole landed prefix, ~13x the computed tokens)."""
    lc = getattr(request, "py_last_context_chunk", None)
    if lc is not None and lc[0] is not None and lc[1] is not None and int(lc[1]) == int(position):
        return max(0, int(lc[1]) - int(lc[0]))
    st = rank._ctx.get(request.py_request_id)
    prev = (st.pos_done or int(st.landed) * rank.tpb) if st is not None else 0
    return max(0, int(position) - int(prev))


class _SafeMeter:
    """The metrics meter as the executor and pool threads call it: an error in a call is counted and logged (first 5),
    never raised (StepMeter.chunk once read a request's context_chunk_size after its last chunk, a C++ assertion
    raised in the chunk hook, and the ctx server was hard-killed)."""

    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_errors", 0)

    def __getattr__(self, name):
        v = getattr(self._inner, name)
        if not callable(v):
            return v

        def call(*a, **kw):
            try:
                return v(*a, **kw)
            except Exception as exc:  # noqa: BLE001 - metrics never stop the engine
                n = self._errors + 1
                object.__setattr__(self, "_errors", n)
                if n <= 5:
                    try:
                        _log().warning(f"[atrium] metrics meter {name}: {exc!r} (ignored)")
                    except Exception:  # noqa: BLE001 - (no engine logger: a unit test)
                        pass
                return None

        return call

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)


class AtriumHooks:
    """TensorRT-LLM's KV pool hooks (``kv_hooks.KvPoolHooks``), implemented by an atrium rank."""

    def __init__(self, rank, executor):
        self.rank = rank
        self.executor = rank.engine = executor  # (rank.engine: an idle attention-TP leader's kick, lockstep.py)
        # every executor-thread hook call is timed whole (its adapter work, metrics included), not only the rank's
        # exec_* share: exec_hook_*_ns and step_sec.hook_s are what atrium costs the executor
        rank.hooks_timed = True
        # executor-side metrics (per step, per second); None when metrics are off
        meter = MXE.attach(rank._mx, rank.role, executor, getattr(getattr(executor, "dist", None), "rank", 0) or 0)
        self._steps = rank._mx_steps = _SafeMeter(meter) if meter is not None else None
        # without attention DP the engine never calls on_rank_states: a ctx rank closes its steps per scheduler pass
        self._own_steps = _own_step_clock(rank.role, executor)

    def on_enqueue(self, requests) -> None:
        """ctx, land at enqueue (rank.exec_stage; opt-in, a staging budget): lookups and landings start now, in queue
        order, within the budget (an unbounded lookup at ingress once filled the context GPUs' pages; the budget bounds
        them and staged pages give way to the scheduler); the others are looked up when the executor takes them in."""
        stage_requests(self.rank, self.executor, requests, _enqueue_fields, predicted=False)

    def ctx_stage(self, requests) -> None:
        """ctx, attention DP: land at enqueue on the rank the engine predicts (staging.stage_requests)."""
        stage_requests(self.rank, self.executor, requests, _enqueue_fields, predicted=True)

    def ctx_unstage(self, requests) -> None:
        """ctx, attention DP: requests ctx_stage gave this rank, bound elsewhere (staging.unstage_requests)."""
        unstage_requests(self.rank, self.executor, requests, _enqueue_fields)

    def on_rank_states(self, all_rank_states) -> None:
        t0 = time.perf_counter()
        try:
            self._on_rank_states(all_rank_states)
        finally:
            self.rank.hook_time(time.perf_counter() - t0)

    def _on_rank_states(self, all_rank_states) -> None:
        rank = self.rank
        now = time.monotonic()
        decoding = None
        if rank.role == "gen" and self.executor is not None:
            # hand-offs bound here without pages yet (admission liveness), requests decoding
            decoding, waiting = 0, {}
            for r in getattr(self.executor, "active_requests", ()):
                if getattr(r, "is_disagg_generation_init_state", False):
                    if not _dummy(r):
                        waiting[r.py_request_id] = int(getattr(r, "prompt_len", 0) or 0)
                elif getattr(r, "is_generation_in_progress_state", False):
                    decoding += 1
            if waiting or rank._init_seen:
                rank.gen_init_wait(now, waiting)
            rank.exec_round(now)  # (the local reclaim: the free floor and the cap on pages held at rest)
        if self._steps is not None:
            # (gen: busy means decoding; hand-offs waiting for their KV are not work of this rank's step)
            self._steps.step(now, all_rank_states, decoding)
        if rank._mx is not None and all_rank_states and getattr(getattr(self.executor, "dist", None), "rank", 0) == 0:
            # one row per lockstep step: the DEP balance (active tokens, requests) of the server's ranks
            now = time.monotonic()
            dur = now - rank._mx_step_t if rank._mx_step_t else float("nan")
            rank._mx_step_t = now
            tok = [float(getattr(x, "num_active_tokens", 0)) for x in all_rank_states]
            req = [float(getattr(x, "num_active_requests", 0)) for x in all_rank_states]
            if getattr(self, "_server_dev", None) is None:
                self._server_dev = rank._mx.dev_id(f"{rank.role}{rank.node}", "server", rank.role, rank.node or 0)
            rank._mx.step(now, dur, self._server_dev, MS.ROLE_CTX if rank.role == "ctx" else MS.ROLE_GEN, len(tok),
                          max(tok), sum(tok) / len(tok), float("nan"), float("nan"), max(req), sum(req) / len(req))

    def on_new_requests(self, requests) -> None:
        t0 = time.perf_counter()
        try:
            if self._steps is not None and self.rank.role == "gen":
                self._steps.fetched(time.monotonic(), requests)
            on_new_requests(self.rank, self.executor, requests)
        finally:
            self.rank.hook_time(time.perf_counter() - t0)

    def ready_view(self, active_requests, *, kv_cache_manager, context_init_state, cap):
        """The min-batch waiter's view (optional hook, read-only): (new tokens the next pass could carry now, context
        requests still on their way). A first chunk counts once landed, with its new tokens only (the executor's own
        count took a not-yet-landed request with its whole ~130K prompt, so the wait never started); a request already
        admitted to the engine counts its remaining context. None off the ctx role."""
        if self.rank.role != "ctx":
            return None
        ready, cand = 0, []
        for r in active_requests:
            if _dummy(r) or r.state_value != context_init_state:
                continue
            if r.is_first_context_chunk and r.py_request_id not in kv_cache_manager.kv_cache_map:
                cand.append(r.py_request_id)
            else:
                ready += int(r.context_remaining_length)
        landed, coming, unknown = self.rank.exec_ready_view(cand)
        return min(ready + landed, cap), coming + unknown

    def filter_schedulable(self, active_requests, *, kv_cache_manager, context_init_state, wait) -> list:
        if self.rank.role != "ctx":
            return active_requests
        t0 = time.perf_counter()
        try:
            if self._own_steps and self._steps is not None:
                self._steps.step(time.monotonic())  # (the step that just ran: no rank-state exchange closes it)
            # (`wait`, the engine's argument: atrium never waits for a lookup)
            return gate(self.rank, kv_cache_manager, active_requests, context_init_state)
        finally:
            self.rank.hook_time(time.perf_counter() - t0)

    def before_commit(self, request, kv_cache, *, position, last_chunk) -> None:
        t0 = time.perf_counter()
        try:
            self._before_commit(request, kv_cache, position, last_chunk)
        finally:
            self.rank.hook_time(time.perf_counter() - t0)

    def _before_commit(self, request, kv_cache, position, last_chunk) -> None:
        if not _dummy(request):
            if self._steps is not None:
                # (the request's context_chunk_size raises once its last chunk has run; a run logged that error on
                # every chunk)
                try:
                    self._steps.chunk(_Chunk(request.py_request_id, _chunk_tokens(self.rank, request, position)))
                except Exception:  # noqa: BLE001 - metrics never stop the engine
                    pass
            self.rank.exec_chunk(request.py_request_id, kv_cache, position, last_chunk, request)

    def after_prefill(self, request, kv_cache) -> None:
        t0 = time.perf_counter()
        try:
            if not _dummy(request):
                self.rank.exec_prefill_end(request.py_request_id, kv_cache)
                self.rank.exec_last_use(kv_cache)
        finally:
            self.rank.hook_time(time.perf_counter() - t0)

    def on_kv_received(self, request) -> None:
        t0 = time.perf_counter()
        try:
            if self._steps is not None and not _dummy(request):
                self._steps.watch(request, request_ref(request))
            on_received(self.rank, self.executor.kv_cache_manager, request)
        finally:
            self.rank.hook_time(time.perf_counter() - t0)

    def take_over(self, request, kv_cache, *, kv_cache_manager) -> bool:
        t0 = time.perf_counter()
        try:
            if self._steps is not None and not _dummy(request):
                if self.rank.role == "gen":
                    self._steps.decode_end(time.monotonic(), request, request_ref(request))
                else:
                    self._steps.released(time.monotonic(), request_ref(request))
            return adopt(self.rank, kv_cache_manager, request, kv_cache)
        finally:
            self.rank.hook_time(time.perf_counter() - t0)

    def shutdown(self) -> None:
        shutdown()

    def reclaimable_pages(self, pool_group: int) -> int:
        return self.rank.reclaimable_pages(pool_group)

    def on_prefix_released(self, request, k) -> None:
        """ctx, prefix streaming: blocks [0, k) of the request went back to the engine (prefixstream.py)."""
        t0 = time.perf_counter()
        self.rank.ps_prefix_released(request, int(k))
        self.rank.hook_time(time.perf_counter() - t0)

    def on_ctx_pass(self, reasons, scheduled_ctx) -> None:
        """The engine scheduler's pass: why each context request it left out was held (the rank's starvation guard;
        metrics: why_sec)."""
        if self.rank.role == "ctx":
            self.rank.exec_ctx_pass(reasons or {})
        if self._steps is None or not reasons:
            return
        n = {MS.WHY_SCHED_TOKENS: 0, MS.WHY_SCHED_PAGES: 0, MS.WHY_SCHED_OTHER: 0}
        for why in reasons.values():
            k = (MS.WHY_SCHED_TOKENS if why in ("token_budget", "cost_budget") else
                 MS.WHY_SCHED_PAGES if why == "page_refused" else MS.WHY_SCHED_OTHER)
            n[k] += 1
        for k, v in n.items():
            if v:
                self._steps.why(k, v)

    def held_prompt_tokens(self, request) -> int:
        """ctx: prompt tokens of `request` this pool already holds pages for (its landed prefix): the page-budgeted
        admission does not claim them again and the attention-DP router counts them as cached (TensorRT-LLM with
        kv_hooks.OPTIONAL_METHODS naming this)."""
        if self.rank.role != "ctx":
            return 0
        return self.rank.held_prompt_tokens(request.py_request_id)

    def ctx_parked(self, request) -> bool:
        """ctx: True while an unstarted context request waits on this pool (its lookup or its prefix landing). With
        TLLM_ADP_CTX_LATE_BIND_PARK=<P> the engine's late binding counts it as parked: it takes no late-bind room and
        a rank holds at most P of them (a bounded lookahead that never takes room from ready work). The router also
        counts its remaining context work as 0."""
        if self.rank.role != "ctx":
            return False
        return self.rank.ctx_parked(request.py_request_id)

    def lockstep_payload(self):
        """Attention TP, rank 0: what every member applies at this iteration's lockstep point (lockstep.py)."""
        return self.rank.exec_lockstep_payload()

    def apply_lockstep(self, payload) -> None:
        """Attention TP, every rank at the same point of the same iteration."""
        self.rank.exec_lockstep_apply(payload)

    def on_kv_deficit(self, pool_group: int, pages: int, request) -> None:
        if self.rank.role == "gen":
            self.rank.exec_deficit(pool_group, pages, request)
        elif self.rank.engine_ctx_reclaimable:
            self.rank.exec_ctx_deficit(pool_group, pages)
