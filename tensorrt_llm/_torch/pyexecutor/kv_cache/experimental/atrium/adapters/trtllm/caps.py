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
"""What a worker may depend on about its server, read from the engine at start-up, and which opt-in switches engage
on it.

The capability record is where behaviour forks by class: code asks it (``Capabilities.stages_at_enqueue``) and never
tests a layout's or a deployment's name. An opt-in switch engages only where the capabilities it needs hold
(``SWITCHES``): on a server without them it stays idle, and the start-up log says so. Atrium assumes a correctly
configured engine and launcher; this is not a guard against misconfiguration. A launcher sets one environment for
every worker of a deployment, so a switch meant for one class is on everywhere and engages where it applies.
"""

import dataclasses
from typing import Callable, FrozenSet, List, Mapping, Optional, Tuple

__all__ = ["CLASSES", "CLASS_TITLES", "Capabilities", "Switch", "SWITCHES", "engaged", "read", "summary"]


@dataclasses.dataclass(frozen=True)
class Capabilities:
    #: ctx | gen: the engine's server kind
    role: str
    #: arrival: the request's GPU is known when it is enqueued (a one-GPU server); fetch: the engine's attention-DP
    #: balancer picks the rank when it fetches the request; instance: every member of an attention-TP instance runs
    #: every request
    binding: str
    #: whole: each rank holds whole KV heads; split: attention-TP members hold head slices
    head: str
    #: the GPUs of this process's server
    server_gpus: int
    #: the engine's optional pool hooks and declared capabilities (kv_hooks.OPTIONAL_METHODS, .CAPABILITIES)
    hooks: FrozenSet[str] = frozenset()
    #: ahead: the engine declares that its host queues forwards ahead of the GPU (capability ``launch_ahead``);
    #: measured: a context rank measures it from its own prefills (launchahead.py)
    synchronisation: str = "measured"
    #: the engine's KV cache manager counts its free slots whose previous users are done (KVCacheManagerV2
    #: get_ready_free_slots)
    ready_count: bool = False

    @property
    def lands(self) -> bool:
        """Requests land here and their window snapshot sets are borrowed here: a context server, whatever its
        binding (the landings run on the rank that computes the prefill)."""
        return self.role == "ctx"

    @property
    def balances_landings(self) -> bool:
        """The landing order may favour the requests that keep this rank busy (landadmit.py, rank balance): a context
        rank that schedules its own requests (an attention-DP rank, a one-GPU server; not a member of an attention-TP
        instance, whose members run every request of the instance)."""
        return self.role == "ctx" and self.binding != "instance"

    @property
    def pool_thread_pages(self) -> bool:
        """The rank's pool thread may change its KV cache manager's pages on its own (evict ahead, borrow, release on
        a stream of its own): not on an attention-TP member, whose pages change only at lockstep points
        (lockstep.py)."""
        return self.binding != "instance"

    @property
    def lockstep(self) -> bool:
        """A member of an attention-TP instance: its pages change only at lockstep points, whose payload its leader
        broadcasts (lockstep.py)."""
        return self.binding == "instance"

    @property
    def tp_context(self) -> bool:
        """A member of an attention-TP context instance."""
        return self.role == "ctx" and self.binding == "instance"

    @property
    def stages_at_enqueue(self) -> bool:
        """Land at enqueue can run: a context server whose request's GPU is known when the request is enqueued (a
        one-GPU server). Under attention DP the enqueue hook is the server's rank 0 (its ingress) and the balancer picks
        the rank later; in an attention-TP instance every member runs every request."""
        return self.role == "ctx" and self.binding == "arrival"

    @property
    def stages_predicted(self) -> bool:
        """Land at enqueue can run on a predicted rank: an attention-DP context server whose engine hands each queued
        request to the rank its balancer is predicted to bind it to (capability ``ctx_early_stage``: the hooks'
        ``ctx_stage`` / ``ctx_unstage`` on that rank). A request bound elsewhere releases what was staged for it."""
        return self.role == "ctx" and self.binding == "fetch" and "ctx_early_stage" in self.hooks

    @property
    def epoch_exports(self) -> bool:
        """An export epoch can serve: each rank's memory is its own process's alone, not a member's
        of an attention-TP instance, which the service reads as a group's and grants no read of under one epoch (one
        label per member is not reported)."""
        return self.binding != "instance"

    @property
    def unified_host(self) -> bool:
        """A unified host arena (one pool FA blocks and window snapshots share) can serve: each rank holds whole KV
        heads. The members of an attention-TP instance share one host gang of split arenas (service/instance.py)."""
        return self.head == "whole"

    @property
    def releases_prefix(self) -> bool:
        """Prefix streaming on a context server (prefixstream.py): its engine leaves a prefix the generation side
        landed out of the hand-off and releases it (seam ``prefix_stream``), and each rank answers for its own requests
        (not a member of an attention-TP instance, whose members would have to agree on every verdict)."""
        return self.role == "ctx" and self.binding != "instance" and "prefix_stream" in self.hooks

    @property
    def releases_at_prefill_end(self) -> bool:
        """The context engine asks a release verdict at prefill end and releases the prefix at once on a yes (seam
        ``release_verdict``)."""
        return self.releases_prefix and "release_verdict" in self.hooks

    @property
    def tells_prefix_released(self) -> bool:
        """The context engine calls the pool's ``on_prefix_released(request, k)`` when it gives blocks [0, k) of a
        request back, at receive and at prefill end (kv_hooks.OPTIONAL_METHODS names it with TRTLLM_PREFIX_STREAM=1)."""
        return self.releases_prefix and "on_prefix_released" in self.hooks

    @property
    def lands_prefix(self) -> bool:
        """Prefix streaming on a generation server (genlanding.py): its engine holds an admitted request until a
        lander landed its prefix into the request's pages (seam ``prefix_lander``), and each rank's pages hold whole
        KV heads (an attention-TP member holds head slices: a whole-head copy would need a conversion into them)."""
        return self.role == "gen" and self.head == "whole" and "prefix_lander" in self.hooks

    @property
    def maps_shared_arenas(self) -> bool:
        """The rank may map the arenas its node's host daemons lend (hostdshared.py): their blocks are whole-head and
        are copied into this rank's pages as they are, so its pages hold whole KV heads (an attention-TP member holds
        head slices: that would be a conversion read)."""
        return self.head == "whole"

    def record(self) -> dict:
        """The fields, for the start-up log and the hello."""
        return {"role": self.role, "binding": self.binding, "head": self.head, "server_gpus": self.server_gpus,
                "hooks": sorted(self.hooks), "synchronisation": self.synchronisation,
                "ready_count": self.ready_count, **({"slices": "heads"} if self.tp_context else {})}
        # ("slices": the engine fact protocol CAP_SLICES of a ctx group's members, which the service decides on)


#: the engine hooks the deployed TensorRT-LLM builds declare (kv_hooks.OPTIONAL_METHODS and .CAPABILITIES), as their
#: ranks' hellos report them
DEPLOYED_HOOKS = frozenset({"ctx_page_budget_reclaimable", "ctx_parked", "held_prompt_tokens", "on_ctx_pass",
                            "on_kv_deficit", "reclaimable_pages"})
#: the deployed hooks with the lockstep channel an attention-TP member needs (kv_hooks lockstep_payload /
#: apply_lockstep)
LOCKSTEP_HOOKS = DEPLOYED_HOOKS | frozenset({"apply_lockstep", "lockstep_payload"})
#: the record of each class the gate models, as the reference deployments' ranks report it: C1 DEP4
#: context ranks, C2 DWDP context servers, C3 a DEP16 generation server (its ready slot count follows the engine
#: build: no with the DEP reference's, yes with the DWDP reference's), C4 a TEP8 generation instance (from its parallel
#: configuration only: no deployed hello yet), C5 / C6 a TEP4 / TEP8 context instance (the engine's
#: hooks with the lockstep channel). The coverage matrix and the replay's scenarios read these, so what they exercise
#: is the deployed record, engine hooks included, not one rebuilt from a parallel configuration alone.
#: These are the capability classes this adapter serves.
CLASSES = {
    "C1": Capabilities("ctx", "fetch", "whole", 4, DEPLOYED_HOOKS, "measured", False),
    "C2": Capabilities("ctx", "arrival", "whole", 1, DEPLOYED_HOOKS, "measured", True),
    "C3": Capabilities("gen", "fetch", "whole", 16, DEPLOYED_HOOKS, "measured", False),
    "C4": Capabilities("gen", "instance", "split", 8),
    "C5": Capabilities("ctx", "instance", "split", 4, LOCKSTEP_HOOKS, "measured", False),
    "C6": Capabilities("ctx", "instance", "split", 8, LOCKSTEP_HOOKS, "measured", False),
}
#: each class's name in the coverage matrix and the docs
CLASS_TITLES = {"C1": "DEP ctx", "C2": "DWDP ctx", "C3": "DEP16 gen", "C4": "TEP8 gen", "C5": "TEP4 ctx",
                "C6": "TEP8 ctx"}


#: the engine's prefix-streaming module (TensorRT-LLM ``prefix_stream.py``); an engine without it has none of its seams
PREFIX_STREAM_MODULE = "tensorrt_llm._torch.disaggregation.prefix_stream"


def prefix_stream_module():
    """The engine's prefix-streaming module, or None (an engine without it, or no engine)."""
    try:
        import importlib

        return importlib.import_module(PREFIX_STREAM_MODULE)
    except Exception:  # noqa: BLE001 - an engine without the module has none of its seams
        return None


def prefix_stream_seams(executor, ps=None) -> FrozenSet[str]:
    """The engine's prefix-streaming seams in use (``ps``: its module; None: none), as capability names: none unless
    the engine streams prefixes (its ``enabled()``, TRTLLM_PREFIX_STREAM=1); then ``prefix_stream`` (a generation
    server's receive leaves out a landed prefix, and a context server releases what every receiver left out),
    ``release_verdict`` (a context server asks a ``ReleaseVerdict`` at prefill end and releases the prefix at once on a
    yes: ``prefill_end_release_enabled()``, a KV cache manager with ``release_prefix_blocks``) and ``prefix_lander``
    (a generation server's admission waits for a lander's ``LandingState``)."""
    try:
        if ps is None or not callable(getattr(ps, "enabled", None)) or not ps.enabled():
            return frozenset()
        out = {"prefix_stream"}
        kvcm = getattr(executor, "kv_cache_manager", None)
        if (callable(getattr(ps, "set_release_verdict", None)) and callable(getattr(ps, "get_release_verdict", None))
                and callable(getattr(ps, "prefill_end_release_enabled", None)) and ps.prefill_end_release_enabled()
                and callable(getattr(kvcm, "release_prefix_blocks", None))):
            out.add("release_verdict")
        states = getattr(ps, "LandingState", None)
        if (callable(getattr(ps, "set_lander", None)) and callable(getattr(ps, "get_lander", None))
                and all(hasattr(states, n) for n in ("PENDING", "DONE_STAGED", "DONE_REMOTE", "FAILED"))):
            out.add("prefix_lander")
        return frozenset(out)
    except Exception:  # noqa: BLE001 - a module of another shape: no seam
        return frozenset()


def gen_place(executor) -> Tuple[Optional[str], Optional[int]]:
    """(server, attention-DP rank) of a generation rank, as the engine's hints name them (prefix streaming): the server
    is its KV cache transceiver's ``instance_name`` (rank 0's uuid, broadcast: the same string on every rank of the
    server; the router sends it to the context request as ``DisaggregatedParams.gen_server_id``), the rank its
    ``mapping.tp_rank`` (the index into the attention-DP placement's rank states, which ``gen_rank_hint`` names).
    None for what the engine does not have."""
    server = getattr(getattr(executor, "kv_cache_transceiver", None), "instance_name", None)
    dist = getattr(executor, "dist", None)
    rank = getattr(getattr(executor, "mapping", None) or getattr(dist, "mapping", None), "tp_rank", None)
    rank = getattr(dist, "tp_rank", None) if rank is None else rank
    return (str(server) if server else None), (None if rank is None else int(rank))


def read(executor, role: str, kv_hooks=None, prefix_stream=False) -> Capabilities:
    """The capabilities of the server ``executor`` runs, from its parallel configuration (``dist.tp_size``,
    ``enable_attention_dp``), the engine's hooks module ``kv_hooks`` (None: no hooks declared), its prefix-streaming
    module (``prefix_stream``: the module, None for none; False, the default: the engine's, if it has one) and its KV
    cache manager (``executor.kv_cache_manager.impl``, the object the backend drives)."""
    dist = getattr(executor, "dist", None)
    tp = int(getattr(dist, "tp_size", 1) or 1)
    if tp <= 1:
        binding, head = "arrival", "whole"
    elif getattr(executor, "enable_attention_dp", False):
        binding, head = "fetch", "whole"
    else:
        binding, head = "instance", "split"
    hooks = frozenset(getattr(kv_hooks, "OPTIONAL_METHODS", ()) or ()) | frozenset(
        getattr(kv_hooks, "CAPABILITIES", ()) or ())
    hooks |= prefix_stream_seams(executor, prefix_stream_module() if prefix_stream is False else prefix_stream)
    sync ="ahead" if "launch_ahead" in hooks else "measured"
    impl = getattr(getattr(executor, "kv_cache_manager", None), "impl", None)
    ready = callable(getattr(impl, "get_ready_free_slots", None))
    return Capabilities(role=role, binding=binding, head=head, server_gpus=tp, hooks=hooks, synchronisation=sync,
                        ready_count=ready)


def _number(env: Mapping[str, str], name: str) -> float:
    try:
        return float(env.get(name, "0") or 0)
    except ValueError:
        return 0.0


def _flag(name: str) -> Callable[[Mapping[str, str]], bool]:
    return lambda env: (env.get(name, "0") or "0").strip() == "1"


@dataclasses.dataclass(frozen=True)
class Switch:
    #: the variable(s), as an operator writes them
    name: str
    #: whether the environment turns it on
    on: Callable[[Mapping[str, str]], bool]
    #: whether it engages on a server with these capabilities
    engages: Callable[[Capabilities], bool]
    #: what it needs, for the log line of a server it stays idle on
    needs: str


#: every opt-in switch that engages only on some capabilities. A new one adds its row, and
#: its code asks the capability record, not the role or a layout.
SWITCHES = (
    Switch("TRTLLM_ATRIUM_STAGE_GIB", on=lambda env: _number(env, "TRTLLM_ATRIUM_STAGE_GIB") > 0,
           engages=lambda c: c.stages_at_enqueue or c.stages_predicted,
           needs="a context server whose request's GPU is known, or predicted by the engine, at enqueue"),
    # (on a context server it releases at last use while the host runs ahead of the GPU: declared, or measured from
    # the prefills, rank._releases_at_last_use)
    Switch("TRTLLM_ATRIUM_RELEASE_AT_LAST_USE", on=_flag("TRTLLM_ATRIUM_RELEASE_AT_LAST_USE"),
           engages=lambda c: c.role == "ctx" and c.pool_thread_pages,
           needs="a context server whose pool thread may change its pages"),
    Switch("TRTLLM_ATRIUM_CTX_DEMAND_S", on=lambda env: _number(env, "TRTLLM_ATRIUM_CTX_DEMAND_S") > 0,
           engages=lambda c: c.role == "ctx", needs="a context server"),
    Switch("TRTLLM_ATRIUM_HOST_UNIFIED", on=_flag("TRTLLM_ATRIUM_HOST_UNIFIED"),
           engages=lambda c: c.unified_host, needs="whole KV heads on each rank"),
    Switch("TRTLLM_ATRIUM_PREFREE_READY", on=_flag("TRTLLM_ATRIUM_PREFREE_READY"),
           engages=lambda c: c.lands and c.ready_count and c.pool_thread_pages,
           needs="a context server whose KV cache manager counts its ready free slots"),
    Switch("TRTLLM_ATRIUM_LAND_STREAM_PRIORITY", on=_flag("TRTLLM_ATRIUM_LAND_STREAM_PRIORITY"),
           engages=lambda c: c.lands, needs="a context server"),
    Switch("TRTLLM_ATRIUM_LAND_RESERVE", on=_flag("TRTLLM_ATRIUM_LAND_RESERVE"),
           engages=lambda c: c.lands and c.pool_thread_pages,
           needs="a context server whose pool thread may change its pages"),
    # (every rank reads other processes' memory: a landing, a pull, a host read)
    Switch("TRTLLM_ATRIUM_OWNER_BOOT", on=_flag("TRTLLM_ATRIUM_OWNER_BOOT"), engages=lambda c: True,
           needs="nothing"),
    Switch("TRTLLM_ATRIUM_LAND_OWED_HORIZON", on=_flag("TRTLLM_ATRIUM_LAND_OWED_HORIZON"),
           engages=lambda c: c.lands, needs="a context server"),
    Switch("TRTLLM_ATRIUM_TP_CTX", on=_flag("TRTLLM_ATRIUM_TP_CTX"), engages=lambda c: c.tp_context,
           needs="an attention-TP context server (its members join the pool as one instance; off: atrium stays off "
                 "there)"),
    Switch("TRTLLM_ATRIUM_TP_CTX_WIN_CLAIM", on=_flag("TRTLLM_ATRIUM_TP_CTX_WIN_CLAIM"),
           engages=lambda c: c.tp_context, needs="an attention-TP context server"),
    Switch("TRTLLM_ATRIUM_TP_CTX_EARLY_MAX", on=lambda env: _number(env, "TRTLLM_ATRIUM_TP_CTX_EARLY_MAX") > 0,
           engages=lambda c: c.tp_context, needs="an attention-TP context server"),
    # (a rank that exports its memory and checks its reads: not a member of an attention-TP instance)
    Switch("TRTLLM_ATRIUM_EXPORT_EPOCH", on=_flag("TRTLLM_ATRIUM_EXPORT_EPOCH"), engages=lambda c: c.epoch_exports,
           needs="a server whose ranks are not members of an attention-TP instance"),
    # (receive: the prefix is staged for the generation side, the engine releases it at receive; prefill_end: also the
    # release verdict at prefill end, where the engine asks one; prefixstream.py)
    Switch("TRTLLM_ATRIUM_PREFIX_RELEASE", on=lambda env: prefix_release_mode(env) != "off",
           engages=lambda c: c.releases_prefix,
           needs="a context server whose engine streams prefixes (TRTLLM_PREFIX_STREAM=1), not an attention-TP member"),
    # (with prefix release on: a piece no host main copy can be staged from is pushed from the ctx's own pages, a write
    # out of its GPU; a release while it runs fails it, which only an engine that tells each release reports:
    # prefixstream.py)
    Switch("TRTLLM_ATRIUM_PREFIX_CTX_PUSH", on=_flag("TRTLLM_ATRIUM_PREFIX_CTX_PUSH"),
           engages=lambda c: c.tells_prefix_released,
           needs="a context server whose engine streams prefixes and tells the pool each release (on_prefix_released), "
                 "not an attention-TP member"),
    # (the generation rank lands a request's prefix itself at admission: genlanding.py)
    Switch("TRTLLM_ATRIUM_GEN_LANDING", on=_flag("TRTLLM_ATRIUM_GEN_LANDING"), engages=lambda c: c.lands_prefix,
           needs="a generation server whose engine waits for a lander at admission (TRTLLM_PREFIX_STREAM=1), with "
                 "whole KV heads on each rank"),
    # (the landing's deadline at an online quantile of its actual time over its expected time, per rung: landeta.py)
    Switch("TRTLLM_ATRIUM_GEN_LAND_ETA_Q", on=lambda env: 0 < _number(env, "TRTLLM_ATRIUM_GEN_LAND_ETA_Q") < 1,
           engages=lambda c: c.lands_prefix,
           needs="a generation server whose engine waits for a lander at admission (TRTLLM_PREFIX_STREAM=1), with "
                 "whole KV heads on each rank"),
    # (the landing admission, landadmit.py: the landings of a rank about to run short first; EASY backfill past an
    # aged landing that does not fit, its reservation hidden from the engine's page budget)
    Switch("TRTLLM_ATRIUM_LAND_BALANCE", on=_flag("TRTLLM_ATRIUM_LAND_BALANCE"),
           engages=lambda c: c.balances_landings,
           needs="a context server whose ranks schedule their own requests (not an attention-TP instance)"),
    Switch("TRTLLM_ATRIUM_LAND_BACKFILL", on=_flag("TRTLLM_ATRIUM_LAND_BACKFILL"),
           engages=lambda c: c.lands and c.pool_thread_pages,
           needs="a context server whose pool thread may change its pages (its reservation is each rank's own)"),
    # (superseded snapshots nothing reads count as free at the landing admission; dropped on the rank's own)
    Switch("TRTLLM_ATRIUM_LAND_RECLAIMABLE", on=_flag("TRTLLM_ATRIUM_LAND_RECLAIMABLE"),
           engages=lambda c: c.lands and c.pool_thread_pages,
           needs="a context server whose pool thread may change its pages"),
    # (the leader's lockstep payload bounded in bytes, the rest of its queue at the next points: lockstep.py)
    Switch("TRTLLM_ATRIUM_LOCKSTEP_PAYLOAD_BYTES",
           on=lambda env: _number(env, "TRTLLM_ATRIUM_LOCKSTEP_PAYLOAD_BYTES") > 0, engages=lambda c: c.lockstep,
           needs="a member of an attention-TP instance (its lockstep channel)"),
    # (the pool units the directory offered a context rank, ctx_hold: a landing admitted on their pages drops them)
    Switch("TRTLLM_ATRIUM_LAND_RECLAIM_OFFERED", on=_flag("TRTLLM_ATRIUM_LAND_RECLAIM_OFFERED"),
           engages=lambda c: c.lands and c.pool_thread_pages,
           needs="a context server whose pool thread may change its pages"),
    # (the claim horizon at the prefill rate on wall time, ctxdemand._horizon_tokens; an attention-TP context
    # deployment should turn it on: its leader's idle spin distorts pass-based timing)
    Switch("TRTLLM_ATRIUM_LAND_WALL_HORIZON", on=_flag("TRTLLM_ATRIUM_LAND_WALL_HORIZON"), engages=lambda c: c.lands,
           needs="a context server"),
    # (the rank maps its node's host daemons' lent arenas read-only and reads them over C2C: hostdshared.py; the daemons
    # lend them with the same variable, atrium.hostd --shared)
    Switch("TRTLLM_ATRIUM_HOSTD_SHARED", on=_flag("TRTLLM_ATRIUM_HOSTD_SHARED"),
           engages=lambda c: c.maps_shared_arenas, needs="whole KV heads on each rank"),
)

#: the values of TRTLLM_ATRIUM_PREFIX_RELEASE
PREFIX_RELEASE_MODES = ("off", "receive", "prefill_end")


def prefix_release_mode(env: Mapping[str, str]) -> str:
    """TRTLLM_ATRIUM_PREFIX_RELEASE: off (default) | receive | prefill_end (another value: off)."""
    v = (env.get("TRTLLM_ATRIUM_PREFIX_RELEASE", "off") or "off").strip().lower()
    return v if v in PREFIX_RELEASE_MODES else "off"


def engaged(caps: Capabilities, env: Mapping[str, str], switches=SWITCHES) -> Tuple[List[str], List[str]]:
    """(engaged, idle): the switches that are on and engage on this server, and those that are on but stay idle here
    (each with what it needs)."""
    on, idle = [], []
    for sw in switches:
        if not sw.on(env):
            continue
        if sw.engages(caps):
            on.append(sw.name)
        else:
            idle.append(f"{sw.name} (needs {sw.needs})")
    return on, idle


def summary(caps: Capabilities, env: Mapping[str, str]) -> str:
    """One log line: the record, and the switches on that engage here and that stay idle here."""
    r = caps.record()
    on, idle = engaged(caps, env)
    out = (f"role {r['role']}, binding {r['binding']}, head {r['head']}, {r['server_gpus']} GPU(s) per server, hooks "
           f"{','.join(r['hooks']) or '-'}, synchronisation {r['synchronisation']}, ready slot count "
           f"{'yes' if r['ready_count'] else 'no'}")
    if on:
        out += f"; engaged: {', '.join(on)}"
    if idle:
        out += f"; idle here: {', '.join(idle)}"
    return out
