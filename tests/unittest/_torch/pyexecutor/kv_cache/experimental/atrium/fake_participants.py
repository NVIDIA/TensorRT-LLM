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
"""Participants of the directory service that speak its protocol and nothing else: no engine, no rank agent, no
bytes. A GPU worker is its hello (with the engine facts it declares, protocol CAP_*, and its KV buffers), a host
daemon its hello and heartbeat; a request is the messages of its path (ADMIT, LANDED, PREFILL, CTX_FREE, CLAIM,
GEN_DONE). ``World`` drives an ``AtriumService`` with them on a clock of its own and keeps what the service sent, so a
test reads the service's answers as a rank would.

One full-attention layer group (no window: a request resumes at its longest resident prefix), ``TPB`` tokens per
block, ``PB`` bytes per block; the KV buffers of ``BUFS`` add up to it (an engine whose page is one slot in each)."""
import numpy as np

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService

TPB = 4
LG = 0
BUFS = {"kv.0": 16, "kv.1": 16, "kv.2": 16, "kv.3": 16}
PB = sum(BUFS.values())


def keys_of(seed: int, n: int) -> bytes:
    """The chain keys of n blocks of a conversation (seed): a prefix of a longer one of the same seed is its prefix."""
    toks = [(seed * 7919 + i) % 50000 for i in range(n * TPB)]
    return P.chain_keys(toks, TPB, n)


def hello(name, role, host, device, slots=100, arena_slots=0, caps=None, kv_bufs=None, instance=None, pb=PB,
          fp="fp-model", boot=None, nic=True, base=0, regions=False):
    """A GPU worker's hello: its pool of ``slots`` pages of ``pb`` bytes, a host arena of ``arena_slots`` slots (0:
    none), the engine facts it declares (``caps``) and its KV buffers (``kv_bufs``); a member of a group
    (``instance``: {"name", "member", "members"}) holds its part of every block and says what the whole block is;
    ``regions``: its arena is one region per buffer of ``BUFS`` from ``base``."""
    m = {"t": P.HELLO, "name": name, "role": role, "host": host, "device": device, "fingerprint": fp,
         "groups": [{"lg": LG, "window": None, "page_bytes": pb, "num_slots": slots, "tpb": TPB, "pools": []}],
         "pool_capacity": {str(LG): pb * slots}, "export": None, "boot": boot or f"{name}-1",
         "nic": {"meta": f"nic-{name}".encode()} if nic else None}
    if arena_slots:
        m["arena"] = {"size": arena_slots * PB, "num_slots": {str(LG): arena_slots}, "blob": None, "base": base}
        if regions:
            m["arena"]["regions"] = {k: [base + i * arena_slots * b, b, arena_slots]
                                     for i, (k, b) in enumerate(BUFS.items())}
    if caps:
        m["capabilities"] = dict(caps)
    if kv_bufs is not None:
        m["kv_bufs"] = dict(kv_bufs)
    if instance:
        m["instance"] = dict(instance)
        m["kv_logical"] = {str(LG): PB}
    return m


def hostd_hello(name, host, numa=0, size=1 << 20, base=1 << 40, caps=None, boot=None):
    """A host daemon's hello (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd): its arena of ``size`` bytes at ``base`` on one rail."""
    m = {"t": P.HELLO, "name": name, "role": P.HOSTD, "host": host, "numa": numa, "boot": boot or f"{name}-1",
         "arena": {"size": int(size), "base": int(base), "blob": None, "numa": numa,
                   "nic": [{"rail": 0, "meta": f"nic-{name}".encode(), "devices": "mlx5_0:1"}],
                   "dram_bounds": [int(base), int(base) + int(size)]}}
    if caps:
        m["capabilities"] = dict(caps)
    return m


class World:
    """An ``AtriumService`` built from ``hellos`` and driven on a clock of its own; ``sent`` keeps every message it
    sent, in order, as (participant name, message)."""

    def __init__(self, hellos, **svc):
        self.svc = AtriumService(len(hellos), **svc)
        self.t = 0.0
        self.sent = []
        for h in hellos:
            self.send(h["name"], h)

    @property
    def core(self):
        return self.svc.core

    def send(self, name, msg):
        out = self.svc.handle(name, msg, self.t)
        self.sent += out
        return out

    def tick(self, dt=0.5):
        self.t += dt
        out = self.svc.tick(self.t)
        self.sent += out
        return out

    def to(self, name, t=None, out=None):
        """The messages sent to ``name`` (of type ``t``), in ``out`` or in everything sent so far."""
        return [m for n, m in (self.sent if out is None else out) if n == name and (t is None or m.get("t") == t)]

    def loc(self, name):
        return self.svc.parts[name].loc

    # ------------------------------------------------------------------ a request's path
    def admit(self, ctx, req, keys):
        """ADMIT: the plan the service answered (None: not answered yet)."""
        plans = [m for m in self.to(ctx, P.PLAN, self.send(ctx, {"t": P.ADMIT, "req": req, "keys": keys}))
                 if m["req"] == req]
        return plans[-1] if plans else None

    def landed(self, ctx, req, ok=True, **extra):
        return self.send(ctx, {"t": P.LANDED, "req": req, "ok": ok, **extra})

    def prefill(self, ctx, req, k, slots=None):
        slots = np.arange(k) if slots is None else np.asarray(slots)
        return self.send(ctx, {"t": P.PREFILL, "req": req, "k": k, "fa_slots": P.pack(slots)})

    def ctx_free(self, ctx, req, expect_gen=True, **extra):
        return self.send(ctx, {"t": P.CTX_FREE, "req": req, "expect_gen": expect_gen, **extra})

    def claim(self, gen, req, k, first=0):
        return self.send(gen, {"t": P.CLAIM, "req": req, "slots": P.pack(np.arange(first, first + k))})

    def gen_done(self, gen, req):
        return self.send(gen, {"t": P.GEN_DONE, "req": req})

    def turn(self, ctx, gen, req, keys, first=0):
        """One request end to end: admitted on ctx (its plan's loads land), prefilled, handed to gen (its pages from
        ``first``), decoded and ended. Returns its plan."""
        n = len(keys) // P.KEY_BYTES
        plan = self.admit(ctx, req, keys)
        if plan and plan["q"]:
            self.landed(ctx, req)
        self.prefill(ctx, req, n, np.arange(1000 + first, 1000 + first + n))
        self.claim(gen, req, n, first)
        self.ctx_free(ctx, req)
        self.gen_done(gen, req)
        return plan

    def free(self, name, free_bytes, **extra):
        return self.send(name, {"t": P.FREE, "free": {str(LG): float(free_bytes)}, **extra})
