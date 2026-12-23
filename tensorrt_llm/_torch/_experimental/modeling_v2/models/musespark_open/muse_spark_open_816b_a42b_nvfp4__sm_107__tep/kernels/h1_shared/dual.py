# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Dual-chain shared-EP decode (off in this build: ``ENABLED``): the H1 chain (``h1_shared``: pex experts,
in-pex receive + finalize, 65..256 call rows) and the shared-EP chain (``shared_ep``: CuteDSL experts, sparse-source
finalize, up to its ``GROUP_ROWS``) installed together on the same NVFP4 layers, the H1 class in front. Each decode
step of a domain runs ONE of them on every group:

* ``h1`` when every group of the domain has at most ``cap`` requests (``cap`` = H1 ``GROUP_ROWS`` / tokens per
  request: 16 at 128 rows and draft length 7);
* ``shared_ep`` otherwise. A group whose own batch is at most ``cap`` then pads its CUDA graph to at least ``cap + 1``
  requests (``pre_forward_hooks.graph_min_batch``), so a graph of at most ``cap`` requests always holds the H1 chain and
  a larger one the shared-EP chain: one graph per batch size, no second graph set;
* ``local`` when any group's step has context rows. Such a step never runs a domain chain on its group (both chains
  serve decode steps only: its MoE is the group's own TEP8 MoE), so no other group may run one either: each domain
  call is paired by order across the groups, and an unpaired call would wait for the context group's next domain call,
  which takes a different chain or comes behind a host agreement the waiting group never reaches (a deadlock; the
  first served context step of the dk1 rig hung this way). Every group then runs its own TEP8 MoE, eager
  (``pre_forward_hooks.EAGER``: the captured graphs hold a domain chain).

The step's mode is agreed on the host before the forward (a pre-forward hook, every forward of the executor loop,
dummies included): each rank exchanges its group's batch size with the rank of the same TP index in every other group of
its domain (a Gloo group of ``groups`` ranks over the shared-EP domain's TCP store) and takes the maximum. Every rank of a
group schedules the same batch, so every rank of the domain reaches the same mode. Model warmup and graph capture run
no hook (``pre_forward_hooks.warming``): there the chain follows the call's rows (``rows <= H1 GROUP_ROWS``), which
every group captures in the same order.

Both chains are the served code unchanged; the switch only picks which one runs a step (each step's arithmetic is
bitwise one served chain's).
"""

from __future__ import annotations

import time
from datetime import timedelta
from typing import Optional

import torch

from tensorrt_llm.logger import logger

ENABLED = False
#: a group's agreement word on a step with context rows (above any batch: the step's mode is ``local``)
LOCAL = 1 << 20
#: Log the mode counts and the agreement's host time every that many agreements (0: off).
LOG_EVERY = 0


def enabled() -> bool:
    return ENABLED


class DualMode:
    """The per-step chain choice of one rank (one per process)."""

    def __init__(self, shared_state, h1_group_rows: int):
        self.cap_rows = int(h1_group_rows)
        #: requests per H1 call (``cap_rows`` / tokens per request), from the first agreement's tokens per request
        self.cap = 0
        self.shared = shared_state
        self.groups = int(shared_state.n // shared_state.group_size)
        self.group = int(shared_state.rank // shared_state.group_size)
        self.gr = int(shared_state.gr)
        #: None until the first served step: chain by rows (warmup / capture)
        self.h1: Optional[bool] = None
        #: this step runs no domain chain on any group (some group has context rows): the group's own TEP8 MoE
        self.local = False
        self.steps = [0, 0, 0]  # h1, shared_ep, local
        self.host_s = 0.0
        self.agreements = 0
        self._log_every = LOG_EVERY
        self._buf = torch.zeros((1,), dtype=torch.int32)
        self._pg = self._pair_group()

    def _pair_group(self):
        """A Gloo group of this TP index's rank in every group of the domain (``groups`` ranks), over the domain's
        store (collective over the domain)."""
        import torch.distributed as dist

        from ...ops.comm.shared_ep_domain import _gloo_group

        store = getattr(self.shared.domain, "_store", None)
        if store is None:
            raise ValueError(
                "[musespark_open] h1 dual: needs the shared-EP rendezvous domain (separate TEP servers)"
            )
        prefix = dist.PrefixStore(f"h1dual/r{self.gr}", store)
        return _gloo_group(prefix, self.group, self.groups, timedelta(seconds=1800))

    def agree(self, scheduled_requests, tokens_per_request: int) -> None:
        """Pre-forward hook: this step's mode on every rank of the domain, and the graph floor it implies."""
        from tensorrt_llm._torch.pyexecutor import pre_forward_hooks

        if pre_forward_hooks.warming():
            return
        t0 = time.perf_counter()
        if not self.cap:
            tok = max(int(tokens_per_request), 1)
            self.cap = self.cap_rows // tok
            if self.cap < 1:
                raise ValueError(
                    f"[musespark_open] h1 dual: H1 GROUP_ROWS {self.cap_rows} holds no request of {tok} "
                    "tokens"
                )
            logger.info(
                f"[musespark_open] h1 dual: H1 chain on steps of <= {self.cap} requests per group "
                f"({self.cap_rows} rows at {tok} tokens per request); shared_ep above, graphs padded to >= "
                f"{self.cap + 1} there"
            )
        own = len(getattr(scheduled_requests, "generation_requests", None) or ())
        if getattr(scheduled_requests, "context_requests", None):
            own = LOCAL  # a context step runs no domain chain on this group: none runs on any group
        self._buf[0] = own
        self._allreduce_max()
        top = int(self._buf[0])
        self.local = top >= LOCAL
        self.h1 = not self.local and top <= self.cap
        if self.local:
            pre_forward_hooks.set_graph_min_batch(pre_forward_hooks.EAGER)
        else:
            pre_forward_hooks.set_graph_min_batch(0 if self.h1 else self.cap + 1)
        self.steps[2 if self.local else 0 if self.h1 else 1] += 1
        self.agreements += 1
        self.host_s += time.perf_counter() - t0
        if self._log_every and self.agreements % self._log_every == 0:
            n = self.agreements
            logger.info(
                f"[musespark_open] h1 dual: group {self.group} r{self.gr}: {n} steps, h1 {self.steps[0]} "
                f"({self.steps[0] / n:.3f}), shared_ep {self.steps[1]}, local {self.steps[2]}, agreement {1e6 * self.host_s / n:.0f} "
                "us/step on the host"
            )

    def _allreduce_max(self) -> None:
        import torch.distributed as dist

        opts = dist.AllreduceOptions()
        opts.reduceOp = dist.ReduceOp.MAX
        self._pg.allreduce([self._buf], opts).wait()

    def serves_h1(self, rows: int) -> bool:
        """Which chain a decode call of ``rows`` rows takes on this step."""
        from tensorrt_llm._torch.pyexecutor import pre_forward_hooks

        if (
            self.h1 is None
            or pre_forward_hooks.warming()
            or torch.cuda.is_current_stream_capturing()
        ):
            return rows <= self.cap_rows
        return self.h1

    def local_step(self) -> bool:
        """This step runs the group's own TEP8 MoE on every call (no domain chain on any group)."""
        from tensorrt_llm._torch.pyexecutor import pre_forward_hooks

        return (
            self.local
            and self.h1 is not None
            and not pre_forward_hooks.warming()
            and not torch.cuda.is_current_stream_capturing()
        )


STATE: Optional[DualMode] = None
