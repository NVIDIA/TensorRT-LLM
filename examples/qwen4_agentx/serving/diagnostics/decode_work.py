# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU proof of a D-worker observer. No launcher, patches, threads, device reads, or network.

One same-boot TP1 worker; the caller wraps submit, actual dispatch, sampler binding and consume.
All private joins are bounded in RAM; only counters and normalized signatures leave the reducer.
A failed hook invalidates the witness. Never use this module to time a deployed service.
"""

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256


class Incomplete(ValueError):
    pass


def need(condition, why):
    if not condition:
        raise Incomplete(why)


def small(x, lo=0, hi=2**64 - 1):
    return type(x) is int and lo <= x <= hi


def digest(x):
    return sha256(
        json.dumps(
            x, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def only_gen(batch):
    need(
        not batch.context_requests
        and not batch.encoder_requests
        and not batch.is_attention_dp_phase_idle,
        "not pure D",
    )
    reqs = batch.generation_requests
    need(0 < len(reqs) <= 16, "outside fixed load")
    return reqs


@dataclass
class Step:
    epoch: int
    original: dict
    input_shape: int = 0
    slots: list = field(
        default_factory=list
    )  # (explicit run ID or None for a real graph dummy, prepared token rows)
    route: tuple = ()
    t_issue: int = 0
    t_consume: int = 0
    updated: dict = field(default_factory=dict)


class DWork:
    """Prototype is strict by design. Never return a partial classification after an exception."""

    def __init__(self, get_scope, get_id, done, acceptance, clock_scope, clock=time.monotonic_ns):
        need(
            type(clock_scope) is tuple
            and len(clock_scope) == 4
            and all(type(v) is str and 0 < len(v) <= 96 for v in clock_scope),
            "need run, arm, boot and monotonic namespace",
        )
        self.clock_scope = clock_scope
        need(acceptance in ("natural", "forced-integer-2"), "separate acceptance contracts")
        self.scope, self.ident, self.done = get_scope, get_id, done
        self.acceptance, self.clock = acceptance, clock
        self.steps, self.pending, self.bindings, self.completed = [], {}, {}, {}
        self.row_budget, self.last_ns = 0, 0
        self.active = self.to_bind = None
        self.invalid = False

    def _stamp(self):
        t = self.clock()
        need(small(t) and t >= self.last_ns, "clock changed")
        self.last_ns = t
        return t

    def real(self, req):
        need(
            not req.is_dummy and not req.is_attention_dp_dummy and not req.is_cuda_graph_dummy,
            "non-user request",
        )
        need(self.scope(req.py_disaggregated_params) == "run", "process-scoped request")
        rid, local = self.ident(req), req.py_request_id
        need(small(rid) and small(local), "missing integer identity")
        return rid

    def start(self, epoch, batch):
        need(
            self.active is None and self.to_bind is None and len(self.pending) <= 1,
            "forward ordering",
        )
        need(
            len(self.steps) < 4096
            and small(epoch)
            and (not self.steps or epoch > self.steps[-1].epoch),
            "issue limit or epoch reuse",
        )
        reqs = only_gen(batch)
        by_id = {self.real(r): r for r in reqs}
        need(len(by_id) == len(reqs) == len({r.py_request_id for r in reqs}), "repeated real row")
        for rid, r in by_id.items():
            need(
                r.state != self.done and rid not in self.completed, "already complete at scheduling"
            )
            old = self.bindings.setdefault(rid, (r.py_request_id, id(r)))
            need(
                old == (r.py_request_id, id(r)) and len(self.bindings) <= 69,
                "stale or reused identity",
            )
        self.active = (Step(epoch, by_id), batch)

    def prepared(self, batch, prepared_inputs):
        step, _ = self.active
        need(not step.slots, "duplicate prepared input")
        registry, multiplicity = {}, Counter()
        for r in only_gen(batch):
            local = r.py_request_id
            need(type(local) is int, "invalid local id")
            if r.is_cuda_graph_dummy:
                need(
                    r.is_dummy
                    and not r.is_attention_dp_dummy
                    and local not in {a.py_request_id for a in step.original.values()},
                    "ambiguous padding row",
                )
                rid = None
            else:
                rid = self.real(r)
                need(step.original.get(rid) is r, "preparer not running the scheduled request")
            need(
                local not in registry or (rid is None and registry[local] is r),
                "nonunique local row",
            )
            registry[local] = r
            multiplicity[local] += 1
        spec = prepared_inputs["spec_metadata"]
        ids, lengths = spec.request_ids, spec.seq_lens
        need(
            type(ids) in (list, tuple)
            and type(lengths) in (list, tuple)
            and 0 < len(ids) == len(lengths) <= 16,
            "host lengths unavailable",
        )
        need(
            all(type(v) is int for v in ids) and Counter(ids) == multiplicity,
            "stale or incomplete packed IDs",
        )
        need(all(small(v, 1, 4) for v in lengths), "unsupported MTP width")
        step.slots = [
            (None if registry[k].is_cuda_graph_dummy else self.real(registry[k]), n)
            for k, n in zip(ids, lengths)
        ]
        known = [rid for rid, _ in step.slots if rid is not None]
        need(
            len(known) == len(step.original) and set(known) == set(step.original),
            "missing real input rows",
        )
        shape = tuple(prepared_inputs["input_ids"].shape)
        need(
            shape == (sum(lengths),) and small(shape[0], 1, 64),
            "extra token padding or inconsistent shape",
        )
        step.input_shape = shape[0]

    def dispatched(self, inputs, key, graph_rows=None):
        """Call only after a successful replay return, or successful eager run_model in the non-breakable path."""
        step, _ = self.active
        need(
            not step.route
            and step.slots
            and tuple(inputs["input_ids"].shape) == (step.input_shape,),
            "missing, repeated or resized dispatch",
        )
        if key is None:
            need(graph_rows is None, "not an eager call")
            step.route = ("eager",)
        else:
            need(
                graph_rows == step.input_shape
                and len(step.slots) == key.batch_size
                and key.draft_len == 3,
                "replay or graph shape mismatch",
            )
            need(
                not key.num_contexts
                and not key.num_encoder_tokens
                and not key.context_query_len
                and key.ragged_verify_bucket is None
                and not key.variants
                and key.peft_cache_data_type is None
                and not key.use_lora_graph,
                "unsupported graph variant",
            )
            need(
                key.sample_type.name in ("FULL", "FAST") and not key.temperature_only,
                "unsupported sampling graph",
            )
            step.route = (
                "replay",
                key.batch_size,
                key.draft_len,
                bool(key.short_seq_len_mode),
                bool(key.is_all_greedy_sample),
                key.sample_type.name,
            )
        step.t_issue = self._stamp()

    def forward_returned(self, outputs):
        step, batch = self.active
        need(outputs is not None and step.route and step.input_shape, "forward did not complete")
        self.row_budget += step.input_shape
        need(self.row_budget <= 262144, "row observation capacity")
        self.steps.append(step)
        self.active, self.to_bind = None, (step, batch, outputs)

    def sampled(self, batch, outputs, state):
        step, old_batch, old_outputs = self.to_bind
        need(
            old_batch is batch
            and old_outputs is outputs
            and state is not None
            and id(state) not in self.pending,
            "wrong output or reused sampling state",
        )
        ids = [self.real(r) for r in state.requests]
        need(
            len(ids) == len(set(ids))
            and set(ids) == set(step.original)
            and all(step.original[k] is r for k, r in zip(ids, state.requests)),
            "sampler dropped or added a row",
        )
        self.pending[id(state)] = (state, step)
        self.to_bind = None
        need(len(self.pending) <= 2, "too many in-flight states")

    def update(self, state, original):
        """The real SpecSampler already synchronizes before reading results. No additional device operation."""
        rec = self.pending.get(id(state))
        need(rec is not None and rec[0] is state, "unbound update")
        _, step = rec
        ids = [self.real(r) for r in state.requests]
        need(
            len(ids) == len(set(ids))
            and set(ids) == set(step.original)
            and all(step.original[k] is r for k, r in zip(ids, state.requests)),
            "state mutated before update",
        )
        t = self._stamp()
        before = [
            (r.state == self.done, r.py_decoding_iter, r.get_num_tokens(0)) for r in state.requests
        ]
        val = original()  # exactly once, with the original sample state; exceptions propagate
        step.t_consume = self._stamp()
        for rid, r, (closed, it, seen) in zip(ids, state.requests, before):
            n = r.get_num_tokens(0) - seen
            if closed:
                prev = self.completed.get(rid)
                need(
                    prev
                    and prev[0] < step.epoch
                    and step.t_issue <= prev[1] <= t
                    and r.state == self.done
                    and n == 0
                    and r.py_decoding_iter == it,
                    "unexplained result discard",
                )
                step.updated[rid] = ("skipped_after_prior_finish", 0, 0, 0)
            else:
                a, d = r.py_num_accepted_draft_tokens, r.py_num_draft_tokens_verified
                need(
                    small(d, 0, 3)
                    and small(a, 0, d)
                    and 1 <= n <= 1 + a
                    and r.py_decoding_iter == it + 1,
                    "sampler accounting mismatch",
                )
                step.updated[rid] = ("applied", n, a, d)
                if r.state == self.done:
                    need(rid not in self.completed, "duplicate finish")
                    self.completed[rid] = (step.epoch, step.t_consume)
        step.original = dict.fromkeys(
            step.original
        )  # no request, GPU tensors or sample-state ownership after consume
        del self.pending[id(state)]
        return val

    def guarded(self, fn, *args):
        """For the CPU witness, a failing transition permanently prevents reduction."""
        need(not self.invalid, "invalid session")
        try:
            return fn(*args)
        except BaseException:
            self.invalid = True
            raise

    def reduce(self, roster):
        """roster: run ID -> closed, clock-scoped client and handoff record. Monotonic ns remain private."""
        need(
            not self.invalid
            and self.active is self.to_bind is None
            and not self.pending
            and self.steps,
            "incomplete observer",
        )
        need(
            set(roster) == set(self.bindings) == set(self.completed)
            and len({v[:2] for v in roster.values()}) == len(roster),
            "missing or foreign request",
        )
        need(
            all(v[2] == self.clock_scope for v in roster.values()),
            "worker and handoff clock scopes differ",
        )
        # The useful final update precedes client completion. Speculative work already issued before
        # that update may legitimately be consumed AFTER the client returns (even in the next burst).
        need(
            all(v[3] <= self.completed[k][1] <= v[4] for k, v in roster.items()),
            "request finish outside joined client window",
        )
        waves = {}
        for s in self.steps:
            need(
                s.t_issue <= s.t_consume and set(s.updated) == set(s.original),
                "missing disposition",
            )
            need(
                all(
                    roster[rid][3] <= s.t_issue <= roster[rid][4] and roster[rid][5] <= s.t_issue
                    for rid in s.original
                ),
                "submission precedes send-ready or outside client interval",
            )
            tags = {roster[rid][0] for rid in s.original}
            need(len(tags) == 1, "mixed bursts share a forward: dummy rows cannot be apportioned")
            name = tags.pop()
            counts, events = waves.setdefault(name, (Counter(), []))
            counts[s.route[0] + "_forwards"] += 1
            normalized = []
            for rid, w in s.slots:
                counts["submitted_verifier_rows"] += w
                if rid is None:
                    counts["dummy_verifier_rows"] += w
                    normalized.append(("pad", w))
                    continue
                counts["real_verifier_rows"] += w
                tag, n, a, d = s.updated[rid]
                if tag == "skipped_after_prior_finish":
                    counts["already_complete_request_slots"] += 1
                    counts["already_complete_verifier_rows"] += w
                else:
                    counts["appended_tokens"] += n
                    counts["sampler_verified_drafts"] += d
                    counts["sampler_accepted_drafts"] += a
                    counts["sampled_tokens_removed_by_stop"] += 1 + a - n
                normalized.append((roster[rid][1], w, tag, n, a, d))
            events.append((s.route, normalized))
        return {
            w: dict(sorted(c.items()), ordered_work_sha256=digest((self.acceptance, e)))
            for w, (c, e) in waves.items()
        }


def roster_for_burst(client, edges, scope):
    """Run when logs are closed. Client and ctx_send_ready use the same monotonic clock domain.

    The caller must separately audit all role logs, handoff bytes and full request retirement.
    This maps only the records selected for this burst; do not drop unclassified worker dispatches.
    """
    need(
        len(client) == len(edges) == 16 and type(scope) is tuple and len(scope) == 4 and all(scope),
        "incomplete c16 cohort or clock scope",
    )
    by_isl = {q["isl"]: q for q in client}
    need(len(by_isl) == 16 and all(small(s) for s in by_isl), "ambiguous client length")
    cohort = {(q["wave"], q["seat"]) for q in client}
    need(
        len({w for w, _ in cohort}) == 1 and {s for _, s in cohort} == set(range(1, 17)),
        "not a single complete offered burst",
    )
    need(
        max(q["start_ns"] for q in client) < min(q["end_ns"] for q in client),
        "not sixteen simultaneously in flight",
    )
    mapping = {}
    for e in edges:
        rid, q = e["request_id"], by_isl.get(e["prompt_tokens"])
        need(
            q is not None
            and q["scope"] == e["scope"] == scope
            and q["ok"] is True
            and e["side"] == "ctx"
            and e["event"] == "ctx_send_ready"
            and e["rank"] == 0
            and e["request_id_scope"] == "run",
            "wrong handoff scope",
        )
        need(
            small(rid)
            and rid not in mapping
            and small(e["monotonic_ns"])
            and q["start_ns"] <= e["monotonic_ns"] <= q["end_ns"],
            "nonunique handoff or clock mismatch",
        )
        mapping[rid] = (q["wave"], q["seat"], scope, q["start_ns"], q["end_ns"], e["monotonic_ns"])
    need({v[:2] for v in mapping.values()} == cohort, "incomplete transferred burst")
    return mapping
