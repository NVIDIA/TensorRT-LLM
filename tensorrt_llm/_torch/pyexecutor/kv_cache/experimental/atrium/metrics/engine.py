# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executor-side metrics of an engine rank: what every lockstep step did, why first chunks waited, the engine's own
KV view, and the request stages only the executor sees (gen: taken in, first token, decode end with draft
acceptance; ctx: pages released after the hand-off).

The engine adapter (atrium/adapters/trtllm) owns one ``StepMeter`` per rank (``attach``; None when metrics are off)
and calls it from the hooks it already runs on the executor thread:

    on_rank_states (once per executor iteration)  -> meter.step(now, all_rank_states, decoding)
    before_commit (a context chunk of this step)  -> meter.chunk(_Chunk(request id, tokens))
    the first-chunk gate (per scheduler pass)     -> meter.gate(now, rids, held, requests, aged_s)
    on_ctx_pass (the engine scheduler's reasons)  -> meter.why(reason, n)
    any atrium hook on the executor thread        -> meter.hook_s += seconds
    the pool thread's free-bytes report           -> meter.kv(used_bytes, capacity_bytes)
    gen: requests taken in / KV received / freed  -> meter.fetched(now, requests), meter.watch(request, ref),
                                                     meter.decode_end(now, request, ref)
    ctx: a finished request's pages freed         -> meter.released(now, ref)

Per step it does a few additions (no allocation beyond small tuples); once per second it appends one ``step_sec``
row and the ``why_sec`` rows of that second. The engine's per-step device time and scheduled token count are read
from the executor when it keeps them (TensorRT-LLM: ``_latest_prev_device_step_time_ms`` with iteration logs or
stats on; ``model_engine.iter_states``); without them those columns stay NaN.
"""
from . import schema as S

NAN = float("nan")


def attach(rec, role, executor=None, dist_rank=0):
    """A StepMeter for one rank, or None when metrics are off (rec is None); ``bind`` names its devices later."""
    if rec is None:
        return None
    return StepMeter(rec, -1, -1, role, executor, dist_rank)


class StepMeter:
    def __init__(self, rec, dev, server, role, executor=None, dist_rank=0):
        self.rec = rec
        self.dev = dev
        self.server = server
        self.role = S.ROLE_CTX if role == "ctx" else S.ROLE_GEN
        self.ex = executor
        self.dist_rank = int(dist_rank or 0)
        self.hook_s = 0.0  # atrium executor-hook seconds since the last step (the adapter adds to it)
        self._t_last = None
        self._sec = None
        self._acc = None
        self._why = {}  # (dev, reason) -> request-passes this second
        self._chunk_tok = 0.0
        self._chunks = 0
        self._chunked = set()
        self._passed = ()
        self._queue = (0, NAN)
        self._kv = (NAN, NAN)
        self._watch = {}  # gen: ref -> request awaiting its first token
        self._new_acc()
        if self.role == S.ROLE_GEN and executor is not None:
            tool_call_markers()  # at start-up: the tokenizer load must not land on the executor's first decode end

    # ------------------------------------------------------------------------------------------ executor thread
    def _new_acc(self):
        # steps, host_s, dev_s, dev_n, busy_s, busy_steps, dummy_steps, real_tok, sched_tok, reqs, hook_s, max_step_s,
        # passes, n_ranks, dep_tok_bal sum, dep_req_bal sum, dep_n
        self._acc = [0, 0.0, 0.0, 0, 0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0]

    def chunk(self, request):
        """A real (not dummy) context chunk of this step: its tokens."""
        n = getattr(request, "context_chunk_size", 0) or 0
        self._chunk_tok += n
        self._chunks += 1
        self._chunked.add(getattr(request, "py_request_id", None))

    def step(self, now, all_rank_states=None, decoding=None):
        """Once per executor iteration (before the next step's scheduling): closes the step that just ran.
        ``decoding`` (gen): this rank's requests in generation (the caller counts them); without it the rank state's
        active requests, which also count hand-offs still waiting for their KV (a rank that only waits for transfers
        would look busy)."""
        t_last, self._t_last = self._t_last, now
        sec = int(now)
        if self._sec is None:
            self._sec = sec
        elif sec != self._sec:
            self._emit(self._sec)
            self._sec = sec
        if t_last is None:
            self._chunk_tok, self._chunks, self._chunked = 0.0, 0, set()
            return
        dt = now - t_last
        a = self._acc
        ex = self.ex
        sched = NAN
        dev_ms = None
        if ex is not None:
            dev_ms = getattr(ex, "_latest_prev_device_step_time_ms", None)
            st = getattr(getattr(ex, "model_engine", None), "iter_states", None)
            if st:
                sched = float(st.get("num_ctx_tokens", 0) or 0) + float(st.get("num_generation_tokens", 0) or 0)
        states = all_rank_states
        if self.role == S.ROLE_CTX:
            real, reqs = self._chunk_tok, self._chunks
        else:  # gen: this rank's decoding requests (one token each, plus accepted drafts)
            if decoding is not None:
                reqs = float(decoding)
            else:
                own = states[self.dist_rank] if states and self.dist_rank < len(states) else None
                reqs = float(getattr(own, "num_active_requests", 0) or 0) if own is not None else 0.0
            real = reqs
        a[0] += 1
        a[1] += dt
        if dev_ms is not None and dev_ms == dev_ms:
            a[2] += dev_ms / 1e3
            a[3] += 1
        if real > 0:
            a[4] += dt
            a[5] += 1
        else:
            a[6] += 1
        a[7] += real
        if sched == sched:
            a[8] += sched
        a[9] += reqs
        a[10] += self.hook_s
        self.hook_s = 0.0
        if dt > a[11]:
            a[11] = dt
        if states:
            a[13] = len(states)
            if self.dist_rank == 0:
                n = len(states)
                tok = [float(getattr(x, "num_active_tokens", 0) or 0) for x in states]
                rq = [float(getattr(x, "num_active_requests", 0) or 0) for x in states]
                st_, sr = sum(tok), sum(rq)
                if st_ > 0:
                    a[14] += max(tok) * n / st_
                if sr > 0:
                    a[15] += max(rq) * n / sr
                a[16] += 1
        if self._passed:
            held = sum(1 for r in self._passed if r not in self._chunked)
            if held:
                self._count(self.dev, S.WHY_SCHED_BUDGET, held)
            self._passed = ()
        self._chunk_tok, self._chunks, self._chunked = 0.0, 0, set()
        if self._watch:
            self._first_tokens(now)

    def gate(self, now, rids, held, requests, aged_s=NAN):
        """One scheduler pass of the first-chunk gate: `rids` candidates, `held` the ones kept back, `requests` the
        adapter's per-request state (``state``: new | asked | queued | landing | ready, ``queued_t``, ``ready_t``,
        ``t0``). Counts the held ones by reason; the passed ones are checked against this step's chunks."""
        self._acc[12] += 1
        oldest = NAN
        q = 0
        for r in rids:
            st = requests.get(r)  # nosec B113
            if st is None:
                continue
            if r in held:
                s = st.state
                if s in ("new", "asked"):
                    why = S.WHY_PLAN_PENDING
                elif s == "landing":
                    why = S.WHY_NOT_LANDED
                elif s == "queued":
                    why = S.WHY_AGED_WAIT if aged_s == aged_s and now - st.queued_t > aged_s else S.WHY_LANDING_BUDGET
                else:
                    why = S.WHY_NOT_LANDED
                self._count(self.dev, why, 1)
            else:
                q += 1
                w = now - (getattr(st, "ready_t", 0.0) or getattr(st, "t0", now))
                if not (w <= oldest):
                    oldest = w
        self._queue = (q, oldest)
        self._passed = tuple(r for r in rids if r not in held)

    def why(self, reason, n=1):
        """A reason counted outside the gate: the engine scheduler's own (on_ctx_pass: sched_tokens / sched_pages /
        sched_other)."""
        self._count(self.dev, reason, n)

    def _count(self, dev, reason, n):
        k = (dev, reason)
        self._why[k] = self._why.get(k, 0) + n

    def kv(self, used, cap):
        """The engine's own view of its KV pool (bytes in use incl. reusable pages it can evict, capacity)."""
        self._kv = (used, cap)

    def bind(self, dev, server):
        """The rank's device and its server's device (known once the service assigned the rank its location; seconds
        before that are not recorded)."""
        self.dev, self.server = dev, server

    def _emit(self, sec):
        a = self._acc
        rec = self.rec
        if self.dev is None or self.dev < 0:
            self._why = {}
            self._new_acc()
            return
        dn = a[16]
        rec._bufs[S.T_STEP_SEC].append((
            float(sec), self.dev, self.server, self.role, a[13], a[0], a[1], a[2] if a[3] else NAN, a[3], a[4],
            a[5], a[6], a[7], a[8] if a[8] else NAN, a[9], a[10], a[11], a[12], self._queue[0], self._queue[1],
            self._kv[0], self._kv[1], a[14] / dn if dn else NAN, a[15] / dn if dn else NAN))
        for (dev, why), n in self._why.items():
            rec.why(float(sec), dev, why, n)
        self._why = {}
        self._new_acc()

    def flush(self):
        """Emit the second in progress (the adapter calls it when the executor shuts down)."""
        if self._sec is not None and self._acc[0]:
            self._emit(self._sec)

    # ------------------------------------------------------------------------------------------ request stages
    def fetched(self, now, requests):
        """gen: requests the executor took in this iteration (their KV transfer starts)."""
        for r in requests:
            ref = _ref(r)
            if ref is not None:
                self.rec.stage(now, ref, S.ST_GEN_FETCHED, self.dev)

    def watch(self, request, ref):
        """gen: the request's KV arrived; its first decoded token is stamped at the step that produced it."""
        self._watch[ref] = request
        if len(self._watch) > 4096:  # requests that never decode must not accumulate
            self._watch.pop(next(iter(self._watch)))

    def _first_tokens(self, now):
        done = [ref for ref, r in self._watch.items() if (getattr(r, "py_decoding_iter", 0) or 0) >= 1]
        for ref in done:
            del self._watch[ref]
            self.rec.stage(now, ref, S.ST_FIRST_TOKEN, self.dev)

    def decode_end(self, now, request, ref):
        """gen: a finished request: tokens generated, decode steps, draft tokens proposed / accepted (DFlash), why it
        stopped (schema.FINISHES) and whether its output opened a tool call (``tool_call_markers``)."""
        self._watch.pop(ref, None)
        try:
            steps = int(getattr(request, "py_decoding_iter", 0) or 0)
            drafted = int(getattr(request, "py_total_draft_tokens", 0) or 0)
            accepted = int(getattr(request, "py_total_accepted_draft_tokens", 0) or 0)
            prompt = int(getattr(request, "prompt_len", 0) or 0)
            total = request.get_num_tokens(0) if hasattr(request, "get_num_tokens") else 0
            gen = max(int(total) - prompt, 0) if total else -1
        except Exception:  # noqa: BLE001 - a diagnostic must not fail the executor
            return
        out = None
        try:
            if gen > 0 and hasattr(request, "get_tokens_range"):
                out = list(request.get_tokens_range(0, prompt, prompt + gen))  # the output only: prompts run to 1M
        except Exception:  # noqa: BLE001
            out = None
        self.rec.decode(now, ref, self.dev, gen, steps, drafted, accepted, finish_of(request, out),
                        tool_call_of(out, tool_call_markers()))

    def released(self, now, ref):
        """ctx: the request's pages were freed after the hand-off."""
        self.rec.stage(now, ref, S.ST_RELEASED, self.dev)


def finish_of(request, out=None):
    """Why a finished request stopped (schema.FINISHES index; beam 0). The bindings expose the reasons only as
    predicates: length / cancelled / 'without error' (end id, stop words or length); end id vs stop words by the last
    output token. -1 when unknown."""
    try:
        if not hasattr(request, "is_finished_without_error"):
            return -1
        if not getattr(request, "is_finished", True):
            return S.FINISH_NOT_FINISHED
        if getattr(request, "is_finished_due_to_length", False):
            return S.FINISH_LENGTH
        if getattr(request, "is_finished_due_to_cancellation", False):
            return S.FINISH_CANCELLED
        if getattr(request, "is_finished_without_error", False):
            end = getattr(request, "py_end_id", None)
            if out and end is not None and int(out[-1]) == int(end):
                return S.FINISH_END_ID
            return S.FINISH_STOP_WORDS if out else -1
        return S.FINISH_TIMED_OUT
    except Exception:  # noqa: BLE001
        return -1


_MARKERS = None


def tool_call_markers():
    """Token id sequences that open a tool call in the model's output, found once per process:
    ``ATRIUM_TOOL_CALL_IDS`` ("id,id;id": sequences split by ';'), else the model tokenizer's encoding of each
    ``ATRIUM_TOOL_CALL_TEXT`` marker ('|'-separated; default musespark_open's ``<atem:function_calls>``) with
    ``ATRIUM_TOKENIZER`` (default /model/tokenizer.json). Empty when neither works (tool_call is then -1)."""
    global _MARKERS
    if _MARKERS is not None:
        return _MARKERS
    import os

    seqs = []
    raw = os.environ.get("ATRIUM_TOOL_CALL_IDS", "").strip()
    try:
        if raw:
            seqs = [tuple(int(x) for x in part.split(",") if x.strip()) for part in raw.split(";") if part.strip()]
        else:
            path = os.environ.get("ATRIUM_TOKENIZER", "/model/tokenizer.json")
            if os.path.exists(path):
                from tokenizers import Tokenizer

                tok = Tokenizer.from_file(path)
                texts = os.environ.get("ATRIUM_TOOL_CALL_TEXT", "<atem:function_calls>").split("|")
                seqs = [tuple(tok.encode(t, add_special_tokens=False).ids) for t in texts if t]
    except Exception:  # noqa: BLE001
        seqs = []
    _MARKERS = [q for q in seqs if q]
    return _MARKERS


def tool_call_of(out, markers):
    """1 when the output token ids contain one of the marker sequences, 0 when not, -1 when unknown."""
    if not markers or out is None:
        return -1
    for q in markers:
        n = len(q)
        first = q[0]
        for i, x in enumerate(out):
            if x == first and tuple(out[i:i + n]) == q:
                return 1
    return 0


def _ref(request):
    params = getattr(request, "py_disaggregated_params", None)
    rid = getattr(params, "disagg_request_id", None) if params is not None else None
    if rid is None:
        rid = getattr(request, "py_request_id", None)
    if rid is None or any(getattr(request, n, False) is True for n in ("is_attention_dp_dummy", "is_dummy")):
        return None
    return str(rid)


def server_of(role, node, dist_rank, gpus_per_node=4):
    """The lockstep server a rank belongs to, named by its rank 0's node (ranks of a server on consecutive nodes)."""
    return f"{role}{int(node) - int(dist_rank) // max(int(gpus_per_node), 1)}"


__all__ = ["StepMeter", "attach", "server_of"]
