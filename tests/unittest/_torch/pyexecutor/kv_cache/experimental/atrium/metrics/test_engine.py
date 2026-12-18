"""StepMeter (metrics/engine.py): per-step accounting of an engine rank, aggregated per second."""
import glob
from types import SimpleNamespace as NS

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics import codec, engine as E, schema as S
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics.recorder import Recorder

pytestmark = pytest.mark.usefixtures("metrics_reset")


def _rows(d, table):
    out = []
    for f in glob.glob(f"{d}/*.atm"):
        for kind, h, pl in codec.read_chunks(f):
            if kind == codec.KIND_TABLE and h["tb"] == table:
                c = codec.decode_payload(h, pl)
                out += [dict(zip(c, vals)) for vals in zip(*c.values())]
    return out


def _states(tok, req):
    return [NS(num_active_tokens=a, num_active_requests=b) for a, b in zip(tok, req)]


def test_ctx_seconds_busy_dummy_balance_and_why(tmp_path):
    rec = Recorder(level=1, out_dir=str(tmp_path), start_thread=False)
    ex = NS(_latest_prev_device_step_time_ms=8.0, model_engine=NS(iter_states={"num_ctx_tokens": 8192,
                                                                               "num_generation_tokens": 0}))
    m = E.attach(rec, "ctx", ex, dist_rank=0)
    m.bind(rec.dev_id("ctx0.0", "gpu", "ctx", 0), rec.dev_id("ctx0", "server", "ctx", 0))
    reqs = {1: NS(state="ready", ready_t=99.0, t0=98.0), 2: NS(state="landing", t0=99.0),
            3: NS(state="queued", queued_t=95.0, t0=95.0), 4: NS(state="asked", t0=99.5)}
    t = 100.0
    m.step(t, _states([8000, 8000, 8000, 8000], [2, 2, 2, 2]))  # first marker: nothing closed yet
    for k in range(10):  # second 100: 10 steps of 0.05 s; every other one with a real 4096-token chunk
        if k == 3:
            m.gate(t, [1, 2, 3, 4], {2, 3, 4}, reqs, aged_s=2.0)  # 1 passes but gets no chunk this step
        if k % 2 == 0:
            m.chunk(NS(context_chunk_size=4096, py_request_id=7))
        m.hook_s += 1e-4
        t += 0.05
        m.step(t, _states([16000, 0, 0, 0], [3, 0, 0, 0]))
    t = 101.2
    m.step(t, _states([16000, 0, 0, 0], [3, 0, 0, 0]))  # rolls second 100 over
    m.flush()
    rec.close()
    rows = sorted(_rows(tmp_path, "step_sec"), key=lambda r: r["t"])
    r = rows[0]
    assert r["steps"] == 10 and r["busy_steps"] == 5 and r["dummy_steps"] == 5
    assert abs(r["real_tok"] - 5 * 4096) < 1e-6 and abs(r["sched_tok"] - 10 * 8192) < 1e-6
    assert abs(r["host_s"] - 0.5) < 1e-6 and abs(r["busy_s"] - 0.25) < 1e-6 and abs(r["dev_s"] - 0.08) < 1e-6
    assert abs(r["hook_s"] - 1e-3) < 1e-9 and r["passes"] == 1 and r["queue_n"] == 1
    assert abs(r["dep_tok_bal"] - 4.0) < 1e-9  # one rank of four holds all active tokens
    why = {(w["why"]): w["n"] for w in _rows(tmp_path, "why_sec")}
    assert why == {S.WHY_NOT_LANDED: 1, S.WHY_AGED_WAIT: 1, S.WHY_PLAN_PENDING: 1, S.WHY_SCHED_BUDGET: 1}


def test_gen_first_token_and_decode(tmp_path):
    rec = Recorder(level=1, out_dir=str(tmp_path), start_thread=False)
    m = E.attach(rec, "gen", NS(), dist_rank=1)
    m.bind(rec.dev_id("gen5.1", "gpu", "gen", 5), rec.dev_id("gen5", "server", "gen", 5))
    req = NS(py_decoding_iter=0, py_disaggregated_params=NS(disagg_request_id="r9"), prompt_len=1000,
             py_total_draft_tokens=0, py_total_accepted_draft_tokens=0, get_num_tokens=lambda beam: 1000)
    m.fetched(10.0, [req, NS(is_attention_dp_dummy=True)])
    m.watch(req, "r9")
    m.step(10.0, _states([0, 1000], [0, 1]))
    m.step(10.02, _states([0, 1000], [0, 1]))  # not decoded yet
    req.py_decoding_iter = 1
    m.step(10.04, _states([0, 1000], [0, 1]))  # its first token
    req.py_decoding_iter, req.py_total_draft_tokens, req.py_total_accepted_draft_tokens = 100, 300, 210
    req.get_num_tokens = lambda beam: 1000 + 320
    m.decode_end(12.0, req, "r9")
    rec.close()
    st = {(r["stage"], r["req"]): r["t"] for r in _rows(tmp_path, "stage")}
    assert (st[(S.ST_GEN_FETCHED, "r9")] == pytest.approx(10.0e9)
            and st[(S.ST_FIRST_TOKEN, "r9")] == pytest.approx(10.04e9))
    d = _rows(tmp_path, "decode")[0]
    assert (d["gen_tokens"], d["steps"], d["drafted"], d["accepted"]) == (320, 100, 300, 210)
    assert d["finish"] == -1 and d["tool_call"] == -1  # a request without the predicates / token access: unknown


def test_decode_end_finish_reason_and_tool_call(tmp_path, monkeypatch):
    """Decode end records why the request stopped (FinishReason via the bindings' predicates, end id vs stop words by
    the last output token) and whether its output contains a tool-call marker's token ids."""
    monkeypatch.setattr(E, "_MARKERS", None)
    monkeypatch.setenv("ATRIUM_TOOL_CALL_IDS", "7,8,9;42")
    rec = Recorder(level=1, out_dir=str(tmp_path), start_thread=False)
    m = E.attach(rec, "gen", NS(), dist_rank=0)
    m.bind(rec.dev_id("gen1.0", "gpu", "gen", 1), rec.dev_id("gen1", "server", "gen", 1))
    prompt = [1] * 50

    def req(rid, out, **kw):
        toks = prompt + out
        flags = dict(is_finished=True, is_finished_due_to_length=False, is_finished_due_to_cancellation=False,
                     is_finished_without_error=True)
        flags.update(kw)
        return NS(py_disaggregated_params=NS(disagg_request_id=rid), prompt_len=50, py_decoding_iter=len(out),
                  py_total_draft_tokens=0, py_total_accepted_draft_tokens=0, py_end_id=2,
                  get_num_tokens=lambda beam: len(toks), get_tokens_range=lambda beam, a, b: toks[a:b], **flags)

    m.decode_end(1.0, req("eos", [5, 7, 8, 9, 6, 2]), "eos")  # tool call, then the end id
    m.decode_end(1.1, req("stop", [5, 7, 8, 6, 200008]), "stop")  # a stop word, no complete marker
    m.decode_end(1.2, req("len", [42, 5], is_finished_due_to_length=True), "len")
    m.decode_end(1.3, req("cancel", [5], is_finished_due_to_cancellation=True, is_finished_without_error=False),
                 "cancel")
    rec.close()
    got = {d["req"]: (d["finish"], d["tool_call"]) for d in _rows(tmp_path, "decode")}
    assert got == {"eos": (S.FINISH_END_ID, 1), "stop": (S.FINISH_STOP_WORDS, 0), "len": (S.FINISH_LENGTH, 1),
                   "cancel": (S.FINISH_CANCELLED, 0)}
    assert E.tool_call_of([1, 2, 3], []) == -1 and E.tool_call_of(None, [(1,)]) == -1


def test_unbound_meter_records_nothing(tmp_path):
    rec = Recorder(level=1, out_dir=str(tmp_path), start_thread=False)
    m = E.attach(rec, "ctx")
    for k in range(30):
        m.step(100.0 + 0.1 * k)
    rec.close()
    assert not _rows(tmp_path, "step_sec")
    assert E.attach(None, "ctx") is None


def test_gen_busy_counts_decoding_requests_not_waiting_hand_offs(tmp_path):
    """A gen rank whose only active requests wait for their KV (hand-offs not landed) runs dummy steps: with the
    decoding count from the connector, its busy / dummy split and reqs do not count them (num_active_requests does)."""
    rec = Recorder(level=1, out_dir=str(tmp_path), start_thread=False)
    m = E.attach(rec, "gen", NS(), dist_rank=0)
    m.bind(rec.dev_id("gen1.0", "gpu", "gen", 1), rec.dev_id("gen1", "server", "gen", 1))
    t = 200.0
    m.step(t, _states([0], [5]), 0)
    for k in range(10):  # 5 requests active, none decoding for 6 steps, then 2 decoding
        t += 0.05
        m.step(t, _states([0], [5]), 0 if k < 6 else 2)
    m.step(201.2, _states([0], [5]), 2)
    m.flush()
    rec.close()
    r = sorted(_rows(tmp_path, "step_sec"), key=lambda r: r["t"])[0]
    assert r["steps"] == 10 and r["dummy_steps"] == 6 and r["busy_steps"] == 4
    assert abs(r["reqs"] - 8) < 1e-9 and abs(r["real_tok"] - 8) < 1e-9


def test_shutdown_flushes_the_last_partial_second(tmp_path):
    """The connector's shutdown writes the meter's second in progress (it was lost before)."""
    from types import SimpleNamespace as NS

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector as C

    rec = Recorder(level=1, out_dir=str(tmp_path), start_thread=False)
    m = E.attach(rec, "ctx", NS(), dist_rank=0)
    m.bind(1, 2)
    for k in range(5):
        m.step(100.0 + 0.1 * k)  # all within one second: nothing emitted yet
    calls = []
    rank = NS(_mx_steps=C._SafeMeter(m), stop=lambda: calls.append("stop"),
              ch=NS(close=lambda: calls.append("ch")), be=NS(close=lambda: calls.append("be")))
    old, C._active = C._active, rank
    try:
        C.shutdown()
    finally:
        C._active = old
    rec.close()
    assert calls == ["stop", "ch", "be"]
    assert len(_rows(tmp_path, "step_sec")) == 1
