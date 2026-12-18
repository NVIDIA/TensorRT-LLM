"""One stage name, one event (schema.STAGE_EVENTS): each writer stamps only its own kind's names, a ctx rank stamps
the prefill's launch, the host seeing it done and (through the service) its report each at its own event, and the
simulator's stamps keep the same order on its own clock."""
import os
import re
import sqlite3
import subprocess
import sys

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics import schema as S
from vendored import LAUNCHER_PATH  # noqa: E402

pytestmark = pytest.mark.usefixtures("metrics_reset")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# the modules that stamp stages, and the writer kind each one is
WRITERS = {"atrium/adapters/trtllm/executor.py": "rank", "atrium/adapters/trtllm/takeover.py": "rank",
           "atrium/metrics/engine.py": "rank", "atrium/metrics/sim_hooks.py": "rank",
           "atrium/metrics/core_hooks.py": "service", "atrium/metrics/perf.py": "perf"}


def test_every_stage_name_has_one_writer_and_one_event():
    assert not set(S.STAGE_EVENTS) & set(S.RETIRED_STAGES)
    assert set(S.STAGE_EVENTS) | set(S.RETIRED_STAGES) == set(S.STAGES)
    assert all(w in ("rank", "service", "perf") and text for w, text in S.STAGE_EVENTS.values())
    seen = {}
    for path, kind in WRITERS.items():
        src = open(os.path.join(LAUNCHER_PATH, path)).read()
        pat = r"\(S\.ST_([A-Z_]+), \"" if kind == "perf" else r"\.stage\([^\n]*?\bM?S\.ST_([A-Z_]+)"
        names = [m.lower() for m in re.findall(pat, src)]
        assert names, path
        for n in names:
            assert n not in S.RETIRED_STAGES, (path, n)
            assert S.STAGE_EVENTS[n][0] == kind, (path, n, S.STAGE_EVENTS[n])
            seen.setdefault(n, set()).add(kind)
    assert all(len(k) == 1 for k in seen.values()), seen


def test_a_ctx_rank_stamps_the_launch_the_gpu_done_and_the_report_each_at_its_event(tmp_path):
    """The fake executor's events complete on their fourth poll. prefill_launched is stamped when the last chunk's
    forward is queued (before anything polls its event), prefill_gpu_done once, after the first poll that found it
    done and before the prefill report is sent, and the service's prefill_reported after that report."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium import metrics
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P
    from test_trtllm_flow import Deployment, toks

    rec = metrics.start(level=2, out_dir=str(tmp_path), start_thread=False)
    log = []
    try:
        d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
        r = d.ctx(0)
        be = r.be
        be.delay = 3
        o_stage, o_done, o_event, o_send = rec.stage, be.done, be.exec_event, r.ch.send

        def stage(t, req, st, *a, **k):
            log.append(("stamp", S.STAGES[st], req))
            return o_stage(t, req, st, *a, **k)

        def done(e):
            ok = o_done(e)
            log.append(("poll", e, ok))
            return ok

        def event():
            e = o_event()
            log.append(("event", e))
            return e

        def send(msg, *a, **k):
            log.append(("send", msg.get("t"), msg.get("req")))
            return o_send(msg, *a, **k)

        rec.stage, be.done, be.exec_event, r.ch.send = stage, done, event, send
        d.ctx_request(r, toks(77, 41), expect_gen=True, ref="q")
    finally:
        metrics.stop()
    at = {}
    for i, x in enumerate(log):
        if x[0] == "stamp" and x[2] == "q":
            assert x[1] not in S.RETIRED_STAGES, x
            at.setdefault(x[1], []).append(i)
    launch, = at["prefill_launched"]
    gpu_done, = at["prefill_gpu_done"]
    reported, = at["prefill_reported"]
    ev = next(x[1] for x in reversed(log[:launch]) if x[0] == "event")
    polls = [(i, x[2]) for i, x in enumerate(log) if x[0] == "poll" and x[1] == ev]
    assert polls and polls[0][0] > launch and [ok for _, ok in polls[:3]] == [False] * 3
    first_true = next(i for i, ok in polls if ok)
    sent = next(i for i, x in enumerate(log) if x[0] == "send" and x[1] == P.PREFILL)
    assert at["first_chunk_launched"][0] < launch < first_true < gpu_done < sent < reported


def test_the_simulator_stamps_the_same_order_on_its_clock(tmp_path):
    """The DEP fixture reference with metrics on: per request, the first chunk's launch <= the last chunk's launch <
    its step's end (prefill_gpu_done) <= the report the service handled; landed only for requests with loads, after
    their placement, and before any of them computes; the gen's decode end is the service's; U on every launched
    prefill."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics.export import export
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.sim.synth import FIXTURE_REFS

    env = dict(os.environ, ATRIUM_METRICS="2", ATRIUM_METRICS_DIR=str(tmp_path))
    subprocess.run([sys.executable, "-m", "atrium.sim.run"] + FIXTURE_REFS["dep"].split(), cwd=REPO, env=env,
                   check=True, capture_output=True)
    con = sqlite3.connect(export(str(tmp_path), write_csv=False, quiet=True))
    n, bad_order, landed_wrong, end_wrong, no_u = con.execute("""SELECT COUNT(*),
        SUM(NOT (t_first_chunk_launched <= t_prefill_launched AND t_prefill_launched < t_prefill_gpu_done
                 AND t_prefill_gpu_done <= t_prefill_reported)),
        SUM((t_landed IS NOT NULL AND NOT n_loads > 0) OR t_landed < t_place
            OR (n_loads > 0 AND t_first_chunk_launched IS NOT NULL AND t_landed IS NULL)),
        SUM(t_decode_done <> t_decode_reported OR t_end <> t_decode_done),
        SUM(t_prefill_launched IS NOT NULL AND u_tokens IS NULL) FROM requests""").fetchone()
    assert n > 1000 and (bad_order, landed_wrong, end_wrong, no_u) == (0, 0, 0, 0)
    assert con.execute("SELECT COUNT(*) FROM requests WHERE t_prefill_gpu_done IS NOT NULL").fetchone()[0] > 1000
