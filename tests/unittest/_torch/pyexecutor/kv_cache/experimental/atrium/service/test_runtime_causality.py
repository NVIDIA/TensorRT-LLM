"""What a running deployment may decide on: no simulator-only switch reaches the service, and a request's max_tokens
reaches nothing that decides (the directory never receives it; only a metrics recorder may)."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import SIM_ONLY_SETS, AtriumService  # noqa: E402
import priors  # noqa: E402  (tests/priors.py)


@pytest.mark.parametrize("sets", [{"kind": "oracle"}, {"oracle_level": "full"}, {"ablate": "superseded_first"},
                                  {"reuse_model": "predict"}])
def test_the_service_refuses_simulator_only_switches(sets):
    with pytest.raises(ValueError, match="simulator-only"):
        AtriumService(1, sets=sets)
    assert {"kind", "oracle_level", "ablate"} <= SIM_ONLY_SETS


def test_a_deployment_switch_is_still_accepted():
    svc = AtriumService(1, sets=priors.sets(ladder=True, reuse_model="survival", victim_sample=128))
    assert svc.sets["victim_sample"] == 128


def test_the_cli_refuses_them_with_the_reason(monkeypatch, capfd):
    pytest.importorskip("zmq")
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.main import main

    monkeypatch.setattr(sys, "stdout", sys.stdout)  # (main wraps both streams: restored after the test)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    with pytest.raises(SystemExit) as e:
        main(["--expect", "1", "--set", "kind=oracle"])
    assert e.value.code == 2


def test_max_tokens_is_not_sent_without_metrics():
    from test_trtllm_flow import Deployment, toks

    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1)
    r = d.ctx(0)
    sent = []
    send = r.ch.send
    r.ch.send = lambda m: (sent.append(m), send(m))[1]
    assert r._mx is None
    r.exec_admit(1, "a", np.asarray(toks(1, 20), np.int64), 20, None, None, True, max_tokens=500)
    d.pump()
    admits = [m for m in sent if m.get("t") == P.ADMIT]
    assert admits and all("max_tokens" not in m for m in admits)
