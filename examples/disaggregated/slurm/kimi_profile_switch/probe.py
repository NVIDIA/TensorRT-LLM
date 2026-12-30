# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import time
import uuid
from pathlib import Path

import requests

from tensorrt_llm.serve.runtime_control_auth import build_runtime_control_auth_headers

if not __debug__:
    raise RuntimeError("Run this probe with Python assertions enabled.")

root = Path(os.environ["RUN"])
url = "http://127.0.0.1:29120"
events = []
identities = {}


def record(**data) -> None:
    print(json.dumps(data), flush=True)
    events.append(data)
    with (root / "events.jsonl").open("a") as f:
        print(json.dumps(data), file=f)


def cluster() -> dict:
    r = requests.get(url + "/cluster_info", timeout=5)
    r.raise_for_status()
    profiles = r.json()["worker_profiles"]
    assert len(profiles) == 2
    return {p["role"]: p for p in profiles.values()}


def infer(switch_start: float | None = None) -> str:
    current = cluster()
    state = [current[r]["active_profile"] for r in ("CONTEXT", "GENERATION")]
    start = time.monotonic()
    r = requests.post(
        url + "/v1/completions",
        json=dict(
            model=os.environ["K31_MODEL"],
            prompt="The capital of France is",
            max_tokens=32,
            temperature=0,
            stream=False,
        ),
        timeout=180,
    )
    done = time.monotonic()
    record(
        state=state,
        request_s=done - start,
        status=r.status_code,
        response=r.text,
        switch_through_completion_s=done - switch_start if switch_start is not None else None,
    )
    r.raise_for_status()
    assert r.json()["choices"][0]["text"].strip().startswith("Paris")
    assert r.json()["usage"]["completion_tokens"] == 32
    return r.json()["choices"][0]["text"]


def switch(role: str) -> float:
    before = cluster()
    p = before[role]
    new = next(x["name"] for x in p["profiles"] if x["name"] != p["active_profile"])
    command = dict(
        operation_id=uuid.uuid4().hex,
        worker_id=p["worker_id"],
        expected_epoch=p["profile_epoch"],
        target_profile=new,
    )
    path = "/switch_worker_profile"
    body = json.dumps(command).encode()

    def send() -> requests.Response:
        headers = build_runtime_control_auth_headers(
            os.environ["TRTLLM_RUNTIME_CONTROL_API_KEY"], "POST", path, body
        )
        headers["Content-Type"] = "application/json"
        return requests.post(url + path, data=body, headers=headers, timeout=80)

    start = time.monotonic()
    r = send()
    record(command=command, elapsed_s=time.monotonic() - start, status=r.status_code, result=r.text)
    r.raise_for_status()
    data = r.json()
    assert data["active_profile"] == new and data["profile_epoch"] == p["profile_epoch"] + 1
    replay = send()
    replay.raise_for_status()
    assert replay.json() == data
    after = cluster()
    for key in before:
        if key != role:
            assert before[key] == after[key]
    assert after[role]["active_profile"] == new and after[role]["state"] == "ACTIVE"
    ranks = data["receipts"]
    assert {x["rank"] for x in ranks} == set(range(16)) and len(ranks) == 16
    for x in ranks:
        k = (role, x["rank"])
        ident = (x["pid"], x["gpu"], x["expert_ptr"])
        assert identities.setdefault(k, ident) == ident
        assert x["attention_heads"] == (6 if new.endswith("tep16") else 96)
        assert x["shared_layers"] == 92
    return start


# Exercise all four routes with real generation before timing the repeats.
# Preserve cold events and include the final return to DEP in the warmup.
warm_start = time.monotonic()
answers = [infer()]
for key in ["CONTEXT", "GENERATION", "CONTEXT", "GENERATION"]:
    answers.append(infer(switch(key)))
assert answers[0] == answers[-1]
warm_s = time.monotonic() - warm_start
print("K31 route warmup complete", warm_s, flush=True)
for key in [
    "CONTEXT",
    "GENERATION",
    "CONTEXT",
    "GENERATION",
    "GENERATION",
    "CONTEXT",
    "GENERATION",
    "CONTEXT",
]:
    answers.append(infer(switch(key)))
assert len({x[1] for x in identities.values()}) == 32
out = dict(
    warm_s=warm_s,
    answers=answers,
    restored=[answers[i] == answers[0] for i in (4, 8, 12)],
    elapsed=[e["elapsed_s"] for e in events if "elapsed_s" in e],
    final=cluster(),
)
out["warm_switch_s"] = out["elapsed"][4:]
out["warm_switch_through_completion_s"] = [
    event["switch_through_completion_s"] for event in events if "state" in event
][5:]
assert all(out["restored"])
assert len(out["warm_switch_through_completion_s"]) == 8
(root / "results.json").write_text(json.dumps(out, indent=2))
