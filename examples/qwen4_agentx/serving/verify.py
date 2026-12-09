# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline package checks. No model imports, network, devices, mutable file state or service launches."""

import hashlib
import json
import re
import runpy
import shlex
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parent


def need(x, msg):
    if not x:
        raise ValueError(msg)


def load(path):
    return json.loads((ROOT / path).read_bytes())


def yaml_maps(idx):
    maps = {}
    values = set()
    paths = set()
    for name, row in idx["configs"].items():
        f = ROOT / row["file"]
        data = f.read_bytes()
        doc = yaml.safe_load(data)
        need(hashlib.sha256(data).hexdigest() == row["sha256"], name + " digest")
        need(
            isinstance(doc, dict)
            and (
                ("max_batch_size" in doc and "kv_cache_config" in doc)
                or set(doc)
                == {"backend", "context_servers", "generation_servers", "hostname", "port"}
            )
            and not set(doc) & {"resources", "model", "benchmark", "infra", "extra_mount"},
            name + " is not a service map",
        )
        key = json.dumps(doc, sort_keys=True)
        need(key not in values, name + " duplicates an engine")
        values.add(key)
        paths.add(f)
        maps[name] = doc
    need(paths == set((ROOT / "configs").rglob("*.yaml")), "Config inventory")
    used = set()
    for alias, v in idx["variants"].items():
        for k in v["engines"].values():
            need(k in maps, alias)
            used.add(k)
        if "implementation" in v:
            patch = ROOT / v["implementation"]
            need(patch.is_file(), alias)
            need(
                hashlib.sha256(patch.read_bytes()).hexdigest() == v["implementation_sha256"],
                alias + " patch digest",
            )
        if "instrument" in v:
            need((ROOT / v["instrument"]).exists(), alias)
    need(used == set(maps), "Unreachable configuration")
    for alias, s in idx["study_aliases"].items():
        need(set(s["maps_to"]) <= idx["variants"].keys() | idx["formal_workloads"].keys(), alias)
    return maps


def commands(idx, maps):
    r = runpy.run_path(str(ROOT / "benchmark/replay.py"))
    proto = load("benchmark/protocol.json")
    F = r["FORCE"]
    count = 0
    expected = {
        "tp4-host64": {1},
        "tp1-host160": {128, 160, 176, 184, 192},
        "tp1-host320-capped": {176, 180},
    }
    for k, v in expected.items():
        need(
            {
                z["offered_concurrency"]
                for z in idx["formal_workloads"].values()
                if z["deployment"] == k
            }
            == v,
            k,
        )
    for name, v in idx["variants"].items():
        if v["kind"] == "experimental-code":
            continue
        for role, conf in v["engines"].items():
            a = SimpleNamespace(
                variant=name,
                model="fixture-model",
                devices="0,1,2,3" if name == "tp4-host64" else "0",
                cache="fixture-cache",
                mps_pipe="fixture-pipe",
                transfer_scope="fixture",
                port={"aggregate": 8000, "prefill": 18240, "decode": 18241, "router": 18242}[role],
            )
            cmd = shlex.split(r["server"](idx, v, role, a))
            need(idx["configs"][conf]["file"] in cmd, "Role config: " + name)
            count += 1
            if role in ("router", "prefill"):
                need(F in cmd and not any(t.startswith(F + "=") for t in cmd), "Unexpected force")
            if name in expected:
                env = proto["formal_server_env"][name]
                need(
                    all(
                        (
                            f"{key}={val}" in cmd
                            if val is not None
                            else key in cmd and not any(t.startswith(key + "=") for t in cmd)
                        )
                        for key, val in env.items()
                    ),
                    "Formal env: " + name,
                )
            if role == "decode" and v["acceptance"] == "proxy-2.32-decode-only":
                need(F + "=1.32" in cmd, "Missing D force")
            if role in ("prefill", "decode") and v["placement"] == "same-gpu-mps":
                need(r["CAP"] + "=" + str(v["thread_cap_pct"][role == "decode"]) in cmd, "Role cap")
            if role == "router":
                need(r["CAP"] in cmd, "Router cap leak")
    for name, v in idx["formal_workloads"].items():
        doc = maps[v["config"]]
        need(
            doc["max_batch_size"]
            == doc["cuda_graph_config"]["max_batch_size"]
            == v["engine_max_batch_size"],
            "Client overwrote batch cap",
        )
        for stage in ("primer-warm", "primer-trace", "formal-warm", "formal-trace"):
            a = SimpleNamespace(
                stage=stage,
                served_name="model",
                tokenizer="tokenizer",
                port=8000,
                mmap=None,
                output="fixture",
            )
            cmd = shlex.split(r["client"](v, a))
            c = (
                v["trace_primer_concurrency"]
                if stage.startswith("primer")
                else v["offered_concurrency"]
            )
            s = (
                300
                if stage.endswith("warm")
                else v["trace_primer_seconds"]
                if stage.startswith("primer")
                else 3600
            )
            need(
                cmd[cmd.index("--concurrency") + 1] == str(c)
                and cmd[cmd.index("--benchmark-duration") + 1] == str(s),
                "Client stage",
            )
            need(
                F in cmd and F + "=1.32" not in cmd and "--no-server-metrics" in cmd, "Client scope"
            )
            count += 1
    return count


def numerics():
    g = runpy.run_path(str(ROOT / "benchmark/coordinates.py"))["coordinates"]
    m = {
        "metadata": {"scenario": "agentx", "submission_valid": True},
        "request_count": {"avg": 3},
        "input_config": {"endpoint": {"use_server_token_count": True}},
        "usage_prompt_tokens": {"count": 3},
        "usage_completion_tokens": {"count": 3},
    }

    def row(start, end, n, x):
        metrics = dict(
            input_sequence_length=10,
            output_sequence_length=n,
            usage_prompt_tokens=10,
            usage_completion_tokens=n,
        )
        if x is not None:
            metrics["full_response_inter_token_latency"] = {"unit": "ms", "value": x}
        return dict(
            metadata={
                "request_start_ns": start,
                "request_end_ns": end,
                "benchmark_phase": "profiling",
            },
            metrics=metrics,
        )

    records = [
        row(10**9, 3 * 10**9, 2, 1),
        row(11 * 10**8, 2 * 10**9, 3, 3),
        row(12 * 10**8, 2 * 10**9, 1, None),
    ]
    z = g(m, records, 2)
    need(
        abs(z["full_response_itl_p90_ms"] - 2.8) < 1e-12
        and z["total_tokens_per_s_per_gpu"] == 9
        and z["one_token_requests_without_itl"] == 1,
        "Coordinate definition",
    )
    bad = dict(records[0], error="synthetic-failure")
    try:
        g(m, [bad, *records[1:]], 2)
    except ValueError:
        pass
    else:
        raise ValueError("Failed export accepted")
    p = runpy.run_path(str(ROOT / "benchmark/shape_primer.py"))
    x = load("benchmark/row-classes.json")["rows"]
    need(
        tuple(q["rep"] for q in x) == p["REPS"]
        and sorted(n for q in x for n in q["all_rows"]) == list(range(1, 257)),
        "Shape partition",
    )
    hand = runpy.run_path(str(ROOT / "diagnostics/handoff.py"))
    edges = {k: [{}] for k in hand["EVENTS"]}
    edges["gen_receive_start"] = [{"transfer_bytes": 32}]
    edges["ctx_backend_complete"] = [
        dict(receiver_slice_id=0, transfer_bytes=32, outcome="completed")
    ]
    edges["gen_writer_result_received"] = [
        dict(
            slice_id=0, transfer_bytes=32, outcome="success", session_found=True, is_last_slice=True
        )
    ]
    edges["gen_destination_complete"] = [dict(slice_id=0, outcome="completed")]
    for role in ("ctx", "gen"):
        edges[role + "_transfer_settled"] = [dict(session_retired=True, outcome="completed")]
    need(hand["cover"](edges) == 32, "Closed handoff")
    edges["gen_receive_start"][0]["transfer_bytes"] = 64
    try:
        hand["cover"](edges)
    except ValueError:
        pass
    else:
        raise ValueError("Mismatched transfer accepted")


def main():
    idx = load("index.json")
    maps = yaml_maps(idx)
    n = commands(idx, maps)
    numerics()
    for f in ROOT.rglob("*.py"):
        compile(f.read_bytes(), f.name, "exec")
    for link in re.findall(r"\[[^\]]+\]\(([^ )]+)\)", (ROOT / "README.md").read_text()):
        need((ROOT / link).exists(), "Broken local link: " + link)
    print(
        f"PASS: {len(maps)} distinct maps, {len(idx['formal_workloads'])} formal points, "
        f"{n} role/stage renders, shape partition, metric and handoff fixtures, Python syntax and local links."
    )


if __name__ == "__main__":
    main()
