# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Print, but never execute, role-specific commands for an existing local deployment."""

import argparse
import json
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORCE = "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"
PDL = "TRTLLM_ENABLE_PDL"
TPB = "TRTLLM_MODELING_V2_DECODE_MOE_TPB"
CAP = "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"
PIPE = "CUDA_MPS_PIPE_DIRECTORY"
DIAG = "TRTLLM_DISAGG_TRANSFER_DIAGNOSTICS"
RUN = DIAG + "_RUN_ID"
ROLE = "TRTLLM_DISAGG_ROLE"
CLEAR = (
    FORCE,
    PDL,
    TPB,
    "AIPERF_SERVER_METRICS_URLS",
    "TRTLLM_MODELING_V2_Q4_GDN_IN_PROJ_CONV",
    "TRTLLM_MODELING_V2_DRAFT_EXPERT_MASK",
    "TRTLLM_QWEN4_MNNVL_INJECT",
    "TRTLLM_SKIP_KV_CACHE_ESTIMATION",
    "TLLM_DRAFT_KV_GPU_BUDGET_GIB",
    "SPLITK_CLASS_PROBE",
    "SPLITK_UNSCORED_ONLY",
    "SPLITK_NEIGHBOR_DIAG",
    "SPLITK_OLD_CALIBRATION",
    "AGENTX_RX_OBSERVE",
    "AGENTX_BUDGET_METER",
    "TRTLLM_GREEN_CTX_SPEC",
    DIAG,
    RUN,
    ROLE,
    CAP,
    PIPE,
    "CUDA_MPS_LOG_DIRECTORY",
)


def command(env, argv):
    return shlex.join(
        [
            "env",
            *(v for k in CLEAR if k not in env for v in ("-u", k)),
            *(f"{k}={v}" for k, v in env.items()),
            *map(str, argv),
        ]
    )


def server(idx, variant, role, args):
    kind = variant["kind"]
    if role not in variant["engines"]:
        raise ValueError("Choose a role listed for this variant in index.json.")
    if kind == "experimental-code":
        raise ValueError(
            "Code experiments have their own preconditions; see the diagnostic implementations in README.md."
        )
    path = idx["configs"][variant["engines"][role]]["file"]
    if role == "router":
        return command(
            {},
            [
                "trtllm-serve",
                "disaggregated",
                "-c",
                path,
                "--server_start_timeout",
                "120",
                "--request_timeout",
                "180",
            ],
        )
    env = {
        "CUDA_VISIBLE_DEVICES": args.devices,
        "TLLM_LOG_LEVEL": "INFO",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    if args.cache:
        env["TRITON_CACHE_DIR"] = args.cache
    cmd = [
        "trtllm-serve",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--config",
        path,
    ]
    if role == "aggregate":
        contract = variant["server_env"]
        if contract in ("tp4-formal", "tp4-natural"):
            env[PDL] = "1"
        if contract.startswith("tp4"):
            env[TPB] = "rr"
        if not contract.endswith("natural"):
            env[FORCE] = "1.32"
        if kind == "quality-contract" or args.variant in (
            "aggregate-natural-smoke",
            "aggregate-nvfp4-fit",
            "aggregate-nvfp4-fit-stats",
            "tp1-auto-c1-control",
        ):
            cmd += ["--reasoning_parser", "qwen4", "--tool_parser", "qwen4"]
        if args.variant in (
            "aggregate-nvfp4-fit",
            "aggregate-nvfp4-fit-stats",
            "tp1-auto-c1-control",
        ):
            cmd = ["trtllm-llmapi-launch", *cmd, "--tensor_parallel_size", "1"]
    else:
        expected = 18240 if role == "prefill" else 18241
        if args.port != expected:
            raise ValueError("Port must agree with configs/pd/router.yaml.")
        env[ROLE] = "context" if role == "prefill" else "generation"
        env["UCX_TLS"] = "cuda_copy,cuda_ipc,tcp,sm,self"
        if role == "decode" and variant["acceptance"] == "proxy-2.32-decode-only":
            env[FORCE] = "1.32"
        if variant.get("transfer_diagnostics"):
            if not args.transfer_scope:
                raise ValueError("Supply a fresh --transfer-scope, identical on both roles.")
            env.update({DIAG: "1", RUN: args.transfer_scope})
        if variant["placement"] == "same-gpu-mps":
            if not args.mps_pipe:
                raise ValueError(
                    "Supply --mps-pipe for your already provisioned private MPS service."
                )
            env[PIPE] = args.mps_pipe
            env[CAP] = str(variant["thread_cap_pct"][0 if role == "prefill" else 1])
        cmd += [
            "--tensor_parallel_size",
            "1",
            "--server_role",
            env[ROLE].upper(),
            "--reasoning_parser",
            "qwen4",
            "--tool_parser",
            "qwen4",
        ]
        cmd = ["trtllm-llmapi-launch", *cmd]
    return command(env, cmd)


def client(point, args):
    prime = args.stage.startswith("primer-")
    warm = args.stage.endswith("warm")
    secs = 300 if warm else point["trace_primer_seconds"] if prime else point["final_timed_seconds"]
    c = point["trace_primer_concurrency" if prime else "offered_concurrency"]
    env = {
        "AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID": "true",
        "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID": "true",
        "HF_HUB_TRUST_REMOTE_CODE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    if args.mmap:
        env["AIPERF_DATASET_MMAP_CACHE_DIR"] = args.mmap
    cmd = [
        "aiperf",
        "profile",
        "--scenario",
        "agentx",
        "-m",
        args.served_name,
        "--tokenizer",
        args.tokenizer,
        "--tokenizer-trust-remote-code",
        "--url",
        f"http://127.0.0.1:{args.port}",
        "--endpoint",
        "/v1/chat/completions",
        "--public-dataset",
        "semianalysis_cc_traces_weka_062126_256k",
        "--benchmark-duration",
        str(secs),
        "--concurrency",
        str(c),
        "--artifact-dir",
        args.output,
        "--ui",
        "none",
        "--warmup-requests-per-lane",
        "10",
        "--random-seed",
        "42",
        "--trace-idle-gap-cap-seconds",
        "300",
        "--failed-request-threshold",
        "0.10",
        "--warmup-grace-period",
        "1800",
        "--connection-reuse-strategy",
        "never",
        "--no-server-metrics",
        "--no-gpu-telemetry",
    ]
    if warm:
        cmd.append("--unsafe-override")
    return command(env, cmd)


def main():
    idx = json.loads((ROOT / "index.json").read_text())
    ap = argparse.ArgumentParser(
        description=__doc__,
        epilog="Read benchmark/protocol.json first. Relative paths start at serving/.",
    )
    sub = ap.add_subparsers(dest="action", required=True)
    s = sub.add_parser("server")
    s.add_argument("variant", choices=sorted(idx["variants"]))
    s.add_argument("--model", required=True)
    s.add_argument(
        "--role", choices=["aggregate", "prefill", "decode", "router"], default="aggregate"
    )
    s.add_argument("--devices", default=None)
    s.add_argument("--port", type=int)
    s.add_argument("--cache")
    s.add_argument("--mps-pipe")
    s.add_argument("--transfer-scope")
    c = sub.add_parser("client")
    c.add_argument("point", choices=sorted(idx["formal_workloads"]))
    c.add_argument("stage", choices=["primer-warm", "primer-trace", "formal-warm", "formal-trace"])
    c.add_argument("--served-name", required=True)
    c.add_argument("--tokenizer", required=True)
    c.add_argument("--port", type=int, default=8000)
    c.add_argument("--output", required=True)
    c.add_argument("--mmap")
    a = ap.parse_args()
    if a.action == "server":
        v = idx["variants"][a.variant]
        a.port = (
            a.port
            if a.port is not None
            else {"prefill": 18240, "decode": 18241, "aggregate": 8000, "router": 18242}[a.role]
        )
        default = (
            "0,1,2,3"
            if v.get("server_env", "").startswith("tp4")
            else "1"
            if a.role == "decode" and v.get("placement") == "separate-gpus"
            else "0"
        )
        a.devices = a.devices or default
        if a.role != "router" and len(set(a.devices.split(","))) != len(default.split(",")):
            ap.error("Device count disagrees with the selected role.")
    if not 1 <= a.port <= 65535:
        ap.error("Invalid port.")
    try:
        print(
            server(idx, v, a.role, a)
            if a.action == "server"
            else client(idx["formal_workloads"][a.point], a)
        )
    except ValueError as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
