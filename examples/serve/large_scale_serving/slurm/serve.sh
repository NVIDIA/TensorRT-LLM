#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Unified launcher for the Anthropic-compatibility serving runs.
#
# One deployment YAML fully describes a cluster + model pair. Node count, task
# layout, container name, audit-capture paths, and the trace directory are all
# derived -- never spelled out by hand.
#
#   ./serve.sh submit --yaml deployments/fleet.example.yaml --label bringup
#   ./serve.sh status <run_dir>
#   ./serve.sh restart <run_dir>
#   ./serve.sh quit <run_dir>
#
# Inside an existing salloc allocation, skip sbatch and run the controller directly:
#   ./serve.sh run --yaml deployments/fleet.example.yaml

set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"

# The import path --post_processor_hook resolves, paired with
# TRTLLM_RAW_OUTPUT_DIR below. Named here because both the aggregated and the
# disaggregated launch pass it and a rename has to reach them together.
RAW_OUTPUT_HOOK="tensorrt_llm.executor.raw_output_hook.RawOutputDump"

die() {
    echo "serve.sh: $*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
usage: serve.sh <command> [options]

commands:
  submit  --yaml FILE [--label TEXT] [--dependency SPEC]
                                         compose sbatch flags from the deployment
                                         YAML and submit
  run     --yaml FILE [--label TEXT]     controller loop; runs inside an allocation
                                         (sbatch target, or invoke directly under
                                         salloc)
  gateway --yaml FILE [--submit]         stable front door for the serving
                                         jobs; --submit runs it as a long
                                         CPU-only Slurm job instead of here
  gateway --yaml FILE --start            ask a running gateway to find GPUs and
                                         bring a serving job up
  gateway --yaml FILE --stop             ask it to release every serving job;
                                         only the gateway keeps running
  gateway --yaml FILE --status           what that gateway is doing
  start|restart|stop|quit|status RUN_DIR drive a controller already running
EOF
}

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
# Merges the deployment YAML with the built-in model table and the server config,
# then prints shell assignments for eval. Every derived value is computed here so
# that submit / run / launch cannot drift apart.
resolve() {
    python3 - "$1" <<'PY'
import os
import re
import shlex
import sys

import yaml

scenario_path = os.path.abspath(sys.argv[1])
# Paths resolve against the deployment YAML, never against this script: sbatch
# executes a spool copy of it, so its own directory is meaningless there.
scenario_dir = os.path.dirname(scenario_path)

# model.name feeds the Slurm job name, container name, and trace directory,
# so restrict it to safe identifier characters.
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

# Always-on audit capture is layered on top of these in launch().
#
# The cyclic GC stays ON in every process that parses client requests: the
# trtllm-serve HTTP servers (TRTLLM_SERVER_DISABLE_GC) and the disaggregated
# frontend's fleet workers (TRTLLM_DISAGG_SERVER_DISABLE_GC, which the code
# defaults to "1"). Validating a Responses `input` leaves reference cycles
# behind -- pydantic turns the `Iterable[...]` fields of the item types
# (content, output, summary, annotations) into ValidatorIterators that point
# back at the dict holding them, once per union member it tries -- and only the
# cyclic GC frees them. With it off, every request leaked its parsed input:
# ~3.4 MB per request in a replay of production traffic, 10-30 GiB/h per
# frontend and 7-21 GiB/h per ctx/gen HTTP server in production on 10-09,
# enough to run a ctx head node out of memory within a day. With it on, the
# frontend's RSS levels off and its longest pause is a ~0.25 s full collection.
# The executor ranks (TRTLLM_WORKER_DISABLE_GC) never see a request body and
# keep the GC off.
ENV_DEFAULTS = {
    "TLLM_LOG_LEVEL": "INFO",
    "TRTLLM_SERVER_DISABLE_GC": "0",
    "TRTLLM_DISAGG_SERVER_DISABLE_GC": "0",
    "TRTLLM_WORKER_DISABLE_GC": "1",
    "TRTLLM_ENABLE_PDL": "1",
    "TRTLLM_ANTHROPIC_LCP_TRACKING": "1",
    "ENROOT_ALLOW_DEV": "yes",
    "NCCL_GRAPH_MIXING_SUPPORT": "0",
    "MIMALLOC_PURGE_DELAY": "0",
}

def die(message):
    sys.stderr.write("serve.sh: config error: %s\n" % message)
    sys.exit(1)


if not os.path.isfile(scenario_path):
    die("deployment YAML not found: %s" % scenario_path)
with open(scenario_path) as handle:
    cfg = yaml.safe_load(handle) or {}


def section(key):
    return cfg.get(key) or {}


model = section("model")
slurm = section("slurm")
container = section("container")
server = section("server")
trace = section("trace")
# Optional throughout: a deployment YAML written before the gateway existed
# still resolves, so every field below reads through .get() with a default.
gateway = section("gateway")


def require(value, what):
    if value in (None, ""):
        die("%s is required in %s" % (what, os.path.basename(scenario_path)))
    return value


model_key = require(model.get("name"), "model.name")
if not MODEL_NAME_RE.match(model_key):
    die("model.name %r must match %s" % (model_key, MODEL_NAME_RE.pattern))

# The run name identifies cluster + model, and feeds the Slurm job name, the
# container name, and the trace directory.
cluster = cfg.get("cluster_name") or os.path.splitext(os.path.basename(scenario_path))[0]
name = "%s_%s" % (cluster, model_key)

model_path = require(model.get("path"), "model.path").rstrip("/")

def resolve_config(value, what):
    path = require(value, what)
    if not os.path.isabs(path):
        path = os.path.join(scenario_dir, path)
    if not os.path.isfile(path):
        die("server config not found: %s (relative paths resolve against %s)"
            % (path, scenario_dir))
    return path


def ranks_of(path):
    with open(path) as handle:
        engine = yaml.safe_load(handle) or {}
    return (int(engine.get("tensor_parallel_size", 1))
            * int(engine.get("pipeline_parallel_size", 1))
            * int(engine.get("context_parallel_size", 1)))


# gpus_per_node is a hardware fact and has to be stated. The node count is not:
# it follows from the parallel sizes and the instance counts, so it is derived
# below rather than written down a second time. A TP change or an extra context
# instance now resizes the allocation by itself, where before it needed a
# matching edit in the deployment YAML and only failed loudly if it missed one.
tasks_per_node = int(require(slurm.get("gpus_per_node"), "slurm.gpus_per_node"))

# server.disagg selects disaggregated serving: a proxy plus context and
# generation workers, instead of one aggregated server. Its absence keeps the
# aggregated path byte-for-byte, so existing deployments are unaffected.
disagg = server.get("disagg") or {}
if disagg:
    ctx = disagg.get("ctx") or {}
    gen = disagg.get("gen") or {}
    ctx_config = resolve_config(ctx.get("config"), "server.disagg.ctx.config")
    gen_config = resolve_config(gen.get("config"), "server.disagg.gen.config")
    ctx_ranks = ranks_of(ctx_config)
    gen_ranks = ranks_of(gen_config)
    # server.disagg.config names the proxy's own YAML -- router types,
    # num_workers, retry and schedule policy. Required, not optional: a
    # disaggregated deployment always has proxy behaviour, and leaving it
    # implicit meant that behaviour was whatever DisaggServerConfig defaulted
    # to, stated nowhere and invisible in review. The file may be as short as
    # the two num_instances counts.
    #
    # The four fields serve.sh must own (hostname, port, the two url lists and
    # the metrics directory) are injected at launch, because only the running
    # job knows the node names. Stating them here would be a value that is
    # always overwritten, so they are rejected instead of silently ignored.
    disagg_config = resolve_config(disagg.get("config"), "server.disagg.config")
    with open(disagg_config) as handle:
        proxy_cfg = yaml.safe_load(handle) or {}
    for key in ("hostname", "port", "perf_metrics_output_dir"):
        if key in proxy_cfg:
            die("%s is assigned by serve.sh at launch; remove it from %s"
                % (key, os.path.basename(disagg_config)))
    for section_name in ("context_servers", "generation_servers"):
        if "urls" in (proxy_cfg.get(section_name) or {}):
            die("%s.urls is assigned by serve.sh at launch; remove it "
                "from %s" % (section_name, os.path.basename(disagg_config)))

    # Instance counts run the other way: the proxy config is authoritative when
    # it states them, because that file is what the proxy validates its url list
    # against. server.disagg.{ctx,gen}.instances stays supported for deployments
    # with no proxy config, and a disagreement between the two is a typo that
    # would otherwise surface as a url-count mismatch inside trtllm-serve.
    def instances_of(role, section_name, stated):
        declared = (proxy_cfg.get(section_name) or {}).get("num_instances")
        if declared is None:
            return int(stated) if stated is not None else 1
        if stated is not None and int(stated) != int(declared):
            die("server.disagg.%s.instances is %s but %s.num_instances is %s "
                "in %s; they name the same thing"
                % (role, stated, section_name, declared,
                   os.path.basename(disagg_config)))
        return int(declared)

    ctx_instances = instances_of("ctx", "context_servers", ctx.get("instances"))
    gen_instances = instances_of("gen", "generation_servers", gen.get("instances"))
    # Whole-node ownership. The reference launcher also supports packing two
    # workers onto one node via a per-worker gpu_map, but that only matters
    # when a worker's rank count does not divide the node, and it costs the
    # simple CUDA_VISIBLE_DEVICES=$SLURM_LOCALID mapping used below.
    for role, role_ranks in (("ctx", ctx_ranks), ("gen", gen_ranks)):
        if role_ranks % tasks_per_node:
            die("server.disagg.%s needs %d ranks, which does not divide "
                "slurm.gpus_per_node %d; whole nodes per worker are required"
                % (role, role_ranks, tasks_per_node))
    world_size = ctx_ranks * ctx_instances + gen_ranks * gen_instances
    server_config = ""
    tp = pp = 0
else:
    server_config = resolve_config(server.get("config"), "server.config")
    ctx_config = gen_config = disagg_config = ""
    ctx_ranks = gen_ranks = ctx_instances = gen_instances = 0
    with open(server_config) as handle:
        engine = yaml.safe_load(handle) or {}
    tp = int(engine.get("tensor_parallel_size", 1))
    pp = int(engine.get("pipeline_parallel_size", 1))
    cp = int(engine.get("context_parallel_size", 1))
    world_size = tp * pp * cp

# Whole nodes only: one srun covers the allocation and CUDA_VISIBLE_DEVICES is
# just SLURM_LOCALID, so a rank total that does not fill its nodes has nowhere
# to put the remainder. The disaggregated path already required this per role,
# which makes the sum divide too; the aggregated path is checked here.
if world_size % tasks_per_node:
    die("%d ranks do not divide slurm.gpus_per_node %d; a whole number of "
        "nodes is required" % (world_size, tasks_per_node))
nodes = world_size // tasks_per_node
# slurm.nodes is no longer read, only checked. Deployments that still state it
# keep working, and one that states a stale value says so instead of silently
# meaning something else than it reads.
stated_nodes = slurm.get("nodes")
if stated_nodes is not None and int(stated_nodes) != nodes:
    die("slurm.nodes says %s but the configured parallel sizes need %d x %d "
        "= %d ranks; drop slurm.nodes, it is derived"
        % (stated_nodes, nodes, tasks_per_node, world_size))

# server.env is the whole environment: this script holds no defaults, so a
# variable that is not in the deployment YAML is not set at all. Always-on audit
# capture is layered on top in launch().
#
# Values are stringified, which makes YAML's type inference load-bearing:
# unquoted `yes`, `no`, `on` and `off` resolve to booleans and would reach the
# job as "True"/"False", and unquoted `0755` would lose its leading zero. Quote
# anything whose exact text matters.
env = dict(ENV_DEFAULTS)
for key, value in (server.get("env") or {}).items():
    env[str(key)] = str(value)

mounts = container.get("mounts") or []
if not mounts:
    die("container.mounts is required")

out = []


def emit(key, value):
    out.append("%s=%s" % (key, shlex.quote("" if value is None else str(value))))


def emit_array(key, values):
    out.append("%s=(%s)" % (key, " ".join(shlex.quote(str(v)) for v in values)))


emit("CFG_NAME", name)
emit("CFG_MODEL_KEY", model_key)
emit("CFG_MODEL_PATH", model_path)
emit("CFG_TOOL_PARSER", require(model.get("tool_parser"), "model.tool_parser"))
# pkill matches the whole command line, and what appears there is the checkpoint
# path -- not model.name, which never shows up in it.
emit("CFG_PROC_PATTERN", os.path.basename(model_path))
emit("CFG_SERVER_CONFIG", server_config)
emit("CFG_DISAGG", "1" if disagg else "0")
emit("CFG_CTX_CONFIG", ctx_config)
emit("CFG_GEN_CONFIG", gen_config)
# The proxy's own config, or "" when the deployment states no behaviour beyond
# the topology launch_disagg derives from the allocation.
emit("CFG_DISAGG_CONFIG", disagg_config)
emit("CFG_CTX_RANKS", ctx_ranks)
emit("CFG_GEN_RANKS", gen_ranks)
emit("CFG_CTX_INSTANCES", ctx_instances)
emit("CFG_GEN_INSTANCES", gen_instances)
# The proxy sits in _wait_for_all_servers_ready for the whole of the slowest
# worker's model load, so this has to exceed it; the CLI default is 180s, and
# slurm/benchmark/start_server.sh uses 7200 for both -t and -r.
emit("CFG_DISAGG_TIMEOUT", int(disagg.get("start_timeout", 7200)) if disagg else 0)
# Which allocation node hosts the disaggregated proxy (and its num_workers fleet
# processes): "first" (default, = the first context worker's node) or "last"
# (= the last node of the last generation worker). The proxy's fleet workers
# grow their RSS with traffic (~2 GB per 1k turns measured 2026-09-21); on a
# context node 4 x host_cache_size is already pinned, on a generation node the
# host tier is small, so "last" keeps the proxy off the ctx node's headroom.
_proxy_node = str((disagg or {}).get("proxy_node", "first")).strip().lower() if disagg else "first"
if _proxy_node not in ("first", "last"):
    die("server.disagg.proxy_node must be 'first' or 'last', got %r" % _proxy_node)
emit("CFG_PROXY_NODE", _proxy_node)
emit("CFG_REPO_DIR",
     cfg.get("repo_dir") or os.environ.get("SLURM_SUBMIT_DIR") or os.getcwd())

emit("CFG_TP", tp)
emit("CFG_PP", pp)
emit("CFG_WORLD_SIZE", world_size)
emit("CFG_NODES", nodes)
emit("CFG_TASKS_PER_NODE", tasks_per_node)

emit("CFG_ACCOUNT", require(slurm.get("account"), "slurm.account"))
emit("CFG_PARTITION", require(slurm.get("partition"), "slurm.partition"))
emit("CFG_TIME", require(slurm.get("time"), "slurm.time"))
emit("CFG_RESERVATION", slurm.get("reservation") or "")
emit("CFG_QOS", slurm.get("qos") or "")
emit("CFG_SEGMENT", slurm.get("segment") or "")
emit_array("CFG_EXTRA_ARGS", slurm.get("extra_args") or [])

emit("CFG_IMAGE", require(container.get("image"), "container.image"))
emit("CFG_MOUNTS", ",".join(str(m) for m in mounts))

emit("CFG_PORT", server.get("port") or 8333)
emit("CFG_INSTALL_REPO", "1" if server.get("install_repo", True) else "0")
# Shell commands every node runs in the job's container after the repo install
# (or in its place, with install_repo off) and before any worker starts. After,
# not before: `pip install -e .` reinstalls the pinned dependency set on every
# attempt, so a package installed ahead of it -- a FlashInfer fork, say -- is
# silently replaced by the pinned one.
post_install = server.get("post_install") or []
if not isinstance(post_install, list) or not all(
        isinstance(command, str) and command.strip() for command in post_install):
    die("server.post_install must be a list of shell commands, one string each")
emit_array("CFG_POST_INSTALL", post_install)
emit("CFG_NUMACTL", server.get("numactl") or "")
emit_array("CFG_SERVE_EXTRA_ARGS", server.get("extra_args") or [])
# srun --export is a comma-separated list, so a value containing a comma
# (UCX_TLS is a transport list) would be split into one bogus entry per
# element. Quoting does not help: srun does not strip quotes on this path --
# it hands the task TLLM_LOG_LEVEL='INFO', quotes included. So the two kinds
# are carried differently: comma-free values go in --export as before, and the
# rest are set on the srun process itself, which --export=ALL then propagates.
# The GPU nodes' enroot environ.d injects UCX_TLS=tcp and UCX_NET_DEVICES=eth0
# after srun's environment, so these two are exported inside the worker shell.
emit("CFG_UCX_TLS", env.pop("UCX_TLS", ""))
emit("CFG_UCX_NET_DEVICES", env.pop("UCX_NET_DEVICES", ""))
_plain = {k: v for k, v in env.items() if "," not in v}
_multi = {k: v for k, v in env.items() if "," in v}
emit("CFG_ENV", ",".join("%s=%s" % kv for kv in sorted(_plain.items())))
emit_array("CFG_ENV_MULTI", ["%s=%s" % kv for kv in sorted(_multi.items())])

emit("CFG_CAPTURE", "1" if server.get("capture", True) else "0")
# Its own switch, defaulting off, rather than riding on `capture`. Both would
# have been on everywhere: `capture` is true in every deployment here and true
# by default, so folding this into it would have turned the raw dump on for the
# data-gen fleet, which asked for none of it and is the one under load. A
# deployment debugging a parser says so.
emit("CFG_RAW_OUTPUT", "1" if server.get("raw_output", False) else "0")

# Per-worker restart for disaggregated deployments, off unless stated. With it on,
# the workers join the proxy through an etcd registry that runs beside the proxy
# instead of a static url list, so a worker that dies drops out of routing when its
# registration lapses and joins again when it comes back; the launcher then restarts
# that worker alone, on its own nodes and port, and keeps the rest serving. Etcd
# because the built-in HTTP registry only accepts loopback hosts
# (cluster_storage.validate_http_cluster_storage_scope), which a multi-node job
# cannot satisfy. A worker that dies more than max_per_hour times in an hour, or the
# proxy or etcd dying, still ends the attempt as before.
worker_restart = server.get("worker_restart") or {}
if not isinstance(worker_restart, dict):
    die("server.worker_restart must be a mapping (enabled, max_per_hour, ...)")
_wr_on = bool(worker_restart.get("enabled", False))
if _wr_on and not disagg:
    die("server.worker_restart needs a disaggregated deployment")
emit("CFG_WR", "1" if _wr_on else "0")
emit("CFG_WR_MAX_PER_HOUR", int(worker_restart.get("max_per_hour", 3)))
# The fewest context workers the proxy needs registered to report itself ready.
# Below it the gateway stops routing to this backend; at or above it the backend
# keeps serving on the workers it has while a restarted one loads.
emit("CFG_WR_MIN_CTX", int(worker_restart.get("min_ctx", 1)))
emit("CFG_WR_HEARTBEAT", int(worker_restart.get("heartbeat_s", 5)))
# How long a silent worker stays routable. Shorter drops a dead worker sooner;
# longer rides out a stalled heartbeat on a busy worker.
emit("CFG_WR_INACTIVE", int(worker_restart.get("inactive_timeout_s", 30)))
emit("CFG_WR_ETCD_PORT", int(worker_restart.get("etcd_port", 0))
     or int(server.get("port") or 8333) + 90)

trace_root = require(trace.get("root"), "trace.root")
emit("CFG_TRACE_ROOT", trace_root)
# Optional, and the only thing that leaves trace_root: the request/response
# traces are what another team reads, so they can be pointed at a directory
# that is not this deployment's own. Empty keeps them under the attempt.
emit("CFG_REQUEST_TRACE_ROOT", trace.get("request_root") or "")

# --- gateway -------------------------------------------------------------
# The serving jobs register here and the gateway reads it; one file per job, so
# there is exactly one writer per file and no locking on the shared filesystem.
#
# Namespaced by cluster+model, not just trace.root: the deployments share a
# trace root, and a flat directory would let one model's gateway discover
# another model's backend. Election only compares end times, so it would route
# there happily and answer from the wrong model with nothing to show for it.
emit("CFG_FLEET_DIR", os.path.join(trace_root, "_fleet", name))

# Registering by writing a file works only while the gateway shares a
# filesystem with the serving jobs, which is true when it runs inside the same
# cluster and false when it runs anywhere that outlives one. Setting
# gateway.register_url makes each job announce itself over HTTP instead; the
# gateway writes the same file on its behalf, so nothing downstream changes.
# Empty keeps the file drop as the only mechanism.
emit("CFG_GATEWAY_REGISTER_URL", (gateway.get("register_url") or "").rstrip("/"))
# The gateway's users file is the allowlist and the username is the key.
emit("CFG_GATEWAY_API_KEY", gateway.get("api_key") or os.environ.get("USER", ""))
# Which of the gateway's pools (fleet directories) an HTTP registration lands
# in, and so which fleet config supervises this job; routing treats every pool
# alike. A file drop needs no such field -- the directory it lands in is the
# pool -- but a registration over HTTP names one, or it joins the default
# pool. Empty sends exactly the request this always sent.
emit("CFG_GATEWAY_POOL", gateway.get("pool") or "")

# sbatch runs a spool copy of serve.sh, so its own directory says nothing about
# where gateway.py lives. Resolve it against the deployment YAML instead, the
# same rule the rest of this resolver follows.
example_root = os.path.dirname(scenario_dir)
gateway_script = gateway.get("script") or os.path.join(
    example_root, "gateway.py")
if not os.path.isabs(gateway_script):
    gateway_script = os.path.join(scenario_dir, gateway_script)
gateway_script = os.path.normpath(gateway_script)
emit("CFG_GW_SCRIPT", gateway_script)
# serve.sh lives under slurm/ in the example root (matching gateway/cli.py),
# while custom gateway.script deployments may place serve.sh beside it.
# The gateway resubmits through this path rather than through $0, which under
# sbatch is a spool copy.
serve_sh_candidates = [
    os.path.join(os.path.dirname(gateway_script), "slurm", "serve.sh"),
    os.path.join(os.path.dirname(gateway_script), "serve.sh"),
    os.path.join(example_root, "slurm", "serve.sh"),
]
serve_sh = next(
    (p for p in serve_sh_candidates if os.path.isfile(p) and os.access(p, os.X_OK)),
    None,
)
if serve_sh is None:
    serve_sh = next(
        (p for p in serve_sh_candidates if os.path.isfile(p)),
        os.path.join(example_root, "slurm", "serve.sh"),
    )
emit("CFG_SERVE_SH", serve_sh)

gateway_users = gateway.get("users") or "gateway_users.txt"
if not os.path.isabs(gateway_users):
    gateway_users = os.path.join(scenario_dir, gateway_users)
emit("CFG_GW_USERS", gateway_users)

emit("CFG_GW_PORT", gateway.get("port") or 8333)
emit("CFG_GW_LEAD_TIME", gateway.get("lead_time") or 2700)
# The gateway needs no GPU and no reservation, so it does not inherit the
# serving job's partition or QoS -- those are usually reservation-bound.
emit("CFG_GW_ACCOUNT", gateway.get("account") or slurm.get("account") or "")
emit("CFG_GW_PARTITION", gateway.get("partition") or "")
emit("CFG_GW_QOS", gateway.get("qos") or "")
emit("CFG_GW_TIME", gateway.get("time") or "7-00:00:00")
emit_array("CFG_GW_EXTRA_ARGS", gateway.get("extra_args") or [])

print("\n".join(out))
PY
}

# `eval "$(resolve ...)"` would swallow a resolver failure, so stage the output
# in a variable first and let set -e see the non-zero status.
load_config() {
    local resolved
    resolved="$(resolve "${ARG_YAML}")"
    eval "${resolved}"
}

# TP/PP describe the single aggregated server and are meaningless once the
# deployment is split into context and generation workers with their own
# parallel sizes, so disaggregated runs report their instance layout instead.
topology_summary() {
    if [[ "${CFG_DISAGG}" == "1" ]]; then
        echo "${CFG_CTX_INSTANCES}xctx${CFG_CTX_RANKS} + ${CFG_GEN_INSTANCES}xgen${CFG_GEN_RANKS}"
    else
        echo "TP${CFG_TP} x PP${CFG_PP}"
    fi
}

# provenance REPO_DIR MODEL_PATH: key=value lines naming the code and chat
# template a launch serves. `commit=` alone could not: production has run
# uncommitted edits, and every attempt reinstalls whatever the tree holds then.
# Best-effort by contract -- each value it cannot read is "unknown", a collector
# that dies or hangs costs a note rather than the launch, and it takes seconds.
#
# py_manifest_sha256 covers every tensorrt_llm/**/*.py on disk, untracked
# files included, and can be recomputed by hand in REPO_DIR with:
#   find tensorrt_llm -name '*.py' -type f -print0 | LC_ALL=C sort -z \
#       | xargs -0 sha256sum | sha256sum
provenance() {
    local status=0
    timeout 120 python3 - "$1" "$2" <<'PY' || status=$?
import hashlib
import json
import os
import subprocess
import sys
import time

repo, model = sys.argv[1:3]
UNKNOWN = "unknown"
# Errors that mean "this value cannot be read here", as opposed to a bug.
UNREADABLE = (OSError, ValueError, subprocess.SubprocessError)


def report(keys, compute):
    try:
        values = compute()
    except UNREADABLE as error:
        sys.stderr.write("serve.sh: provenance: %s: %s\n" % (keys[0], error))
        values = [UNKNOWN] * len(keys)
    for key, value in zip(keys, values):
        print("%s=%s" % (key, value), flush=True)


def git(*args):
    # GIT_OPTIONAL_LOCKS=0 keeps `status` from refreshing the index: every
    # instance launches from one shared checkout, and holding index.lock would
    # fail whatever git command its owner happened to be running.
    return subprocess.run(
        ["git", "-C", repo] + list(args), stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, timeout=60, check=True,
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0")).stdout


def git_text(*args):
    return [git(*args).decode("utf-8", "replace").strip()]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def worktree_status():
    # Untracked files count: a new module is imported as surely as an edit.
    entries = git("status", "--porcelain", "--untracked-files=normal").splitlines()
    return ["yes" if entries else "no", len(entries)]


def tracked_diff():
    diff = git("diff", "--binary", "--no-color", "--no-ext-diff", "HEAD")
    return [hashlib.sha256(diff).hexdigest()]


def raise_error(error):
    raise error


def py_manifest():
    # `sha256sum` lines sorted bytewise, so the shell recipe above matches.
    root = os.path.join(repo, "tensorrt_llm")
    if not os.path.isdir(root):
        raise ValueError("no tensorrt_llm/ in %s" % repo)
    deadline = time.monotonic() + 60
    paths = []
    # onerror raises: a directory skipped in silence is a wrong digest, not
    # an unknown one.
    for dirpath, _, filenames in os.walk(root, onerror=raise_error):
        for name in filenames:
            path = os.path.join(dirpath, name)
            if name.endswith(".py") and os.path.isfile(path) and not os.path.islink(path):
                paths.append(os.fsencode(os.path.relpath(path, repo)))
    manifest = hashlib.sha256()
    for rel in sorted(paths):
        if time.monotonic() > deadline:
            raise ValueError("hashing took over 60s")
        digest = sha256_file(os.path.join(os.fsencode(repo), rel))
        manifest.update(b"%s  %s\n" % (digest.encode(), rel))
    return [manifest.hexdigest(), len(paths)]


def chat_template():
    # The file a checkpoint loads its template from, in loading order.
    if not os.path.isdir(model):
        raise ValueError("model path %s is not a local directory" % model)
    jinja = os.path.join(model, "chat_template.jinja")
    if os.path.isfile(jinja):
        return ["chat_template.jinja", sha256_file(jinja)]
    config_path = os.path.join(model, "tokenizer_config.json")
    if os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
        template = config.get("chat_template") if isinstance(config, dict) else None
        if template is not None:
            if not isinstance(template, str):
                template = json.dumps(template, sort_keys=True, ensure_ascii=False)
            return ["tokenizer_config.json:chat_template",
                    hashlib.sha256(template.encode("utf-8")).hexdigest()]
    return ["none", "none"]


report(["origin"], lambda: git_text("config", "--get", "remote.origin.url"))
report(["branch"], lambda: git_text("branch", "--show-current"))
report(["commit"], lambda: git_text("rev-parse", "HEAD"))
report(["dirty", "dirty_count"], worktree_status)
report(["diff_sha256"], tracked_diff)
report(["py_manifest_sha256", "py_files"], py_manifest)
report(["chat_template", "chat_template_sha256"], chat_template)
PY
    if (( status != 0 )); then
        echo "provenance_error=collector exited with status ${status}; lines above may be partial"
    fi
}

parse_args() {
    ARG_YAML=""
    ARG_LABEL=""
    ARG_DEPENDENCY=""
    ARG_ATTEMPT_DIR=""
    ARG_SUBMIT=""
    ARG_CONTROL=""
    while (( $# )); do
        case "$1" in
            --yaml) ARG_YAML="${2:?--yaml needs a value}"; shift 2 ;;
            --label) ARG_LABEL="${2:?--label needs a value}"; shift 2 ;;
            # Per submission, not per deployment: which job this one waits for
            # is a fact about this launch, so it does not belong in the YAML
            # beside the node count and the image.
            --dependency) ARG_DEPENDENCY="${2:?--dependency needs a value}"; shift 2 ;;
            --attempt-dir) ARG_ATTEMPT_DIR="${2:?--attempt-dir needs a value}"; shift 2 ;;
            --submit) ARG_SUBMIT="1"; shift ;;
            --start) ARG_CONTROL="start"; shift ;;
            --stop) ARG_CONTROL="stop"; shift ;;
            --status) ARG_CONTROL="status"; shift ;;
            -h|--help) usage; exit 0 ;;
            *) die "unknown option: $1" ;;
        esac
    done
    [[ -n "${ARG_YAML}" ]] || die "--yaml is required"
    ARG_YAML="$(readlink -f "${ARG_YAML}")"
}

# --start/--stop/--status drive a gateway; every other command parses the same
# flags and would silently ignore them. `serve.sh submit --yaml X --stop` would
# then allocate GPUs, which is the exact opposite of what was typed.
reject_control_flags() {
    [[ -z "${ARG_CONTROL}" ]] || die "--${ARG_CONTROL} only applies to \
'serve.sh gateway'; you probably meant: serve.sh gateway --yaml ${ARG_YAML} --${ARG_CONTROL}"
}

# --------------------------------------------------------------------------
# submit: build the sbatch command line from the YAML
# --------------------------------------------------------------------------
cmd_submit() {
    parse_args "$@"
    reject_control_flags
    load_config

    local log_dir="${CFG_TRACE_ROOT}/_sbatch_logs"
    mkdir -p "${log_dir}"

    local sbatch_args=(
        --job-name "${CFG_NAME}"
        --account "${CFG_ACCOUNT}"
        --partition "${CFG_PARTITION}"
        --nodes "${CFG_NODES}"
        --ntasks "${CFG_WORLD_SIZE}"
        --ntasks-per-node "${CFG_TASKS_PER_NODE}"
        --gres "gpu:${CFG_TASKS_PER_NODE}"
        --time "${CFG_TIME}"
        --output "${log_dir}/${CFG_NAME}-%j.out"
        # A requeued job reuses its job id, so the same log file: append, or
        # each requeue truncates the previous run's log.
        --open-mode append
    )
    if [[ -n "${CFG_RESERVATION}" ]]; then
        sbatch_args+=(--reservation "${CFG_RESERVATION}")
    fi
    # QoS is otherwise inherited from whatever job the submit runs inside, which
    # fails if that QoS is denied on the target partition.
    if [[ -n "${CFG_QOS}" ]]; then
        sbatch_args+=(--qos "${CFG_QOS}")
    fi
    if [[ -n "${CFG_SEGMENT}" ]]; then
        sbatch_args+=(--segment "${CFG_SEGMENT}")
    fi
    if [[ -n "${ARG_DEPENDENCY}" ]]; then
        sbatch_args+=(--dependency "${ARG_DEPENDENCY}")
    fi
    sbatch_args+=(${CFG_EXTRA_ARGS[@]+"${CFG_EXTRA_ARGS[@]}"})

    echo "${CFG_NAME}: $(topology_summary) = ${CFG_WORLD_SIZE} ranks" \
         "-> ${CFG_NODES} node(s) x ${CFG_TASKS_PER_NODE} GPU(s)"
    echo "model: ${CFG_MODEL_PATH}"
    echo "trace root: ${CFG_TRACE_ROOT}"

    local forward=(run --yaml "${ARG_YAML}")
    if [[ -n "${ARG_LABEL}" ]]; then
        forward+=(--label "${ARG_LABEL}")
    fi
    # A submit that runs inside another job (the gateway's relay, a keeper) inherits that job's
    # SLURM_MEM_PER_NODE/_CPU/_GPU, sbatch exports them into the new job, and every srun step there
    # reads them as its --mem. On a prior relays submitted by a gateway job holding 96G ran each
    # ctx step under 96G (900G granted) and were OOM-killed loading weights.
    unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
    sbatch "${sbatch_args[@]}" "${SCRIPT_PATH}" "${forward[@]}"
}

# --------------------------------------------------------------------------
# run: controller loop inside the allocation
# --------------------------------------------------------------------------
RUN_DIR=""
RUN_ID=""
CONTROL_DIR=""
server_pid=""
attempt=0
FLEET_FILE=""
FLEET_URL=""
FLEET_END_TIME=0

# Registration for the gateway, which discovers backends by listing the fleet
# directory. One file per job means a single writer per file, so nothing has to
# lock; the rename makes each update atomic, so a reader never sees half a
# record.
#
# Nothing in here may be fatal. cmd_run is the controller of a live server and
# runs under `set -e`: if a stalled filesystem could fail this function, it
# could take the server down with it. The subshell absorbs both the exit status
# and any message.
write_fleet() {
    [[ -n "${FLEET_FILE}" ]] || return 0
    local state
    state="$(head -1 "${CONTROL_DIR}/state" 2>/dev/null | tr -d '"\\' || true)"
    # The suppression wraps the group rather than the redirect: a failing
    # redirect is reported by the shell setting it up, so `> file 2>/dev/null`
    # would still print. At one heartbeat per 10s that would flood the job log.
    {
        (
            flock -x 9 || exit 0
            (
                printf '{"job_id":"%s","url":"%s","run_dir":"%s","run_id":"%s","attempt":%s,"state":"%s",' \
                    "${SLURM_JOB_ID}" "${FLEET_URL}" "${RUN_DIR}" "${RUN_ID}" "${attempt:-0}" "${state:-unknown}"
                printf '"end_time":%s,"heartbeat":%s}\n' \
                    "${FLEET_END_TIME}" "$(date +%s)"
            ) > "${FLEET_FILE}.tmp" \
                && mv -f "${FLEET_FILE}.tmp" "${FLEET_FILE}"
        ) 9>"${FLEET_FILE}.lock" || true
    } 2>/dev/null
    return 0
}

# Nothing ties this process to the allocation it serves: `run` is startable from
# outside the job by passing SLURM_JOB_ID and SLURM_JOB_NODELIST by hand, and
# Slurm reclaiming the nodes does not signal it. Such a controller keeps
# heartbeating a record that still carries the end time captured at startup, so
# a preempted 7-day allocation goes on advertising a week of remaining life. The
# gateway elects on end time, so that record outranks every live 4-hour backend,
# takes routing to a URL nobody serves, and reclaims the backend that was
# actually working. It also keeps `fleet.backends` non-empty, which is the
# condition the gateway's own recovery path waits on -- so nothing repairs it.
#
# Only a positive answer is acted on. A failing squeue means a busy or
# restarting slurmctld, which must never tear down a healthy server, so anything
# short of Slurm plainly saying this job is not running counts as alive.
job_is_gone() {
    local out rc=0
    out="$(squeue -h -j "${SLURM_JOB_ID}" -o '%T' 2>&1)" || rc=$?
    if (( rc != 0 )); then
        # An id Slurm no longer recognises is exactly what this guards against;
        # any other failure is an outage on Slurm's side, not on ours.
        [[ "${out,,}" == *"invalid job id"* ]]
        return
    fi
    # Empty output means the job left the queue. A state that is not one of
    # these is not serving either -- a requeued job runs its batch script
    # afresh, which starts a controller of its own.
    case "${out}" in
        *RUNNING*|*COMPLETING*|*CONFIGURING*) return 1 ;;
        *) return 0 ;;
    esac
}

# Preemption notice. Under PreemptParameters=send_user_signal, a job
# submitted with --signal=B:USR1@<s> is preempted by a USR1 to the batch shell
# alone, rather than a SIGTERM to every task, and runs on for its QoS GraceTime
# (20 min for normal QoS) with its EndTime moved to the end of that grace. The
# registration still carries the end time read at startup, so the gateway would
# keep routing new conversations here until the job vanished, and every request
# in flight then would fail. Advertising the new end time makes the gateway
# treat this backend like any other that is about to end: no new
# conversations, and pins move off within its --request-margin.
#
# Returns 0 when the end time moved earlier. The same signal also arrives <s>
# seconds before an ordinary wall clock, where it has not moved.
refresh_end_time() {
    local raw new
    raw="$(squeue -h -j "${SLURM_JOB_ID}" -o '%e' 2>/dev/null || true)"
    new="$(date -d "${raw:-x}" +%s 2>/dev/null || echo 0)"
    if (( new <= 0 )) || { (( FLEET_END_TIME > 0 )) && (( new >= FLEET_END_TIME )); }; then
        return 1
    fi
    echo "$(date -u '+%F %T')Z: Slurm moved the end of job ${SLURM_JOB_ID} to" \
         "$(date -d "@${new}" '+%F %T') (was $(date -d "@${FLEET_END_TIME}" '+%F %T' \
         2>/dev/null || echo unknown)); advertising it so the gateway drains this backend"
    FLEET_END_TIME="${new}"
    write_fleet
    return 0
}

# --- registering with a gateway that does not share this filesystem --------
# write_fleet above is the normal mechanism and needs one: the gateway reads the
# directory this job writes into. A gateway that outlives the scheduler cannot
# be inside the cluster, and then it cannot see that directory at all, so it
# offers an endpoint that writes the same record on a backend's behalf.
#
# Repeated rather than announced once, for exactly the reason write_fleet
# repeats. A gateway that restarts comes up with an empty fleet directory, and
# with nothing rewriting the record this backend would be gone for good. Every
# sixth heartbeat, so a restart costs at most a minute of invisibility.
#
# The gateway probes the address before accepting, so a failure here usually
# means it cannot reach this node -- which is worth seeing and never worth
# taking the deployment down for. Reported only when the outcome changes,
# because the weights take minutes to load and the probe fails for all of it.
GW_REGISTERED=""
# `,"pool":"<name>"` when the deployment names a gateway pool, else nothing.
gateway_pool_field() {
    [[ -z "${CFG_GATEWAY_POOL}" ]] || printf ',"pool":"%s"' "${CFG_GATEWAY_POOL}"
}

register_gateway() {
    [[ -n "${CFG_GATEWAY_REGISTER_URL}" ]] || return 0
    local state out
    state="$(head -1 "${CONTROL_DIR}/state" 2>/dev/null | tr -d '"\\' || true)"
    if out="$(curl -fsS -m 20 -X POST \
            -H "x-api-key: ${CFG_GATEWAY_API_KEY}" \
            -H 'content-type: application/json' \
            --data-binary "$(printf '{"job_id":"%s","url":"%s","run_dir":"%s","run_id":"%s","state":"%s"%s}' \
                "${SLURM_JOB_ID}" "${FLEET_URL}" "${RUN_DIR}" "${RUN_ID}" "${state:-unknown}" \
                "$(gateway_pool_field)")" \
            "${CFG_GATEWAY_REGISTER_URL}/_gateway/backend" 2>&1)"; then
        [[ "${GW_REGISTERED}" == "yes" ]] || echo "registered with ${CFG_GATEWAY_REGISTER_URL}"
        GW_REGISTERED="yes"
    else
        [[ "${GW_REGISTERED}" == "no" ]] || echo "gateway registration failing: ${out}"
        GW_REGISTERED="no"
    fi
    return 0
}

deregister_gateway() {
    [[ -n "${CFG_GATEWAY_REGISTER_URL}" ]] || return 0
    # Best effort, like clear_fleet: a SIGKILLed job never reaches this, and the
    # gateway's probe retires an address that stops answering anyway.
    curl -fsS -m 10 -X POST \
        -H "x-api-key: ${CFG_GATEWAY_API_KEY}" \
        -H 'content-type: application/json' \
        --data-binary "$(printf '{"job_id":"%s","force":true%s}' "${SLURM_JOB_ID}" \
            "$(gateway_pool_field)")" \
        "${CFG_GATEWAY_REGISTER_URL}/_gateway/backend/remove" >/dev/null 2>&1 || true
    return 0
}

# Deregistration is best effort by design: a job killed with SIGKILL never gets
# here, so the gateway ages entries out by heartbeat rather than trusting this.
clear_fleet() {
    [[ -n "${FLEET_FILE}" ]] || return 0
    {
        (
            flock -x 9 || exit 0
            rm -f "${FLEET_FILE}" "${FLEET_FILE}.tmp" 2>/dev/null || true
        ) 9>"${FLEET_FILE}.lock" || true
    } 2>/dev/null
    return 0
}

on_exit() {
    stop_server
    clear_fleet
    deregister_gateway
}

stop_server() {
    if [[ -z "${server_pid}" ]]; then
        return
    fi
    printf '%s\n' "stopping attempt ${attempt}" > "${CONTROL_DIR}/state"
    if kill -0 "${server_pid}" 2>/dev/null; then
        kill -TERM "${server_pid}" 2>/dev/null || true
    fi
    wait "${server_pid}" 2>/dev/null || true
    server_pid=""
    rm -f "${CONTROL_DIR}/server_pid"
}

start_attempt() {
    local attempt_dir
    stop_server
    attempt=$((attempt + 1))
    attempt_dir="${RUN_DIR}/attempt-$(printf '%03d' "${attempt}")"
    mkdir -p "${attempt_dir}"
    # Snapshot every engine config this attempt runs on, so the attempt stays
    # replayable after the deployment YAML moves on. The generated
    # disagg_config.yaml is written by launch, which knows the node names.
    if [[ "${CFG_DISAGG}" == "1" ]]; then
        cp "${CFG_CTX_CONFIG}" "${attempt_dir}/ctx_config.yaml"
        cp "${CFG_GEN_CONFIG}" "${attempt_dir}/gen_config.yaml"
    else
        cp "${CFG_SERVER_CONFIG}" "${attempt_dir}/server_config.yaml"
    fi
    # The code is snapshotted per attempt too: each one reinstalls the repo,
    # so an edit made before a restart is what that attempt runs.
    provenance "${CFG_REPO_DIR}" "${CFG_MODEL_PATH}" > "${attempt_dir}/provenance.txt" || true

    local start_lock_rc=0
    (
        flock -x 9 || exit 1
        if [[ -f "${CONTROL_DIR}/quit" ]]; then
            exit 75
        fi
        printf '%s\n' "${attempt}" > "${CONTROL_DIR}/attempt" || exit 1
        printf '%s\n' "${attempt_dir}" > "${CONTROL_DIR}/current_attempt_dir" || exit 1
        printf '%s\n' "starting attempt ${attempt}" > "${CONTROL_DIR}/state" || exit 1
    ) 9>"${CONTROL_DIR}/.quit.lock" || start_lock_rc=$?
    if (( start_lock_rc == 75 )); then
        echo "quit requested; aborting start of attempt ${attempt}"
        return 0
    elif (( start_lock_rc != 0 )); then
        return "${start_lock_rc}"
    fi

    "${SCRIPT_PATH}" launch \
        --yaml "${ARG_YAML}" --attempt-dir "${attempt_dir}" \
        > "${attempt_dir}/launcher.log" 2>&1 &
    server_pid=$!
    (
        flock -x 9 || exit 1
        printf '%s\n' "${server_pid}" > "${CONTROL_DIR}/server_pid" || exit 1
        printf '%s\n' "running attempt ${attempt}" > "${CONTROL_DIR}/state" || exit 1
    ) 9>"${CONTROL_DIR}/.quit.lock"
    write_fleet
    echo "started attempt ${attempt} with launcher PID ${server_pid}"
}

# Print the given nodes grouped by topology block, and by name within a block.
#
# Workers are cut from the node list in order, so a worker stays inside one
# block (one NVL72 rack, one NVLink domain) only if each block's nodes are
# adjacent in that list. --segment keeps every segment inside one block, but
# under TopologyParam=BlockAsNodeRank SLURM_JOB_NODELIST follows node rank,
# which can interleave blocks: a three-segment allocation came back as one node
# of rack d006, four of d002, the other three of d006, four of d025. Sorting by
# name within a block also puts first in each slice the node srun runs task 0
# on. If any node reports no Topology, the order is left as Slurm gave it.
order_nodes_by_block() {
    local listed
    listed="$(scontrol show node -o "$(IFS=,; echo "$*")" 2>/dev/null | awk '
        {
            name = ""; block = ""
            for (i = 1; i <= NF; i++) {
                if ($i ~ /^NodeName=/) name = substr($i, 10)
                else if ($i ~ /^Topology=/) block = substr($i, 10)
            }
            if (name == "" || block == "" || block == "(null)") { missing = 1; exit }
            print block "\t" name
        }
        END { if (missing) exit 1 }')" || listed=""
    if [[ -z "${listed}" || "$(wc -l <<< "${listed}")" -ne "$#" ]]; then
        printf '%s\n' "$@"
        return
    fi
    sort -t $'\t' -k1,1V -k2,2V <<< "${listed}" | cut -f2
}

process_start_restart_markers() {
    local started_in_tick=0
    if [[ -f "${CONTROL_DIR}/quit" ]]; then
        return 0
    fi
    if [[ -f "${CONTROL_DIR}/start" ]]; then
        rm -f "${CONTROL_DIR}/start"
        start_attempt
        started_in_tick=1
    fi

    if [[ -f "${CONTROL_DIR}/restart" ]]; then
        local claimed_restart="${CONTROL_DIR}/.restart.claimed.$$.${RANDOM}"
        if mv -f "${CONTROL_DIR}/restart" "${claimed_restart}" 2>/dev/null; then
            local marker_size=""
            marker_size="$(wc -c < "${claimed_restart}" 2>/dev/null | tr -d '[:space:]')" || marker_size=""
            if [[ "${marker_size}" == "0" ]]; then
                rm -f "${claimed_restart}"
                if (( ! started_in_tick )) && [[ ! -f "${CONTROL_DIR}/quit" ]]; then
                    start_attempt
                    started_in_tick=1
                fi
            elif [[ "${marker_size}" =~ ^[1-9][0-9]*$ ]]; then
                local req_run_id="" req_attempt="" req_state="" extra_line=""
                if {
                    IFS= read -r req_run_id \
                        && IFS= read -r req_attempt \
                        && IFS= read -r req_state \
                        && ! { IFS= read -r extra_line || [[ -n "${extra_line}" ]]; }
                } < "${claimed_restart}"; then
                    req_run_id="${req_run_id%$'\r'}"
                    req_attempt="${req_attempt%$'\r'}"
                    req_state="${req_state%$'\r'}"
                    rm -f "${claimed_restart}"
                    if [[ -z "${req_run_id}" || -z "${req_attempt}" || -z "${req_state}" ]]; then
                        echo "ignoring malformed restart marker"
                    elif [[ "${req_attempt}" != "--no-attempt" && ! "${req_attempt}" =~ ^[0-9]+$ ]]; then
                        echo "ignoring malformed restart marker (attempt=${req_attempt})"
                    else
                        local restart_ok=1
                        if (( started_in_tick )) || [[ -n "${server_pid}" ]] || [[ -f "${CONTROL_DIR}/quit" ]]; then
                            restart_ok=0
                        fi
                        if (( restart_ok )); then
                            if [[ "${req_run_id}" == "--no-run-id" ]]; then
                                [[ -z "${RUN_ID}" ]] || restart_ok=0
                            elif [[ "${req_run_id}" != "${RUN_ID}" ]]; then
                                restart_ok=0
                            fi
                        fi
                        if (( restart_ok )); then
                            if [[ "${req_attempt}" == "--no-attempt" ]]; then
                                [[ -z "${attempt:-}" || "${attempt}" == "0" ]] || restart_ok=0
                            elif [[ "${req_attempt}" != "${attempt}" ]]; then
                                restart_ok=0
                            fi
                        fi
                        if (( restart_ok )); then
                            local live_state=""
                            if [[ -f "${CONTROL_DIR}/state" ]]; then
                                live_state="$(head -1 "${CONTROL_DIR}/state" | tr -d '\r\n')"
                            fi
                            [[ "${live_state}" == "${req_state}" ]] || restart_ok=0
                        fi
                        if (( restart_ok )); then
                            start_attempt
                            started_in_tick=1
                        else
                            echo "ignoring stale restart (req_run_id=${req_run_id} req_attempt=${req_attempt} req_state=${req_state} live_run_id=${RUN_ID} live_attempt=${attempt})"
                        fi
                    fi
                else
                    echo "ignoring unreadable or truncated restart marker"
                    rm -f "${claimed_restart}"
                fi
            else
                mv -n "${claimed_restart}" "${CONTROL_DIR}/restart" 2>/dev/null \
                    || rm -f "${claimed_restart}"
            fi
        fi
    fi
}

cmd_run() {
    parse_args "$@"
    reject_control_flags
    : "${SLURM_JOB_ID:?serve.sh run must execute inside a Slurm allocation}"
    : "${SLURM_JOB_NODELIST:?serve.sh run must execute inside a Slurm allocation}"
    load_config

    # Validate the allocation before creating anything under the trace root.
    local nodes
    mapfile -t nodes < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
    if [[ "${#nodes[@]}" -ne "${CFG_NODES}" ]]; then
        die "allocation has ${#nodes[@]} node(s); ${CFG_NAME} needs ${CFG_NODES}" \
            "($(topology_summary) over ${CFG_TASKS_PER_NODE} GPUs per node)"
    fi
    mapfile -t nodes < <(order_nodes_by_block "${nodes[@]}")

    # user_MMDDHH_slurmjob_jobname, shared across every attempt of this job.
    # Date-partitioned: <root>/runs/2026-08/19/serli_081914_... . The flat
    # layout reached 122 sibling directories, which made finding a specific run
    # a matter of reading job ids. Nothing globs the trace root itself -- the
    # gateway only reads _fleet/<deployment>/*.json, and every consumer takes
    # an absolute run directory -- so the extra levels are free.
    #
    # The runs/ level exists so that it, alone, can be a symlink: the run
    # directories are the bulk (~7 GiB a day) and can then be billed to a
    # different Lustre project quota than _fleet and _sbatch_logs, which are
    # kilobytes and must stay wherever the running gateway found them. One
    # trace.root either way -- the split, if any, is made on disk, not in YAML.
    RUN_DIR="${CFG_TRACE_ROOT}/$(date +%Y-%m)/$(date +%d)/${USER}_$(date +%m%d%H)_${SLURM_JOB_ID}_${CFG_NAME}"
    if [[ -n "${ARG_LABEL}" ]]; then
        RUN_DIR="${RUN_DIR}_${ARG_LABEL}"
    fi
    CONTROL_DIR="${RUN_DIR}/control"
    mkdir -p "${CONTROL_DIR}"

    # A requeued job runs this controller again under the same job id, and a
    # requeue within the same hour lands on the same RUN_DIR. The new run used
    # to start over at attempt-001: it truncated the previous run's launcher,
    # server and worker logs and wrote its request traces into the same
    # attempt. On 10-09 that erased the only server-side record of two cluster runs
    # that ended in NODE_FAIL. Number this run's attempts after the ones
    # already here, and keep the previous run's deployment snapshot and
    # metadata beside the new ones.
    local existing previous_attempt kept
    for existing in "${RUN_DIR}"/attempt-[0-9][0-9][0-9]; do
        [[ -d "${existing}" ]] || continue
        previous_attempt="${existing##*attempt-}"
        if (( 10#${previous_attempt} > attempt )); then
            attempt=$(( 10#${previous_attempt} ))
        fi
    done
    # Kept as <name>.before-run-<k>, k the first index free for that file, so
    # no earlier copy is ever overwritten: not by a second requeue within the
    # same second, nor by a controller that died halfway through this loop.
    for existing in deployment.yaml run_metadata.txt server_url; do
        [[ -f "${RUN_DIR}/${existing}" ]] || continue
        kept=1
        while [[ -e "${RUN_DIR}/${existing}.before-run-${kept}" ]]; do
            kept=$(( kept + 1 ))
        done
        mv -n "${RUN_DIR}/${existing}" "${RUN_DIR}/${existing}.before-run-${kept}"
        if [[ -e "${RUN_DIR}/${existing}" ]]; then
            # Serving matters more than this copy: say so and carry on.
            echo "WARNING: could not keep ${RUN_DIR}/${existing}; this run overwrites it"
        fi
    done
    if (( attempt > 0 )); then
        echo "run dir already holds ${attempt} attempt(s) of an earlier run of job" \
             "${SLURM_JOB_ID}; this run starts at attempt $(( attempt + 1 ))"
    fi

    # The server config is snapshotted per attempt, not here: it can be edited
    # between a stop and the next start, and the attempt copy is what ran.
    cp "${ARG_YAML}" "${RUN_DIR}/deployment.yaml"
    {
        echo "name=${CFG_NAME}"
        echo "model=${CFG_MODEL_KEY}"
        echo "model_path=${CFG_MODEL_PATH}"
        echo "container=${CFG_IMAGE}"
        echo "topology=$(topology_summary) on ${CFG_NODES}x${CFG_TASKS_PER_NODE}"
        echo "nodes=$(IFS=,; echo "${nodes[*]}")"
        provenance "${CFG_REPO_DIR}" "${CFG_MODEL_PATH}"
    } > "${RUN_DIR}/run_metadata.txt"

    echo "http://$(proxy_host_of "${nodes[@]}"):${CFG_PORT}" > "${RUN_DIR}/server_url"
    printf '%s\n' "${SLURM_JOB_ID}" > "${CONTROL_DIR}/job_id"
    printf '%s\n' "${nodes[@]}" > "${CONTROL_DIR}/nodes"
    if [[ -r /proc/sys/kernel/random/uuid ]]; then
        RUN_ID="$(tr -d '"\\ \t\r\n' < /proc/sys/kernel/random/uuid 2>/dev/null || true)"
    fi
    if [[ -z "${RUN_ID}" ]]; then
        RUN_ID="$(date +%s%N 2>/dev/null || date +%s)-$$-${RANDOM}"
    fi
    (
        flock -x 9
        rm -f "${CONTROL_DIR}/start" "${CONTROL_DIR}/restart" \
            "${CONTROL_DIR}/stop" "${CONTROL_DIR}/quit"
        printf '%s\n' "${attempt}" > "${CONTROL_DIR}/attempt"
        tmp_run_id="$(mktemp "${CONTROL_DIR}/.run_id.XXXXXX")"
        if ! printf '%s\n' "${RUN_ID}" > "${tmp_run_id}" \
                || ! mv -f "${tmp_run_id}" "${CONTROL_DIR}/run_id"; then
            rm -f "${tmp_run_id}"
            die "failed to write run_id marker: ${CONTROL_DIR}/run_id"
        fi
    ) 9>"${CONTROL_DIR}/.quit.lock"

    # The gateway ranks backends by end time, so a successor automatically wins
    # the election once it is healthy. Slurm >= 20.11 puts the timestamp in the
    # job environment; ask the controller only when it is missing. Neither path
    # may fail the run -- an unknown end time costs the gateway its relay
    # timing, not the ability to route to this server.
    FLEET_END_TIME="${SLURM_JOB_END_TIME:-}"
    if [[ -z "${FLEET_END_TIME}" ]]; then
        FLEET_END_TIME="$(squeue -h -j "${SLURM_JOB_ID}" -o '%e' 2>/dev/null || true)"
        FLEET_END_TIME="$(date -d "${FLEET_END_TIME:-x}" +%s 2>/dev/null || echo 0)"
    fi
    # An address, not a name. The gateway has to reach this, and it does not
    # have to be on this cluster -- the whole reason it runs elsewhere is that a
    # job has a wall clock and the URL it serves must not. A scheduler node name
    # resolves here and nowhere else, so registering one gives a gateway on
    # another cluster an address it cannot probe, cannot proxy to, and reports
    # as simply unhealthy. Measured: a backend answering /health locally with
    # 200 sat unhealthy in a gateway that could reach its IP perfectly well.
    #
    # It is also one fewer resolution on the request path, which is what this
    # was first going to be changed for.
    # ahostsv4, not hosts: `getent hosts` returns whichever family comes first,
    # and these nodes have IPv6-only RoCE VFs, so it can be a v6 address. The
    # gateway parses a registration with ^http://([^:/]+):(\d+)$ -- a v6
    # address is all colons and is rejected outright, which reads as a backend
    # that never appeared rather than as a bad address.
    local proxy_host
    proxy_host="$(proxy_host_of "${nodes[@]}")"
    local -a proxy_ips=()
    mapfile -t proxy_ips < <(getent ahostsv4 "${proxy_host}" 2>/dev/null | awk '!seen[$1]++ {print $1}')
    fleet_host="${proxy_ips[0]:-}"
    if (( ${#proxy_ips[@]} > 1 )); then
        local bcast_ip="" cand_ip=""
        if command -v scontrol >/dev/null 2>&1; then
            bcast_ip="$(scontrol show node "${proxy_host}" 2>/dev/null                 | grep -oE 'BcastAddr=[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+'                 | head -n 1 | cut -d= -f2 || true)"
        fi
        if [[ -n "${bcast_ip}" ]]; then
            fleet_host="${bcast_ip}"
        else
            for cand_ip in "${proxy_ips[@]}"; do
                if ping -c 1 -W 1 "${cand_ip}" >/dev/null 2>&1; then
                    fleet_host="${cand_ip}"
                    break
                fi
            done
        fi
    fi
    if [[ -z "${fleet_host}" ]]; then
        # Nothing is lost by falling back: a gateway sharing this cluster
        # resolves the name, and one that does not was never going to work
        # here anyway. Say so, because the symptom otherwise is silence.
        echo "WARNING: cannot resolve ${proxy_host} to an address; registering the name"
        fleet_host="${proxy_host}"
    fi
    FLEET_URL="http://${fleet_host}:${CFG_PORT}"
    FLEET_FILE="${CFG_FLEET_DIR}/${SLURM_JOB_ID}.json"

    mkdir -p "${CFG_FLEET_DIR}" 2>/dev/null || true

    echo "run dir: ${RUN_DIR}"
    echo "server:  http://${nodes[0]}:${CFG_PORT}"
    echo "fleet:   ${FLEET_FILE} (ends $(date -d "@${FLEET_END_TIME}" '+%F %T' \
        2>/dev/null || echo unknown))"

    trap on_exit EXIT
    trap 'exit 0' INT TERM
    # Untrapped, a USR1 would kill this shell, and the EXIT trap would take the
    # server down with it: exactly the loss the preemption notice exists to
    # avoid. The handler only counts; the loop below does the work, a few times,
    # in case Slurm signals before it has published the new end time.
    local preempt_checks=0
    trap 'preempt_checks=5' USR1
    touch "${CONTROL_DIR}/start"
    write_fleet

    local tick=0 reg_tick=0
    while true; do
        if (( preempt_checks > 0 )); then
            preempt_checks=$(( preempt_checks - 1 ))
            if refresh_end_time; then
                preempt_checks=0
            elif (( preempt_checks == 0 )); then
                echo "$(date -u '+%F %T')Z: USR1 from Slurm, but the end time has not" \
                     "moved ($(date -d "@${FLEET_END_TIME}" '+%F %T' 2>/dev/null || echo unknown))"
            fi
        fi

        if [[ -f "${CONTROL_DIR}/quit" ]]; then
            local claimed_quit="${CONTROL_DIR}/.quit.claimed.$$.${RANDOM}"
            if mv -f "${CONTROL_DIR}/quit" "${claimed_quit}" 2>/dev/null; then
                local quit_content=""
                if quit_content="$(cat "${claimed_quit}")"; then
                    local quit_target=""
                    quit_target="${quit_content%%$'\n'*}"
                    quit_target="${quit_target%$'\r'}"
                    rm -f "${claimed_quit}"
                    if [[ -z "${quit_target}" || "${quit_target}" == "${RUN_ID}" ]]; then
                        # Stop first: the EXIT trap would otherwise overwrite the final state.
                        stop_server
                        printf '%s\n' "quit; allocation released" > "${CONTROL_DIR}/state"
                        exit 0
                    fi
                    echo "ignoring stale quit for run_id=${quit_target} (current run_id=${RUN_ID})"
                else
                    mv -n "${claimed_quit}" "${CONTROL_DIR}/quit" 2>/dev/null \
                        || rm -f "${claimed_quit}"
                fi
            fi
        fi

        if [[ -f "${CONTROL_DIR}/stop" ]]; then
            rm -f "${CONTROL_DIR}/stop"
            stop_server
            printf '%s\n' "stopped; allocation retained" > "${CONTROL_DIR}/state"
        fi

        process_start_restart_markers

        if [[ -n "${server_pid}" ]] && ! kill -0 "${server_pid}" 2>/dev/null; then
            local rc=0
            wait "${server_pid}" || rc=$?
            printf '%s\n' "attempt ${attempt} exited with status ${rc}; allocation retained" \
                > "${CONTROL_DIR}/state"
            server_pid=""
            rm -f "${CONTROL_DIR}/server_pid"
        fi

        # Every fifth turn, so the heartbeat lands every 10s while the loop
        # stays at 2s for the control files. The gateway only needs this to
        # notice a job that vanished without deregistering -- a backend that is
        # merely unhealthy is caught much sooner by /health probing.
        #
        # Written as an assignment on purpose: `(( tick++ ))` returns 1 when the
        # value is 0, which under `set -e` would kill the controller on the
        # first turn.
        tick=$(( (tick + 1) % 5 ))
        if [[ "${tick}" -eq 0 ]]; then
            # Checked before the heartbeat, never after: a controller that has
            # outlived its allocation must stop advertising rather than publish
            # one more record. clear_fleet runs here as well as in the EXIT
            # trap, so a stop_server that blocks cannot leave the registration
            # behind.
            if job_is_gone; then
                printf '%s\n' "allocation gone; controller exiting" \
                    > "${CONTROL_DIR}/state"
                clear_fleet
                echo "Slurm job ${SLURM_JOB_ID} is no longer running; exiting"
                exit 0
            fi
            write_fleet
            # Every sixth heartbeat: often enough that a gateway restart costs
            # a minute of invisibility, rare enough that its probe-on-register
            # is not a second health loop.
            reg_tick=$(( (reg_tick + 1) % 6 ))
            [[ "${reg_tick}" -eq 1 ]] && register_gateway
        fi

        sleep 2
    done
}

# --------------------------------------------------------------------------
# launch: one server attempt (any node count)
# --------------------------------------------------------------------------
LAUNCH_NODES=()

# The node that hosts the public port: node 0, or the last allocation node when
# server.disagg.proxy_node is "last" (see launch_disagg). Every published address
# (server_url, fleet registration, log line) must use this, not ${nodes[0]}.
proxy_host_of() {
    local -a all=("$@")
    if [[ "${CFG_PROXY_NODE:-first}" == "last" && ${#all[@]} -gt 0 ]]; then
        printf '%s' "${all[$((${#all[@]} - 1))]}"
    else
        printf '%s' "${all[0]}"
    fi
}

cleanup_workers() {
    local signal node
    for signal in TERM KILL; do
        for node in "${LAUNCH_NODES[@]}"; do
            ssh "${node}" "
                pkill -${signal} -f '[t]ensorrt_llm.llmapi.mgmn_' || true
                pkill -${signal} -f '[t]rtllm-llmapi-launch.*${CFG_PROC_PATTERN}' || true
                pkill -${signal} -f '[t]rtllm-serve.*${CFG_PROC_PATTERN}' || true
                pkill -${signal} -f '[t]rtllm-serve disaggregated.*${CFG_NAME}' || true
                pkill -${signal} -f '[e]tcd --name ${CFG_NAME}-${SLURM_JOB_ID}' || true
            " || true
        done
        if [[ "${signal}" == "TERM" ]]; then
            sleep 5
        fi
    done
}

# printf %q quotes far more than a shell needs (commas included), which turns a
# long srun line into noise. Quote only what actually requires it.
shell_quote() {
    if [[ "$1" =~ ^[A-Za-z0-9_@%+=:,./-]+$ ]]; then
        printf '%s' "$1"
    else
        printf '%q' "$1"
    fi
}

# One flag per line, each keeping its value: the record is meant to be read as
# well as replayed.
format_cmd() {
    local arg line=""
    for arg in "$@"; do
        if [[ -z "${line}" ]]; then
            line="$(shell_quote "${arg}")"
        elif [[ "${arg}" == -* ]]; then
            printf '%s \\\n    ' "${line}"
            line="$(shell_quote "${arg}")"
        else
            line+=" $(shell_quote "${arg}")"
        fi
    done
    printf '%s\n' "${line}"
}

cmd_launch() {
    parse_args "$@"
    reject_control_flags
    [[ -n "${ARG_ATTEMPT_DIR}" ]] || die "--attempt-dir is required"
    : "${SLURM_JOB_ID:?serve.sh launch must execute inside a Slurm allocation}"
    load_config

    local attempt_dir="${ARG_ATTEMPT_DIR}"
    local run_dir nodelist
    run_dir="$(dirname "${attempt_dir}")"
    mapfile -t LAUNCH_NODES < "${run_dir}/control/nodes"
    nodelist="$(IFS=,; echo "${LAUNCH_NODES[*]}")"

    local config_file="${attempt_dir}/server_config.yaml"
    local container_name="${CFG_NAME}-${SLURM_JOB_ID}"

    # Upstream retired the pull-based /perf_metrics endpoint in favour of a
    # writer that appends JSONL from inside each serving process, so the
    # directory has to be named in the engine config rather than polled. Only
    # this attempt knows its own path, which is why it is appended to the
    # snapshot instead of living in the checked-in config.
    #
    # Appended here rather than beside the cp in start_attempt so that a
    # restart is enough to pick the change up: the controller is a long-lived
    # bash process still running whichever serve.sh it started with, while
    # launch is re-exec'd per attempt and always reads the current file.
    # Idempotent because a relaunch onto an existing attempt directory must not
    # leave two keys behind -- the later one would silently win.
    local perf_dir="${attempt_dir}/perf_metrics"
    local cfg
    mkdir -p "${perf_dir}"
    for cfg in "${attempt_dir}"/{ctx,gen,server}_config.yaml; do
        [[ -f "${cfg}" ]] || continue
        grep -q '^perf_metrics_output_dir:' "${cfg}" && continue
        # The leading newline guards a source config with no trailing one.
        printf '\nperf_metrics_output_dir: %s\n' "${perf_dir}" >> "${cfg}"
    done
    # Capture records raw /v1/messages bodies, which is what you want while
    # bringing a model up and not what you want once the URL is shared: every
    # user's prompts would land in this run directory. Both paths follow the
    # attempt directory; server.capture in the deployment YAML turns them off.
    local export_env="ALL,${CFG_ENV}"
    if [[ "${CFG_CAPTURE}" == "1" ]]; then
        # This checkout's request-trace dump. One variable, one directory:
        # tensorrt_llm/serve/request_trace.py writes <UTC hour>/requests-<pid>.jsonl
        # at handler entry and <UTC hour>/responses-<pid>.jsonl when the response
        # ends, e.g. 2026-09-03T14/. The client session is a field on each line,
        # not a directory, so grouping a conversation is a jq filter rather than
        # a listing; unattributable requests carry session "_no_session".
        #
        # The pid in the name matters here specifically: this variable goes into
        # export_env, so every rank of every srun below inherits it, and the hour
        # bucket is the same for all of them. Without the pid two nodes would
        # append to one file and splice each other's JSON lines.
        #
        # Both frontends are wired to it -- openai_disagg_server.py for the proxy
        # the clients actually reach, openai_server.py for each worker -- and it
        # stays inert while the variable is unset.
        #
        # It replaces TRTLLM_ANTHROPIC_AUDIT_LOG, TRTLLM_ANTHROPIC_BENCH_CAPTURE_DIR,
        # TRTLLM_OPENAI_BENCH_CAPTURE_DIR and TRTLLM_TOOL_PARSE_TRACE, which
        # this script used to set. Nothing in this checkout reads any of those
        # four, so they produced no files and no error -- the capture banner
        # printed and the run recorded nothing.
        #
        # Same exposure as the variables it replaces: the directory holds other
        # people's prompts once the URL is shared, so it stays gated on
        # server.capture rather than following the run unconditionally.
        local request_trace_dir="${attempt_dir}/request_trace"
        if [[ -n "${CFG_REQUEST_TRACE_ROOT}" ]]; then
            # The traces are the one output another team consumes, so they can
            # live outside this deployment's tree. Everything that reads them
            # -- analysis/, rollup_store.py, the dashboard collectors -- looks
            # under the attempt directory, so the variable keeps pointing there
            # and a symlink carries the bytes across. Namespaced by run and
            # attempt for the same reason the run directory is: two runs
            # writing one hour bucket would interleave.
            # The run name comes from the attempt directory's parent, not from
            # RUN_DIR. `serve.sh launch` is its own process -- cmd_run sets
            # RUN_DIR, cmd_launch never does -- so RUN_DIR is the empty string
            # here and `basename ""` is empty too. The path then loses its run
            # component silently, and every instance in the fleet writes into
            # one `<root>/attempt-001`, interleaving hour buckets from thirty
            # deployments with pid-named files that can collide across nodes.
            local run_name
            run_name="$(basename "$(dirname "${attempt_dir}")")"

            # Resolve before use. a symlinked shared mount on
            # this cluster and only the latter is bind-mounted, so a symlinked
            # path resolves to nothing inside the container: writes fail, the
            # directory reads as empty, and nothing reports it. The traces are
            # training data, so silence here is the expensive failure.
            local trace_root="${CFG_REQUEST_TRACE_ROOT}"
            if [[ -e "${trace_root}" ]]; then
                trace_root="$(readlink -f "${trace_root}")"
            fi

            local remote="${trace_root}/${run_name}/$(basename "${attempt_dir}")"
            if mkdir -p "${remote}" 2>/dev/null; then
                ln -sfn "${remote}" "${request_trace_dir}"
                echo "request traces -> ${remote}"
                # Prove the container will be able to follow that symlink. Every
                # mount is <host>:<container>, and the workers only ever see the
                # host side at the same path, so a target outside all of them is
                # a directory the server cannot write and will not complain
                # about.
                local mount_spec host_side covered=""
                IFS=',' read -ra _mounts <<< "${CFG_MOUNTS}"
                for mount_spec in "${_mounts[@]}"; do
                    host_side="${mount_spec%%:*}"
                    [[ -n "${host_side}" && "${remote}" == "${host_side}"/* ]] && covered=1
                done
                if [[ -z "${covered}" ]]; then
                    echo "WARNING: ${remote} is under none of the container mounts (${CFG_MOUNTS})."
                    echo "WARNING: the workers will not be able to write request traces there, and"
                    echo "WARNING: will not report an error. Add the mount, or point"
                    echo "WARNING: trace.request_root at a path that is already mounted."
                fi
            else
                # Not fatal: a run that records locally is worth more than one
                # that does not start. Loud, because the traces are the point.
                echo "WARNING: cannot create ${remote}; request traces stay under the attempt"
            fi
        fi
        export_env+=",TRTLLM_REQUEST_TRACE_DIR=${request_trace_dir}"
        # The attempt's provenance, beside the traces it describes. The file
        # is written by cmd_run before this launch; a reader of the trace tree
        # should not have to find the deployment tree to learn which code
        # produced an hour of records. Failure to copy is not failure to serve.
        if [[ -f "${attempt_dir}/provenance.txt" ]]; then
            mkdir -p "${request_trace_dir}" 2>/dev/null || true
            cp -f "${attempt_dir}/provenance.txt" "${request_trace_dir}/provenance.txt" 2>/dev/null \
                || echo "WARNING: cannot copy provenance.txt beside the request traces"
        fi
    fi
    # Every record this attempt writes -- request trace, raw output, writer
    # sidecars -- carries the attempt's build id: the first twelve hex digits of
    # py_manifest_sha256, which covers every tensorrt_llm/**/*.py the workers
    # import, untracked edits included. provenance.txt has it per attempt; the
    # id puts it on each line, so shards that span a restart stay attributable
    # and a reader never has to pair a record with a directory to learn what
    # parser wrote it. The full file is also handed over for the writer's
    # sidecar. Unknown provenance leaves both unset rather than inventing one.
    local build_id=""
    if [[ -f "${attempt_dir}/provenance.txt" ]]; then
        build_id="$(sed -n 's/^py_manifest_sha256=//p' "${attempt_dir}/provenance.txt" | head -1)"
        build_id="${build_id:0:12}"
        # Twelve hex digits or nothing: the collector writes `unknown` (or an
        # error text) when it cannot hash the tree, and neither may be exported
        # as if it named a build.
        if [[ ! "${build_id}" =~ ^[0-9a-f]{12}$ ]]; then
            build_id=""
        else
            export_env+=",TRTLLM_PROVENANCE_FILE=${attempt_dir}/provenance.txt"
        fi
    fi
    if [[ -n "${build_id}" ]]; then
        export_env+=",TRTLLM_BUILD_ID=${build_id}"
        echo "build id ${build_id}"
    else
        echo "WARNING: no provenance for this attempt; records carry no build_id"
    fi
    # What the model emitted, before the reasoning and tool parsers had it. The
    # request trace above keeps the wire payload, which is what those parsers
    # made of the text; when one drops a tool call the text it was looking at is
    # already gone, so the two are read together and joined on the engine
    # request id -- it reaches the client inside the response id
    # ("chatcmpl-<id>"), so it is in the traced body, and it is what the hook is
    # keyed on.
    #
    # Deliberately not gated on server.capture, which is true everywhere and
    # true by default: this writes on the generation path of a fleet that may be
    # under load, and a deployment debugging a parser opts in.
    #
    # Written into the request-trace directory when there is one, so the hour
    # bucket that holds requests-<pid>.jsonl and responses-<pid>.jsonl also
    # holds raw-<pid>.jsonl and normalize-<pid>.jsonl: the native text is the
    # half of the evidence that settles what the parser did to a tool call,
    # and a training export that reads the traces under trace.request_root
    # must not have to know about this deployment's tree to find it. The file
    # names do not collide -- four prefixes, one pid suffix -- and the hook
    # creates the same <UTC hour>/ directories the trace writer does. Without
    # capture it stays under the attempt directory as before.
    #
    # Same pid-per-file reasoning as the trace, and it matters more here -- with
    # post-processing workers enabled the hook runs in those processes rather
    # than the server's, so one node writes several of these.
    if [[ "${CFG_RAW_OUTPUT}" == "1" ]]; then
        if [[ "${CFG_CAPTURE}" == "1" ]]; then
            export_env+=",TRTLLM_RAW_OUTPUT_DIR=${request_trace_dir}"
        else
            export_env+=",TRTLLM_RAW_OUTPUT_DIR=${attempt_dir}/raw_output"
        fi
    fi
    # Attention-DP routing decisions, one JSON line per batch that routed
    # something. Content-free -- request ids, token counts and per-rank prefix
    # match lengths, no prompt text -- so unlike the request trace it is not
    # gated on server.capture and stays on once the URL is shared. Rank 0 is
    # the only writer; see PyExecutor._emit_route_trace.
    export_env+=",TRTLLM_ADP_ROUTE_TRACE=${attempt_dir}/adp_route_trace.jsonl"

    trap cleanup_workers EXIT
    trap 'exit 0' INT TERM
    cleanup_workers

    # Split so the disaggregated path can place each worker itself: everything
    # here is allocation-wide, and the node placement is appended per srun.
    local common_base=(
        -l
        --jobid "${SLURM_JOB_ID}"
        --container-image "${CFG_IMAGE}"
        --container-name "${container_name}"
        --container-mounts "${CFG_MOUNTS}"
        --no-container-mount-home
        --mpi=pmix
        --overlap
    )
    local common=(
        "${common_base[@]}"
        --nodelist "${nodelist}"
        --nodes "${CFG_NODES}"
    )

    # --export=ALL would carry the caller's GPU visibility into the allocation.
    # If the controller was started from another node, those UUIDs do not exist
    # here and enroot fails with "unknown device"; the ranks pick their own GPU
    # from SLURM_LOCALID anyway.
    # CFG_ENV_MULTI holds the env entries whose values contain commas and so
    # cannot ride in --export; setting them here puts them in srun's own
    # environment, which --export=ALL carries into every task.
    #
    # The two SLURM_*_PER_TASK variables leak the same way and are fatal rather
    # than merely wrong. The gateway runs under --cpus-per-task 4, so its
    # environment carries SLURM_TRES_PER_TASK=cpu=4; sbatch's default
    # --export=ALL copies that into the serving job it submits, where Slurm also
    # sets SLURM_CPUS_PER_TASK=1 for an allocation that asked for no such thing.
    # srun then refuses to run at all -- "cpus-per-task set by two different
    # environment variables" -- and the controller retries forever because a
    # launch that never starts looks exactly like one that crashed. Job 608568
    # burned two GB300 nodes over 260 attempts this way. Only the gateway's
    # successors were affected; a job submitted by hand from a login shell has
    # neither variable set. Unsetting both lets srun take its cpus-per-task from
    # the allocation, which is what a hand submission does.
    local clean_env=(env -u NVIDIA_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES
                     -u SLURM_CPUS_PER_TASK -u SLURM_TRES_PER_TASK
                     ${CFG_ENV_MULTI[@]+"${CFG_ENV_MULTI[@]}"})

    local install_cmd=(
        "${clean_env[@]}"
        srun "${common[@]}"
        --ntasks "${CFG_NODES}"
        --ntasks-per-node 1
        # 2026-10-09: the editable install pulls ~750 wheels (~1 GB) from PyPI on EVERY node of EVERY job; on racks with
        # slow egress (slow storage nodes: 200-500 kB/s) that took > 30 min and the infra reaper (the idle-job reaper) cancelled
        # the GPU-idle job (905558, 906776, 906777). A shared pip cache on Lustre makes it a one-time download:
        # $PIP_CACHE_DIR when set, else var/pip_cache inside this checkout (gitignored, shared by all nodes).
        bash -lc "export PIP_CACHE_DIR='${PIP_CACHE_DIR:-${CFG_REPO_DIR}/examples/serve/large_scale_serving/var/pip_cache}'; mkdir -p \"\$PIP_CACHE_DIR\"; cd '${CFG_REPO_DIR}' && python3 -m pip install -e ."
    )
    # server.post_install: once per node, in the same container the install
    # step used and the workers will use, from the checkout's root so a
    # relative wheel path means what it says. It sees the workers'
    # environment (--export), which is where server.env puts anything a pip
    # mirror or a proxy needs. Each command runs on its own; the first to fail
    # stops the node's list and names itself, and the attempt fails before
    # any worker starts -- a model served without the package it needs fails
    # far later and far less legibly. `post_install` is the script's $0, which
    # is also how the launcher tests recognise this step.
    local post_install_cmd=()
    if (( ${#CFG_POST_INSTALL[@]} )); then
        post_install_cmd=(
            "${clean_env[@]}"
            srun "${common[@]}"
            --ntasks "${CFG_NODES}"
            --ntasks-per-node 1
            --export="${export_env}"
            bash -lc '
                cd "$1" || exit 1
                shift
                for cmd in "$@"; do
                    echo "post_install on $(hostname): ${cmd}"
                    bash -c "${cmd}"
                    rc=$?
                    if (( rc != 0 )); then
                        echo "post_install FAILED on $(hostname) (exit ${rc}): ${cmd}"
                        exit "${rc}"
                    fi
                done
            ' post_install "${CFG_REPO_DIR}" "${CFG_POST_INSTALL[@]}"
        )
    fi
    # Only one server here, so there is no context/generation split to respect:
    # whatever it serves, it generated.
    local agg_hook_args=()
    if [[ "${CFG_RAW_OUTPUT}" == "1" ]]; then
        agg_hook_args=(--post_processor_hook "${RAW_OUTPUT_HOOK}")
    fi
    local serve_cmd=(
        "${clean_env[@]}"
        srun "${common[@]}"
        --ntasks "${CFG_WORLD_SIZE}"
        --ntasks-per-node "${CFG_TASKS_PER_NODE}"
        --export="${export_env}"
        bash -lc '
            export CUDA_VISIBLE_DEVICES="${SLURM_LOCALID}"
            model="$1"; port="$2"; config="$3"; numa_node="$4"; parser="$5"
            ucx_tls="$6"; ucx_net="$7"
            shift 7
            # enroot environ.d sets UCX_TLS=tcp and UCX_NET_DEVICES=eth0 on the
            # GPU nodes after the srun environment; only an export here outranks
            # it. NET_DEVICES stays as the hook set it unless stated: the RoCE VFs
            # are IPv6-only and UCX cannot bind tcp on them (job 278099).
            if [[ -n "${ucx_tls}" ]]; then export UCX_TLS="${ucx_tls}"; else unset UCX_TLS; fi
            [[ -z "${ucx_net}" ]] || export UCX_NET_DEVICES="${ucx_net}"
            numa=()
            if [[ -n "${numa_node}" ]]; then
                numa=(numactl -m "${numa_node}")
            fi
            exec trtllm-llmapi-launch "${numa[@]}" \
                trtllm-serve "${model}" \
                --host "$(hostname)" \
                --port "${port}" \
                --config "${config}" \
                --tool_parser "${parser}" \
                "$@"
        ' _ "${CFG_MODEL_PATH}" "${CFG_PORT}" "${config_file}" "${CFG_NUMACTL}" "${CFG_TOOL_PARSER}" \
            "${CFG_UCX_TLS}" "${CFG_UCX_NET_DEVICES}" \
        ${agg_hook_args[@]+"${agg_hook_args[@]}"} \
        ${CFG_SERVE_EXTRA_ARGS[@]+"${CFG_SERVE_EXTRA_ARGS[@]}"}
    )

    # Exactly what ran, quoted so it can be replayed by hand from this attempt.
    {
        echo "#!/usr/bin/env bash"
        echo "# ${CFG_NAME} ${SLURM_JOB_ID} $(basename "${attempt_dir}") on ${nodelist}"
        if [[ "${CFG_INSTALL_REPO}" == "1" ]]; then
            printf '\n# install:\n'
            format_cmd "${install_cmd[@]}"
        fi
        if (( ${#post_install_cmd[@]} )); then
            printf '\n# post_install:\n'
            format_cmd "${post_install_cmd[@]}"
        fi
        if [[ "${CFG_DISAGG}" == "1" ]]; then
            # serve_cmd describes the aggregated path and is not what runs
            # here; launch_disagg appends its own sruns to this file as it
            # starts them.
            printf '\n# serve (disaggregated):\n'
        else
            printf '\n# serve:\n'
            format_cmd "${serve_cmd[@]}"
        fi
    } > "${attempt_dir}/launch_cmd.sh"

    if [[ "${CFG_INSTALL_REPO}" == "1" ]]; then
        echo "installing $(git -C "${CFG_REPO_DIR}" branch --show-current) on ${nodelist}"
        # 2026-10-09: pip's dependency resolve needs the index from every node; with several jobs installing in the
        # same minute one node sometimes gets "No matching distribution found for <pkg> (from versions: none)", srun
        # cancels the step on that TASK FAILURE and the whole attempt dies (jobs 898447/898449/905560). Retry the
        # install step up to 3 times before giving up.
        local install_try
        for install_try in 1 2 3; do
            if "${install_cmd[@]}" |& tee "${attempt_dir}/install.log"; then
                break
            fi
            echo "install attempt ${install_try} failed (see ${attempt_dir}/install.log); retrying in 20s" >&2
            sleep 20
        done
    fi
    if (( ${#post_install_cmd[@]} )); then
        echo "post_install: ${#CFG_POST_INSTALL[@]} command(s) on ${nodelist}"
        local post_rc=0 failed
        "${post_install_cmd[@]}" |& tee "${attempt_dir}/post_install.log" || post_rc=$?
        if (( post_rc != 0 )); then
            failed="$(grep -m1 'post_install FAILED' "${attempt_dir}/post_install.log" || true)"
            die "server.post_install failed (exit ${post_rc}); no worker was started." \
                "${failed:-See ${attempt_dir}/post_install.log}"
        fi
    fi

    echo "starting ${CFG_MODEL_KEY} at http://$(proxy_host_of "${LAUNCH_NODES[@]}"):${CFG_PORT}"
    if [[ "${CFG_CAPTURE}" == "1" ]]; then
        echo "WARNING: Anthropic request capture is enabled under ${attempt_dir}"
    else
        echo "Anthropic request capture is disabled (server.capture: false)"
    fi
    if [[ "${CFG_DISAGG}" == "1" ]]; then
        launch_disagg "${attempt_dir}" "${export_env}" "${common_base[@]}"
        return
    fi
    "${serve_cmd[@]}" |& tee "${attempt_dir}/server.log"
}

# --------------------------------------------------------------------------
# disaggregated launch: one proxy plus one srun per worker instance
# --------------------------------------------------------------------------
#
# Unlike the aggregated path this is not a single srun. Every worker instance is
# its own MPI world -- its own `trtllm-llmapi-launch` -- so instances cannot
# share an srun, and the total is 1 + ctx_instances + gen_instances.
#
# Workers find the proxy through service discovery rather than a static url
# list, which matters for more than convenience: with `disagg_cluster` set,
# `/health` gates on ctx and gen worker counts (openai_disagg_service.is_ready
# -> disagg_auto_scaling.is_ready). Without it `is_ready()` returns True
# unconditionally, so the proxy would answer /health the moment it binds and
# the gateway would elect a backend that has no workers behind it.
launch_disagg() {
    local attempt_dir="$1"; shift
    local export_env="$1"; shift
    local common=("$@")

    # Node and port assignment happens up front, because the proxy's config has
    # to name every worker before any of them starts. serve.sh already owns
    # this information -- it placed the workers -- so the static url list costs
    # nothing here, and it buys the readiness semantics the gateway needs:
    # OpenAIDisaggregatedService.setup() blocks in the FastAPI lifespan on
    # _wait_for_all_servers_ready(), polling every worker's /health, so the
    # proxy does not answer at all until the whole deployment is up.
    #
    # Service discovery is the opt-in alternative, server.worker_restart. The
    # built-in HTTP registry is rejected unless the cluster uri host and the
    # server host are both loopback (cluster_storage.py:33-43), which no
    # multi-node job can satisfy, so it is etcd: one more process and two ports
    # beside the proxy, a data directory kept off Lustre, and a component whose
    # death ends the attempt. What it buys is dynamic membership, which is what
    # lets one dead worker be restarted while the others keep serving. Without
    # it this follows slurm/benchmark/submit.py and three of the four reference
    # launchers under examples/disaggregated, which use static urls.
    local proxy_node="${LAUNCH_NODES[0]}"
    if [[ "${CFG_PROXY_NODE:-first}" == "last" ]]; then
        proxy_node="${LAUNCH_NODES[$((${#LAUNCH_NODES[@]} - 1))]}"
    fi
    local nodes_per_ctx=$((CFG_CTX_RANKS / CFG_TASKS_PER_NODE))
    local nodes_per_gen=$((CFG_GEN_RANKS / CFG_TASKS_PER_NODE))

    # A worker's url must name the node srun puts its task 0 on, because that
    # rank serves HTTP. srun places a step's tasks in node-table order (by name
    # here), not in the order a --nodelist was written, and SLURM_JOB_NODELIST
    # need not be sorted: with TopologyParam=BlockAsNodeRank it follows block
    # rank, and `scontrol show hostlist` keeps that order. On Slurm clusters
    # the first node of each slice was therefore not the one serving, and the
    # proxy waited forever on ports nobody had opened.
    first_in_hostlist_order() {
        tr ',' '\n' <<< "$1" | sort -V | head -n 1
    }
    local ctx_urls=() gen_urls=() ctx_nodes=() gen_nodes=()
    local i port node_cursor=0 next_port=$((CFG_PORT + 1)) slice
    for ((i = 0; i < CFG_CTX_INSTANCES; i++)); do
        slice="$(IFS=,; echo "${LAUNCH_NODES[*]:node_cursor:nodes_per_ctx}")"
        ctx_nodes+=("${slice}")
        ctx_urls+=("$(first_in_hostlist_order "${slice}"):${next_port}")
        node_cursor=$((node_cursor + nodes_per_ctx)); next_port=$((next_port + 1))
    done
    for ((i = 0; i < CFG_GEN_INSTANCES; i++)); do
        slice="$(IFS=,; echo "${LAUNCH_NODES[*]:node_cursor:nodes_per_gen}")"
        gen_nodes+=("${slice}")
        gen_urls+=("$(first_in_hostlist_order "${slice}"):${next_port}")
        node_cursor=$((node_cursor + nodes_per_gen)); next_port=$((next_port + 1))
    done

    # The proxy config is CFG_DISAGG_CONFIG -- router types, num_workers,
    # retry and schedule policy, all stated in YAML -- plus the four fields only
    # this function can know. Nothing about the proxy's behaviour is decided
    # here. Comments do not survive safe_dump, which is why the source of truth
    # is the deployment's file and this is a per-attempt artifact.
    #
    # perf_metrics_output_dir is set unconditionally, and enabling it on the
    # proxy is safe now: upstream replaced the pull-based /perf_metrics endpoint
    # with a writer that appends JSONL from inside each serving process, so the
    # controller no longer polls anything. The endpoint used to drain both
    # workers' queues on every GET and drop whatever failed to pair, which cost
    # ~99% of records because Claude Code streams and only non-streaming
    # responses paired. Workers now push their metrics back in response headers
    # (Server-Timing, X-TRTLLM-Step-Metrics) or an SSE event, and the proxy
    # files the joined ctx+gen record itself -- the pairing we used to redo
    # offline.
    # With server.worker_restart the workers are not named here at all: they
    # register in an etcd beside the proxy (started below), under a name unique
    # to this job, and the proxy routes to whatever is registered. The url list
    # is still computed above because serve.sh places every worker itself.
    local etcd_port="${CFG_WR_ETCD_PORT}" etcd_member="${CFG_NAME}-${SLURM_JOB_ID}" etcd_uri=""
    if [[ "${CFG_WR}" == "1" ]]; then
        etcd_uri="etcd://${proxy_node}:${etcd_port}"
    fi
    CTX_URLS="${ctx_urls[*]}" GEN_URLS="${gen_urls[*]}" \
    WR="${CFG_WR}" ETCD_URI="${etcd_uri}" ETCD_MEMBER="${etcd_member}" \
    WR_MIN_CTX="${CFG_WR_MIN_CTX}" WR_HEARTBEAT="${CFG_WR_HEARTBEAT}" \
    WR_INACTIVE="${CFG_WR_INACTIVE}" \
    python3 - "${CFG_DISAGG_CONFIG}" "${attempt_dir}/disagg_config.yaml" \
             "${proxy_node}" "${CFG_PORT}" "${attempt_dir}/perf_metrics" <<'PY'
import os
import sys

import yaml

template, out_path, hostname, port, metrics_dir = sys.argv[1:6]

with open(template) as handle:
    cfg = yaml.safe_load(handle) or {}
# Only a default: a proxy config is free to state it, and every deployment so
# far runs the PyTorch backend.
cfg.setdefault("backend", "pytorch")
cfg["hostname"] = hostname
cfg["port"] = int(port)
cfg["perf_metrics_output_dir"] = metrics_dir
registry = os.environ.get("WR") == "1"

counts = {}
for section_name, env_var in (("context_servers", "CTX_URLS"),
                              ("generation_servers", "GEN_URLS")):
    urls = os.environ[env_var].split()
    counts[section_name] = len(urls)
    section = cfg.setdefault(section_name, {})
    # num_instances is re-stated rather than trusted: the resolver already made
    # the two agree, and trtllm-serve rejects a list whose length differs.
    section["num_instances"] = len(urls)
    if registry:
        # Membership comes from the registry; a stale list must not linger.
        section.pop("urls", None)
    else:
        section["urls"] = urls

if registry:
    cfg["disagg_cluster"] = {
        "cluster_uri": os.environ["ETCD_URI"],
        "cluster_name": os.environ["ETCD_MEMBER"],
        # Ready once this many are registered and prepared: every generation
        # worker, and min_ctx of the context workers (at least one, at most all).
        "minimal_instances": {
            "context_servers": max(1, min(int(os.environ["WR_MIN_CTX"]),
                                          counts["context_servers"])),
            "generation_servers": counts["generation_servers"],
        },
        "heartbeat_interval_sec": int(os.environ["WR_HEARTBEAT"]),
        "inactive_timeout_sec": int(os.environ["WR_INACTIVE"]),
    }

with open(out_path, "w") as handle:
    yaml.safe_dump(cfg, handle, default_flow_style=False, sort_keys=False)
PY

    local pids=() names=()
    if [[ "${CFG_WR}" == "1" ]]; then
        # One registry per attempt, beside the proxy and in the job's own
        # container (the image ships /usr/local/bin/etcd): it lives and dies with
        # the attempt, no instance shares it, and its data stays in the
        # container's /tmp rather than on Lustre. Its death ends the attempt like
        # the proxy's does -- without it no worker can stay registered.
        local etcd_peer=$((etcd_port + 1))
        printf '# etcd    %s:%s  worker registry, member %s\n' \
            "${proxy_node}" "${etcd_port}" "${etcd_member}" >> "${attempt_dir}/launch_cmd.sh"
        "${clean_env[@]}" srun "${common[@]}" \
            --nodelist "${proxy_node}" --nodes 1 --ntasks 1 \
            --export="${export_env}" \
            bash -lc "d=\$(mktemp -d /tmp/etcd-${etcd_member}-XXXXXX) && exec etcd \
                --name '${etcd_member}' --data-dir \"\$d\" \
                --listen-client-urls 'http://0.0.0.0:${etcd_port}' \
                --advertise-client-urls 'http://${proxy_node}:${etcd_port}' \
                --listen-peer-urls 'http://127.0.0.1:${etcd_peer}' \
                --initial-advertise-peer-urls 'http://127.0.0.1:${etcd_peer}' \
                --initial-cluster '${etcd_member}=http://127.0.0.1:${etcd_peer}' \
                --log-level warn" \
            |& tee "${attempt_dir}/etcd.log" &
        pids+=($!); names+=("etcd")
        local etcd_up="" try
        for try in $(seq 1 90); do
            if curl -fsS -m 5 "http://${proxy_node}:${etcd_port}/health" > /dev/null 2>&1; then
                etcd_up=1
                break
            fi
            sleep 2
        done
        if [[ -z "${etcd_up}" ]]; then
            echo "etcd on ${proxy_node}:${etcd_port} never answered /health; ending the attempt"
            return 1
        fi
        echo "etcd: worker registry at ${etcd_uri} (member ${etcd_member})"
        # Each worker names the registry in its own engine config, appended to
        # the attempt's snapshot like perf_metrics_output_dir above, and
        # idempotent for the same reason.
        local worker_cfg
        for worker_cfg in "${attempt_dir}"/{ctx,gen}_config.yaml; do
            grep -q '^disagg_cluster:' "${worker_cfg}" && continue
            printf '\ndisagg_cluster:\n  cluster_uri: %s\n  cluster_name: %s\n  heartbeat_interval_sec: %s\n  inactive_timeout_sec: %s\n' \
                "${etcd_uri}" "${etcd_member}" "${CFG_WR_HEARTBEAT}" "${CFG_WR_INACTIVE}" \
                >> "${worker_cfg}"
        done
    fi
    {
        printf '# proxy   %s:%s  start/request timeout %ss\n' \
            "${proxy_node}" "${CFG_PORT}" "${CFG_DISAGG_TIMEOUT}"
        printf '#   trtllm-serve disaggregated -c %s -t %s -r %s\n' \
            "${attempt_dir}/disagg_config.yaml" \
            "${CFG_DISAGG_TIMEOUT}" "${CFG_DISAGG_TIMEOUT}"
    } >> "${attempt_dir}/launch_cmd.sh"

    # -t must cover the slowest worker's model load, because the proxy spends
    # that whole time in _wait_for_all_servers_ready; the 180s default would
    # abort long before a large checkpoint finishes. -r matches it, following
    # slurm/benchmark/start_server.sh, which uses 7200 for both.
    "${clean_env[@]}" srun "${common[@]}" \
        --nodelist "${proxy_node}" --nodes 1 --ntasks 1 \
        --export="${export_env}" \
        bash -lc "exec trtllm-serve disaggregated \
            -c '${attempt_dir}/disagg_config.yaml' \
            -t '${CFG_DISAGG_TIMEOUT}' -r '${CFG_DISAGG_TIMEOUT}'" \
        |& tee "${attempt_dir}/server.log" &
    pids+=($!); names+=("proxy")

    # Starts one worker, or starts it again after it died (then appending to its
    # log instead of truncating it), and leaves the pid in WORKER_PID.
    start_disagg_worker() {
        local role="$1" i="$2" again="${3:-}"
        local config ranks url worker_nodes port
        if [[ "${role}" == "ctx" ]]; then
            config="${attempt_dir}/ctx_config.yaml"; ranks="${CFG_CTX_RANKS}"
            url="${ctx_urls[i]}"; worker_nodes="${ctx_nodes[i]}"
        else
            config="${attempt_dir}/gen_config.yaml"; ranks="${CFG_GEN_RANKS}"
            url="${gen_urls[i]}"; worker_nodes="${gen_nodes[i]}"
        fi
        port="${url##*:}"
        # With a static url list the proxy already knows which workers are
        # context and which are generation, and the reference simple_example
        # passes neither --server_role nor a registry. With the registry
        # (server.worker_restart) a worker states its role when it registers; the
        # registry itself is named in its engine config.
        #
        # --tool_parser is generation-only. It configures the OpenAI HTTP
        # server rather than TorchLlmArgs, and the proxy drives context
        # workers with stream=False while keeping nothing but their
        # disaggregated_params, so a parser there would only ever see
        # deliberately truncated output -- the exact shape that used to
        # raise "Incomplete DSML invoke".
        local parser_args=()
        if [[ "${CFG_WR}" == "1" ]]; then
            parser_args=(--server_role "$([[ ${role} == ctx ]] && echo context || echo generation)")
        fi
        if [[ "${role}" == "gen" && -n "${CFG_TOOL_PARSER}" ]]; then
            parser_args+=(--tool_parser "${CFG_TOOL_PARSER}")
        fi
        # Generation-only for the reason directly above: a context worker's
        # text is deliberately truncated, so recording it would fill the
        # dump with fragments that were never meant to be an answer. The
        # variable is exported to every worker regardless; what makes this
        # one write is being given the hook.
        if [[ "${role}" == "gen" && "${CFG_RAW_OUTPUT}" == "1" ]]; then
            parser_args+=(--post_processor_hook "${RAW_OUTPUT_HOOK}")
        fi
        # Each worker is its own engine with its own rank 0, so both would
        # otherwise append to the one adp_route_trace.jsonl that cmd_launch
        # put in export_env and the two streams would interleave. Give each
        # its own file; the aggregated path keeps the undecorated name.
        local worker_env="${export_env//adp_route_trace.jsonl/adp_route_trace-${role}-${i}.jsonl}"
        worker_env="${worker_env//tool_parse_trace.jsonl/tool_parse_trace-${role}-${i}.jsonl}"
        local tee_args=()
        [[ -z "${again}" ]] || tee_args=(-a)
        "${clean_env[@]}" srun "${common[@]}" \
            --nodelist "${worker_nodes}" \
            --nodes "$([[ ${role} == ctx ]] && echo "${nodes_per_ctx}" || echo "${nodes_per_gen}")" \
            --ntasks "${ranks}" --ntasks-per-node "${CFG_TASKS_PER_NODE}" \
            --export="${worker_env}" \
            bash -lc '
                export CUDA_VISIBLE_DEVICES="${SLURM_LOCALID}"
                model="$1"; port="$2"; config="$3"; numa_node="$4"
                ucx_tls="$5"; ucx_net="$6"
                shift 6
                # enroot environ.d sets UCX_TLS=tcp and UCX_NET_DEVICES=eth0 on
                # the GPU nodes after the srun environment; only an export here
                # outranks it. NET_DEVICES stays as the hook set it unless stated:
                # the RoCE VFs are IPv6-only and UCX cannot bind tcp on them
                # (job 278099). Pinning UCX_TLS once cost NIXL its CUDA support
                # (registerMemory abort, job 513029); a deployment stating it
                # opts into that.
                if [[ -n "${ucx_tls}" ]]; then export UCX_TLS="${ucx_tls}"; else unset UCX_TLS; fi
                [[ -z "${ucx_net}" ]] || export UCX_NET_DEVICES="${ucx_net}"
                numa=()
                if [[ -n "${numa_node}" ]]; then
                    numa=(numactl -m "${numa_node}")
                fi
                exec trtllm-llmapi-launch "${numa[@]}" \
                    trtllm-serve "${model}" \
                    --host "$(hostname)" \
                    --port "${port}" \
                    --config "${config}" \
                    "$@"
            ' _ "${CFG_MODEL_PATH}" "${port}" "${config}" "${CFG_NUMACTL}" \
                "${CFG_UCX_TLS}" "${CFG_UCX_NET_DEVICES}" \
            ${parser_args[@]+"${parser_args[@]}"} \
            ${CFG_SERVE_EXTRA_ARGS[@]+"${CFG_SERVE_EXTRA_ARGS[@]}"} \
            |& tee ${tee_args[@]+"${tee_args[@]}"} "${attempt_dir}/${role}-${i}.log" &
        WORKER_PID=$!
        if [[ -n "${again}" ]]; then
            echo "  ${role}-${i}: started again on ${worker_nodes} -> ${url}"
            return 0
        fi
        echo "  ${role}-${i}: ${ranks} ranks on ${worker_nodes} -> ${url}"
        {
            printf '# %-7s %s  %s ranks  config=%s\n' \
                "${role}-${i}" "${url}" "${ranks}" "$(basename "${config}")"
            printf '#   trtllm-llmapi-launch trtllm-serve %s --port %s --config %s %s\n' \
                "${CFG_MODEL_PATH}" "${port}" "${config}" "${parser_args[*]}"
        } >> "${attempt_dir}/launch_cmd.sh"
    }

    # Kills whatever a dead worker left on its own nodes -- the ranks of an MPI
    # world that lost one member can outlive the step -- before the same GPUs
    # are asked for again. cleanup_workers' patterns minus the proxy's: ctx-0
    # shares its node with the proxy and the registry.
    stop_disagg_worker() {
        local role="$1" i="$2" worker_nodes node signal
        if [[ "${role}" == "ctx" ]]; then
            worker_nodes="${ctx_nodes[i]}"
        else
            worker_nodes="${gen_nodes[i]}"
        fi
        for signal in TERM KILL; do
            for node in ${worker_nodes//,/ }; do
                ssh "${node}" "
                    pkill -${signal} -f '[t]ensorrt_llm.llmapi.mgmn_' || true
                    pkill -${signal} -f '[t]rtllm-llmapi-launch.*${CFG_PROC_PATTERN}' || true
                    pkill -${signal} -f '[t]rtllm-serve.*${CFG_PROC_PATTERN}' || true
                " || true
            done
            if [[ "${signal}" == "TERM" ]]; then
                sleep 5
            fi
        done
    }

    local role instances
    for role in ctx gen; do
        if [[ "${role}" == "ctx" ]]; then
            instances="${CFG_CTX_INSTANCES}"
        else
            instances="${CFG_GEN_INSTANCES}"
        fi
        for ((i = 0; i < instances; i++)); do
            start_disagg_worker "${role}" "${i}"
            pids+=("${WORKER_PID}"); names+=("${role}-${i}")
        done
    done

    echo "disagg: proxy on ${proxy_node}:${CFG_PORT}, ${#pids[@]} sruns total"
    if [[ "${CFG_WR}" != "1" ]]; then
        # Any component exiting makes the deployment incomplete, so surface it the
        # same way the aggregated path surfaces its single server dying: return,
        # let the trap tear the rest down, and let the controller decide.
        wait -n "${pids[@]}"
        local rc=$?
        echo "a disagg component exited (rc=${rc}); tearing down the rest"
        return "${rc}"
    fi

    watch_disagg_components
}

# server.worker_restart's supervisor for launch_disagg, a function of its own so it
# can be exercised without a cluster. Reads launch_disagg's pids, names and
# attempt_dir, and calls its start_disagg_worker / stop_disagg_worker.
watch_disagg_components() {
    # A worker that exits is started again on its own nodes and port while
    # the others keep serving. Its registration lapses
    # after inactive_timeout_s, so the proxy stops routing to it, and it
    # registers again once its model is loaded. The proxy or the registry
    # exiting, or a worker exiting more than max_per_hour times in an hour,
    # still ends the attempt. `wait -p` (bash 5.1) names the job that ended.
    local rc=0
    if (( BASH_VERSINFO[0] < 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] < 1) )); then
        echo "WARNING: bash ${BASH_VERSION} has no 'wait -p', so a worker exit ends the attempt"
        wait -n "${pids[@]}" || rc=$?
        echo "a disagg component exited (rc=${rc}); tearing down the rest"
        return "${rc}"
    fi
    local state_file attempt_no
    state_file="$(dirname "${attempt_dir}")/control/state"
    attempt_no="$((10#$(basename "${attempt_dir}" | sed 's/^attempt-//')))"
    local -A restarted_at=()
    local -a recent=()
    local total=0 done_pid idx name now t
    while true; do
        done_pid=""
        rc=0
        wait -n -p done_pid "${pids[@]}" || rc=$?
        name=""
        for idx in "${!pids[@]}"; do
            if [[ "${pids[idx]}" == "${done_pid}" ]]; then
                name="${names[idx]}"
                break
            fi
        done
        if [[ -z "${name}" || "${name}" == "proxy" || "${name}" == "etcd" ]]; then
            echo "$(date -u '+%F %T')Z: ${name:-a disagg component} exited (rc=${rc}); tearing down the rest"
            return "${rc}"
        fi
        now="$(date +%s)"
        recent=()
        for t in ${restarted_at[${name}]:-}; do
            if (( now - t < 3600 )); then
                recent+=("${t}")
            fi
        done
        if (( ${#recent[@]} >= CFG_WR_MAX_PER_HOUR )); then
            echo "$(date -u '+%F %T')Z: worker ${name} exited (rc=${rc}) after ${#recent[@]} restart(s)" \
                 "in the last hour (server.worker_restart.max_per_hour); tearing down the rest"
            return "${rc}"
        fi
        recent+=("${now}")
        restarted_at[${name}]="${recent[*]}"
        total=$((total + 1))
        echo "$(date -u '+%F %T')Z: worker ${name} exited (rc=${rc}); restarting it alone" \
             "(${#recent[@]}/${CFG_WR_MAX_PER_HOUR} in the last hour, ${total} in this attempt)"
        # The controller heartbeats this line to the gateway as the backend's
        # state, so a restart is visible there; nothing gates it the way a new
        # start is gated.
        printf 'running attempt %s, %s worker restart(s), last %s at %s\n' \
            "${attempt_no}" "${total}" "${name}" "$(date -u +%H:%MZ)" > "${state_file}" 2>/dev/null || true
        stop_disagg_worker "${name%-*}" "${name##*-}"
        start_disagg_worker "${name%-*}" "${name##*-}" again
        pids[idx]="${WORKER_PID}"
    done
}

# --------------------------------------------------------------------------
# gateway: the address users hold, in front of whatever backend is current
# --------------------------------------------------------------------------
gateway_submit() {
    local log_dir="${CFG_TRACE_ROOT}/_sbatch_logs"
    mkdir -p "${log_dir}"
    [[ -n "${CFG_GW_PARTITION}" ]] \
        || die "gateway.partition is required for --submit"

    # No GPU, no reservation: the gateway only proxies, and a reservation-bound
    # QoS would reject it on a CPU partition anyway.
    local sbatch_args=(
        --job-name "${CFG_NAME}-gateway"
        --account "${CFG_GW_ACCOUNT}"
        --partition "${CFG_GW_PARTITION}"
        --nodes 1
        --ntasks 1
        --cpus-per-task 4
        --time "${CFG_GW_TIME}"
        --output "${log_dir}/${CFG_NAME}-gateway-%j.out"
        --open-mode append
    )
    if [[ -n "${CFG_GW_QOS}" ]]; then
        sbatch_args+=(--qos "${CFG_GW_QOS}")
    fi
    sbatch_args+=(${CFG_GW_EXTRA_ARGS[@]+"${CFG_GW_EXTRA_ARGS[@]}"})

    echo "gateway: ${CFG_GW_PARTITION} for ${CFG_GW_TIME} on port ${CFG_GW_PORT}"
    echo "URL lands in ${CFG_FLEET_DIR}/gateway_url once it starts"
    sbatch "${sbatch_args[@]}" "${CFG_SERVE_SH}" gateway --yaml "${ARG_YAML}"
}

# The gateway holds no GPUs until asked. Two POST endpoints decide that, and
# curl against them works just as well -- this exists so that driving a gateway
# uses the same `--yaml` the rest of this script does, instead of making
# somebody look the published address up by hand first.
# One curl, with the response body and the status code kept apart. Writes
# GW_BODY and GW_CODE; the return status says only whether curl itself ran, so
# an HTTP error still leaves its body -- which carries the reason -- readable.
GW_BODY=""
GW_CODE=""
gateway_curl() {
    local timeout="$1" response
    shift
    # Command substitution strips trailing newlines, and %{http_code} ends
    # without one, so the code is always the last line however the body ends.
    response="$(curl --silent --show-error --max-time "${timeout}" \
                     --write-out $'\n%{http_code}' "$@")" || return 1
    GW_CODE="${response##*$'\n'}"
    GW_BODY="${response%$'\n'*}"
    return 0
}

# The gateway holds no GPUs until asked. Two POST endpoints decide that, and
# curl against them works just as well -- this exists so that driving a gateway
# uses the same `--yaml` the rest of this script does, instead of making
# somebody look the published address up by hand first.
gateway_control() {
    local action="$1" url url_file seen
    url_file="${CFG_FLEET_DIR}/gateway_url"
    [[ -f "${url_file}" ]] || die "no gateway has published an address in ${url_file}
start one with: serve.sh gateway --yaml ${ARG_YAML} --submit"
    url="$(head -1 "${url_file}")"
    [[ -n "${url}" ]] || die "empty gateway address in ${url_file}"

    # gateway_url outlives the gateway that wrote it, and a pinned hostname can
    # come back hosting somebody else's. Releasing the wrong deployment's GPUs
    # is not a mistake worth being able to make, so ask who is answering before
    # sending anything that changes state. Skipped for --status, which changes
    # nothing and is the thing you reach for when you suspect the file is stale.
    if [[ "${action}" != "status" ]]; then
        gateway_curl 20 "${url}/_gateway/health" \
            || die "cannot reach the gateway at ${url}
that address came from ${url_file} and may be stale; check the gateway job:
  squeue -u ${USER:-$(id -un)} -n ${CFG_NAME}-gateway"
        [[ "${GW_CODE}" == 2?? ]] \
            || die "the gateway at ${url} answered HTTP ${GW_CODE} on /_gateway/health
refusing to ${action} anything until it says which deployment it serves"
        seen="$(printf '%s' "${GW_BODY}" \
                | sed -n 's/.*"deployment": *"\([^"]*\)".*/\1/p')"
        [[ -n "${seen}" ]] \
            || die "the gateway at ${url} did not name a deployment in /_gateway/health
it predates this check; upgrade it, or use curl -XPOST ${url}/_gateway/${action}_server"
        [[ "${seen}" == "${CFG_NAME}" ]] \
            || die "${url} is the gateway for '${seen}', not '${CFG_NAME}'
${url_file} is stale. Refusing to ${action} another deployment's serving jobs."
    fi

    local api_key="${CFG_GATEWAY_API_KEY:-${USER:-$(id -un)}}"
    # Long enough for stop to walk every backend: each one is released and then
    # watched until Slurm confirms the nodes came back.
    case "${action}" in
        start)  gateway_curl 180 --request POST -H "x-api-key: ${api_key}" "${url}/_gateway/start_server" ;;
        stop)   gateway_curl 180 --request POST -H "x-api-key: ${api_key}" "${url}/_gateway/stop_server" ;;
        status) gateway_curl 30 "${url}/_gateway/health" ;;
    esac || die "cannot reach the gateway at ${url}
check that its Slurm job is still running: squeue -u ${USER:-$(id -un)} -n ${CFG_NAME}-gateway"

    printf '%s\n' "${GW_BODY}"
    [[ "${GW_CODE}" == 2?? ]] || die "gateway answered HTTP ${GW_CODE}"
}

cmd_gateway() {
    parse_args "$@"
    load_config

    # Driving a gateway that is already running needs neither the gateway
    # script nor the users file, only the address that gateway published.
    if [[ -n "${ARG_CONTROL}" ]]; then
        gateway_control "${ARG_CONTROL}"
        return
    fi

    [[ -f "${CFG_GW_SCRIPT}" ]] || die "gateway script not found: ${CFG_GW_SCRIPT}"
    [[ -f "${CFG_SERVE_SH}" && -x "${CFG_SERVE_SH}" ]] \
        || die "launcher script not found or not executable: ${CFG_SERVE_SH}"
    [[ -f "${CFG_GW_USERS}" ]] || die "users file not found: ${CFG_GW_USERS}
create it with one username per line; every request is checked against it"

    if [[ -n "${ARG_SUBMIT}" ]]; then
        gateway_submit
        return
    fi

    mkdir -p "${CFG_FLEET_DIR}"
    local url="http://$(hostname):${CFG_GW_PORT}"
    # The whole point is that this address outlives the serving jobs, so record
    # it somewhere findable instead of only in an sbatch log.
    echo "${url}" > "${CFG_FLEET_DIR}/gateway_url"

    echo "gateway for ${CFG_NAME}"
    echo "  ANTHROPIC_BASE_URL=${url}"
    echo "  users: ${CFG_GW_USERS}"
    echo "  fleet: ${CFG_FLEET_DIR}"
    echo "  idle: no serving job until 'serve.sh gateway --yaml ${ARG_YAML} --start'"
    exec python3 "${CFG_GW_SCRIPT}" \
        --fleet-dir "${CFG_FLEET_DIR}" \
        --users "${CFG_GW_USERS}" \
        --yaml "${ARG_YAML}" \
        --serve-sh "${CFG_SERVE_SH}" \
        --port "${CFG_GW_PORT}" \
        --lead-time "${CFG_GW_LEAD_TIME}"
}

# --------------------------------------------------------------------------
# control actions against a live run directory
# --------------------------------------------------------------------------
cmd_control() {
    local action="$1"
    local run_dir="${2:?usage: serve.sh ${1} RUN_DIR}"
    local control_dir="${run_dir}/control"
    [[ -d "${control_dir}" ]] || die "controller is not ready: ${control_dir}"

    case "${action}" in
        start|stop)
            touch "${control_dir}/${action}"
            echo "requested ${action} for Slurm job $(cat "${control_dir}/job_id")"
            ;;
        restart)
            shift 2
            local expected_state="" expected_run_id="" expected_attempt=""
            while (( $# > 0 )); do
                case "$1" in
                    --if-state)
                        expected_state="${2:?missing value for --if-state}"
                        shift 2
                        ;;
                    --run-id)
                        expected_run_id="${2:?missing value for --run-id}"
                        shift 2
                        ;;
                    --attempt)
                        expected_attempt="${2:?missing value for --attempt}"
                        shift 2
                        ;;
                    *)
                        die "unknown restart option: $1"
                        ;;
                esac
            done
            (
                flock -x 9
                local tmp_restart=""
                if [[ -n "${expected_state}" || -n "${expected_run_id}" || -n "${expected_attempt}" ]]; then
                    [[ -n "${expected_state}" ]] || die "conditional restart requires --if-state"
                    local marker_run_id="${expected_run_id:---no-run-id}"
                    local marker_attempt="${expected_attempt:---no-attempt}"
                    if [[ "${marker_attempt}" != "--no-attempt" && ! "${marker_attempt}" =~ ^[0-9]+$ ]]; then
                        die "invalid --attempt value: ${marker_attempt}"
                    fi
                    local live_run_id=""
                    if [[ -f "${control_dir}/run_id" ]]; then
                        live_run_id="$(head -1 "${control_dir}/run_id" | tr -d '\r\n')"
                    fi
                    if [[ "${marker_run_id}" == "--no-run-id" ]]; then
                        if [[ -n "${live_run_id}" ]]; then
                            echo "ignoring stale legacy restart (live run_id=${live_run_id})"
                            exit 0
                        fi
                    elif [[ "${live_run_id}" != "${marker_run_id}" ]]; then
                        echo "ignoring stale restart for run_id=${marker_run_id} (live run_id=${live_run_id})"
                        exit 0
                    fi
                    local live_attempt=""
                    if [[ -f "${control_dir}/attempt" ]]; then
                        live_attempt="$(head -1 "${control_dir}/attempt" | tr -d '\r\n')"
                    fi
                    if [[ "${marker_attempt}" == "--no-attempt" ]]; then
                        if [[ -n "${live_attempt}" && "${live_attempt}" != "0" ]]; then
                            echo "ignoring stale legacy restart (live attempt=${live_attempt})"
                            exit 0
                        fi
                    elif [[ "${live_attempt}" != "${marker_attempt}" ]]; then
                        echo "ignoring stale restart for attempt=${marker_attempt} (live attempt=${live_attempt})"
                        exit 0
                    fi
                    local live_state=""
                    if [[ -f "${control_dir}/state" ]]; then
                        live_state="$(head -1 "${control_dir}/state" | tr -d '\r\n')"
                    fi
                    if [[ "${live_state}" != "${expected_state}" ]]; then
                        echo "ignoring stale restart for state=${expected_state} (live state=${live_state})"
                        exit 0
                    fi
                    tmp_restart="$(mktemp "${control_dir}/.restart.XXXXXX")"
                    if ! printf '%s\n%s\n%s\n' "${marker_run_id}" "${marker_attempt}" "${expected_state}" > "${tmp_restart}" \
                            || ! mv -f "${tmp_restart}" "${control_dir}/restart"; then
                        rm -f "${tmp_restart}"
                        die "failed to write restart marker: ${control_dir}/restart"
                    fi
                else
                    tmp_restart="$(mktemp "${control_dir}/.restart.XXXXXX")"
                    if ! : > "${tmp_restart}" || ! mv -f "${tmp_restart}" "${control_dir}/restart"; then
                        rm -f "${tmp_restart}"
                        die "failed to write restart marker: ${control_dir}/restart"
                    fi
                fi
                echo "requested ${action} for Slurm job $(cat "${control_dir}/job_id")"
            ) 9>"${control_dir}/.quit.lock"
            ;;
        quit)
            local expected_run_id="${3:-}"
            (
                flock -x 9
                local tmp_quit=""
                if [[ "${expected_run_id}" == "--no-run-id" ]]; then
                    local live_run_id=""
                    if [[ -f "${control_dir}/run_id" ]]; then
                        live_run_id="$(head -1 "${control_dir}/run_id" | tr -d '\r\n')"
                    fi
                    if [[ -n "${live_run_id}" ]]; then
                        echo "ignoring stale legacy quit (live run_id=${live_run_id})"
                        exit 0
                    fi
                    tmp_quit="$(mktemp "${control_dir}/.quit.XXXXXX")"
                    if ! printf '%s\n' "--no-run-id" > "${tmp_quit}" \
                            || ! mv -f "${tmp_quit}" "${control_dir}/quit"; then
                        rm -f "${tmp_quit}"
                        die "failed to write quit marker: ${control_dir}/quit"
                    fi
                elif [[ -n "${expected_run_id}" ]]; then
                    local live_run_id=""
                    if [[ -f "${control_dir}/run_id" ]]; then
                        live_run_id="$(head -1 "${control_dir}/run_id" | tr -d '\r\n')"
                    fi
                    if [[ -n "${live_run_id}" && "${live_run_id}" != "${expected_run_id}" ]]; then
                        echo "ignoring stale quit for run_id=${expected_run_id} (live run_id=${live_run_id})"
                        exit 0
                    fi
                    tmp_quit="$(mktemp "${control_dir}/.quit.XXXXXX")"
                    if ! printf '%s\n' "${expected_run_id}" > "${tmp_quit}" \
                            || ! mv -f "${tmp_quit}" "${control_dir}/quit"; then
                        rm -f "${tmp_quit}"
                        die "failed to write quit marker: ${control_dir}/quit"
                    fi
                else
                    tmp_quit="$(mktemp "${control_dir}/.quit.XXXXXX")"
                    if ! : > "${tmp_quit}" || ! mv -f "${tmp_quit}" "${control_dir}/quit"; then
                        rm -f "${tmp_quit}"
                        die "failed to write quit marker: ${control_dir}/quit"
                    fi
                fi
                echo "requested ${action} for Slurm job $(cat "${control_dir}/job_id")"
            ) 9>"${control_dir}/.quit.lock"
            ;;
        status)
            echo "job_id=$(cat "${control_dir}/job_id" 2>/dev/null || echo unavailable)"
            echo "nodes=$(paste -sd, "${control_dir}/nodes" 2>/dev/null || echo unavailable)"
            echo "attempt=$(cat "${control_dir}/attempt" 2>/dev/null || echo 0)"
            echo "state=$(cat "${control_dir}/state" 2>/dev/null || echo initializing)"
            echo "server_url=$(cat "${run_dir}/server_url" 2>/dev/null || echo unavailable)"
            echo "current_attempt_dir=$(cat "${control_dir}/current_attempt_dir" 2>/dev/null || echo unavailable)"
            ;;
    esac
}

main() {
    local command="${1:-}"
    [[ -n "${command}" ]] || { usage; exit 2; }
    shift
    case "${command}" in
        submit) cmd_submit "$@" ;;
        run) cmd_run "$@" ;;
        launch) cmd_launch "$@" ;;
        # Internal like launch: prints what a launch would record, by hand.
        provenance) provenance "${1:?usage: serve.sh provenance REPO_DIR MODEL_PATH}" \
                               "${2:?usage: serve.sh provenance REPO_DIR MODEL_PATH}" ;;
        # Internal too: the configuration a deployment file resolves to --
        # job name, fleet dir, trace roots, post-install commands -- exactly
        # as submit, run and launch eval it, with no cluster needed.
        resolve) parse_args "$@"; reject_control_flags; resolve "${ARG_YAML}" ;;
        gateway) cmd_gateway "$@" ;;
        start|restart|stop|quit|status) cmd_control "${command}" "$@" ;;
        -h|--help|help) usage ;;
        *) usage; die "unknown command: ${command}" ;;
    esac
}

main "$@"
