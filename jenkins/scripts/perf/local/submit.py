#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark_utils import (  # noqa: E402
    AGGREGATED_DISAGG_YAML_MODES,
    DISAGG_BENCHMARK_MODES,
    DISAGG_CONFIG_MODES,
    GEN_ONLY_NO_CONTEXT_MODE,
    add_eplb_shm_mount,
    ctx_only_world_size,
    dwdp_ctx_layout,
    dwdp_ctx_size,
    gen_only_no_context_server_counts,
    gen_only_no_context_world_size,
    is_gen_only_no_context,
    parse_positive_concurrency,
    reject_share_nodes_device_mask,
    share_nodes_exports,
    share_nodes_layout,
)
from cluster_env import get_ucx_tls_cmd, gpu_type_from_supported_gpus  # noqa: E402


def _import_precheck_config(llm_src):
    """Import the pure-stdlib precheck config module from the repo tree.

    It is the single owner of the gate's enable policy and timeout formulas.
    """
    path = os.path.join(llm_src, "tests", "scripts", "perf-sanity", "cache_transceiver_precheck")
    if path not in sys.path:
        sys.path.insert(0, path)
    import precheck_config

    return precheck_config


AGG_CONFIG_FOLDER = os.environ.get("AGG_CONFIG_FOLDER", "tests/scripts/perf-sanity/aggregated")
DISAGG_CONFIG_FOLDER = os.environ.get(
    "DISAGG_CONFIG_FOLDER", "tests/scripts/perf-sanity/disaggregated"
)

# Optional instrumentation segments that may follow the benchmark mode in a test
# id. Keep in sync with test_perf_sanity.py:TEST_ID_MODIFIERS -- the grammar is
# only decidable because no config file stem starts with one of these.
TIME_BREAKDOWN_MODIFIER = "time_breakdown"
TEST_ID_MODIFIERS = (TIME_BREAKDOWN_MODIFIER,)

# Benchmark modes test_perf_sanity.py actually mints a time_breakdown test id
# for. gen_only is deliberately absent: its regression metric is the gen-worker
# device step time, so the lifecycle spans add nothing there, and the collector
# generates no such id. Keep in sync with the two *_TIME_BREAKDOWN_CONFIGS loops
# in test_perf_sanity.py:get_disagg_test_cases.
TIME_BREAKDOWN_BENCHMARK_MODES = ("e2e", "ctx_only")


def format_test_label(benchmark_mode: str, time_breakdown: bool = False) -> str:
    """Compose the mode segment(s) of a test id.

    Mirrors test_perf_sanity.py:format_test_label so the regenerated id matches
    the collected one.
    """
    if time_breakdown:
        return f"{benchmark_mode}-{TIME_BREAKDOWN_MODIFIER}"
    return benchmark_mode


def get_llm_src_default():
    """Get default llm_src path by going up 4 directories from this script."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(script_dir, "..", "..", "..", ".."))


def detect_config_type(config):
    """Detect if config is disagg (has worker_config) or aggr (has server_configs)."""
    if "worker_config" in config:
        return "disagg"
    elif "server_configs" in config:
        return "aggr"
    else:
        raise ValueError("Cannot detect config type: missing worker_config or server_configs")


def extract_test_case_name(test_string):
    """Extract test case name from test string with brackets.

    Args:
        test_string: Full test string like 'perf/test_perf_sanity.py::test_e2e[aggr-config-test]'

    Returns:
        str: Test case name (content inside brackets), e.g., 'aggr-config-test'
    """
    # Remove TIMEOUT suffix if present
    test_string = re.sub(r"\s+TIMEOUT\s*\(\d+\)\s*$", "", test_string.strip())

    if "[" not in test_string or "]" not in test_string:
        raise ValueError(
            f"Invalid test string format. Expected test name with brackets: {test_string}"
        )
    return test_string.split("[")[-1].split("]")[0]


def parse_test_string(test_case_name: str):
    """Parse test case name to get config base name, select pattern, runtime, and benchmark_mode.

    Test name formats:
    - Disagg e2e: disagg_upload-e2e-{config_base}
    - Disagg e2e + lifecycle breakdown: disagg_upload-e2e-time_breakdown-{config_base}
    - Disagg gen_only: disagg_upload-gen_only-{config_base}
    - ctx_only: aggr_upload-ctx_only-{config_base} (runs aggr mode but reads disagg config)
    - ctx_only + lifecycle breakdown: aggr_upload-ctx_only-time_breakdown-{config_base}
    - gen_only_no_context: aggr_upload-gen_only_no_context-{config_base} (runs aggr
      mode but reads disagg config)
    - Regular aggr: aggr_upload-{config}-{server_name}

    The optional modifier segment (TEST_ID_MODIFIERS) sits between the benchmark
    mode and the config stem and is orthogonal to the mode.

    Returns:
        tuple: (config_base_name, select_pattern, runtime_mode, benchmark_mode,
                time_breakdown)
            - runtime_mode: "aggregated" or "disaggregated"
            - benchmark_mode: a DISAGG_CONFIG_MODES member, or None (normal aggr)
            - time_breakdown: True when the "time_breakdown" modifier is present
    """
    labels = test_case_name.split("-")

    # ValueError rather than assert throughout: these are test-id grammar
    # violations, and `python -O` removes assert statements, which would turn a
    # malformed id into a silent IndexError or a submission against the wrong
    # config instead of a clear rejection. Matches the sibling parser in
    # jenkins/scripts/perf/submit.py, which already raises.
    if len(labels) <= 1:
        raise ValueError(f"perf_sanity test must have a config file: {test_case_name}")

    def split_modifiers(rest, benchmark_mode):
        """Peel the optional modifier segment off the front of the stem."""
        time_breakdown = bool(rest) and rest[0] == TIME_BREAKDOWN_MODIFIER
        if time_breakdown:
            rest = rest[1:]
        if not rest:
            raise ValueError(f"Test name has a modifier but no config: {test_case_name}")
        # Same reason the --config-file path refuses this combination below: the id
        # is well-formed and parses fine, but test_perf_sanity.py never generates
        # it, so pytest would exit "no tests ran" after the whole job has been
        # queued, built and allocated.
        if time_breakdown and benchmark_mode not in TIME_BREAKDOWN_BENCHMARK_MODES:
            raise ValueError(
                f"The {TIME_BREAKDOWN_MODIFIER} modifier is not generated for "
                f"benchmark_mode {benchmark_mode!r}; supported modes are "
                f"{', '.join(TIME_BREAKDOWN_BENCHMARK_MODES)}: {test_case_name}"
            )
        return time_breakdown, "-".join(rest)

    prefix = labels[0]
    is_disagg_prefix = "disagg" in prefix
    is_aggr_prefix = "aggr" in prefix
    time_breakdown = False

    if is_disagg_prefix:
        # Disagg format: disagg_upload-{e2e|gen_only}[-{modifier}]-{config_base}
        if len(labels) <= 2:
            raise ValueError(f"Disagg test must have benchmark_mode and config: {test_case_name}")
        benchmark_mode = labels[1]  # e2e or gen_only
        if benchmark_mode not in DISAGG_BENCHMARK_MODES:
            raise ValueError(f"Invalid benchmark_mode for disagg: {benchmark_mode}")
        runtime_mode = "disaggregated"
        time_breakdown, config_base_name = split_modifiers(labels[2:], benchmark_mode)
        select_pattern = None
    elif is_aggr_prefix:
        # Check if this is a disagg config on the aggregated path
        # (aggr_upload-{ctx_only|gen_only_no_context}-{config_base})
        if len(labels) > 2 and labels[1] in AGGREGATED_DISAGG_YAML_MODES:
            # Runs in aggregated mode but reads disagg config
            benchmark_mode = labels[1]
            runtime_mode = "aggregated"
            time_breakdown, config_base_name = split_modifiers(labels[2:], benchmark_mode)
            select_pattern = None
        else:
            # Regular aggr: aggr_upload-config_yml or aggr_upload-config_yml-server_config_name
            benchmark_mode = None
            runtime_mode = "aggregated"
            config_base_name = labels[1]
            # select_pattern is server config name (e.g., "r1_fp8_dep8_mtp1_1k1k")
            select_pattern = "-".join(labels[2:]) if len(labels) > 2 else None
    else:
        raise ValueError(f"Invalid test name prefix: {prefix}")

    return config_base_name, select_pattern, runtime_mode, benchmark_mode, time_breakdown


def get_config_yaml_path(llm_src, config_base_name, benchmark_mode):
    """Get config yaml path based on benchmark_mode.

    Args:
        llm_src: Path to LLM source code
        config_base_name: Base name of config file (without .yaml extension)
        benchmark_mode: a DISAGG_CONFIG_MODES member, or None (for normal aggr)

    Returns:
        str: Full path to config yaml file
    """
    if benchmark_mode in DISAGG_CONFIG_MODES:
        config_dir = DISAGG_CONFIG_FOLDER
    else:
        config_dir = AGG_CONFIG_FOLDER
    # If relative path, join with llm root
    if not os.path.isabs(config_dir):
        config_dir = os.path.join(llm_src, config_dir)

    config_yaml_path = os.path.join(config_dir, f"{config_base_name}.yaml")

    if not os.path.exists(config_yaml_path):
        raise FileNotFoundError(f"Config file not found: {config_yaml_path}")

    return config_yaml_path


def get_hardware_config(config, runtime_mode, benchmark_mode, test_name=None):
    """Get hardware config based on mode."""
    hardware = config.get("hardware", {})
    gpus_per_node = hardware.get("gpus_per_node")

    if gpus_per_node is None:
        raise ValueError("Missing gpus_per_node in hardware configuration")

    # These modes read a disagg config but run in aggregated mode
    if benchmark_mode in AGGREGATED_DISAGG_YAML_MODES:
        worker_config = config.get("worker_config", {})
        if benchmark_mode == GEN_ONLY_NO_CONTEXT_MODE:
            # Use gen worker config to determine hardware
            gpus_per_server = gen_only_no_context_world_size(config)
        else:
            # Use ctx worker config to determine hardware
            gpus_per_server = ctx_only_world_size(config)

        nodes_per_server = (gpus_per_server + gpus_per_node - 1) // gpus_per_node
        total_nodes = nodes_per_server
        total_gpus = total_nodes * gpus_per_node
        gpus_per_node_per_server = min(gpus_per_server, gpus_per_node)

        return {
            "gpus_per_node": gpus_per_node,
            "gpus_per_server": gpus_per_server,
            "nodes_per_server": nodes_per_server,
            "gpus_per_node_per_server": gpus_per_node_per_server,
            "total_nodes": total_nodes,
            "total_gpus": total_gpus,
        }
    elif runtime_mode == "aggregated":
        # Normal aggregated mode
        server_configs = config.get("server_configs", [])
        server_config = None
        for sc in server_configs:
            if sc.get("name") == test_name:
                server_config = sc
                break

        if server_config is None:
            raise ValueError(f"Server config not found for test_name: {test_name}")

        tp = server_config.get("tensor_parallel_size", 1)
        pp = server_config.get("pipeline_parallel_size", 1)
        cp = server_config.get("context_parallel_size", 1)
        gpus_per_server = tp * pp * cp

        nodes_per_server = (gpus_per_server + gpus_per_node - 1) // gpus_per_node
        total_nodes = nodes_per_server
        total_gpus = total_nodes * gpus_per_node
        gpus_per_node_per_server = min(gpus_per_server, gpus_per_node)

        return {
            "gpus_per_node": gpus_per_node,
            "gpus_per_server": gpus_per_server,
            "nodes_per_server": nodes_per_server,
            "gpus_per_node_per_server": gpus_per_node_per_server,
            "total_nodes": total_nodes,
            "total_gpus": total_gpus,
        }
    else:
        # Disaggregated mode (e2e or gen_only)
        worker_config = config.get("worker_config", {})

        if is_gen_only_no_context(benchmark_mode, config):
            num_ctx_servers, num_gen_servers = gen_only_no_context_server_counts()
        else:
            num_ctx_servers = hardware.get("num_ctx_servers")
            num_gen_servers = hardware.get("num_gen_servers")

        ctx_config = worker_config.get("ctx", {})
        gen_config = worker_config.get("gen", {})
        ctx_tp = ctx_config.get("tensor_parallel_size", 1)
        ctx_pp = ctx_config.get("pipeline_parallel_size", 1)
        ctx_cp = ctx_config.get("context_parallel_size", 1)
        gpus_per_ctx_server = ctx_tp * ctx_pp * ctx_cp
        gen_tp = gen_config.get("tensor_parallel_size", 1)
        gen_pp = gen_config.get("pipeline_parallel_size", 1)
        gen_cp = gen_config.get("context_parallel_size", 1)
        gpus_per_gen_server = gen_tp * gen_pp * gen_cp

        if None in [
            num_ctx_servers,
            num_gen_servers,
            gpus_per_ctx_server,
            gpus_per_gen_server,
        ]:
            raise ValueError("Missing required hardware configuration")

        nodes_per_ctx_server = (gpus_per_ctx_server + gpus_per_node - 1) // gpus_per_node
        nodes_per_gen_server = (gpus_per_gen_server + gpus_per_node - 1) // gpus_per_node

        gpus_per_node_per_ctx_server = min(gpus_per_ctx_server, gpus_per_node)
        gpus_per_node_per_gen_server = min(gpus_per_gen_server, gpus_per_node)

        ctx_nodes = num_ctx_servers * nodes_per_ctx_server
        dwdp_size = 0 if is_gen_only_no_context(benchmark_mode, config) else dwdp_ctx_size(config)
        if dwdp_size:
            # One MPI step hosts every single-GPU ctx server, packed per node.
            _, ctx_nodes, _ = dwdp_ctx_layout(config)
        total_nodes = ctx_nodes + num_gen_servers * nodes_per_gen_server
        shared_layout = None
        if hardware.get("share_nodes", False):
            if dwdp_size:
                raise ValueError("hardware.share_nodes does not support a DWDP ctx group")
            if hardware.get("single_node", False):
                raise ValueError("hardware.share_nodes and hardware.single_node exclude each other")
            shared_layout = share_nodes_layout(
                gpus_per_node,
                num_gen_servers,
                gpus_per_gen_server,
                num_ctx_servers,
                gpus_per_ctx_server,
            )
            total_nodes = shared_layout["total_nodes"]
        total_gpus = total_nodes * gpus_per_node

        return {
            "num_ctx_servers": num_ctx_servers,
            "num_gen_servers": num_gen_servers,
            "gpus_per_node": gpus_per_node,
            "gpus_per_ctx_server": gpus_per_ctx_server,
            "gpus_per_gen_server": gpus_per_gen_server,
            "nodes_per_ctx_server": nodes_per_ctx_server,
            "nodes_per_gen_server": nodes_per_gen_server,
            "gpus_per_node_per_ctx_server": gpus_per_node_per_ctx_server,
            "gpus_per_node_per_gen_server": gpus_per_node_per_gen_server,
            "dwdp_size": dwdp_size,
            "ctx_nodes": ctx_nodes,
            "total_nodes": total_nodes,
            "total_gpus": total_gpus,
            "shared_layout": shared_layout,
        }


def single_node_disagg_hardware(config, benchmark_mode, hardware_config):
    """Layout for a disagg config that opts into one node with hardware.single_node.

    Such a job is one node and one pytest task: with DISAGG_SERVING_TYPE unset,
    test_perf_sanity.py starts the ctx and gen workers on disjoint GPUs of that
    node, the disagg server and the benchmark itself. Returns None for configs
    without the flag, which keep the per-role Slurm launch.
    """
    if not (config.get("hardware") or {}).get("single_node", False):
        return None
    if benchmark_mode != "e2e" or is_gen_only_no_context(benchmark_mode, config):
        raise ValueError(f"hardware.single_node supports the e2e mode only, not {benchmark_mode!r}")
    if hardware_config.get("dwdp_size"):
        raise ValueError("hardware.single_node does not support DWDP context servers")
    gpus_per_node = hardware_config["gpus_per_node"]
    worker_gpus = (
        hardware_config["num_ctx_servers"] * hardware_config["gpus_per_ctx_server"]
        + hardware_config["num_gen_servers"] * hardware_config["gpus_per_gen_server"]
    )
    if worker_gpus > gpus_per_node:
        raise ValueError(
            f"hardware.single_node: the workers need {worker_gpus} GPUs but "
            f"gpus_per_node is {gpus_per_node}"
        )
    return {
        "gpus_per_node": gpus_per_node,
        "gpus_per_server": worker_gpus,
        "nodes_per_server": 1,
        "gpus_per_node_per_server": 1,
        "total_nodes": 1,
        "total_gpus": gpus_per_node,
    }


def _join_env(*parts):
    """Space-join non-empty env-var strings (drops falsy entries)."""
    return " ".join(p for p in parts if p)


def get_env_config(config, runtime_mode, benchmark_mode=None, server_name=None):
    """Get worker / server / benchmark env vars from the yaml.

    Aggregated yaml stores env vars per server config under
    `server_configs[i].server_env_var`. Disaggregated yaml stores them at the
    top-level `environment.{worker,server,benchmark}_env_var`, plus optional
    `environment.{ctx,gen}_worker_env_var` for role-specific extras (appended
    to the shared `worker_env_var`).

    ctx_only and gen_only_no_context are hybrids: the launch path is aggregated,
    but the yaml is the disagg one, so the agg launch's "server_env_var" comes from
    `environment.worker_env_var` (merged with the ctx-side extras for ctx_only, the
    gen-side extras for gen_only_no_context).

    Returns: {worker_env_var (shared, back-compat),
              ctx_worker_env_var, gen_worker_env_var,
              server_env_var, benchmark_env_var}.
    """
    env = config.get("environment", {}) or {}
    common = env.get("worker_env_var", "") or ""
    ctx_extra = env.get("ctx_worker_env_var", "") or ""
    gen_extra = env.get("gen_worker_env_var", "") or ""
    ctx_env = _join_env(common, ctx_extra)
    gen_env = _join_env(common, gen_extra)
    if runtime_mode == "aggregated":
        if benchmark_mode in AGGREGATED_DISAGG_YAML_MODES:
            return {
                "worker_env_var": common,
                "ctx_worker_env_var": ctx_env,
                "gen_worker_env_var": gen_env,
                # These modes launch through the aggregated single-pytest path;
                # the env of the worker they actually run is what goes here.
                "server_env_var": (
                    gen_env if benchmark_mode == GEN_ONLY_NO_CONTEXT_MODE else ctx_env
                ),
                "benchmark_env_var": env.get("benchmark_env_var", "") or "",
            }
        agg_server_env_var = ""
        for sc in config.get("server_configs", []) or []:
            if sc.get("name") == server_name:
                agg_server_env_var = sc.get("server_env_var", "") or ""
                break
        return {
            "worker_env_var": "",
            "ctx_worker_env_var": "",
            "gen_worker_env_var": "",
            "server_env_var": agg_server_env_var,
            "benchmark_env_var": "",
        }
    return {
        "worker_env_var": common,
        "ctx_worker_env_var": ctx_env,
        "gen_worker_env_var": gen_env,
        "server_env_var": env.get("server_env_var", "") or "",
        "benchmark_env_var": env.get("benchmark_env_var", "") or "",
    }


def get_benchmark_config(config, benchmark_mode):
    """Get benchmark config based on mode."""
    if benchmark_mode is None:
        return {}
    benchmark = config.get("benchmark", {})
    concurrency = parse_positive_concurrency(benchmark.get("concurrency_list", "1"))

    return {
        "concurrency": concurrency,
    }


def get_benchmark_request_queue_size(config, concurrency):
    """Cap the gen-only fill target to the GEN executor's active capacity."""
    gen_config = (config.get("worker_config", {}) or {}).get("gen", {}) or {}
    concurrency = int(concurrency)
    max_batch_size = int(gen_config.get("max_batch_size", concurrency))
    enable_attention_dp = gen_config.get("enable_attention_dp", False)
    tp_size = int(gen_config.get("tensor_parallel_size", 1))
    max_capacity = max_batch_size * tp_size if enable_attention_dp else max_batch_size
    queue_size = min(max_capacity, concurrency)
    if queue_size < concurrency:
        print(
            "[WARNING] TLLM_BENCHMARK_REQ_QUEUES_SIZE capped to "
            f"{queue_size} (max_batch_size={max_batch_size}, tp_size={tp_size}, "
            f"attention_dp={enable_attention_dp}) instead of concurrency={concurrency}. "
            "The fill loop cannot reach a target above the GEN executor capacity."
        )
    return queue_size


def is_real_slurm_partition(partition):
    """True if partition should be passed to SLURM.

    Matches L0_Test.groovy: clusters such as oci-hsg use the sentinel name
    "unspecified" to mean "do not set --partition" (use the cluster default).
    """
    return bool(partition) and partition != "unspecified"


def default_slurm_partition():
    """Name of the cluster's default partition, which sinfo flags as '<name>*'.

    Needed when --partition is "unspecified": the job still lands on the default
    partition, so that is the partition whose GRES we must inspect. Returns ""
    when sinfo cannot answer or no partition is flagged as the default.
    """
    try:
        out = subprocess.check_output(
            ["sinfo", "-h", "-o", "%P"], stderr=subprocess.DEVNULL, text=True
        )
    except Exception:
        return ""
    names = (line.strip() for line in out.splitlines())
    return next((name[:-1] for name in names if name.endswith("*")), "")


def partition_gpu_gres(partition):
    """GRES the partition advertises, as a tri-state.

    Returns "gpu:<N>" when the partition advertises GPUs; some other non-empty
    string ("(null)" on clusters like EOS, which do not register GPUs as a
    generic resource) when it definitively advertises no GPU GRES; and None when
    sinfo could not answer, which callers must NOT read as "no GPUs here".
    generate_gpu_request() needs all three cases to stay distinct.
    """
    if not is_real_slurm_partition(partition):
        return None
    try:
        out = subprocess.check_output(
            ["sinfo", "-p", partition, "-h", "-o", "%G"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return None
    rows = [line.strip() for line in out.splitlines() if line.strip()]
    # One row per node state, so prefer a GPU row over a '(null)' one.
    gpu_rows = (row for row in rows if row.startswith("gpu:"))
    return next(gpu_rows, rows[0] if rows else None)


def generate_gpu_request(partition, gpus_per_node):
    """#SBATCH lines requesting GPUs, matching the target partition's config.

    --gpus-per-node is the request internal CI uses (L0_Test.groovy getNodeArgs);
    --gres is added only where the partition advertises a gpu GRES, since it is
    rejected as an invalid generic resource on clusters that register no GRES at
    all.

    When the caller names a real partition its GRES decides everything, so a
    GPU-less cluster still gets a GPU-less request. When the partition is
    "unspecified" we are on a cluster that relies on its default partition -- a
    GPU cluster by construction (see the BSL platform configs) -- and those
    partitions can reject a job that requests no GPUs outright, so always ask.
    """
    known_partition = is_real_slurm_partition(partition)
    gres = partition_gpu_gres(partition if known_partition else default_slurm_partition())
    if known_partition and (gres is not None and not gres.startswith("gpu:")):
        return []
    lines = [f"#SBATCH --gpus-per-node={gpus_per_node}"]
    if gres and gres.startswith("gpu:"):
        lines.append(f"#SBATCH --gres=gpu:{gpus_per_node}")
    return lines


def detect_cluster_name():
    """Best-effort Slurm cluster name detection on the submission frontend."""
    name = os.environ.get("SLURM_CLUSTER_NAME", "")
    if name:
        return name
    try:
        config_out = subprocess.check_output(
            ["scontrol", "show", "config"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        for line in config_out.splitlines():
            key, separator, value = line.partition("=")
            if key.strip() == "ClusterName" and separator:
                return value.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def generate_sbatch_params(args, hardware_config, work_dir):
    """Generate #SBATCH parameters."""
    total_nodes = hardware_config["total_nodes"]
    gpus_per_node = hardware_config["gpus_per_node"]
    total_gpus = hardware_config["total_gpus"]
    lines = [
        "#!/bin/bash",
        f"#SBATCH --nodes={total_nodes}",
        f"#SBATCH --segment={total_nodes}",
        f"#SBATCH --ntasks={total_gpus}",
        f"#SBATCH --ntasks-per-node={gpus_per_node}",
    ]
    lines += generate_gpu_request(args.partition, gpus_per_node)
    # Omit --partition when unspecified (same convention as L0_Test.groovy).
    if is_real_slurm_partition(args.partition):
        lines.append(f"#SBATCH --partition={args.partition}")
    lines += [
        f"#SBATCH --time={args.time}",
        f"#SBATCH --account={args.account}",
        f"#SBATCH -J {args.job_name}",
        f"#SBATCH -o {work_dir}/slurm-%j.out",
    ]
    return lines


def generate_srun_args(
    args, runtime_mode, timestamp, llm_src="", hardware_config=None, config=None
):
    """Generate srun arguments."""
    is_aggr = runtime_mode == "aggregated"
    container_name = f"{'aggr' if is_aggr else 'disagg'}_test-{timestamp}"

    lines = [
        f"--container-name={container_name}",
        f"--container-image={args.image}",
    ]

    if args.work_dir:
        lines.append(f"--container-workdir={args.work_dir}")

    # Build mount list: always include llm_src for install
    mounts = args.mounts if args.mounts else ""
    if llm_src and llm_src not in mounts:
        llm_src_mount = f"{llm_src}:{llm_src}"
        mounts = f"{mounts},{llm_src_mount}" if mounts else llm_src_mount
    mounts = add_eplb_shm_mount(mounts, config, llm_src)
    if mounts:
        lines.append(f"--container-mounts={mounts}")

    lines.append("--container-env=NVIDIA_IMEX_CHANNELS")

    # Single-GPU aggregated jobs run one process without MPI -- drop --mpi=pmix
    is_single_gpu_aggr = (
        is_aggr and hardware_config is not None and hardware_config.get("total_gpus") == 1
    )

    if args.mpi_type:
        lines.append(f"--mpi={args.mpi_type}")
    elif is_aggr and not is_single_gpu_aggr:
        lines.append("--mpi=pmix")

    return lines


def generate_pytest_command(
    test_prefix,
    work_dir,
    config_file_base_name,
    select_pattern,
    runtime_mode,
    benchmark_mode,
    waives_file="",
    time_breakdown=False,
):
    """Generate pytest command and test list."""
    # Generate test list content based on runtime_mode and benchmark_mode
    if runtime_mode == "disaggregated":
        # disagg_upload-{e2e|gen_only}[-{modifier}]-{config_base}
        label = format_test_label(benchmark_mode, time_breakdown)
        test_list_content = (
            f"perf/test_perf_sanity.py::test_e2e[disagg-{label}-{config_file_base_name}]"
        )
    elif benchmark_mode in AGGREGATED_DISAGG_YAML_MODES:
        # aggr_upload-{ctx_only|gen_only_no_context}[-{modifier}]-{config_base}
        label = format_test_label(benchmark_mode, time_breakdown)
        test_list_content = (
            f"perf/test_perf_sanity.py::test_e2e[aggr-{label}-{config_file_base_name}]"
        )
    else:
        # Normal aggr: aggr-{config}-{select_pattern}
        test_list_content = (
            f"perf/test_perf_sanity.py::test_e2e[aggr-{config_file_base_name}-{select_pattern}]"
        )

    test_list_path = os.path.join(work_dir, "test_list.txt")

    pytest_command = (
        f"pytest -v "
        f"perf/test_perf_sanity.py "
        f"--test-prefix={test_prefix} "
        f"--test-list={test_list_path} "
        f"--output-dir={work_dir} "
        f"-o junit_logging=out-err"
    )

    if waives_file:
        pytest_command += f" --waives-file={waives_file}"

    return pytest_command, test_list_content, test_list_path


def normalize_accuracy_config(acc_cfg: dict) -> dict:
    """Normalize accuracy config to nested tasks format used by accuracy_runner.py.

    Handles two input formats:

    Flat (perf-sanity style):
        {"enable_accuracy_test": bool, "model": str, "tasks": "gsm8k", "model_args_extra": str}

    Nested (examples/disaggregated/slurm/benchmark/config.yaml style):
        {"enable_accuracy_test": bool, "tasks": {"gsm8k": {"model": str, "model_args_extra": str, ...}}}

    Always returns the nested format.
    """
    if not acc_cfg:
        return acc_cfg
    tasks = acc_cfg.get("tasks")
    if isinstance(tasks, dict):
        return acc_cfg  # already nested
    # Flat format: tasks is a string like "gsm8k"
    task_name = tasks or "gsm8k"
    return {
        "enable_accuracy_test": acc_cfg.get("enable_accuracy_test", False),
        "tasks": {
            task_name: {
                "model": acc_cfg.get("model", "local-completions"),
                "model_args_extra": acc_cfg.get("model_args_extra", ""),
                "extra_kwargs": {},
            }
        },
    }


def replace_env_in_file(work_dir: str, file_path: str, env_vars: dict) -> str:
    """Read a file, replace env var placeholders, write to work_dir/lm_eval_configs/.

    Returns the lm_eval_configs directory path (for use as --include_path).
    Also copies utils.py from the same directory if present (needed for GPQA task).
    """
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    for key, value in env_vars.items():
        content = content.replace(key, value)
    tmp_dir = os.path.join(work_dir, "lm_eval_configs")
    os.makedirs(tmp_dir, exist_ok=True)
    with open(os.path.join(tmp_dir, os.path.basename(file_path)), "w", encoding="utf-8") as f:
        f.write(content)
    utils_py = os.path.join(os.path.dirname(file_path), "utils.py")
    if os.path.exists(utils_py):
        shutil.copy(utils_py, tmp_dir)
    return tmp_dir


def remove_whitespace_lines(lines):
    """Remove empty lines and strip whitespace."""
    return [line for line in lines if line.strip()]


def main():
    parser = argparse.ArgumentParser(
        description="Generate SLURM launch script for local runs (aggregated or disaggregated)"
    )
    parser.add_argument(
        "--test-list",
        default="",
        help="Test string, e.g., 'perf/test_perf_sanity.py::test_e2e[aggr-config-test_name]'. "
        "If both --test-list and --config-file are provided, --test-list takes precedence.",
    )
    parser.add_argument("--config-file", default="", help="Path to config YAML file")
    parser.add_argument(
        "--test-name",
        default="",
        help="Test name (only used for normal aggregated mode when --config-file is provided)",
    )
    parser.add_argument(
        "--benchmark-mode",
        default="",
        choices=[""] + list(DISAGG_CONFIG_MODES),
        help="Benchmark mode for disagg config (when --config-file is provided)",
    )
    parser.add_argument(
        "--time-breakdown",
        action="store_true",
        help="Record the per-request lifecycle breakdown; adds the "
        f"'{TIME_BREAKDOWN_MODIFIER}' modifier segment to the generated test id "
        "(when --config-file is provided)",
    )
    parser.add_argument(
        "--partition",
        required=True,
        help="SLURM partition; use 'unspecified' to omit #SBATCH --partition "
        "(cluster default; same convention as L0_Test.groovy)",
    )
    parser.add_argument("--time", default="02:00:00", help="SLURM time limit")
    parser.add_argument("--account", required=True, help="SLURM account")
    parser.add_argument("--job-name", required=True, help="SLURM job name")
    parser.add_argument("--image", required=True, help="Container image")
    parser.add_argument("--mounts", default="", help="Container mounts")
    parser.add_argument(
        "--work-dir",
        default="",
        help="Work directory (used for both workdir and container-workdir)",
    )
    parser.add_argument("--draft-launch-sh", default="", help="Path to draft-launch.sh script")
    parser.add_argument("--launch-sh", default="", help="Path to output launch.sh script")
    parser.add_argument("--run-sh", default="", help="Path to slurm_run.sh script")
    parser.add_argument("--install-sh", default="", help="Path to slurm_install.sh script")
    parser.add_argument("--llm-src", default="", help="Path to LLM source code")
    parser.add_argument("--llm-models-root", required=True, help="Path to LLM models root")
    parser.add_argument(
        "--build-wheel", action="store_true", help="Build wheel before running tests"
    )
    parser.add_argument(
        "--install-mode",
        default="source",
        choices=["source", "wheel"],
        help="Installation mode: source (pip install -e ., default) or wheel (pip install *.whl)",
    )
    parser.add_argument(
        "--wheel-path",
        default="",
        help="Path to a specific wheel file to install (used when INSTALL_MODE=wheel)",
    )
    parser.add_argument("--capture-nsys", action="store_true", help="Capture nsys profile")
    parser.add_argument(
        "--nsys-start-stop",
        default="1-100",
        help="Nsys start-stop range for aggregated mode (default: 1-100)",
    )
    parser.add_argument(
        "--ctx-nsys-start-stop",
        default="1-100",
        help="Nsys start-stop range for context workers in disaggregated mode (default: 1-100)",
    )
    parser.add_argument(
        "--gen-nsys-start-stop",
        default="1-100",
        help="Nsys start-stop range for generation workers in disaggregated mode (default: 1-100)",
    )
    parser.add_argument("--test-prefix", default="", help="Test prefix")
    parser.add_argument(
        "--waives-file",
        default="",
        help="Path to waives file for pytest (optional)",
    )
    parser.add_argument(
        "--mpi-type",
        default="",
        help="MPI type for srun (e.g. pmix, pmi2). If not set, aggregated runs default to"
        " --mpi=pmix; non-aggregated runs omit --mpi entirely.",
    )
    parser.add_argument(
        "--disagg-server-port",
        type=int,
        default=8000,
        help="Port the disagg server listens on (exported as DISAGG_SERVER_PORT)",
    )
    parser.add_argument(
        "--cluster-name",
        default="",
        help="Cluster name used with the GPU type to pick UCX env settings "
        "(bloom SlurmPartition.clusterName, e.g. gcp-nrt, aws-cmh). If not "
        "set, best-effort detected from SLURM_CLUSTER_NAME / scontrol; note "
        "Slurm's own ClusterName may differ from the bloom name.",
    )

    args = parser.parse_args()

    # Determine llm_src
    llm_src = args.llm_src if args.llm_src else get_llm_src_default()
    llm_src = os.path.abspath(llm_src)

    # Determine config_yaml, config_file_base_name, select_pattern, runtime_mode, and benchmark_mode
    # --test-list takes precedence over --config-file
    if args.test_list:
        test_case_name = extract_test_case_name(args.test_list)
        (
            config_file_base_name,
            select_pattern,
            runtime_mode,
            benchmark_mode,
            time_breakdown,
        ) = parse_test_string(test_case_name)
        config_yaml = get_config_yaml_path(llm_src, config_file_base_name, benchmark_mode)
    elif args.config_file:
        config_yaml = os.path.abspath(args.config_file)
        config_file_base_name = os.path.splitext(os.path.basename(config_yaml))[0]

        # Load config to detect type
        with open(config_yaml, "r") as f:
            config = yaml.safe_load(f)

        config_type = detect_config_type(config)

        if config_type == "disagg":
            # Disagg config - need benchmark_mode
            benchmark_mode = args.benchmark_mode if args.benchmark_mode else "e2e"
            if benchmark_mode in AGGREGATED_DISAGG_YAML_MODES:
                runtime_mode = "aggregated"
            else:
                runtime_mode = "disaggregated"
            select_pattern = None
            time_breakdown = args.time_breakdown
            # Refuse here rather than at collection: the id this would compose
            # (e.g. `disagg-gen_only-time_breakdown-<stem>`) is well-formed and
            # parses fine, but test_perf_sanity.py never generates it, so pytest
            # would exit "no tests ran" after the whole job has been queued,
            # built and allocated.
            if time_breakdown and benchmark_mode not in TIME_BREAKDOWN_BENCHMARK_MODES:
                raise ValueError(
                    f"--time-breakdown is not supported for --benchmark_mode "
                    f"{benchmark_mode!r}; supported modes are "
                    f"{', '.join(TIME_BREAKDOWN_BENCHMARK_MODES)}"
                )
        else:
            # Aggr config
            runtime_mode = "aggregated"
            benchmark_mode = None
            select_pattern = args.test_name
            time_breakdown = False
            if not select_pattern:
                raise ValueError("--test-name is required for aggregated config")
    else:
        raise ValueError("Either --test-list or --config-file must be provided")

    # Always rebuild test_case_name from parsed components so it matches the
    # pytest test id written into test_list.txt by generate_pytest_command
    # (which strips the `_upload` prefix). Without this, when --test-list is
    # supplied with the long form (e.g. `disagg_upload-...`), test_output_dir
    # would carry `_upload` while test_perf_sanity.py creates its working dir
    # under the stripped form — producing two divergent folders.
    if runtime_mode == "disaggregated":
        label = format_test_label(benchmark_mode, time_breakdown)
        test_case_name = f"disagg-{label}-{config_file_base_name}"
    elif benchmark_mode in AGGREGATED_DISAGG_YAML_MODES:
        label = format_test_label(benchmark_mode, time_breakdown)
        test_case_name = f"aggr-{label}-{config_file_base_name}"
    else:
        test_case_name = f"aggr-{config_file_base_name}-{select_pattern}"

    # Load config if not already loaded
    if not args.config_file:
        with open(config_yaml, "r") as f:
            config = yaml.safe_load(f)

    # Detect GPU type and cluster only where a UCX transport pin is selected.
    if runtime_mode == "disaggregated" or benchmark_mode == GEN_ONLY_NO_CONTEXT_MODE:
        supported_gpus = config.get("metadata", {}).get("supported_gpus", [])
        gpu_type = gpu_type_from_supported_gpus(supported_gpus)
        cluster_name = args.cluster_name or detect_cluster_name()
    else:
        gpu_type = ""
        cluster_name = ""

    # Create timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Determine work_dir
    work_dir = args.work_dir
    if not work_dir:
        work_dir = os.path.join(llm_src, "jenkins", "scripts", "perf", "local", timestamp)
    os.makedirs(work_dir, exist_ok=True)

    # Per-test output directory consumed by slurm_launch_draft.sh. Same shape
    # as PerfSanityTestConfig.get_commands: <output_dir>/<test_case_name>.
    test_output_dir = os.path.join(work_dir, test_case_name)

    test_prefix = args.test_prefix if args.test_prefix else f"{llm_src}/tests/integration/defs"

    # Determine paths
    launch_sh = args.launch_sh if args.launch_sh else os.path.join(work_dir, "slurm_launch.sh")
    run_sh = (
        args.run_sh
        if args.run_sh
        else os.path.join(llm_src, "jenkins", "scripts", "perf", "local", "slurm_run.sh")
    )
    install_sh = (
        args.install_sh
        if args.install_sh
        else os.path.join(llm_src, "jenkins", "scripts", "perf", "local", "slurm_install.sh")
    )
    draft_launch_sh = args.draft_launch_sh
    if not draft_launch_sh:
        draft_launch_sh = os.path.join(
            llm_src,
            "jenkins",
            "scripts",
            "perf",
            "disaggregated" if runtime_mode == "disaggregated" else "aggregated",
            "slurm_launch_draft.sh",
        )

    # Get configs based on mode
    env_config = get_env_config(config, runtime_mode, benchmark_mode, select_pattern)
    bm_config = get_benchmark_config(config, benchmark_mode)
    hardware_config = get_hardware_config(
        config,
        runtime_mode,
        benchmark_mode,
        test_name=select_pattern,
    )
    single_node_hardware = (
        single_node_disagg_hardware(config, benchmark_mode, hardware_config)
        if runtime_mode == "disaggregated"
        else None
    )
    # The Slurm launch shape: a single-node disagg job launches like an
    # aggregated one, and test_perf_sanity.py starts the disagg roles itself.
    launch_mode = runtime_mode
    if single_node_hardware:
        hardware_config = single_node_hardware
        launch_mode = "aggregated"
        if not args.draft_launch_sh:
            draft_launch_sh = os.path.join(
                llm_src, "jenkins", "scripts", "perf", "aggregated", "slurm_launch_draft.sh"
            )
        print("Single-node disagg: one node, one pytest task starting every role")

    # Generate sbatch params
    sbatch_lines = generate_sbatch_params(args, hardware_config, work_dir)

    # Generate srun args
    srun_args_lines = generate_srun_args(
        args, launch_mode, timestamp, llm_src, hardware_config, config
    )

    # Generate pytest command
    pytest_command, test_list_content, test_list_path = generate_pytest_command(
        test_prefix,
        work_dir,
        config_file_base_name,
        select_pattern,
        runtime_mode,
        benchmark_mode,
        waives_file=args.waives_file,
        time_breakdown=time_breakdown,
    )

    # Write test list file
    with open(test_list_path, "w") as f:
        f.write(test_list_content + "\n")

    # Build script prefix lines
    script_prefix_lines = sbatch_lines.copy()

    # Add export variables
    script_prefix_lines.extend(
        [
            f"export llmSrcNode='{llm_src}'",
            f"export jobWorkspace='{work_dir}'",
            f"export runScript='{run_sh}'",
            f"export installScript='{install_sh}'",
            f"export configYamlPath='{config_yaml}'",
            f"export BUILD_WHEEL={'true' if args.build_wheel else 'false'}",
            f"export INSTALL_MODE='{args.install_mode}'",
            f"export WHEEL_PATH='{args.wheel_path}'",
        ]
    )

    # Generic, opt-in passthrough hooks (no-op unless the env vars are set), kept
    # BOLT-agnostic so the perf harness carries no BOLT-specific coupling:
    #   POST_INSTALL_HOOK        - script run inside the container on each node
    #                              once, after install (see slurm_install.sh).
    #   EXTRA_CONTAINER_EXPORTS  - ';'-separated KEY=VALUE list, forwarded as
    #                              exports (inherited into the container like
    #                              INSTALL_MODE). Lets a hook receive its config.
    _post_install_hook = os.environ.get("POST_INSTALL_HOOK", "")
    if _post_install_hook:
        script_prefix_lines.append(f"export POST_INSTALL_HOOK='{_post_install_hook}'")
    for _kv in os.environ.get("EXTRA_CONTAINER_EXPORTS", "").split(";"):
        _kv = _kv.strip()
        if _kv:
            script_prefix_lines.append(f"export {_kv}")

    # Repeat EXTRA_CONTAINER_EXPORTS in each role's command prefix so these
    # values are applied immediately before launching the command. Other exported
    # variables still inherit normally; an inline prefix is not an allowlist.
    # Values here are simple (no spaces); unset means no additional assignments.
    _extra_inline_exports = " ".join(
        _kv.strip()
        for _kv in os.environ.get("EXTRA_CONTAINER_EXPORTS", "").split(";")
        if _kv.strip()
    )
    _extra_inline_prefix = f"{_extra_inline_exports} " if _extra_inline_exports else ""
    reject_share_nodes_device_mask(
        hardware_config.get("shared_layout"),
        {
            "EXTRA_CONTAINER_EXPORTS": _extra_inline_exports,
            "environment.worker_env_var or ctx_worker_env_var": env_config["ctx_worker_env_var"],
            "environment.worker_env_var or gen_worker_env_var": env_config["gen_worker_env_var"],
        },
        config,
        llm_src,
    )

    nsys_prefix = ""
    tllm_profile_start_stop = ""
    ctx_tllm_profile_start_stop = ""
    gen_tllm_profile_start_stop = ""
    if args.capture_nsys:
        if runtime_mode == "disaggregated":
            nsys_output = f"{work_dir}/nsys.%q{{DISAGG_SERVING_TYPE}}.rank%q{{SLURM_PROCID}}"
        else:
            nsys_output = f"{work_dir}/nsys.rank%q{{SLURM_PROCID}}"
        nsys_prefix = (
            "nsys profile"
            " -t cuda,nvtx,python-gil"
            " --sample cpu"
            " --cuda-graph-trace node"
            " -e TLLM_PROFILE_RECORD_GC=1,TLLM_LLMAPI_ENABLE_NVTX=1,TLLM_TORCH_PROFILE_TRACE=trace.json"
            " --trace-fork-before-exec=true"
            " -f true"
            " --gpu-metrics-devices=none"
            " -c cudaProfilerApi"
            " --capture-range-end=stop"
            " --export=sqlite"
            f" -o {nsys_output}"
        )
        tllm_profile_start_stop = args.nsys_start_stop
        ctx_tllm_profile_start_stop = args.ctx_nsys_start_stop
        gen_tllm_profile_start_stop = args.gen_nsys_start_stop

    # When the user supplied --config-file, point the config-folder env vars at the
    # directory that contains that file so pytest parametrisation discovers it directly
    # instead of looking in the default tests/scripts/perf-sanity/ directories.
    if args.config_file:
        config_dir = os.path.dirname(os.path.abspath(args.config_file))
        effective_agg_config_folder = (
            config_dir if runtime_mode == "aggregated" else AGG_CONFIG_FOLDER
        )
        effective_disagg_config_folder = (
            config_dir if runtime_mode == "disaggregated" else DISAGG_CONFIG_FOLDER
        )
    else:
        effective_agg_config_folder = AGG_CONFIG_FOLDER
        effective_disagg_config_folder = DISAGG_CONFIG_FOLDER

    pytest_common_vars = (
        f"LLM_ROOT='{llm_src}' "
        f"LLM_BACKEND_ROOT='{llm_src}/triton_backend' "
        f"LLM_MODELS_ROOT='{args.llm_models_root}' "
        f"AGG_CONFIG_FOLDER='{effective_agg_config_folder}' "
        f"DISAGG_CONFIG_FOLDER='{effective_disagg_config_folder}' "
    )
    llmapi_launch = f"{llm_src}/tensorrt_llm/llmapi/trtllm-llmapi-launch"

    # Add shared exports
    script_prefix_lines.extend(
        [
            f"export CAPTURE_NSYS={'true' if args.capture_nsys else 'false'}",
            f'export NSYS_PREFIX="{nsys_prefix}"',
            f'export LLM_API_LAUNCH="{llmapi_launch}"',
            f'export PYTEST_COMMON_VARS="{pytest_common_vars}"',
            f'export PYTEST_COMMAND="{pytest_command}"',
        ]
    )

    server_env_vars = ""
    benchmark_env_var = ""
    if single_node_hardware:
        # Worker, server and client env vars come from the yaml inside
        # test_perf_sanity.py, which applies them per role.
        ucx_tls_cmd = get_ucx_tls_cmd(cluster_name, gpu_type)
        print(f"UCX env: cluster={cluster_name!r} gpu={gpu_type!r} -> {ucx_tls_cmd!r}")
        script_prefix_lines.extend(
            [
                "export DISAGG_SINGLE_NODE=1",
                (
                    f'export pytestCommand="{ucx_tls_cmd} {_extra_inline_prefix}'
                    "FLASHINFER_JIT_DIR=/tmp/flashinfer_jit_cache HF_HOME=/tmp/hf_home"
                    f' $PYTEST_COMMON_VARS $PYTEST_COMMAND --junitxml={work_dir}/report.xml"'
                ),
                f"export gpusPerNode={hardware_config['gpus_per_node']}",
                f"export gpusPerNodePerServer={hardware_config['gpus_per_node_per_server']}",
                f"export totalNodes={hardware_config['total_nodes']}",
                f"export totalGpus={hardware_config['total_gpus']}",
                f"export testOutputDir={test_output_dir}",
            ]
        )
        srun_args_lines.append("--container-env=pytestCommand")
    elif runtime_mode == "disaggregated":
        # Build worker env vars (split into ctx and gen for role-specific
        # settings). get_env_config already merged the shared worker_env_var
        # with any per-role ctx_worker_env_var / gen_worker_env_var from yaml.
        ctx_worker_env_var = env_config.get("ctx_worker_env_var", "")
        gen_worker_env_var = env_config.get("gen_worker_env_var", "")
        # FLASHINFER_WORKSPACE_BASE/FLASHINFER_CUBIN_DIR keep FlashInfer's JIT
        # workspace and cubin cache (including their file locks and mmapped
        # artifacts) on node-local storage. Without them llmapi.mpi_session
        # falls back to ~/.cache inside the container, which can sit on a
        # shared filesystem where flock/mmap are unreliable (ESTALE/SIGBUS).
        ctx_worker_env_vars = (
            f"{_extra_inline_prefix}"
            f"TLLM_PROFILE_START_STOP='{ctx_tllm_profile_start_stop}' "
            f"FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer_ws_\\${{SLURM_LOCALID}} "
            f"FLASHINFER_CUBIN_DIR=/tmp/flashinfer_cubin_\\${{SLURM_LOCALID}} "
            f"HF_HOME=/tmp/hf_home "
            f"{ctx_worker_env_var}"
        )
        gen_worker_env_vars = (
            f"{_extra_inline_prefix}"
            f"TLLM_PROFILE_START_STOP='{gen_tllm_profile_start_stop}' "
            f"FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer_ws_\\${{SLURM_LOCALID}} "
            f"FLASHINFER_CUBIN_DIR=/tmp/flashinfer_cubin_\\${{SLURM_LOCALID}} "
            f"HF_HOME=/tmp/hf_home "
            f"{gen_worker_env_var}"
        )
        server_env_vars = f"{_extra_inline_prefix}{env_config.get('server_env_var', '')}"
        benchmark_env_var = f"{_extra_inline_prefix}{env_config.get('benchmark_env_var', '')}"
        # Handle gen only mode
        if is_gen_only_no_context(benchmark_mode, config):
            gen_worker_env_vars = f"TRTLLM_DISAGG_BENCHMARK_GEN_ONLY=1 {gen_worker_env_vars}"
            server_env_vars = f"TRTLLM_DISAGG_BENCHMARK_GEN_ONLY=1 {server_env_vars}"
            script_prefix_lines.append("export TRTLLM_DISAGG_BENCHMARK_GEN_ONLY=1")
            srun_args_lines.append("--container-env=TRTLLM_DISAGG_BENCHMARK_GEN_ONLY")
        elif benchmark_mode == "gen_only":
            concurrency = bm_config.get("concurrency", 1)
            queue_size = get_benchmark_request_queue_size(config, concurrency)
            # GEN worker only: the same flag on the CTX worker has been seen to
            # hang gen_only runs with KV blocks never released.
            gen_worker_env_vars = (
                f"TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP=1 "
                f"TLLM_BENCHMARK_REQ_QUEUES_SIZE={queue_size} {gen_worker_env_vars}"
            )

        ucx_tls_cmd = get_ucx_tls_cmd(cluster_name, gpu_type)
        print(f"UCX env: cluster={cluster_name!r} gpu={gpu_type!r} -> {ucx_tls_cmd!r}")
        # Every DWDP ctx rank runs pytest itself (trtllm-llmapi-launch would run
        # it on rank 0 only), so those ranks use the per-rank launcher instead.
        ctx_launcher = (
            f"bash {llm_src}/jenkins/scripts/perf/disaggregated/dwdp_ctx_rank.sh"
            if hardware_config.get("dwdp_size")
            else "$LLM_API_LAUNCH"
        )
        script_prefix_lines.extend(
            [
                f'export CTX_WORKER_ENV_VARS="{ctx_worker_env_vars}"',
                f'export GEN_WORKER_ENV_VARS="{gen_worker_env_vars}"',
                f'export SERVER_ENV_VARS="{server_env_vars}"',
                f'export BENCHMARK_ENV_VARS="{benchmark_env_var}"',
                (
                    f'export pytestCommandCTXWorker="{ucx_tls_cmd}'
                    " $CTX_WORKER_ENV_VARS $PYTEST_COMMON_VARS"
                    f" $NSYS_PREFIX {ctx_launcher}"
                    f' $PYTEST_COMMAND --junitxml={work_dir}/report.xml"'
                ),
                (
                    f'export pytestCommandGENWorker="{ucx_tls_cmd}'
                    " $GEN_WORKER_ENV_VARS $PYTEST_COMMON_VARS"
                    " $NSYS_PREFIX $LLM_API_LAUNCH"
                    f' $PYTEST_COMMAND --junitxml={work_dir}/report.xml"'
                ),
                (
                    f'export pytestCommandDisaggServer="{ucx_tls_cmd}'
                    ' $SERVER_ENV_VARS $PYTEST_COMMON_VARS $PYTEST_COMMAND"'
                ),
                (
                    f'export pytestCommandBenchmark="{ucx_tls_cmd} $BENCHMARK_ENV_VARS $PYTEST_COMMON_VARS'
                    f' $PYTEST_COMMAND --junitxml={work_dir}/report.xml"'
                ),
                f"export numCtxServers={hardware_config.get('num_ctx_servers', '')}",
                f"export numGenServers={hardware_config.get('num_gen_servers', '')}",
                f"export gpusPerNode={hardware_config.get('gpus_per_node', '')}",
                f"export gpusPerCtxServer={hardware_config.get('gpus_per_ctx_server', '')}",
                f"export gpusPerGenServer={hardware_config.get('gpus_per_gen_server', '')}",
                f"export nodesPerCtxServer={hardware_config.get('nodes_per_ctx_server', '')}",
                f"export nodesPerGenServer={hardware_config.get('nodes_per_gen_server', '')}",
                f"export gpusPerNodePerCtxServer={hardware_config.get('gpus_per_node_per_ctx_server', '')}",
                f"export gpusPerNodePerGenServer={hardware_config.get('gpus_per_node_per_gen_server', '')}",
                f"export dwdpCtxSize={hardware_config.get('dwdp_size', 0)}",
                f"export dwdpCtxNodes={hardware_config.get('ctx_nodes', '')}",
                f"export totalNodes={hardware_config.get('total_nodes', '')}",
                f"export totalGpus={hardware_config.get('total_gpus', '')}",
                *share_nodes_exports(hardware_config.get("shared_layout")),
                f"export testOutputDir={test_output_dir}",
            ]
        )

        # Cache-transceiver network precheck (same wiring as jenkins/scripts/
        # perf/submit.py): reuses the exact ucx_tls_cmd + worker env strings
        # of the real worker steps; enable policy and timeouts come from
        # precheck_config (single owner).
        pcfg = _import_precheck_config(llm_src)
        precheck_enabled = pcfg.precheck_enabled(config)
        script_prefix_lines.extend(
            pcfg.precheck_prefix_lines(
                config,
                benchmark_mode,
                config_path_expr="$configYamlPath",
                ucx_tls_cmd=ucx_tls_cmd,
                max_world=max(
                    hardware_config.get("gpus_per_ctx_server", 0) or 0,
                    hardware_config.get("gpus_per_gen_server", 0) or 0,
                ),
                llm_models_root=args.llm_models_root if precheck_enabled else None,
            )
        )

        # Add srun args for disagg
        srun_args_lines.extend(
            ["--container-env=DISAGG_SERVING_TYPE", "--container-env=pytestCommand"]
        )
        if precheck_enabled:
            srun_args_lines.append("--container-env=LLM_MODELS_ROOT")
    else:
        worker_env_vars = (
            f"TLLM_PROFILE_START_STOP='{tllm_profile_start_stop}' "
            f"FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer_ws_\\${{SLURM_LOCALID}} "
            f"FLASHINFER_CUBIN_DIR=/tmp/flashinfer_cubin_\\${{SLURM_LOCALID}} "
            f"HF_HOME=/tmp/hf_home "
        )
        # Aggregated mode (including ctx_only).
        # For regular agg, server_env_var (from the matched server_configs entry)
        # carries spec-decode flags like TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS;
        # for ctx_only, get_env_config maps environment.worker_env_var into the
        # server_env_var slot. Both reach all SLURM ranks via env-prefix on
        # pytestCommand before trtllm-llmapi-launch dispatches.
        agg_server_env_vars = env_config.get("server_env_var", "")
        agg_ucx_prefix = ""
        if benchmark_mode == GEN_ONLY_NO_CONTEXT_MODE:
            ucx_tls_cmd = get_ucx_tls_cmd(cluster_name, gpu_type)
            print(f"UCX env: cluster={cluster_name!r} gpu={gpu_type!r} -> {ucx_tls_cmd!r}")
            agg_ucx_prefix = ucx_tls_cmd.strip()
            agg_server_env_vars = _join_env(
                "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY=1", agg_server_env_vars
            )
            script_prefix_lines.append("export TRTLLM_DISAGG_BENCHMARK_GEN_ONLY=1")
            srun_args_lines.append("--container-env=TRTLLM_DISAGG_BENCHMARK_GEN_ONLY")
        ucx_seg = f"{agg_ucx_prefix} " if agg_ucx_prefix else ""
        launcher_seg = "" if hardware_config.get("total_gpus") == 1 else " $LLM_API_LAUNCH"
        # Aggregated mode (including ctx_only)
        script_prefix_lines.extend(
            [
                f'export WORKER_ENV_VARS="{worker_env_vars}"',
                f'export SERVER_ENV_VARS="{agg_server_env_vars}"',
                (
                    f'export pytestCommand="{ucx_seg}'
                    "$SERVER_ENV_VARS $WORKER_ENV_VARS $PYTEST_COMMON_VARS"
                    f"{launcher_seg}"
                    f' $PYTEST_COMMAND --junitxml={work_dir}/report.xml"'
                ),
                f"export gpusPerNode={hardware_config.get('gpus_per_node', '')}",
                f"export gpusPerNodePerServer={hardware_config.get('gpus_per_node_per_server', '')}",
                f"export totalNodes={hardware_config.get('total_nodes', '')}",
                f"export totalGpus={hardware_config.get('total_gpus', '')}",
                f"export testOutputDir={test_output_dir}",
            ]
        )
        # Exported job variables inherit by default. This requests priority for
        # pytestCommand over a same-named container value; it is not an allowlist.
        srun_args_lines.append("--container-env=pytestCommand")

    # Export accuracy config to BENCHMARK node (disagg only)
    if runtime_mode == "disaggregated":
        acc_cfg = normalize_accuracy_config(config.get("accuracy", {}))
        if acc_cfg.get("enable_accuracy_test"):
            env_sub = {"LLM_MODELS_ROOT": args.llm_models_root}
            processed = copy.deepcopy(acc_cfg)
            for task_cfg in processed.get("tasks", {}).values():
                extra = task_cfg.get("extra_kwargs", {})
                if "custom_config" in extra:
                    cfg_path = extra.pop("custom_config")
                    if not os.path.isabs(cfg_path):
                        cfg_path = os.path.join(llm_src, cfg_path)
                    extra["include_path"] = replace_env_in_file(work_dir, cfg_path, env_sub)
            # Determine model_dir_name from config metadata (used by accuracy_runner.py to build model_path)
            model_dir_name = config.get("metadata", {}).get("model_dir_name", "")
            # Path to the accuracy runner script (co-located with this submit.py)
            accuracy_runner = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "accuracy_runner.py"
            )
            script_prefix_lines.extend(
                [
                    f"export ACCURACY_CONFIG_JSON='{json.dumps(processed)}'",
                    f"export DISAGG_SERVER_PORT={args.disagg_server_port}",
                    f"export MODEL_DIR_NAME='{model_dir_name}'",
                    # pytestCommandAccuracy is the command run by slurm_run.sh on the ACCURACY_TEST node.
                    # DISAGG_SERVER_HOST is set at runtime by the draft launch script
                    # (disagg: slurm_launch_disagg_draft.sh; aggregated: slurm_launch_draft.sh).
                    f'export pytestCommandAccuracy="python3 {accuracy_runner}"',
                ]
            )
            srun_args_lines.extend(
                [
                    "--container-env=ACCURACY_CONFIG_JSON",
                    "--container-env=DISAGG_SERVER_PORT",
                    "--container-env=MODEL_DIR_NAME",
                    "--container-env=DISAGG_SERVER_HOST",
                ]
            )

    # Remove whitespace lines
    script_prefix_lines = remove_whitespace_lines(script_prefix_lines)

    # Format srun args
    srun_args_lines = ["srunArgs=("] + [f'  "{line}"' for line in srun_args_lines] + [")"]
    srun_args = "\n".join(srun_args_lines)

    # Read draft launch script
    with open(draft_launch_sh, "r") as f:
        draft_launch_content = f.read()
    draft_launch_lines = draft_launch_content.split("\n")
    draft_launch_lines = remove_whitespace_lines(draft_launch_lines)
    draft_launch_content = "\n".join(draft_launch_lines)

    # The disagg draft calls run_cache_transceiver_precheck; splice in the gate
    # function library ahead of it (single owner: precheck_config).
    gate_content = ""
    if launch_mode == "disaggregated":
        gate_content = pcfg.gate_library_content(draft_launch_sh, llm_src)

    # Combine and write launch script
    script_prefix = "\n".join(script_prefix_lines)
    final_script = f"{script_prefix}\n\n{srun_args}\n\n{gate_content}{draft_launch_content}"

    with open(launch_sh, "w") as f:
        f.write(final_script)

    # Make scripts executable
    os.chmod(launch_sh, 0o755)
    for script_path in [run_sh, install_sh]:
        if os.path.exists(script_path):
            os.chmod(script_path, 0o755)
        else:
            print(f"Warning: Script not found, skipping chmod: {script_path}")

    print(f"\nLaunch script generated at: {launch_sh}")
    print("\nTo submit the job, run:")
    print(f"  sbatch {launch_sh}")


if __name__ == "__main__":
    main()
