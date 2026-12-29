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
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import traceback
from datetime import datetime
from typing import Any, Dict, List, Tuple

import yaml

DEFAULT_SERVER_HEALTH_TIMEOUT = 1800


def parse_args():
    parser = argparse.ArgumentParser(
        description='Submit disaggregated benchmark job')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('-c',
                       '--config',
                       type=str,
                       help='Path to the configuration YAML file')
    group.add_argument('-d',
                       '--dir',
                       type=str,
                       help='Directory containing YAML configuration files')
    parser.add_argument('--log-dir',
                        type=str,
                        default=None,
                        help='Log directory')
    parser.add_argument('--dry-run',
                        action='store_true',
                        help='Dry run the Python part, test purpose only')
    return parser.parse_args()


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_server_health_timeout(env_config: Dict[str, Any]) -> int:
    """Return the configured server health timeout in seconds."""
    timeout = env_config.get('server_health_timeout',
                             DEFAULT_SERVER_HEALTH_TIMEOUT)
    if isinstance(timeout,
                  bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError(
            "environment.server_health_timeout must be a positive integer")
    return timeout


def save_worker_config(worker_config, output_path):
    """Save worker config to a separate YAML file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        yaml.dump(worker_config, f, default_flow_style=False)


#: Manifest the single mooncake_master in disaggr_torch.slurm publishes.
MOONCAKE_POOL_FILE_NAME = 'pool.json'


def mooncake_pool_config(worker_config):
    """The mooncake_store block of worker_config, or None if unused."""
    connector_config = worker_config.get('kv_connector_config') or {}
    if connector_config.get('connector') != 'mooncake-store':
        return None
    return connector_config.setdefault('mooncake_store', {})


def resolve_mooncake_pool(worker_config, pool_file):
    """Point a mooncake-store worker config at the pool this job will start.

    The path depends on the log directory, which config.yaml cannot know, so
    it is filled in here rather than asked of the user. An explicit value is
    left alone, for a pool run outside this script.

    Returns:
        Whether worker_config uses the connector at all.
    """
    pool_config = mooncake_pool_config(worker_config)
    if pool_config is None:
        return False
    pool_config.setdefault('pool', f"file://{pool_file}")
    return True


def save_mooncake_worker_config(worker_config, log_dir, role, instance_id):
    """Per-server copy of worker_config naming its own run directory.

    The Mooncake client config a server renders into run_dir names that
    server's role and its node's RDMA devices, so servers cannot share one.

    Returns:
        The path written, or None if worker_config does not use the connector.
    """
    if mooncake_pool_config(worker_config) is None:
        return None
    per_server = copy.deepcopy(worker_config)
    mooncake_pool_config(per_server).setdefault(
        'run_dir',
        os.path.join(log_dir, f"mooncake_{role.lower()}_{instance_id}"))
    config_path = os.path.join(log_dir,
                               f"{role.lower()}_config_{instance_id}.yaml")
    save_worker_config(per_server, config_path)
    return config_path


#: Rendezvous directory of the KV cache manager v2 remote level, under log_dir.
REMOTE_CACHE_DIR_NAME = 'kvcm2_remote'


def resolve_remote_cache(worker_config: Dict[str, Any],
                         role_layout: Dict[str, Tuple[int, int]],
                         directory: str) -> None:
    """Fill the job-wide fields of the KV cache remote level from the layout.

    Each role's kv_cache_config.remote_cache_config gets the job's rendezvous
    directory; a role with a `level` also gets `level.expected`: the number of
    donating ranks (restricted to `donor.ranks` when set within each server's
    MPI world) and the bytes all ranks with a level claim, which only the
    launcher can count. The claim is the sum of level.size: ranks round each
    layer group up to whole chunks, which the launcher cannot see, so a claim
    that runs out stops once every expected donor has reported. An explicit
    `level.expected` is left alone.

    Args:
        worker_config: {'ctx': ..., 'gen': ...} worker configs, edited in place.
        role_layout: {'ctx': (num_servers, world_size), 'gen': ...} server count
            and per-server MPI world size for each role in the job.
        directory: Rendezvous directory to use when none is set.

    Raises:
        ValueError: Roles sharing a directory set different transports, a
            donor sets an invalid `ranks` list, or a job-local remote level
            without explicit `expected` has 0 donating ranks.
    """
    remote = {}
    for role in ('ctx', 'gen'):
        kv_cache_config = worker_config[role].get('kv_cache_config') or {}
        if kv_cache_config.get('remote_cache_config'):
            remote[role] = kv_cache_config['remote_cache_config']
            remote[role].setdefault('directory', directory)
    # Donors and claims are counted per rendezvous directory, whose ranks must
    # share one transport: a client passes over donors of another transport.
    by_directory = {}
    for role, config in remote.items():
        by_directory.setdefault(config['directory'], []).append(role)
    for shared, roles in by_directory.items():
        transports = {
            role: (remote[role].get('transport') or {}).get('kind', 'nixl')
            for role in roles
        }
        if len(set(transports.values())) > 1:
            raise ValueError(
                f"remote_cache_config of roles {', '.join(roles)} share "
                f"directory {shared!r} with different transports {transports}; "
                "use one transport, or a directory per role")
        num_donors = 0
        for role in roles:
            donor = remote[role].get('donor')
            if donor:
                ranks = donor.get('ranks')
                num_servers, world_size = role_layout[role]
                if ranks is None:
                    num_donors += num_servers * world_size
                else:
                    if (not isinstance(ranks, list) or not ranks or any(
                            isinstance(r, bool) or not isinstance(r, int)
                            or r < 0
                            for r in ranks) or len(set(ranks)) != len(ranks)):
                        raise ValueError(
                            f"remote_cache_config.donor.ranks for role {role!r} "
                            "must be a nonempty list of unique non-negative "
                            f"integers, got {ranks!r}")
                    num_donors += num_servers * sum(
                        1 for r in ranks if r < world_size)
        claim_size = sum(role_layout[role][0] * role_layout[role][1] *
                         remote[role]['level']['size'] for role in roles
                         if remote[role].get('level'))
        for role in roles:
            level = remote[role].get('level')
            if level and 'expected' not in level:
                if num_donors:
                    level['expected'] = {
                        'num_donors': num_donors,
                        'claim_size': claim_size
                    }
                elif shared == directory:
                    raise ValueError(
                        f"remote_cache_config.level for role {role!r} uses "
                        f"job-local directory {shared!r} with 0 donating ranks "
                        "(check donor and donor.ranks); set an external "
                        "directory or level.expected if donors run outside "
                        "this job")


def calculate_nodes(world_size, num_servers, gpus_per_node):
    """Required node count under per-worker whole-node ownership.

    Mirrors assign_server_round_robin: each worker consumes
    ceil(world_size / gpus_per_node) whole nodes, with no node sharing
    across workers. Pooling all GPUs and rounding once under-counts
    nodes whenever world_size is not a multiple of gpus_per_node
    (e.g. world_size=1, num_servers=2, gpus_per_node=4: pooled gives 1,
    but the allocator needs 2). compact_packing computes nodes
    separately because it does share nodes across workers.
    """
    return num_servers * math.ceil(world_size / gpus_per_node)


def allocate_gpus(
    total_nodes: int,
    gpus_per_node: int,
    num_gen_servers: int,
    num_ctx_servers: int,
    gen_world_size: int,
    ctx_world_size: int,
    base_port: int = 8000,
    compact_packing: bool = False,
) -> List[Dict[str, Any]]:
    allocations = {}
    hostnames = [f"<node{i}_placeholder>" for i in range(total_nodes)]

    global_gpu_cursor = 0

    def assign_server_compact(server_allocation: Dict[str, Any],
                              world_size: int, gpus_per_node: int):
        # Compact packing: advance cursor by one GPU per task. Workers may
        # share a physical node when their GPU counts don't align with node
        # boundaries (e.g. two TP=6 ctx workers fit in 3 four-GPU nodes via
        # 4+2 / 2+4). Each task's (host, local_gpu_id) is recorded in
        # insertion order, so the per-worker hostfile/gpu_map drives srun
        # --distribution=arbitrary and start_worker.sh's CUDA_VISIBLE_DEVICES.
        nonlocal global_gpu_cursor
        for _ in range(world_size):
            host_idx = global_gpu_cursor // gpus_per_node
            gpu_idx = global_gpu_cursor % gpus_per_node
            hostname = hostnames[host_idx]
            if hostname not in server_allocation["nodes"]:
                server_allocation["nodes"][hostname] = []
            server_allocation["nodes"][hostname].append(gpu_idx)
            global_gpu_cursor += 1

    def assign_server_round_robin(server_allocation: Dict[str, Any],
                                  world_size: int, gpus_per_node: int):
        # Default packing: each worker owns ceil(world_size/gpus_per_node)
        # whole nodes, round-robin across nodes so each node gets
        # ceil(world_size/num_nodes) GPUs. Matches SLURM block distribution,
        # so SLURM_LOCALID directly maps to the physical GPU id in
        # start_worker.sh.
        nonlocal global_gpu_cursor
        num_nodes_for_server = math.ceil(world_size / gpus_per_node)
        start_node = global_gpu_cursor // gpus_per_node
        for task_idx in range(world_size):
            node_within = task_idx % num_nodes_for_server
            gpu_within = task_idx // num_nodes_for_server
            hostname = hostnames[start_node + node_within]
            if hostname not in server_allocation["nodes"]:
                server_allocation["nodes"][hostname] = []
            server_allocation["nodes"][hostname].append(gpu_within)
        global_gpu_cursor += num_nodes_for_server * gpus_per_node

    assign_server = (assign_server_compact
                     if compact_packing else assign_server_round_robin)

    port = base_port

    def assign_servers(
        server_allocations: Dict[str, Any],
        server_type: str,
        num_servers: int,
        world_size: int,
        gpus_per_node: int,
    ):
        nonlocal port
        if server_type not in server_allocations:
            server_allocations[server_type] = {}
        for i in range(num_servers):
            server_allocation = {
                "port": port,
                "nodes": {},
            }
            assign_server(server_allocation, world_size, gpus_per_node)
            server_allocations[server_type][i] = server_allocation
            port += 1

    # Keep the allocation order aligned with disagg_utils, which builds
    # server_configs as ctx_cfgs + gen_cfgs and assigns rank offsets in that
    # same order during split_world_comm().
    assign_servers(allocations, "CTX", num_ctx_servers, ctx_world_size,
                   gpus_per_node)
    assign_servers(allocations, "GEN", num_gen_servers, gen_world_size,
                   gpus_per_node)

    return allocations


# Router options of pooled generation dispatch; a context router rejects them.
# A custom router plugin owns its queue_order, so its context router keeps it.
GEN_ONLY_ROUTER_KEYS = ("max_requests_per_server", "max_queue_wait_s",
                        "queue_order")
# A copy of tensorrt_llm.llmapi.disagg_utils.BUILTIN_ROUTER_TYPES.
BUILTIN_ROUTER_TYPES = ("round_robin", "load_balancing", "kv_cache_aware",
                        "conversation")


def convert_allocations_to_server_config(
        allocations: dict,
        server_port: int = 8333,
        router_config: dict | None = None,
        ctx_cache_transceiver_config: dict | None = None) -> dict:
    """Build the disaggregated server config.

    ``router_config`` applies to both roles, without its generation-only keys for the context
    servers. The context workers' ``kv_transfer_timeout_ms`` (from
    ``ctx_cache_transceiver_config``, null included) bounds the pooled generation wait.
    """
    generation_servers = {}
    context_servers = {}
    server_hostname = None

    for server_type in allocations.keys():
        num_servers = len(allocations[server_type])
        urls = []
        for server_id in allocations[server_type].keys():
            instance = allocations[server_type][server_id]
            urls.append(
                f"{list(instance['nodes'].keys())[0]}:{instance['port']}")

        server_config_entry = {'num_instances': num_servers, 'urls': urls}
        if router_config:
            server_config_entry['router'] = router_config.copy()
            if server_type == "CTX":
                router_type = router_config.get("type", "round_robin")
                builtin = (isinstance(router_type, str) and
                           router_type.strip().lower() in BUILTIN_ROUTER_TYPES)
                for key in GEN_ONLY_ROUTER_KEYS:
                    if builtin or key != "queue_order":
                        server_config_entry['router'].pop(key, None)
        if (server_type == "CTX" and ctx_cache_transceiver_config
                and 'kv_transfer_timeout_ms' in ctx_cache_transceiver_config):
            server_config_entry['cache_transceiver_config'] = {
                'kv_transfer_timeout_ms':
                ctx_cache_transceiver_config['kv_transfer_timeout_ms']
            }

        if server_type == "GEN":
            generation_servers = server_config_entry
            server_hostname = urls[0].split(':')[0]
            if allocations[server_type][server_id]['port'] == server_port:
                server_port += 1  # Avoid port conflict
        elif server_type == "CTX":
            context_servers = server_config_entry

    server_config = {
        'backend': 'pytorch',
        'hostname': server_hostname,
        'port': server_port,
        'context_servers': context_servers,
        'generation_servers': generation_servers
    }
    return server_config


def upsert_env_config(env_config, config_key, key_name, value_str):
    """Upsert env var into env_config key.

    Replaces existing entry for the same key name, or prepends if not present.
    """
    parts = [
        part for part in env_config.get(config_key, '').split()
        if not part.startswith(f"{key_name}=")
    ]
    env_config[config_key] = " ".join([value_str, *parts]).strip()


def convert_envs_to_str(env_vars: Dict[str, str]) -> str:
    return ','.join([f"{key}='{value}'" for key, value in env_vars.items()])


def _aiperf_index_environment(env: dict[str, str]) -> dict[str, str]:
    """Move package index settings out of the client command and into the job environment."""
    indexes = {}
    keys = {
        "UV_INDEX", "UV_DEFAULT_INDEX", "UV_EXTRA_INDEX_URL", "PIP_INDEX_URL",
        "PIP_EXTRA_INDEX_URL"
    }
    for key in list(env):
        if key in keys or key.startswith("UV_INDEX_"):
            if not key.isascii() or not key.isidentifier():
                raise ValueError("Invalid package index variable name")
            indexes[key] = str(env.pop(key))
    # An image's UV_DEFAULT_INDEX takes precedence over uv's older alias.
    if "UV_INDEX_URL" in indexes:
        indexes.setdefault("UV_DEFAULT_INDEX", indexes.pop("UV_INDEX_URL"))
    return indexes


def replace_env_in_file(log_dir, file_path, env_var):
    with open(file_path, 'r', encoding='utf-8') as f:
        config_content = f.read()

    file_content = config_content
    for env_name, env_value in env_var.items():
        file_content = file_content.replace(env_name, env_value)

    tmp_dir = os.path.join(log_dir, "lm_eval_configs")
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_file = os.path.join(tmp_dir, os.path.basename(file_path))

    # Write modified config to temp file
    with open(tmp_file, 'w', encoding='utf-8') as f:
        f.write(file_content)

    # Check if has custom utils.py in the same directory
    # Needed for GPQA task
    custom_utils_path = os.path.join(os.path.dirname(file_path), 'utils.py')
    if os.path.exists(custom_utils_path):
        # copy utils.py to temp directory
        shutil.copy(custom_utils_path, tmp_dir)

    # Return temp directory
    return tmp_dir


def _parse_positive_concurrency(value):
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(
            "benchmark.concurrency_list must be a positive integer, "
            f"got {value!r}")

    try:
        concurrency = int(value)
    except ValueError as error:
        raise ValueError(
            "benchmark.concurrency_list must be a positive integer, "
            f"got {value!r}") from error

    if concurrency <= 0:
        raise ValueError(
            "benchmark.concurrency_list must be a positive integer, "
            f"got {value!r}")
    return concurrency


def build_worker_environment(worker_config, env_config, role, benchmark_mode,
                             nsys_on, profile_range, concurrency):
    """Build complete environment dictionary for worker processes.

    Args:
        worker_config: Worker configuration dict
        env_config: Environment configuration dict
        role: Server role ("CTX" or "GEN")
        benchmark_mode: Benchmark mode string
        nsys_on: Whether nsys profiling is enabled
        profile_range: Profile range string (e.g., "10-30")
        concurrency: Concurrency level

    Returns:
        Dictionary of environment variables

    Note:
        CUDA_VISIBLE_DEVICES is passed as an argument to start_worker.sh,
        not via srun --export (which cannot reliably pass comma-separated
        values inside shared containers).
    """
    env = {}

    # 1. Add mode-based env vars to env_config
    if benchmark_mode == "gen_only_no_context":
        upsert_env_config(env_config, 'worker_env_var',
                          'TRTLLM_DISAGG_BENCHMARK_GEN_ONLY',
                          'TRTLLM_DISAGG_BENCHMARK_GEN_ONLY=1')
    if benchmark_mode == "gen_only" and role == "GEN":
        # GEN worker only: skipping transfer-state polling helps the generation
        # worker, but the same flag on the CTX worker has been seen to hang
        # gen_only runs with KV blocks never released.
        upsert_env_config(env_config, 'gen_worker_env_var',
                          'TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP',
                          'TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP=1')
        concurrency = _parse_positive_concurrency(concurrency)
        upsert_env_config(env_config, 'gen_worker_env_var',
                          'TLLM_BENCHMARK_REQ_QUEUES_SIZE',
                          f'TLLM_BENCHMARK_REQ_QUEUES_SIZE={concurrency}')

    # 2. Add profiling env vars to env_config (conditional)
    if nsys_on:
        upsert_env_config(env_config, 'worker_env_var',
                          'TLLM_PROFILE_RECORD_GC', 'TLLM_PROFILE_RECORD_GC=1')
        upsert_env_config(env_config, 'worker_env_var', 'TLLM_NVTX_DEBUG',
                          'TLLM_NVTX_DEBUG=1')
        upsert_env_config(env_config, 'worker_env_var',
                          'NSYS_MPI_STORE_TEAMS_PER_RANK',
                          'NSYS_MPI_STORE_TEAMS_PER_RANK=1')
        if role == "CTX":
            upsert_env_config(env_config, 'ctx_worker_env_var',
                              'TLLM_PROFILE_START_STOP',
                              f'TLLM_PROFILE_START_STOP={profile_range}')
        elif role == "GEN":
            upsert_env_config(env_config, 'gen_worker_env_var',
                              'TLLM_PROFILE_START_STOP',
                              f'TLLM_PROFILE_START_STOP={profile_range}')

    # 3. Parse user-defined worker env vars from config
    #    (now includes mode-based and profiling vars from steps 1-2)
    worker_env_var = env_config.get('worker_env_var', '')
    for var_string in worker_env_var.split():
        if '=' in var_string:
            key, val = var_string.split('=', 1)
            env[key] = val

    # 4. Add role-specific env vars (CTX or GEN)
    #    (now includes role-specific mode/profiling vars from steps 1-2)
    role_env_vars = {
        "CTX": env_config.get('ctx_worker_env_var', ''),
        "GEN": env_config.get('gen_worker_env_var', '')
    }
    role_specific_env_var = role_env_vars.get(role, '')
    for var_string in role_specific_env_var.split():
        if '=' in var_string:
            key, val = var_string.split('=', 1)
            env[key] = val

    return env


def build_server_environment(env_config, benchmark_mode):
    """Build complete environment dictionary for server process.

    Args:
        env_config: Environment configuration dict
        benchmark_mode: Benchmark mode string

    Returns:
        Dictionary of environment variables
    """
    env = {}

    # Add mode-based env vars to env_config
    if benchmark_mode == "gen_only_no_context":
        upsert_env_config(env_config, 'server_env_var',
                          'TRTLLM_DISAGG_BENCHMARK_GEN_ONLY',
                          'TRTLLM_DISAGG_BENCHMARK_GEN_ONLY=1')

    # Parse user-defined server env vars (now includes mode-based vars)
    server_env_var = env_config.get('server_env_var', '')
    for var_string in server_env_var.split():
        if '=' in var_string:
            key, val = var_string.split('=', 1)
            env[key] = val

    return env


def format_export_string(env_dict):
    """Convert environment dictionary to srun --export format.

    Args:
        env_dict: Dictionary of environment variables

    Returns:
        String formatted for srun --export flag (e.g., "KEY1=val1,KEY2=val2")
        Returns "NONE" if no variables specified.

    Note:
        Values containing commas are quoted to avoid conflicts with srun's delimiter.
    """
    if not env_dict:
        return "NONE"

    export_list = []
    for k, v in env_dict.items():
        # srun cannot handle values that contain commas
        if ',' in v:
            export_list.append(f"'{k}={v}'")
        else:
            export_list.append(f"{k}={v}")
    return ",".join(export_list)


def save_env_file(env_file, server_env_var, worker_env_var, ctx_worker_env_var,
                  gen_worker_env_var):

    def get_env_var_str(env_var_str):
        env_data = {}
        for env_var in env_var_str.split():
            if '=' in env_var:
                key, value = env_var.split('=', 1)
                env_data[key] = value
        return env_data

    env_data = {}
    env_data['server_env_var'] = get_env_var_str(server_env_var)
    env_data['worker_env_var'] = get_env_var_str(worker_env_var)
    env_data['ctx_worker_env_var'] = get_env_var_str(ctx_worker_env_var)
    env_data['gen_worker_env_var'] = get_env_var_str(gen_worker_env_var)
    with open(env_file, 'w') as f:
        json.dump(env_data, f, indent=2)
    print(f"Environment variables saved to {env_file}")


def submit_job(config, log_dir, dry_run):
    # Extract configurations
    slurm_config = config['slurm']
    slurm_config.setdefault('extra_args', '')
    slurm_config.setdefault('set_segment', True)

    hw_config = config['hardware']
    env_config = config['environment']
    worker_config = config['worker_config']
    benchmark_config = config['benchmark']

    if 'work_dir' in env_config and os.path.isdir(env_config['work_dir']):
        script_dir = env_config['work_dir']
    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))

    # Set default accuracy configuration for backward compatibility
    if 'accuracy' not in config:
        config['accuracy'] = {
            'enable_accuracy_test':
            False,
            'model':
            'local-completions',
            'tasks':
            'gsm8k',
            'model_args_extra':
            'num_concurrent=512,max_retries=3,tokenized_requests=false,timeout=1200,max_gen_toks=256,max_length=4096'
        }

    # Set default environment configuration for backward compatibility
    env_config.setdefault('trtllm_repo', '')
    env_config.setdefault('build_wheel', False)
    env_config.setdefault('cuda_architectures', '')
    env_config.setdefault('trtllm_wheel_path', '')
    env_config.setdefault('worker_env_var', '')
    env_config.setdefault('server_env_var', '')

    profiling_config = config.get('profiling', {})
    profiling_config.setdefault('nsys_on', False)
    profiling_config.setdefault('ctx_profile_range', '10-30')
    profiling_config.setdefault('gen_profile_range', '200-250')

    # Get number of servers from config
    ctx_num = hw_config['num_ctx_servers']
    gen_num = hw_config['num_gen_servers']
    gpus_per_node = hw_config['gpus_per_node']
    # Only recommended on full-mesh NVLink fabrics like GB200/GB300 NVL72
    # where two workers sharing a physical node pay no extra cost. On
    # PCIe or partitioned-NVLink hosts the shared node becomes a bottleneck.
    compact_packing = bool(hw_config.get('compact_packing', False))

    # Calculate nodes based on world sizes
    ctx_tp_size = worker_config['ctx'].get('tensor_parallel_size', 1)
    ctx_cp_size = worker_config['ctx'].get('context_parallel_size', 1)
    ctx_pp_size = worker_config['ctx'].get('pipeline_parallel_size', 1)
    ctx_world_size = ctx_tp_size * ctx_cp_size * ctx_pp_size

    gen_tp_size = worker_config['gen'].get('tensor_parallel_size', 1)
    gen_cp_size = worker_config['gen'].get('context_parallel_size', 1)
    gen_pp_size = worker_config['gen'].get('pipeline_parallel_size', 1)
    gen_world_size = gen_tp_size * gen_cp_size * gen_pp_size

    ctx_dp_size = ctx_tp_size if worker_config['ctx'].get(
        'enable_attention_dp', False) else 1
    gen_dp_size = gen_tp_size if worker_config['gen'].get(
        'enable_attention_dp', False) else 1
    ucx_warmup_requests = 2 * ctx_num * ctx_dp_size * gen_num * gen_dp_size \
        if benchmark_config['mode'] == "e2e" else 0

    if compact_packing:
        # Compact packing: pack all workers into the minimum number of nodes,
        # letting workers share a node when their GPU counts straddle a node
        # boundary. Matches the per-GPU cursor in allocate_gpus.
        total_gpus = ctx_world_size * ctx_num + gen_world_size * gen_num
        total_nodes = math.ceil(total_gpus / gpus_per_node)
    else:
        # Default: each worker owns whole nodes, no node sharing.
        ctx_nodes = calculate_nodes(ctx_world_size, ctx_num, gpus_per_node)
        gen_nodes = calculate_nodes(gen_world_size, gen_num, gpus_per_node)
        total_nodes = ctx_nodes + gen_nodes
    total_tasks = total_nodes * gpus_per_node

    # Generate log directory path based on configuration
    isl = benchmark_config['input_length']
    osl = benchmark_config['output_length']
    gen_batch_size = worker_config['gen']['max_batch_size']
    gen_enable_attention_dp = worker_config['gen']['enable_attention_dp']

    # Get eplb num_slots for gen worker
    load_balancer_config = worker_config['gen'].get('moe_config', {}).get(
        'load_balancer', {})
    if isinstance(load_balancer_config, str):
        with open(load_balancer_config, 'r') as f:
            load_balancer_config = yaml.safe_load(f)
    eplb_num_slots = load_balancer_config.get('num_slots', 0)

    # Get mtp_size from gen config's speculative_config. Leave it unset when
    # max_draft_len is omitted so auto-MTP runs are not mislabeled as mtp0.
    mtp_size = worker_config['gen'].get('speculative_config',
                                        {}).get('max_draft_len')

    # Get gen moe_expert_parallel_size; only tag when it differs from TP
    gen_ep_size = worker_config['gen'].get('moe_expert_parallel_size',
                                           gen_tp_size)
    ep_tag = f"_ep{gen_ep_size}" if gen_ep_size != gen_tp_size else ""

    # Create base log directory path
    # CLI --log-dir takes precedence; fall back to yaml log_dir only when not set
    if log_dir is None and 'log_dir' in env_config and env_config['log_dir']:
        log_dir = env_config['log_dir']
    if log_dir is None:
        log_base = os.path.join(script_dir, "logs")

        date_prefix = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_base = os.path.join(log_base, f"{date_prefix}/{isl}-{osl}")

        mtp_suffix = "" if mtp_size is None else f"_mtp{mtp_size}"

        # Determine directory suffix based on attention_dp
        if gen_enable_attention_dp:
            dir_suffix = f"disagg_ctx{ctx_num}_gen{gen_num}_dep{gen_tp_size}{ep_tag}_batch{gen_batch_size}_eplb{eplb_num_slots}{mtp_suffix}"
        else:
            dir_suffix = f"disagg_ctx{ctx_num}_gen{gen_num}_tep{gen_tp_size}{ep_tag}_batch{gen_batch_size}_eplb{eplb_num_slots}{mtp_suffix}"

        # Create full log directory path
        log_dir = os.path.join(log_base, dir_suffix)

    # if trtllm_config.yaml exists, don't remove the directory, remove other files in the directory except trtllm_config.yaml
    # also don't remove concurrency_* folders
    if os.path.exists(log_dir):
        if not os.path.exists(os.path.join(log_dir, 'trtllm_config.yaml')):
            print(f"[WARNING] Removing existing log directory: {log_dir}")
            shutil.rmtree(log_dir)
        else:
            print(
                f"[WARNING] trtllm_config.yaml exists, not removing the directory: {log_dir}"
            )
            for file in os.listdir(log_dir):
                if file != 'trtllm_config.yaml' and not file.startswith(
                        'concurrency_'):
                    if os.path.isdir(os.path.join(log_dir, file)):
                        shutil.rmtree(os.path.join(log_dir, file))
                    else:
                        os.remove(os.path.join(log_dir, file))
    os.makedirs(log_dir, exist_ok=True)
    print(f"Log will be saved to: {log_dir}")

    # Setup config file paths and save worker configs
    ctx_config_path = os.path.join(log_dir, 'ctx_config.yaml')
    gen_config_path = os.path.join(log_dir, 'gen_config.yaml')
    mooncake_pool_file = os.path.join(log_dir, MOONCAKE_POOL_FILE_NAME)
    ctx_uses_mooncake = resolve_mooncake_pool(worker_config['ctx'],
                                              mooncake_pool_file)
    gen_uses_mooncake = resolve_mooncake_pool(worker_config['gen'],
                                              mooncake_pool_file)
    resolve_remote_cache(worker_config, {
        'ctx': (ctx_num, ctx_world_size),
        'gen': (gen_num, gen_world_size)
    }, os.path.join(log_dir, REMOTE_CACHE_DIR_NAME))
    save_worker_config(worker_config['ctx'], ctx_config_path)
    save_worker_config(worker_config['gen'], gen_config_path)

    # Prepare allocation template
    allocations = allocate_gpus(
        total_nodes=total_nodes,
        gpus_per_node=gpus_per_node,
        num_gen_servers=gen_num,
        num_ctx_servers=ctx_num,
        gen_world_size=gen_world_size,
        ctx_world_size=ctx_world_size,
        compact_packing=compact_packing,
    )
    with open(os.path.join(log_dir, "allocations.json"), "w") as f:
        json.dump(allocations, f, indent=2)

    # Generate disagg server config
    router_config = config.get('router_config', None)
    server_config = convert_allocations_to_server_config(
        allocations,
        router_config=router_config,
        ctx_cache_transceiver_config=worker_config['ctx'].get(
            'cache_transceiver_config'))
    # Merge server_config_extra into disagg server config
    if 'server_config_extra' in config:
        server_config.update(config['server_config_extra'])
    with open(os.path.join(log_dir, "server_config_base.yaml"), "w") as f:
        yaml.dump(server_config, f)
    disagg_server_hostname = server_config['hostname']
    disagg_server_port = server_config['port']

    container_name = "disaggr-test"
    start_server_cmds = []
    container_mount_str = env_config['container_mount']
    container_mount_str += f",{script_dir}:{script_dir}"

    # Pre-define server-type-specific configurations
    server_configs = {
        "GEN": {
            "world_size": gen_world_size,
            "profile_range": profiling_config['gen_profile_range'],
            "config_path": gen_config_path,
            "worker_key": "gen"
        },
        "CTX": {
            "world_size": ctx_world_size,
            "profile_range": profiling_config['ctx_profile_range'],
            "config_path": ctx_config_path,
            "worker_key": "ctx"
        }
    }

    for server_type in allocations.keys():
        server_cfg = server_configs[server_type]

        for server_id in allocations[server_type].keys():
            allocation = allocations[server_type][server_id]

            if compact_packing:
                # Emit per-worker hostfile (one host per task in rank order)
                # and gpu_map (rank -> local gpu id). Nodes carry placeholder
                # names at this point; disaggr_torch.slurm rewrites them at
                # runtime. SLURM_HOSTFILE + --distribution=arbitrary lets us
                # express non-uniform layouts (e.g. 4+2 / 2+4) so two workers
                # can share one physical node.
                hostfile_base = os.path.join(
                    log_dir, f"hostfile_{server_type}_{server_id}_base.txt")
                gpu_map_base = os.path.join(
                    log_dir, f"gpu_map_{server_type}_{server_id}_base.txt")
                hostfile_runtime = os.path.join(
                    log_dir, f"hostfile_{server_type}_{server_id}.txt")
                with open(hostfile_base, 'w') as hf, \
                        open(gpu_map_base, 'w') as gm:
                    rank = 0
                    for host, gpus in allocation["nodes"].items():
                        for gpu in gpus:
                            hf.write(f"{host}\n")
                            gm.write(f"{rank} {host} {gpu}\n")
                            rank += 1
                # Compact packing derives CUDA_VISIBLE_DEVICES from gpu_map.
                cuda_devices = "none"
            else:
                # Default packing: each node is dedicated to one worker, so
                # every rank on that node is given the node's full GPU list and
                # binds to its own device via mapping.local_rank
                # (= rank % gpus_per_node). Exposing the whole node is required
                # for intra-node TP custom all-reduce (attention_dp=false /
                # TEP), whose cudaDeviceCanAccessPeer() topology check must see
                # the peer GPUs; pinning one GPU per rank only works for DEP.
                node_list = list(allocation["nodes"].keys())
                num_nodes = len(node_list)
                # Whole-node ownership means every node carries the same GPU
                # layout, so the first node's list applies to all ranks.
                gpu_ids = sorted(list(allocation["nodes"].values())[0])
                cuda_devices = ','.join(map(str, gpu_ids))

            config_path = save_mooncake_worker_config(
                worker_config[server_cfg['worker_key']], log_dir, server_type,
                server_id)
            if config_path is None:
                config_path = server_cfg['config_path']

            concurrency_list = benchmark_config['concurrency_list']
            concurrency = (concurrency_list.split(',')[0] if isinstance(
                concurrency_list, str) else concurrency_list)
            worker_env = build_worker_environment(
                worker_config=worker_config,
                env_config=env_config,
                role=server_type,
                benchmark_mode=benchmark_config['mode'],
                nsys_on=profiling_config['nsys_on'],
                profile_range=server_cfg['profile_range'],
                concurrency=concurrency,
            )
            export_str = format_export_string(worker_env)

            if compact_packing:
                srun_prefix = [
                    f"SLURM_HOSTFILE={hostfile_runtime}",
                    "srun -l",
                    f"--ntasks {server_cfg['world_size']}",
                    "--distribution=arbitrary",
                ]
            else:
                srun_prefix = [
                    "srun -l",
                    f"--nodelist {','.join(node_list)}",
                    f"-N {num_nodes}",
                    f"--ntasks {server_cfg['world_size']}",
                ]

            cmd = srun_prefix + [
                f"--export=\"{export_str}\"",
                f"--container-image {env_config['container_image']}",
                f"--container-name {container_name}",
                f"--container-mounts {container_mount_str}",
                "--no-container-mount-home --mpi=pmix --overlap",
                f"bash {os.path.join(script_dir, 'start_worker.sh')}",
                server_type,
                str(server_id),
                env_config['model_path'],
                str(allocation["port"]),
                str(slurm_config['numa_bind']).lower(),
                log_dir,
                str(profiling_config['nsys_on']).lower(),
                config_path,
                cuda_devices,
                f"&> {log_dir}/3_output_{server_type}_{server_id}.log &",
            ]
            start_server_cmds.append(" ".join(cmd))

    # Generate start server commands (use script_dir for start_server.sh)
    server_env = build_server_environment(env_config, benchmark_config['mode'])
    export_str = format_export_string(server_env)

    cmd = [
        "srun -l",
        f"--nodelist {disagg_server_hostname}",
        f"--container-name={container_name}",
        f"--export=\"{export_str}\"",
        f"--container-image={env_config['container_image']}",
        f"--container-mounts={container_mount_str}",
        f"--no-container-mount-home --mpi=pmix --overlap -N 1 -n 1",
        f"bash {os.path.join(script_dir, 'start_server.sh')} {os.path.join(log_dir, 'server_config.yaml')}",
        f"&> {log_dir}/4_output_server.log &",
    ]
    start_server_cmds.append(" ".join(cmd))

    # Read env_config after worker/server env build so env_vars.json includes runtime-added vars
    save_env_file(
        os.path.join(log_dir, "env_vars.json"),
        env_config.get('server_env_var', ''),
        env_config.get('worker_env_var', ''),
        env_config.get('ctx_worker_env_var', ''),
        env_config.get('gen_worker_env_var', ''),
    )

    # Generate wait server command (use script_dir for wait_server.sh)
    server_health_timeout = get_server_health_timeout(env_config)
    wait_server_script = os.path.join(script_dir, 'wait_server.sh')
    wait_server_command = (
        f"bash {wait_server_script} {disagg_server_hostname} "
        f"{disagg_server_port} {server_health_timeout}")
    cmd = [
        "srun -l",
        f"--container-name={container_name}",
        f"--container-mounts={container_mount_str}",
        f"--mpi=pmix --overlap -N 1 -n 1",
        wait_server_command,
        f"&> {log_dir}/5_wait_server.log",
    ]
    start_server_cmds.append(" ".join(cmd))

    with open(os.path.join(log_dir, "start_server_cmds_base.sh"), "w") as f:
        f.write("\n".join(start_server_cmds) + "\n")

    # Generate client commands (use script_dir for benchmark scripts)
    client_cmds = []
    client_slurm_prefix = [
        f"srun -l --container-name={container_name}",
        f"--container-mounts={container_mount_str}",
        "--no-container-mount-home --mpi=pmix --overlap -N 1 -n 1",
    ]
    # Append benchmark commands
    job_env = os.environ.copy()
    if benchmark_config.get('enable_benchmark', True):
        env_var = dict(config['benchmark'].get('env_var', {}))
        use_aiperf = benchmark_config.get('use_aiperf', False)
        indexes = _aiperf_index_environment(env_var) if use_aiperf else {}
        exports = ','.join(
            filter(None, [convert_envs_to_str(env_var), *indexes]))
        benchmark_prefix = client_slurm_prefix + [f'--export "{exports}"']
        if indexes:
            # Only the client srun sees these values under the names that pip and uv read.
            for key, value in indexes.items():
                job_env[f"AIPERF_{key}"] = value
                benchmark_prefix.insert(0, f'{key}="$AIPERF_{key}"')
            benchmark_prefix.append(f"--container-env={','.join(indexes)}")
        if use_aiperf:
            benchmark_cmd = [
                f"bash {os.path.join(script_dir, 'run_benchmark_aiperf.sh')}",
                f"'{env_config['model_path']}' '{benchmark_config['dataset_file']}' {benchmark_config['multi_round']} {gen_num} '{benchmark_config['concurrency_list']}' {benchmark_config['streaming']} '{log_dir}' {disagg_server_hostname} {disagg_server_port} {ucx_warmup_requests}",
                f"&> {log_dir}/6_bench.log"
            ]
            client_cmds.append(" ".join(benchmark_prefix + benchmark_cmd))
        elif benchmark_config['use_nv_sa_benchmark']:
            if benchmark_config['mode'] == "gen_only":
                print(
                    f"[ERROR] SA benchmark client script is not supported for gen_only mode"
                )
                sys.exit(1)
            benchmark_cmd = [
                f"bash {os.path.join(script_dir, 'run_benchmark_nv_sa.sh')}",
                f"'{env_config['model_path']}' {isl} {osl} {benchmark_config['benchmark_ratio']} {benchmark_config['multi_round']} {gen_num} '{benchmark_config['concurrency_list']}' {benchmark_config['streaming']} '{log_dir}' {disagg_server_hostname} {disagg_server_port} {ucx_warmup_requests}",
                f"&> {log_dir}/6_bench.log"
            ]
            client_cmds.append(" ".join(benchmark_prefix + benchmark_cmd))
        else:
            benchmark_cmd = [
                f"bash {os.path.join(script_dir, 'run_benchmark.sh')}",
                f"'{env_config['model_path']}' '{benchmark_config['dataset_file']}' {benchmark_config['multi_round']} {gen_num} '{benchmark_config['concurrency_list']}' {benchmark_config['streaming']} '{log_dir}' {disagg_server_hostname} {disagg_server_port} {ucx_warmup_requests}",
                f"&> {log_dir}/6_bench.log"
            ]
            client_cmds.append(" ".join(benchmark_prefix + benchmark_cmd))

    # Append accuracy test commands
    if config['accuracy']['enable_accuracy_test']:
        env_var = config['accuracy'].get('env_var', {})
        accuracy_prefix = client_slurm_prefix + [
            f"--export \"{convert_envs_to_str(env_var)}\""
        ]
        for task in config['accuracy']['tasks']:
            extra_kwargs = config['accuracy']['tasks'][task].get(
                'extra_kwargs', {})
            extra_kwargs_str = ""
            for key, value in extra_kwargs.items():
                if isinstance(value, bool):
                    if value:
                        extra_kwargs_str += f" --{key}"
                elif key == "custom_config":
                    extra_kwargs_str += f" --include_path={replace_env_in_file(log_dir, value, env_var)}"
                else:
                    extra_kwargs_str += f" --{key}='{value}'"
            end_point_map = {
                'local-completions': 'v1/completions',
                'local-chat-completions': 'v1/chat/completions',
            }
            model = config['accuracy']['tasks'][task]['model']
            accuracy_cmd = [
                'lm_eval', '--model', model, '--tasks', task, '--model_args',
                f"model={env_config['model_path']},base_url=http://{disagg_server_hostname}:{disagg_server_port}/{end_point_map[model]},{config['accuracy']['tasks'][task]['model_args_extra']}",
                '--log_samples', '--output_path',
                f'{log_dir}/accuracy_eval_{task}', extra_kwargs_str,
                f"&> {log_dir}/7_accuracy_eval_{task}.log"
            ]
            client_cmds.append(" ".join(accuracy_prefix + accuracy_cmd))

    # record ${SLURM_JOB_NODELIST} to ${log_dir}/8_done_job_id.txt
    done_cmd = [
        "echo", "${SLURM_JOB_NODELIST}", ">",
        f"{log_dir}/8_done_${{SLURM_JOB_ID}}.txt"
    ]
    client_cmds.append(" ".join(done_cmd))

    with open(os.path.join(log_dir, "client_cmds_base.sh"), "w") as f:
        f.write("\n".join(client_cmds) + "\n")

    # Resolve slurm script_file path
    # If it's a relative path, make it relative to script_dir
    slurm_script_file = slurm_config['script_file']
    if not os.path.isabs(slurm_script_file):
        slurm_script_file = os.path.join(script_dir, slurm_script_file)

    # Verify the script file exists
    if not os.path.exists(slurm_script_file):
        print(f"[ERROR] SLURM script file not found: {slurm_script_file}",
              file=sys.stderr)
        sys.exit(1)

    # Prepare sbatch command
    # yapf: disable
    cmd = [
        'sbatch',
        f'--partition={slurm_config["partition"]}',
        f'--account={slurm_config["account"]}',
        f'--time={slurm_config["job_time"]}',
        f'--job-name={slurm_config["job_name"]}',
        f'--nodes={total_nodes}',
        f'--ntasks={total_tasks}',
        f'--ntasks-per-node={hw_config["gpus_per_node"]}',
        *([] if not slurm_config['set_segment']
          else [f'--segment={total_nodes}']),
        f'--output={log_dir}/slurm-%j.out',
        f'--error={log_dir}/slurm-%j.err',
        *([arg for arg in slurm_config['extra_args'].split() if arg]),
        slurm_script_file,

        # Benchmark Configuration
        '--benchmark-mode', benchmark_config['mode'],

        # Environment and paths
        '--trtllm-repo', env_config['trtllm_repo'],
        '--work-dir', script_dir,
        '--full-logdir', log_dir,
        '--container-name', container_name,
        '--container-mount', container_mount_str,
        '--container-image', env_config['container_image'],
        '--build-wheel', str(env_config['build_wheel']).lower(),
        '--cuda-architectures', env_config['cuda_architectures'],
        '--trtllm-wheel-path', env_config['trtllm_wheel_path'],

        # Empty unless a worker uses the mooncake-store connector, in which
        # case the job starts one mooncake_master to publish this manifest.
        '--mooncake-pool-file',
        mooncake_pool_file if ctx_uses_mooncake or gen_uses_mooncake else '',
    ]
    # yapf: enable

    if dry_run:
        print(
            "[WARNING] Dry run mode, will not submit the job. This should be used for test purpose only."
        )
        print("sbatch command:")
        print(" ".join(cmd))
        return
    else:
        # Submit the job
        try:
            subprocess.run(cmd, check=True, env=job_env)
        except subprocess.CalledProcessError as e:
            print(f"Error submitting job: {e}", file=sys.stderr)
            sys.exit(1)


def main():
    args = parse_args()

    # Determine which mode to use
    if args.config:
        # Single config file mode
        config_files = [args.config]
    else:
        # Directory mode - find all YAML files
        yaml_pattern = os.path.join(args.dir, '*.yaml')
        config_files = sorted(glob.glob(yaml_pattern))

        if not config_files:
            print(f"No YAML files found in directory: {args.dir}",
                  file=sys.stderr)
            sys.exit(1)

        print(f"Found {len(config_files)} YAML file(s) in {args.dir}")

    # Process each config file
    for config_file in config_files:
        print(f"Processing: {config_file}")
        try:
            config = load_config(config_file)
            submit_job(config, args.log_dir, args.dry_run)
            print(f"Successfully submitted job for: {config_file}\n")
        except Exception as e:
            traceback.print_exc()
            print(f"Error processing {config_file}: {e}", file=sys.stderr)
            # Continue processing other files even if one fails
            continue


if __name__ == '__main__':
    main()
