<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Switch between warm disaggregated workers

## Proposed fleet configuration

One supervisor manages the full list of groups in [fleet.yaml](../../../examples/disaggregated/standby/fleet.yaml). Each group owns a physical allocation. Its `primary` names the profile that initially serves, and its `group` list contains the profiles that can replace one another on that allocation. This grouped interface is a design proposal. For the commands supported on the feature branch today, see the [explicit-placement walkthrough](#current-explicit-placement-interface).

```yaml
instances:
  - name: elastic
    node_num: 2
    gpu_per_node: 4
    gpu_num: 8
    primary: prefill
    group:
      - name: prefill
        role: context
        replicas: 1
        config: ./prefill-tep8.yaml
      - name: decode
        role: generation
        replicas: 2
        config: ./decode-tep4.yaml
```

The group reserves two nodes with four GPUs each, for eight GPUs total. Each profile must cover that allocation: its replica count times the GPUs required by its worker configuration must equal the group’s `gpu_num`. The prefill profile runs one eight-rank job across two nodes with four GPUs each. The decode profile runs two independent four-rank jobs, each on one node. Both profiles cover the same eight GPUs. A switch affects every replica of the selected profile. Other groups keep their own allocations and routes.

The supervisor chooses the hosts, GPU IDs, and worker endpoints within the scheduler allocation, retains the assignments, and reports them to the coordinator. A worker config path resolves relative to the fleet file. The two decode replicas use the same ordinary [decode worker config](../../../examples/disaggregated/standby/decode-tep4.yaml). The [prefill worker config](../../../examples/disaggregated/standby/prefill-tep8.yaml) sets the parallelism for its eight ranks. Replace the example etcd endpoint and disk path for your deployment.

## Proposed commands

```bash
trtllm-supervisor "$MODEL" --config fleet.yaml
trtllm-supervisor switch --group elastic --to decode
trtllm-supervisor switch --group elastic --to prefill
```

At startup, the supervisor warms and parks both decode replicas before starting prefill. Switching to decode drains and parks prefill, checks current free HBM on the retained allocation, and wakes both decode replicas. The coordinator publishes both decode routes after both replicas are ready. The reverse switch waits for both decode replicas to park before waking prefill.

This example contains one switching group. For uninterrupted disaggregated inference, list the other groups that supply context and generation in the same fleet file. An always-serving group uses the same structure with one profile.

## Current explicit-placement interface

Use warm switching when two serving configurations need the same GPUs at different times. Each configuration runs in its own worker process or MPI job, with its own role, parallelism, endpoint and serving YAML. A switch parks the current workers, releases their configured GPU allocations, wakes the replacement workers and publishes their routes. The processes stay alive across the switch.

One supervisor launches and monitors every worker in the deployment YAML. This walkthrough switches one GPU from context (prefill) to generation (decode) and back. The public endpoint stays the same. To compare two decode parallelism configurations instead, use two generation templates. A group can also replace one multi-GPU job with several smaller jobs. List every member on each side and give simultaneously active members disjoint GPU UUIDs.

### Set up a fleet and a shared GPU

This example needs one host with three GPUs, persistent etcd on port 2379, and a checkpoint that fits on one GPU. The supervisor starts two fixed workers to keep both roles available and two warm workers that share GPU 2. For the frontend and service discovery setup, see [coordinator and worker fleet](disagg-serving.md#coordinator-and-worker-fleet).

| GPU | Worker | Endpoint | When it serves |
|---|---|---|---|
| 0 | Fixed context | `127.0.0.1:8201` | Both placements |
| 1 | Fixed generation | `127.0.0.1:8202` | Both placements |
| 2 | `prefill` | `127.0.0.1:8101` | Initial placement |
| 2 | `decode` | `127.0.0.1:8102` | After the first switch |

1. Give the frontend and all four workers the same `disagg_cluster.cluster_uri` (here `etcd://127.0.0.1:2379`) and `disagg_cluster.cluster_name`. Configure service discovery with a minimum of one context worker and one generation worker. If using signed etcd records, provision the same `record_auth_key` for all participants.
2. Set `enable_warm_switching: true` in the frontend YAML. Provision the same `TRTLLM_RUNTIME_CONTROL_API_KEY` on the coordinator, supervisor and managed workers. Configure KV cache manager V2 and the Python NIXL transceiver on all communicating workers. All four supervisor-managed workers use shared UCX progress by default. If other workers launched outside the supervisor communicate with them over UCX, set `TRTLLM_NIXL_NUM_THREADS=0` on those peers.
3. Configure the frontend with `hostname: 127.0.0.1`, `port: 8000` and `num_workers: 2`. This starts an implicit coordinator with a TCP listener on port 7999 by default. Use the conversation router for context if existing sessions should retain their placement during soft drain. Set `perf_metrics_output_dir` on the frontend to a writable directory to record the actual worker pair for each request.

For example, save the frontend configuration below as `frontend.yaml`. Copy its `disagg_cluster` block into each worker config. All four workers use the same checkpoint and compatible KV transfer settings.

```yaml
hostname: 127.0.0.1
port: 8000
num_workers: 2
enable_warm_switching: true
backend: pytorch
perf_metrics_output_dir: ./frontend-metrics
disagg_cluster:
  cluster_uri: etcd://127.0.0.1:2379
  cluster_name: warm-switch-demo
  minimal_instances:
    context_servers: 1
    generation_servers: 1
context_servers:
  router:
    type: conversation
generation_servers:
  router:
    type: load_balancing
```

The supervisor reads one deployment YAML for all managed groups. It reports the `groups` and optional `policy` sections to the coordinator over the signed management API. The coordinator stores the declaration in the cluster's etcd namespace and uses it to recover after a restart. Repeating the same declaration is safe. A conflicting declaration in the same namespace is rejected. The worker commands and host allocation settings under `launch` stay on the supervisor. Warm switching defaults to disabled.

### Declare all four workers in one topology

Save the following as `topology.yaml`. The costs are illustrative. Use `nvidia-smi -L` to replace `GPU-CTX`, `GPU-GEN` and `GPU-SHARED` throughout with the physical UUIDs of GPUs 0, 1 and 2. Each fixed worker is the sole primary of its own group. The `shared` group has two members and starts with `prefill` active. Measure each profile's peak additional HBM at cold start and at wake, its residual HBM after parking, and its host memory and disk requirements before using the reports. All memory values are bytes. Calibrate one profile at a time on the target GPUs with the production model and KV limits. For each UUID, record free HBM before cold start, the minimum during initialization and graph capture, free HBM after parking, and the minimum while waking. The first drop gives the cold cost. The drop from parked to the wake minimum gives the wake cost. Allow a reserve for run-to-run variation.

```yaml
groups:
  fixed-ctx:
    primary: [ctx]
    reserve_bytes: 2147483648
    templates:
      ctx:
        address: 127.0.0.1:8201
        role: context
        cold_bytes: {GPU-CTX: 48318382080}
        wake_bytes: {GPU-CTX: 42949672960}
        parked_tags: [model_weights, model, kv_cache]
  fixed-gen:
    primary: [gen]
    reserve_bytes: 2147483648
    templates:
      gen:
        address: 127.0.0.1:8202
        role: generation
        cold_bytes: {GPU-GEN: 53687091200}
        wake_bytes: {GPU-GEN: 51539607552}
        parked_tags: [model_weights, model, kv_cache]
  shared:
    primary: [prefill]
    reserve_bytes: 2147483648
    soft_drain_seconds: 2
    timeout_seconds: 120
    templates:
      prefill:
        address: 127.0.0.1:8101
        role: context
        cold_bytes: {GPU-SHARED: 48318382080}
        wake_bytes: {GPU-SHARED: 42949672960}
        parked_tags: [model_weights, model, kv_cache]
      decode:
        address: 127.0.0.1:8102
        role: generation
        cold_bytes: {GPU-SHARED: 53687091200}
        wake_bytes: {GPU-SHARED: 51539607552}
        parked_tags: [model_weights, model, kv_cache]
launch:
  fixed-ctx:
    ctx:
      nodes: {localhost: {gpu_uuids: [GPU-CTX]}}
      command: [trtllm-serve, /models/checkpoint, --host, 127.0.0.1, --port, '8201',
                --server_role, CONTEXT, --enable_sleep_mode, --config, prefill.yaml]
  fixed-gen:
    gen:
      nodes: {localhost: {gpu_uuids: [GPU-GEN]}}
      command: [trtllm-serve, /models/checkpoint, --host, 127.0.0.1, --port, '8202',
                --server_role, GENERATION, --enable_sleep_mode, --config, decode.yaml]
  shared:
    prefill:
      nodes: &shared_nodes
        localhost:
          gpu_uuids: [GPU-SHARED]
          min_host_free_bytes: 8589934592
          disk_free_bytes: {/mnt/local-nvme/standby: 107374182400}
      command: [trtllm-serve, /models/checkpoint, --host, 127.0.0.1, --port, '8101',
                --server_role, CONTEXT, --enable_sleep_mode, --config, prefill.yaml]
    decode:
      nodes: *shared_nodes
      max_parked_growth_bytes: {GPU-SHARED: 10737418240}
      command: [trtllm-serve, /models/checkpoint, --host, 127.0.0.1, --port, '8102',
                --server_role, GENERATION, --enable_sleep_mode, --config, decode.yaml]
```

Replace `/models/checkpoint` with the checkpoint path visible to the worker. Each `command` is an argument list, so write the resolved model path and quote numeric arguments. Add one template and matching launch entry for each additional profile. For MPI or Slurm, put the literal `'{rank_exec}'` immediately before the rank executable and list each participating host and its UUIDs under `nodes`. See the [multi-rank example](../../../examples/disaggregated/standby/README.md#warm-the-allocation).

The registered worker address must match its template's `address` exactly. On multiple hosts use a routable hostname or IP for each worker. A managed heartbeat with an unknown address cannot add the worker to the ordinary routing pool.

Merge this fragment into the managed workers' respective `prefill.yaml` and `decode.yaml`, alongside their role-specific model settings and etcd registration. Create a writable node-local directory with direct I/O support and enough space for both backups. Use an absolute path visible inside the worker container.

```yaml
cache_transceiver_config:
  backend: NIXL
  transceiver_runtime: PYTHON
kv_cache_config:
  use_kv_cache_manager_v2: true
sleep_config:
  disk_backup_dir: /mnt/local-nvme/standby
  restore_modes:
    model_weights: DISK
    model: DISK
    kv_cache: NONE
```

Here a parked worker keeps its process and backs the selected model allocations on local disk. `kv_cache: NONE` releases the local KV pages and discards their contents. If prefix reuse must survive a prefill switch, arrange and verify a separate KV retention path before parking the worker. Include any additional allocation tags your model needs, such as draft weights. See [sleep and wakeup](sleep-wakeup.md) for tag semantics.

### Start all managed instances

Start the frontend in one terminal. Once its management listener is available on port 7999, run the supervisor command from the deployment directory in a second terminal. Keep the supervisor in the foreground under your process manager.

```bash
trtllm-serve disaggregated -c frontend.yaml
```

```bash
export ADMIN=http://127.0.0.1:7999
export PUBLIC=http://127.0.0.1:8000
python -m tensorrt_llm.commands.standby_launch --coordinator "$ADMIN" --topology topology.yaml
```

The supervisor starts `decode`, waits for its initial park and checks the remaining HBM before it starts `prefill` on the same GPU. The same supervisor starts the fixed CTX and GEN primaries on ports 8201 and 8202 and monitors all four processes. Groups on separate hosts with independent donor pools can initialize concurrently. Each group opens its primary route after startup succeeds.

Run the status and switch commands in another terminal with `ADMIN`, `PUBLIC` and the control key set. Save this helper as `group-status.py` and run `python group-status.py` whenever you need the current revision, instances, routes or error.

```python
import asyncio
import json
import os

import aiohttp
from tensorrt_llm.commands.standby_launch import Control


async def main():
    async with aiohttp.ClientSession() as session:
        control = Control(session, os.environ["ADMIN"], os.environ["TRTLLM_RUNTIME_CONTROL_API_KEY"])
        state = await control.call("/switch/status/shared")
        print(json.dumps(state, indent=2))


asyncio.run(main())
```

Once startup completes, `instances` contains both worker IDs, `active` is `["prefill"]`, and `routes.prefill` is `"open"`.

### Switch to decode and back

The switch command samples target GPU capacity after the source parks. For this single-GPU example, save the following inventory as `allocation.json`, using the same physical UUID as in `topology.yaml`.

```json
{"revision": 0, "nodes": {"localhost": {"gpu_uuids": ["GPU-SHARED"]}}}
```

Generate a plan from the current placement. Keep the saved file so that a retry uses the same operation ID and revision. These commands require `jq`.

```bash
set -o pipefail
switch_to() {
  target=$1
  plan=$2
  operation=$(python -c 'import uuid; print(uuid.uuid4().hex)')
  python group-status.py | jq -e --arg target "$target" --arg op "$operation" \
    '{group:"shared", expected_revision:.revision, operation_id:$op,
      sources:.active, targets:[$target]}' > "$plan" || return 1
  python -m tensorrt_llm.commands.standby_launch --coordinator "$ADMIN" --group shared \
    --switch "$plan" --report allocation.json
}
switch_to decode to-decode.json
```

During the configured soft-drain interval, the conversation router can still select the source for sessions already bound to it. The coordinator then withdraws the source route and drains in-flight work. After every source acknowledges Sleep, the supervisor samples free HBM on the target GPUs. The coordinator wakes the targets and publishes the group after they acknowledge readiness and activation. Fixed workers remain available throughout.

A successful command prints `phase: COMMITTED`, `active: ["decode"]` and `routes: {"decode": "open"}`. Set `MODEL` to the served model name and send a request to the public frontend. To switch back, run `switch_to prefill to-prefill.json` from the same shell, then check that the two instance IDs are unchanged and the prefill route is open again.

```bash
jq -n --arg model "$MODEL" \
  '{model:$model, messages:[{role:"user",content:"What is the capital of France?"}],
    max_tokens:16, stream:true}' |
  curl --fail-with-body -sS -N "$PUBLIC/v1/chat/completions" \
    -H 'Content-Type: application/json' --data-binary @-
```

To verify actual placement, send several requests with new sessions on each side of the switch. In the frontend's metrics directory, pair `disagg_request_id` with `ctx_server` and `gen_server`. Before the switch, look for context traffic on port 8101. After publication, look for generation traffic on port 8102. The fixed workers can also be selected. Compare requests **started after publication** separately from streams already in flight. The following command lists the recorded endpoints for the example configuration.

```bash
jq -r '[.disagg_request_id, .ctx_server, .gen_server] | @tsv' \
  frontend-metrics/perf_metrics-disagg-*.jsonl
```

Use the group's `command_timings` to measure the Wake RPC and `committed_at` to identify route publication. Measure time to the first token separately at the streaming client, and correlate that request with the recorded worker pair.

### Recover an interrupted operation

One supervisor owns the foreground launchers for the whole deployment. Sending it `SIGTERM` stops its children. An unexpected child exit also stops the other launchers and surfaces the failing group and member. For the local `trtllm-serve` example, after every descendant exits and the coordinator acknowledges teardown, rerun the same supervisor command to start a fresh set of workers. An interrupted switch or a remote launcher with outstanding ranks requires reconciliation first.

| What you see | What to do |
|---|---|
| The switch command lost its reply | Read the signed status. Rerun the same `--switch to-decode.json --report allocation.json` command for that operation. Generate a fresh plan for a subsequent switch. |
| The group is in `CHECK_CAPACITY` | Check the target GPU UUIDs, free HBM, per-device wake costs and reserve. After sufficient capacity is available, rerun the saved plan to resample and continue. |
| The managed worker registered but its endpoint is absent | Compare its advertised address and role with the template. Verify its instance ID against group status and check `routes` for the current placement. A parked worker keeps its registration. |
| A worker or MPI step exited | Inspect `last_error`, the recorded operation and the Slurm step. A replacement requires the old instance ID and evidence that all ranks exited. See the [exit confirmation procedure](../../../examples/disaggregated/standby/README.md#warm-the-allocation). |

Manual switching works without a policy observer. For automatic selection between latency and throughput profiles, the [observer example](../../../examples/disaggregated/standby/README.md#run-the-policy-observer) describes the additional policy configuration, measurements and capacity report.
