<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Switch between warm disaggregated workers

Use warm switching when two serving configurations need the same GPUs at different times. Each configuration runs in its own worker process or MPI job, with its own role, parallelism, endpoint and serving YAML. A switch parks the current workers, releases their configured GPU allocations, wakes the replacement workers and publishes their routes. The processes stay alive across the switch.

This walkthrough switches one GPU from context (prefill) to generation (decode) and back. The public endpoint stays the same. To compare two decode parallelism configurations instead, use two generation templates. A group can also replace one multi-GPU job with several smaller jobs. List every member on each side and give simultaneously active members disjoint GPU UUIDs.

## Set up a fleet and a shared GPU

Start with a working [disaggregated serving deployment](disagg-serving.md#coordinator-and-worker-fleet). The example uses one host, persistent etcd on port 2379, a checkpoint that fits on one GPU per worker, and three GPUs. Keep a fixed context worker and a fixed generation worker running on the first two GPUs so requests can complete while the shared GPU changes roles.

| GPU | Worker | Endpoint | When it serves |
|---|---|---|---|
| 0 | Fixed context | `127.0.0.1:8201` | Both placements |
| 1 | Fixed generation | `127.0.0.1:8202` | Both placements |
| 2 | `prefill` | `127.0.0.1:8101` | Initial placement |
| 2 | `decode` | `127.0.0.1:8102` | After the first switch |

1. Give the frontend and all four workers the same `disagg_cluster.cluster_uri` (here `etcd://127.0.0.1:2379`) and `disagg_cluster.cluster_name`. Configure service discovery with a minimum of one context worker and one generation worker. If using signed etcd records, provision the same `record_auth_key` for all participants.
2. Set `TRTLLM_SWITCH_TOPOLOGY` to the absolute path of the topology file below on the coordinator and frontend fleet. Provide the same `TRTLLM_RUNTIME_CONTROL_API_KEY` to the coordinator, both managed workers and their launch supervisors. On all communicating workers, use KV cache manager V2 and the Python NIXL transceiver. For the UCX transport, leave `TRTLLM_NIXL_NUM_THREADS` unset or set it to `0`.
3. Configure the frontend with `hostname: 127.0.0.1`, `port: 8000` and `num_workers: 2`. This starts an implicit coordinator with a TCP listener on port 7999 by default. Use the conversation router for context if existing sessions should retain their placement during soft drain. Set `perf_metrics_output_dir` on the frontend to a writable directory to record the actual worker pair for each request.

For example, save the frontend configuration below as `frontend.yaml`. Copy its `disagg_cluster` block into each worker config. The fixed workers need the same model and compatible KV transfer settings as the managed workers.

```yaml
hostname: 127.0.0.1
port: 8000
num_workers: 2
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

For more than two profiles, add a template and serving YAML for each additional worker. Start overlapping standby members before the primary. Put the complete current and desired sets of member names in the switch plan.

The coordinator owns route publication. One `standby_launch` supervisor per managed worker starts and monitors its foreground process. The topology file describes placement and capacity. Each supervisor receives its worker's serving YAML in the launch command.

## Configure the two managed workers

Save the following as `topology.json`. The costs are illustrative. Replace **every** `GPU-SHARED` in this guide with GPU 2's physical UUID from `nvidia-smi -L`. Measure each profile's peak additional HBM at cold start and at wake, its residual HBM after parking, and its host memory and disk requirements before using the reports. All memory values are bytes. Calibrate one profile at a time on the target GPUs with the production model and KV limits. For each UUID, record free HBM before cold start, the minimum during initialization and graph capture, free HBM after parking, and the minimum while waking. The first drop gives the cold cost. The drop from parked to the wake minimum gives the wake cost. Allow a reserve for run-to-run variation.

```json
{
  "groups": {
    "shared": {
      "primary": ["prefill"],
      "reserve_bytes": 2147483648,
      "soft_drain_seconds": 2,
      "timeout_seconds": 120,
      "templates": {
        "prefill": {
          "address": "127.0.0.1:8101",
          "role": "context",
          "cold_bytes": {"GPU-SHARED": 48318382080},
          "wake_bytes": {"GPU-SHARED": 42949672960},
          "parked_tags": ["model_weights", "model", "kv_cache"]
        },
        "decode": {
          "address": "127.0.0.1:8102",
          "role": "generation",
          "cold_bytes": {"GPU-SHARED": 53687091200},
          "wake_bytes": {"GPU-SHARED": 51539607552},
          "parked_tags": ["model_weights", "model", "kv_cache"]
        }
      }
    }
  }
}
```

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

## Start the standby, then the primary

Use the same deployment directory in each terminal. Set `MODEL` to the checkpoint and provision the shared control key before starting any managed process. Export these settings before starting the frontend. Direct inference requests to port 8000 and signed management requests to port 7999.

```bash
export ADMIN=http://127.0.0.1:7999
export PUBLIC=http://127.0.0.1:8000
export TRTLLM_SWITCH_TOPOLOGY="$PWD/topology.json"
```

Start the two fixed workers and the frontend in separate terminals. Use your working single-GPU role configurations for `fixed-ctx.yaml` and `fixed-gen.yaml`. Each includes the cluster and KV settings described above.

```bash
CUDA_VISIBLE_DEVICES=0 trtllm-serve "$MODEL" --host 127.0.0.1 --port 8201 \
  --server_role CONTEXT --config fixed-ctx.yaml
```

```bash
CUDA_VISIBLE_DEVICES=1 trtllm-serve "$MODEL" --host 127.0.0.1 --port 8202 \
  --server_role GENERATION --config fixed-gen.yaml
```

```bash
trtllm-serve disaggregated -c frontend.yaml
```

Save this first-deployment inventory as `allocation.json`. List the measured budgets for the host and the same UUIDs used by the template. A null entry in `exited` declares that the member has never run. The launcher's `nodes` map also sets GPU visibility for the managed worker.

```json
{
  "revision": 0,
  "nodes": {
    "localhost": {
      "gpu_uuids": ["GPU-SHARED"],
      "min_host_free_bytes": 8589934592,
      "disk_free_bytes": {"/mnt/local-nvme/standby": 107374182400}
    }
  },
  "max_parked_growth_bytes": {"GPU-SHARED": 10737418240},
  "exited": {"prefill": null, "decode": null}
}
```

Launch the alternate profile first. Keep its supervisor running in its own terminal or process manager.

```bash
python -m tensorrt_llm.commands.standby_launch --coordinator "$ADMIN" --group shared \
  --member decode --report allocation.json -- \
  trtllm-serve "$MODEL" --host 127.0.0.1 --port 8102 --server_role GENERATION \
    --enable_sleep_mode --config decode.yaml
```

Read the signed group status from another terminal. Save this helper as `group-status.py` and run `python group-status.py` whenever you need the current revision, instances, routes or error.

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

Wait until `instances.decode` contains an instance ID, `launch` is null and `routes` is empty. Start the primary with the revision just read and an absence declaration for the new primary. The coordinator checks the already parked standby.

```bash
revision=$(python group-status.py | jq -er '.revision')
jq --argjson rev "$revision" '.revision = $rev | .exited = {"prefill": null}' \
  allocation.json > primary-allocation.json
python -m tensorrt_llm.commands.standby_launch --coordinator "$ADMIN" --group shared \
  --member prefill --report primary-allocation.json -- \
  trtllm-serve "$MODEL" --host 127.0.0.1 --port 8101 --server_role CONTEXT \
    --enable_sleep_mode --config prefill.yaml
```

Leave this supervisor running too. Check that `instances` now contains both IDs, `active` is `["prefill"]`, and `routes.prefill` is `"open"`. On multiple nodes, supply the host-to-UUID mapping and put the literal `'{rank_exec}'` immediately before the rank executable in the MPI or Slurm command. See the [multi-rank launcher and allocation example](../../../examples/disaggregated/standby/README.md#warm-the-allocation).

## Switch to decode and back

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

A successful command prints `phase: COMMITTED`, `active: ["decode"]` and `routes: {"decode": "open"}`. Send a request to the public frontend. To switch back, run `switch_to prefill to-prefill.json` from the same shell, then check that the two instance IDs are unchanged and the prefill route is open again.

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

## Recover an interrupted operation

| What you see | What to do |
|---|---|
| The switch command lost its reply | Read the signed status. Rerun the same `--switch to-decode.json --report allocation.json` command for that operation. Generate a fresh plan for a subsequent switch. |
| The group is in `CHECK_CAPACITY` | Check the target GPU UUIDs, free HBM, per-device wake costs and reserve. After sufficient capacity is available, rerun the saved plan to resample and continue. |
| The managed worker registered but its endpoint is absent | Compare its advertised address and role with the template. Verify its instance ID against group status and check `routes` for the current placement. A parked worker keeps its registration. |
| A worker or MPI step exited | Inspect `last_error`, the recorded operation and the Slurm step. A replacement requires the old instance ID and evidence that all ranks exited. See the [exit confirmation procedure](../../../examples/disaggregated/standby/README.md#warm-the-allocation). |

Manual switching works without a policy observer. For automatic selection between latency and throughput profiles, the [observer example](../../../examples/disaggregated/standby/README.md#run-the-policy-observer) describes the additional policy configuration, measurements and capacity report.
