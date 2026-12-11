<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Low-level switching and policy observer example

The proposed [grouped fleet configuration](fleet.yaml) declares each group’s node and GPU allocation, profiles, and replica counts. See the [fleet design](../../../docs/source/features/warm-worker-switching.md) for the single-supervisor launch and switch semantics.

This lower-level example supplies an explicitly calibrated placement to exercise the transaction and policy observer interfaces. It runs two generation jobs on the same allocation. It uses one GPU to show the launch order and file formats. A DEP16 deployment lists all sixteen physical UUIDs under one template. Its alternate profile lists four TEP4 templates, each covering four of those UUIDs. Each template needs its own endpoint, MPI job and calibrated memory budgets. The context base and at least one additional generation worker stay on separate, permanently routed GPUs.

## Configure the fleet

Start with a working PyTorch disaggregated fleet. Configure its persistent etcd cluster and worker registration, and enable its coordinator management listener. The supervisor needs to reach that listener and each worker's management endpoint. Provision the same `TRTLLM_RUNTIME_CONTROL_API_KEY` on the coordinator, supervisor and managed workers. Set `enable_warm_switching: true` in the disaggregated frontend YAML. One supervisor reads the deployment YAML, registers its topology with the coordinator and launches every declared member.

Python/NIXL UCX uses a shared progress worker for switching fleets. Set `TRTLLM_NIXL_NUM_THREADS=0` on fixed peers, including the persistent context worker. Managed workers default to zero. Dedicated UCX workers can retain TCP connections from retired peer generations until another split transfer progresses them. Benchmark both contiguous and fragmented KV transfers when calibrating the fleet. Shared-worker progress can reduce throughput for highly fragmented transfers.

Large GPU KV pools can reduce NIXL registration time on wake by using fewer physical allocations. Set `TRTLLM_KV_CACHE_V2_MAX_GPU_PAGE_MIB=64` or `128` before starting the workers and their memory-budget estimator to try a larger upper limit. The default limit is 32 MiB. The actual allocation size scales with the GPU tier quota, independently of KV tokens per block. Larger allocations round each pool up further. Recalibrate per-GPU cold and wake budgets and compare usable KV slots at the same total quota before selecting a limit.

The numeric values below illustrate the schema. Replace the UUID and addresses with the deployment inventory. Measure cold-start and wake peaks separately per physical GPU in bytes, add a reserve for variability, and list the tags the standby worker actually releases. Measure each profile's usable KV tokens and the concurrency at which throughput overtakes the latency profile at the intended sequence lengths.

`topology.yaml`

```yaml
groups:
  decode:
    primary: [fast]
    reserve_bytes: 2147483648
    timeout_seconds: 120
    templates:
      fast:
        address: node-a:8101
        role: generation
        cold_bytes: {GPU-A: 48318382080}
        wake_bytes: {GPU-A: 42949672960}
        parked_tags: [model_weights, model, kv_cache]
        probe: true
      large:
        address: node-a:8102
        role: generation
        cold_bytes: {GPU-A: 53687091200}
        wake_bytes: {GPU-A: 51539607552}
        parked_tags: [model_weights, model, kv_cache]
        probe: true
launch:
  decode:
    fast:
      nodes: &nodes
        localhost:
          gpu_uuids: [GPU-A]
          min_host_free_bytes: 8589934592
          disk_free_bytes: {/raid: 64424509440}
      command: [trtllm-serve, /models/checkpoint, --host, node-a, --port, '8101',
                --server_role, GENERATION, --enable_sleep_mode, --config, fast.yaml]
    large:
      nodes: *nodes
      max_parked_growth_bytes: {GPU-A: 10737418240}
      command: [trtllm-serve, /models/checkpoint, --host, node-a, --port, '8102',
                --server_role, GENERATION, --enable_sleep_mode, --config, large.yaml]
policy:
  decode:
    latency_templates: [fast]
    throughput_templates: [large]
    latency_kv_capacity: 65536
    throughput_kv_capacity: 131072
    high_concurrency: 24
    ttft_slo_s: 0.5
    itl_slo_s: 0.03
    sustain_s: 45
    cooldown_s: 240
    max_sample_gap_s: 10
    drain_budget_s: 30
```

Each template's `address` identifies its inference endpoint. Set `--host` to a hostname or IP address bound to the worker's network interface and reachable from the coordinator. The registered `host:port` must exactly match the template's `address`. Worker controls default to HTTP at that address. To use an OpenEngine worker, set `control_transport: grpc` and launch it with `--grpc --grpc-protocol openengine --enable_sleep_mode`. The coordinator and supervisor discover the versioned private service and sign each call with the deployment key. Both use `control_address` when supplied (format `host:port`). With the native HTTP router, `address` must still expose the HTTP data and registration APIs for that same instance, and the gRPC management listener needs a distinct `control_address`. A deployment routing inference directly to gRPC workers supplies its own route publication adapter.

For templates with `probe: true`, export `TRTLLM_STANDBY_PROBE` as JSON with `prompt_token_ids` and `expected_token_ids`. Pin the prompt and at least two expected output tokens against the deployed checkpoint and tokenizer.

Merge this fragment into each generation worker's topology-specific config. Keep the existing disaggregated registration, rank layout and transport settings. The coordinator and registering workers share an etcd URI and cluster name. The resident base uses ordinary worker startup.

```yaml
enable_iter_perf_stats: true
kv_cache_config:
  use_kv_cache_manager_v2: true
sleep_config:
  disk_backup_dir: /raid/standby
  restore_modes:
    model_weights: DISK
    model: DISK
    kv_cache: NONE
```

Create `/raid/standby` on a local filesystem with direct I/O support. The model engine and its weights occupy separate allocation tags. The manifest selects those two tags and the native KV pages for release. Add any model-specific tags required by your measured HBM budget, for example `draft_model_weights` and `draft_model` for a speculative worker, with their corresponding restore modes. Both the initial park and live switches explicitly request the manifest's tags. The worker must acknowledge every requested tag. Wake restores the full set of parked tags and the coordinator verifies that the set is empty.

## Warm the allocation

Run the supervisor on `node-a` from the directory containing the worker configs. Replace `/models/checkpoint` in both argument lists and provision the signed API key. Set `ADMIN` to the coordinator management URL.

```bash
export TZ=UTC TLLM_METRICS_ALL_RANKS=1
python -m tensorrt_llm.commands.standby_launch --coordinator "$ADMIN" --topology topology.yaml
```

The supervisor launches `large`, waits for the park receipt and checks its measured HBM growth against `max_parked_growth_bytes`. It then launches `fast` and stays attached to both jobs. For a multi-node job, put the MPI or Slurm launcher in `command` and the literal `'{rank_exec}'` immediately before the rank executable. For example, a two-node, one-rank-per-node command can start with `[srun, -N2, -n2, '{rank_exec}', trtllm-serve, ...]`. Use each allocated hostname and its GPU UUIDs under `nodes`. The wrapper supplies per-node CUDA visibility and the launch token. Configure `donors` for a member that relies on remote KV capacity.

To restart a stopped Slurm fleet in the same namespace, attach `previous_exit` to each affected `launch.<group>.<member>` entry. Supply `step_id`, `ntasks`, the recorded `launch_id`, and the `instance_id` for a completed launch. For a pending launch, use its operation ID as `launch_id` and omit `instance_id`. Rerun the same supervisor command. It verifies the matching `srun` step name, final state and rank count in Slurm accounting before requesting a new permit. A switch still in progress must be reconciled first. For a participant requiring explicit exit confirmation during such an operation, set `exit_step` and the current `revision` in the report and run `--group GROUP --member NAME --confirm-exit OPERATION_ID --report allocation.json`.

## Run a manual switch

For the switch command, save the following capacity inventory as `allocation.json` using the physical UUID from the topology.

```json
{"revision": 0, "nodes": {"localhost": {"gpu_uuids": ["GPU-A"]}}}
```

After both launch receipts on a fresh deployment, the example group is at revision 2 with `fast` active. Save this plan as `switch.json`. Use the current group revision, a unique operation ID, the whole active set and the desired replacement set.

```json
{
  "group": "decode",
  "expected_revision": 2,
  "operation_id": "decode-to-large-001",
  "sources": ["fast"],
  "targets": ["large"]
}
```

```bash
python -m tensorrt_llm.commands.standby_launch --coordinator "$ADMIN" --group decode \
  --switch switch.json --report allocation.json
```

The supervisor signs the plan, waits for every source to acknowledge parking, then immediately measures free HBM on the UUIDs in the allocation report and submits the capacity confirmation in the same process. It prints the committed group state. Include every target GPU in `nodes`. The plan's `expected_revision` fences the switch, so the allocation inventory can be reused across switches. Rerun the same plan after a lost reply. To switch back, use the committed revision, a fresh operation ID and reverse the source and target sets. A long-running supervisor can use the same HTTP session for successive plans by constructing one `Control(session, coordinator_url, api_key)` and calling `await switch_and_confirm(control, plan, allocation)` with a `SwitchPlan` and a `LaunchReport`.

## Run the policy observer

Enable `enable_iter_perf_stats: true` for every monitored worker and `TLLM_METRICS_ALL_RANKS=1` for attention DP. Use UTC with synchronized clocks and dedicate the workers' destructive-read `/metrics` endpoint to the observer. Scrape the disaggregated streaming frontend's `/prometheus/metrics` endpoint with Prometheus at an interval below `scrape_max_age_s`. The example expects the scrape job label `decode-frontend` to select this deployment. The frontend histograms measure the generation client's first streaming chunk and subsequent chunk intervals. Calibrate the policy's latency objectives against these measurements for the deployed streaming configuration.

Save `observer.json` with the number of attention DP ranks per worker and the sustainable concurrent slots **per rank** at the latency objective. Use one rank for ordinary TP. Set `kv_blocks_per_request` to the maximum request KV footprint per rank in primary KV blocks for the permitted input/output lengths. Set `max_output_tokens` to the deployment's enforced output ceiling. Only include permanently routed base workers of the same role.

```json
{
  "members": {
    "fast": {"dp_ranks": 1, "slots_per_rank": 24, "kv_blocks_per_request": 64},
    "large": {"dp_ranks": 1, "slots_per_rank": 48, "kv_blocks_per_request": 64}
  },
  "base": {"node-b:8201": {"dp_ranks": 1, "slots_per_rank": 48, "kv_blocks_per_request": 64}},
  "max_output_tokens": 256, "frontend_job": "decode-frontend",
  "latency_window_s": 60, "scrape_max_age_s": 10
}
```

```bash
python -m tensorrt_llm.commands.topology_observer --coordinator "$ADMIN" \
  --prometheus "$PROMETHEUS_URL" --group decode --topology topology.yaml \
  --config observer.json --capacity-report allocation.json --interval 3
```

Each evaluation reads a complete, recent worker iteration, sums scheduled, paused and queued requests across the active ranks, and checks the busiest rank's KV utilization. Remaining base capacity is limited by both concurrency slots and KV blocks. The drain estimate counts sequential request waves on the busiest rank and budgets a P90 first-token delay plus the output ceiling at P90 inter-token delay per wave. Missing workers, incomplete stats and empty latency histograms during traffic suspend observation. The executor verifies drain completion before releasing memory.

The observer submits a signed sample to `POST /topology/decode/observe`. Sustained pressure starts the same transaction as signed `POST /switch`. During `CHECK_CAPACITY`, the supervisor report lets the observer measure real HBM and resume the transaction. A standalone supervisor can supply the same confirmation with `standby_launch --capacity` and the current report revision.

Run the observer as one process per group. Stopping it suspends automatic switching. An in-progress switch remains recorded at the coordinator. The signed `GET /switch/status/decode` reports its revision, operation and phase. Its `command_timings` records the first successful acknowledgement observed for each job and command, including RPC duration in seconds. Compare the last target activation timestamp with `committed_at` to measure the time to publish the complete placement. A manually operated group can omit the optional `policy` section.
