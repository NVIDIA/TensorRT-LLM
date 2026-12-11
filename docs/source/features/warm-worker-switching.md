<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Switch a worker group between prefill and decode

One long-lived supervisor manages the whole fleet. Each group has its own allocation and can switch between the profiles listed under `group`. In this example, the `elastic` group switches eight GPUs between one TEP8 prefill worker and two TEP4 decode workers.

## Define the fleet

Save the group definition in [fleet.yaml](../../../examples/disaggregated/standby/fleet.yaml) alongside the ordinary worker configs. Paths in `config` are relative to the fleet file.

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

The group owns **two nodes with four GPUs each**. Its `primary` selects the initial profile. The worker YAML determines the GPU count for one replica; the replicas of each profile must together cover the group’s eight GPUs.

| Profile | Placement within the same group allocation | Worker config |
|---|---|---|
| `prefill` | One eight-rank MPI job spanning both nodes | [prefill-tep8.yaml](../../../examples/disaggregated/standby/prefill-tep8.yaml) |
| `decode` | Two independent four-rank MPI jobs, one on each node | [decode-tep4.yaml](../../../examples/disaggregated/standby/decode-tep4.yaml) |

List any other groups in the same `instances` list. A group that always serves one role has a single profile. If the public endpoint must serve requests throughout the switch, allow enough capacity in the other groups to serve both roles.

## Start the supervisor

Enable `enable_warm_switching: true` in the disaggregated frontend configuration. Configure the same etcd URI and cluster name in the frontend and the worker YAMLs. Set `TRTLLM_RUNTIME_CONTROL_API_KEY` to the same secret for the coordinator, supervisor, and operator commands. For the sample workers, replace the etcd hostname and set `disk_backup_dir` to a writable node-local directory with enough space for the parked workers.

With the coordinator’s TCP management listener running, start one supervisor in the allocation. Set `MODEL` to the checkpoint path or model ID. On a single host the supervisor uses the visible GPUs. For a multi-node fleet, run it inside a Slurm allocation where `srun` can launch job steps and every node can read the worker YAMLs and model.

```bash
trtllm-supervisor "$MODEL" --config fleet.yaml
```

The supervisor selects the physical hosts and GPUs, retains the rank assignments, and reports the placement to the coordinator. It warms and parks both decode jobs before starting the primary prefill job. The three jobs keep their processes and MPI worlds across switches. The supervisor measures GPU memory during initial preparation and checks free memory again after parking the source of each switch.

The commands here use the default coordinator address, `http://127.0.0.1:7999`. If the listener is elsewhere, pass `--coordinator http://HOST:PORT` to both the launch and switch commands. A disaggregated frontend with `num_workers: 2` and public port 8000 starts its coordinator on port 7999 by default.

## Request a switch

After startup, the active profile stays selected until an operator requests another profile. The operator chooses the group, target profile, and timing. Queue depth, latency, and GPU utilization can inform that choice.

To move the eight GPUs to decode, run the following command.

```bash
trtllm-supervisor switch --group elastic --to decode
```

The coordinator records the requested switch and withdraws the prefill route. The supervisor drains and parks the prefill job, checks the available memory on the assigned GPUs, and wakes both decode replicas. The coordinator publishes the two decode routes together once both replicas are ready.

Returning to prefill requires a second operator request.

```bash
trtllm-supervisor switch --group elastic --to prefill
```

On the return switch, both decode replicas must drain and park before the eight-rank prefill job wakes. Other groups keep their existing placement.
