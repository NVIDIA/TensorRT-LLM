<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Switch a worker group between prefill and decode

**Design status:** The grouped fleet interface below is proposed. The feature branch’s implemented launcher is documented in the [standby example](../../../examples/disaggregated/standby/README.md).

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

With the disaggregated coordinator running, start one supervisor inside the scheduler allocation. Set `MODEL` to the checkpoint path or model ID.

```bash
trtllm-supervisor "$MODEL" --config fleet.yaml
```

The supervisor selects the physical hosts and GPUs, retains the rank assignments, and reports the placement to the coordinator. It warms and parks both decode jobs before starting the primary prefill job. All three processes retain their own MPI worlds across switches.

## Switch the group

```bash
trtllm-supervisor switch --group elastic --to decode
```

The coordinator withdraws the prefill route. The supervisor drains and parks the prefill job, checks the available memory on the assigned GPUs, and wakes both decode replicas. The coordinator publishes the two decode routes together once both replicas are ready.

```bash
trtllm-supervisor switch --group elastic --to prefill
```

On the return switch, both decode replicas must drain and park before the eight-rank prefill job wakes. Other groups keep their existing placement.
