<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Switch worker profiles during disaggregated serving

A profile names a configuration that one worker can activate without reloading the model.
A worker includes all the ranks behind one HTTP or OpenEngine endpoint.
For external routing, see [Control one OpenEngine worker](#control-one-openengine-worker).
The coordinator can switch that worker's attention layout, change its scheduler batch limit or move it between the context and generation pools.

For example, start with one context worker and two generation workers.
Move one generation worker to context when more requests need prefill.
The other generation worker can continue to serve requests during the switch.

## Requirements

- Use one frontend per worker. For [native disaggregated serving](disagg-serving.md), use static worker addresses and the HTTP coordinator.
- Use DeepSeek-V4.1 with a complete decoder and a KV cache transceiver.
- Keep the model, tokenizer, physical ranks, expert placement, token budget, KV configuration and CUDA graph settings identical across profiles.
- Use the KV cache V2 scheduler to change `max_batch_size`. The initial limit sets the upper bound.
- Keep checkpoint mode, strict ZMQ wire mode and dynamic discovery disabled.

## Define profiles

Start with a working DEP2 configuration in `dep2.yaml`. Include only LLM arguments in this file.
For this example, set `max_batch_size` to 8 and enable `kv_cache_config.use_kv_cache_manager_v2`.

The following script creates a generation worker configuration.
The initial profile is `gen`. The alternative `gen-small` keeps the initial role and limits the batch to four requests.
The alternative `ctx` changes the role and loads the original LLM arguments from a file.

```python
from pathlib import Path

import yaml

base = yaml.safe_load(Path("dep2.yaml").read_text())
worker = {
    **base,
    "profile_name": "gen",
    "alternative": [
        {"profile_name": "gen-small", "llm_args": {**base, "max_batch_size": 4}},
        {"profile_name": "ctx", "role": "CONTEXT", "config_path": "./dep2.yaml"},
    ],
}
Path("gen.yaml").write_text(yaml.safe_dump(worker))
```

Use a unique name for each profile on a worker. Each alternative requires exactly one of `config_path` and `llm_args`.
Supply a complete configuration. Omitted fields use the LLM defaults.
The worker resolves relative paths from the directory of the worker YAML file at startup.
Keep the model path, network settings, credentials and profile declarations outside each alternative's LLM arguments.

The optional `role` accepts `CONTEXT` or `GENERATION`. If you omit it, the worker uses its startup role.
The initial profile remains available for the return switch.

## Switch attention layouts without changing roles

For a two-rank expert-parallel worker, DEP2 routes requests independently to each rank.
TEP2 runs the same requests on both ranks, splits the attention heads and reduces the output projection across ranks.
To switch a generation worker between these modes, use the following configuration in place of the example above.

```python
worker = {
    **base,
    "enable_attention_dp": True,
    "profile_name": "gen-dep2",
    "alternative": [
        {"profile_name": "gen-tep2", "llm_args": {**base, "enable_attention_dp": False}},
    ],
}
Path("gen.yaml").write_text(yaml.safe_dump(worker))
```

Call `switch("gen-tep2")` and then `switch("gen-dep2")` using the client below.
Both profiles keep the startup role. You can also start with TEP2 by reversing the flags and names.
To change role and layout together, include `role` on the alternative.
Check `enable_attention_dp` on the selected worker and the head count and DP rank in each layout change receipt.

Use the native decoder (`modeling_v2: "off"`), PP1/CP1 and a replicated LM head.
Set equal TP and EP sizes greater than one. The attention heads, output groups and Engram heads must divide evenly across those ranks.
Use KV cache V2 without block reuse and the Python NIXL transceiver without pipelined transfers.

For DEP8 and TEP8, start with a working eight-rank configuration.
Set `tensor_parallel_size` and `moe_expert_parallel_size` to 8 in both profiles.
Use `gen-dep8` and `gen-tep8` as the profile names in the example and the switch client.
A successful layout change returns eight receipts. Check attention TP 8 and DP rank 0 on every TEP8 receipt.
On return to DEP8, check attention TP 1 and DP ranks 0 through 7.

Use the same `max_num_tokens` in both profiles.
Decode startup can schedule synthetic context requests for KV sizing.
With ordinary chunked prefill, allow at least one effective chunk per step.
For example, a budget of 256 tokens covers a 128-token chunk. The batch size alone does not determine this budget.

Disable KV load routing, speculative decoding, LoRA, in-graph sampling, torch.compile and prefill graphs.
Run the same software revision on both sides of the KV transfer.

Startup prepares both attention runners and warms both sets of decode graphs before serving.
Allow memory for the extra graphs and packed output projection shards.
The runners share the KV allocation, Engram tables and resident expert weights.
The TEP path presents the same token rows to the expert dispatcher on all ranks, which can increase MoE work.
A switch drains the worker and refreshes KV peer metadata. It does not migrate active requests.

## Control one OpenEngine worker

Use the generation profile pair above with one local OpenEngine executor.
Set `TRTLLM_RUNTIME_CONTROL_API_KEY` on the worker and control client.
Keep the listener on a trusted network. The signature authenticates requests, but the listener uses plaintext gRPC.
Leave `--openengine-enable-load-metrics` and KV events disabled on workers that switch layouts.
A fixed prefill peer can use `--server_role CONTEXT` without profiles. Its KV routing settings are independent.

```bash
trtllm-serve serve "$MODEL" --grpc --grpc-protocol openengine --host 127.0.0.1 \
  --port 18112 --server_role GENERATION --num_serve_frontends 1 --config gen.yaml
```

The TRT-LLM extension `trtllm.openengine.v1.WorkerProfileControl` shares the OpenEngine port.
Only workers with configured profiles register it.
Check `GetServerInfo().extra["trtllm_worker_profile_control"]` to discover support.
Sign each call with `POST`, the full RPC path and the deterministic protobuf bytes before gRPC framing.

### Choose how to route requests

The default mode, `explicit`, requires a router that tracks worker epochs.
Withdraw the worker before you switch profiles. Refresh its role, epoch, DP ranks and load before restoring routes.

For a sidecar that caches the worker topology, add `--openengine-worker-routing engine` to the launch command.
Use a single local frontend and keep all profiles in the same role.
Use ordinary prefill and decode routing. Each decode request must carry its prefill KV session.
Disable KV events and OpenEngine KV load reporting.

| Behavior | `explicit` | `engine` |
|---|---|---|
| Worker assignment on `Generate` | Required | The server supplies the current epoch if omitted. |
| Public DP size | Active layout | One logical worker with no rank targeting |
| Rank selection | Router can target a rank | TRT-LLM selects the physical rank. Logical target 0 leaves placement open. |
| During a switch | Router withdraws the worker | New requests fail with gRPC `FAILED_PRECONDITION` before admission. |

Both modes reject stale assignments and drain admitted streams.
In `engine` mode, `GetServerInfo` reports the lowest scheduler limits across profiles.
The instance ID, aggregate `GetLoad` service and gRPC `liveness` remain available during a normal switch.
The `inference` health check reports that the worker is not ready.
A health probe that sends inference requests can fail during this interval.

If decode rejects a request after prefill, the prefill worker can retain KV until the transfer times out and cleanup completes.
This can delay a subsequent switch. Switch one worker at a time and check outstanding transfers.
The public DP size does not change the source rank in a KV session.

### Switch and verify the active profile

Use the same signed commands in both modes. `GetWorkerProfile` reports the actual attention DP size.
The server resumes admission after all ranks confirm the new profile.
A confirmed drain timeout reopens the previous profile without advancing its epoch.

```python
import os
from uuid import uuid4

import grpc

from tensorrt_llm.grpc.openengine.bindings import worker_profile_pb2 as pb
from tensorrt_llm.grpc.openengine.bindings import worker_profile_pb2_grpc
from tensorrt_llm.serve.runtime_control_auth import build_runtime_control_auth_headers

key = os.environ["TRTLLM_RUNTIME_CONTROL_API_KEY"]

def call(stub, method, request):
    path = f"/trtllm.openengine.v1.WorkerProfileControl/{method}"
    headers = build_runtime_control_auth_headers(
        key, "POST", path, request.SerializeToString(deterministic=True)
    )
    return getattr(stub, method)(request, metadata=tuple(headers.items()), timeout=90)

with grpc.insecure_channel("127.0.0.1:18112") as channel:
    stub = worker_profile_pb2_grpc.WorkerProfileControlStub(channel)
    before = call(stub, "GetWorkerProfile", pb.GetWorkerProfileRequest())
    command = pb.SwitchWorkerProfileRequest(
        worker_id=before.worker_id,
        expected_epoch=before.profile_epoch,
        operation_id=uuid4().hex,
        target_profile="gen-tep2",
    )
    result = call(stub, "SwitchWorkerProfile", command)
    print(result.worker, result.receipts)
    current = call(stub, "GetWorkerProfile", pb.GetWorkerProfileRequest())
    assert current == result.worker and current.state == "ACTIVE"
    assignment = f"{current.worker_id}/{current.profile_epoch}"
```

In `explicit` mode, send `("x-trtllm-worker-profile", assignment)` in the gRPC metadata of every `Generate` call.
Use the matching disaggregated phase. Target only ranks below `current.data_parallel_size`.
After a lost reply, retry the same command with a fresh signature. A retry returns the original operation result.
A switch to the active profile preserves the epoch and returns no receipts.
Keep the worker offline if the outcome is uncertain or the state is `FAILED`.

## Start the workers and coordinator

Set `TRTLLM_RUNTIME_CONTROL_API_KEY` to the same secret for all processes, including the control client.
Keep the secret outside the YAML files. Set `MODEL` to the checkpoint path.
Start each command in a separate shell with these environment variables.

```bash
CUDA_VISIBLE_DEVICES=0,1 trtllm-serve serve "$MODEL" --host 127.0.0.1 --port 18111 --server_role CONTEXT --config dep2.yaml
CUDA_VISIBLE_DEVICES=2,3 trtllm-serve serve "$MODEL" --host 127.0.0.1 --port 18112 --server_role GENERATION --num_serve_frontends 1 --config gen.yaml
CUDA_VISIBLE_DEVICES=4,5 trtllm-serve serve "$MODEL" --host 127.0.0.1 --port 18113 --server_role GENERATION --num_serve_frontends 1 --config gen.yaml
```

Save this configuration as `router.yaml`. Replace `/path/to/model` with the value of `MODEL`.

```yaml
hostname: 127.0.0.1
port: 18120
model: /path/to/model
context_servers:
  urls: ["127.0.0.1:18111"]
generation_servers:
  num_instances: 2
  urls: ["127.0.0.1:18112", "127.0.0.1:18113"]
```

After all workers are ready, start the coordinator.

```bash
trtllm-serve disaggregated -c router.yaml
```

## Switch one worker

Send inference and control requests through the coordinator.
Read the current worker identity and epoch from `GET /cluster_info` before each new operation.
Sign the exact bytes that you send to `POST /switch_worker_profile`.

```python
import json
import os
import uuid

import requests

from tensorrt_llm.serve.runtime_control_auth import build_runtime_control_auth_headers

url = "http://127.0.0.1:18120"
address = "127.0.0.1:18112"
path = "/switch_worker_profile"
key = os.environ["TRTLLM_RUNTIME_CONTROL_API_KEY"]


def switch(target):
    cluster = requests.get(url + "/cluster_info", timeout=5)
    cluster.raise_for_status()
    worker = cluster.json()["worker_profiles"][address]
    command = {
        "operation_id": uuid.uuid4().hex,
        "worker_id": worker["worker_id"],
        "expected_epoch": worker["profile_epoch"],
        "target_profile": target,
    }
    body = json.dumps(command).encode()
    headers = build_runtime_control_auth_headers(key, "POST", path, body)
    headers["Content-Type"] = "application/json"
    result = requests.post(url + path, data=body, headers=headers, timeout=75)
    result.raise_for_status()
    return result.json()


for name in ("gen-small", "gen", "ctx", "gen"):
    state = switch(name)
    print(state["active_profile"], state["role"], state["profile_epoch"])
```

### Standalone coordinator authentication

The example above uses the frontend JSON API.
A standalone coordinator returns MessagePack for `GET /cluster_info` and JSON for the profile switch.
When you set `internal_request_auth_key`, sign both requests with `CoordinatorRequestSigner`.
The switch also requires the runtime control signature.
Use the same request body for both signatures. Generate new headers on each retry.

```python
import msgpack
from yarl import URL

from tensorrt_llm.serve.coordinator_auth import CoordinatorRequestSigner

signer = CoordinatorRequestSigner(os.environ["COORDINATOR_INTERNAL_KEY"])
cluster_url = url + "/cluster_info"
cluster_headers = signer.headers("GET", URL(cluster_url), b"")
cluster = requests.get(cluster_url, headers=cluster_headers, timeout=5, allow_redirects=False)
cluster.raise_for_status()
worker = msgpack.unpackb(cluster.content, raw=False)["worker_profiles"][address]


def send_switch(command):
    body = json.dumps(command).encode()
    headers = signer.headers("POST", URL(url + path), body)
    headers.update(build_runtime_control_auth_headers(key, "POST", path, body))
    headers["Content-Type"] = "application/json"
    return requests.post(url + path, data=body, headers=headers, timeout=75, allow_redirects=False)
```

## Check the result

The coordinator removes the target address from routing before the worker drains requests and KV transfers.
All ranks must confirm the new profile. The coordinator verifies the worker identity, role and epoch before it restores routing.
A completed change increments `profile_epoch` once. The response includes the rank receipts.
Check `server_lists` and `worker_profiles` in `GET /cluster_info` after the switch.

- **HTTP 409.** Check the response and refresh the cluster state. The coordinator rejects stale epochs and moves that remove the last worker of a role.
  The worker also rejects inference requests with stale assignments.
- **Lost response.** Retry the same command with the same operation ID and a fresh signature.
  The coordinator keeps the route withdrawn until it confirms the result against fresh worker metadata.
  A conflicting command cannot replace a pending operation. Use a unique ID for each new operation.
  The coordinator and worker retain up to 256 recent replies each.
- **Drain timeout.** A confirmed timeout keeps the previous profile and epoch.
- **Unconfirmed activation.** The coordinator keeps the worker out of routing. Inspect the worker's `GET /server_info` and rank logs before recovery.
  A restarted worker has a new identity.
