<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Standalone resident checkpoint coordinator (experimental)

This example runs on the CPU, outside both the worker snapshot and the MPI job.
It drives the [authenticated checkpoint lifecycle](../../../docs/source/features/checkpoint-lifecycle.md)
merged in [PR #21598](https://github.com/NVIDIA/TensorRT-LLM/pull/21598) (commit `787d72f712`).
It does not change normal `trtllm-serve` startup. It does not require Dynamo, Kubernetes,
GMS or KV sleep. The first target is one host and one GPU: dense Qwen3, MPI TP1,
warmed graphs and resident GPU-only KV V2 without prefix reuse or external KV transfer.

**Experimental: this profile has not yet passed a real process/GPU restore.**
Use the bundled Docker adapter on an authorized Linux GPU host. No user-written
adapter is required. Ordinary `trtllm-serve` does not install or start any host
service. The first deployment is for a trusted local operator, not a multi-tenant
service; Docker daemon access is host-administrator authority.

Snapshot [requires PageBroker](https://github.com/ai-dynamo/snapshot/pull/251),
including without GPU CustomStorage. PageBroker and the workload can share the
same node; PageBroker must stay outside the workload snapshot. A platform can
provision the service once. Deploying this example does not grant permission to
run privileged helpers or change an existing cluster policy. The earlier
[experiment](https://github.com/NVIDIA/TensorRT-LLM/pull/21481) stopped before capture
when the cluster rejected PageBroker creation. A successful upstream Kubernetes
test is a useful comparison, not qualification of this standalone deployment.
No Snapshot-team workflow integration is needed for this experiment. An allocation
is useful only if its host owner permits this setup or provisions it in advance.

## One-time setup on the GPU host

This prototype targets **one allocated physical GPU on a Linux x86-64 host**
with local rootful Docker, the `overlay2` storage driver, cgroup v2, securityfs,
Buildx and the NVIDIA container runtime. Run the setup, source launcher and
bundled coordinator as the authorized host-root operator. The adapter must
read the root-owned checkpoint files; the worker does not need host-root access.
The bundled adapter requires dockerd to manage containerd at
`/run/docker/containerd/containerd.sock`; a systemd-managed containerd at a
different socket is not supported. The workload seccomp policy must block
io_uring. Do not disable it to get through preflight. The example does not target a remote Docker context, a Kubernetes
workload pod or an unapproved shared node. Source and destination use the same
16-CPU and 128-GiB workload limits. Use Python 3.12 or later with PyYAML on
the host. Use a workload image built from the engine merge commit above or a
compatible later revision. Check for the checkpoint controls in that image;
no published release image has been qualified here. Include local model and kernel assets. The
setup step needs access to the pinned source, container registries and Go modules
(or a populated build cache). The host Python interpreter must be able to import
PyYAML with `-E -s`. Restore must not depend on downloading model weights.

An authorized host operator runs setup, not the inference worker:

```sh
export WARP_ROOT=/var/lib/trtllm-warp
# Set GPU_UUID to the allocated physical GPU UUID, WORKLOAD_IMAGE to its immutable
# image reference, and PRIVATE_STATE to a separate operator-owned 0700 directory.
# Export TRTLLM_RUNTIME_CONTROL_API_KEY before launching the source. Use a test key.
# For a new deployment, use an empty, operator-owned directory with mode 0700.
python examples/serve/checkpoint/deployment.py setup --root "$WARP_ROOT" \
  --gpu "$GPU_UUID" --allow-privileged-host-driver
python examples/serve/checkpoint/deployment.py health \
  --config "$WARP_ROOT/deployment.json"
```

Setup builds the bundled helper against one pinned Snapshot revision and starts
or reuses this deployment's matching PageBroker. It does not adopt arbitrary
containers or grant access to Docker. The health command checks the local
deployment and queries the broker's capabilities; it does **not** prove a CUDA
restore. If the site disallows this deployment, stop before preparing a source.
Only one setup can run per deployment at a time. Buildx uses the private
`build/context` files recorded in `build/inputs.json`. The S2 revision in
the deployment receipt identifies the earlier experiment; it is not a build input.
If the initial host check fails before setup creates any resources, correct the
host configuration and retry with the same empty deployment directory.
If setup created resources, preserve the directory and its setup report. Rerun
setup only with matching build inputs and a matching deployment receipt. After
a checkout change or reboot, do not adopt existing resources by name or restart
the broker to clear a failure. The broker does not restart automatically.
Have the host owner verify resource ownership and isolation before reprovisioning.
If Docker created an export container but did not return its ID, keep
`build/export-intent.json`. Match its unique name, label and image to the full
container ID. Remove only that verified container in the never-started
`created` state; do not force removal. An empty lookup after a timeout does
not prove that the create request was never sent.

## Run one capture and restore

1. Complete the one-time host setup first. Set `WARP_ROOT` to its private deployment
   directory. Provision a separate private state directory on a local filesystem with hard-link and
   directory-fsync support. Keep it outside the captured container and MPI failure
   domain. Only the coordinator user may write it. Protect the artifact store separately.
   Treat the artifact as sensitive: a resident process image can contain model
   weights and the source's control key. Do not share it or use a production key
   for this experiment.
2. Prepare a trusted local image containing Python 3.10 or later on the executable
   path as `python3` for readiness and listener checks. The image must also
   support `/bin/sleep infinity` as the inert restore entrypoint. Before engine
   preparation, the adapter briefly runs this command in the source and reaps it.
   Include the merged engine controls, model and tokenizer at
   `/model`, populated runtime/kernel caches, and this [resident TP1 configuration](resident-tp1.yaml)
   at `/etc/trtllm/resident-tp1.yaml`. Pin the image by digest. Choose a new
   template ID and supply the engine key in the operator environment. The launcher
   labels the source, selects the allocated GPU, mounts the interpose library and
   starts the worker without an external listener.
   Before starting it, the launcher records the full container ID in
   `$WARP_ROOT/warp-state/source-$TEMPLATE.json`. If startup or probe generation
   fails, use this receipt to inspect the source before retrying. Do not adopt a
   container by name after an uncertain create.

   ```sh
   export TEMPLATE=$(python3 -c 'import secrets; print(secrets.token_hex(16))')
   SOURCE_CONTAINER_ID=$(python3 examples/serve/checkpoint/source_launcher.py \
     --deployment "$WARP_ROOT/deployment.json" --template "$TEMPLATE" \
     --image "$WORKLOAD_IMAGE" --probe-out "$PRIVATE_STATE/probe-$TEMPLATE.json")
   ```

   `--probe-out` sends a greedy request to the ready source and creates a new
   file with `prompt_token_ids` and `expected_token_ids` for this model. See the
   [engine's reference generation instructions](../../../docs/source/features/checkpoint-lifecycle.md#operations).
3. Supply the source control credential through `TRTLLM_RUNTIME_CONTROL_API_KEY`.
   Invoke the coordinator, not the worker, with the full immutable source container ID:

   ```sh
   python examples/serve/checkpoint/coordinator.py \
     --deployment "$WARP_ROOT/deployment.json" --state "$PRIVATE_STATE" --template "$TEMPLATE" \
     capture --source "$SOURCE_CONTAINER_ID" --probe "$PRIVATE_STATE/probe-$TEMPLATE.json"
   ```

4. Restore from the published manifest. Keep the engine credential available to the
   coordinator. The fixed profile does not rotate the captured engine key: it proves
   destination ownership separately using the local host and a private control channel.

   ```sh
   TARGET=$(python examples/serve/checkpoint/coordinator.py \
     --deployment "$WARP_ROOT/deployment.json" --state "$PRIVATE_STATE" --template "$TEMPLATE" restore)
   ```

5. Send a **new** request to the published destination. Use the served model name,
   a different prompt from the validation probe, and compare the returned token IDs
   with a cold baseline for the same model and sampling settings:

   ```sh
   python examples/serve/checkpoint/coordinator.py \
     --deployment "$WARP_ROOT/deployment.json" --state "$PRIVATE_STATE" --template "$TEMPLATE" \
     generate --target "$TARGET" --model resident-tp1 --prompt-token-ids 17 42 --max-tokens 4
   ```

Capture returns the template ID only after source termination and manifest publication.
Leave that container **stopped, not removed**, for the template's lifetime: this
backend checks its immutable ID, image and exited state again before each restore.
Do not restart it or use automatic container cleanup.
Restore returns the destination container ID only after engine activation **and**
host publication. A new restore uses a fresh attempt, not the source session.
The coordinator never requests source continuation, relocation or cold fallback.

## Host adapter boundary

The following is a **local adapter contract**, not a supported upstream Snapshot API.
An operator can override the bundled backend with `--host-adapter /absolute/path`
when qualifying another deployment. Never accept the executable from a workload.
The coordinator sends one JSON request on stdin and reads one final JSON object
on stdout. A nonzero exit, a timeout, a mismatched receipt, or a progress marker
is not success. Ctrl-C can interrupt the coordinator before it records the final
receipt. Do not assume that the adapter will finish or that host work has stopped.
The engine key is not forwarded to the executable. The bundled backend
also binds the control port to an immutable `control_container`; it never treats
an unverified host loopback port as the restored engine.

```text
request: {version: 1, action, attempt, template, deadline_monotonic, input: {...}}
receipt: {version: 1, action, attempt, template, status: "succeeded", result: {...}}
```

Both processes use the same host monotonic clock. Honor the deadline **on the host**,
including before committing an operation. No evidence or deadlines survive reboot
as authorization. Serialize operations for each owned resource. Never accept a
client-selected PID, arbitrary runtime socket, or a captured credential as proof of ownership.

| Action | Input | Required effect and result |
| --- | --- | --- |
| `bind_source` | `source` | Verify the immutable source ID and ownership label. Bind a private control channel to that container. Return `source, control_port`. This read-only binding must expire at its deadline without stopping the source. |
| `retire_preflight` (bundled) | None | Retire only the stopped, owned inspection helper. Return `preflight_retired: true`. Never stop or prepare the source. |
| `capture` | `source, identity`; bundled: `status_headers` | Only after the engine's current capture-safe proof, create the ready marker in this source's fresh private control mount. Run capture, verify artifact integrity and source termination, then commit the artifact. Return `source, identity, artifact_digest, source_terminated: true, snapshot`. |
| `restore` | `source, identity, artifact_digest` | Recheck the stored bytes against the digest. Create a distinct, single-use inert target with fresh control paths. Check host/image/device compatibility, run restore, and independently bind the private control channel and current controller authority to the observed destination. Keep all public ingress closed. Return `source, target, identity, artifact_digest, control_port, isolated: true, authority_established: true, host_result_id: attempt, snapshot`. |
| `publish` | `target`; bundled: `status_headers` | Verify identity, engine activation and `/ready` on this destination. Record publication before making the target available to consumers. Return `target, published: true`. |
| `resolve` (bundled) | `target` | Read an existing publication; check the target identity and current readiness. Return `target, published: true, control_container, control_port`. This action cannot publish a target. |
| `discard` | None | Contain only verified resources of this attempt. Refuse cleanup if the helper is live or the broker outcome is unknown. Return `contained: true` only after confirming containment. Do not resume the source or remove a published template. |

`identity` binds the source engine session, template, profile and cohort. The
adapter must enforce that binding, not echo it without checking. Keep destination
ingress isolated even if validation or activation completes and the coordinator
dies. A destination cannot use credentials, replay state or listener identity
copied from the source as evidence of fresh authority.
A custom adapter must supply its own independently authorized live status channel.
Do not pass an engine key in the JSON request. Bundled bind/restore replies also
include the full immutable `control_container`.

The bundled backend supports **operator-local inference only**. It never publishes
a TCP port. For capture and publication it receives fresh signed status headers
(not the key), and checks the live engine state from inside the owned container.
For generation it resolves the local publication record and rechecks the target
and its readiness. External ingress, routing, identity rotation, cross-node restore
and multi-tenant access are outside this profile.

`snapshot` is the final driver result (or its unchanged required fields) from
the pinned experiment. Match its revision, operation, attempt, artifact, container
and status. Capture also requires `source_terminated`; restore requires
`memory_ready` and a positive `restored_pid`. These fields do **not** replace
integrity checks, compatibility checks, engine validation or serving authority.

## Failure and qualification

The source launcher and coordinator share one deployment lock, including during generation.
If a coordinator or PageBroker operation remains unconfirmed, the launcher refuses
to start a source, even for a new template.
Use the same private state directory for each custom-adapter deployment.
Run setup and source launch separately; do not administer containers during a transaction.
The bundled coordinator records its claim before the inspection helper starts.
A separate prepare claim distinguishes that inspection from engine mutation. A rejected source
preflight does not stop the worker. Retiring a bundled preflight permanently retires its
template so a delayed bind cannot act on a retry. Use a new source and template for a
new capture.

- **Bundled adapter:** After prepare dispatch, `reconcile` can stop a verified,
  owned source even if prepare failed or its reply was lost. If the coordinator
  proves it never sent prepare, reconciliation retires only the preflight.
- **Custom adapter:** Only a confirmed prepare permits destructive containment.
  A `custom_prepare` claim without a matching `prepare-not-sent.json` leaves the
  outcome unconfirmed. This includes a failed engine response or a lost reply.
  The coordinator does not stop the source. It can still hold the GPU.
  The state directory stays blocked, even for restores of committed templates.
  Leave the directory and source to the host owner. Start a new deployment
  with a fresh state directory, source, template and a free GPU.

Restore requires the manifest and the coordinator's record of an on-time capture
commit. Neither adapter opens ingress on timeout. If publication might have
occurred, use the recorded attempt and target to reconcile the host's outcome.
After Ctrl-C, the coordinator does not report an unconfirmed target as published. An unresolved
deployment record blocks new operations, including ones for other templates.
Do not retry the operation or clear the record. Once the original CLI has exited,
use the recorded state and template:

```sh
python examples/serve/checkpoint/coordinator.py \
  --deployment "$WARP_ROOT/deployment.json" --state "$PRIVATE_STATE" --template "$TEMPLATE" reconcile
```

Reconciliation never starts a new restore or publishes a candidate. It can verify an
already confirmed publication or request containment of a recorded attempt. A host
publication without an on-time coordinator acknowledgment is not enough.
An uncommitted capture manifest cannot be used, even after containment succeeds.
For a bundled publish with no confirmed receipt, the adapter can contain an
unpublished target under its deployment lock. A matching staged receipt can be
discarded, never promoted by recovery. An atomic rename commits publication.
A committed receipt, ambiguous legacy publication or unverified target identity
blocks destructive cleanup. For a custom adapter, reconcile uses matching coordinator records
to confirm an acknowledged publication; it cannot resolve a live route or safely
discard a target after a potentially successful publish.

If the bundled adapter committed `warp-state/<attempt>/published.json` but the
coordinator lacks `publication-acknowledged.json`, it cannot use or discard the
target. This blocks every template with no manual release. Keep both journals,
leave the deployment and target to the host owner, and start a clean deployment.

If the helper is still live, PageBroker transaction cleanup is uncertain, ownership
is unknown, or a publish cannot be verified, keep the deployment isolated.
A stopped target alone is not proof that the broker finished.

The bundled adapter reserves two seconds of the capture or restore budget for
the helper reply. It requires at least one more second for the helper to run.
Capture also needs 0.25 seconds for the source entrypoint probe. Allow extra
time for setup, the Snapshot operation and cleanup.

If the adapter cannot persist the start gate, it does not send `docker start`.
It leaves the helper in place and tries to clear only its own matching broker record.
The operation fails. Run `reconcile` before reuse. It uses the recorded ID or,
if the gate is missing, the helper labels to verify ownership before removal.
Another storage error, a timeout, Ctrl-C or a host crash can leave insufficient
evidence for cleanup. If records conflict or cleanup remains unconfirmed, keep
the entire deployment isolated. Repeated `reconcile` attempts cannot replace missing evidence.

Before cleanup, the adapter tries to record a verified helper result or proof
that it did not send the start request. A failure report must prove that the
executor never started or already committed the broker transaction.
If the recovery write fails, the live adapter can still check the helper
and clean up within the original deadline.
If cleanup is interrupted, `reconcile` needs matching evidence on disk.
It checks the pending operation, helper identity and actual state. This
authorizes cleanup only, never publication. Keep the target isolated if the
evidence is missing or inconsistent, the helper was OOM-killed or broker
cleanup is otherwise unconfirmed. This blocks the entire deployment,
including operations on other templates. S4 has no manual release for an
unknown broker transaction. Do not terminate the target, delete receipts or
force-remove containers to clear the fence. Inspect the host journal under
`$WARP_ROOT/warp-state` with the platform owner. A contained, failed capture
still needs a new source and template.

The capture-safe interval is a hard deadline for accepting the result, not a
guarantee that work already sent stops on time. The engine starts a relative
budget when it receives a mutation. The pinned Snapshot dump cannot cancel and
reap an in-flight CRIU operation at this deadline. A restore marker can release
the application's wait without authorizing inference. Keep an uncertain target
isolated; do not use any of these events as permission to publish or reuse it.
Before selecting a capture budget, measure dump and storage I/O, full-artifact
hashing, validation and final receipt latency on the target host. Record artifact
bytes and repeat under representative storage load. The CLI default is not a
measured budget for this profile. Do not extend
the safe interval to finish hashing. A missing signed acknowledgment or a late
result can cost the warm source without producing a usable template. A Snapshot
restore error, including a cleanup error after memory restore, is not serving
readiness. Leave ingress closed.

CPU tests cover control ordering and negative receipts; they do not execute CRIU
or CUDA restore. On a permitted host, collect these observations before calling
the profile qualified:

1. Stop the captured source and verify that its task cannot serve requests.
2. On the distinct restored target, verify that the control listener belongs to
   the restored process tree. Before validation and activation, both `/ready`
   and ordinary generation must reject traffic, even if memory restore finished.
3. After activation and publication, send a new prompt and compare its tokens
   with the cold baseline. Collect logs/traces showing replay of the warmed graphs
   without weight loading, transformation or graph recapture.
4. Repeat on a clean deployment with the GPU available. A new template ID does
   not free a running target. Keep the first run's artifacts and journals until the
   host owner completes disposition; this example has no automated teardown.
   Record time to first successful generation against cold startup,
   and exercise stale artifacts, timeouts and coordinator loss. Qualify TP2 separately.
