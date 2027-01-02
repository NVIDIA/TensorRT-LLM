<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Kimi K3.1 Pro worker profile experiment

This example switches one idle worker at a time between DEP16 and TEP16.
The context and generation workers each keep their original 16 GPUs and their serving role.
The experiment uses the native disaggregated router and static Python NIXL connections.

**Use an isolated allocation with trusted weights and a trusted network.**
This prototype assumes one active layout per worker.
It clears prefix reuse on every switch.
It does not support concurrent admission during a switch, dynamic cache resizing, or recovery after a failed handoff.
Terminate the job if an invariant fails.

## How it works

1. `prepare.py` copies the Python package into the job directory.
   It adds hooks only to that copy and uses native extensions from the installed wheel.
2. `k31_pair.py` builds both executors, shares routed expert parameters, and warms both attention layouts.
   The two managers have separate metadata and virtual addresses.
3. `chunk.cpp` uses the Linux dynamic loader to intercept three rc8 KV allocator symbols in worker processes.
   It uses 512 MiB GPU allocation units for large pools. Each logical block still holds 64 tokens.
   Each TEP mapping retains a reference to a DEP allocation when one is available.
   The worker verifies the shared GPU mappings with writes and reads before admission.
4. The prefill host tiers share pages from a process-local memory file.
   The code remaps only the inactive, protected TEP ranges after the manager releases them.
   Each layout retains a separate disk path.
5. The workers register the four NIXL peer combinations at startup.
   The scheduler drains requests and transfers on every rank before the handoff.
   The worker retires internal requests, clears reuse state, and synchronizes the ranks.
   It clears the incoming GPU pools and restores graph resources before it acknowledges the switch.

## Run on Slurm

Use eight four-GPU GB300 nodes with PMIx, Pyxis, Linux, and shared storage.
Use a clean source checkout and a Python 3.12 aarch64 image with TensorRT-LLM 1.4.0rc8.
The allocator shim requires the exact rc8 symbol names and the single-handle layout of `PhysMemWrapper`.
Do not preload the shim in other applications.
The batch node needs Python, PyYAML, and curl. The worker image needs a C++17 compiler for the allocator shim.
Provide a populated FlashInfer workspace with its `.cache` directory and the matching FMHA cubins.
Allow space for two 512 GiB disk tiers per prefill rank on local storage.

Set the following variables from the repository root.
Use absolute paths visible at the same locations inside the containers.
Adjust the image, mounts, and network interface for the cluster.

```bash
export K31_SOURCE="$PWD"
export K31_IMAGE=/shared/images/trtllm.sqsh
export K31_MODEL=/shared/models/kimi
export K31_DRAFT=/shared/models/dflash2
export K31_FLASH_CACHE=/shared/flashinfer
export K31_NIC=bond0
export K31_SCRATCH=/raid/scratch
export K31_MOUNTS="/shared:/shared,$K31_SOURCE:$K31_SOURCE,$K31_SCRATCH:$K31_SCRATCH"
mkdir -p /shared/my-runs
cd /shared/my-runs
sbatch "$K31_SOURCE/examples/disaggregated/slurm/kimi_profile_switch/job.slurm"
```

Include the submission directory in the mounts.
Set `K31_WHEEL` if the installed package directory differs from `/usr/local/lib/python3.12/dist-packages/tensorrt_llm`.
Keep Python assertions enabled. The job generates its own control key in a private directory.
Keep that directory private.

## Interpret the results

The job writes `events.jsonl` and `results.json` under `k31-<job-id>`.
The first five completions exercise all four layout pairs and restore the starting pair.
The next eight switches cover both orders.
The probe uses one five-token prompt and requests 32 greedy tokens.
It verifies the epoch, idempotent replay, unchanged peer, rank identities, and return to the original output.

- `warm_switch_s` measures the first signed HTTP request through the complete switch acknowledgement.
- `warm_switch_through_completion_s` also includes the replay, profile reads, and the full next response.
- `warm_s` measures the initial route warmup. The worker logs give the earlier peer registration times.

The reference configuration uses DFlash2 with four draft tokens, eager prefill, and decode graph sizes 1 through 16.
Prefill uses batch size 8, 16,384 tokens, and a 0.65 KV fraction.
Decode uses batch size 32, 256 tokens, and a 0.90 KV fraction.
The configured sequence length is 1,048,576. Check the final KV manager limits before attempting a long prompt.
