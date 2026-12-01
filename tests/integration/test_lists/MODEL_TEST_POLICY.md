<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Model test policy

Scope: end-to-end model tests (accuracy, disaggregated serving, model smoke and
model perf-sanity cases) registered in `test-db/` and the QA lists. This policy
decides which models, configurations and platforms run in pre-merge,
post-merge or QA, and how to keep each pre-merge entry fast. The general
placement questions in [tests/AGENTS.md](../../AGENTS.md) still apply.

## Measure before deciding

- The weekly cost of an entry is its wall time × the GPUs of its stage × the
  number of runs per week. The CI test records hold all three: test name,
  stage name, end-to-end time and GPU count per run.
- The value of an entry is the regression it catches that no cheaper entry
  catches. An entry that never fails, costs a lot and duplicates coverage
  elsewhere is the first candidate to leave pre-merge.

## Which models run in pre-merge

1. Models on the product priority list. Within a model family, keep the newest
   version; variants with different architectures (for example a dense and a
   flash variant) count separately.
2. Older versions move to post-merge while deployments still use them, and are
   deleted otherwise. Before an older model leaves pre-merge, move the features
   that only its entries cover onto the newest model.
3. A small vehicle model (such as DeepSeek-V3-Lite) may carry feature coverage
   for its architecture, under the one-representative rule below.

## Which configurations

Each priority model covers these in pre-merge; one entry may cover several:

| Configuration | Pre-merge | Why |
|---|---|---|
| Typical deployment (precision, parallelism, speculative decoding, platform) | Required | A regression here reaches users directly |
| Attention DP, with expert parallelism for a model with experts and speculative decoding when the model ships it | Required | Rank imbalance, padding, dummy requests and expert load balancing break most often here |
| Disaggregated serving (context TP or TEP, generation attention DP or DEP, NIXL) | Required | KV transfer and cache-manager paths are separate from aggregated serving |
| Tensor parallelism alone | Optional | Simple path; move it to post-merge when other entries cover it |

Full feature matrices (tactic × parallelism × KV dtype × scheduler options) run
in post-merge. Pre-merge keeps one representative case per feature.

## Which platforms

Place a case by what it guards:

- A priority model's deployment gates (its precision, kernels, attention DP,
  expert parallelism and disaggregated serving) run on the newest platform the
  model deploys on (GB300, GB200, B300), in NVFP4 where the model ships it.
- A test of hardware-independent logic (scheduling, KV cache bookkeeping,
  chunked prefill, LoRA, the KV transfer control path) runs once before merge,
  on the cheapest GPU that supports the feature, often H100. Its copies on
  other GPUs run post-merge or are dropped.
- A case runs on more than one architecture before merge only when the code it
  guards differs per architecture, such as a kernel with separate SM100 and
  SM103 paths (sm_100a and sm_103a). Kernels shared across SMs (sm_100f) run on
  one GPU type. Keep Hopper entries for Hopper-only kernels.
- Match the stage to the test: a single-GPU case does not belong in a
  multi-GPU stage, where the idle GPUs are paid for as well.

## Keep each entry near the hardware limit

The floor for an accuracy entry is roughly weight loading plus evaluation.
Startup usually dominates instead:

- On Blackwell, cold JIT builds (DeepGEMM, FlashInfer, CuTe DSL, Triton) and
  autotuning can take several times longer than the evaluation itself. Do not
  disable autotuning in entries that guard the deployment configuration.
- The ranks of a launch on one node build each JIT kernel once by default
  (`TLLM_JIT_SHARE_DIR` in `docs/source/llm-api/index.md`). Do not set one
  `TLLM_JIT_SHARE_DIR` for many launches: it replaces the per-launch
  directory. A later test reuses only the caches that outlive a launch, such
  as DeepGEMM's disk cache and the stage's AutoTuner cache file, and only in
  the same stage. A stage assigns its tests to shards by recorded duration,
  not by position in the list, so a model's entries can land in different
  shards wherever they appear; only within a shard do they run in list order.
  Checks that share one launch share its warm state for certain, so prefer
  fewer, longer entries of one model over many short ones.
- Bound CUDA graph capture to the evaluation's concurrency with `batch_sizes`
  or a smaller `max_batch_size`. Without `batch_sizes`, `CudaGraphConfig`
  captures 19 sizes up to its default `max_batch_size` of 128 with
  `enable_padding=True` and 34 without it. Report the captured sizes and the
  capture time.
- Cover pipeline logic (DEP, KV transfer, speculative-decoding acceptance) with
  layer-truncated models and logits parity, which finish in minutes. Keep
  full-weight accuracy for the typical configuration.
- Size evaluation samples from the hypothesis test in
  `defs/accuracy/accuracy_core.py`: pre-merge needs to catch breakage, while
  post-merge with the full sample catches drift.
- Budget per run: up to 1 GPU-hour for a 4-GPU entry and 2.5 GPU-hours for an
  8-GPU disaggregated entry. Explain anything above that in the PR.

## Process

- A PR that adds a pre-merge model entry states the model or feature, the
  configuration it covers, its measured time × GPUs, and why post-merge is not
  enough.
- Before writing a new entry for a priority model, look for a case in the QA
  lists that already covers the configuration. Such a case moves to pre-merge
  after one passing run on the GPU type of the target stage.
- Before moving an entry to post-merge, confirm that a running stage selects
  the destination block: `scripts/test_to_stage_mapping.py` does not check GPU
  counts, so also check that the block's existing entries ran recently.
- Also check that the receiving stage has room: add the moved entries' time to
  the stage's median and maximum run time, and keep both under the stage's time
  limit. Several post-merge stages already run three hours or more at the
  median. When the case also runs before merge on another GPU, or in the QA
  list, drop the copy instead of moving it.
- After removing entries, check that every affected stage still gives each of
  its shards a test: the shard counts in `jenkins/L0_Test.groovy` are fixed,
  and a shard that selects no test exits 5 and fails the stage. Lower the
  shard count in the same PR.
- Register entries so that change-based test selection (CBTS) can skip them:
  one test file or directory per entry, without `-k`. CBTS never skips an entry
  with a `-k` filter, since it cannot map the entry to recorded coverage.
- Review the lists periodically for: entries of models off the priority list,
  priority-model configurations that run only in QA, the same case on several
  GPU types, single-GPU cases in multi-GPU stages, costly entries without real
  failures, and entries that fail often for infrastructure reasons.
- When post-merge catches a regression that a pre-merge entry would have
  caught, move that entry, or a cheaper equivalent, back to pre-merge.
- Before blaming the CI infrastructure for a slow or timing-out entry, group
  its runs by the base commit of the PR that ran them: runs from PRs based
  before a fix on main stay slow until those PRs pick the fix up.
