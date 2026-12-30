---
name: trtllm-modeling-v2-features
description: Load when working on, testing or debugging a TensorRT-LLM engine feature around a ModelingV2 target -- KV-cache block (prefix) reuse, disaggregated serving, chunked prefill, KV-cache dtype (fp8/nvfp4 and their scales), CUDA graphs and the overlap scheduler, multimodal inputs, speculative decoding, expert-parallel load balancing (EPLB), or attention-DP/TP/EP where it changes one of those -- or a number that moves only with a feature on. Says which engine stage owns the feature and what the target must honour, where its code and tests are in the tree, and how to prove it from a CPU check up to the flow's e2e, disagg or serve test. Not needed to write or certify one catalog entry (trtllm-modeling-v2-entry) or to debug core accuracy with every feature at its default.
---

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ModelingV2 runtime features

## When to load

Load when a task names one of these features, when the disagg test or the
acceptance in the e2e test fails, or when a result moves only with a feature on. No
verdict names a feature field: the table below says which check observes
each feature.
Open the feature's section in `references/features.md`, read the code it points
to in the current tree, and imitate the tests it names. Read
`tensorrt_llm/_torch/modeling_v2/README.md` and
`cpp/tensorrt_llm/modeling_v2/README.md` as the source of truth; follow the
native guide before C++/CUDA edits, including its family build, namespace/
registration macros, loaders, fakes and rebuild/install procedure. A default
hard-linked library is not updated by relinking the build output alone.

Paths here are where things were when this was written; the code moves, and
what it defines moves with it. Every path sits next to a symbol (a class,
function, flag or test name): when the path is missing, `git grep -n` the
symbol in the checkout under test and use where it is now. Where the tree
disagrees with this skill, the tree wins.

## Where a target sits

The usual request path is LLM API -> executor -> resource managers -> model engine ->
**the forward** -> sampler. A target owns model construction, weight loading,
post-load preparation and forward execution through the existing interfaces;
these methods may be inherited, overridden or delegated. Helpers and modules
are allowed, separate prefill/decode classes are optional, and operation
arguments stay explicit. Put code at the narrowest target/family/catalog
scope that uses it; family sharing is allowed, sibling-target imports are not.

| stage | owns | read first (`_torch/` = `tensorrt_llm/_torch/`; paths as written, symbols find them) |
|---|---|---|
| LLM API, loader | arguments, KV-cache quant resolution, `modeling_v2` routing | `tensorrt_llm/llmapi/llm_args.py`, `_torch/pyexecutor/model_loader.py` |
| executor loop | admission, batching, context chunking, overlap loop, attention-DP router and dummy requests, cache-transceiver calls | `_torch/pyexecutor/py_executor.py`, `_torch/pyexecutor/scheduler/` |
| resource managers | blocks: allocate, free, prefix reuse, snapshots, side buffers, and what disagg transfers | `_torch/pyexecutor/kv_cache/`, `resource_manager.py`, `get_kv_cache_manager_cls` in `_util.py` |
| model engine | per-step attention/spec/multimodal metadata; CUDA-graph plan, capture, replay | `_torch/pyexecutor/model_engine.py` (`ModelEngine`), `_torch/pyexecutor/engine/` |
| **the target** | model lifecycle; its forward reads metadata and writes into the pools it is handed | `_torch/modeling_v2/` |
| sampler, speculative | tokens, draft verification, acceptance | `_torch/pyexecutor/sampler/`, `_torch/speculative/` |

The executor schedules requests and the resource managers own per-request
storage and transfers. Some targets sample and verify drafts inside `forward`.
Check where the selected target uses the request's sampling parameters before
assuming that the engine sampler handles them. See the `spec_step` call in
the NVFP4 TP4 ModelCore selected by `_torch/modeling_v2/models/glm5_next/routing.py`.

**Per-sequence state outside manager-owned pools is invisible to block reuse,
eviction, partial-reuse copies, CUDA-graph replay and disaggregated transfer.**
A single-request test can pass even if one of these features loses that state.

## Testing ladder

Climb only as far as the claim needs. Each rung says what it cannot see.

1. **Source and CPU (seconds).** Grep the forward for what the feature forbids:
   host syncs or value-dependent Python branches under graphs, a context
   assumed to start at position 0, state in target-owned tensors. Run
   `tests/unittest/_torch/modeling_v2/test_modeling_v2_routing.py` (no GPU).
   *Blind to* numerics and to whether the engine turned the feature on.
2. **In-tree unit tests to imitate (minutes, one GPU).** Each section names the
   op-, cache- or transfer-level test that already exercises the feature. Copy
   its shape for the target's own case: an op cell with a cached prefix, a
   manager test carrying the target's side buffer, a transfer test with its
   role. *Blind to* the target's forward under the real scheduler.
3. **One member with the feature on.** `trtllm-modeling-v2 gate e2e
   --task task.yaml --unit <unit or variant> --member <m>` runs the unit's case
   of the generated e2e test as the orchestrator does, with
   `modeling_v2="require"` for target evidence: the boot prompts first (a few
   short continuations must not be empty; the reuse probe and a split prompt
   where the unit is about them), then the benchmark (`accuracy_core`, against
   its references row) and, on a speculator, the acceptance, on one engine. The
   test sends the unit's options and does not read back what the engine
   resolved: whether a setting took effect is in the engine's own log.
4. **Disagg, serve.** `gate e2e --unit disagg` (or `gate <test> --unit disagg`) serves the
   `deployment` that `verification.disagg.<test>` states and scores it through its proxy, or runs
   the target's disaggregated-serving test as CI does when it states `pytest`;
   `gate serve` serves it through `trtllm-serve`. *Blind spots* are per
   feature in the reference; they are why each feature carries a proof of its
   own.

| feature | on in `task.yaml` by | proof that it ran | judged by |
|---|---|---|---|
| block reuse | a `reuse` variant (`runtime: {kv_cache_reuse: true}`); off in core | the reuse probe after the boot prompts: a repeated prompt reports `cached_tokens` > 0 | variant e2e |
| chunked prefill | a `chunked` variant with a small `max_num_tokens`; off in core | benchmark prompts longer than `max_num_tokens`, served and scored; the boot prompts of the variant send one such prompt | variant e2e |
| KV-cache dtype | a variant setting `llm_api_options.kv_cache_config.dtype` | the loader's KV-quantization log line, which no check reads | variant e2e |
| CUDA graphs | `runtime.cuda_graph` (default on) | the options sent; no check reads the captures | e2e |
| overlap scheduler | `runtime.overlap_scheduler` (default on, core) | the argument only | nothing of its own |
| disaggregation | feature `disagg` + `verification.disagg.<test>` (`deployment: {config, context, generation}`, or `pytest`) | a benchmark scored through `trtllm-serve disaggregated` | the flow's own serving of the stated deployment, or the tree's disaggregated-serving test |
| multimodal | feature `multimodal` | an image prompt answered | e2e boot image, image benchmark |
| speculative | features `mtp`, `eagle3`, `dflash`, `dspark` | accepted tokens per iteration | e2e acceptance |
| EPLB | a variant setting `llm_api_options.moe_config.load_balancer` at a `dep` member (`layer_updates_per_iter` > 0 for online), `modeling_v2: require` | the engine builds the target (a mode its step targets do not declare with `@MoeLoadBalancer.supported` refuses it) | variant e2e |

## Rules that save hours

- Start from the in-tree test that already runs the feature (each section of
  the reference names them) rather than writing a launcher, server, transport
  or harness: the engine moves state and serves, the flow deploys and measures,
  and the target's work is what they hand it. How another engine (vLLM,
  SGLang) serves and tests the same feature for this model family is evidence
  too.
- Prove a feature **on versus off in one session**, compared by token ids --
  not text prefixes, and not scores from different sessions.
- A result that moves only with reuse, chunking or drafts on is the
  paged-context path, not the model: all three turn on `use_paged_context_fmha`
  and make a context call attend to KV it did not compute in this step.
- The core configuration is CUDA graphs and the overlap scheduler at TP, TEP
  and ADP, with the KV and SSM caches in the checkpoint's own dtype; block reuse
  and chunked prefill are off there unless the task says otherwise. Use the
  requested checks, not a cross-product of features and layouts. Variants
  inherit their base unit's settings, including any earlier drafter.
- **Only maintain a disaggregated pytest when `verification.disagg.<test>` states `pytest`.**
  With `deployment: {config, context, generation}` there the flow serves the deployment itself:
  a failing disagg gate is then about the target or its options, never about
  a launcher to write. When it does state `pytest`, the node must exist in the tree before launch
  (preflight checks it), written the way the tree's own are written in
  `tests/integration/defs/accuracy/test_disaggregated_serving.py`: a
  `LlmapiAccuracyTestHarness` class with context and generation server configs,
  `launch_disaggregated_llm`, the benchmark task of `accuracy_core.py` (GSM8K
  and its dataset under `$LLM_MODELS_ROOT/datasets/`), the CI list's timeout.
  Its layout is in `verification.disagg.<test>` (derived from the checkpoint's size): on
  `devices` of one node, a context and a generation engine of half each, as
  `TestDeepSeekV4Flash` puts TP2/EP2 and TP2/EP2+ADP on four GPUs; with `nodes`,
  one engine per node, its role from `MV2FLOW_JOB_NODE_RANK`. Never hand-roll a
  launcher, a server or a transport. What the test keeps for after it (HTTP
  records, continuations, transfer logs) goes under `$MV2FLOW_GATE_ARTIFACTS`:
  the snapshot the gate runs in is pruned once it ends.
- A change outside the target is allowed where the target truly needs it (a
  runtime, executor or serving file of the tree): follow the ModelingV2 design,
  keep model-specific logic at the narrowest target or family scope that uses
  it, and make a shared runtime change the smallest general one, never a
  branch on this model. Name each such file and
  why in your report.
- A stock-path control (`--mode off`, `modeling_v2: off`) splits a target bug
  from an engine bug. A new architecture has none; say so instead of guessing.
- Report each feature as *verified* (its proof passed), *configured* (on, not
  proven) or *unsupported*. Never report configured as verified.

## Index

`references/features.md`, one section each, every section in the same order
(what; engine owns; target must honour; where in the code; tests to imitate,
with a by-hand check; how the flow proves it; blind spots):

0. Common machinery: enabling features in a spec, running one gate, reading
   engine evidence
1. Block reuse (prefix KV-cache reuse), including side state and recurrent snapshots
2. Chunked prefill
3. Disaggregated serving: what crosses the hop, transceiver, what not to build
4. KV-cache dtype: fp8, nvfp4, mixed, and KV scales
5. CUDA graphs and the overlap scheduler
6. Multimodal inputs
7. Speculative decoding
8. Attention DP, TP and EP where they meet the features above
9. Expert-parallel load balancing (EPLB)
