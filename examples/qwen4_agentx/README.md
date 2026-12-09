<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Qwen4-35B-A3B FP8: AgentX on GB300

The highest measured per-user speed was **842.75 tok/s/user on four GPUs**. The highest measured total throughput was **626,549 tok/s/GPU on one GPU**. These are different deployments and workloads. The throughput result exceeds the target of 609,304; the latency result falls short of 1,041.2 tok/s/user. Neither establishes a production quality guarantee or a global optimum.

The experiments used the [public TensorRT-LLM revision `b6155672`](https://github.com/NVIDIA/TensorRT-LLM/commit/b6155672f2fe81d47a8e239121daf13e201f6465) from [#23349](https://github.com/NVIDIA/TensorRT-LLM/pull/23349) and `Qwen/Qwen4-35B-A3B-FP8` revision `4d35041`. This directory is an example and a record of experiments. Nothing here changes the default server, and the measurements are not benchmarks of the current `main`. Independent alternatives must not be applied as a stack.

| Data or code | What it answers |
| --- | --- |
| [Serving configurations](serving/) | Which settings belonged to the measured deployments and which were diagnostic? |
| [Early candidates](early/INDEX.md) and [later latency candidates](late/README.rst) | What changed in the model, operator or test, and which baseline or external dependency is needed? |
| [Eight accepted hours](results/points.csv) | What were both coordinates, their underlying aggregate inputs and the frontier after each observation? |
| [Attempt inventory](results/attempts.csv) | Which work was attempted, including failed, withdrawn and non-scoring runs? A completed process does not imply a valid performance result. |
| [Quality by deployment](results/quality.json) and [diagnostic results](results/experiments.md) | Which natural quality suites finished, and what did an operator or integration experiment actually prove? |

## Performance frontier

![Eight measured AgentX hours: all operating points and a high-concurrency zoom. The final frontier contains points 1, 2, 4, and 8.](results/frontier.svg)

`c` is client concurrency, not the engine's maximum batch size. `x` is per-user interaction speed; `y` counts all input and output tokens per serving GPU per second. Higher is better on both axes. Rows are ordered by the end of the measurement, not by score.

| Point | GB300 configuration | c | x (tok/s/user) | y (total tok/s/GPU) | Frontier after this point |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | TP4, 64 GiB host KV per rank | 1 | 842.75 | 6,779 | 1 |
| 2 | TP1, 160 GiB host KV | 160 | 43.71 | 574,282 | 1, 2 |
| 3 | Same as 2 | 176 | 36.84 | 589,390 | 1, 2, 3 |
| 4 | Same as 2 | 128 | 51.38 | 495,308 | 1, 2, 3, 4 |
| 5 | Same as 2 | 192 | 31.92 | 574,716 | 1, 2, 3, 4 |
| 6 | Same as 2 | 184 | 32.59 | 559,781 | 1, 2, 3, 4 |
| 7 | TP1, 320 GiB host KV, fixed device KV budget | 176 | 41.13 | 606,371 | 1, 2, 4, 7 |
| 8 | Same as 7 | 180 | 42.50 | 626,549 | **1, 2, 4, 8** |

Point 7 displaced 3 at the same concurrency. Host storage, the device budget and the physical node all changed. This is not a single-variable cache speedup. Point 8 displaced 7 but not 2: if `x >= 43` is required, point 2 gives the highest measured total throughput. The new engine was not tested above c180. No interpolation between these points has been validated.

At point 8, the input cache hit rate was 93.76%; **generated-only** throughput was 6,049.52 tok/s/GPU. The campaign's total-throughput baseline was 304,652. Its per-user baseline, 520.6, came from an older single-GPU 900-second screen, not a controlled comparison with the four-GPU hour at point 1.

## Measurement contract

The reference definitions are pinned to the InferenceX [request metrics](https://github.com/SemiAnalysisAI/InferenceX/blob/e2bd14eadc46b0fc2456680cb79b127331d06635/inferencex-e2e/infx/results/agentic/request_metrics.py) and [agentic artifact scoring](https://github.com/SemiAnalysisAI/InferenceX/blob/e2bd14eadc46b0fc2456680cb79b127331d06635/inferencex-e2e/infx/results/agentic/artifacts.py).

- Trace: `semianalysisai/cc-traces-weka-062126-256k`, revision `8fecd2fc56694469f758f0afbbb6335ad3043740`. AIPerf 1.0.12, seed 42, ten registration warm-up requests per lane, excluded from scoring. Use a new service with a warm compilation cache but no inherited request KV state. A 900-second screen or a primer is not a 3,600-second formal window.
- `x = 1000 / P90(full_response_ITL_ms)`, with linear percentile interpolation over successful profiling requests with a defined ITL. `y = (sum(input_tokens) + sum(output_tokens)) / (latest_end - earliest_start in seconds) / physical_serving_GPU_count`. Cached input counts; draft tokens do not. A successful one-token response may contribute to `y` without yielding an ITL. The request span can exceed the requested 3,600-second arrival window.
- Performance uses MTP3 with a fixed **proxy** total accepted length of 2.32 taken from Qwen3.8. It is not a measured or official Qwen4 acceptance length. The force setting is server-only (decode only for disaggregation) and is **unset for quality and natural-generation diagnostics**. Runs admitting timed compilation or HTTP requests to `/metrics` anywhere in the service lifecycle were excluded.
- Each accepted point was one independent hour on an exclusive node. There was no second same-node hour for either endpoint. Public materials contain aggregate counts and original algorithms where redistributable, not raw prompts, responses, checkpoints, machine images or binary caches. Rebuild compatible dependencies and prime actual runtime shapes for a new deployment.

From the repository root, check the published numbers without a GPU, model, or network:

```sh
python3 -I examples/qwen4_agentx/verify_results.py
```

This recomputes both coordinates and every historical frontier from the aggregate data. It does not re-estimate the P90 from per-request records or reproduce GPU measurements.

To inspect candidate patches, keep the example files in this checkout and create a separate worktree at the measured revision. Run from the repository root with an unused worktree path:

```sh
git fetch https://github.com/NVIDIA/TensorRT-LLM.git b6155672f2fe81d47a8e239121daf13e201f6465
git worktree add --detach ../qwen4-measured b6155672f2fe81d47a8e239121daf13e201f6465
```

Use the chosen candidate's index for its prerequisite and applicability. For a patch documented against the clean base, `git -C ../qwen4-measured apply --check "$PATCH"` with an absolute patch path checks context without building or running anything. Do not apply a reference diff that targets a different source tree, or assume that a patch that applies is numerically correct.
