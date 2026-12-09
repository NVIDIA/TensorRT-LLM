<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Interpretation of the experimental results

## What changed an AgentX point?

Only the eight rows in [points.csv](points.csv) met the one-hour performance contract. Comparing the two c176 deployments, 5,116 requests matched by conversation, predecessor and lengths: 81 got more cached input, 5,034 got the same amount and one got less. Total throughput rose by 2.88% across the two windows. This is an observation across two deployments, not proof that increasing host KV alone caused that gain. At c180 the engine maximum batch size was still 160.

An earlier aggregate summary contained 54 windows with service telemetry access. Those scores were withdrawn, including apparent positives, and are not in the eight-point table. Independent functional or natural quality measurements were not withdrawn on that basis.

Changing warm-up coverage made otherwise invalid measurements usable. For example, the older c192 run compiled two new specializations during the timed window and was excluded. In a separate shape probe, 111 rows reached those two keys whereas 112 did not. That probe does not establish the actual row count in the excluded run. Restoring the full set of compiled shapes is a measurement requirement, not a kernel speedup.

## What did not become an AgentX point?

| Workload and hardware | Change and evidence | Limit on interpretation |
| --- | --- | --- |
| Small-row MoE, one GB300, TP1, FP8, `M=1,4`, `H=2048`, top 8 of 256 experts, intermediate 512 | Kept the production expert runner and fused top-k, input quantization and selected expert weight prefetch. Across 16 cases, 81,920 BF16 output words, 81,920 FP8 input codes and 640 FP32 scale words matched bitwise. Median paired savings per routed call were **4.401 µs** at M=1 and **1.703 µs** at M=4; six of six timing groups won at each shape. | Real weights, synthetic hidden inputs. Device operator timing, not HBM traffic, whole-step or per-user speed. |
| Same frontend in a full natural MTP3 model on one GB300 | The decode graph executed it on all eight observed replays: two M=1 and 39 M=4 calls per replay. The controls did not execute it. All arms retained 43 production finalizations per replay. Input/output digests and work counters agreed cross-arm at all ten request positions. | Within each arm, repeated requests after conversation reuse did not represent identical work. The candidate's device KV budget also differed by 1,782,579 bytes. No matched caller timing or speedup was accepted. |
| Resident expert arithmetic, TP1, M=1 and M=4 | Combining expert stages changed BF16 outputs. Slot order and final slot accumulation were not the source of the discrepancy. Even the closest arithmetic variant differed in **8,549 / 81,920** words. | Not timed. This is a numerical counterexample, not a claim that the implementation is slower. |
| TP4 sparse-attention metadata on constructed 1,024 / 79,760 / 169,255 token prefixes; 256 natural output tokens each | The QSA-only change reduced the first-to-last growth interval per token by **2.26% / 1.97% / 2.45%** in paired controls. The QSA + GDN combination passed the short and middle regimes, not the long one. | Neither the interval nor the workload is AgentX full-response ITL P90. The changes did not produce an accepted formal latency point. |
| Stateful prefill/decode disaggregation and same-GPU MPS | All 14 targeted handoffs passed transfer checks. In the c1 MPS delivery test, **0 / 4** batches beat both controls on the delivery interval. At c16 the metrics did not agree on a winner. | Functional handoff does not establish throughput capacity. Count every physical serving GPU once. No accepted P/D or MPS formal point. |
| Greedy draft head, CPU reference, BF16 weight `[248320, 2048]`, eight embedding proxies and an all-tied input | A group-norm bound reduced logical weight reads to **52.01–52.99%** of the original on the eight proxies. For all ties the scheme needed **151.95%**. The coarse copy itself required 528,424,960 bytes. | CPU argmax/tie checks only. No production hidden-state distribution, probability-equivalence check, measured GPU traffic or GPU time. |

## Why the latency target remains open

The TP4 hour contained 166 requests whose streaming overlapped another request and 855 without overlap. In a fixed-trace counterfactual, even assigning zero ITL to all 166 overlapping requests leaves `x` at **952.40 tok/s/user**, below 1,041.2. This is not a measured MPS speed or an upper bound for different requests, schedules or deployments.

A separate single-GPU resource model at a 65,536-token context implies 12.274 GB per step or 1.534 ms at the assumed 8 TB/s peak HBM bandwidth. A stock single-GPU graph measured at a different, 79,760-token constructed prefix showed median first-kernel onset spacing of 3.876 and 3.872 ms in its two control arms. The corresponding graph-internal gaps not covered by graph kernels were 12.54 and 12.21 µs. These are different workloads and different observables. Subtracting them does not identify recoverable time or explain the TP4 user P90.

## Quality is a separate measurement

The low-latency deployment had GSM8K **1,285/1,319 (97.42%)** and GPQA-Diamond **682/792 (86.11%)**. For MMMU, one normal, non-truncated stop had no final answer; **1,483/1,800** is descriptive, not a strict pass. The high-throughput c180 deployment produced **no samples** on any of the three suites. Results from the older 160 GiB or uncapped 320 GiB configurations do not transfer to it. See [quality.json](quality.json) for the actual evaluated configurations. No non-inferiority margin was set.

[attempts.csv](attempts.csv) covers all 155 recorded execution attempts, including one not submitted. `lifecycle` is the execution state, not scientific acceptance. A blank `formal_point` means no accepted AgentX hour; it does **not** mean zero throughput or failure of the experiment's own objective. CPU-only studies without an execution attempt are discussed here or in the candidate indexes. The public IDs are local to this table, not site or scheduler IDs. The two CSVs are supplied under the Apache-2.0 license.
