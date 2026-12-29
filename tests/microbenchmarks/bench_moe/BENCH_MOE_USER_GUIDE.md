<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# bench_moe User Guide

`bench_moe` is the TensorRT-LLM MoE microbenchmark under
`tests/microbenchmarks/bench_moe`. It times `ConfigurableMoE.forward` directly
with synthetic inputs, so you can search a user-defined configuration space and
find the best MoE setup for a fixed model shape and token workload. The search
space can cover backends, communication methods, parallel layouts, routing
shapes, and CUDA Graph settings without loading a HuggingFace checkpoint.
Advanced users can also control source-to-target communication volume and hot
workloads on each local expert. Current kernel analysis records CUDA kernel
statistics and raw samples when CUPTI is available; a planned per-forward
breakdown mode will make the time spent by each kernel in every MoE forward pass
directly visible.

The preferred invocation style is:

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} python3 -m bench_moe ...
```

When running from a script that already exports `PYTHONPATH` with
`$PWD/tests/microbenchmarks`, use `python3 -m bench_moe ...` directly.

## Quick Model

1. Choose the workload.

   Pick a built-in `--model` or pass explicit shape fields, then set the token
   workload with `--balanced_total_num_tokens`. For source-rank skew, use
   `--per_rank_num_tokens`.

2. Choose the search space.

   Use `--search backend`, `--search comm`, `--search parallel`, or
   combinations such as `--search backend comm`. Multi-value `--backend`,
   `--comm_method`, and `--parallel_mode` flags implicitly enable the matching
   search axis. Use `--max_configs` or `--time_budget_minutes` when the
   Cartesian product is too large.

3. Inspect winners and skips.

   The JSON report contains `rankings` grouped by `(num_tokens, parallel_mode)`.
   Unsupported or pruned candidates are emitted as `status="skipped"` with a
   `skip_reason`.

## Launch Rules

For single-rank sanity checks:

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} python3 -m bench_moe \
  --world_size 1 \
  --model deepseek_v4_flash \
  --backend CUTLASS \
  --balanced_total_num_tokens 8 \
  --no_cuda_graph \
  --analysis none
```

For multi-rank runs, prefer an external launcher:

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  ...
```

`--world_size` must match the number of ranks started by external `mpirun` or
`srun`. Avoid bare `python3 -m bench_moe --world_size N` on OCI / Slurm / Pyxis
systems because that path uses `MPI.COMM_SELF.Spawn`, which is commonly disabled
there. `--word_size` is a typo; the valid option is `--world_size`.

Do not wrap `bench_moe` with `trtllm-llmapi-launch`. That launcher runs the user
command on rank 0 and starts MGMN workers on the other ranks, which is correct
for LLM API / serving workloads but not for `bench_moe`. `bench_moe` requires
every MPI rank to execute the benchmark worker.

## Common Cases

### Case A: single-GPU sanity check

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} python3 -m bench_moe \
  --world_size 1 \
  --model deepseek_v4_flash \
  --backend CUTLASS \
  --balanced_total_num_tokens 8 \
  --no_cuda_graph \
  --analysis none
```

Use this to validate imports, CUDA availability, backend construction, and basic
timing.

### Case B: 4-GPU DEP, search all backends

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  --parallel_mode DEP \
  --model deepseek_v3 \
  --search backend \
  --balanced_total_num_tokens 64 128 256 512 \
  --output_file out/deepseek_v3_backend_search.json
```

`--search backend` without `--backend` expands to all backends. `--backend ALL`
is equivalent.

### Case C: fixed backend, search forced communication methods

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  --model deepseek_v3 \
  --parallel_mode DEP \
  --backend TRTLLM \
  --search comm \
  --balanced_total_num_tokens 256 \
  --output_file out/deepseek_v3_comm_search.json
```

`--search comm` compares concrete forced communication strategies. It
intentionally excludes `AUTO`, because `AUTO` is an alias resolved by
TensorRT-LLM at runtime. To measure `AUTO`, run a separate single-candidate case
with `--comm_method AUTO`.

### Case D: search backend and forced communication together

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  --model deepseek_v3 \
  --parallel_mode DEP \
  --search backend comm \
  --balanced_total_num_tokens 64 128 256 \
  --output_file out/deepseek_v3_backend_comm_full.json
```

To limit the Cartesian product, pass subsets such as:

```bash
--backend CUTLASS DEEPGEMM --comm_method NVLINK_ONE_SIDED DEEPEP
```

### Case E: receiver hotspot

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  --parallel_mode DEP \
  --model deepseek_v3 \
  --backend TRTLLM \
  --balanced_total_num_tokens 256 \
  --comm_pattern receiver_hotspot,hotness=0.75,rank=0 \
  --output_file out/recv_hotspot.json
```

This sends 75% of selected slots to rank 0 and studies receiver-side pressure.

### Case F: source-rank token skew

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  --model deepseek_v3 \
  --parallel_mode DEP \
  --backend TRTLLM \
  --per_rank_num_tokens 128 128 512 128 \
  --routing_dump_matrix \
  --output_file out/per_rank_skew.json
```

Use this to study max tokens per rank, padding, workspace use, and chunking when
one source rank has many more tokens.

### Case G: local-only communication baseline

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  --model deepseek_v3 \
  --parallel_mode DEP \
  --backend TRTLLM \
  --balanced_total_num_tokens 256 \
  --routing_mode forced \
  --comm_pattern local_only \
  --routing_dump_matrix \
  --output_file out/local_only_forced.json
```

This forces every selected slot to stay on its source rank. It estimates the
near-zero cross-rank traffic lower bound, but it is a supplied-topk path and is
not directly equivalent to native fused routing.

### Case H: routing pattern file for arbitrary trace shapes

Use `--routing_pattern_file` when a trace shape cannot be represented by the
built-in `--comm_pattern` / `--expert_pattern` templates. Production routing is
often irregular: different source ranks may prefer different target ranks, and
each target rank may have a different local-expert hotspot. The CLI templates
are intentionally compact and mostly symmetric; a pattern file is the escape
hatch for exact trace replay.

```json
{
  "ep_size": 4,
  "experts_per_rank": 4,
  "slot_dispatch_matrix": [
    [5, 0, 1, 2],
    [1, 5, 1, 1],
    [0, 2, 4, 2],
    [2, 1, 1, 4]
  ],
  "expert_histogram": [
    [5, 1, 1, 1],
    [0, 6, 1, 1],
    [0, 0, 7, 0],
    [2, 2, 1, 4]
  ]
}
```

`slot_dispatch_matrix[src][dst]` is the number of selected slots sent from
source rank `src` to target rank `dst`. Each row sum must equal
`per_rank_num_tokens[src] * top_k`. `expert_histogram[dst][local_expert]`
describes how the slots received by target rank `dst` are distributed across
its local experts.

Key invariants:

- `slot_dispatch_matrix` has shape `[ep_size][ep_size]`. Each cell counts slots,
  where one `(token, selected_expert)` pair is one slot.
- `sum(slot_dispatch_matrix[src]) == per_rank_num_tokens[src] * top_k` for every
  source rank. The benchmark validates this during parsing.
- `sum(expert_histogram) == sum(per_rank_num_tokens) * top_k`. The benchmark
  also validates this global total.
- For an exact realization, each `expert_histogram[dst]` row sum should match
  the corresponding dispatch column sum. If the row sum does not match, the
  materializer treats the row as weights and `routing_control.actual` may report
  `max_abs_slot_error > 0`.

In the example above, `slot_dispatch_matrix[0] = [5, 0, 1, 2]` means source rank
0 sends five slots to itself, none to rank 1, one to rank 2, and two to rank 3.
`expert_histogram[2] = [0, 0, 7, 0]` is an extreme compute hotspot: all slots
received by target rank 2 land on local expert 2.

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  --parallel_mode DEP \
  --num_experts 16 \
  --top_k 2 \
  --hidden_size 1024 \
  --intermediate_size 4096 \
  --quant FP8 \
  --routing_method RENORMALIZE \
  --backend CUTLASS \
  --balanced_total_num_tokens 16 \
  --routing_mode forced \
  --routing_pattern_file advanced_routing_pattern.json \
  --routing_dump_matrix \
  --output_file out/advanced_routing_pattern.json
```

To verify the run, compare `routing_control.actual.observed_slot_dispatch_matrix`
and `routing_control.actual.observed_expert_histogram` in the output JSON with
the matrices in the input file. In `--routing_mode forced`, the supplied-topk
path should reproduce them exactly. In `--routing_mode native`, check
`routing_realization.status`, `max_abs_slot_error`, and `max_relative_slot_error`
to see how closely the model-native routing path matched the requested shape.

### Case I: JSON config for a dashboard sweep

```json
{
  "model": "deepseek_v3",
  "workload": {
    "balanced_total_num_tokens": [64, 128, 256, 512],
    "routing_control": {
      "comm_pattern": "receiver_hotspot,hotness=0.75,rank=0",
      "expert_pattern": "balanced",
      "routing_dump_matrix": false,
      "seed": 42
    }
  },
  "search": {
    "backend": ["CUTLASS", "TRTLLM", "DEEPGEMM"],
    "parallel_mode": ["DEP", "TEP"],
    "comm_method": ["NVLINK_ONE_SIDED", "DEEPEP"]
  },
  "analysis": ["kernels"],
  "output_file": "out/deepseek_v3_dashboard.json"
}
```

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  --config_file configs/deepseek_v3_dashboard.json
```

The config file is useful when sharing a fixed customer or dashboard sweep. Its
`search` block accepts `backend`, `parallel_mode`, and `comm_method`; multi-value
lists enable the matching search axis. Other runtime knobs belong at top level
or under `workload` / `routing_control`. If the same field is set in the config
and on the CLI, the explicit CLI value wins.

### Case J: 2-node Slurm, world_size 8

This form starts eight ranks across two nodes, four GPUs per node. Use it as the
benchmark command inside your own Slurm allocation or batch script. The
environment should already have TensorRT-LLM installed and should run from the
repository root. Do not use internal spawn, and do not wrap the benchmark with
`trtllm-llmapi-launch`.

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
srun --mpi=pmix --nodes=2 --ntasks=8 --ntasks-per-node=4 --gres=gpu:4 \
  python3 -m bench_moe \
  --world_size 8 \
  --model deepseek_v4_flash \
  --quant W4A8_MXFP4_MXFP8 \
  --balanced_total_num_tokens 1024 \
  --backend MEGAMOE_DEEPGEMM \
  --parallel_mode DEP \
  --comm_method AUTO \
  --warmup 1 \
  --iters 2 \
  --analysis none \
  --comm_pattern balanced_alltoall \
  --expert_pattern balanced \
  --per_candidate_timeout_s 120 \
  --checkpoint_every 0 \
  --output_file out/deepseek_v4_flash_w8.json
```

## Search Spaces

`--search` controls which runtime axes are expanded. The benchmark first builds
a Cartesian product, then filters candidates through backend capability checks,
parallel mapping checks, and forced-communication validity checks.

| `--search` | Expanded axes | Common use |
|---|---|---|
| `none` | No expansion; run only the base config. | Single-candidate sanity or rerun. |
| `backend` | Backends. If `--backend` is omitted, all backends are searched. | Find the fastest backend. |
| `comm` | Forced communication methods: `NVLINK_ONE_SIDED`, `NVLINK_TWO_SIDED`, `DEEPEP`, `DEEPEPLOWLATENCY`, and `ALLGATHER`. `AUTO` is filtered out. | Compare concrete communication strategies. |
| `backend comm` | Backend x forced-communication product; other axes use the base config. | Most common combined search. |
| `parallel` | Parallel layouts: `DEP`, `TEP`, `DTP`, `TTP` plus the even-split hybrids for the current `world_size`, or a subset. Other `(D\|T)TP<k>EP<m>` grids must be listed explicitly on `--parallel_mode`. | Compare EP/TP layout effects. |
| `full` | Backend, parallel layout, communication, and CUDA Graph on/off. | Full runtime sweep; can be large. |

Passing more than one value to `--backend`, `--comm_method`, or
`--parallel_mode` automatically enables that search axis. `--comm_method AUTO`
is valid for a single candidate, but it is not part of a communication sweep.

Use `--max_configs N` to keep only the first `N` valid candidates after pruning.
Use `--time_budget_minutes M` to stop launching new candidates after a wall-clock
deadline. The currently running candidate is not interrupted.

Recommended search patterns:

| Question | Command pattern |
|---|---|
| Which backend is fastest? | `--search backend` |
| Which forced communication strategy is fastest under one backend? | `--backend TRTLLM --search comm` |
| Which backend x communication pair wins? | `--search backend comm` |
| Compare only a backend subset. | `--backend CUTLASS DEEPGEMM` |
| Compare only a communication subset. | `--comm_method NVLINK_ONE_SIDED DEEPEP` |
| Check whether parallel layout dominates. | `--search parallel --backend TRTLLM` or `--parallel_mode DEP TEP` |
| Keep a customer sweep small. | List allowed values explicitly in CLI or in the config-file `search` block. |

Prefer space-separated search axes, for example `--search backend comm parallel`.
Comma-separated spelling such as `--search backend,comm` also parses, but the
space-separated form is consistent with other multi-value options such as
`--balanced_total_num_tokens 64 128 256`.

## Workload and Routing Shapes

Workload has two layers: token count controls how many tokens enter MoE, while
routing control shapes how selected experts are distributed across ranks and
local experts. Without routing-control flags, the default is
`native + balanced_alltoall + balanced`.

Routing control is useful when you need to reproduce a trace shape, stress a
specific communication path, or isolate expert-hotspot behavior without changing
the model definition. It can either keep model-native routing (`native`) or
materialize supplied top-k inputs (`forced`) for exact control experiments.

| Option | Meaning |
|---|---|
| `--balanced_total_num_tokens` | Global token counts to sweep. Tokens are distributed as evenly as possible across ranks. |
| `--per_rank_num_tokens` | Explicit token count per rank. Length must equal `world_size`; mutually exclusive with `--balanced_total_num_tokens`. |
| `--comm_pattern` | Source-to-target slot traffic shape. Examples: `balanced_alltoall`, `receiver_hotspot`, `pair_hotspot`, `local_only`, `ring`, `random`. |
| `--expert_pattern` | Local expert distribution on each target rank. Examples: `balanced`, `hotspot,hotness=0.5`, `hotspot,active_experts=2`, `powerlaw,alpha=0.8`, `random`. |
| `--routing_pattern_file` | JSON file that fixes both dispatch and expert matrices. |
| `--routing_mode native` | Keep model-native logits/fused routing while projecting toward the requested shape. |
| `--routing_mode forced` | Supply top-k ids/scales directly for exact control experiments. |
| `--enable_perfect_router` | Opt into the lower-level MoE perfect-router override. Normal routing-control cases leave it off and use `bench_moe`-projected logits. |

### Comm Patterns

`--comm_pattern` controls source-rank to target-rank slot traffic. One slot is
one `(token, selected_expert)` pair.

| Pattern | Meaning | Example |
|---|---|---|
| `balanced_alltoall` | Each source rank sends selected slots as evenly as possible to all target ranks. This is the default fair baseline. | `--comm_pattern balanced_alltoall` |
| `receiver_hotspot` | Each source row sends a chosen fraction of slots to one target rank. Useful for receiver-side bandwidth and queueing stress. | `--comm_pattern receiver_hotspot,hotness=0.75,rank=0` |
| `pair_hotspot` | Only one source-to-target pair becomes hot. Useful for peer-link hotspots. | `--comm_pattern pair_hotspot,hotness=0.5,src=0,dst=1` |
| `local_only` | All slots stay on their source rank. Useful as a near-zero cross-rank communication baseline. | `--routing_mode forced --comm_pattern local_only` |
| `ring` | Source rank `i` sends to `(i + 1) % ep_size`. Useful for structured peer traffic. | `--routing_mode forced --comm_pattern ring` |
| `random` | Generate deterministic pseudo-random dispatch with `--routing_seed`. | `--comm_pattern random --routing_seed 42` |

### Expert Patterns

`--expert_pattern` controls how received slots are distributed over the local
experts of each target rank.

| Pattern | Meaning | Example |
|---|---|---|
| `balanced` | Slots are approximately balanced across local experts. | `--expert_pattern balanced` |
| `hotspot,hotness=...` | A chosen fraction of slots goes to one local expert on each target rank. | `--expert_pattern hotspot,hotness=0.5` |
| `hotspot,active_experts=...` | Only a chosen number of local experts receive all slots. | `--expert_pattern hotspot,active_experts=2` |
| `powerlaw,alpha=...` | Slots follow a Zipf-style power law over hotness ranks `i=0,1,...` (rank 0 = hottest): `p_i = (i+1)^-alpha / sum_j (j+1)^-alpha`. This ranking is then shuffled onto local expert ids with a seeded RNG controlled by `--routing_seed`, so the hottest rank is not pinned to expert id 0. `alpha` defaults to `0.8`; higher `alpha` concentrates more slots on fewer experts. | `--expert_pattern powerlaw,alpha=0.8` |
| `random` | Generate deterministic pseudo-random local expert histograms with `--routing_seed`. | `--expert_pattern random --routing_seed 42` |

Common routing-control combinations:

| Goal | Flags |
|---|---|
| Fair baseline | `--comm_pattern balanced_alltoall --expert_pattern balanced` |
| Receiver hotspot | `--comm_pattern receiver_hotspot,hotness=0.75,rank=0` |
| Pair hotspot | `--comm_pattern pair_hotspot,hotness=0.5,src=0,dst=1` |
| Local-only baseline | `--routing_mode forced --comm_pattern local_only` |
| Reject inexact native projection | `--routing_mode native --projection_policy reject --comm_pattern local_only` |

### Native, Forced, and Projection Policy

| Mode | Best for | Caveat |
|---|---|---|
| `--routing_mode native` | Keep model-native logits and fused routing while pushing routing toward the requested shape. | Some routing methods cannot exactly express a requested shape. The result may be `projected` or `rejected`. |
| `--routing_mode forced` | Exact top-k id/scale control for dispatch matrices, expert hotspots, and trace replay. | It bypasses fused scoring. Use it for controlled experiments, not as a direct equivalent of native fused routing. |

`--projection_policy` only applies to `native` mode. With `project`, the
benchmark runs the closest valid projection and records the deviation in
`routing_realization`. With `reject`, the candidate is skipped if the requested
shape cannot be represented exactly.

Routing-method projection capability:

| Routing method | Capability | Notes |
|---|---|---|
| Default | `exact_ids` | Expert ids can be exact; scales come from softmax. |
| Renormalize / RenormalizeNaive | `exact` | Expert ids and scales can be controlled exactly. |
| SigmoidRenorm | `exact_ids` | Expert ids can be exact; scales are limited by sigmoid behavior. |
| Llama4 | `top1_exact` | Only top-1 is exact; `top_k > 1` may project. |
| MiniMax2 | `exact_with_zero_bias` | Exact ids when score-correction bias is zero. |
| MiniMax3 | `exact_ids` | Exact ids with zero synthetic correction bias; weights follow native routing. |
| MuseSparkOpen | `exact_ids` | Exact ids with zero synthetic correction bias; weights follow native routing. |
| DeepSeekV3 | `projected_or_exact` | `n_group` / `topk_group` constraints can force projection. |
| DeepSeekV4 | `exact_ids` | Exact ids with zero synthetic correction bias; weights follow native routing. |
| SparseMixer | `unsupported` | Current routing-control projection treats it as projected. |

`--enable_perfect_router` is normally not needed for routing-control experiments:

| Routing mode | Pattern | Perfect router |
|---|---|---|
| `native` | `balanced_alltoall + balanced` | May be enabled for the lower-level perfect-router baseline. |
| `native` | Any custom comm or expert pattern | Keep off to avoid conflicting with projection. |
| `forced` | Any pattern | Keep off; the supplied-topk path already owns the routing inputs. |

`routing_control.actual.observation_source` records where the observed matrices
come from:

| Value | When | Meaning |
|---|---|---|
| `plan_exact` | `forced` mode | The benchmark patches the kernel inputs to consume the materialized plan, so observed == plan by construction. |
| `plan_simulation` | `native` mode | The matrices are deterministic re-materializations of the requested plan, not a runtime capture of the kernel's final selected experts. |

`max_abs_slot_error` / `max_relative_slot_error` compare the observed matrix
with the requested plan, so they are only published under `plan_exact`, where
the kernel really consumes that plan. Under `plan_simulation` they are `null`,
because comparing a re-materialized plan with itself would always yield `0` and
read as "the projection was perfect" even for a request the routing method could
not realize. In native mode, judge a run by `routing_realization.status`
instead (`exact` means the projected logits drive the kernel to the plan), and
treat a `null` error as "not measured", not as "no error".

Grouped routing methods (DeepSeek-V3 style `noaux_tc`) constrain each token to
at most `topk_group` expert groups. The materializer packs the requested plan
to respect that constraint. The per-expert slot counts are always preserved
exactly: a balanced plan stays balanced and a hotspot plan stays a hotspot;
the packing only changes which experts share a token row.

If the requested histogram cannot be packed within `topk_group` groups, packing
falls back to column-major. `routing_realization.status` is then decided by the
ids the fallback actually produced: it stays `exact` when those rows happen to
respect the constraint anyway (typical at small token counts), and becomes
`projected` when they do not.

## Reading Outputs

Rank 0 prints the benchmark header and result rows to stdout. With
`--output_file`, the full payload is written to JSON. By default the benchmark
also writes an Excel workbook next to the JSON.

The top-level JSON has this shape:

```json
{
  "benchmark": "bench_moe",
  "environment": {},
  "model": {},
  "search": {},
  "base_config": {},
  "results": [],
  "rankings": []
}
```

Start with `rankings` when you only need the winner:

```json
{
  "num_tokens": 256,
  "parallel_mode": "DEP",
  "best": {
    "backend": "TRTLLM",
    "requested_backend": "TRTLLM",
    "comm_method": "NVLinkOneSided",
    "cuda_graph": true,
    "score_ms": 0.8502,
    "status": "success"
  },
  "ranking": []
}
```

`best` is the lowest-scoring successful candidate in the same
`(num_tokens, parallel_mode)` group. Skipped and failed candidates remain in
`ranking`, so a sweep can explain both "what won" and "why other candidates did
not run."

| Field or sheet | Meaning |
|---|---|
| `rankings` | Best candidates grouped by `(num_tokens, parallel_mode)`. |
| `workload` | Token settings, per-rank token list, and routing-control request. |
| `requested_config` | User-requested or search-expanded candidate configuration. |
| `actual_config` | Backend, communication method, scheduler, EP/TP layout, chunk count, and `epilogue_activation` (`swiglu`, `swiglu_bias`, `situ`, `relu2`, or `relu2_tanh`) that actually ran. |
| `status` / `skip_reason` | Candidate outcome and the reason for pruning, skipping, timeout, or failure. |
| `latency_ms.score` | Ranking score based on slowest-rank latency with robust outlier handling. |
| `latency_ms.raw_score` | Unfiltered slowest-rank mean. |
| `latency_ms.iter_max_stats` | Mean, median, p90, min, max, and stdev over per-iteration slowest-rank latency. |
| `latency_ms.iter_max_outliers` | Outliers detected by robust scoring, including index, value, center, and modified z-score. |
| `kernel_breakdown` | CUDA kernel-name statistics when `--analysis kernels` succeeds and `--nsys` is off (`--nsys` disables CUPTI collection). |
| `raw_data.forward_times_ms` | Per-rank forward latency samples for every timed iteration. |
| `raw_data.kernel_times_ms` | Per-rank per-kernel samples when CUPTI collection succeeds. |
| `routing_control` | Requested routing shape and observed/planned routing shape. |
| `all_results` | Excel sheet with one row per candidate. |
| `best_by_workload` | Excel sheet with winners per workload. |
| `status_summary` | Excel sheet with skip/failure aggregation. |

Excel workbook sheets:

| Sheet | Contents | Typical use |
|---|---|---|
| `all_results` | One row per candidate, including requested/actual config, score, raw score, outlier count, kernel count, and routing summary. | Sort, filter, and compare candidates quickly. |
| `best_by_workload` | One winner per `(num_tokens, parallel_mode)` group. | Find winners without reading nested JSON. |
| `status_summary` | Aggregated counts by token, backend, communication method, status, and skip reason. | Check whether a sweep was mostly pruned or failed. |
| `kernel_breakdown` | One row per `(candidate, category, kernel_name, rank)` with mean, median, p90, min, max, and stdev. | Inspect real CUDA kernel-name statistics per rank. |
| `raw_data` | One row per raw sample. `record_type=forward` stores per-forward samples; `record_type=kernel` stores per-kernel samples. | Investigate outliers and build custom plots. |
| `workload_<num_tokens>` | Candidate rows split by workload. | Local analysis for a single token count. |

Raw data boundary: `raw_data.forward_times_ms` is always recorded for successful
timed candidates. `raw_data.kernel_times_ms` is present only when
`--analysis kernels` is enabled and CUPTI/profiler collection succeeds. Older
JSON files that did not save raw data cannot be retroactively expanded into raw
per-iteration samples.

`routing_control.actual` is the main place to inspect routing-control quality:

```json
{
  "routing_path": "logits_projected",
  "routing_realization": {
    "status": "projected",
    "reason": "DeepSeekV3 grouped routing: row needs experts in 8 groups but topk_group=4",
    "max_abs_slot_error": null,
    "max_relative_slot_error": null
  },
  "enable_perfect_router": false,
  "effective_src_axis": "dp_rank",
  "max_num_tokens_per_rank": 256,
  "num_chunks_observed": 1,
  "use_dp_padding": false,
  "observation_source": "plan_simulation",
  "observed_dispatch_matrix_summary": {
    "row_sums": [2048, 2048, 2048, 2048],
    "col_sums": [2048, 2048, 2048, 2048],
    "off_diagonal_ratio": 0.75,
    "max_abs_slot_error": null,
    "matrix_dump_path": null
  },
  "observed_expert_histogram_summary": { "min": 30, "max": 34, "active_experts": 256 },
  "selected_scales": { "distribution": "uniform", "dtype": "torch.float32", "seed": 0 },
  "warnings": ["observed_* fields are derived from RoutingPlan re-materialisation, ..."]
}
```

`routing_path` can be `logits_native`, `logits_projected`,
`supplied_topk_apply`, or `supplied_topk_run_moe`. `routing_realization.status`
can be `exact`, `projected`, `rejected`, or `forced_exact`. The
`max_abs_slot_error` fields are `null` when `observation_source` is
`plan_simulation` (see above). With `--routing_dump_matrix`, the row also
includes full requested and observed dispatch/expert matrices.

## Pitfalls and Limitations

| Symptom | Cause / fix |
|---|---|
| `Custom shapes ... AUTO has no safe default` | Custom shapes must explicitly set `--routing_method`. |
| Forced communication candidate is skipped | Some communication methods do not make sense for non-DP layouts, MoE TP, or `world_size=1`. |
| `routing_realization.status="projected"` | The routing method cannot exactly express the requested shape, so the expert load is NOT the requested pattern. `max_abs_slot_error` is `null` here (see `observation_source`); it is only reported in `forced` mode. |
| `routing_realization.status="rejected"` | `--projection_policy reject` was used with an inexact native-routing request. The skipped row still keeps routing-control context. |
| Forced mode under TEP is not directly comparable with native | `forced` supplies top-k inputs and skips fused scoring; use it for controlled execution-path experiments. |
| Routing pattern file row-sum error | Each dispatch row must equal `per_rank_num_tokens[src] * top_k`, and `ep_size` must match runtime EP size. |
| Routing pattern file conflicts with comm/expert pattern | `--routing_pattern_file` already fixes both dispatch and expert matrices; do not combine it with non-default `--comm_pattern` or `--expert_pattern`. |
| `per_rank_num_tokens` length error | The list length must equal `world_size`; it is mutually exclusive with `--balanced_total_num_tokens`. |
| `phase_times_ms` is empty | Scheduler-side phase markers are not implemented yet; use latency and kernel breakdown. |
| Backend appears as skipped | Backend `can_implement()`, mapping, or communication capability gates rejected the candidate. Read `skip_reason`. |
| CUDA Graph timing has no kernel breakdown | CUPTI must initialize before CUDA context creation. If that fails, breakdown is unavailable. |
| `--analysis kernels` produced no kernel breakdown | `--nsys` disables CUPTI collection (CUPTI and Nsight Systems cannot trace the same process), so the two are mutually exclusive in practice. Drop `--nsys` to get `kernel_breakdown`, or keep it and read kernel statistics from the `.nsys-rep` instead. Latency measurement is unaffected either way. |
| Excel `raw_data` sheet only has headers | The JSON may come from an older run without raw data, or the run had no successful candidate. Rerun with current code to capture raw samples. |
| `--search comm` does not include `AUTO` | This is intentional: `AUTO` is a runtime alias, not a concrete forced strategy. Run a separate base case with `--comm_method AUTO` when you need that number. |
| Bare `python3 -m bench_moe --world_size 4` hangs or reports `MPI_ERR_SPAWN` | This path calls `MPI.COMM_SELF.Spawn`. Many Slurm/Pyxis systems disable MPI dynamic spawn. Use external `mpirun` or `srun --mpi=pmix`. |
| `trtllm-llmapi-launch` times out with `bench_moe` | That launcher runs the user process on rank 0 and MGMN workers on other ranks. `bench_moe` requires every rank to run the benchmark worker. |
| `--word_size` does not work | The correct option is `--world_size`. |

## Built-in Model Presets

| Model | Experts | `top_k` | Hidden | Intermediate | Default quant | Default routing |
|---|---:|---:|---:|---:|---|---|
| `deepseek_v2_lite` | 64 | 6 | 2048 | 1408 | `FP8_BLOCK_SCALES` | `DEEPSEEK_V3` |
| `deepseek_v3` | 256 | 8 | 7168 | 2048 | `FP8_BLOCK_SCALES` | `DEEPSEEK_V3` |
| `deepseek_r1` | 256 | 8 | 7168 | 2048 | `FP8_BLOCK_SCALES` | `DEEPSEEK_V3` |
| `kimi_k2` | 384 | 8 | 7168 | 2048 | `FP8_BLOCK_SCALES` | `DEEPSEEK_V3` |
| `kimi_k3` | 896 | 16 | 3584 † | 3072 | pass `--quant` | `DEEPSEEK_V3` |
| `inkling_2_small` | 384 | 8 | 4608 | 2304 | pass `--quant` | `DEEPSEEK_V3` |
| `kimi_k3_1_pro` | 896 | 16 | 3584 † | 3072 | pass `--quant` | `DEEPSEEK_V3` |
| `glm_5_3_flash` | 288 | 8 | 4096 | 2048 | pass `--quant` | `DEEPSEEK_V3` |
| `minimax_m3_1_flash` | 128 | 4 | 6144 | 3072 | pass `--quant` | `MINIMAX_M3` |
| `glm_5_3` | 256 | 8 | 6144 | 2048 | pass `--quant` | `DEEPSEEK_V3` |
| `muse_spark_open` | 256 | 8 | 4096 † | 4096 | pass `--quant` | `MUSE_SPARK_OPEN` |
| `mistral_large_4` | 128 | 4 | 6144 | 6144 | pass `--quant` | `RENORMALIZE` |
| `mistral_5_flash` | 512 | 10 | 1536 † | 7168 | `NVFP4` | `MISTRAL_5_FLASH` |
| `reflection_beam` | 256 | 8 | 5120 | 2560 | pass `--quant` | `DEEPSEEK_V3` |
| `glm_5` | 256 | 8 | 6144 | 2048 | pass `--quant` | `DEEPSEEK_V3` |
| `deepseek_v4_pro` | 384 | 6 | 7168 | 3072 | pass `--quant` | `RENORMALIZE` |
| `deepseek_v4_flash` | 256 | 6 | 4096 | 2048 | pass `--quant` | `RENORMALIZE` |
| `deepseek_v4_1_flash` | 384 | 6 | 5120 | 2304 | pass `--quant` | `DEEPSEEK_V4` |
| `ergo` | 256 | 8 | 8192 | 4096 | `NVFP4` | `ERGO` |
| `qwen3_8` | 512 | 10 | 8192 | 2048 | pass `--quant` | `RENORMALIZE` |
| `qwen4_35b_a3b` | 256 | 8 | 2048 | 512 | pass `--quant` | `RENORMALIZE` |
| `gpt_oss_120b` | 128 | 4 | 2880 | 2880 | `W4A8_MXFP4_MXFP8` | `RENORMALIZE` |

† **Latent / pooled MoE.** Some models project tokens down to a smaller latent
or pooled width before dispatch and back up after combine, so the routed experts
never see the model's `hidden_size`. For those, `Hidden` is the expert input
width — that is what both the expert GEMMs and the all-to-all payload actually
run at. The outer
down/up projections sit outside the MoE layer and are not benchmarked.

`qwen4_35b_a3b` measures the routed SwiGLU experts only. The checkpoint also has
a separate gated shared expert. [Qwen4-35B-A3B configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)

`deepseek_v4_1_flash` uses the learned sqrt-softplus gate with zero synthetic
score-correction bias, routed scaling factor 1.5, and SwiGLU clamp 10. It benchmarks
the routed-expert branch; the checkpoint's separate shared expert, vision encoder,
and DSpark draft experts are outside this preset.

`inkling_2_small` uses FP32 sigmoid routing with a single expert group,
normalized top-8 weights scaled by 8, and SiTU gate/linear softcaps 4/25.
The routed-expert width is 4608. The benchmark records the actual epilogue;
backend/quantization paths without SiTU retain the existing SwiGLU proxy.
The explicit `--quant` selects the module's quantization; it does not reproduce
the checkpoint's mixed layer precisions or checkpoint-specific quantization recipe.

`kimi_k3_1_pro` uses FP32 sigmoid routing, the checkpoint's latent routed-expert width 3584, and
SiTU gate/linear softcaps 4/25. The benchmark records the actual epilogue;
backend/quantization paths without SiTU retain the existing SwiGLU proxy.
Its routed-expert geometry and SiTU parameters match `kimi_k3`.
Latent projections, outer normalization, and the separate shared expert are
outside this routed-expert preset.

`glm_5_3_flash` measures the routed-expert core with sigmoid DeepSeek routing,
normalized top-8 weights scaled by 2.5, and plain SwiGLU clamped at 10.
The separate shared expert and the surrounding transformer block are excluded.

`minimax_m3_1_flash` uses FP32 sigmoid routing with normalized top-4 weights
scaled by 2. Its SwiGLU-OAI activation uses gate sigmoid scale 1.702, linear
offset 1, and clamp 7, without expert FC1/FC2 linear biases. The separate
shared expert and the surrounding transformer block are excluded.

`glm_5_3` measures the routed-expert core with sigmoid DeepSeek routing,
normalized top-8 weights scaled by 2.5, and plain SwiGLU without a clamp.
Its routed-expert geometry matches `glm_5`; the routing scale differs.
The separate shared expert and the surrounding transformer block are excluded.

`muse_spark_open` measures routed experts at the pooled MoE width 4096
(the residual-stream width is 8192), with FP32 sigmoid routing and the native
weight-first per-expert RMSNorm before weighted combine. The production finalize
also reduces FC2 partials before this nonlinear norm under pure MoE TP.
Supported layouts are pure EP and pure MoE TP without attention DP; the pooler,
unpooler, and dense router projection are outside the routed-expert benchmark.
Per-expert post-norm requires unfinalized expert outputs. This preset supports
the `TRTLLM` backend with `NVFP4`, `W4A8_NVFP4_FP8` (SM100/SM103 only), or
unquantized BF16 (omit `--quant`); other backend/quantization combinations are skipped.
Do not substitute a norm of the combined output for the per-expert norm.
Its NCCL reduction rejects element counts above signed int32 so that
overflowing counts cannot be reported as successful performance measurements.

`ergo` benchmarks synthetic NVFP4 routed experts at the Amazon Ergo checkpoint shape.
The checkpoint uses MXFP4, but the generic MXFP4 MoE implementations do not expose
the per-expert outputs required for RMSNorm. This preset supports the `TRTLLM`
backend with pure EP, pure TP, and hybrid TP×EP layouts.

The router normalizes the top-8 sigmoid weights and scales them by `sqrt(8)`.
The experts use ReLU². Before the weighted sum, each expert output is RMS-normalized
and multiplied by a synthetic per-channel gain. The shared expert and router
projection are outside the measurement.

`mistral_5_flash` benchmarks the [Mistral 5 Flash](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/5941d164b2d55751022d52304750b9878eafac29/params.json)
routed experts at the 1536-wide latent input. The shared expert, latent projections
and latent normalization are outside the measurement. The FP32 router selects
the top 10 logits with a synthetic zero bias and normalizes the unbiased sigmoid
weights to sum to 3.16. FC1 applies `relu(16 * tanh(x / 16)) ** 2` before FP4
quantization. The preset runs only `CUTEDSL` grouped GEMM with synthetic `NVFP4`
weights. The checkpoint uses MXFP4. The benchmark skips other backends and
precisions, and skips `DEEPEPLOWLATENCY` at this hidden size.
With native routing, this preset does not support `--enable_perfect_router`.

`mistral_large_4` uses FP32 softmax routing, normalized top-4 weights and
plain SwiGLU. Its routed intermediate size is 6144; the dense MLP width
24576 and the separate shared expert are outside this routed-expert preset.

`reflection_beam` uses FP32 sigmoid routing with 8 groups, group top-2 score
sums, 4 selected groups and normalized top-8 weights. The checkpoint's 2.5
routed scaling is applied after expert aggregation, rather than folded into
low-precision routing weights. The native grouping constraint can project
a requested synthetic traffic plan; retain the routing observation metadata.

Custom shapes can be used instead of `--model`:

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  --num_experts 384 \
  --top_k 6 \
  --hidden_size 7168 \
  --intermediate_size 3072 \
  --quant FP8_BLOCK_SCALES \
  --routing_method RENORMALIZE \
  --backend TRTLLM \
  --balanced_total_num_tokens 64 128
```

When `--model` is omitted, do not rely on `--routing_method AUTO`; custom shapes
have no model preset from which a safe routing default can be inferred.

## Backend, Parallel, and Communication Options

`--backend`, `--comm_method`, and `--parallel_mode` all accept multiple values.
Passing more than one value automatically enables the matching search axis.
`--backend ALL` is a compatibility spelling for "search all backends".

Parallel modes:

| Mode | `moe_ep_size` | `moe_tp_size` | `enable_attention_dp` | Meaning |
|---|---:|---:|---|---|
| `DEP` | `world_size` | 1 | true | Data-parallel attention with expert-parallel MoE. |
| `TEP` | `world_size` | 1 | false | Tensor-parallel attention with expert-parallel MoE. |
| `DTP` | 1 | `world_size` | true | Data-parallel attention with MoE tensor parallelism. |
| `TTP` | 1 | `world_size` | false | Tensor-parallel attention with MoE tensor parallelism. |
| `DTP<k>EP<m>` | `m` | `k` | true | Hybrid MoE TP x EP with data-parallel attention, e.g. `DTP2EP2`. |
| `TTP<k>EP<m>` | `m` | `k` | false | Hybrid MoE TP x EP with tensor-parallel attention, e.g. `TTP2EP4`. |
| `CUSTOM` | user-specified | user-specified | user-specified | Advanced layout through explicit mapping flags. |

### Hybrid `(D|T)TP<k>EP<m>` modes

The hybrid names spell the MoE grid out in the mode itself: `k` is `moe_tp_size`,
`m` is `moe_ep_size`, and the leading letter keeps the meaning it has in the four
presets (`D` = attention DP, `T` = attention TP). `DTP2EP2` therefore means
"attention DP, MoE TP=2, MoE EP=2" and is valid at `world_size=4`.

Unlike `CUSTOM`, a hybrid name carries its whole layout, so it can take part in a
multi-value `--parallel_mode` sweep and gets its own group in the report rankings:

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  --model deepseek_v3 \
  --parallel_mode DEP TEP DTP2EP2 TTP2EP2 \
  --backend TRTLLM \
  --balanced_total_num_tokens 256
```

Notes:

- The usual invariant applies: `k * m` must equal `world_size`. `DTP2EP2` on 8
  ranks is rejected with an explicit error.
- Do not pass `--moe_ep_size` / `--moe_tp_size` alongside a hybrid mode; the two
  would describe the layout twice. Use `CUSTOM` if you want the flag form.
- The even-split hybrids **are** part of the default `--search parallel`
  expansion (see below). Any *other* grid must be listed explicitly on
  `--parallel_mode` or in the JSON `search.parallel_mode`.
- Any layout with `moe_tp_size != 1` cannot use alltoall communication;
  TensorRT-LLM routes it through `AllGatherReduceScatter`. Consequently the only
  legal *forced* `--comm_method` for a hybrid mode is `ALLGATHER`, and only with
  attention DP (i.e. the `DTP<k>EP<m>` flavor). `TTP<k>EP<m>` collapses the comm
  axis to `AUTO`.
- `DENSEGEMM` (no EP) and `MEGAMOE_DEEPGEMM` (no MoE TP) cannot run hybrid
  layouts; sweeps record them as `skipped` rows with the reason.
- Quantization caps `k`: `intermediate_size / k` must be a multiple of 128 for
  both `FP8_BLOCK_SCALES` (all backends) and `NVFP4` (CUTEDSL / TRTLLM). So
  `intermediate_size=2048` allows `k <= 16` and `3072` allows `k <= 24`;
  larger `k` is pruned as `skipped`.

### Default `--search parallel` expansion

A bare `--search parallel` expands to the four presets plus the hybrid grids
that split the world as evenly as possible, so a sweep compares pure EP, pure
MoE-TP and the balanced middle instead of only the extremes. When `world_size`
is a perfect square the even split is unique; otherwise both neighbouring grids
are offered (rounded down and rounded up on the MoE-TP axis). Both attention
flavours are emitted for every grid, keeping the axis symmetric.

| `world_size` | Added to the four presets | Total |
|---|---|---|
| 1, 2 | *(none — every split degenerates to a preset)* | 4 |
| 4 | `DTP2EP2`, `TTP2EP2` | 6 |
| 8 | `DTP2EP4`, `TTP2EP4`, `DTP4EP2`, `TTP4EP2` | 8 |
| 16 | `DTP4EP4`, `TTP4EP4` | 6 |
| 32 | `DTP4EP8`, `TTP4EP8`, `DTP8EP4`, `TTP8EP4` | 8 |
| 64 | `DTP8EP8`, `TTP8EP8` | 6 |

Passing `--parallel_mode` explicitly (or `search.parallel_mode` in the JSON
config) replaces this set entirely.

`CUSTOM` is never part of the default expansion. Use a hybrid name — or
`CUSTOM` — when you need an EP/TP split outside the defaults.

Users provide a custom layout through these flags:

- `--parallel_mode CUSTOM`
- `--moe_ep_size <N>`: MoE expert-parallel size.
- `--moe_tp_size <M>`: MoE tensor-parallel size.
- `--enable_attention_dp`: optional; if omitted, attention DP is disabled for
  `CUSTOM`.

The invariant is `moe_ep_size * moe_tp_size == world_size`. The benchmark
validates this before running a candidate. As a convenience, passing
`--moe_ep_size` or `--moe_tp_size` while the base `--parallel_mode` is still one
of `DEP` / `TEP` / `DTP` / `TTP` is treated as opting into `CUSTOM`, so output
metadata reports the real layout.

`CUSTOM` must be a single parallel mode. Do not combine it with preset modes in
one `--parallel_mode` list, because one scalar pair of `--moe_ep_size` /
`--moe_tp_size` cannot describe multiple layouts. For JSON configs, keep the
search space in the file if desired, but still provide the custom EP/TP sizes on
the CLI:

```json
{
  "model": "deepseek_v3",
  "workload": {
    "balanced_total_num_tokens": [256]
  },
  "search": {
    "parallel_mode": ["CUSTOM"]
  },
  "output_file": "out/custom_layout.json"
}
```

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  --config_file configs/custom_layout.json \
  --moe_ep_size 2 \
  --moe_tp_size 2 \
  --enable_attention_dp
```

Equivalent CLI-only custom layout:

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  --model deepseek_v3 \
  --parallel_mode CUSTOM \
  --moe_ep_size 2 \
  --moe_tp_size 2 \
  --enable_attention_dp \
  --backend TRTLLM \
  --balanced_total_num_tokens 256
```

This particular layout also has a named equivalent — `--parallel_mode DTP2EP2`
with no size flags — which is preferable when you want it in a sweep.

Communication methods are `AUTO`, `NVLINK_ONE_SIDED`, `NVLINK_TWO_SIDED`,
`DEEPEP`, `DEEPEPLOWLATENCY`, and `ALLGATHER`. For a single candidate, `AUTO`
lets TensorRT-LLM choose the concrete method. In a communication sweep,
`bench_moe` uses forced concrete methods and filters `AUTO` out to avoid
duplicating an alias.

## Timing, Output, and Limits

| Option | Default | Meaning |
|---|---|---|
| `--no_cuda_graph` | not set | Use eager timing instead of CUDA Graph timing. |
| `--warmup` | `1` | Warmup iterations before timed iterations. |
| `--iters` | `12` | Timed iterations. At least 8 samples enables MAD-based outlier filtering. |
| `--fast_autotune` | `false` | Shorten autotune repeat/warmup for quick debugging. |
| `--per_candidate_timeout_s` | `0.0` | Hard wall-clock timeout per candidate; useful for NCCL/CUDA hangs. |
| `--analysis` | `kernels` | Use `kernels` for CUPTI kernel breakdown or `none` for latency only. |
| `--dtype` | `bfloat16` | Activation dtype. Common values are `bfloat16` and `float16`. |
| `--output_file` | unset | Write the final JSON report and determine the default Excel path. |
| `--analysis_workbook_file` | derived from `--output_file` | Write the Excel workbook to this path. By default, the workbook is written next to `--output_file`, with the final extension replaced by `.analysis.xlsx` (`report.json` becomes `report.analysis.xlsx`). Without `--output_file`, a workbook is written only when this option is set. |
| `--resume_from` | unset | Read an existing JSON report and skip completed terminal candidates. |
| `--checkpoint_every` | `1` | Write a JSON checkpoint after every N newly completed candidates. Use `0` for final-only output. |
| `--max_configs N` | disabled | After pruning, keep only the first N valid candidates. |
| `--time_budget_minutes M` | disabled | Stop launching new candidates after the deadline. |

Autotune is an untimed pre-pass. The benchmark runs autotune before formal
timing to populate kernel caches; reported latency does not include the autotune
pass.

`--per_candidate_timeout_s` is a hard guard around one candidate. If a candidate
hangs in NCCL or CUDA, the watchdog terminates the process; use `--resume_from`
to rerun missing candidates from the last checkpoint. `--max_configs` and
`--time_budget_minutes` are sweep-level limiters and do not interrupt a candidate
that is already running.

Example bounded sweep:

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 4 \
  python3 -m bench_moe \
  --world_size 4 \
  --model deepseek_v3 \
  --parallel_mode DEP \
  --search backend comm \
  --balanced_total_num_tokens 128 256 \
  --max_configs 32 \
  --time_budget_minutes 30 \
  --output_file out/bounded_sweep.json
```
