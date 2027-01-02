(moe-perf-guide)=

# MoE Performance Guide

## MoE Architecture

An MoE module contains `num_experts` experts and a router that selects `top_k` of them for each token. To accelerate LLM execution, a multi-GPU deployment usually partitions these experts across ranks, which makes each rank hold only part of them. The module therefore additionally pays for a **dispatch** (send each token to the rank that owns its target expert) and a **combine** (bring the results back).

The consequence is that MoE execution time is usually *not* decided by the expert GEMM alone, but by the combination of **how the experts are partitioned**, **how the tokens are exchanged**, and **which kernel implementation runs the GEMM**:

```
                    hidden states
                          |
                +-------------------+
                |   Router (top_k)  |
                +-------------------+
                          |
                +-------------------+
                |     Dispatch      | <--- Communication
                +-------------------+
                          |
                +-------------------+
                |    Expert GEMM    | <--- Backend
                +-------------------+
                          |
                +-------------------+
                |      Combine      | <--- Communication
                +-------------------+
                          |
                        output

     Parallelism decides which experts each rank owns,
     and therefore how much there is to dispatch and to compute.
```

| Option | What it controls |
|---|---|
| **Parallelism** | How experts are sharded across GPUs: EP (expert parallelism, split by expert) vs TP (tensor parallelism, split inside every expert). |
| **Communication** | Which path implements dispatch / combine. |
| **Backend** | Which kernel implementation runs the expert GEMM. Each one supports a different set of quantization formats and GPU architectures. |

The three can be combined in many ways, and no single combination is always the best one. The right choice changes with the world size and with the number of tokens in flight, which is why prefill and decode of the same deployment often need different answers. It also changes with the quantization format, with the GPU architecture, and with whether expert parallelism stays inside one NVLink domain. The large number of options, together with the many factors they depend on, makes it difficult to find the best MoE configuration for a given deployment.

This guide aims to help you reach a high level of MoE performance in practice. It first gives a recommended configuration for a given platform, model, quantization, world size and workload. If you want to push the performance of a specific workload further, it then shows how to benchmark it yourself. Finally, it introduces the advanced techniques that are available when the recommended configuration is not enough.

### Configuration Options

#### Parallelism

The parallelism scheme determines the communication volume and the computation each GPU performs, and therefore the execution efficiency of the MoE module. It also depends on how the attention module is parallelized, and that in turn is decided by whether the deployment targets low latency or high throughput.

The parallelism scheme of MoE is expressed as a combination of `moe_ep_size` (experts partitioned across ranks) and `moe_tp_size` (every rank holds a shard of every expert), with `moe_ep_size * moe_tp_size = world_size`.

The equations and recommendations in this guide assume `pp_size = 1` and `cp_size = 1`. Pipeline-parallel deployments are not covered; they must use the stage-local MoE group size instead of deployment-wide `world_size`.

![Expert parallel vs tensor parallel vs hybrid, 4 experts on 4 ranks](../media/moe-parallelism.png)

| Scheme | Token-expert assignments per rank (balanced routing) | Per-rank GEMM `N` | Communication |
|---|---|---|---|
| **Expert Parallelism (EP)** | `num_tokens * top_k / ep_size` | full `intermediate_size` | dispatch + combine of activations |
| **Tensor Parallelism (TP)** | `num_tokens * top_k` | `intermediate_size / tp_size` | AllReduce of outputs, no cross-rank dispatch |
| **hybrid (EP+TP)** | `num_tokens * top_k / ep_size` | `intermediate_size / tp_size` | both, at reduced scale each |

Here, `num_tokens` counts unique input tokens globally across the MoE parallel group, without counting TP replicas. Each token contributes `top_k` token-expert assignments. The table sums these assignments over all experts on a rank, and an individual expert's average GEMM `M` is `num_tokens * top_k / num_experts` under balanced routing.

EP keeps each rank's GEMM full-width and does redundant work on no token, but pays the routing exchange and becomes load-sensitive when the router is skewed. TP still performs router/top-k selection, but needs no cross-rank token dispatch. It stays efficient when there are too few tokens to fill an EP dispatch, although every rank redundantly reads every token and each expert's GEMM gets narrower as `tp_size` grows.

The scheme is notated together with the attention parallelism:

| Notation | Attention | MoE |
|---|---|---|
| `DEP` | DP | expert parallelism |
| `TEP` | TP | expert parallelism |
| `DTP` | DP | tensor parallelism |
| `TTP<k>EP<m>` | TP | `moe_tp_size=k`, `moe_ep_size=m` |

#### Communication

Under expert parallel every rank holds only part of the experts, so a token whose target expert lives elsewhere has to be dispatched there. Each MoE forward therefore sends every token to the ranks owning its `top_k` experts and brings the partial results back. These are the *Dispatch* and *Combine* in the diagram above.

TensorRT-LLM provides several implementations of this exchange. They differ in the physical link (NVLink inside a domain, or the network across it), how the data is moved (one-sided writes into the peer's memory, or a two-sided handshake), and whether tokens are routed at all. The best communication choice varies with specific workload and deployment environment.

| Strategy | Mechanism |
|---|---|
| `NVLINK_ONE_SIDED` | One-sided writes into a symmetric MNNVL workspace |
| `NVLINK_TWO_SIDED` | Two-sided alltoall over MNNVL |
| `DEEPEP` | DeepEP normal-mode kernels over the network |
| `DEEPEPLOWLATENCY` | DeepEP low-latency kernels over the network |
| `NCCL_EP` | NCCL-EP 0.2 low-latency rank-major exchange, BF16, FP8 QDQ, or NVFP4 dispatch |
| `ALLGATHER` | AllGather the tokens, ReduceScatter the outputs |

> The `MEGAMOE` backends fuse dispatch and combine into the expert GEMM kernel over a symmetric memory heap, writing straight into a peer's buffer with no host-side exchange, which forces the communication to `NONE`.

##### How to assign a communication strategy?

By default TensorRT-LLM picks the strategy itself (`AUTO`). The choice is made from the maximum shapes rather than the live token count.

```
Default selection (`AUTO`)
│
├─ backend == MEGAMOE_*, or DWDP enabled     → NONE
│     (the fused path owns the exchange)
├─ attention TP, or dp_size == 1             → NONE
│     (nothing to dispatch)
├─ moe_tp_size != 1                          → ALLGATHER
│     (an alltoall cannot serve MoE TP)
├─ TRTLLM_FORCE_COMM_METHOD set              → that method
│     (forced: no fallback if it fails to initialize)
│
└─ else, try in order — keep the first supported strategy
       │
       ├─ NVLINK_ONE_SIDED     needs MNNVL, and moe_ep_size == world_size
       │
       ├─ num_experts % moe_ep_size != 0     → ALLGATHER
       │     (candidates below are skipped when not divisible)
       │
       ├─ NVLINK_TWO_SIDED     needs MNNVL
       ├─ NCCL_EP              needs NCCL-EP 0.2+, BF16 activations, NVLink P2P between EP ranks on one host (AUTO only; else ALLGATHER), NCCL Device API and GIN between LSA teams
       ├─ DEEPEP               needs BF16 activations
       ├─ DEEPEPLOWLATENCY     needs BF16 activations, top_k <= 16
       │
       └─ ALLGATHER            final fallback
```

NCCL EP requires NCCL Device API support and, across multiple load/store-accessible (LSA) teams (NVLink load/store domains), GPU-Initiated Networking (GIN). Unsupported capabilities skip NCCL EP and log the reason at INFO as `NCCL EP disabled: ...`. A communicator initialization or capability-query error aborts AUTO selection; set `TRTLLM_FORCE_COMM_METHOD` to another method to skip NCCL EP. Capability selection assumes uniform NCCL configuration and platform capabilities across EP ranks.

In `AUTO` mode, NCCL EP also requires NVLink P2P between every pair of EP ranks sharing an NCCL host key (`NCCL_HOSTID` from the process environment if set, else hostname plus kernel boot ID). When any colocated pair lacks NVLink P2P, or when NVML fails or cannot see a colocated peer's GPU (for example across containers that share a hostname and boot ID but isolate GPUs), `AUTO` logs `NCCL EP disabled for AUTO selection: ...` at INFO and selects `ALLGATHER` directly without falling through to DeepEP. A collective error during this check aborts `AUTO` selection. Setting `TRTLLM_FORCE_COMM_METHOD=NCCL_EP` skips the colocated NVLink P2P check.

To override the default, set `TRTLLM_FORCE_COMM_METHOD` on every rank:

```bash
TRTLLM_FORCE_COMM_METHOD=DEEPEPLOWLATENCY \
  trtllm-serve <model> --tp_size 16 --ep_size 16 --enable_attention_dp \
    --extra_llm_api_options config.yaml
```

The value must be one of the strategy names in the table above.

##### Opt-in prefill ReduceScatter tuning

The MPI-based NCCL ReduceScatter operators can use a separate communicator with a minimum of 64 CTAs for equal-split BF16 outputs from 2 to 16 MiB on SM103 groups of exactly eight ranks with NVLS disabled. Selection depends on dtype and output size, not the prefill/decode phase: in-window decode messages can use it, and out-of-window prefill messages do not. This tuning is disabled by default. To enable it, set these variables consistently on every rank before starting the workers:

```bash
export TRTLLM_ENABLE_PREFILL_REDUCESCATTER=1
export NCCL_LAUNCH_ORDER_IMPLICIT=1
```

Only the value `1` enables `TRTLLM_ENABLE_PREFILL_REDUCESCATTER`; leaving it unset or setting it to `0` keeps the base communicator without the extra allocation or eligibility vote. The vote also requires implicit launch ordering (`NCCL_LAUNCH_ORDER_IMPLICIT=1`) and NCCL NVLS off on every rank. TRT-LLM sets `NCCL_NVLS_ENABLE=0` when the variable is unset and its NVLS fabric probe fails; otherwise, NVLS must already be off for another reason.

Where TRT-LLM leaves NCCL NVLS on, for example on IMEX-provisioned GB300 NVL72, do not set `NCCL_NVLS_ENABLE=0` just to enable this tuning. It turns NVLS off for every NCCL collective in the process, and that configuration has not been measured against the NVLS-on default. The vote reads the environment, not NCCL's active transport state; if another component initializes NCCL first, do not infer that NVLS is off from TRT-LLM's later environment update.

`NCCL_LAUNCH_ORDER_IMPLICIT=1` orders launches across communicators, including the AllGather and ReduceScatter operations that chunked MoE schedules on different streams. It affects every NCCL user in the process, not just this operator. Unless every rank logs `ReduceScatter tuning enabled` (an INFO line, normally during warmup; set `TLLM_LOG_LEVEL=INFO` if your log level hides it), unset both variables in the recipe, because implicit ordering otherwise adds process-wide launch ordering without enabling the tuning. Benchmark the representative workload before opting in.

The tuned communicator is created at the first eager ReduceScatter of each eligible group, regardless of that message's dtype or size, and stays allocated when later messages bypass it. KV-cache sizing accounts for it only when that allocation occurs in the KV-cache estimation run. If estimation is skipped (`TRTLLM_SKIP_KV_CACHE_ESTIMATION=1`, or the startup log says KV-cache estimation is disabled), it instead consumes memory left free after the KV cache is sized. Leave room in whichever limit controls the cache (`free_gpu_memory_fraction`, `max_tokens`, or `max_gpu_total_bytes`); there is no separate serve/API warm-up step before final sizing. Compare the memory monitor's `NCCL communicators` item with the option off and on (`TLLM_MEM_MONITOR=1`), using `TLLM_MEM_MONITOR_INTERVAL` for later reports if the first eager ReduceScatter happens after startup.

`NCCL_MIN_CTAS` and the deprecated `NCCL_MIN_NCHANNELS` override communicator-level CTA hints. With either set, this option cannot establish a higher channel floor than the base communicator and can add memory without that benefit. Avoid the extra communicator in that configuration. Reported latency and memory measurements use a single eight-B300 node with NVLS disabled; they do not establish results for NVLS-enabled, larger, or multi-node groups.

Runtime eligibility is limited to NCCL versions greater than or equal to 2.31.0 and less than 2.32.7. The upper bound is the first unverified release, not a release known to fix the upstream regression. Ragged reductions, other dtypes, outputs outside the size window, and groups that fail eligibility retain the base path. The setting is ignored when MPI is disabled (`TLLM_DISABLE_MPI=1`, including the Ray executor), where the frontend uses process-group operators instead.

##### `NVLINK_ONE_SIDED`: how arrival is detected

`NVLINK_ONE_SIDED` has two ways for a rank to learn that a step's rows have arrived, selected per step:

| Protocol | Mechanism | Used for |
|---|---|---|
| `fence` | Completion flags behind a system-scope fence | Every step it is selected for; always available |
| `sentinel` | Landing rows are pre-filled with a sentinel word; receivers poll the data itself, so neither dispatch nor combine waits on a flag or fence | Small steps on SM100, SM103 and SM107 |

`TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL` chooses the policy on every rank:

- `auto` (default): sentinel for each step it can carry, fence for the others.
- `fence`: fence only.
- `sentinel`: same as `auto`, but logs a warning naming the reason when sentinel cannot be used.

Sentinel carries a step, with or without EPLB statistics, when its busiest rank sends at most `sentinel_max_tokens` tokens. The payload must also match the layer's format (BF16, MXFP8 or NVFP4 rows). Sentinel is off for FP8 low-precision combine (`use_low_precision_moe_combine`), for communicators with the AlltoAll watchdog or EP-group health, for more than 64 EP ranks, and for the FP8 per-tensor, `W4A8_MXFP4_FP8` and `W4A8_NVFP4_FP8` activation formats.

The default `sentinel_max_tokens` is between 159 and 512 tokens per rank (capped at `max_num_tokens_per_rank`); `TRTLLM_NVLINK_ONE_SIDED_A2A_SENTINEL_MAX_TOKENS` overrides it. The sentinel landing rows are added to the workspace, `ep_size × sentinel_max_tokens` of them per rank: for hidden 7168, top-8 BF16 rows this is about 52 / 105 / 210 / 419 MiB per rank at EP 8 / 16 / 32 / 64. If a `TRTLLM_NVLINK_ONE_SIDED_A2A_WORKSPACE_MB` override cannot hold them, sentinel is turned off with a warning.

The settings must be the same on every rank; an invalid or mismatched value raises an error at model construction on every rank. `TRTLLM_NVLINK_ONE_SIDED_A2A_FORCE_CFT`, `..._CFT_MAX_BATCH_FOR_DISPATCH` and `..._CFT_MAX_BATCH_FOR_COMBINE` are no longer read and log a warning; `FORCE_CFT=0` still selects `fence` for one release.

Implementation Notes: [`MOE_DEVELOPER_GUIDE.md`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md).

#### Backend

TensorRT-LLM provides many MoE implementations, differing in supported quantization formats, target GPU architecture, and expert-GEMM scheduling. This is the *Expert GEMM* box in the diagram above.

| Backend | GPU arch | Quantization |
|---|---|---|
| `CUTLASS` | SM80+ | unquantized, FP8 QDQ, FP8 block-scale, NVFP4, W4A16_NVFP4, W4A8_AWQ, W8A16, MXFP4, MXFP8 |
| `TRTLLM` | SM100 / SM103 / SM107 | NVFP4, FP8 block-scale, W4A8_NVFP4_FP8 (SM100 / SM103), W4A16_MXFP4, W4A8_MXFP4_FP8, W4A8_MXFP4_MXFP8, BF16 |
| `CUTEDSL` | SM100 / SM103 / SM107, SM120 / SM121 (CUTLASS prefill / FlashInfer decode) | NVFP4, BF16 (SM107), MXFP8 (SM100 / SM103 / SM107; fused FC1 + FC2, `hidden_size % 512 == 0`, no EPLB), W4A16_NVFP4 (SM120 / SM121) |
| `CUTEDSL_FC12` | SM107 | NVFP4 |
| `DEEPGEMM` | SM100 / SM103 / SM107 | FP8 block-scale |
| `DENSEGEMM` | SM100 / SM103 | NVFP4 |
| `MEGAMOE_CUTEDSL` | SM100 / SM103 / SM107 | NVFP4, W4A8_MXFP4_MXFP8 (SM107) |
| `MEGAMOE_DEEPGEMM` | SM100 / SM103 / SM107 | W4A8_MXFP4_MXFP8 |
| `MARLIN` | SM89 – SM99 | NVFP4, W4A16_NVFP4 (BF16 activations) |
| `TRITON` (Deprecated) | SM90 (GPT-OSS) | BF16, FP8 QDQ, W4A16_MXFP4, W4A8_MXFP4_FP8 |

##### How to assign a backend?

Set `moe_config.backend` in the `trtllm-serve` config yaml:

```yaml
moe_config:
  backend: TRTLLM          # AUTO (default), CUTLASS, CUTEDSL, CUTEDSL_FC12, TRTLLM, DEEPGEMM,
                           # DENSEGEMM, MEGAMOE_CUTEDSL, MEGAMOE_DEEPGEMM, MARLIN, ...
```

The *Backend Capability Matrix* and *Quantization Support* tables: [`MOE_DEVELOPER_GUIDE.md`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md).

The built-in `MEGAMOE_CUTEDSL` backend and DeepSeek-V4.1 Modeling V2 on SM103 use BF16 combine by default. Set `moe_config.use_low_precision_moe_combine: true` for 16 FP4 values per BF16 scale (`16e2m1xbf16`). The output stays BF16. Measure accuracy and throughput before deployment.
`MEGAMOE_COMBINE_FORMAT` overrides this choice. Set `bf16`, `32e4m3xe8m0` or `16e2m1xbf16` on all EP ranks. SM107 uGPU layouts `expert_half` and `n_split` keep BF16 and reject explicit quantized formats. On SM107, Modeling V2 uses BF16 for Kimi K3 DEP16 and GLM-5.2 high-throughput generation buckets.

DeepSeek-V4.1 Modeling V2 on SM107 keeps the MegaMoE combine format at BF16 and refuses any other `MEGAMOE_COMBINE_FORMAT`.
There, `use_low_precision_moe_combine: true` selects an NVFP4 combine wire (FP4 values with a BF16 maximum per 16) for the 1024-row bucket of DEP16 generation servers with 384 or 400 expert slots, provided `max_num_tokens` reaches that bucket.
Other buckets and the draft combine in BF16, and the other SM107 layouts refuse the option.
The SM107 `W4A8_MXFP4_MXFP8` MegaMoE implementation combines in BF16 and serves only static or warmup expert placements without uGPU layouts; for other layers, `MEGAMOE_CUTEDSL` falls back to the CUTLASS backend.

Speculative MegaMoE drafts always use BF16. Quantized targets need separate symmetric buffers even with identical expert layouts. Blackwell allocates each layout at 256, 1024 and 4096 tokens below the per-rank cap, plus the cap itself.
On eight GB300 GPUs, the DeepSeek-V4.1 Flash 1017 DSpark-3 draft used 571.22 MiB per GPU at an 8192-token cap. Its different top-k already required separate buffers with a BF16 target.

On DeepSeek-V4 and DeepSeek-V4.1, `moe_config.megamoe_fuse_shared_expert: true` (prototype) requests fusion of the single FP8 block-scale shared expert.
Fusion requires SM100 or SM103, attention DP and `moe_tensor_parallel_size` 1.
The built-in `MEGAMOE_CUTEDSL` backend supports this fusion with BF16 or `16e2m1xbf16` combine.
With `16e2m1xbf16`, only the routed experts use FP4 for communication. The reduction adds the local BF16 shared output before it rounds the sum to BF16.
The model selects fusion when it loads the weights. A BF16 DSpark draft and an FP4 target decide independently because their workspaces differ.
Measure representative batch sizes before enabling fusion. Some batches can take longer even when larger and smaller batches benefit.
With either combine format, HALO-Q keeps the shared expert separate for breakable prefill CUDA graphs.
HALO-R does not need this restriction.

On SM103, the built-in DeepSeek-V4.1 implementation can reduce the preceding MoE layer's packed FP4 outputs inside the Engram kernel.
This optimization applies to eligible eager steps with prefill tokens and at least 4096 tokens per rank.
Shared expert fusion disables this optimization. The MoE layer runs a separate top-k reduction and passes BF16 values to Engram.
Measure prefill latency as well as decode latency before enabling fusion.

DeepSeek-V4.1 Modeling V2 on SM103 runs the shared expert separately with quantized combine.
This mode requires one shared expert with hidden and intermediate widths divisible by 128.
To select the built-in implementation explicitly, set `modeling_v2: "off"`.
To restore BF16, set `MEGAMOE_COMBINE_FORMAT=bf16` on every EP rank. Fusion requires both the hidden width and twice the intermediate width to be divisible by 512. Otherwise, also set `moe_config.megamoe_fuse_shared_expert: false`.

On GB300 with EP8, DeepSeek-V4.1 DSpark draft layers that use `MEGAMOE_DEEPGEMM`
skip dispatch work for empty CTAs and zero-count experts by default.
Set `TRTLLM_DEEPGEMM_MOE_DISPATCH_OPT` before initialization. Leave it unset
or empty for the model default. Set it to `0` to disable zero-skip or `1` to
enable it for every `MEGAMOE_DEEPGEMM` layer on SM103, including target layers,
B300 and all EP sizes. Check performance before overriding the default.
At EP4, some skewed routes ran slower with 512 rows per active rank.
Older builds without `MegaMoEDispatchOptions` use standard dispatch.
Zero-skip leaves the global PDL policy unchanged.

##### How to pin an implementation with `tactic`? (prototype)

A backend names a family of implementations, picks one of them per layer, and falls back to CUTLASS when none of them can serve the layer. `moe_config.tactic` names the implementations themselves, by their id `provider.technique.kernel_name.quant`, and never falls back: a layer it applies to runs one of them or fails to build. (A MoE tactic selects implementations; it is unrelated to the autotuner's kernel tactics, which are still tuned inside the chosen implementation.)

A tactic is the recommended way to pin an implementation, and choosing a `backend` other than `AUTO` is planned for deprecation where a tactic can replace it. Which tactic replaces a backend depends on the checkpoint's format, so read it from the *Family* column of the catalog below: the `CUTLASS` family also covers the `hopper_grouped_gemm` and `triton` FP8 block-scale implementations, so on an FP8 block-scale checkpoint `tactic: cutlass` names none of them; the deprecated `TRITON` backend maps to `cutlass`; `VANILLA` has no tactic; and `DEEPGEMM` on SM90 relies on falling back to the `hopper_grouped_gemm` implementation, which a tactic does not do.

```yaml
moe_config:
  tactic: cutedsl.grouped_gemm   # leave backend at AUTO, the default
```

How a value is matched:

- Write the full id, or any of its four segments joined by `.`, in any order and in any case. Every segment value belongs to one field only, so `mega_moe` alone is a valid tactic. `*` leaves a field open; quote a value that starts with it (`tactic: '*.nvfp4'`), since YAML reads a leading `*` as an alias.
- Every implementation the segments match is a candidate. The candidates are narrowed to the format of the checkpoint's MoE experts, and the first of them in catalog order (*Priority* 1 is tried first) that can serve the layer runs. Its own requirements still apply: SM, activation, EPLB, LoRA, and optional packages such as FlashInfer for `flashinfer.cutedsl.b12x.nvfp4`.
- After that narrowing the candidates must belong to one `backend` family, because the rest of the model is built for one family. `grouped_gemm.nvfp4` matches a CUTLASS and a CuteDSL implementation and is refused when the model is loaded; `cutlass.grouped_gemm.nvfp4` is not. A tactic with no implementation of the experts' format fails every MoE layer of that format: if its matches belong to one family, such as `trtllm.mega_moe`, the model is built for that family; if they span several, such as `mega_moe` on a BF16 model, it is built for the family `AUTO` resolves to, with a warning.
- A layer no candidate can serve fails to build, and the error lists each candidate's reason.
- A tactic applies to every MoE layer of the target model, including layers whose experts the checkpoint excludes from quantization, which run as BF16. For such a checkpoint, name a tactic whose family covers both formats, such as `trtllm_gen` or `trtllm.cutlass.grouped_gemm` for NVFP4 and BF16 on SM100, or `cutlass` for W4A16_NVFP4 and BF16 on SM90; if none exists on the GPU, select by `backend`. The error names the tactics that would. Qwen3-Next and MuseSpark Open are exceptions: their model code builds those target layers on CUTLASS, and on the model's backend or on TRTLLM under a MegaMoE family, and logs a warning that names the tactic. An MTP layer is a draft layer: `speculative_config.moe_tactic` pins it, excluded or not.
- `tactic` cannot be combined with a `backend` other than `AUTO`. It governs the target model only; `speculative_config.moe_tactic` pins draft models and MTP layers, replacement-head MTP checkpoints included. With both draft fields unset, a draft inherits the target's backend, or resolves `AUTO` for its own weights when `tactic` pins the target. Replacing `backend: X` by a tactic therefore also changes the draft's default; to keep the draft on the same family, also set `speculative_config.moe_backend: X` or a `speculative_config.moe_tactic`. Nemotron-H embedded MTP layers must run `VANILLA` exactly when the target does.

| `tactic` | Runs |
|---|---|
| `trtllm.cutlass.grouped_gemm.nvfp4` | exactly that implementation |
| `cutedsl.grouped_gemm` | the CuteDSL grouped GEMM of the checkpoint's expert format |
| `trtllm_gen` | the TRTLLM-Gen fused MoE of the checkpoint's expert format |
| `mega_moe` | `trtllm.cutedsl.mega_moe.nvfp4` on an NVFP4 checkpoint, `deepgemm.cuda.mega_moe.w4a8_mxfp4_mxfp8` on an MXFP4 one |

How a partial tactic resolves, step by step, for `tactic: trtllm_gen` on an NVFP4 checkpoint and an SM100 GPU:

1. When the configuration is validated, each segment finds its field by value: `trtllm_gen` is a `technique`, and it matches every `trtllm_gen` implementation in the catalog below, one per format. A mistyped segment, or a tactic that matches nothing, fails here, before the model loads.
2. When the model loads, the matches are narrowed to the format the checkpoint declares for its MoE experts. NVFP4 leaves `trtllm.trtllm_gen.fused_moe.nvfp4`, of the `TRTLLM` family, so the model is built for `TRTLLM`.
3. When each MoE layer is built, the candidates left are tried in catalog order and the first that can serve the layer runs; here that is `trtllm.trtllm_gen.fused_moe.nvfp4`, the only one.
4. If no candidate can serve the layer, for example on an SM90 GPU, the layer fails to build and the error lists each candidate's reason. Nothing falls back to CUTLASS.

`tactic: cutedsl` on the same checkpoint stops at step 2 instead: narrowed to NVFP4 it still matches implementations of four families (`CUTEDSL`, `CUTEDSL_FC12`, `DENSEGEMM` and `MEGAMOE_CUTEDSL`), and the error lists them by family. Adding a segment that leaves one family, such as `cutedsl.grouped_gemm`, resolves it.

To find the id of what a run uses today, run it once without a tactic: the log reports each MoE implementation it builds, once, as `MoE layers run <class>, MoE implementation id <id> (moe_backend <family>)`.

Every implementation a tactic can pin, generated from the implementation registry by `scripts/generate_moe_impl_catalog.py`. *Shortest tactic* is the fewest segments that match that implementation and no other, ties going to the earlier fields of the id, so it pins the implementation whatever the checkpoint. On a given checkpoint fewer segments can do, since the matches are narrowed to its expert format first: `mega_moe` runs `trtllm.cutedsl.mega_moe.nvfp4` on an NVFP4 checkpoint. An implementation added in a later release can match a shortest tactic too, so a configuration that must keep its kernel across releases gives the full id.

<!-- BEGIN GENERATED MOE IMPL CATALOG: scripts/generate_moe_impl_catalog.py -->

| Implementation id | Shortest tactic | `backend` family | Priority | Description |
|---|---|---|---|---|
| `trtllm.triton.fp8_act_grouped_gemm.fp8_block_scales` | `fp8_act_grouped_gemm` | `CUTLASS` | 22 | Triton FP8-activation grouped GEMM for decode-sized batches, the DeepGEMM grouped GEMM otherwise, SM90. |
| `deepgemm.cuda.hopper_grouped_gemm.fp8_block_scales` | `hopper_grouped_gemm` | `CUTLASS` | 23 | DeepGEMM grouped GEMM over FP8 block scales, driven by CutlassMoeFCRunner, SM90. |
| `trtllm.triton.grouped_gemm.fp8_block_scales` | `triton.grouped_gemm` | `CUTLASS` | 24 | Internal Triton FP8 block-scale grouped GEMM, SM120/121. |
| `trtllm.cutlass.grouped_gemm.nvfp4` | `cutlass.nvfp4` | `CUTLASS` | 25 | CUTLASS grouped GEMM over NVFP4 weights and activations, Blackwell. |
| `trtllm.cutlass.grouped_gemm.w4a16_nvfp4` | `trtllm.w4a16_nvfp4` | `CUTLASS` | 26 | NVFP4 weights dequantized to the activation dtype every forward, SM80+. |
| `trtllm.cutlass.grouped_gemm.mxfp8` | `cutlass.mxfp8` | `CUTLASS` | 27 | CUTLASS grouped GEMM over MXFP8 weights and dynamic MXFP8 activations. |
| `trtllm.cutlass.grouped_gemm.w4a8_mxfp4_fp8` | `cutlass.w4a8_mxfp4_fp8` | `CUTLASS` | 28 | CUTLASS grouped GEMM over MXFP4 weights with static FP8 activations. |
| `trtllm.cutlass.grouped_gemm.w4a8_mxfp4_mxfp8` | `cutlass.w4a8_mxfp4_mxfp8` | `CUTLASS` | 29 | CUTLASS grouped GEMM over MXFP4 weights with dynamic MXFP8 activations. |
| `trtllm.cutlass.grouped_gemm.w4a16_mxfp4` | `cutlass.w4a16_mxfp4` | `CUTLASS` | 30 | CUTLASS grouped GEMM over MXFP4 weights with high-precision activations, SM90. |
| `trtllm.cutlass.grouped_gemm.w4a8_awq` | `w4a8_awq` | `CUTLASS` | 31 | CUTLASS grouped GEMM over INT4 group-scaled weights with FP8 activations. |
| `trtllm.cutlass.grouped_gemm.w8a16` | `w8a16` | `CUTLASS` | 32 | CUTLASS grouped GEMM over INT8 per-channel weight-only, SM80+. |
| `trtllm.cutlass.grouped_gemm.fp8` | `fp8` | `CUTLASS` | 33 | CUTLASS grouped GEMM over per-tensor FP8 (qdq) weights, SM89+. |
| `trtllm.cutlass.grouped_gemm.none` | `cutlass.none` | `CUTLASS` | 34 | CUTLASS grouped GEMM over unquantized fp16/bf16 weights, SM80+. |
| `marlin.cuda.fused_moe.nvfp4` | `marlin.nvfp4` | `MARLIN` | 20 | Marlin fused W4A16 MoE GEMM over NVFP4 weights, SM89-SM99 (Ada/Hopper). |
| `marlin.cuda.fused_moe.w4a16_nvfp4` | `marlin.w4a16_nvfp4` | `MARLIN` | 21 | Marlin fused W4A16 MoE GEMM over W4A16-NVFP4 weights, SM89-SM99 (Ada/Hopper). |
| `flashinfer.cutedsl.b12x.nvfp4` | `flashinfer.nvfp4` | `CUTEDSL` | 1 | FlashInfer CuTe DSL SM12x fused MoE for decode, CUTLASS NVFP4 grouped GEMM for prefill; SM120/SM121. |
| `flashinfer.cutedsl.b12x.w4a16_nvfp4` | `flashinfer.w4a16_nvfp4` | `CUTEDSL` | 2 | FlashInfer CuTe DSL SM12x fused MoE, BF16 activations and NVFP4 weights; SM120/SM121. |
| `trtllm.cutedsl.grouped_gemm.nvfp4` | `cutedsl.grouped_gemm.nvfp4` | `CUTEDSL` | 6 | CuTe DSL NVFP4 grouped GEMM: gather + FC1 + fused activation, then FC2 + finalize; SM100/SM103/SM107. |
| `trtllm.cutedsl.grouped_gemm.nvfp4_plus` | `nvfp4_plus` | `CUTEDSL` | 7 | CuTe DSL NVFP4_PLUS (E2M1 with UE5M3 scales per 32 values) grouped GEMM: gather + FC1 + fused SwiGLU, then FC2 + finalize; SM107. |
| `trtllm.cutedsl.grouped_gemm.none` | `cutedsl.none` | `CUTEDSL` | 8 | CuTe DSL BF16 grouped GEMM on Rubin (SM107): gather + FC1 + fused SwiGLU, then FC2 + fused finalize. |
| `trtllm.cutedsl.fused_fc12.mxfp8` | `cutedsl.mxfp8` | `CUTEDSL` | 10 | Rubin (SM107) / Blackwell (SM100/SM103) MXFP8 fused FC1 + SwiGLU + FC2 + finalize persistent CuTe DSL grouped GEMM. |
| `trtllm.cutedsl.fused_fc12.nvfp4` | `fused_fc12.nvfp4` | `CUTEDSL_FC12` | 9 | Rubin (SM107) NVFP4 fused FC1 + SwiGLU/SiTU + FC2 + finalize persistent CuTe DSL grouped GEMM. |
| `deepgemm.cuda.grouped_gemm.fp8_block_scales` | `deepgemm.grouped_gemm` | `DEEPGEMM` | 18 | DeepGEMM masked grouped GEMM over FP8 block scales, SM100/SM103/SM107. |
| `trtllm.cutedsl.dense_gemm.nvfp4` | `dense_gemm` | `DENSEGEMM` | 19 | CuTe DSL dense GEMM with fused SwiGLU over NVFP4, SM100/SM103 min-latency. |
| `trtllm.trtllm_gen.fused_moe.none` | `trtllm_gen.none` | `TRTLLM` | 11 | TRTLLM-Gen batched-GEMM cubins, BF16 activations and weights, SM100 family. |
| `trtllm.trtllm_gen.fused_moe.nvfp4` | `trtllm_gen.nvfp4` | `TRTLLM` | 12 | TRTLLM-Gen batched-GEMM cubins over NVFP4, SM100 family. |
| `trtllm.trtllm_gen.fused_moe.fp8_block_scales` | `trtllm_gen.fp8_block_scales` | `TRTLLM` | 13 | TRTLLM-Gen batched-GEMM cubins over FP8 1x128 block scales, SM100 family. |
| `trtllm.trtllm_gen.fused_moe.w4a16_mxfp4` | `trtllm_gen.w4a16_mxfp4` | `TRTLLM` | 14 | TRTLLM-Gen batched-GEMM cubins over MXFP4 weights with bf16 activations. |
| `trtllm.trtllm_gen.fused_moe.w4a8_mxfp4_mxfp8` | `trtllm_gen.w4a8_mxfp4_mxfp8` | `TRTLLM` | 15 | TRTLLM-Gen batched-GEMM cubins over MXFP4 weights with MXFP8 activations. |
| `trtllm.trtllm_gen.fused_moe.w4a8_nvfp4_fp8` | `w4a8_nvfp4_fp8` | `TRTLLM` | 16 | TRTLLM-Gen fp8_fp4 block-scale runner: NVFP4 weights, FP8 activations. |
| `trtllm.trtllm_gen.fused_moe.w4a8_mxfp4_fp8` | `trtllm_gen.w4a8_mxfp4_fp8` | `TRTLLM` | 17 | TRTLLM-Gen e4m3_mxe2m1 block-scale runner: MXFP4 weights, FP8 activations. |
| `deepgemm.cuda.mega_moe.w4a8_mxfp4_mxfp8` | `deepgemm.mega_moe` | `MEGAMOE_DEEPGEMM` | 3 | DeepGEMM fused fp8_fp4_mega_moe: MXFP4 weights, MXFP8 activations, SM100/SM103/SM107. |
| `trtllm.cutedsl.mega_moe.nvfp4` | `trtllm.mega_moe` | `MEGAMOE_CUTEDSL` | 4 | MegaMoE CuteDSL fused NVFP4 kernels: NVFP4 weights and activations, SM100/103/107. |
| `trtllm.cutedsl.mega_moe_mxf8f6f4.w4a8_mxfp4_mxfp8` | `mega_moe_mxf8f6f4` | `MEGAMOE_CUTEDSL` | 5 | MegaMoE CuteDSL fused kernels: MXFP4 weights as loaded, MXFP8 activations, SM107. |

Segment values a tactic can use, by field:

- `provider`: `deepgemm`, `flashinfer`, `marlin`, `trtllm`
- `technique`: `cuda`, `cutedsl`, `cutlass`, `triton`, `trtllm_gen`
- `kernel_name`: `b12x`, `dense_gemm`, `fp8_act_grouped_gemm`, `fused_fc12`, `fused_moe`, `grouped_gemm`, `hopper_grouped_gemm`, `mega_moe`, `mega_moe_mxf8f6f4`
- `quant`: `fp8`, `fp8_block_scales`, `mxfp8`, `none`, `nvfp4`, `nvfp4_plus`, `w4a16_mxfp4`, `w4a16_nvfp4`, `w4a8_awq`, `w4a8_mxfp4_fp8`, `w4a8_mxfp4_mxfp8`, `w4a8_nvfp4_fp8`, `w8a16`

<!-- END GENERATED MOE IMPL CATALOG -->

### Terminology

- **`world_size`**: number of ranks (GPUs) the model is served on.
- **NVLink domain**: the set of GPUs reachable over NVLink. GB300 (NVL72) and Vera Rubin NVL72 support up to 72 GPUs per domain; EP stays within NVLink only when all its ranks are placed in the same physical domain. B300 forms one domain per 8-GPU node, so EP crosses the domain when `world_size > 8` and falls back to the slower network.
- **prefill / decode**: prefill processes the whole prompt at once (large GEMM `M`, compute bound), decode produces one token per request per step (small `M`, communication and memory bound). The two phases usually need different configurations.

## Recommended Configuration

To provide recommended MoE configurations, we use the following two derived variables.

- `activated_tokens_per_rank = num_tokens * top_k / world_size` (pure EP, `moe_tp_size = 1`)
  This is the total number of token-expert assignments processed by one rank, summed across its local experts. The per-rank workload is not determined by batch size alone: it also depends on `top_k` and `world_size`. Folding both in provides a unified threshold for the actual per-rank workload across models and batch sizes.

- `dispatch_KB = activated_tokens_per_rank * hidden_size * bytes_per_elem / 1024`
  This quantifies the communication volume between ranks as a byte count (`bytes_per_elem` is 0.5 for NVFP4 and 1.0 for W4A8_MXFP4_MXFP8), providing a unified threshold for selecting the communication method.

### Decision Tree

```
═════════════════ STEP1: Parallelism ═════════════════

Parallelism
│
└─ MoE Module                                        →  EP


═════════════════ STEP2: Backend ═════════════════

Backend
│
├─ SM90  (Hopper: H100 / H200)
│      │
│      ├─ gpt-oss  → CUTLASS/TRITON
│      └─ else     → CUTLASS
│
├─ SM120 / SM121  (RTX PRO 6000 Blackwell / DGX Spark)
│      │
│      ├─ NVFP4, tokens per rank < 64, ep_size==1, no attention DP  → CUTEDSL
│      └─ else                                                      → CUTLASS
│
├─ SM100 / SM103  (B300 / GB300)
│      │
│      ├─ attention TP
│      │      │
│      │      ├─ NVFP4
│      │      │      ├─ decode (CUDA graph on)
│      │      │      │      ├─ intermediate_size <= 2304            → CUTEDSL
│      │      │      │      ├─ else if activated_tokens_per_rank <= 8192
│      │      │      │      │                                       → TRTLLM
│      │      │      │      └─ else                                 → CUTEDSL
│      │      │      └─ prefill (CUDA graph off)
│      │      │             ├─ top_k <= 4                           → TRTLLM
│      │      │             └─ else                                 → CUTEDSL
│      │      │
│      │      └─ W4A8_MXFP4_MXFP8
│      │             ├─ decode, top_k == 6,
│      │             │  activated_tokens_per_rank >= 768 and num_tokens <= 8192
│      │             │                                              → CUTLASS
│      │             └─ else                                        → TRTLLM
│      │
│      └─ attention DP
│             │
│             ├─ NVFP4
│             │      ├─ decode (CUDA graph on)
│             │      │      ├─ activated_tokens_per_rank <= 512
│             │      │      │                                       → TRTLLM
│             │      │      └─ else                                 → MEGAMOE_CUTEDSL
│             │      └─ prefill (CUDA graph off)
│             │             ├─ activated_tokens_per_rank > 32768,
│             │             │  world_size <= 4 and top_k > 6        → CUTEDSL
│             │             └─ else                                 → MEGAMOE_CUTEDSL
│             │
│             └─ W4A8_MXFP4_MXFP8
│                    ├─ top_k <= 4                                  → TRTLLM
│                    └─ else                                        → MEGAMOE_DEEPGEMM
│
└─ SM107 (Vera Rubin NVL72, within one NVLink domain)
       │
       ├─ attention TP
       │      │
       │      ├─ NVFP4
       │      │      ├─ decode (CUDA graph on)
       │      │      │      ├─ top_k <= 4 or activated_tokens_per_rank <= 32
       │      │      │      │                                       → TRTLLM
       │      │      │      └─ else                                 → CUTEDSL
       │      │      └─ prefill (CUDA graph off)
       │      │             ├─ top_k <= 4 and intermediate_size <= 3072
       │      │             │                                       → TRTLLM
       │      │             └─ else                                 → CUTEDSL
       │      │
       │      └─ W4A8_MXFP4_MXFP8
       │             ├─ decode, top_k == 6,
       │             │  activated_tokens_per_rank >= 768 and num_tokens <= 8192
       │             │                                              → CUTLASS
       │             └─ else                                        → TRTLLM
       │
       └─ attention DP
              │
              ├─ NVFP4
              │      ├─ decode (CUDA graph on)
              │      │      ├─ activated_tokens_per_rank <= 16,
              │      │      │  or top_k > 4 and activated_tokens_per_rank <= 128
              │      │      │                                       → TRTLLM
              │      │      └─ else                                 → MEGAMOE_CUTEDSL
              │      └─ prefill (CUDA graph off)
              │             ├─ activated_tokens_per_rank > 32768,
              │             │  world_size <= 8 and top_k > 6        → CUTEDSL
              │             └─ else                                 → MEGAMOE_CUTEDSL
              │
              └─ W4A8_MXFP4_MXFP8
                     ├─ top_k <= 4                                  → TRTLLM
                     └─ else                                        → MEGAMOE_DEEPGEMM

═════════════════ STEP3: Communication ═════════════════

Communication
│
├─ EP crosses the NVLink domain
│  (B300 with world_size > 8)
│      │
│      ├─ dispatch_KB <= 8192  (~8 MB per rank)
│      │      ├─ DEEPEPLOWLATENCY supported  → DEEPEPLOWLATENCY
│      │      └─ else                        → AUTO
│      │
│      └─ else                               → ALLGATHER
│
└─ else                                      → AUTO
```

> `AUTO` is the default: leave `TRTLLM_FORCE_COMM_METHOD` unset and TensorRT-LLM
> selects the strategy itself.

> `DEEPEPLOWLATENCY supported`: `hidden_size` in
> `{2048, 2560, 3584, 4096, 5120, 6144, 7168}` and `top_k <= 16`.

> **Notes**
> - The backend recommendations summarize `bench_moe` sweeps of the five models below on TensorRT-LLM `v1.4.0rc3` (`9e334fbaae`).
> - Coverage: B300 at `world_size` 4/8; GB300 and Vera Rubin NVL72 at 4/8/16/32, within one NVLink domain. All five models cover NVFP4 and W4A8_MXFP4_MXFP8.
> - `MEGAMOE_*` requires `num_slots % moe_ep_size == 0` (`num_slots == num_experts` without EPLB).
> - For MiniMax M3.1 Flash W4A8 attention-DP prefill at 16/32 GPUs, NVLINK_TWO_SIDED was faster than NVLINK_ONE_SIDED on GB300 and Rubin.
> - The balanced sweeps requested `--use_low_precision_moe_combine`. MegaMoE CuTeDSL still used BF16 at that revision.
>   Reruns with that flag, including the example below, now use FP4 where supported. Real routing imbalance can change backend rankings.
> - The decision tree is a fit to those sweeps, and may not be optimal for a specific workload. Meanwhile, results can become outdated as kernels and autotuning change. To push performance further, test the options yourself with `bench_moe`, as described in *Tuning a Specific Workload*.

### Hints for Making the Choice

#### Impacts of Each Option

**Parallelism** decides how much work lands on each rank. Under expert parallelism a rank holds a subset of the experts, so a token has to be dispatched to whichever rank owns its target expert. A hybrid TP x EP layout splits every expert as well, which shrinks the dispatch, at the cost of a narrower GEMM on each rank and of every rank having to read every token.

**Communication** sets how the dispatch and the combine are carried out. The tokens can be written straight into the peer's memory with no handshake, exchanged after a two-sided handshake, sent out over the network, or not routed at all, which means broadcasting every token to every rank and reducing the outputs back afterwards.

**Backend** governs how the expert GEMM runs. The implementations differ in how their kernels are tuned, some picking parameters from the problem shape and some using a fixed configuration. The MegaMoE backends are the special case as they fold the exchange into the GEMM kernel and move data while they compute.

#### A Uniform View for Three Options

All three options switch for the same reason. Every configuration pays two kinds of cost, and the number of tokens in flight decides which one dominates.

```
          fixed cost                                  data volume
   kernel launches, cross-rank                 bytes to dispatch and
   synchronisation, handshakes,                combine, FLOPs the
   peers to coordinate with                    expert GEMM runs
          |                                             |
          +---------------- threshold ------------------+
          |                                             |
   dominates when few tokens                    dominates when many
   are in flight                                tokens are in flight
```

#### Rationale Behind Each Threshold

**The default MoE layout is expert parallelism.** Under attention DP, expert parallelism is a strong starting point. Under attention TP, a hybrid TP x EP layout can be better at small token counts. A deployment that is squeezing the last few percent out of a low-latency configuration should still measure `TP<k>EP<m>`.

**The fused path is not always the best choice.** The fused scheme carries a fixed setup cost: three cross-rank NVLink barriers inside the kernel, plus metadata preparation whose cost follows the token bucket size rather than the number of tokens actually present. With few tokens in flight that cost exceeds the overlapped dispatch and combine cost, and fusion only takes off once the workload is large enough for the cost to be amortised and for the overlap to repay it. The threshold `activated_tokens_per_rank = 512` applies to SM100 / SM103 NVFP4 attention-DP decode; SM107 uses the conditions in the tree.

**A small `world_size` does not always favor `TRTLLM` over `CUTEDSL`.** A small world size leaves many experts on each rank (`num_experts / world_size` can be 32 to 224), so the grouped GEMM has many groups with a small `M` dimension. Which backend fits that shape better depends on the model and workload.

**The crossover moves out much further with CUDA graph off.** A CUDA graph replays a recorded launch sequence and reduces the kernel launch overhead during forward. Without CUDA graph, `TRTLLM` drives its whole MoE from one host-side call that issues its kernels internally, while the fused path is a chain of separate host-side steps, including quantize, staging copies, the fused kernel, and a separate top-k reduce, each carrying its own dispatch and autotuner lookup. With CUDA graph off, the host overhead dominates the execution of the MoE module. The fused path's expert-GEMM advantage therefore stays out of the comparison until `TRTLLM`'s GPU work has grown past that dispatch cost, which moves the crossover point much further out. In a disaggregated deployment, CUDA graph off maps to the prefill phase.

**Attention TP does not always use `TRTLLM`.** The choice depends on precision, shape and phase; follow the attention-TP branch above.

#### Impacts of Crossing the NVLink Domain

An NVL72 system keeps up to 72 GPUs in one domain, while B300 keeps 8 per node. Once expert parallelism extends beyond that, tokens travel over the network and communication costs change. The current recommendations cover EP within one NVLink domain; cross-domain deployments require their own measurements.

### Typical Deployment Scenarios

#### Low Latency

Optimize for the smallest possible per-step latency at low concurrency, accepting lower GPU utilization.

| | |
|---|---|
| Attention | TP |
| MoE parallelism | EP |
| Backend | Follow the attention-TP branch above |
| Communication | `NONE` (attention TP needs no dispatch) |
| CUDA graph | On |

The MoE forward here is launch-bound, not compute-bound: `activated_tokens_per_rank` stays small. Every fixed cost is therefore fully exposed. If you are chasing the last few percent, measure the hybrid `TP<k>EP<m>` layouts as well, under attention TP they can edge out pure EP at small token counts.

#### High Throughput

Optimize for aggregate throughput at high concurrency, accepting higher per-request latency.

| | |
|---|---|
| Attention | DP |
| MoE parallelism | EP, typically wide |
| Backend | Follow the attention-DP branch above |
| Communication | Follow the communication branch above; fused backends use `NONE` |
| CUDA graph | On for decode, off for prefill |

Attention DP accumulates tokens per rank as concurrency grows. Fusion is for that case: the MoE module has enough work to benefit from overlapping dispatch and combine with the GEMM operations. It is also important to keep expert parallelism inside one NVLink domain if you can.

#### Disaggregated Serving

In a disaggregated deployment the two phases are separate services and should be configured separately rather than compromised into one profile:

- **Prefill / context servers**: large `M`, compute bound, CUDA graph off. Follow the CUDA-graph-off branch of the tree for the target platform and shape. This is also the only phase where DWDP applies.
- **Decode / generation servers**: small `M` per step, communication and memory bound, CUDA graph on. Follow the CUDA-graph-on branch for the target platform and shape. This is the phase where EPLB pays off, since expert imbalance shows up as a straggler on every step.

## Tuning a Specific Workload

The decision trees give a general configuration that works well across a wide range of deployments. For a specific workload and world size, searching the whole configuration space can find a better one.

`bench_moe` runs the MoE module on its own, without deploying the full model. With the model, quantization, world size and token counts fixed, `--search full` expands backend, communication, parallel layout, and CUDA Graph. This includes layouts the decision trees do not select, such as MoE TP and the even-split hybrid `(D|T)TP<k>EP<m>` modes. It can be executed as:

```bash
PYTHONPATH=tests/microbenchmarks:${PYTHONPATH:-} \
mpirun --allow-run-as-root --oversubscribe --bind-to none --map-by slot -np 8 \
  python3 -m bench_moe \
  --world_size 8 \
  --model deepseek_v4_1_flash \
  --quant NVFP4 \
  --search full \
  --balanced_total_num_tokens 256 8192 \
  --use_low_precision_moe_combine \
  --output_file out/deepseek_v4_1_flash_ws8.json
```

This writes `out/deepseek_v4_1_flash_ws8.json` and `out/deepseek_v4_1_flash_ws8.analysis.xlsx`. If attention parallelism is already decided, pin `--parallel_mode DEP` or `TEP` and `--search backend comm` instead.

The JSON has `results` (one object per candidate) and `rankings` grouped by `(num_tokens, parallel_mode)`. Start at `rankings`: `best` is the `status=success` candidate with the lowest `score_ms` in that group.

```json
{
  "num_tokens": 256,
  "parallel_mode": "DEP",
  "best": {
    "backend": "TRTLLM",
    "comm_method": "NVLinkOneSided",
    "cuda_graph": true,
    "score_ms": 0.85,
    "status": "success"
  }
}
```

`score_ms` is the trimmed mean of per-iteration slowest-rank forward times; lower is better. In the workbook, `best_by_workload` lists those winners and `all_results` is the full table. Take the `DEP` or `TEP` group that matches the serving job. CUDA Graph on/off share that group, so if the job pins Graph (on for decode, off for prefill), filter `cuda_graph` in `all_results`. Set the winner with `moe_config.backend` and `TRTLLM_FORCE_COMM_METHOD` as in *Configuration Options*.

Search axes and further recipes: [`BENCH_MOE_USER_GUIDE.md`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tests/microbenchmarks/bench_moe/BENCH_MOE_USER_GUIDE.md).

Historical cross-validation against end-to-end disaggregated serving is detailed in *Appendix*. The five-model sweep above measures the MoE module only.

## Advanced Techniques

The two techniques below go beyond picking a configuration: they change how experts are placed or how their weights move, and each targets a cost that the options above cannot remove.

### Expert Parallelism Load Balancer (EPLB)

Expert Parallelism Load Balancer (EPLB), introduced in [DeepSeek-V3](https://arxiv.org/abs/2412.19437), is proposed to remove the straggler effect caused by uneven expert activation under large-scale expert parallelism, where the ranks holding the most-activated experts dominate the latency of the whole module while the rest idle. It replicates hot experts and packs the resulting slots onto ranks so that the expected load is even, deriving the assignment from measured routing statistics.

It is recommended to enable EPLB on MoE models when expert parallelism is large (`ep_size` typically `> 8`), the MoE is a significant fraction of runtime, and ranks are imbalanced. This setting usually corresponds to the decode phase of a disaggregated deployment.

EPLB can use an offline plan or recompute the placement online. Offline EPLB is suitable when the traffic pattern is known and stable. Online EPLB is for production when the traffic mix can drift, because hot experts differ across datasets and requests. The online path follows that drift without regenerating a placement. The cost is a full host copy of the experts, background weight-update threads, and platform requirements (GDRCopy, huge pages). At small per-GPU batches, the statistics and update work may not hide behind the MoE GEMMs.

Online EPLB sets host copy threads per GPU to `min(16, max(4, cpu_count_per_gpu / 2))` by default. Set `TLLM_LOAD_BALANCE_NUM_COPY_THREADS` to override this count. For DeepSeek-R1 NVFP4 at `dep32` (9 slots per rank, `layer_updates_per_iter: 1`) on a GB300 generation server, `TLLM_LOAD_BALANCE_NUM_COPY_THREADS=8` reduces CPU contention. The safe thread count depends on expert bytes copied per iteration (`slots_per_rank × layer_updates_per_iter × bytes_per_expert`). Do not lower this cap for larger slot counts, `layer_updates_per_iter > 1`, or larger dtypes (FP8/BF16) without measuring copy stalls.

Usage: [`examples/wide_ep/ep_load_balancer/README.md`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/wide_ep/ep_load_balancer/README.md).

### Distributed Weight Data Parallelism (DWDP)

[Distributed Weight Data Parallelism (DWDP)](https://doi.org/10.48550/arXiv.2604.01621) targets layer-wise synchronization and token-exchange overhead in the prefill phase, where differences in sequence lengths and KV-cache hits can leave workers waiting for the slowest rank. DWDP keeps a resident subset of experts on each worker and asynchronously prefetches the remaining expert weights from its NVLink peers. Each worker computes on its own tokens, replacing synchronized token dispatch/combine with weight transfers that overlap with computation.

DWDP can be applied to the prefill phase of a serving system when the context batch is large enough for computation to hide the weight prefetch. Decode typically has too little computation to hide these transfers, so generation keeps the normal EP dispatch. Experimental cost of DWDP is a TTFT regression, from a lower service rate on the context stage, plus extra prefetch memory: each rank stores only its local experts, but adds `num_prefetch_slots` prefetch slots (two by default) of about one layer of remote experts each; more slots let the prefetch run further ahead of the compute. DWDP cannot run on the same MoE path as EPLB. A disaggregated deployment can use DWDP on context servers and EPLB on generation servers.

Each worker of a DWDP group stores a contiguous range of the routed experts and prefetches the others. Leave `dwdp_config.num_experts_per_worker` and `num_prefetch_experts` at 0 (the default) for the balanced partition: each worker stores `floor` or `ceil` of `num_experts / dwdp_size` experts, the lower ranks the larger count, and no expert is stored twice. Set both for a strided partition, where worker `r` stores the experts `[r * num_prefetch_experts, r * num_prefetch_experts + num_experts_per_worker)`: `num_prefetch_experts` is the stride between consecutive workers, not a number of prefetched experts. With `N = dwdp_size`, a strided partition takes one of three forms:

- equal values whose ranges cover the experts exactly: `N * num_experts_per_worker == num_experts`;
- equal values whose last range is cut short at `num_experts` and still holds at least one expert: `(N - 1) * num_experts_per_worker < num_experts < N * num_experts_per_worker`;
- a smaller stride, whose ranges overlap, only when the last range ends exactly at `num_experts`: `(N - 1) * num_prefetch_experts + num_experts_per_worker == num_experts`.

Any other combination raises on every rank when the model is built, since the expert count comes from the model.

DWDP needs `moe_config.backend: CUTEDSL` (or `CUTEDSL_FC12`), or a tactic that names a CuteDSL NVFP4 implementation such as `cutedsl.grouped_gemm.nvfp4` or `fused_fc12`, and the launch is refused otherwise: it manages the MoE layers that run it with NVFP4 weights and no locality domains. Any other MoE layer, such as a BF16 MTP layer, keeps every expert on every rank, in memory the KV cache would otherwise get; the first such layer of each backend and reason logs a warning, and DWDP setup logs how many layers each reason covers.

Usage: [`examples/dwdp/README.md`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/dwdp/README.md) and [blog19](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog19_DWDP_Distributed_Weight_Data_Parallelism_for_High_Performance_LLM_Inference_on_NVL72.md).

#### Dense DWDP

Dense DWDP (prototype) applies the same idea to the dense weights of the MoE decoder layers: the attention, the shared expert, the router and the other dense weights of the MoE block, which every context rank otherwise holds in full. Each rank of the group keeps one row-shard of every covered layer, and dense DWDP gathers each layer into small staging slots two layers ahead of its use. Most of the replicated dense weights are freed for the KV cache. It applies to models whose decoder layers provide dense DWDP roots, currently Kimi-K3.

Dense DWDP frees memory; it does not by itself make a server faster. The gathers overlap with the compute of the layers before them, so with the same settings a server runs at about the speed it had without dense DWDP. The gain comes from spending the freed memory: raise `max_num_tokens` or the KV-cache share (`kv_cache_config.free_gpu_memory_fraction`) with it.

It runs in one of two modes:

- With expert DWDP, on the context servers of a DWDP group: the dense rows are sharded over the DWDP group, and the dense copies run on the copy stream of the expert prefetch, with its transfer.

  ```yaml
  dwdp_config:
    dwdp_size: 16
    enable_dense: true
  moe_config:
    backend: CUTEDSL
  disable_overlap_scheduler: true
  cuda_graph_config: null
  ```

- Without expert DWDP, on one attention-DP context instance: the dense rows are sharded over the attention-DP ranks of the instance, the copies run on a copy stream of their own, and the overlap scheduler may stay on.

  ```yaml
  tensor_parallel_size: 16
  enable_attention_dp: true
  dwdp_config:
    enable_experts: false
    enable_dense: true
  cuda_graph_config: null
  ```

`dwdp_config.copy_mode` picks the transfer of every DWDP copy, the expert prefetch and the dense gathers alike: `per_slice` (one copy-engine copy per slice), `batched` (one batched copy-engine copy per layer) or `gather` (the SM fabric gather kernel, which keeps SMs from the compute kernels while it runs). Left unset, the expert prefetch keeps its usual selection (`per_slice`, `batched` with `contention_opt`, `gather` with the `TRTLLM_DWDP_PREFETCH_GATHER` environment variable, which is deprecated), the dense copies follow it, and dense DWDP without expert DWDP uses `batched`. With `copy_mode: gather`, `dwdp_config.gather_kernel` picks the gather kernel: `register` or `tma` (bulk copies staged in shared memory, SM90 or newer). It replaces the deprecated `TRTLLM_DWDP_GATHER_KERNEL` environment variable, which still applies while `gather_kernel` is unset.

`LLM()` and `trtllm-serve` check these settings when they build the LLM arguments, and each worker checks its host before the model is built. Dense DWDP needs:

- eager execution: no `cuda_graph_config`, `torch_compile_config` or prefill CUDA graphs;
- no `sleep_config`, `lora_config` or `speculative_config`;
- `enable_locality_domains` off, and pipeline and context parallel size 1;
- FABRIC peer memory handles (multi-node NVLink systems);
- with expert DWDP, `dwdp_size > 1` and `disable_overlap_scheduler: true`, as expert DWDP requires, and tensor parallel size 1;
- without expert DWDP, `enable_attention_dp: true` with `tensor_parallel_size > 1`, the MPI backend, and the gather kernel when `copy_mode` is `gather`. The expert DWDP fields (`dwdp_size`, `num_groups`, `num_experts_per_worker`, `num_prefetch_experts`, `contention_opt`, `num_prefetch_slots`) keep their defaults.

Every server of a DWDP group must set the same `enable_dense`: setup compares it in its first collective, and a disagreement, or a setup failure on any rank, makes every rank of the group raise. A server whose launch is refused exits before it reaches that collective, and its DWDP peers wait for it there: with the store rendezvous until `TRTLLM_DWDP_RENDEZVOUS_TIMEOUT_S` (1800 s by default), under MPI without a limit. When a group does not come up, look for a refused server among its logs. Dense DWDP is meant for context servers; on a generation server every decode step would gather every covered layer. `trtllm-serve` refuses `enable_dense` on a generation server (`--server_role GENERATION`, `TRTLLM_DISAGG_ROLE=generation`, or a generation server of a disaggregated MPI launch, on every rank before the launch splits) and warns on a server without the context role, so launch context servers with `--server_role CONTEXT` (a gRPC server, which takes no `--server_role`, with `TRTLLM_DISAGG_ROLE=context`). A Kimi-K3 server with expert DWDP and `enable_dense` off still runs the first collective of dense setup at startup, so that a group whose servers disagree fails at once.

## Appendix

### MoE Perf Dashboard

The **MoE Perf Dashboard** publishes the latest sweep results for typical workloads on key models. The backend recommendations in this guide are based on the `1.4.0rc3` sweeps. Browse it at [MoE Perf Dashboard](./moe-perf-dashboard.md).

MoE configurations used for the `1.4.0rc3` backend recommendations

| Model | `num_experts` | `top_k` | `hidden_size` | `intermediate_size` |
|---|---|---|---|---|
| DeepSeek v4.1 Flash | 384 | 6 | 5120 | 2304 |
| Kimi K3.1 Pro | 896 | 16 | 3584† | 3072 |
| GLM 5.3 Flash | 288 | 8 | 4096 | 2048 |
| MiniMax M3.1 Flash | 128 | 4 | 6144 | 3072 |
| Inkling 2 Small | 384 | 8 | 4608 | 2304 |

† For latent/pooled MoE models, `hidden_size` is the routed-expert input width rather than the checkpoint's top-level model hidden size.

### Cross Validation of Microbenchmark with End-to-end Performance

The microbenchmark ranks MoE configurations by module latency, without serving the full model. The end-to-end validation below uses the previous set of key models.

#### Baseline: the Pareto serving configuration

The **baseline** is the MoE configuration on the **Pareto Curve** of the [InferenceX](https://inferencex.com) Dashboard. The curve comes from InferenceX's public benchmark (fixed ISL/OSL, sweeping concurrency and parallelism), and each point is Pareto-optimal for system throughput and per-user interactivity (`tps_per_user`).

These configurations are published in [InferenceX](https://github.com/SemiAnalysisAI/InferenceX):
- [Dashboard](https://inferencex.com): each point's tooltip shows the recipe (model, framework, precision, parallelism, ISL/OSL, concurrency) and a link to the GitHub Actions run.
- [`nvidia-master.yaml`](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/configs/nvidia-master.yaml): lists the disagg topology (`num-worker`, `tp`, `ep`, `dp-attn`, ISL/OSL, concurrency) and the `CONFIG_FILE` path.
- [`NVIDIA/srt-slurm`](https://github.com/NVIDIA/srt-slurm): the `CONFIG_FILE` YAML holds the serving configuration (`moe_config.backend`, EP/TP, CUDA Graph, batch, MTP), for example [`ctx1_gen4_tep8_batch1_eplb0_mtp3.yaml`](https://github.com/NVIDIA/srt-slurm/blob/sa-submission-q2-2026/recipes/trtllm/gb300-fp4/1k1k/mtp/ctx1_gen4_tep8_batch1_eplb0_mtp3.yaml).

#### How a Pareto point is compared to `bench_moe` microbenchmark?

Each serving case `(ISL, OSL, instance layout, batch, MTP, concurrency)` is mapped to a `bench_moe` shape: the same model configuration, quantization, hardware, world size, `num_tokens` of the MoE forward, and CUDA Graph on or off. Candidates with the same deployed attention parallelism (DP or TP) are then ranked by module latency (`score_ms`, lower is better).

The deployed MoE config is compared with that best `bench_moe` candidate and labeled **Match** if they are the same, **Mismatch** otherwise. Each Mismatch is evaluated in disaggregated serving with both the Pareto-curve configuration and the `bench_moe` candidate, and compared on `tps_per_user` (tokens per second per user).

- **Improvement**: the `bench_moe` candidate raises `tps_per_user` by more than 3%.
- **Flat**: the change is within ±3%.
- **Regression**: the `bench_moe` candidate lowers `tps_per_user` by more than 3%.

| Model | Hardware | Match | Mismatch | Improvement | Flat | Regression | Regression after Perfect Routing |
|---|---|---|---|---|---|---|---|
| DeepSeek-V4-Pro | GB300 | 92/108 (85.19%, prefill 54/54, decode 38/54) | 16/108 | 9/16 | 6/16 | 1/16 | 0/16 |
| Kimi-K2 | GB200 | 33/50 (66%, prefill 25/25, decode 8/25) | 17/50 | 4/17 | 10/17 | 3/17 | 0/17 |
| Kimi-K2 | GB300 | 35/50 (70%, prefill 25/25, decode 10/25) | 15/50 | 1/15 | 13/15 | 1/15 | 0/15 |
| GLM-5 | GB200 | 75/92 (81.52%, prefill 43/46, decode 32/46) | 17/92 | 3/17 | 13/17 | 1/17 | 0/17 |
| GLM-5 | GB300 | 36/90 (40.00%, prefill 1/45, decode 35/45) | 54/90 | 5/54 | 49/54 | 0/54 | 0/54 |
| DeepSeek-R1 | GB200 | 92/104 (88.46%, prefill 49/52, decode 43/52) | 12/104 | 5/12 | 7/12 | 0/12 | 0/12 |

Regression cases are re-run with **perfect routing** (balanced expert load). They go to zero in the table, indicating the end-to-end gap came from router skew, as `bench_moe` ranks under balanced expert load.

```{toctree}
:hidden:
:maxdepth: 1

moe-perf-dashboard.md
```
