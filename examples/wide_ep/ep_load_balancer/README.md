# Expert Parallelism Load Balancer (EPLB)

Effective load balancing is crucial when leveraging large-scale expert parallelism. As described in the [DeepSeek-V3 paper](https://arxiv.org/abs/2412.19437), redundant experts can be introduced to rebalance the workload across GPUs. This mechanism is known as the Expert Parallelism Load Balancer ([EPLB](https://github.com/deepseek-ai/EPLB)).

## Offline EP Load Balancer

### Step 1: Run Inference and Collect Statistics

To generate the necessary statistics for load rebalancing, run your model on a target dataset and count the routed expert IDs during inference. Once the counting is complete, the statistics will be saved for further processing. In this example, we use `deepseek-ai/DeepSeek-R1`.

Set up some environment variables:

```bash
export MODEL_NAME=deepseek-ai/DeepSeek-R1
export MODEL_PATH=<YOUR_MODEL_PATH>
# Set the expert statistic data path
export EXPERT_STATISTIC_PATH=./expert_statistic
# Enable counting of routed expert IDs from iteration 100 to iteration 200
export EXPERT_STATISTIC_ITER_RANGE=100-200
```

Prepare a dataset following the [benchmarking documentation](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/developer-guide/perf-benchmarking.md#preparing-a-dataset) and save it as `./dataset.json`.

Run 32-way expert parallelism inference on the prepared dataset. Please refer to the [LLM API MGMN example](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/llm-api/llm_mgmn_trtllm_bench.sh) for details on running `trtllm-bench` on Slurm.

```bash
cat > ./config.yaml <<EOF
enable_attention_dp: true
cuda_graph_config: {}
moe_config:
    backend: CUTEDSL
    max_num_tokens: 8192
EOF

trtllm-llmapi-launch \
trtllm-bench --model ${MODEL_NAME} \
    --model_path ${MODEL_PATH} \
    throughput \
    --tp 32 \
    --ep 32 \
    --config ./config.yaml \
    --kv_cache_free_gpu_mem_fraction 0.75 \
    --dataset ./dataset.json \
    --warmup 0 \
    --eos_id -1
```

After inference, review the dumped statistic files in `$EXPERT_STATISTIC_PATH`. For each layer and iteration, the load imbalance can be measured using simple metrics such as the standard deviation or the imbalance ratio. Given the routed token counts for all ranks, the imbalance ratio is defined as $(max - mean) / mean$, which represents the excessive workload received by the hottest rank. A perfectly balanced load would have an imbalance ratio of 0. Run the [`report_load_statistics.py`](./report_load_statistics.py) script:

```bash
python report_load_statistics.py --expert_statistic_path $EXPERT_STATISTIC_PATH
```

The output would look like:

```txt
Load statistics:
           mean         std  imbalance-ratio
3        1024.0  187.955200         0.498043
4        1024.0  202.728516         0.537602
5        1024.0  209.339981         0.458676
...
58       1024.0  570.880676         2.461014
59       1024.0  341.339447         0.717498
60       1024.0  381.045471         1.119648
average  1024.0  491.651199         1.564272
```

The metrics are computed at each iteration and then averaged. The load imbalance is significant — on average, the hottest rank receives 1.56 times more routed tokens than the mean.

### Step 2: Generate the EPLB Configuration

Use the provided [`generate_eplb_config.py`](./generate_eplb_config.py) script to convert the collected statistics into an EPLB configuration file. Specify the target expert parallelism size (`--ep_size`) and the total number of slots (`--num_slots`) that will be used for deployment. One potential strategy is to maintain 8 expert slots per rank while increasing expert parallelism to 36 ways. This results in 32 redundant experts and 288 expert slots in total.

```bash
python generate_eplb_config.py \
    --ep_size 36 \
    --num_slots 288 \
    --expert_statistic_path $EXPERT_STATISTIC_PATH \
    --output_path ./moe_load_balancer.yaml
```

The `./moe_load_balancer.yaml` file would look like:

```yaml
initial_global_assignments:
  3: [138, 81, 60, ..., 69, 250, 77]
  4: [24, 243, 72, ..., 90, 251, 52]
  5: [120, 162, 246, ..., 14, 192, 171]
  ...
  58: [67, 70, 160, ..., 212, 103, 125]
  59: [45, 142, 152, ..., 99, 205, 49]
  60: [34, 162, 119, ..., 234, 26, 129]
num_slots: 288
layer_updates_per_iter: 0
```

`layer_updates_per_iter` is the number of layers of which the MoE weights are updated per iteration; `layer_updates_per_iter` of 0 means MoE weights are not updated during inference, so it is static EP Load Balancer.

`initial_global_assignments` is a dict that maps MoE layer index to a list of length 288 (`num_slots`); at layer `i`, the `j`-th expert slot is assigned with expert ID `initial_global_assignments[i][j]`. For each layer, every successive 8 expert slots are assigned to a rank.


### Step 3: Run Inference with the EPLB Configuration

Set up some environment variables:

```bash
# Set a new expert statistic data path
export EXPERT_STATISTIC_PATH=./expert_statistic_eplb
# Enable counting of routed expert IDs from iteration 100 to iteration 200
export EXPERT_STATISTIC_ITER_RANGE=100-200
```

Run 36-way expert parallelism inference with the EPLB configuration incorporated:

```bash
cat > ./config_eplb.yaml <<EOF
enable_attention_dp: true
cuda_graph_config: {}
moe_config:
    backend: CUTEDSL
    max_num_tokens: 9216
    load_balancer: ./moe_load_balancer.yaml
EOF

trtllm-llmapi-launch \
trtllm-bench --model ${MODEL_NAME} \
    --model_path ${MODEL_PATH} \
    throughput \
    --tp 36 \
    --ep 36 \
    --config ./config_eplb.yaml \
    --kv_cache_free_gpu_mem_fraction 0.75 \
    --dataset ./dataset.json \
    --warmup 0 \
    --eos_id -1
```

Run the [`report_load_statistics.py`](./report_load_statistics.py) script again:

```bash
python report_load_statistics.py --expert_statistic_path $EXPERT_STATISTIC_PATH
```

The output would look like:

```txt
Load statistics:
           mean        std  imbalance-ratio
3        1024.0  37.612328         0.081947
4        1024.0  42.367714         0.093256
5        1024.0  42.623219         0.092623
...
58       1024.0  49.167507         0.113420
59       1024.0  44.529514         0.092314
60       1024.0  48.408348         0.101029
average  1024.0  53.976442         0.115378
```

Clearly, the load is much more balanced now — on average, the hottest rank receives only about 0.11 times more routed tokens than the mean.

> **Note:** The expert ID counting could significantly hurt performance, so remember to disable it by unsetting `EXPERT_STATISTIC_ITER_RANGE` when running inference for benchmarking or production purposes.


## Online EP Load Balancer

Online EP Load Balancer is more suitable for production deployment needs to react timely to the online traffic changes. We still use 8 expert slots per rank and 36-way expert parallelism.

Prepare the EPLB configuration file:

```bash
cat > ./moe_load_balancer.yaml <<EOF
num_slots: 288
layer_updates_per_iter: 2
EOF
```

`layer_updates_per_iter` of 2 means that at each iteration, the MoE weights of 2 layers are updated dynamically according to the online statistics. Note that layers take turns, so any single layer is refreshed once per full cycle rather than at every iteration; see [Update Strategy](#update-strategy) for how the new placement is derived and how long a cycle is. Different from offline EP Load Balancer, `initial_global_assignments` is not important anymore, since the expert assignments will be properly and regularly updated during the inference. Hence, `initial_global_assignments` can be omitted in the configuration.

Run 36-way expert parallelism inference with the EPLB configuration incorporated:

```bash
cat > ./config_eplb.yaml <<EOF
enable_attention_dp: true
cuda_graph_config: {}
moe_config:
    backend: CUTEDSL
    max_num_tokens: 9216
    load_balancer: ./moe_load_balancer.yaml
EOF

trtllm-llmapi-launch \
trtllm-bench --model ${MODEL_NAME} \
    --model_path ${MODEL_PATH} \
    throughput \
    --tp 36 \
    --ep 36 \
    --config ./config_eplb.yaml \
    --kv_cache_free_gpu_mem_fraction 0.75 \
    --dataset ./dataset.json \
    --warmup 0 \
    --eos_id -1
```

> **Note:** Similar to offline EP Load Balancer, you can enable expert ID counting to verify the effectiveness of EPLB, but remember to disable it when running inference for benchmarking or production purposes.

> **Explanation on max_num_tokens of moe_config:** For Large Scale EP, there can be extreme conditions that all ranks send tokens to a single rank since they all want that expert.
In that case, that rank will have too many tokens to compute. In order not to make the hot rank OOM, there is one strategy that chunk the tokens if there are too much.
`max_num_tokens` of moe_config is the parameter that controls the max chunk size. However, this may have performance penalty if there is enough since batch size is smaller.
So by default, it is set to some value that all tokens can complete in one wave. However, if EP size is large, we may need to trade off that in order not to OOM or got other runtime errors due to lack of memory.
One good point is that if memory is OK, we can set `max_num_tokens` to `max_batch_size * ep_size` to make all generation requests can be processed in one chunk.
For example, if `ep_size` is 36 and `max_batch_size` is 256, we may set `max_num_tokens` to 9216.

### Update Strategy

Online EP Load Balancer re-derives each MoE layer's expert placement from live traffic. This section describes *what* it measures, *how* it turns that into a new placement, and *how often* a layer is refreshed. The mechanism that keeps the update from disrupting inference — expert slots, in-place weight writes that keep pre-captured CUDA Graphs valid, layer-wise updates on a background thread, and the host copy engine — is covered in the [tech blog](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog04_Scaling_Expert_Parallelism_in_TensorRT-LLM.md#online-ep-load-balancer).

#### What is measured

At each iteration, the GPU accumulates the number of tokens routed to every expert into a decayed load factor:

```text
load_factor[expert] = load_factor[expert] * 0.95 + tokens_routed_to[expert]
```

The decay factor is fixed at `0.95` and is not exposed as a configuration knob. A layer's load factor is reset to zero as soon as that layer's new placement is published, so each decision is based only on the traffic observed since that layer's previous update, with the most recent iterations dominating. Layers are decided independently, each from its own statistics.

#### How the new placement is derived

Two greedy steps run per layer:

1. **Replication** — every expert starts with one slot. Each remaining redundant slot is handed to the expert with the largest `load_factor / replica_count`, so the hottest expert keeps gaining replicas until the redundant slots are exhausted. If no traffic has been recorded yet, the slots are distributed evenly instead.
2. **Placement** — all replicas are sorted by per-replica load (`load_factor / replica_count`) in descending order, and each is assigned in turn to the rank that currently has the lowest accumulated load and still has a free slot.

At routing time, tokens that select an expert with multiple replicas are spread across those replicas round-robin, keyed on the token's position among the tokens selecting the same expert, with a per-block and per-rank starting offset. So replicas of a hot expert share its traffic instead of the first replica absorbing all of it.

#### How often a layer is updated

`layer_updates_per_iter` sets how many layers are updated per iteration, *not* how often a given layer is updated. Layers are spread round-robin over `ceil(num_moe_layers / layer_updates_per_iter)` iterations, and that plan then repeats, so each layer is refreshed once per full cycle. When every iteration in the plan carries the same number of layers, one idle iteration is appended to the cycle.

For DeepSeek-R1, which has 58 MoE layers:

| `layer_updates_per_iter` | Iterations per full refresh |
| --- | --- |
| 1 | 59 |
| 2 | 30 |
| 4 | 15 |

Raising the value shortens the cycle so placement tracks traffic shifts more closely, at the cost of moving more expert weights per iteration.

#### Worked example

Take 4 ranks, 8 experts and 3 slots per rank, giving 12 slots of which 4 are redundant. Suppose one layer reports these load factors, whose mean per rank is 65:

```text
load_factor = [100, 80, 20, 20, 10, 10, 10, 10]
```

Without balancing, two consecutive experts per rank would give `R0=180, R1=40, R2=20, R3=20` — the hottest rank carries 2.77x the mean.

**Replication.** The 8 experts take one slot each; the 4 redundant slots go to the largest `load_factor / replica_count` in turn: expert 0 (100) → 2 replicas of 50, expert 1 (80) → 2 replicas of 40, expert 0 (50) → 3 replicas of 33.3, expert 1 (40) → 3 replicas of 26.7. The resulting replica counts are `[3, 3, 1, 1, 1, 1, 1, 1]`.

**Placement.** The 12 replicas, sorted by per-replica load (33.3 x3, 26.7 x3, 20 x2, 10 x4), are each assigned to the least-loaded rank that still has a free slot:

```text
R0 = 33.3 + 26.7 + 10 = 70.0
R1 = 33.3 + 20.0 + 10 = 63.3
R2 = 33.3 + 20.0 + 10 = 63.3
R3 = 26.7 + 26.7 + 10 = 63.4
```

The hottest rank is now at 70.0 against a mean of 65, so the imbalance drops from 177% to 7.7%. The three replicas of expert 0 land on three different ranks and share its traffic. This example traces the algorithm on the given input rather than reporting measured performance; for measured results, see the [tech blog](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog04_Scaling_Expert_Parallelism_in_TensorRT-LLM.md#online-ep-load-balancer-1).


## Per-Layer Dynamic EP Load Balancer

Offline EPLB keeps one expert placement for the whole run, and online EPLB refreshes `layer_updates_per_iter` layers per iteration from decayed statistics. Per-layer dynamic EPLB instead re-plans every MoE layer on every forward pass, from the routing of that pass:

1. Each rank keeps its own `num_experts / ep_size` experts and has `(num_slots - num_experts) / ep_size` helper slots. By default (`helper_slot_mode: per_layer_resident`) every MoE layer has its own helper slots; with `shared_banks`, all MoE layers alternate between two shared helper banks.
2. Before a layer's experts run, a GPU scheduler (HALO-Q) exchanges routed-token counts across the EP ranks, picks the hot experts to copy into helper slots, and maps every routed token to a resident or helper slot.
3. The same kernel then moves the picked expert weights over NVLink on a high-priority auxiliary stream, while the main stream runs other work such as input quantization and, for DeepSeek-V4, the shared experts. By default, an expert that a helper slot already holds from that layer's previous forward pass is not copied again.
4. The MoE kernel reads a helper slot only after its weights are marked ready.

Expert weights are not staged in host shared memory, so the GDRCopy and shared-memory setup that online EPLB needs does not apply.

An example configuration for a model with 384 routed experts on 8 GPUs:

```bash
cat > ./config_per_layer_dynamic.yaml <<EOF
enable_attention_dp: true
cuda_graph_config: null
moe_config:
    backend: MEGAMOE_CUTEDSL
    load_balancer:
      mode: per_layer_dynamic
      num_slots: 416    # 384 experts + 4 helper slots on each of 8 EP ranks
      auxiliary_sms: 4  # optional; 4 is the default
      helper_slot_mode: per_layer_resident  # optional; the default
EOF
```

Pass it to `trtllm-bench` or `trtllm-serve` with `--config`, as in the examples above. The `load_balancer` section can also be a path to a YAML file with the same fields.

Per-layer dynamic EPLB has the following constraints:

* **Backend**: `MEGAMOE_CUTEDSL` only. `AUTO`, the default, resolves to it; any other explicit backend is rejected.
* **Models**: an architecture listed in `moe_model_arch_list` (see [`load_balancer`](../README.md#load_balancer)) with NVFP4 MoE weights, as `MEGAMOE_CUTEDSL` requires. The model can have at most 384 routed experts, and the expert count must be divisible by the EP size.
* **GPUs**: SM100, SM103 or SM107, with all EP ranks in one NVLink domain that supports multicast. The helper slots are CUDA fabric-handle allocations; with `halo_q` they are bound to NVLink multicast objects, with `halo_r` they are not (see below).
* **Parallelism**: attention DP (`enable_attention_dp: true`) with pure expert parallelism: `moe_expert_parallel_size` equals the number of GPUs, with no MoE tensor parallelism and no pipeline parallelism. The EP size must be even and between 2 and 32, and the MoE smart router (`moe_cluster_size` greater than 1) is not supported. Unlike `standard` mode, an unsupported model, an EP size of 1, or the smart router raises an error instead of silently disabling the load balancer.
* **CUDA graphs**: not supported for decode. A non-null `cuda_graph_config` is replaced with `null` and a warning is logged. `prefill_cuda_graph_backend: piecewise` is rejected. `breakable` requires `prefill_capture_num_tokens: [8192]` and `enable_attention_dp: true` with `planner: halo_q`, and neither with `planner: halo_r` (see below).
* **Launch queues**: CUDA must be initialized with `CUDA_SCALE_LAUNCH_QUEUES=4x`. The LLM API sets it automatically, in the main process and in every worker, before CUDA is initialized. If the process has already initialized CUDA when the LLM is created, construction fails; export `CUDA_SCALE_LAUNCH_QUEUES=4x` before starting such a process.
* **`auxiliary_sms`**: the number of SMs of the kernel that runs the replica planner and then the copy, one CTA per SM. It defaults to 4 with `halo_q` and 16 with `halo_r`, must be between 1 and 8 with `halo_q` and between 2 and 16 with `halo_r`, and must be lower than the GPU's SM count. Input quantization and, on the SM100 family, DeepSeek-V4's fused shared-expert kernel leave these SMs free, so planning and copying run alongside them.
* **`helper_slot_mode`**: `per_layer_resident` (the default) gives every MoE layer its own helper slots and skips copying experts that they still hold from the previous forward pass. It costs one helper set per MoE layer, about 6.4 GiB per GPU for DeepSeek-V4-Pro with 3 helper slots per rank. `shared_banks` has all MoE layers alternate between two shared helper banks and copies every helper expert in every forward pass.
* **Speculative decoding**: a one-model draft's MoE layers follow the same rule as the target's: every MoE layer that runs on `MEGAMOE_CUTEDSL` registers as one more per-layer dynamic layer after the target layers, is planned and load-balanced like them, and, with `per_layer_resident`, gets its own helper slots. DSpark drafters shipped inside an NVFP4 target checkpoint, such as `DeepSeek-V4-Pro-nvfp4-DSpark`, do so with NVFP4 draft experts. A draft layer runs under this load balancer only if its checkpoint experts are NVFP4: the `mtp.*` routed experts of the `DeepSeek-V4-Pro-NVFP4` checkpoint are MXFP4, which `MEGAMOE_CUTEDSL` does not serve, and no other backend consumes per-layer dynamic EPLB plans, so building that MTP layer fails with an `UnsupportedError` ("no MoE implementation can serve this layer") that lists each backend's reason. Without this load balancer, MTP on that checkpoint works: `speculative_config.moe_backend: AUTO` runs the MTP layer on TRTLLM-Gen while the other layers stay on `MEGAMOE_CUTEDSL` (without it, the MTP layer falls back to Cutlass).
* **DWDP**: not supported; `dwdp_config` must keep `dwdp_size` at 1.
* **Fields**: only `mode`, `num_slots`, `auxiliary_sms`, `helper_slot_mode` and `planner`. `num_slots` is required, must be greater than the expert count, and must be divisible by the EP size. `layer_updates_per_iter` and `initial_global_assignments` are `standard`-only and rejected in this mode.

### HALO-R planner

`planner` selects the replica planner and its weight copy. The default, `halo_q`, is described above. `planner: halo_r` replaces both, in one kernel on the same `auxiliary_sms` CTAs:

1. **Plan.** After the same routed-token count exchange, one warp computes the balanced target load and repeatedly moves the routed tokens of an overloaded rank's hottest experts to the lowest-indexed eligible rank that has room for them below that target. Each overloaded rank offers its 4 hottest experts; each receiving rank takes up to `(num_slots - num_experts) / ep_size` distinct experts, one per helper slot. Every rank computes the same plan, and every routed token is then mapped to its owner's resident slot or to a receiver's helper slot.
2. **Copy.** A relay copy moves each replicated expert over NVLink with ordinary unicast loads and stores. The receivers of an expert split its weights into 32 KiB slices; each receiver pulls its share from the owner and writes it into the helper slot of every receiver. Only the READY flag uses multicast: it is published through the same multicast READY row as with `halo_q`. The helper slots themselves are not bound to multicast objects, so per-layer helper slots add no multicast binds as the number of MoE layers grows.

```yaml
moe_config:
    backend: MEGAMOE_CUTEDSL
    load_balancer:
      mode: per_layer_dynamic
      planner: halo_r
      num_slots: 448     # 384 experts + 2 helper slots on each of 32 EP ranks
      auxiliary_sms: 16  # optional; 16 is the default with halo_r
```

**When to choose `halo_r`.** Choose it for large EP sizes, where helper slots are spread over many ranks. With `halo_q`, every helper set is bound to multicast objects, and `per_layer_resident` at EP32 (DeepSeek-V4-Pro) would exceed the multicast binding budget, so the slot pool rejects it at startup; `halo_q` therefore needs `shared_banks` there. `halo_r`'s helper sets have no multicast objects, so it keeps per-layer helper slots at EP32.

`planner: halo_r` works with both helper slot modes and adds these constraints:

* **Helper slots**: at most 4 per rank.
* **Parallelism**: an even EP size between 2 and 32, with at least 4 experts per rank.
* **`auxiliary_sms`**: between 2 and 16, 16 by default: CTA 0 plans while the others map routes, and then every CTA copies its share of the relay. More SMs give the relay more copy bandwidth and leave fewer to the fused shared-expert kernel.
* **`helper_slot_mode`**: `per_layer_resident` unless set (`halo_q` defaults to `shared_banks`). With `per_layer_resident`, every rank keeps the same table of the expert each helper slot of a layer holds, so the relay skips a receiver whose slot already holds its expert, and an expert that a receiver keeps stays in its slot. Hot weight reload is not supported.
* **Tokens**: the planner counts routed tokens in 24 bits, so `max_num_tokens` times the model's top-k must stay below 2^24 (16,777,216) per rank. Each MoE layer checks it when it binds its weights.
* **Prefill CUDA graphs**: `prefill_cuda_graph_backend: breakable` is supported. The MoE layers are captured, including the HALO-R kernel; the graph breaks only where the breakable runner already breaks (attention). Every layer call hands the device the same READY value and route target: every launch publishes READY 1, and the next launch of the layer waits for every rank's READY and resets the row before its count exchange; the route wait waits for the kernel's launch completion event, then for `auxiliary_sms`, and then resets its counter. A replay therefore needs no host bookkeeping, and eager calls and replays can be mixed. The capture pass runs each bucket for the first time under the serving MoE communication timeouts, so a layer's first eager launch at each bucket size waits up to the warmup timeout (`TRTLLM_MOE_COMM_WARMUP_TIMEOUT_SEC`, 1800 s by default) for its peers; the captured launches keep the serving timeout.
* **Failures**: a HALO-R kernel that cannot plan or route (a timeout waiting for a peer, an invalid route) stops the process with a CUDA error before any routes or helper weights it computed are used.

## Adaptive EP Load Balancer

Adaptive EPLB balances the decode steps of a run. Every expert keeps one copy on its home rank, and the slots beyond one per expert hold replicas of hot experts:

1. While the generation steps run, every MoE layer counts its routed tokens per expert on the GPU, in the same launch that maps them to slots, so CUDA graphs capture both. A statistics window lasts as many decode steps as it takes to count about 512 routed tokens per expert, a few steps at large batches and a few dozen at small ones.
2. At the end of a window, the ranks gather their statistics. A decision process on every rank plans a new placement per layer and prices it with a time model of the MoE backend's kernels. All ranks reach the same decision.
3. A layer is installed only when its predicted gain per step, counted over the decode steps the running requests still have, repays the measured cost of copying its experts (timed at start-up, then on every install). The new placement must also gain on the latest earlier statistics window that neither it nor the installed placement was planned on, when there is one. The rate at which installed placements fall behind the load sets how often the decisions run, not whether a layer is installed. The copies go into free slots on a copy stream, between peer ranks over MNNVL memory, and the new routing takes effect on all ranks at the same step.

An example configuration for a model with 384 routed experts on 32 GPUs:

```bash
cat > ./config_adaptive.yaml <<EOF
enable_attention_dp: true
moe_config:
    backend: MEGAMOE_CUTEDSL
    load_balancer:
      mode: adaptive
      num_slots: 512    # 384 experts + 4 replica slots on each of 32 EP ranks, at most half of them filled
EOF
```

Adaptive EPLB has the following constraints:

* **Backend**: a MoE backend that declares `supports_adaptive_eplb`, currently `MEGAMOE_CUTEDSL`; other backends are rejected when the model is built.
* **Time model**: the backend's time model gives only the structure of its kernels' time (a read per slot with rows, a cost per row and per extra tile); the costs are measured on the deployment's GPUs. With `time_model: auto` (the default) the start-up looks up the calibration of this run (GPU, EP group, slots, decode kernels) in `calibration_cache_dir`, by default `adaptive_eplb` under `TRTLLM_CACHE_DIR`; without one it times random slot loads on a live MoE layer during the CUDA graph warmup, before capture, which takes seconds per decode bucket, and caches the result. A bucket whose held-out loads disagree with the fit keeps adaptive EPLB off. `time_model: off` keeps adaptive EPLB off. Whenever no calibration holds, adaptive EPLB logs why and stays off: the MoE layers serve their home layouts.
* **GPUs**: all EP ranks in one NVLink domain (one node, or the nodes of one MNNVL domain): the expert weights live in MNNVL memory that every rank maps. Otherwise adaptive EPLB logs why and stays off.
* **Workload**: only steps whose batch holds generation requests alone are counted, so adaptive EPLB follows the decode load, as on the generation servers of disaggregated serving. Steps with context requests run on the installed placement without being counted.
* **Failures**: an error of the runtime, including EP ranks that reach different decisions, is logged and turns adaptive EPLB off for the rest of the run; the placements in use keep serving.
* **Parallelism**: expert parallelism (`moe_expert_parallel_size` greater than 1) without the MoE smart router; the expert count must be divisible by the EP size.
* **Fields**: `mode`, `num_slots`, `balance` (`off` serves the home slots as without a load balancer), `rows_per_expert`, `time_model`, `calibration_cache_dir` and the `calibration_*` sizes of the measurement. `num_slots` is required, must be at least the expert count, and must be divisible by the EP size. A calibration must hold for the GPU, the EP group, the slots, the kernels and every decode bucket of the deployment (its CUDA graph batch sizes and the largest batch its `max_batch_size` and `max_num_tokens` admit), else adaptive EPLB logs why and stays off.
* **Balancing off**: `balance: off` keeps the replica slots configured but runs every balanced MoE layer as without a load balancer: the backend launches the kernel of the expert count per rank on the home slots, with no route table lookup, statistics or runtime. Balancing pays a fixed cost per step (the route table lookup and the kernel over the wider slot axis) that a decode step with few tokens per GPU may not earn back. On DeepSeek-V4-Pro NVFP4 with MTP (3 draft tokens), attention DP and EP16 on four GB300 nodes of one NVL72 rack, natural-length decode over prompt sets A, B and A again, measured on an earlier revision of this change, the step time of adaptive EPLB minus no balancing (positive: balancing slower), two runs each, was: at 16 requests per GPU +0.06 to +0.48 ms in the A and return-to-A segments (not every run resolved above the run-to-run floor) and +0.07 to +0.08 ms in B; at 32, +0.17 to +0.22 ms in A and return-to-A and -0.02 to -0.03 ms in B; at 64, -0.23 to -0.32 ms in A and return-to-A and -1.07 to -1.09 ms in B; at 128, -1.17 to -1.32 ms in A and return-to-A and -2.85 to -2.91 ms in B. Set `off` for a deployment whose decode batches stay at the low end, where balancing measured slower.
* **Replica slots**: a placement fills at most half of the replica slots, `ep_size * ceil(r / 2)` of them for `r` replica slots per rank. The other half stays empty, so that every install has free slots to copy its new replicas into while the current replicas keep serving. In the example above, at most 64 of the 128 replica slots hold replicas at any time.

## Modeling V2 targets

A [Modeling V2](../../../tensorrt_llm/_torch/modeling_v2/README.md) target runs only the EPLB modes it implements. When a deployment sets `modeling_v2` (`auto` or `require`) together with `moe_config.load_balancer`, the engine builds a target only if the target implements the deployment's EPLB mode. Otherwise `auto` builds the built-in model, which implements every mode above, and `require` fails with the reason.

| Target | EPLB modes | Layouts |
|---|---|---|
| DeepSeek-R1-0528 NVFP4 (`deepseek_v3/r1_0528_nvfp4__sm_10x__default`, SM100 and SM103) | static | attention DP with pure expert parallelism over 4 or 8 GPUs (dep4, dep8) |

Every other target declines EPLB, so those deployments run the built-in model. To collect the expert statistics for `generate_eplb_config.py`, run the statistics pass with `modeling_v2: off`. The built-in model uses the same router, so its statistics describe the same load.
