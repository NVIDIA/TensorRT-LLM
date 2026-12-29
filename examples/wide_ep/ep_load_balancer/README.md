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

> **Host copy threads (`TLLM_LOAD_BALANCE_NUM_COPY_THREADS`):** Online EPLB sets host copy threads per GPU to `min(16, max(4, cpu_count_per_gpu / 2))` by default. Set `TLLM_LOAD_BALANCE_NUM_COPY_THREADS` to override this count. On a GB300 generation server running DeepSeek-R1 NVFP4 at `dep32` (9 slots per rank, `layer_updates_per_iter: 1`), `TLLM_LOAD_BALANCE_NUM_COPY_THREADS=8` reduces CPU contention. The safe count depends on expert bytes copied per iteration (`slots_per_rank × layer_updates_per_iter × bytes_per_expert`). Do not lower this cap for larger slot counts, `layer_updates_per_iter: 2`, or larger dtypes (FP8/BF16) without measuring copy stalls.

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
* **Models**: an architecture listed in `moe_model_arch_list` (see [`load_balancer`](../README.md#load_balancer)) with NVFP4 MoE weights, as `MEGAMOE_CUTEDSL` requires. A Modeling V2 target serves `mode: adaptive` only if it declares it (`@MoeLoadBalancer.supported`), as the Kimi K3.1 SM107 dep16 target does. The model can have at most 384 routed experts, and the expert count must be divisible by the EP size.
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

Adaptive EPLB (`mode: adaptive`, prototype, off unless configured) balances the decode steps of a run. Offline and online EPLB place experts for a load averaged over a long period; adaptive EPLB follows the load of individual decode windows. Every expert keeps one copy on its home rank, and the slots beyond one per expert hold replicas of hot experts:

1. Every MoE layer counts its routed tokens per expert on the GPU, in the launch that maps them to slots, so CUDA graphs capture the counting. A statistics window ends when about `rows_per_expert` rows per expert are counted (a few decode steps at large batches, a few dozen at small ones); a window sized on a light batch, such as the tail of a burst, closes early once the ranks agree that the rows counted so far suffice.
2. At the end of a window, the ranks gather the statistics, and a decision process on every rank plans a new placement per layer and prices it with a time model of the MoE backend's kernels. All ranks reach the same decision.
3. A layer is installed only when its predicted gain, counted over the decode steps the running requests still have, repays the measured cost of copying its experts, and the new placement also gains on the latest earlier window it was not planned on. The copies go over MNNVL memory into free slots, so tokens always route to valid weights; ranks can switch to the new routing a forward apart.
4. After an install, the runtime compares the step times of the same steady batch before and after it, and returns layers that got slower, or fell short of the predicted gain without being clearly faster, to their previous layouts without copying (window reason `rollback`). A later decision of the same bucket and kind must first overcome the shortfall.

An example configuration for a model with 384 routed experts on 32 GPUs:

```bash
cat > ./config_adaptive.yaml <<EOF
tensor_parallel_size: 32
moe_expert_parallel_size: 32
enable_attention_dp: true
moe_config:
    backend: MEGAMOE_CUTEDSL
    load_balancer:
      mode: adaptive
      num_slots: 512    # 384 experts + 4 replica slots on each of 32 EP ranks, at most half of them filled
EOF
```

The fields (`mode`, `num_slots`, `balance`, `rows_per_expert`, `time_model`, `calibration_cache_dir`) and their defaults are described in `MoeAdaptiveLoadBalancerConfig` (`tensorrt_llm/llmapi/llm_args.py`) and in the generated [serve config schema](../../../tensorrt_llm/schemas/trtllm-serve-config.schema.json). Beyond those descriptions:

* **`num_slots`**: required and divisible by the EP size. With `balance: on` it must leave every EP rank at least two replica slots, so at least the expert count plus `2 * ep_size` (448 for 384 experts at EP32); `balance: off` needs only the expert count. A placement fills at most half of the replica slots (rounded up per rank), so in the example at most 64 of the 128 replica slots hold replicas at any time.
* **`balance`**: `off` keeps the replica slots configured but runs every balanced MoE layer as without a load balancer: no route table lookup, statistics or runtime. The Kimi K3.1 SM107 dep16 target (see [Modeling V2 targets](#modeling-v2-targets)) then allocates only its home slots (56 per rank), so the replica slots take no memory.
* **`rows_per_expert`**: an average per expert, not a minimum for each, so under skewed routing a cold expert can have few. At a low load per expert (many experts, such as the 896 of Kimi K3.1, at a modest batch) windows are long and decisions come late; lowering it shortens them but makes the measured load noisier (about 1/sqrt(`rows_per_expert`), 4.4 % at the default 512).
* **`time_model`**: `auto` reads the calibration of this run from `calibration_cache_dir` (default `adaptive_eplb` under `TRTLLM_CACHE_DIR`), which must match the GPU, EP group, slots, kernels and every decode bucket of the deployment; otherwise it is measured on a live MoE layer in the CUDA graph warmup, before capture (seconds per decode bucket), and cached. `off` keeps adaptive EPLB off.

Adaptive EPLB has the following constraints:

* **Backend**: a MoE backend that declares `supports_adaptive_eplb`, currently `MEGAMOE_CUTEDSL`, which means NVFP4 experts. A model whose MoE layers all run on other backends (MXFP8 or MXFP4 experts) is refused at start-up; a single such layer, such as a draft layer, runs as plain EP outside the balancer. A draft with `speculative_config.moe_backend` and `moe_tactic` unset inherits `MEGAMOE_CUTEDSL`; with an explicit `moe_backend: AUTO`, or a `moe_config.tactic` on the target and no draft override, an eligible NVFP4 draft can stay plain EP. Set `speculative_config.moe_tactic: cutedsl.mega_moe` to run it inside the balancer.
* **Parallelism and GPUs**: expert parallelism (`moe_expert_parallel_size` greater than 1) without the MoE smart router, and an expert count divisible by the EP size. `MEGAMOE_CUTEDSL` needs MoE tensor parallelism 1 and, with attention DP, an EP size equal to the attention parallel size (as in the example). All EP ranks must be in one NVLink domain (one node, or the nodes of one MNNVL domain), because the expert weights live in MNNVL memory that every rank maps; otherwise adaptive EPLB logs why and stays off.
* **Workload**: it balances the generation steps. The intended deployment is the generation server of disaggregated serving, where it balances every step (a step with context requests runs on the installed placement and counts only its generation rows). An aggregated server may turn it on, mostly for benchmarking: it then balances only the steps without context tokens, and a step in which any rank runs context tokens counts nothing. A context server of disaggregated serving refuses `mode: adaptive` at start-up. On a generation server that replays each new request's last prompt tokens (DeepSeek-V4.1's `bounded_replay_on_generation`, a prototype option off by default), a window with both decode and replay steps weights the calibrated buckets of those launches.
* **Calibration failures**: a bucket whose held-out loads disagree with the fit has no trusted time model: no layout decision is made while the batch runs in that bucket, and the other buckets keep balancing. When no bucket holds, adaptive EPLB logs why and stays off, and the layers serve their home layouts.
* **Batch sizes**: a window weights the calibrated buckets its counted forwards ran in, each calibrated on the MoE kernel they launched: an eager forward between two calibrated buckets is priced on the bucket whose kernel it launched, and decides nothing when no bucket was calibrated on that kernel (reason `no_kernel_calibration`) or when any active bucket failed its hold-out check (reason `untrusted_calibration`). A window with a forward beyond the largest calibrated bucket or kernel (a forward that takes more than one launch, when `moe_config.max_num_tokens` is below its tokens), or with more than 64 distinct launch shapes across buckets, decides nothing (reasons `beyond_calibration` and `mixed_buckets`), and the placements in use stay.
* **Failures**: an error of the runtime, including EP ranks that reach different decisions and a rank whose decision process fails or times out at an ask, is logged and turns adaptive EPLB off on every EP rank for the rest of the run; the placements in use keep serving. An idle server does not turn it off: the statistics rendezvous waits for the peers' next forwards (logging one warning after 30 minutes) and cancels cleanly on shutdown. A stop that only one rank sees (a failed or unanswered `copied` ask after the copies of an update, or an error in that rank's main-thread boundary) leaves its peers waiting there until shutdown, with the placements in use and `enabled` still 1; an incomplete runtime close fails executor shutdown across all ranks.
  A TCPStore request timeout during the statistics rendezvous stops only that rank's statistics worker. Peers still waiting for `go` may keep polling until shutdown with `enabled` still 1. Peers already in the Gloo all-gather are subject to its five-minute timeout.
* **Decision records**: the runtime keeps one record per decision at any log level (window, reason, predicted gain in ms per step, moved layers, replicas, imbalance, step check), at most 4,096, and the iteration stats gain the keys of the last decision.
* **Router paths**: `MEGAMOE_TACTIC_AUTOTUNE=1` keeps the in-kernel router path off. For a multi-replica expert the router picks the replica by token row and the separate route op by the order inside the block, so the per-slot load can differ slightly between the two. The counting paths are in the [MoE Developer Guide](../../../tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md).
* **Memory**: a replica slot holds one expert of every balanced layer, so each costs `layers * expert bytes` on every GPU: about 1.6 GiB for Kimi K3.1 Pro NVFP4 (92 layers of 17.7 MiB) and 2.1 GiB for DeepSeek-V4-Pro NVFP4 (61 layers of 35.4 MiB). The replica slots, route tables and statistics are allocated before the KV cache is sized, so the KV cache gets that much less memory (`free_gpu_memory_fraction` needs no change); choose `num_slots` by the KV-cache capacity the deployment needs. The decision process runs on the CPU. A calibration measured in the CUDA graph warmup uses transient device memory and returns it before the capture; when the KV-cache estimation is skipped, the KV cache does not account for it.
* **MegaMoE workspaces**: an existing limitation of the MegaMoE backend, with or without a load balancer: it allocates a launch bucket's local workspace at the bucket's first launch, and its warmup frees them. The KV-cache estimate counts only the buckets launched again afterwards (the decode buckets and the largest); a bucket between them is allocated while serving, from the memory that `free_gpu_memory_fraction` leaves. Keep the largest bucket (the smaller of `moe_config.max_num_tokens` and `max_num_tokens`) at 1024 tokens per rank or below, or lower `free_gpu_memory_fraction` by those workspaces.

### When to turn it on

Turn adaptive EPLB on or off per deployment, by the rows each expert receives per decode step, which the requests per GPU alone do not give. The runtime has no row-count threshold: `rows_per_expert` only sizes the statistics window, and the calibrated time model decides whether a placement is installed. Balancing still has a fixed cost per step (the route table lookup and the kernel over the wider slot axis) that a step with few rows per expert may not earn back, so use `balance: off`, or leave the load balancer out, where no gain was measured. MegaMoE with top-k 16 is still marked experimental in the backend.

```text
rows per expert  =  EP * b * (1 + draft) * topk / E
   b = concurrent requests per rank   draft = draft tokens per request per step (speculative decoding)
   DeepSeek-V4: E = 384, topk = 6, draft = 3 (MTP with 3 draft tokens)
   Kimi K3.1:   E = 896, topk = 16, draft = 4 (DFlash2 k4; the Kimi NVFP4 targets always run DFlash2)
```

For any other deployment, `b = rows * E / (EP * (1 + draft) * topk)`. The entries below are measured points, not switches or fitted boundaries: "off" is where adaptive EPLB cost step time or did not pay, "on" is the range where it paid at every measured point, and nothing was measured between them. Each point is one run or a few (on Rubin, two runs at 91 and 146 rows per expert and one at the others), so read an entry as a direction, not a guarantee. The Rubin points (`b = 22` to `102` per rank) ran with the routing launch's slot map (`route_slot_map`), the GB300 and VR200 points on earlier revisions.

| Platform, model, speculative decoding | Off (rows per expert) | On (rows per expert) | Setting |
|---|---|---|---|
| GB300 (SM103) DeepSeek-V4, EP16 or EP32, MTP 3 | 16 (+0.3 % at EP16); 32 (-2.0 % to -3.5 %, not consistent across rounds) | 64 to 256 (-7.9 % to -25.4 % step time) | off at 32 or below; on from 64 |
| VR200 DeepSeek-V4, EP16 or EP32, MTP 3 | 16 (+0.3 % at EP16); 32 (-0.6 % at EP16, -2.7 % at EP32) | 64 to 256 (-6.4 % to -17.1 %) | off at 32 or below; on from 64 |
| Rubin (SM107) Kimi K3.1, EP16, DFlash2 k4, overlap scheduler on | none measured (smallest: 31) | 31 to 146 (b = 22 to 102; -1.0 % mean / -1.9 % median at 31; -2.7 % to -3.9 % across 46 to 146, with one 91-row run at +0.1 % untrimmed mean and -1.1 % median) | gains measured from 31 rows per expert (-1.0 % at 31; -2.7 % to -3.9 % from 46). With the overlap scheduler off, 46 to 146 stayed within the run-to-run variation of about ±2 % |

## Modeling V2 targets

A [Modeling V2](../../../tensorrt_llm/_torch/modeling_v2/README.md) target runs only the EPLB modes it implements. When a deployment sets `modeling_v2` (`auto` or `require`) together with `moe_config.load_balancer`, the engine builds a target only if the target implements the deployment's EPLB mode. Otherwise `auto` builds the built-in model, which implements every mode above, and `require` fails with the reason. Targets without a built-in model (Kimi K3.1 Pro and Nemotron Shortcut) have no fallback, so `auto` fails with the reason too and `off` is not available: run them with `modeling_v2: auto` or `require`.

| Target | EPLB modes | Layouts |
|---|---|---|
| DeepSeek-R1-0528 NVFP4 (`deepseek_v3/r1_0528_nvfp4__sm_10x__default`, SM100 and SM103) | static, online | attention DP with pure expert parallelism over 4, 8, 16, 32 or 36 GPUs (dep4, dep8, dep16, dep32, dep36). From dep16 on, the routed experts exchange tokens with an alltoall over multi-node NVLink (GB200 or GB300 NVL72), which those layouts need. dep36 runs as EPLB slots only, with a slot count 36 divides, such as 288. |
| Kimi K3.1 Pro NVFP4 (`kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16`, SM107) | adaptive | the dep16 generation (or aggregated) server; a context server refuses `mode: adaptive` |
| Nemotron Shortcut (`nemotron_shortcut`, SM90, SM100, SM103, and SM107) | static (BF16 on 8× SM90 >= 100 GiB, 2×8 PP2 × TP8 SM90, 4×/1×8 SM103, 2×4 SM100/SM103, and 4× SM107 >= 256 GiB; MXFP8/NVFP4 on SM90/SM100/SM103/SM107), online (MXFP8/NVFP4 on SM100 and SM103 only) | static: admitted layouts with EP > 1 (single-node on SM90/SM100/SM103/SM107, where SM90 < 100 GiB requires 8 GPUs for MXFP8/NVFP4 and 2×8 BF16 PP2 × TP8; 2×4 BF16 on SM100/SM103; 1×8 BF16 on SM103); online (`moe_tensor_parallel_size: 1` on SM100/SM103 only; refused with `prefill_cuda_graph_backend: breakable`): NVFP4 at `tp4_ep4`, `dep4`, `tp2_ep2`, `dep2`; MXFP8 at `tp4_ep4` (SM100/SM103) and `tp2_ep2` (SM103) |

Every other target declines EPLB, so those deployments run the built-in model. For Nemotron Shortcut, online EPLB needs about 213 GiB of `/dev/shm` per node for NVFP4 (234 GiB with MTP) and 390 GiB for MXFP8 (see [Host OOM](../README.md#host-oom)), and with one-model MTP any explicit `initial_global_assignments` must include the MTP layer at index `num_hidden_layers`. A Kimi K3.1 deployment with `mode: adaptive` off the SM107 dep16 target fails: on SM100 and SM103 routing refuses `mode: adaptive`, and `moe_config.backend: MEGAMOE_CUTEDSL` for the NVFP4 export, with "adaptive EPLB for Kimi K3.1 is available on SM107 (dep16) only".

### Run EPLB on the Modeling V2 target

The steps below run the DeepSeek-R1-0528 NVFP4 target with EPLB at dep8: attention DP with 8-way expert parallelism, on two GB200 or GB300 trays. [Wide expert parallelism](#wide-expert-parallelism) takes them to the 32- and 36-way expert parallelism of the steps above. `modeling_v2: require` builds the target or fails with the reason it does not fit; with `auto`, a deployment the target does not fit runs the built-in model instead.

Set up the environment:

```bash
export MODEL_NAME=nvidia/DeepSeek-R1-0528-FP4
export MODEL_PATH=<YOUR_MODEL_PATH>
```

Prepare a dataset following the [benchmarking documentation](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/developer-guide/perf-benchmarking.md#preparing-a-dataset), for example:

```bash
trtllm-bench --model ${MODEL_PATH} prepare-dataset \
    --output ./dataset.json \
    token-norm-dist \
    --num-requests 4096 \
    --input-mean 1024 --output-mean 1024 \
    --input-stdev 0 --output-stdev 0
```

#### Static EPLB

1. Collect the expert statistics on the built-in model. The Modeling V2 target does not record them, and the built-in model routes with the same router, so its statistics describe the same load. Quote `"off"`: YAML reads a bare `off` as `false`.

   ```bash
   export EXPERT_STATISTIC_PATH=./expert_statistic
   export EXPERT_STATISTIC_ITER_RANGE=100-200

   cat > ./config_stats.yaml <<EOF
   modeling_v2: "off"
   enable_attention_dp: true
   EOF

   trtllm-llmapi-launch \
   trtllm-bench --model ${MODEL_NAME} \
       --model_path ${MODEL_PATH} \
       throughput \
       --tp 8 \
       --ep 8 \
       --config ./config_stats.yaml \
       --kv_cache_free_gpu_mem_fraction 0.75 \
       --dataset ./dataset.json \
       --warmup 0 \
       --eos_id -1
   ```

2. Generate the placement for 8 ranks and 288 slots (36 slots a rank: 32 experts and 4 replicas), then stop counting:

   ```bash
   python report_load_statistics.py --expert_statistic_path $EXPERT_STATISTIC_PATH
   python generate_eplb_config.py \
       --ep_size 8 \
       --num_slots 288 \
       --expert_statistic_path $EXPERT_STATISTIC_PATH \
       --output_path ./moe_load_balancer.yaml
   unset EXPERT_STATISTIC_PATH EXPERT_STATISTIC_ITER_RANGE
   ```

3. Run the Modeling V2 target with the placement. The target runs an FP8 KV cache only.

   ```bash
   cat > ./config_v2_static.yaml <<EOF
   modeling_v2: require
   enable_attention_dp: true
   kv_cache_config:
     dtype: fp8
   moe_config:
     load_balancer: ./moe_load_balancer.yaml
   EOF

   trtllm-llmapi-launch \
   trtllm-bench --model ${MODEL_NAME} \
       --model_path ${MODEL_PATH} \
       throughput \
       --tp 8 \
       --ep 8 \
       --config ./config_v2_static.yaml \
       --kv_cache_free_gpu_mem_fraction 0.75 \
       --dataset ./dataset.json \
       --warmup 0 \
       --eos_id -1
   ```

   The log names the target on every rank: `modeling_v2: building tensorrt_llm._torch.modeling_v2.models.deepseek_v3.r1_0528_nvfp4__sm_10x__default.modeling.ModelingV2DeepseekR10528Nvfp4Sm10xDefault on all 8 rank(s)`.

   To serve the same deployment:

   ```bash
   trtllm-llmapi-launch \
   trtllm-serve ${MODEL_PATH} \
       --tp_size 8 \
       --ep_size 8 \
       --config ./config_v2_static.yaml \
       --host 0.0.0.0 \
       --port 8000
   ```

#### Online EPLB

Online EPLB starts from the default placement and moves experts while serving, two layers an iteration here:

```bash
cat > ./moe_load_balancer_online.yaml <<EOF
num_slots: 288
layer_updates_per_iter: 2
EOF

cat > ./config_v2_online.yaml <<EOF
modeling_v2: require
enable_attention_dp: true
kv_cache_config:
  dtype: fp8
moe_config:
  load_balancer: ./moe_load_balancer_online.yaml
EOF

trtllm-llmapi-launch \
trtllm-bench --model ${MODEL_NAME} \
    --model_path ${MODEL_PATH} \
    throughput \
    --tp 8 \
    --ep 8 \
    --config ./config_v2_online.yaml \
    --kv_cache_free_gpu_mem_fraction 0.75 \
    --dataset ./dataset.json \
    --warmup 0 \
    --eos_id -1
```

The balancer writes expert weights into GPU memory from the host. Grace systems (GB200, GB300) have that built in; x86 systems need GDRCopy, with a `gdrdrv` kernel module that matches the GDRCopy library.

#### dep4

On one GB200 or GB300 tray, generate the placement with `--ep_size 4` and run with `--tp 4 --ep 4` (`--tp_size 4 --ep_size 4` for `trtllm-serve`). 288 slots give 72 slots a rank.

#### Wide expert parallelism

From dep16 on, the target's routed experts exchange tokens with an alltoall over multi-node NVLink rather than gathering every rank's tokens, so dep16, dep32 and dep36 run on 4, 8 and 9 GB200 or GB300 trays of one NVL72 domain. The statistics of step 1 serve any EP size: generate the placement for the one you deploy at, for example 32 ranks,

```bash
python generate_eplb_config.py \
    --ep_size 32 \
    --num_slots 288 \
    --expert_statistic_path ./expert_statistic \
    --output_path ./moe_load_balancer.yaml
```

and run the same configuration files with `--tp 32 --ep 32` (`--tp_size 32 --ep_size 32` for `trtllm-serve`). 288 slots give 18, 9 and 8 slots a rank at dep16, dep32 and dep36. dep36 runs as EPLB slots only: 256 experts do not split over 36 ranks, so a dep36 deployment needs `moe_config.load_balancer` with a slot count 36 divides, such as 288.

#### Limits

- The target runs EPLB at dep4, dep8, dep16, dep32 and dep36: attention DP with pure expert parallelism, from dep16 on over multi-node NVLink only. With EPLB at any other layout, or a slot count the EP size does not divide, `auto` runs the built-in model and `require` fails, naming the reason.
- Static and online EPLB only. Under per-layer dynamic EPLB, `modeling_v2: auto` runs the built-in model and `modeling_v2: require` fails.
- The statistics in step 1 come from the built-in model.
