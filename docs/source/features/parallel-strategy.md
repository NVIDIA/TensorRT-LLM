# Parallelism in TensorRT LLM

Parallelism across multiple GPUs becomes necessary when either
* the model cannot fit in a single GPU’s memory, or
* a single GPU cannot deliver the desired performance.

TensorRT LLM supports multiple parallelism strategies for deployment on both single and multiple nodes:
* **Tensor Parallel (TP)** - Shards model weights across GPUs
* **Pipeline Parallel (PP)** - Distributes model layers across GPUs
* **Data Parallel (DP)** - Replicates model across GPUs for different requests
* **Expert Parallel (EP)** - Distributes experts across GPUs for MoE models
* **Context Parallel (CP)** - Distributes context processing across GPUs
* **Wide Expert Parallel (Wide-EP)** - Advanced EP with load balancing for large-scale MoE models

## Overview of Parallelism Strategies

### Tensor Parallelism (TP)
Tensor parallelism splits the model weights across multiple GPUs. Each GPU holds a portion of the weights and processes the same input tokens, with results combined through communication.

**Best for:** Small batch sizes, memory-constrained scenarios

### Pipeline Parallelism (PP)
Pipeline parallelism distributes different layers of the model across multiple GPUs. Each GPU processes a subset of layers, with activations passed between GPUs.

**Best for:** Large models that don't fit in single GPU memory

### Data Parallelism (DP)
Data parallelism replicates the entire model across multiple GPUs. Each GPU processes different requests independently.

**Best for:** Large batch sizes, high throughput scenarios

### Expert Parallelism (EP)
Expert parallelism is specifically designed for Mixture of Experts (MoE) models, where different experts are distributed across GPUs.

**Best for:** MoE models with high expert count

### Context Parallelism (CP)
Context parallelism distributes the processing of long sequences across multiple GPUs.

**Best for:** Long context scenarios

### Wide Expert Parallelism (Wide-EP)
Wide-EP is an advanced form of expert parallelism that addresses the inherent workload imbalance in large-scale MoE models through intelligent load balancing and expert replication.

**Best for:** Large-scale MoE models like DeepSeek-V3/R1, LLaMA4, Qwen3

## Module-level Parallelism Guide

### Attention Module

TensorRT LLM supports two strategies for attention modules:

- **Tensor Parallelism (TP)** — best for small batch sizes
- **Data Parallelism (DP)** — best for large batch sizes

#### Tensor Parallelism (TP)

* The GEMM weights before and after the attention kernel are evenly sharded across GPUs, as are the attention `num_heads`.
* Exceptions:
  1. **DeepSeek-R1**: the `fused_A` GEMM is *not* sharded.
  2. **GQA / MQA / MLA**: if `num_heads < tensor_parallel_size`, the KV-cache is replicated on every GPU.

#### Data Parallelism (DP)

* All GEMM weights are **replicated** on every GPU.
* The KV-cache is **partitioned**, because different user requests are routed to different DP ranks.

#### How to Enable Attention Parallelism

To deploy a model with the above parallel strategies using `trtllm-serve` or run benchmarking with `trtllm-bench`, choose one of the following configurations and save it as `parallel_config.yaml`.

**TP-8:**

```yaml
tensor_parallel_size: 8
enable_attention_dp: false    # default
```

**DP-8:**

```yaml
tensor_parallel_size: 8
enable_attention_dp: true
```

Then set `--config parallel_config.yaml` in `trtllm-serve` or `trtllm-bench`.

### Multimodal encoders

`multimodal_config.encoder_data_parallel_size` (prototype) sets the number
of encoder replicas inside the LLM tensor-parallel group. Omitting it or
setting it to `null` preserves the model's existing encoder layout.

A positive value `N` gives each replica `tensor_parallel_size / N` ranks.
`N = 1` uses the full group for a single encoder, and
`N = tensor_parallel_size` gives each rank a complete encoder. Layers that
support tensor parallelism shard weights within the replica. Other towers,
including Gemma4 audio, Hugging Face Qwen2-VL vision, and the Gemma4 Unified
front ends, run the same weights on each rank of the replica.

The model must support encoder DP, `N` must divide `tensor_parallel_size`,
and both pipeline and context parallel sizes must equal 1. Ray accepts
`N = 1` and `N = tensor_parallel_size`. A worker that skips its encoder
has no encoder items to distribute or share. A worker with
`disable_mm_encoder: true` rejects prefill requests with raw media.

When replicas split a batch, each raw multimodal request needs item records
with `output_embedding_lengths` for every input modality. The executor
rejects a request that lacks these records before scheduling its forward.
Requests with attached embeddings skip the encoder.

| LLM attention | `enable_attention_dp` | `encoder_data_parallel_size` | Encoder |
|---|---|---|---|
| TP2 | `false` | `1` | TP2 |
| TP2 | `false` | `2` | DP2 |
| DP2 | `true` | `1` | TP2 |
| DP2 | `true` | `2` | DP2 |

```yaml
tensor_parallel_size: 2
enable_attention_dp: true
multimodal_config:
  encoder_data_parallel_size: 1  # Encoder TP2, with LLM attention DP2
```

This example was run with Qwen3-VL. The Qwen2.5-VL-7B checkpoint tests
covered encoder TP and DP with LLM attention DP off. A small Qwen2.5-VL
vision tower was also tested with LLM attention DP on.

With LLM TP, encoder DP distributes cache-miss items by physical encoder token
cost and gathers their embeddings in prompt order. With LLM attention DP and a
fully replicated encoder, each rank encodes only its own requests. With LLM
attention DP and encoder TP, all ranks participate in a common item-encoding
step, including ranks with only cache hits or no multimodal work. The ranks'
scheduled batches run together while they fit one encoder step
(`encoder_max_num_tokens` and `encoder_max_batch_size`). With multiple
replicas, the model receives all items assigned to its replica in one call
and batches them by modality. Owners whose batches exceed the combined
limit run in separate calls. CUDA payloads stay on the GPU, and only the owner
keeps the returned embeddings in its cache.

When encoder items are distributed or shared across ranks, startup rejects
`mm_encoder_only`, encoder CUDA graphs, and side-stream prefetch. Sharing
encoder TP across attention-DP ranks requires MM encoder item scheduling.
With attention DP and one independent encoder per rank, each rank keeps its
own items.

See the [multimodal support matrix](../models/supported-models.md) for model
coverage and the [model guide](../torch/adding_new_model.md#multimodal-encoder-parallelism)
for the encoder DP contract.

### FFN Module

#### Dense Models

Tensor Parallelism is supported for the FFN layers of dense models.

#### Mixture of Experts (MoE)

MoE replaces a single FFN with multiple experts. A router selects the top-k experts for each token and dispatches the corresponding hidden states.

TensorRT LLM supports three execution patterns for MoE:

* **TP** - Every expert's weight matrix is sliced across all GPUs. Each GPU sees all tokens.
* **EP** - Full weights of each expert reside on a single GPU. Each GPU only sees tokens routed to its local experts.
* **Hybrid ETP** - Each GPU stores a subset of experts (EP) and shards those weights further (TP), balancing workload and kernel efficiency.

#### How to Enable MoE Parallelism

To deploy a model with the above parallel strategies using `trtllm-serve` or run benchmarking with `trtllm-bench`, choose one of the following configurations and save it as `parallel_config.yaml`.

**TP only:**

```yaml
tensor_parallel_size: 8
moe_tensor_parallel_size: 8
moe_expert_parallel_size: 1
```

**EP only:**

```yaml
tensor_parallel_size: 8
moe_tensor_parallel_size: 1
moe_expert_parallel_size: 8
```

**Hybrid (TP-4 × EP-2):**

```yaml
tensor_parallel_size: 8      # 4 × 2
moe_tensor_parallel_size: 4
moe_expert_parallel_size: 2
```

Then set `--config parallel_config.yaml` in `trtllm-serve` or `trtllm-bench`.

```{note}
The product of `moe_tensor_parallel_size` and `moe_expert_parallel_size` must equal `tensor_parallel_size`.
```

#### MoE replicas for DeepSeek-V4.1 Flash

The SM103 NVFP4 text target can use three MPI groups of eight GPUs in one NVLink domain.
All groups process the same requests. Each group stores a full set of expert shards.
Set `moe_replica_size` to a positive integer. The default of 1 keeps one group.
The PyTorch backend rejects replica counts other than 1 and 3 before starting workers.
Three groups require an embedded DSpark draft with five draft tokens and confidence scheduling disabled.
Keep `guided_decoding_rank_split` disabled because it requires a single TP group.
Use one MoE cluster. Disaggregated serving supports only one group.
Keep the cache transceiver backend disabled for three groups.
For a Hub draft, the loader checks the embedded weights after download.
The built-in V1 model requires multiple nodes for the MNNVL workspace.
Launch 24 ranks and add these settings to your DSpark configuration.

```yaml
modeling_v2: require
tensor_parallel_size: 8
moe_expert_parallel_size: 1
moe_replica_size: 3
enable_attention_dp: false
disable_mm_encoder: true
```

For the built-in V1 text model, set `modeling_v2: "off"` instead.
Select the model explicitly. Automatic fallback is disabled for three replicas.

Use one pipeline stage and one context-parallel rank.
Enable multi-stream CUDA Graph execution for single-request decode.
The split mHC boundary requires a coefficient stream and six rows.
Each group computes two FFN rows and shares them with all three groups before the next layer.
Multi-stream graph warmup can also use the split.
Ordinary eager execution, bounded decoder replay and the final FFN use all rows.
Prefill, multiple requests and other row counts also use all rows.
For DSpark, corresponding TP ranks share the first replica's accepted tokens, lengths and draft tokens before the next step.
Warm up before graph capture. The three groups use per-hop TP gathers for Markov sampling.
An attached frontend can run without MPI. The engine workers still require MPI and validate their
actual topology. The frontend's GPU count does not describe the engine's placement.

Use the same MPI parent and the same ordered workers throughout the session.
Start 24 fresh processes if worker placement changes.
Use a prelaunched MPI session or let the engine own the worker pool.
For supervised startup, set a finite `startup_timeout_s`.
The V1 path uses NCCL for Engram and keeps WKV replicated.

Treat all 24 workers as one failure domain. The five-second device check covers a missing
row publication. It cannot interrupt a blocked MPI setup call or a DSpark NCCL decision gather.
Set a progress deadline in the serving supervisor based on the longest expected prefill and
decode steps. Monitor progress while requests are active, and monitor worker exits independently.
On a timeout or worker failure, stop routing new requests, fail outstanding requests and terminate
the entire engine. Relaunch all groups together and wait for warmup and readiness before routing
traffic again. An interrupted request does not resume automatically.

Before deployment, stall a worker between row exchange and the acceptance or draft gather in
a staging environment. Verify that the supervisor removes the engine from service within the
configured deadline, restarts all ranks and completes a fresh request after recovery.

## Wide Expert Parallelism (Wide-EP)

Wide Expert Parallelism (Wide-EP) is TensorRT LLM's advanced solution for large-scale MoE model inference. It addresses the challenges of traditional expert parallelism through intelligent load balancing and expert replication strategies.

### Motivation for Wide-EP

Large-scale MoE models like DeepSeek-V3/R1, LLaMA4, and Qwen3 use fine-grained expert designs that introduce new challenges:

- **High memory demands** for expert weights
- **Inherent expert-level workload imbalance** due to sparse execution patterns
- **Communication overhead** in distributed expert parallelism
- **Hot expert problem** where certain experts receive significantly more tokens than others

### Key Features of Wide-EP

#### 1. Expert Replication and Load Balancing
Wide-EP introduces the concept of **expert slots** that are decoupled from specific experts. This allows:
- Multiple replicas of hot experts across different GPUs
- Dynamic expert placement based on workload patterns
- Offline, online, and per-layer dynamic load balancing strategies

#### 2. Custom EP Communication Kernels
- Optimized for NVIDIA GB200 Multi-Node NVLink (MNNVL)
- Efficient all-to-all communication for expert dispatch and combine
- Reduced communication overhead compared to traditional EP

#### 3. Expert Parallelism Load Balancer (EPLB)
- **Offline EPLB**: Pre-computed expert placement based on historical workload statistics
- **Online EPLB**: Dynamic expert placement that adapts to real-time traffic patterns
- **Per-layer dynamic EPLB**: Expert placement re-planned for every MoE layer on every forward pass, with hot-expert weights copied into helper slots on the GPU (`MEGAMOE_CUTEDSL` backend only)
- **Warmup expert placement** (`moe_config.load_balancer.warmup_placement`, prototype): Placement of static load-balancer layers learned online from the served traffic, in up to `max_migrations` rounds that each swap a bounded share of slots between heavy and light ranks and move the expert weights GPU to GPU in place. It needs `layer_updates_per_iter: 0` and pure expert parallelism (`moe_expert_parallel_size` above 1 and equal to the world size, no MoE cluster parallelism), and re-places only `MEGAMOE_CUTEDSL` layers; a model whose MoE layers all run other backends is rejected at load
- **Adaptive EPLB** (`mode: adaptive`, prototype): During decode, hot experts are replicated into spare slots when a calibrated time model predicts that the replication repays its copy cost (`MEGAMOE_CUTEDSL` backend only)
- Layer-wise weight redistribution to minimize inference disruption

### Architecture Overview

Wide-EP separates the concepts of **experts** and **slots**:
- **Expert**: The concept from the model's perspective (e.g., Expert 0, Expert 1, etc.)
- **Slot**: The concept from the model engine's perspective (e.g., Slot 0, Slot 1, etc.)

The system maintains a routing table that maps Expert IDs to Slot IDs, which can be updated by the load balancing policy.


### Best Practices

1. **Start with offline EPLB** for production deployments with known workload patterns
2. **Use online EPLB** for dynamic workloads or when traffic patterns change frequently
3. **Use per-layer dynamic EPLB** for context-heavy (prefill) serving on the `MEGAMOE_CUTEDSL` backend when the hot experts change from one batch to the next. Online EPLB refreshes a few layers per iteration from decayed statistics, so it follows the recent average load; per-layer dynamic EPLB re-plans each layer from the routing of the current forward pass. It runs without decode CUDA graphs (only `planner: halo_r` supports breakable prefill CUDA graphs), so prefer online EPLB for generation-heavy deployments that rely on them. See [Per-Layer Dynamic EP Load Balancer](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/wide_ep/ep_load_balancer#per-layer-dynamic-ep-load-balancer) for its requirements.
4. **Use adaptive EPLB** for generation-heavy serving with CUDA graphs on `MEGAMOE_CUTEDSL` when the expert load shifts over a run, and enable it per deployment by the rows each expert receives per decode step. See [Adaptive EP Load Balancer](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/wide_ep/ep_load_balancer#adaptive-ep-load-balancer) for its requirements and [When to turn it on](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/wide_ep/ep_load_balancer#when-to-turn-it-on).
5. **Monitor expert statistics** to understand workload distribution
6. **Tune max_num_tokens** based on your memory constraints and EP size
7. **Test with representative datasets** to validate load balancing effectiveness

### References

- [Technical Blog: Scaling Expert Parallelism in TensorRT LLM](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog04_Scaling_Expert_Parallelism_in_TensorRT-LLM.md)
- [DeepSeek-V3 Paper](https://arxiv.org/abs/2412.19437)
- [EPLB Implementation](https://github.com/deepseek-ai/EPLB)

For detailed implementation examples and advanced usage, see:
- [`examples/wide_ep/`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/wide_ep/): Complete Wide-EP examples
- [`examples/wide_ep/ep_load_balancer/`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/wide_ep/ep_load_balancer/): Load balancing tools
- [`examples/wide_ep/slurm_scripts/`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/wide_ep/slurm_scripts/): Cluster deployment scripts
