# Deployment Guide for MiniMax-M3 on TensorRT LLM

## Introduction

This deployment guide provides step-by-step instructions for running the MiniMax-M3 model using TensorRT LLM. It covers the complete setup required; from accessing model weights and preparing the software environment to configuring TensorRT LLM parameters, launching the server, and validating inference output.

MiniMax-M3 is a Mixture-of-Experts (MoE) model that uses MiniMax block-sparse attention. The first few layers use dense attention with a dense MLP, while the remaining layers combine a sparse attention path (an index-K block selector followed by sparse grouped-query attention) with MoE (top-4 of 128 routed experts plus one shared expert). In TensorRT LLM it is served through the `MiniMaxM3SparseForConditionalGeneration` architecture (text, image, and video) and the text-only `MiniMaxM3SparseForCausalLM` architecture.

TensorRT LLM supports three checkpoint weight formats for MiniMax-M3:

* **BF16** — the official upstream checkpoint from MiniMaxAI.
* **MXFP8** — weights are stored in MXFP8. The curated configuration uses BF16 KV cache and is the default for this guide.
* **Mixed MXFP8/NVFP4** — MXFP8 base layers with NVFP4 routed experts. FP8 or NVFP4 KV cache is selected separately at runtime.

On the block-sparse attention path, KV cache reuse is limited to received prompt blocks on MSA generation workers with KV cache manager V2; see [Feature Support Notes](#feature-support-notes). The MSA backend supports linear Eagle3 with one shared GQA draft layer; see the same notes for its constraints.

This guide deploys MiniMax-M3 on **8x NVIDIA GB200 GPUs across 2 nodes** (4 GPUs per node) using Slurm and the `trtllm-llmapi-launch` multi-node launcher, with the MoE experts distributed via expert parallelism. The attention layers can run with either Tensor-Expert Parallelism (TEP) or Data-Expert Parallelism (DEP); see [Recommended Performance Settings](#recommended-performance-settings).

The guide is intended for developers and practitioners seeking high-throughput or low-latency inference using NVIDIA's accelerated stack.

## Prerequisites

* GPU: 8x NVIDIA GB200 GPUs across 2 nodes (4 GPUs per node). Tensor/expert parallelism of 8 (`tensor_parallel_size: 8`, `moe_expert_parallel_size: 8` in the curated YAML) spans all 8 GPUs. Plan for the corresponding memory footprint — MXFP8 weights occupy roughly half of BF16.
* Multi-node launcher: Slurm with the pyxis/enroot container plugin (or an equivalent MPI launcher) to start one rank per GPU across both nodes.
* High-speed inter-node interconnect (e.g., InfiniBand) for tensor/expert-parallel traffic.
* Shared filesystem visible to both nodes for the model weights and the configuration file.
* OS: Linux
* Drivers: CUDA Driver 575 or later
* Container runtime with NVIDIA GPU support on each node

## Models

MiniMax-M3 checkpoints use the `MiniMaxM3SparseForConditionalGeneration` / `MiniMaxM3SparseForCausalLM` architectures. Checkpoint weight precision and runtime KV-cache precision are separate choices.

### MXFP8 (recommended for throughput)

* [MiniMaxAI/MiniMax-M3-MXFP8](https://huggingface.co/MiniMaxAI/MiniMax-M3-MXFP8) — MiniMaxAI-published MXFP8-quantized checkpoint. Weights are stored in MXFP8 (block size 1×32). The curated configuration uses BF16 KV cache; quantized KV cache is selected separately.

```bash
git lfs install
git clone https://huggingface.co/MiniMaxAI/MiniMax-M3-MXFP8 /models/MiniMax-M3-MXFP8
```

### BF16 (upstream)

* [MiniMaxAI/MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) — Official BF16 checkpoint from MiniMaxAI.

```bash
git lfs install
git clone https://huggingface.co/MiniMaxAI/MiniMax-M3 /models/MiniMax-M3
```

### Mixed MXFP8/NVFP4

The `MiniMax-M3-NVFP4` checkpoint uses MXFP8 base layers and NVFP4 routed experts
(`MIXED_PRECISION`). Its name describes weight precision; set
`kv_cache_config.dtype` explicitly to select FP8 or NVFP4 KV cache.

The compressed-tensors NVFP4 MoE packaging of the MiniMax M3 architecture is
also loaded as mixed MXFP8/NVFP4. Such a checkpoint declares
`quant_method: mxfp8` together with `moe_quant_algo: NVFP4`,
`moe_quant_format: nvfp4-pack-quantized` and `group_size: 16`, and stores each
routed expert projection as `weight_packed`, `weight_scale`,
`weight_global_scale` and `input_global_scale`. TensorRT LLM keeps the packed
FP4 bytes and E4M3 block scales as stored and converts the global scales at
load time: the stored `2688 / amax` multipliers become the reciprocal
`weight_scale_2` and `input_scale` divisors of the NVFP4 MoE weight contract.
A global scale that cannot be inverted (zero, as stored for an expert without
calibration data, or negative or not finite) is set to 0 with a warning; a
weight global scale of 0 zeroes that expert's output. The routed experts then
run the standard static NVFP4 MoE recipe (static input scale, BF16 rounding
after FC1, routing weights applied in the finalize) on any NVFP4-capable MoE
backend; `moe_config.backend: CUTLASS` and `TRTLLM` are both qualified on this
packaging.

Use the checkpoint's chat template (`chat_template.jinja`) when launching the
server (see [Launch the TensorRT LLM Server](#launch-the-tensorrt-llm-server)).
Evaluate a checkpoint in this packaging through the chat template as well, for
example `trtllm-eval ... gsm8k --apply_chat_template --chat_template_kwargs
'{"thinking_mode": "disabled"}'`; the raw eight-shot prompts of the `gsm8k`
default bypass the template the model was trained with.

### MiniMax-M3.1-Flash

* [MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) — MiniMaxAI-published checkpoint in the mixed MXFP8/NVFP4 packaging, with its DSpark drafter bundled in the `dspark/` subdirectory. See [Serving MiniMax-M3.1-Flash](#serving-minimax-m31-flash).

```bash
git lfs install
git clone https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash /models/MiniMax-M3.1-Flash
```

## Feature Support Notes

* **Block-sparse attention is required.** MiniMax-M3 runs on the block-sparse attention backend, which must be selected via `sparse_attention_config.algorithm: minimax_m3` in the YAML configuration. There is no dense fallback for the sparse layers.
* **Weight and KV precision.** BF16, MXFP8, and mixed MXFP8/NVFP4 checkpoints are supported. On SM100/SM103, the MSA backend supports FP8 and NVFP4 KV cache. NVFP4 storage is used in sparse target layers; dense target layers and the shared Eagle3 draft layer use FP8. The curated BF16-KV YAML remains a separate starting configuration.
* **KV cache reuse on generation workers.** With KV cache manager V2 and MSA, set `kv_cache_config.enable_block_reuse: true` on the generation worker to reuse received prompt blocks, including with sparse KV offload. This is for text-only deployments: the `trtllm-serve` handoff from the context worker does not carry the hashes of image and video inputs, so keep reuse disabled on the generation worker when serving image or video inputs. Reuse covers main K/V, NVFP4 scales, and index keys. Offloaded generation history is not published to the reuse tree. The offload configuration keeps reuse disabled on the context worker. Leave `FORCE_DETERMINISTIC` unset or set it to `0`; `1` disables block reuse.
* **Sparse KV offload.** MSA generation workers can keep sparse main K/V history and NVFP4 block scales in host memory with `sparse_attention_config.enable_kv_cache_offload: true`. Dense layers and index keys remain on the GPU. This requires disaggregated single-token generation, KV cache manager V2, 128-token pages, pipeline parallel size 1, and no beam search or speculative decoding. Keep offload disabled on the context worker and use the same KV dtype on both workers. See the [M3 offload configuration](../features/sparse-attention.md#minimax-m3-block-sparse-gqa) for GPU cache and host history sizing.
* **Eagle3.** The MSA path supports one shared GQA draft layer with linear Eagle3 drafting. Other MTP and tree-drafting configurations are unsupported. Keep NVFP4 KV and piecewise CUDA graph qualification separate: the existing PCG accuracy cases use FP8 KV.
* **Rubin (SM107) Eagle3 draft layer.** On SM107 the shared Eagle3 draft layer runs at 128-token pages through FlashInfer's TRTLLM-Gen FMHA, the only FMHA with kernels for that page size there: keep `flashinfer_trtllm_gen` enabled in `TLLM_FMHA_LIBS`. `flashinfer-python` downloads those kernels on first use. On nodes without internet access, or to keep the download off the serving path, pre-populate the cubin directory and serve offline:
  1. On one node with internet access, start the server with the production configuration (same tensor-parallel size and KV cache dtype: the kernels depend on the per-rank head layout and KV dtype), `FLASHINFER_CUBIN_DIR` set to an empty directory, and serve one Eagle3 request with a long prompt (a context and a generation step at 128-token pages).
  2. Copy that directory to each serving node, set `FLASHINFER_CUBIN_DIR` to it and `FLASHINFER_NO_DOWNLOAD=1`; see [FlashInfer JIT workspaces for MPI workers](../llm-api/index.md#flashinfer-jit-workspaces-for-mpi-workers).

  For the FP8 KV draft layer at TP2 (16 query heads and 1 KV head per rank, head size 128) the directory holds, under `<artifact hash>/fmha/trtllm-gen/`, `include/flashInferMetaInfo.h`, `checksums.txt` and 10 cubins: the `fmhaSm107aKernel_QkvE4m3OBfloat16H128PagedKvCausalPaged` context kernel `VarSeqQ256Kv128PersistentContext` and three generation kernels (`MultiCtasKvCgaVarSeqQ64Kv256StaticGroupedKeepsAbForGen`, `MultiCtasKvVarSeqQ64Kv256StaticGroupedKeepsAbForGen`, `VarSeqQ64Kv256PersistentGroupedKeepsAbForGen`), plus six `fmhaSm100fKernel_QkvE4m3OBfloat16H128PagedKvCausalPaged` generation kernels (`Q16` and `Q32` variants).
* **Use matching builds for disaggregated context and generation workers.** The Triton unquantized main KV cache uses HND physical storage. Builds using the previous NHD storage are not compatible for KV transfer; upgrade both workers together.
* **Size `max_seq_len` for the active attention paths.** On SM100/SM103, supported dense layers with unquantized KV cache in the Triton configuration use native paged attention and do not gather historical KV or expand GQA heads into temporary tensors. The SDPA dense fallback still allocates those buffers when TRTLLM-Gen is unavailable, disabled, ordered after the C++ fallback in `TLLM_FMHA_LIBS`, or the Triton configuration uses FP8/NVFP4 KV. FP8 KV retains SDPA to preserve its existing Q precision. The Triton sparse decode path separately has per-query FP32 temporary buffers that grow with the attended KV length. Keep `max_seq_len` bounded for paths with these allocations: checkpoint defaults (1M for MXFP8, 512K for BF16) can cause OOM or CUDA graph capture failures. The curated YAML sets `max_seq_len` just above ISL+OSL (`2068` for the 1k/1k benchmark); longer-context workloads may require a lower `max_batch_size`. MSA retains its own dense/sparse kernels and cache layout.
* **Parallelism.** MoE experts run with expert parallelism. The attention layers support both Tensor-Expert Parallelism (TEP) and Data-Expert Parallelism (DEP, via `enable_attention_dp: true`). The overlap scheduler is enabled by default.
* **Multimodal.** `MiniMaxM3SparseForConditionalGeneration` supports text, image, and video inputs. The text decoder is also usable standalone (text-only) via the `MiniMaxM3SparseForCausalLM` architecture.

## Serving MiniMax-M3.1-Flash

MiniMax-M3.1-Flash is served with the same `MiniMaxM3SparseForConditionalGeneration` architecture, CLI flags, and YAML options as MiniMax-M3. On SM107 (Rubin) it runs on the MiniMax-M3.1-Flash targets of the Modeling V2 `minimax_m3` family. All 60 of its attention layers are sparse (its `sparse_attention_freq` has no dense entries), so there are no dense target layers. The examples use a local copy of the checkpoint at `/models/MiniMax-M3.1-Flash`.

### Checkpoint

The checkpoint ships MXFP8 base layers with NVFP4 routed experts in the compressed-tensors packaging described in [Mixed MXFP8/NVFP4](#mixed-mxfp8nvfp4). The DSpark drafter is bundled in the `dspark/` subdirectory and is loaded only when `speculative_config` selects it.

### MSA kernels

These targets use their own copy of the MSA kernels, which compiles at run time on first use (it needs `nvcc` and the CUTLASS headers packaged with TensorRT LLM, or `CUTLASS_ROOT`).

### NVFP4 index keys

Besides `indexer_kv_dtype: fp8`, these targets accept `indexer_kv_dtype: nvfp4`, which stores the index keys as packed NVFP4 pages (E2M1 values with E4M3 16-element scales, 72 bytes per token instead of 128) and scores them with E4M3 index queries. It requires `implementation: msa` and `fuse_qkv_index_projection: true`, and it is not bitwise identical to `fp8`: it can change which blocks are selected.

### Speculative decoding with the DSpark drafter

DSpark is a target-dependent block drafter: it reads hidden states from several target layers and proposes a block of up to 7 draft tokens per step, which the target verifies in one forward. Select it with `decoding_type: DSpark` and point `speculative_model` at the bundled drafter, `MiniMaxAI/MiniMax-M3.1-Flash/dspark` (or the `dspark/` folder of a local checkpoint). The target attention backend must be `TRTLLM`. The drafter attends over a sliding window, so leave chunked prefill off unless a host KV cache is configured, and size `max_num_tokens` to the longest prompt. The TP targets need `moe_expert_parallel_size: 1`, and the DEP target needs `enable_attention_dp: true` with `moe_expert_parallel_size` equal to the world size. For example, the min-latency TP4 configuration (set `max_seq_len` to the longest prompt plus output you serve):

```{literalinclude} ../../../examples/configs/curated/minimax-m3.1-flash-latency.yaml
:language: yaml
```

For max throughput, [`minimax-m3.1-flash-throughput.yaml`](source:examples/configs/curated/minimax-m3.1-flash-throughput.yaml) runs the DEP8 target (attention data parallel, MegaMoE expert-parallel MoE) on 2 nodes of 4 GPUs with the same drafter. Launch it with one MPI rank per GPU, for example `srun --mpi=pmix -N 2 --ntasks-per-node 4 trtllm-llmapi-launch trtllm-serve MiniMaxAI/MiniMax-M3.1-Flash --config minimax-m3.1-flash-throughput.yaml`.

`max_draft_len` is the number of draft tokens per step, up to the drafter's native block of 7. Launch the server with the same command as in [Launch the TensorRT LLM Server](#launch-the-tensorrt-llm-server), pointing `$MODEL` at `/models/MiniMax-M3.1-Flash` and `--extra_llm_api_options` at this file.

### Thinking mode and reasoning parsing

The MiniMax-M3.1-Flash chat template has no thinking-mode switch: it ends the prompt at the assistant header without prefilling `<mm:think>`, so the model decides per turn whether to emit a reasoning block. A `thinking_mode` key in `chat_template_kwargs` is ignored by this template; the key it reads is `reasoning_effort` (one of `low`, `medium`, `high`, `xhigh`, or `max`). With `--reasoning_parser minimax_m3` the reasoning block is returned in `reasoning_content` and the answer in `content`.

## Deployment Steps

### NVFP4 KV-cache configuration

For an SM100/SM103 deployment with a compatible checkpoint, use these overrides:

```yaml
kv_cache_config:
  dtype: nvfp4
  enable_block_reuse: false
sparse_attention_config:
  algorithm: minimax_m3
  implementation: msa
  indexer_kv_dtype: fp8
  fuse_qkv_index_projection: true
```

NVFP4 prefill uses MSA kernels, while decode uses TensorRT LLM's Triton sparse
kernels inside the MSA backend. The legacy `implementation: triton` backend
rejects NVFP4 KV and recommends MSA for its supported configurations too.
Both SM100 and SM103 support NVFP4; GB300-measured decode tuning applies only
to SM103. MSA requires 128-token sparse pages and the packaged `fmha_sm100`
dependency. The indexer stays FP8 in this configuration.

For mixed MXFP8/NVFP4 weights, select `moe_config.backend: CUTLASS` as in the
accuracy tests. KV-cache quantization does not choose the MoE weight backend.
Full weight reload refreshes the quantization and aligned prefill scale buffers
in place so CUDA-graph replay retains valid addresses.

MiniMax-M3 is deployed across 2 nodes (8x GB200 total) using Slurm with the pyxis/enroot container plugin. The model weights and the configuration file must live on a **shared filesystem** visible to both nodes.

### Container Image

The TensorRT LLM NVIDIA NGC image is used as the Slurm container:

```text
nvcr.io/nvidia/tensorrt-llm/release:x.y.z
```

Note:

* See <https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/release/tags> for all available containers. Containers published in the main branch weekly have an `rcN` suffix, while the monthly release with QA tests has no `rcN` suffix. Use the `rc` release to get the latest model and feature support.
* If you want to use the latest main branch, you can build from source: [https://nvidia.github.io/TensorRT-LLM/latest/installation/build-from-source.html](https://nvidia.github.io/TensorRT-LLM/latest/installation/build-from-source.html)

### Recommended Performance Settings

**Treat these as a starting point and tune the parameters for your workload.**

We provide a curated YAML configuration in the TensorRT LLM repository that bundles the MiniMax-M3 sparse-attention backend, the KV-cache settings required by the sparse path, and a tuned set of throughput knobs:

```shell
TRTLLM_DIR=/app/tensorrt_llm # change as needed to match your environment
EXTRA_LLM_API_FILE=${TRTLLM_DIR}/examples/configs/curated/minimax-m3-throughput.yaml
```

If you don't have access to the source code locally, you can manually create the YAML config file using the code in the dropdown below.

````{admonition} Show MiniMax-M3 throughput config
:class: dropdown

```{literalinclude} ../../../examples/configs/curated/minimax-m3-throughput.yaml
:language: yaml
```
````

The configuration uses Data-Expert Parallelism (DEP): `enable_attention_dp: true` runs the attention layers data-parallel across ranks while the MoE experts run expert-parallel, which favors high-throughput / large-batch serving on MiniMax-M3.

For MXFP8 checkpoints, TensorRT LLM selects the GEMM backend automatically.
`TRTLLM_MXFP8_GEMM_BACKEND` is an advanced override for debugging and
performance experiments:

* `trtllm` uses the native TensorRT LLM GEMM for eager execution and CUDA graphs.
* `flashinfer` forces FlashInfer for eligible captured decode CUDA graphs; eager,
  context/prefill, and piecewise CUDA-graph execution remain on the native GEMM.
  It requires the pinned `flashinfer-python` package and Blackwell MXFP8 support.
* `auto` keeps eager execution on the native GEMM and uses FlashInfer in
  captured decode CUDA graphs after startup tuning.

Leave the variable unset for normal deployments. An explicit value disables
MiniMax-M3's automatic backend selection and uses the requested policy.

### Launch the TensorRT LLM Server

MiniMax-M3 is launched through the `trtllm-llmapi-launch` wrapper, which sets up the multi-rank (MPI/Slurm) environment that the parallel server requires. The wrapper is run once per rank by Slurm (`srun`), with one task (rank) per GPU. The example below launches the server across 2 nodes (`-N 2`), 4 GPUs per node (`--ntasks-per-node 4`, 8 ranks total), using the curated YAML to drive parallelism, batching, and the MiniMax-M3 sparse-attention backend:

```bash
export MODEL=/models/MiniMax-M3-MXFP8   # MXFP8 (recommended); use /models/MiniMax-M3 for BF16

srun -N 2 \
    --ntasks 8 --ntasks-per-node 4 \
    --mpi=pmix --gres=gpu:4 \
    --container-image=nvcr.io/nvidia/tensorrt-llm/release:x.y.z \
    --container-mounts=/models:/models,/workspace:/workspace,${TRTLLM_DIR}:${TRTLLM_DIR} \
    --container-workdir /workspace \
    bash -c "trtllm-llmapi-launch \
        python3 -m tensorrt_llm.commands.serve $MODEL \
          --trust_remote_code \
          --reasoning_parser minimax_m3 \
          --tool_parser minimax_m3 \
          --chat_template $MODEL/chat_template.jinja \
          --host 0.0.0.0 \
          --extra_llm_api_options $EXTRA_LLM_API_FILE"
```

The parallelism, batch, KV-cache, sparse-attention, and CUDA-graph settings all live in the YAML; no CLI flags need to change to tune them. The same `$EXTRA_LLM_API_FILE` is used for both the MXFP8 and BF16 checkpoints — point `$MODEL` at the directory of whichever checkpoint you want to serve.

> [!NOTE]
> Adjust `-N`, `--ntasks`, `--ntasks-per-node`, and `--gres=gpu:` to match your cluster's GPUs-per-node. The total number of tasks (ranks) must equal `tensor_parallel_size` (`8`). Add the partition / account / node-list flags (`-p`, `-A`, `-w`) required by your Slurm setup, and ensure `/models`, `/workspace`, and the TensorRT LLM repository resolve to the same shared paths on both nodes.

### Command-Line and YAML Options

#### Command-line options

* `--trust_remote_code`: Required to load the MiniMax-M3 configuration and custom code from the checkpoint.
* `--reasoning_parser minimax_m3`: Parses the MiniMax-M3 reasoning trace, which is wrapped in `<mm:think>...</mm:think>` tags, into the structured `reasoning_content` field of chat responses.
* `--tool_parser minimax_m3`: Parses MiniMax-M3 tool/function calls from the model output.
* `--chat_template`: Path to the chat template shipped with the checkpoint (`chat_template.jinja`).
* `--extra_llm_api_options`: Path to the YAML configuration file with the LLM API options described below.

#### `--extra_llm_api_options` YAML options

The curated config sets all the YAML knobs; this section documents attention selection and block reuse. Every other field in the YAML is a standard TensorRT LLM throughput knob — see the [`TorchLlmArgs` class](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html#tensorrt_llm.llmapi.TorchLlmArgs) for the full reference.

##### `sparse_attention_config.algorithm`

Must be set to `minimax_m3`. There is no dense fallback for the MiniMax-M3 sparse-attention layers.

##### `kv_cache_config.enable_block_reuse`

The curated Triton configuration keeps this `false`. With MSA and KV cache
manager V2, a disaggregated generation worker can set this to `true` to reuse
received prompt blocks, including with sparse KV offload. Use this only for
text-only deployments; when serving image or video inputs, keep it `false` on
the generation worker, because the `trtllm-serve` handoff from the context
worker does not carry media hashes. The offload recipe keeps reuse disabled on
the context worker. See the
[M3 offload configuration](../features/sparse-attention.md#minimax-m3-block-sparse-gqa)
for the reuse policy and deterministic-mode settings.

## Testing API Endpoint

The server (the OpenAI-compatible REST endpoint) runs on the rank-0 node, listening on port `8000`. Send requests to that node's hostname or IP; `localhost` only works from the rank-0 node itself. The examples below use `localhost:8000` — replace it with the rank-0 node address when querying from elsewhere.

### Health Check

You can query the health/readiness of the server using:

```bash
curl -s -o /dev/null -w "Status: %{http_code}\n" "http://localhost:8000/health"
```

When `Status: 200` is returned, the server is ready for queries. Note that the very first query may take longer due to initialization and compilation.

### Basic Test

After the TensorRT LLM server is set up and shows *Application startup complete*, you can send requests to the server. MiniMax-M3 is a reasoning model, so use the `/v1/chat/completions` endpoint — that path applies the chat template and, together with the configured reasoning parser, returns the reasoning trace separately in `reasoning_content`. (The `/v1/completions` endpoint does not apply the chat template and is not recommended for this model.)

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
      "model": "MiniMaxAI/MiniMax-M3-MXFP8",
      "messages": [
          {"role": "user", "content": "What is the capital of France?"}
      ],
      "max_tokens": 256,
      "temperature": 0
  }'
```

Example response:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "model": "MiniMaxAI/MiniMax-M3-MXFP8",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "The capital of France is **Paris**.",
        "reasoning_content": "The user is asking a simple factual question..."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 134,
    "total_tokens": 181,
    "completion_tokens": 47
  }
}
```

The `message` object contains the visible answer in `content` and, when the model emits a `<mm:think>...</mm:think>` block, the parsed `reasoning_content`.

## Troubleshooting Tips

* **Sparse attention not applied:** Ensure `sparse_attention_config.algorithm` is set to `minimax_m3` in the YAML file passed to `--extra_llm_api_options`.
* **KV cache reuse not taking effect:** For received-prompt reuse on an MSA generation worker, use KV cache manager V2 and set `kv_cache_config.enable_block_reuse: true`. Leave `FORCE_DETERMINISTIC` unset or set it to `0`; `1` disables block reuse.
* **Model fails to load:** Make sure `--trust_remote_code` is set and that the checkpoint path is correct and fully downloaded (Git LFS).
* **Multi-node startup hangs or ranks can't find each other:** Verify that the model weights, the curated YAML, and all mounted paths resolve identically on both nodes (shared filesystem), that the total Slurm task count equals `tensor_parallel_size` (`8`), and that the inter-node interconnect (e.g., InfiniBand) is healthy.
* **Reasoning/tool output not parsed:** Verify `--reasoning_parser minimax_m3`, `--tool_parser minimax_m3`, and `--chat_template $MODEL/chat_template.jinja` are all passed.
* **GPU utilization:** For performance issues, check GPU utilization with `nvidia-smi` while the server is running.
* **Container startup:** If the container fails to start, verify that the NVIDIA Container Toolkit is properly installed.
* **Port conflicts:** Make sure the server port (`8000` in this guide) is not being used by another application.
* **Configuration files:** Ensure that YAML config files are correctly formatted to avoid runtime errors.

## Benchmarking Performance

To benchmark the performance of your TensorRT LLM server, you can use the built-in `benchmark_serving.py` script. First, create a wrapper `bench.sh` script:

```bash
cat << 'EOF' > bench.sh
concurrency_list="32 64 128 256 512 1024"
multi_round=5
isl=1024
osl=1024
result_dir=/tmp/minimax_m3_output

for concurrency in ${concurrency_list}; do
    num_prompts=$((concurrency * multi_round))
    python -m tensorrt_llm.serve.scripts.benchmark_serving \
        --model MiniMaxAI/MiniMax-M3-MXFP8 \
        --backend openai \
        --dataset-name "random" \
        --random-input-len ${isl} \
        --random-output-len ${osl} \
        --random-prefix-len 0 \
        --random-ids \
        --num-prompts ${num_prompts} \
        --max-concurrency ${concurrency} \
        --ignore-eos \
        --tokenize-on-client \
        --percentile-metrics "ttft,tpot,itl,e2el"
done
EOF
chmod +x bench.sh
```

To save results to files, add these options to each benchmark command:

```bash
--save-result \
--result-dir "${result_dir}" \
--result-filename "concurrency_${concurrency}.json"
```

For more benchmarking options see [benchmark_serving.py](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/serve/scripts/benchmark_serving.py).

Run `bench.sh` to begin a serving benchmark. This will take a long time if you run all the concurrencies.

```bash
./bench.sh
```

Sample TensorRT LLM serving benchmark output. Your results may vary due to ongoing software optimizations.

```
============ Serving Benchmark Result ============
Successful requests:                      [result]
Benchmark duration (s):                   [result]
Total input tokens:                       [result]
Total generated tokens:                   [result]
Request throughput (req/s):               [result]
Output token throughput (tok/s):          [result]
Total Token throughput (tok/s):           [result]
User throughput (tok/s):                  [result]
---------------Time to First Token----------------
Mean TTFT (ms):                           [result]
Median TTFT (ms):                         [result]
P99 TTFT (ms):                            [result]
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                           [result]
Median TPOT (ms):                         [result]
P99 TPOT (ms):                            [result]
---------------Inter-token Latency----------------
Mean ITL (ms):                            [result]
Median ITL (ms):                          [result]
P99 ITL (ms):                             [result]
----------------End-to-end Latency----------------
Mean E2EL (ms):                           [result]
Median E2EL (ms):                         [result]
P99 E2EL (ms):                            [result]
==================================================
```

### Key Metrics

#### Time to First Token (TTFT)
The typical time elapsed from when a request is sent until the first output token is generated.

#### Time Per Output Token (TPOT) and Inter-Token Latency (ITL)

* TPOT is the typical time required to generate each token *after* the first one.
* The streaming benchmark records ITLs as gaps between consecutive streamed response chunks. A chunk can contain multiple output tokens or no text.
* Both TPOT and ITL exclude the initial wait represented by TTFT. With MTP or `stream_interval` greater than one, tokens can arrive in groups; use TPOT for per-token decode comparisons.

For a successful streaming request with a measured TTFT and more than one output token, the benchmark computes:

$$
\text{TPOT (1 request)} = \frac{\text{E2E latency} - \text{TTFT}}{\text{Num Output Tokens} - 1}
$$

TPOT equals Avg(ITL) only when there is one recorded interval per output token after the first, with matching measurement endpoints. Grouped tokens, empty content chunks, and the timing of final metadata events can break this equality.

Across requests, **average TPOT** weights each request with a measured TPOT equally, while **average ITL** weights each recorded interval equally, so requests with more intervals count more:

$$
\text{Avg TPOT (N requests)} = \frac{\text{TPOT}_1 + \text{TPOT}_2 + \cdots + \text{TPOT}_N}{N}
$$

$$
\text{Avg ITL (N requests)} = \frac{\text{Sum of all recorded ITLs across requests}}{\text{Num recorded intervals}}
$$

Requests without a measured TTFT, including `--non-streaming` requests, have no TPOT statistic and report `N/A`. Requests with at most one output token are also excluded from TPOT statistics. When there are no recorded intervals, ITL statistics are unavailable.

#### End-to-End (E2E) Latency
The typical total time from when a request is submitted until the final token of the response is received.

#### Total Token Throughput
The combined rate at which the system processes both input (prompt) tokens and output (generated) tokens.

$$
\text{Total TPS} = \frac{\text{Num Input Tokens}+\text{Num Output Tokens}}{T_{last} - T_{first}}
$$

#### Tokens Per Second (TPS) or Output Token Throughput
How many output tokens the system generates each second.

$$
\text{TPS} = \frac{\text{Num Output Tokens}}{T_{last} - T_{first}}
$$
