# Deployment Guide for Nemotron v3 (Ultra & Super) on TensorRT LLM - Blackwell & Hopper Hardware

## Introduction

This deployment guide provides step-by-step instructions for running the NVIDIA Nemotron v3 family of models using TensorRT LLM. It covers two models:

* **Nemotron v3 Ultra (550B-A55B)** — 550B total parameters with 55B active per token.
* **Nemotron v3 Super (120B-A12B)** — 120B total parameters with 12B active per token.

Both models share a hybrid architecture (`NemotronHForCausalLM`) that interleaves Mamba-2 (SSM), Mixture-of-Experts (MoE), and attention layers for efficient inference. Nemotron v3 Ultra additionally uses a Latent Mixture-of-Experts (LatentMoE) design and ships with built-in Multi-Token Prediction (MTP) layers. On TensorRT LLM, Nemotron v3 Ultra supports MTP, prefix caching (KV cache reuse), and disaggregated serving. This guide covers model access, environment setup, server configuration, and inference validation for both models.

## Prerequisites

* GPU: NVIDIA Blackwell or Hopper Architecture
* OS: Linux
* Drivers: CUDA Driver 575 or Later
* Docker with NVIDIA Container Toolkit installed
* Python3 and python3-pip (Optional, for accuracy evaluation only)

## Models

### Nemotron v3 Ultra (550B-A55B)

* [NVIDIA-Nemotron-3-Ultra-550B-A55B-Base-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-Base-BF16)
* [NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4)

### Nemotron v3 Super (120B-A12B)

* [NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16)
* [NVIDIA-Nemotron-3-Super-120B-A12B-FP8](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8)
* [NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4)

All models are available under the [nvidia/nvidia-nemotron-v3](https://huggingface.co/collections/nvidia/nvidia-nemotron-v3) collection on Hugging Face.

## GPU Requirements

The minimum GPU memory required depends on the model size and precision.

### Nemotron v3 Ultra (550B-A55B)

The NVFP4 checkpoint is the recommended (and minimum-footprint) deployment precision for Ultra. The published minimum GPU requirements for the NVFP4 checkpoint are:

| Platform | Minimum GPUs |
|----------|--------------|
| B200     | 4x B200      |
| B300     | 4x B300      |
| GB200    | 4x GB200     |
| GB300    | 4x GB300     |
| H100     | 8x H100 \*   |

The NVFP4 checkpoint uses an FP8 KV cache. On Blackwell (B200/B300) and Grace Blackwell (GB200/GB300), a single node of 4 GPUs fits the NVFP4 weights plus the KV cache with headroom.

\* The same NVFP4 checkpoint can also be served on Hopper. Because Hopper lacks a native NVFP4 tensor-core GEMM, NVFP4 weights are run through a W4A16 fallback path that dequantizes them on the fly; this requires a minimum of 8x H100 (fewer may suffice on the higher-memory H200) and delivers somewhat lower throughput than Blackwell. No checkpoint conversion or command change is needed — the runtime selects the fallback automatically.

The `Base-BF16` checkpoint is the pre-training checkpoint and is primarily intended for research and fine-tuning rather than serving.

### Nemotron v3 Super (120B-A12B)

| Checkpoint | Minimum GPUs (H100/H200 80GB) | Minimum GPUs (B200/GB200 192GB) |
|------------|-------------------------------|---------------------------------|
| BF16       | 4x H100/H200                  | 2x B200/GB200                   |
| NVFP4      | 2x H100/H200                  | 1x B200/GB200                   |

## Deployment Steps

### Run Docker Container

Run the docker container using the TensorRT LLM NVIDIA NGC image.

```shell
docker run --rm -it \
--ipc=host \
--gpus all \
-p 8000:8000 \
-v ~/.cache:/root/.cache:rw \
--name tensorrt_llm \
nvcr.io/nvidia/tensorrt-llm/release:x.y.z \
/bin/bash
```

Note:

* The command mounts your user `.cache` directory to save the downloaded model checkpoints which are saved to `~/.cache/huggingface/hub/` by default. This prevents having to redownload the weights each time you rerun the container. If the `~/.cache` directory doesn't exist please create it using `$ mkdir ~/.cache`.
* You can mount additional directories and paths using the `-v <host_path>:<container_path>` flag if needed, such as mounting the downloaded weight paths.
* The command also maps port `8000` from the container to your host so you can access the LLM API endpoint from your host.
* See the <https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/release/tags> for all the available containers. The containers published in the main branch weekly have `rcN` suffix, while the monthly release with QA tests has no `rcN` suffix. Use the `rc` release to get the latest model and feature support.

If you want to use latest main branch, you can choose to build from source to install TensorRT LLM, the steps refer to [https://nvidia.github.io/TensorRT-LLM/latest/installation/build-from-source.html](https://nvidia.github.io/TensorRT-LLM/latest/installation/build-from-source.html)

### Recommended Performance Settings

We maintain YAML configuration files with recommended performance settings in the [`examples/configs`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/configs) directory. These config files are present in the TensorRT LLM container at the path `/app/tensorrt_llm/examples/configs`. You can use these out-of-the-box, or adjust them to your specific use case.

```shell
TRTLLM_DIR=/app/tensorrt_llm # change as needed to match your environment
```

Select the config file that matches the model you are deploying:

```shell
# Nemotron v3 Ultra
EXTRA_LLM_API_FILE=${TRTLLM_DIR}/examples/configs/curated/nemotron-3-ultra-throughput.yaml

# Nemotron v3 Super
EXTRA_LLM_API_FILE=${TRTLLM_DIR}/examples/configs/curated/nemotron-3-super-throughput.yaml
```

The **experimental cached-prefill profile** targets long prompts on four GB200 GPUs. The measurements in the [DEP4 tuning notes](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/modeling_v2/models/nemotron_h/nemotron3_ultra_nvfp4__sm_100__dep4/README.md) apply to an earlier revision. Validate output quality and latency with your checkpoint and traffic before deployment.

```shell
EXTRA_LLM_API_FILE="${TRTLLM_DIR}/examples/configs/curated/nemotron-3-ultra-gb200-cached-prefill.yaml"
```

This profile uses attention DP4, expert parallelism across four GPUs, five MTP draft tokens, and breakable prefill CUDA graphs with a 4,096-token budget per rank. The cache settings target 88,400-token inputs with an 80,384-token shared prefix and 795 output tokens. The Mamba snapshot is at 80,352 tokens. This leaves one 32-token block of the shared prefix to recompute when the snapshot is reused, including when the final shared block cannot be reused in full. Choose a block-aligned offset within the common prefix for your traffic. For workloads with a wide range of uncached prompt lengths, compare P95 TTFT for both short and long prefills with the optional scheduler override below.

Cake SSD can retain FP32 workspaces for different prompt shapes, streams and carried-state modes. If device memory is tight, set `TRTLLM_ULTRA_CAKE_SSD: "0"` in `env_overrides` to try the Triton path. Keep the KV quota and token budget fixed. Compare peak and retained memory, first-use TTFT and warmed TTFT across the same prompt shapes.

#### Ultra with tensor-parallel attention (TEP4)

Start with this short-context configuration on four GB200 GPUs. The trunk uses TRTLLM-Gen and the BF16 MTP draft uses CUTLASS. The built-in implementation honors `allreduce_strategy=NCCL`. Modeling V2 selects its own reduction.

TEP4 supports breakable prefill CUDA graphs with attention DP disabled.
Each capture size counts tokens across the entire step, including generation tokens in a mixed batch.
Steps with prefill work above the largest capture size run eagerly.

```yaml
modeling_v2: require
trust_remote_code: true
tensor_parallel_size: 4
moe_expert_parallel_size: 4
enable_attention_dp: false
max_batch_size: 40
max_seq_len: 8192
max_num_tokens: 4096
enable_chunked_prefill: true
prefill_cuda_graph_backend: breakable
prefill_capture_num_tokens: [512, 1024, 2048, 4096]
moe_config:
  backend: TRTLLM
kv_cache_config:
  use_kv_cache_manager_v2: true
  enable_block_reuse: false
  dtype: fp8
  free_gpu_memory_fraction: 0.6
  mamba_ssm_cache_dtype: float16
  mamba_ssm_stochastic_rounding: true
  mamba_ssm_philox_rounds: 5
speculative_config:
  decoding_type: MTP
  max_draft_len: 5
  moe_backend: CUTLASS
  use_rejection_sampling: true
```

Note: if you don't have access to the source code locally, you can manually create the YAML config file using the code in the dropdowns below.

````{admonition} Show Nemotron v3 Ultra cached prefill config for four GB200 GPUs
:class: dropdown

```{literalinclude} ../../../examples/configs/curated/nemotron-3-ultra-gb200-cached-prefill.yaml
---
language: shell
prepend: |
  EXTRA_LLM_API_FILE=/tmp/config.yml

  cat << EOF > ${EXTRA_LLM_API_FILE}
append: EOF
---
```
````

````{admonition} Show Nemotron v3 Ultra throughput config
:class: dropdown

```{literalinclude} ../../../examples/configs/curated/nemotron-3-ultra-throughput.yaml
---
language: shell
prepend: |
  EXTRA_LLM_API_FILE=/tmp/config.yml

  cat << EOF > ${EXTRA_LLM_API_FILE}
append: EOF
---
```
````

````{admonition} Show Nemotron v3 Super config
:class: dropdown

```{literalinclude} ../../../examples/configs/curated/nemotron-3-super-throughput.yaml
---
language: shell
prepend: |
  EXTRA_LLM_API_FILE=/tmp/config.yml

  cat << EOF > ${EXTRA_LLM_API_FILE}
append: EOF
---
```
````

For Ultra, set `EXTRA_LLM_API_FILE` to the YAML file for your chosen profile. The long-prefix comparison below uses only the four-GB200 cached-prefill profile.

### Launch the TensorRT LLM Server

Below are example commands to launch the TensorRT LLM server from within the container. Make sure `EXTRA_LLM_API_FILE` points to the config that matches your model (see above).

**Nemotron v3 Ultra — NVFP4 model (recommended):**

```shell
trtllm-serve nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4 --host 0.0.0.0 --port 8000 --reasoning_parser nemotron-v3 --tool_parser qwen3_coder --config ${EXTRA_LLM_API_FILE}
```

For an optional scheduler comparison, launch the cached-prefill profile again with the following override. Compare both latency and throughput at the same request rate.

```shell
trtllm-serve nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4 \
  --host 0.0.0.0 --port 8000 --reasoning_parser nemotron-v3 --tool_parser qwen3_coder \
  --config "${EXTRA_LLM_API_FILE}" \
  --set scheduler_config.context_scheduling_policy=shortest_uncached_first
```


````{admonition} Compare cached-prefill schedulers with a streaming client
:class: dropdown

Start a fresh server for each policy. Pin both runs to the same model implementation. Expert statistics and synthetic routing can change which implementation is selected. Run the following Python client once per server with the same request rate. It primes the common prefix, then alternates short and long suffixes. Each request has a unique first suffix token. The mean prompt length is 88,400 tokens. This synthetic split tests scheduling under mixed loads. Check server cache counters to confirm actual reuse on each rank.

The client requires `aiohttp`. It measures TTFT from request submission to the first nonempty text event. Throughput includes the drain time and excludes the priming request. The client stops on an HTTP error, an incomplete stream or an unexpected output length.

```python
import asyncio
import json
import math
import time

import aiohttp

URL = "http://127.0.0.1:8000/v1/completions"
MODEL = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4"
PREFIX = [1234] * 80384
RATE = 1.5  # requests per second
COUNT = 200


async def run():
    async with aiohttp.ClientSession(raise_for_status=True) as client:
        async def request(i, suffix, outputs):
            body = dict(model=MODEL, prompt=PREFIX + [2000 + i] * suffix,
                        max_tokens=outputs, temperature=0, ignore_eos=True,
                        stream=True, stream_options={"include_usage": True})
            start = time.monotonic()
            ttft = generated = None
            async with client.post(URL, json=body) as response:
                async for line in response.content:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        if ttft is None or generated != outputs:
                            raise RuntimeError((i, ttft, generated))
                        return suffix, ttft, generated
                    event = json.loads(data)
                    if event.get("choices") and event["choices"][0].get("text") and ttft is None:
                        ttft = time.monotonic() - start
                    if event.get("usage"):
                        generated = event["usage"]["completion_tokens"]
            raise RuntimeError(f"Incomplete stream for request {i}")

        await request(COUNT, 32, 1)
        start = time.monotonic()
        tasks = []
        for i in range(COUNT):
            await asyncio.sleep(max(0, start + i / RATE - time.monotonic()))
            tasks.append(asyncio.create_task(request(i, (1024, 15008)[i % 2], 795)))
        results = await asyncio.gather(*tasks)
        elapsed = time.monotonic() - start
        for suffix in (1024, 15008):
            times = sorted(t for n, t, _ in results if n == suffix)
            print(suffix, "suffix tokens, P95 TTFT (s)", times[math.ceil(.95 * len(times)) - 1])
        print("Output tokens/s", sum(n for _, _, n in results) / elapsed)


asyncio.run(run())
```
````

**Nemotron v3 Super — NVFP4 model (recommended, lowest memory footprint):**

```shell
trtllm-serve nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 --host 0.0.0.0 --port 8000 --reasoning_parser nano-v3 --tool_parser qwen3_coder --config ${EXTRA_LLM_API_FILE}
```

The `nemotron-v3` and `nano-v3` reasoning parsers are aliases for the same Nemotron v3 parser and are interchangeable. Reasoning can be toggled per request by passing `enable_thinking` through `chat_template_kwargs` in the request body, for example `{"chat_template_kwargs": {"enable_thinking": true}}` (set it to `false` to disable reasoning).

The `qwen3_coder` tool parser handles the function/parameter format shared by Qwen3-Coder, Nemotron 3 Super, and Nemotron 3 Ultra. See {ref}`tool-parser-selection` for the format and official chat-template references.

After the server is set up, the client can now send prompt requests to the server and receive results.

### LLM API Options (YAML Configuration)

<!-- TODO: this section is duplicated across the deployment guides; they should be consolidated to a central file and imported as needed, or we can remove this and link to LLM API reference -->

These options provide control over TensorRT LLM's behavior and are set within the YAML file passed to the `trtllm-serve` command via the `--config` argument.

#### `tensor_parallel_size`

* **Description:** Sets the **tensor-parallel size**. This should typically match the number of GPUs you intend to use for a single model instance. For Super BF16, use 4 or more GPUs on H100/H200; for Super NVFP4, 2 GPUs on H100/H200 may suffice. For Ultra NVFP4, use 4 GPUs (single node on B200).

#### `moe_expert_parallel_size`

* **Description:** Sets the **expert-parallel size** for Mixture-of-Experts (MoE) models. Like `tensor_parallel_size`, this should generally match the number of GPUs you're using.

#### `kv_cache_config.free_gpu_memory_fraction`

* **Description:** A value between `0.0` and `1.0` that specifies the fraction of free GPU memory to reserve for the KV cache after the model is loaded. **Default:** `0.9`.
* **Recommendation:** The Ultra cached-prefill profile starts at `0.6`. Lower this fraction if other allocations need more space. If the live KV cache itself does not fit, reduce concurrency or sequence lengths, or free GPU memory for the cache. Preserve the other entries in `kv_cache_config` when tuning this setting.

`trtllm-serve --kv_cache_free_gpu_memory_fraction` (alias `--free_gpu_memory_fraction`) sets the same field. When explicitly provided, the CLI flag overrides the YAML value without a warning. If also specified, `--set kv_cache_config.free_gpu_memory_fraction=...` takes precedence over the flag.

#### `max_batch_size`

* **Description:** The maximum number of user requests that can be grouped into a single batch for processing. The actual max batch size that can be achieved depends on total sequence length (input + output).

#### `max_num_tokens`

* **Description:** The maximum total number of tokens (across all requests) allowed inside a single scheduled batch.

#### `max_seq_len`

* **Description:** The maximum possible sequence length for a single request, including both input and generated output tokens. The Ultra cached-prefill profile caps the combined prompt and generated output at 98,304 tokens. Profiles that omit this field use the model configuration.

#### `trust_remote_code`
* **Description:** Allows loading and executing custom Python code provided by the model repository, such as custom configuration or tokenizer implementations. This option is passed to the Hugging Face loading APIs.

#### `cuda_graph_config`

* **Description**: A section for configuring CUDA graphs to optimize performance.

* **Options**:

  * `enable_padding`: If `true`, input batches are padded to the nearest `cuda_graph_batch_size`. This can significantly improve performance.

    **Default**: `false`

  * `batch_sizes`: List of batch sizes for which CUDA graphs will be pre-captured.

    **Recommendation**: Set this to cover the range of batch sizes you expect in production.

See the [`TorchLlmArgs` class](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html#tensorrt_llm.llmapi.TorchLlmArgs) for the full list of options which can be used in the YAML configuration file.

## Testing API Endpoint

### Basic Test

Start a new terminal on the host to test the TensorRT LLM server you just launched.

You can query the health/readiness of the server using:

```shell
curl -s -o /dev/null -w "Status: %{http_code}\n" "http://localhost:8000/health"
```

When the `Status: 200` code is returned, the server is ready for queries. Note that the very first query may take longer due to initialization and compilation.

After the TensorRT LLM server is set up and shows Application startup complete, you can send requests to the server. The example below uses Nemotron v3 Ultra; replace the `model` field with the model you launched (for example `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`).

```shell
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json"  -d '{
    "model": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
    "messages": [
        {
            "role": "user",
            "content": "What is the capital of France?"
        }
    ],
    "max_tokens": 512,
    "temperature": 0.7,
    "top_p": 0.95
}' -w "\n"
```

Here is an example response:

```json
{
  "id": "chatcmpl-abc123def456",
  "object": "chat.completion",
  "created": 1759022940,
  "model": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "The capital of France is Paris. Paris is not only the capital but also the largest city in France, known for its rich history, culture, art, and iconic landmarks such as the Eiffel Tower, the Louvre Museum, and Notre-Dame Cathedral."
      },
      "logprobs": null,
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 15,
    "completion_tokens": 58,
    "total_tokens": 73
  }
}
```

### Troubleshooting Tips

* If you encounter CUDA out-of-memory errors, try reducing `max_batch_size`, `max_num_tokens`, or `kv_cache_config.free_gpu_memory_fraction`.
* Ensure your model checkpoints are compatible with the expected format.
* For performance issues, check GPU utilization with `nvidia-smi` while the server is running.
* If the container fails to start, verify that the NVIDIA Container Toolkit is properly installed.
* For connection issues, make sure the server port (`8000` in this guide) is not being used by another application.
* Nemotron v3 is a hybrid SSM/attention model with MoE — ensure you have sufficient GPU memory for the full parameter weights even though only a fraction of parameters are active per token (12B for Super, 55B for Ultra).

## Benchmarking Performance

To benchmark the performance of your TensorRT LLM server you can leverage the built-in `benchmark_serving.py` script. To do this, first create a wrapper `bench.sh` script.

```shell
cat <<'EOF' > bench.sh
#!/usr/bin/env bash
set -euo pipefail

# Adjust the model name based on which Nemotron v3 variant you're benchmarking
MODEL_NAME="nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4"

concurrency_list="1 2 4 8 16 32 64 128"
multi_round=5
isl=1024
osl=1024
result_dir=/tmp/nemotron_v3_output

for concurrency in ${concurrency_list}; do
    num_prompts=$((concurrency * multi_round))
    python -m tensorrt_llm.serve.scripts.benchmark_serving \
        --model ${MODEL_NAME} \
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

To achieve max throughput, with attention DP on, one needs to sweep up to `concurrency = max_batch_size * num_gpus`.

If you want to save the results to a file add the following options.

```shell
--save-result \
--result-dir "${result_dir}" \
--result-filename "concurrency_${concurrency}.json"
```

For more benchmarking options see [benchmark_serving.py](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/serve/scripts/benchmark_serving.py)

Run `bench.sh` to begin a serving benchmark. This will take a long time if you run all the concurrencies mentioned in the above `bench.sh` script.

```shell
./bench.sh
```
