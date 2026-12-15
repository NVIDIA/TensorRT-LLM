<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Run benchmarking with `trtllm-serve`

TensorRT LLM provides the OpenAI-compatible API via `trtllm-serve` command.
A complete reference for the API is available in the [OpenAI API Reference](https://platform.openai.com/docs/api-reference).

```{contents}
:Contents
:local:
:depth: 3
```


## Methodology Introduction

The overall performance benchmarking involves:
   1. Launch the OpenAI-compatible service with `trtllm-serve`
   2. Run the benchmark with [benchmark_serving.py](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/serve/scripts/benchmark_serving.py)

## Preparation

### Launch the NGC container

TensorRT LLM distributes the pre-built container on [NGC Catalog](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/release/tags).

You can launch the container using the following command:

```bash
docker run --rm -it --ipc host -p 8000:8000 --gpus all --ulimit memlock=-1 --ulimit stack=67108864 nvcr.io/nvidia/tensorrt-llm/release:x.y.z
```


### Start the trtllm-serve service
> [!WARNING]
> The commands and configurations presented in this document are for illustrative purposes only.
> They serve as examples and may not deliver the optimal performance for your specific use case.
> Users are encouraged to tune the parameters based on their hardware and workload.
For benchmarking purposes, first create a bash script using the following code and name it start.sh.
```bash
#! /bin/bash
model_path=/path/to/llama3.1_70B
config_file=/tmp/config.yml

cat << EOF > ${config_file}
enable_attention_dp: false
print_iter_log: true
cuda_graph_config:
  enable_padding: true
  max_batch_size: 1024
kv_cache_config:
  dtype: fp8
EOF

trtllm-serve ${model_path} \
    --max_batch_size 1024 \
    --max_num_tokens 2048 \
    --max_seq_len 4096 \
    --kv_cache_free_gpu_memory_fraction 0.9 \
    --tp_size 1 \
    --ep_size 1 \
    --trust_remote_code \
    --config ${config_file}
```

`--max_seq_len` bounds the combined input and output length. It must cover the
1024-token input and 1024-token output configured below, plus any special tokens
added during tokenization.

> [!NOTE]
> The trtllm-llmapi-launch is a script that launches the LLM-API code on
> Slurm-like systems, and can support multi-node and multi-GPU setups.
> e.g, trtllm-llmapi-launch trtllm-serve .....

Run the start.sh script in the **background** with the following command:

```bash
bash -x start.sh &
```

Once the serving is set up, it will generate the output log as shown below.
```bash
INFO:     Started server process [80833]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://localhost:8000 (Press CTRL+C to quit)
```

## Benchmark using `tensorrt_llm.serve.scripts.benchmark_serving`

Similar to starting `trtllm-serve`, create a script to execute the benchmark using the following code and name it bench.sh.

```bash
concurrency_list="1 2 4 8 16 32 64 128 256"
multi_round=5
isl=1024
osl=1024
result_dir=/tmp/llama3.1_output
model_path=/path/to/llama3.1_70B

for concurrency in ${concurrency_list}; do
    num_prompts=$((concurrency * multi_round))
    python -m tensorrt_llm.serve.scripts.benchmark_serving \
        --model ${model_path} \
        --backend openai \
        --dataset-name "random" \
        --random-input-len ${isl} \
        --random-output-len ${osl} \
        --random-prefix-len 0 \
        --num-prompts ${num_prompts} \
        --max-concurrency ${concurrency} \
        --ignore-eos \
        --save-result \
        --result-dir "${result_dir}" \
        --result-filename "concurrency_${concurrency}.json" \
        --percentile-metrics "ttft,tpot,itl,e2el"
done
```

Then we can run the benchmark using the command below.

```bash
bash -x bench.sh &> output_bench.log
```

Below is some example TensorRT LLM serving benchmark output. Your actual results may vary.

```
============ Serving Benchmark Result ============
Successful requests:                     1
Benchmark duration (s):                  1.64
Total input tokens:                      1024
Total generated tokens:                  1024
Request throughput (req/s):              0.61
Output token throughput (tok/s):         622.56
Total Token throughput (tok/s):          1245.12
User throughput (tok/s):                 623.08
Mean Request AR:                         0.9980
Median Request AR:                       0.9980
---------------Time to First Token----------------
Mean TTFT (ms):                          12.83
Median TTFT (ms):                        12.83
P99 TTFT (ms):                           12.83
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          1.59
Median TPOT (ms):                        1.59
P99 TPOT (ms):                           1.59
---------------Inter-token Latency----------------
Mean ITL (ms):                           1.59
Median ITL (ms):                         1.59
P99 ITL (ms):                            1.77
----------------End-to-end Latency----------------
Mean E2EL (ms):                          1643.44
Median E2EL (ms):                        1643.44
P99 E2EL (ms):                           1643.44
==================================================
```

### Output Token Length and EOS

The requested output length in synthetic benchmarks is a maximum generation
budget, not a guarantee that every request will generate exactly that many
tokens. A request can finish earlier if the model emits an EOS token, reaches a
stop condition, or if the benchmark client/server applies stop-token handling.
In that case, TensorRT LLM's `benchmark_serving.py` output reports the actual
generated length as `Total generated tokens`, so the average and minimum can be
lower than the configured output length. External clients can use different
labels for the same concept, such as output sequence length; interpret those as
actual generated tokens rather than the requested token budget.

When benchmarking a fixed output sequence length, make sure EOS handling matches
the methodology you want to measure. The `benchmark_serving.py` example above
passes `--ignore-eos` through `RequestFuncInput`; in the TensorRT LLM request
path this is translated to `min_length = output_len`, avoiding early EOS
termination without forwarding a literal `ignore_eos` request field. If you use
an external client such as AIPerf or GenAI-Perf, use the equivalent ignore-EOS
setting when available; otherwise interpret output-length metrics as actual
generated tokens rather than the requested token budget.

### Key Metrics

#### Time to First Token (TTFT)
  * The typical time elapsed from when a request is sent until the first output token is generated.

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
  * The typical total time from when a request is submitted until the final token of the response is received.

#### Total Token Throughput
  * The combined rate at which the system processes both input (prompt) tokens and output (generated) tokens.

$$
\text{Total TPS} = \frac{\text{Num Input Tokens}+\text{Num Output Tokens}}{T_{last} - T_{first}}
$$

#### Tokens Per Second (TPS) or Output Token Throughput
  * how many output tokens the system generates each second.

$$
\text{TPS} = \frac{\text{Num Output Tokens}}{T_{last} - T_{first}}
$$

### Request Time Breakdown

To get more detailed metrics besides the key metrics above, there is an [experimental tool](https://github.com/NVIDIA/TensorRT-LLM/tree/main/tensorrt_llm/serve/scripts/time_breakdown) for request time breakdown.

## Profile a server with HTTP API endpoints

> **Beta.** Applies to the PyTorch executor (`PyExecutor`).

`trtllm-serve` exposes two HTTP endpoints that control iteration-scoped profiling of the backend engine at runtime without restarting the server (set `TLLM_TORCH_PROFILER_DIR`, or enable runtime-control request signing, when passing an explicit `output_dir`):

* `POST /start_profile` — start a window, optionally bounded by `num_steps`.
* `POST /stop_profile` — flush the window. Only needed if `/start_profile` was called without `num_steps`.

Under TP/PP > 1 both endpoints broadcast to every rank, so each rank writes its own chrome trace with a matching `profile_id` and a `rank-<N>` suffix. Unlike a synthetic warmup request, the underlying wake mechanism does **not** run a forward pass, so the captured trace contains only real workload events.

For the full request body schema and response codes (including the `409` for double-start), see [Runtime Profiling Endpoints](./trtllm-serve.rst#runtime-profiling-endpoints).

### Typical workflow: capture steady-state decode

1. **Start the server** with `TLLM_TORCH_PROFILER_DIR=/tmp/traces trtllm-serve $MODEL --tp_size 2 ...` to use `/tmp/traces` as the default trace directory. The endpoints are registered automatically.
2. **Warm up and ramp to steady state** — send enough concurrent requests that the engine is consistently at or near `max_batch_size`. A short burst from `benchmark_serving.py` works well:

   ```bash
   python -m tensorrt_llm.serve.scripts.benchmark_serving \
       --model $MODEL --host 127.0.0.1 --port 8000 \
       --dataset-name random --num-prompts 200 \
       --random-input-len 512 --random-output-len 128 \
       --max-concurrency 32 &
   ```

3. **Fire `/start_profile`** once the server is in steady state. Bound the window so you don't need to call `/stop_profile`:

   ```bash
   curl -s -X POST http://127.0.0.1:8000/start_profile \
       -H "Content-Type: application/json" \
       -d '{"output_dir": "/tmp/traces", "num_steps": 50, "start_step": 0}'
   # {"message":"Profiling started"}
   ```

4. **Wait for the load to finish**, then list the traces:

   ```bash
   wait
   ls /tmp/traces/
   # trtllm-trace-1778480665-7993d824-rank-0.json
   # trtllm-trace-1778480665-7993d824-rank-1.json   (TP=2)
   ```

5. **Open the traces** in [ui.perfetto.dev](https://ui.perfetto.dev/) or `chrome://tracing`. Each captured iteration is wrapped in a `step[EXTEND bs=N toks=M]` / `step[DECODE bs=N]` scope.

   With the overlap scheduler enabled, sampling for an iteration runs after the previous batch is updated, so it cannot share the forward scope. That region is emitted as a separate `step[...] sample` scope. Only the bare `step[...]` labels mark iteration boundaries; ignore the `sample`-suffixed ones when counting iterations.

### Open-ended window (manual stop)

Omit `num_steps` if you want to profile "from now until I say stop". You must call `/stop_profile` to flush the trace:

```bash
curl -s -X POST http://127.0.0.1:8000/start_profile \
    -H "Content-Type: application/json" \
    -d '{"output_dir": "/tmp/traces"}'

# ... drive load ...

curl -s -X POST http://127.0.0.1:8000/stop_profile
# {"message":"Profiling stopped"}   (returns only after the trace is on disk)
```

### Compose with `nsys profile`

Set `activities` to `["CUDA_PROFILER"]` to suppress `torch.profiler` entirely so only `cudaProfilerStart`/`cudaProfilerStop` brackets fire. This composes cleanly with `nsys profile -c cudaProfilerApi`:

```bash
nsys profile -c cudaProfilerApi -o trtllm_serve \
    trtllm-serve $MODEL --tp_size 2 ...

# In another terminal:
curl -s -X POST http://127.0.0.1:8000/start_profile \
    -H "Content-Type: application/json" \
    -d '{"activities": ["CUDA_PROFILER"], "num_steps": 100}'
```

### Troubleshooting

> `output_dir` is a server-side filesystem path created and written by every rank. For multi-node jobs, use a shared directory visible to all ranks. Without runtime-control request signing, an explicit `output_dir` requires a nonempty `TLLM_TORCH_PROFILER_DIR`, must be written under `TLLM_TORCH_PROFILER_DIR` or its real path, and must resolve within it (relative paths resolve from `TLLM_TORCH_PROFILER_DIR`; the server forwards the configured-root spelling so each rank resolves `TLLM_TORCH_PROFILER_DIR` through its own mounts). If you omit `output_dir`, the server uses `TLLM_TORCH_PROFILER_DIR` when configured. Otherwise rank 0 creates a temporary directory, and peers use a local temporary directory if the rank 0 path is inaccessible. When `TRTLLM_RUNTIME_CONTROL_API_KEY` (or the server's `runtime_control_api_key`) is configured, both profiling endpoints require signed requests, and `/start_profile` may specify any server-side path (signed relative paths resolve from the worker's current working directory).

| Symptom | Cause / fix |
| --- | --- |
| `/start_profile` returns **409** | A profile window is already active or pending. Call `/stop_profile` first or wait for `num_steps` to elapse. |
| `/stop_profile` returns **504** | The profile window did not finish flushing within the 30 s budget (for example, an idle engine or a large `with_stack`/`profile_memory` trace). Traces may still finish writing on disk; retry `/stop_profile`, and consider passing a smaller `num_steps` for subsequent captures. |
| Trace file missing on non-zero ranks | The engine is not running the PyTorch backend, or you built the server with `--disable-overlap-scheduler` against an older code path that lacks the broadcast plumbing. Verify with `POST /version` and with the server log line `_apply_profile_start_config[rank=N]:` appearing on every rank when `TLLM_LOG_LEVEL=info`. |

## About `--config`

```{eval-rst}
.. include:: ../../_includes/note_sections.rst
   :start-after: .. start-note-config-flag-alias
   :end-before: .. end-note-config-flag-alias
```

`trtllm-serve` provides `--config` for supplying LLM arguments that do not
have dedicated command-line options. Explicit dedicated CLI flags override
conflicting values in the YAML file. To override an individual YAML field
without editing the file, use the repeatable `--set PATH=YAML_VALUE` option;
`--set` has the highest precedence. See
[Configuring with YAML Files and `--set`](./trtllm-serve.rst#configuring-with-yaml-files)
for its supported scope and reserved paths.
Generally, we create a YAML file that contains various performance switches. For example:

```yaml
cuda_graph_config:
  enable_padding: true
print_iter_log: true
kv_cache_config:
  dtype: fp8
enable_attention_dp: true
```

The following is a list of common performance switches.
### `kv_cache_config`

&emsp;**Description**: A section for configuring the Key-Value (KV) cache.

&emsp;**Options**:

&emsp;&emsp;dtype: Sets the data type for the KV cache.

&emsp;&emsp;**Default**: auto (uses the data type specified in the model checkpoint).

### `cuda_graph_config`

&emsp;**Description**: A section for configuring CUDA graphs to optimize performance.

&emsp;**Options**:

&emsp;&emsp;enable\_padding: If true, input batches are padded to the nearest cuda\_graph\_batch\_size. This can significantly improve performance.

&emsp;&emsp;**Default**: false

&emsp;&emsp;max\_batch\_size: Sets the maximum batch size for which a CUDA graph will be created.

&emsp;&emsp;**Default**: 0

&emsp;&emsp;**Recommendation**: Set this to the same value as the \--max\_batch\_size command-line option.

&emsp;&emsp;batch\_sizes: A specific list of batch sizes to create CUDA graphs for.

&emsp;&emsp;**Default**: None

### `moe_config`

&emsp;**Description**: Configuration for Mixture-of-Experts (MoE) models.

&emsp;**Options**:

&emsp;&emsp;backend: The backend to use for MoE operations.

&emsp;&emsp;**Default**: CUTLASS

### `attn_backend`

&emsp;**Description**: The backend to use for attention calculations.

&emsp;**Default**: TRTLLM

See the [TorchLlmArgs class](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html#tensorrt_llm.llmapi.TorchLlmArgs) for the full list of options which can be used in the `--config`.

## Multimodal Serving and Benchmarking

TensorRT-LLM supports multimodal models for both serving and benchmarking. This section covers how to set up multimodal serving and run benchmarks for multimodal models.

### Setting up Multimodal Serving

Here's an example of setting up multimodal serving with Qwen2.5-VL:

```bash
#!/bin/bash
model_path=/path/to/qwen2.5vl-7B_model

trtllm-serve ${model_path} \
    --max_batch_size 64 \
    --max_num_tokens 8192 \
    --max_seq_len 4096 \
    --kv_cache_free_gpu_memory_fraction 0.9 \
    --tp_size 1 \
    --ep_size 1 \
    --trust_remote_code
```

### Multimodal Benchmarking

For multimodal serving benchmarks, you can use the `benchmark_serving.py` script with multimodal datasets:

```bash
python -m tensorrt_llm.serve.scripts.benchmark_serving \
    --model ${model_path} \
    --backend openai-chat \
    --dataset-name "random_image" \
    --random-input-len 128 \
    --random-output-len 128 \
    --random-image-width 512 \
    --random-image-height 512 \
    --random-num-images 1 \
    --num-prompts 100 \
    --max-concurrency 8 \
    --ignore-eos
```

Below is some example TensorRT-LLM serving benchmark output. Your actual results may vary.
```
============ Serving Benchmark Result ============
Successful requests:                     1
Benchmark duration (s):                  0.83
Total input tokens:                      128
Total generated tokens:                  128
Request throughput (req/s):              1.20
Output token throughput (tok/s):         153.92
Total Token throughput (tok/s):          307.85
User throughput (tok/s):                 154.15
Mean Request AR:                         0.9845
Median Request AR:                       0.9845
---------------Time to First Token----------------
Mean TTFT (ms):                          84.03
Median TTFT (ms):                        84.03
P99 TTFT (ms):                           84.03
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          5.88
Median TPOT (ms):                        5.88
P99 TPOT (ms):                           5.88
---------------Inter-token Latency----------------
Mean ITL (ms):                           5.83
Median ITL (ms):                         5.88
P99 ITL (ms):                            6.14
==================================================
```

**Notes for Multimodal Benchmarking:**
- Set `--backend` as `openai-chat` since multimodal models are only supported on the chat API and require a chat template
- Control the number of images per request with `--random-num-images`
- Use `--random-image-width` and `--random-image-height` to specify image dimensions or `--random-image-size` for squared image dimensions.
- The `random_image` dataset generates synthetic images for benchmarking


## Benchmark using AIPerf

TensorRT-LLM also supports benchmarking `trtllm-serve` using [**AIPerf**](https://github.com/ai-dynamo/aiperf), NVIDIA’s
comprehensive benchmarking tool for LLMs.  
AIPerf provides throughput, latency, TTFT, and concurrency measurements for both
text and multimodal workloads.

AIPerf integrates directly with the OpenAI-compatible endpoints exposed by
`trtllm-serve`.

### Installation

AIPerf is installed with TensorRT-LLM by default.  


### Running AIPerf with trtllm-serve
TensorRT-LLM provides example scripts under:

- `examples/serve/aiperf_client.sh`
- `examples/serve/aiperf_client_for_multimodal.sh`

These scripts demonstrate how to benchmark a running trtllm-serve instance using
the profile command in AIPerf.

### Example: Benchmark a text model

Once trtllm-serve is running on localhost:8000, run:

```bash
bash examples/serve/aiperf_client.sh
```

The script issues a profiling run:

```bash
aiperf profile \
    -m TinyLlama-1.1B-Chat-v1.0 \
    --tokenizer TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --endpoint-type chat \
    --random-seed 123 \
    --synthetic-input-tokens-mean 128 \
    --synthetic-input-tokens-stddev 0 \
    --output-tokens-mean 128 \
    --output-tokens-stddev 0 \
    --request-count 100 \
    --request-rate 10 \
    --profile-export-file my_profile_export.json \
    --url localhost:8000 \
    --streaming
```

This AIPerf example does not pass an ignore-EOS equivalent, so output-length
metrics can be shorter than `--output-tokens-mean` if the model emits EOS before
the requested token budget is reached.

### Example: Benchmark a multimodal model

Benchmark multimodal inference using:

```bash
bash examples/serve/aiperf_client_for_multimodal.sh
```

This runs:

```bash
aiperf profile \
    -m Qwen2.5-VL-3B-Instruct \
    --tokenizer Qwen/Qwen2.5-VL-3B-Instruct \
    --endpoint-type chat \
    --random-seed 123 \
    --image-width-mean 64 \
    --image-height-mean 64 \
    --image-format png \
    --synthetic-input-tokens-mean 128 \
    --synthetic-input-tokens-stddev 0 \
    --output-tokens-mean 128 \
    --output-tokens-stddev 0 \
    --request-count 5 \
    --request-rate 1 \
    --profile-export-file my_profile_export.json \
    --url localhost:8000 \
    --streaming
```
