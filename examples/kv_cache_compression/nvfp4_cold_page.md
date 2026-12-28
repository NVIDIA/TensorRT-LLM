<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NVFP4 Cold-Page KV-Cache Compression

NVFP4 cold-page compression stores supported Attention KV buffers in NVFP4
while their Pages reside in a Host or Disk cache tier. It is a storage-boundary
optimization: the active GPU cache and Attention kernels continue to use the
model's normal runtime KV type.

For an overview of all available compression methods, see
[KV Cache Compression](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/kv-cache-compression.md).

## Motivation

Long-context and agentic workloads can outgrow the available Host or Disk cache,
evict reusable prefixes, and require context recomputation. NVFP4 cold Pages let
more reusable KV fit in the same cold-tier quota and reduce Page-migration bytes.
The benefit is largest when the workload has substantial prefix reuse and real
cold-tier pressure.

## Feature Behavior

Each cold Page is one compact storage blob. For conventional MHA/MQA/GQA, the K
and V buffers are encoded as packed NVFP4 data plus one E4M3 block scale per 16
scalar values. For key-only MLA, the latent Attention key is encoded. Auxiliary
roles in the same Attention lifecycle, such as a DSA index key, are appended to
the blob losslessly. Non-Attention lifecycles, including GDN, SSM, and Conv
state, use the default lossless cold-page codec and are not quantized.

Disk migration uses pinned Host staging. TensorRT-LLM first produces the same
compact cold Page used by the Host tier, writes that representation to Disk,
and reads it back into staging before decode. Host and Disk therefore share one
cold representation rather than introducing a separate Disk quantization
format.

By default, the codec uses identity K/V global scales, so a regular checkpoint
requires no calibration step. Dynamic E4M3 block scales are still computed for
every group of 16 values. A compatible ModelOpt NVFP4 checkpoint can optionally
supply per-layer K/V global-scale metadata; see
[Optional ModelOpt Global Scales](#optional-modelopt-global-scales).

This is different from an active NVFP4 KV cache.[^active-nvfp4] Do not set
`kv_cache_config.dtype: nvfp4` for this feature. Cold-page compression does not
change Page identity, token count, block reuse, scheduling, or the
Attention-visible GPU layout.

[^active-nvfp4]: If the loaded model configuration already declares an active
    NVFP4 KV cache, TensorRT-LLM skips cold-page NVFP4 conversion and migrates
    that representation losslessly. A checkpoint with NVFP4 weights can still
    use this feature when its active KV type is FP16, BF16, or FP8; weight
    quantization and KV-cache quantization are separate settings.

## Supported Cache Types

| Cache type | Cold-page behavior |
| --- | --- |
| MHA, MQA, and GQA Attention KV | Supported; K and V are encoded as NVFP4 data and block scales |
| Key-only MLA Attention KV | Supported; the latent Attention key is encoded as NVFP4 |
| GDN, SSM, and Conv state | Skipped by quantization and preserved losslessly |
| DSA and other auxiliary buffers | Skipped by quantization and preserved losslessly |
| DeepSeek-V4 CSA cache | Supported; NoPE uses NVFP4 and RoPE defaults to 2FP4, or is preserved in its original precision when `skip_rope_quantization` is `true`; the indexer cache is preserved losslessly |
| DeepSeek-V4 SWA, HCA, and compressor state | Preserved losslessly |

The current implementation requires the PyTorch backend, native C++
KVCacheManagerV2, and an SM100, SM103, or SM107 GPU. Hot Attention KV can use FP16,
BF16, or FP8. Host and Disk cold tiers share the same compact representation,
and KV-cache block reuse remains supported because Page and token identity are
unchanged. One-model MTP-EAGLE and EAGLE3 are supported; HELIX context
parallelism is not currently supported.

Set `kv_cache_config.use_kv_cache_manager_v2: true` explicitly. A nonzero Host
or Disk cache is also required for Pages to cross a compression boundary, unless
a transferring role (`both`, `producer`, or `consumer`) of the `mooncake-store`
KV connector is configured: its pool takes the place of those tiers and holds
the Pages in the same NVFP4 representation (a `capacity` server keeps its local
tiers; connector restrictions such as no speculative decoding or recurrent-state
layers still apply — see [KV cache connector restrictions](../../docs/source/features/kv-cache-connector.md#restrictions)).

On Linux 6.11 through 6.13, mixed models that need both NVFP4 Attention
lifecycles and lossless SSM/GDN fallback lifecycles are not supported. See the
[KV Cache Compression Development Guide](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/developer-guide/kv-cache-compression-development.md)
for the current storage-path limitation.

### Tested Models

The feature has been tested with representative checkpoints from these model
families:

* Qwen3 family
* Qwen3.5 family
* GLM family, including GLM-5.2
* DeepSeek-R1 family
* DeepSeek-V4 family

This is a tested-model list, not an exhaustive support list. Other models that
use the supported cache types above are expected to work, subject to their
checkpoint, parallelism, Attention-backend, and hardware requirements.

## Qwen3.5-4B on One GPU

The following example uses a regular BF16 checkpoint. Attention KV stays BF16
on the GPU and uses NVFP4 only while it resides in the 8 GiB Host tier.

```python
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import (
    ColdPageQuantizationCompressionConfig,
    KvCacheConfig,
)

with LLM(
    model="Qwen/Qwen3.5-4B",
    backend="pytorch",
    trust_remote_code=True,
    max_seq_len=4096,
    max_batch_size=4,
    kv_cache_config=KvCacheConfig(
        use_kv_cache_manager_v2=True,
        dtype="auto",
        enable_block_reuse=False,
        host_cache_size=8 << 30,
    ),
    kv_cache_compression_config=ColdPageQuantizationCompressionConfig(
        quant="nvfp4",
        scale_checkpoint_path="/path/to/modelopt/scale",
    ),
) as llm:
    outputs = llm.generate(
        ["Explain why prefix caching helps agentic workloads."],
        SamplingParams(max_tokens=128, temperature=0.0),
    )
    print(outputs[0].outputs[0].text)
```

The equivalent `trtllm-serve` configuration is:

```yaml
backend: pytorch
trust_remote_code: true

kv_cache_config:
  use_kv_cache_manager_v2: true
  dtype: auto
  enable_block_reuse: false
  host_cache_size: 8589934592  # 8 GiB

kv_cache_compression_config:
  algorithm: quantization_for_cold_page
  quant: nvfp4
  scale_checkpoint_path: /path/to/modelopt/scale
```

Replace the scale path with a local ModelOpt checkpoint for the same model that
contains per-layer K/V global-scale metadata. Omit `scale_checkpoint_path` to
use identity global scales.

```bash
trtllm-serve Qwen/Qwen3.5-4B --config qwen3.5-cold-nvfp4.yaml
```

This smoke test disables block reuse and covers basic inference and
configuration. For a prefix-reuse workload, enable block reuse and supply
enough reusable long-context traffic to create real GPU KV pressure.
Compression preserves the Page identity used by block reuse.

## GLM-5.2 Disaggregated Serving

This example uses the NVIDIA NVFP4 weight checkpoint on one 8-GPU SM100/SM103
node, split into a 4-GPU context worker and a 4-GPU generation worker. Weight
quantization and cold-page compression are independent: active KV is still FP8,
and supported cold Attention buffers use NVFP4.

Cold-page compression and disaggregated transfer cover different boundaries:

```text
worker-local GPU <-> Host/Disk    cold-page codec (NVFP4)
context GPU -> generation GPU     NIXL (active/hot KV representation)
```

Create `context.yaml`:

```yaml
enable_attention_dp: true
enable_chunked_prefill: true
disable_overlap_scheduler: true
stream_interval: 10
trust_remote_code: true

kv_cache_config:
  use_kv_cache_manager_v2: true
  dtype: fp8
  enable_block_reuse: false
  free_gpu_memory_fraction: 0.7
  host_cache_size: 17179869184  # 16 GiB per rank

kv_cache_compression_config:
  algorithm: quantization_for_cold_page
  quant: nvfp4

cuda_graph_config: null
moe_config:
  backend: CUTEDSL
cache_transceiver_config:
  backend: NIXL
  transceiver_runtime: PYTHON
```

Create `generation.yaml`:

```yaml
enable_attention_dp: true
enable_chunked_prefill: true
stream_interval: 10
trust_remote_code: true

kv_cache_config:
  use_kv_cache_manager_v2: true
  dtype: fp8
  enable_block_reuse: false
  free_gpu_memory_fraction: 0.7
  host_cache_size: 17179869184  # 16 GiB per rank

kv_cache_compression_config:
  algorithm: quantization_for_cold_page
  quant: nvfp4

cuda_graph_config:
  enable_padding: true
  max_batch_size: 32
moe_config:
  backend: CUTEDSL
cache_transceiver_config:
  backend: NIXL
  transceiver_runtime: PYTHON
```

Start the context and generation workers in separate shells on one 8-GPU node:

```bash
# Context worker
CUDA_VISIBLE_DEVICES=0,1,2,3 trtllm-serve nvidia/GLM-5.2-NVFP4 \
  --backend pytorch --served_model_name nvidia/GLM-5.2-NVFP4 \
  --host 0.0.0.0 --port 8001 \
  --max_batch_size 32 --max_num_tokens 4096 --max_seq_len 8192 \
  --tp_size 4 --ep_size 4 --pp_size 1 \
  --config context.yaml

# Generation worker
CUDA_VISIBLE_DEVICES=4,5,6,7 trtllm-serve nvidia/GLM-5.2-NVFP4 \
  --backend pytorch --served_model_name nvidia/GLM-5.2-NVFP4 \
  --host 0.0.0.0 --port 8002 \
  --max_batch_size 32 --max_num_tokens 4096 --max_seq_len 8192 \
  --tp_size 4 --ep_size 4 --pp_size 1 \
  --config generation.yaml
```

Create `disaggregated.yaml` for the two workers on the same node:

```yaml
hostname: 0.0.0.0
port: 8000
backend: pytorch
context_servers:
  num_instances: 1
  urls:
    - "localhost:8001"
generation_servers:
  num_instances: 1
  urls:
    - "localhost:8002"
```

Start the orchestrator and send a request:

```bash
trtllm-serve disaggregated -c disaggregated.yaml

curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nvidia/GLM-5.2-NVFP4",
    "prompt": "Explain disaggregated LLM serving in three sentences.",
    "max_tokens": 64,
    "temperature": 0
  }'
```

The orchestrator does not own a KV cache. Put `kv_cache_config` and
`kv_cache_compression_config` on each worker that uses a local Host or Disk
tier. A successful NIXL context-to-generation transfer alone does not prove
that the worker migrated a Page to its cold tier. This configuration
demonstrates disaggregated serving. Enable block reuse and use a workload with
reusable prefixes when measuring cache-capacity and hit-rate benefits.

## DeepSeek-V4

DeepSeek-V4 keeps its compressed sparse attention (CSA) cache as one entry per
four tokens, each entry a 512-element row: 448 elements without positional
encoding (NoPE) and 64 with it (RoPE), plus an indexer cache. NVFP4 cold-page
compression is disabled by default. When enabled, NoPE uses NVFP4 and RoPE
defaults to two FP4 components (2FP4), matching DeepSeek-V4's native KV-cache
approach. The second component stores the first component's quantization error.
Their values are added before restoring the active KV dtype.

`skip_rope_quantization` defaults to `false`. Set it to `true` to preserve RoPE
in its original precision, which retains DeepSeek-V4's previous cold-page
behavior. Alternatively, set `nvfp4_residual_dim: 0` to use single NVFP4 for
RoPE. `nvfp4_residual_dim` defaults to `64` for 2FP4. Only `0` and `64` are supported;
intermediate widths are rejected. Inference without cold-page compression is unchanged.

| `skip_rope_quantization` | `nvfp4_residual_dim` | DeepSeek-V4 target RoPE in cold pages |
| --- | --- | --- |
| `false` (default) | `64` (default) | 2FP4 |
| `false` | `0` | Single NVFP4 |
| `true` | Either value | Original hot-cache precision |

Compression may affect model accuracy. Choose the trade-off between accuracy
and compression ratio that fits your workload and requirements.
MTP draft KV is not excluded from cold-page compression. Its effect on draft
acceptance rate has not been evaluated; validate this opt-in experimental
feature on your workload.

The indexer cache is always copied as it
is, and the sliding-window, HCA, and compressor caches of the model are preserved
losslessly in their own lifecycles.

The same two configuration blocks as for the other models enable it. The
settings below were validated with DeepSeek-V4-Flash on one node (TP=4, EP=4,
Attention DP) and with DeepSeek-V4-Pro in disaggregated serving on GB300.
The recipe below uses `skip_rope_quantization: true` to match those serving runs.

```yaml
kv_cache_config:
  use_kv_cache_manager_v2: true
  dtype: fp8
  enable_block_reuse: true
  tokens_per_block: 128
  host_cache_size: 193273528320   # 180 GiB per rank; size it to the host memory available
kv_cache_compression_config:
  algorithm: quantization_for_cold_page
  quant: nvfp4
  skip_rope_quantization: true
```

DeepSeek-V4 specific requirements:

* `tokens_per_block` must be 128 or 256, the values the DeepSeek-V4 cache
  manager accepts. The CSA cache holds one entry per four tokens, so a page of
  128 tokens holds 32 CSA entries.
* The FP8 `fp8_ds_mla` footer-scale KV layout is not supported; use the
  ordinary FP8 or BF16 runtime KV layout.
* If `scale_checkpoint_path` supplies ModelOpt KV scales, only the per-layer
  K scale is applied to the CSA cache; the V scale is not used. Checkpoints
  without scale metadata use identity scales and need no calibration.

## Verify Activation

Configuration alone does not prove that a Page crossed the compression
boundary. A short request may remain entirely on the GPU. Run enough concurrent
or reusable long-context requests to create GPU KV pressure, then inspect the
server's `/metrics` endpoint. Both of the following counters should become
nonzero when the workload offloads and later reuses cold Pages:

* `trtllm_kv_cache_offload_bytes_total`
* `trtllm_kv_cache_onboard_bytes_total`

These counters prove that Pages moved.[^migration-counters] Also verify the
resolved worker configuration. In disaggregated serving, each context or
generation worker owns its own local KVCM and cold-tier quota; the front-end
orchestrator does not.

[^migration-counters]: The counters cover all KVCM migrations, including
    lifecycles that use the lossless fallback. A profiler trace can distinguish
    the NVFP4 codec route from lossless migration when route-level evidence is
    required.

## Optional ModelOpt Global Scales

By default, the cold-page codec uses identity K/V global scales, so a regular
checkpoint requires no calibration step. If a local ModelOpt NVFP4 checkpoint
for the same model contains per-layer K/V scale metadata, pass its directory:

```yaml
kv_cache_compression_config:
  algorithm: quantization_for_cold_page
  quant: nvfp4
  scale_checkpoint_path: /path/to/modelopt/scale
```

`scale_checkpoint_path` supplies optional metadata; it is not the model path.
TensorRT-LLM does not derive KV activation scales from ordinary model weights.
These per-layer K/V global scales apply to the conventional two-buffer K/V
layout. For the DeepSeek-V4 CSA cache, `scale_checkpoint_path` supplies only
the per-layer K scale; the V scale is not used, and CSA cold Pages use identity
scales when no scale metadata is supplied. Key-only MLA and draft-model cold
Pages currently use identity global scales.

## Skipping RoPE Quantization

In some models only part of each K vector carries the token's position (RoPE):
the last 64 of the 576 numbers of an MLA vector, the first 64 of the 256 numbers
of a Qwen3.5 head, the last 64 of the 512 numbers of a DeepSeek-V4 compressed
entry. By default all values are quantized: DeepSeek-V4 target RoPE uses the
2FP4 format described above, while the remaining values use single NVFP4. With
`skip_rope_quantization: true` the RoPE part is copied unchanged and the rest
becomes NVFP4. Original precision means the hot-cache dtype, such as FP8 or BF16;
it does not change that dtype. RoPE preservation is available for DeepSeek-V4, GLM-5 (`glm_moe_dsa`),
and the Qwen3.5 series. To add model support, see
the [development guide](../../docs/source/developer-guide/kv-cache-compression-development.md#which-numbers-of-a-k-or-v-vector-become-nvfp4).

```yaml
kv_cache_compression_config:
  algorithm: quantization_for_cold_page
  quant: nvfp4
  skip_rope_quantization: true
```

## Enablement Checklist

1. Run the PyTorch backend on an SM100, SM103, or SM107 GPU.
2. Select the native C++ KVCacheManagerV2 with
   `use_kv_cache_manager_v2: true`.
3. Keep `kv_cache_config.dtype` at the model's intended runtime KV type:
   `auto`, FP16/BF16, or FP8.
4. Provision a nonzero Host cache and, optionally, a Disk cache. A positive
   `disk_cache_size` also requires `disk_cache_path` to name an existing
   directory. With a transferring role (`both`, `producer`, or `consumer`) of
   the `mooncake-store` KV connector, leave both at 0: its pool holds the NVFP4
   Pages instead (a `capacity` server does not transfer Pages to the pool and
   retains the local cold-tier requirement).
5. Set `kv_cache_compression_config.algorithm` to
   `quantization_for_cold_page` and `quant` to `nvfp4`.
6. Apply both cache configurations to every worker that owns a local cold tier
   (or apply the same `kv_cache_compression_config` to every server sharing a
   `mooncake-store` pool).
7. Verify nonzero offload and onboard bytes under a workload that creates real
   KV pressure (this also applies to a `mooncake-store` `capacity` server,
   which keeps its local cold tiers and runs no Mooncake codec). For
   transferring roles (`both`, `producer`, or `consumer`) of `mooncake-store`,
   local tier counters stay 0: check the worker startup log for `stores pages
   through the KV cache's cold-page codec` to confirm setup. On a `consumer` or
   `both` server sharing a populated pool, run a reusable-prefix workload with
   debug logging enabled and verify a nonzero `loaded <N> encoded pages`
   message; a `producer` never loads pages and emits no save-success log, so
   verify it by the startup line and the absence of `failed to save <N> of <M>
   encoded pages` warnings.

In this design, `KvCacheConfig` and KVCacheManagerV2 own capacity, Page/Slot
allocation, cache-level routing, migration batching, completion events, and
mapping publication. `ColdPageQuantizationCompressionConfig` and its codec own
only the cold representation and its encode/decode policy. This is why the
feature can reduce the cold-tier storage footprint and transfer pressure
without changing the model's Attention path.

For the underlying KVCM lifecycle and codec ABI, see
[KVCacheManagerV2 Cold-Page Codec Design](https://nvidia.github.io/TensorRT-LLM/developer-guide/kv-cache-cold-page-codec.html).
