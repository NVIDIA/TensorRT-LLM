<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# KV Cache Compression

- [Overview](#overview)
- [When Compression Runs](#when-compression-runs)
  - [Iteration-Driven Methods](#iteration-driven-methods)
  - [Storage-Bound Methods](#storage-bound-methods)
- [Compression Methods](#compression-methods)
  - [Cold-Page Quantization](#cold-page-quantization)
  - [TriAttention](#triattention)
  - [Level Methods](#level-methods)
- [Support](#support)
- [Further Reading](#further-reading)

## Overview

Long-context and agentic workloads can accumulate large amounts of reusable KV
state across prompts, tool interactions, and intermediate reasoning. When the
available GPU, Host, or Disk capacity cannot retain enough of that state, the
serving system must evict and later reconstruct useful context. At scale, this
creates substantial redundant work, increases request latency, and limits the
scale and efficiency of KV-cache reuse.

Existing KV cache compression methods use a range of techniques. Token eviction
removes selected KV entries, quantization represents KV values at lower
precision, and other methods use compact encodings or transformations to reduce
the retained representation. TensorRT-LLM already provides mature paths for
applying these techniques during model forward computation. Active KV-cache
quantization stores and processes KV at lower precision, while Sparse Attention
can evict or select tokens and skip low-contribution work during prefill or
generation. Depending on the method and workload, these techniques can reduce
Attention work, cache footprint, data movement, and recomputation while
increasing effective cache capacity. Lossy methods may trade some output
quality for those savings, so their accuracy and quality impact must be
evaluated for the target workload.

Beyond these forward-pass paths, an LLM serving system creates additional
opportunities for KV cache compression at stable boundaries between model
forward steps or when KV Pages move across cache tiers. This page introduces
the KV cache compression framework for these lifecycle points, enabling
system-level co-design across storage, transfer, and execution.
Compression can be co-designed with the KV-cache storage hierarchy,
data-transfer path, and inference lifecycle to optimize storage capacity, data
movement, and computation together. This includes storage-aware compressed
layouts, compression placed on transfer paths, and fused or co-optimized
compression and transfer operations.

The framework organizes its integration points along this lifecycle dimension.
A compression method observes the current KV state at an appropriate boundary,
applies a method-specific transformation, and makes the resulting state
available to the existing inference path. These integration points sit outside
the Attention kernel, so compression policies do not require model-specific or
compression-specific branches in Attention. An iteration-driven implementation
can transform retained KV state after a prefill or generation step, while a
storage-bound implementation can encode Pages as they move to Host or Disk and
decode them when they return.

```text
Prefill, generation, or a hot/cold Page transition reaches a safe boundary
  |
  v
Compression method reads the current KV-cache state
  |
  +-- iteration-driven method: reduce or compact the retained KV state
  |
  `-- storage-bound method: encode hot Pages into a compact cold format and
                            decode them when they return
  |
  v
Use the resulting smaller cache for storage, transfer, or later inference
  |
  v
Continue inference through the existing cache-management and Attention paths
```

Depending on the method, this design can reduce KV-cache storage, transfer
bytes, Attention work, or a combination of them without adding
compression-specific code to the model or Attention kernel. A method can use
its own scoring or transform kernels. Compression can affect accuracy and output
quality; the exact trade-off depends on the method, its settings, and the
workload, and must be validated before deployment.

Together with this framework, TensorRT-LLM exposes three related but distinct
KV-cache optimization paths.

Active KV-cache management (configured through `KvCacheConfig`) controls cache
capacity, levels, reuse, offloading, Page lifetime, and the active KV dtype.
Selecting a lower-precision dtype enables active KV-cache quantization, which
keeps the GPU KV cache in that format and reads or writes it as part of each
forward step; see [Quantization](quantization.md).

The [Sparse Attention](sparse-attention.md) framework (configured through
`SparseAttentionConfig`) supports token eviction, token selection, and masking
or skipping low-contribution work. These operations run within prefill or
generation forward computation and change which KV entries Attention retains or
processes.

The KV cache compression framework (configured through
`KvCacheCompressionConfig`) selects a compression method and its
algorithm-specific policy. Its methods run at stable cache-lifecycle boundaries
outside model forward computation, such as between forward steps or when a Page
moves across cache tiers. These paths select distinct execution flows. A
concrete compression method must understand the cache layout it transforms; it
can preserve unsupported or non-Attention state losslessly, or reject a layout
that it cannot handle. This page focuses on the KV cache compression framework.

## When Compression Runs

Unlike Sparse Attention and active KV-cache quantization, which run during model
forward computation, the KV cache compression framework unifies methods that
run at stable cache-lifecycle boundaries outside model forward computation. It
currently supports two integration models:
iteration-driven methods run between model iterations, while storage-bound
methods run when a Page moves across a hot/cold representation boundary. A
method can use one or both integration models and implements only the stages it
needs.

### Iteration-Driven Methods

Iteration-driven methods run between model forward steps. After prefill builds
the initial KV state, compression can run before generation begins or between
successive generation iterations. Each later forward step consumes the updated
KV state. TriAttention follows this flow and applies budget-triggered token
eviction periodically during generation.

### Storage-Bound Methods

Storage-bound methods run when KV Pages move across cache tiers. During
offloading, a hot GPU Page is encoded into a compressed representation as it
moves to Host or Disk storage. During onboarding, the cold Page is transferred
back and decoded into the runtime GPU representation before it is reused.
The cache manager continues to manage Page migration and storage, while the
compression method defines the representation transform. For extension APIs
and ownership rules, see the
[KV Cache Compression Development Guide](../developer-guide/kv-cache-compression-development.md).

## Compression Methods

TensorRT-LLM currently supports compression methods through both lifecycle
integration models. Only one KV cache compression method can be enabled for
each LLM instance.

| Method | When it runs | What it changes | Primary benefit |
| --- | --- | --- | --- |
| Cold-page quantization (NVFP4) | When Pages move between the GPU and a Host or Disk cache tier | The stored representation of cold Attention KV | More KV Pages per cold-tier byte and fewer bytes transferred |
| TriAttention | Periodically during generation | The set of KV tokens retained in the cache | Lower KV-cache memory usage and Attention work for long generation |
| Level methods (prototype): `first_last_n`, `least_recently_selected`, `age_out` | Between model iterations | The cache level, and with it the precision, of committed KV blocks on the GPU | More tokens per GPU byte: blocks the method chooses are stored once, in low precision, and read in place |

### Cold-Page Quantization

Cold-page quantization encodes supported Attention KV into a smaller numerical
representation while its Pages reside in Host or Disk memory. A format
implementation can reuse the quantization algorithm and optimized conversion
primitives from an existing quantization path, then combine them with Page
migration in a cold-page codec. This builds on established formats, scale
contracts, and rounding behavior instead of defining a separate numerical
format only for storage, making the accuracy trade-off easier to understand and
validate.

NVFP4 is the first supported cold-page quantization format. It stores eligible
Attention KV in NVFP4 in the cold tiers, while the GPU cache continues to use
the model's normal runtime KV type, such as FP16, BF16, or FP8.

```text
GPU hot Page (runtime KV type)
  -- encode and offload --> Host/Disk cold Page (NVFP4)
  <-- onboard and decode --
GPU hot Page (runtime KV type)
```

As a result, the active Attention implementation does not need to consume the
cold representation. Page identity, token identity, block reuse, and the
Attention-visible GPU layout remain unchanged. The benefit is
workload-dependent: it is largest when cold-tier capacity or Page migration is
a bottleneck.

Enable the feature with the C++ KV cache manager V2 and a nonzero Host or Disk
cache:

```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import (
    ColdPageQuantizationCompressionConfig,
    KvCacheConfig,
)

llm = LLM(
    model="<path_or_hf_id>",
    backend="pytorch",
    kv_cache_config=KvCacheConfig(
        use_kv_cache_manager_v2=True,
        host_cache_size=8 << 30,
    ),
    kv_cache_compression_config=ColdPageQuantizationCompressionConfig(
        quant="nvfp4",
    ),
)
```

Cold-page NVFP4 is different from an active NVFP4 KV cache. The former stores
NVFP4 only in a cold cache tier and restores the runtime type before Attention;
the latter sets `KvCacheConfig(dtype="nvfp4")` and keeps active GPU KV in
NVFP4. See [Quantization](quantization.md) for active KV-cache quantization.

For complete single-GPU and disaggregated-serving configurations, see the
[NVFP4 cold-page compression example](source:examples/kv_cache_compression/nvfp4_cold_page.md).

#### Skipping RoPE Quantization

In some models, part of each K vector carries positional information (RoPE).
When NVFP4 cold-page compression is enabled, `skip_rope_quantization` controls
how that part is stored:

- `false` (default): quantize RoPE as well. DeepSeek-V4 compressed rows use single
  NVFP4 for NoPE and two FP4 components (2FP4) for RoPE by default; other models
  use single NVFP4.
- `true`: copy the supported target RoPE part unchanged at the hot-cache
  precision, such as FP8 or BF16. The remaining values use NVFP4.

For DeepSeek-V4, `nvfp4_residual_dim` defaults to `64`, using 2FP4 for its
64 RoPE values. Set it to `0` with `skip_rope_quantization: false`
for single NVFP4 throughout the row. Only `0` and `64` are supported. Setting
`skip_rope_quantization` to `true` preserves RoPE regardless of the residual
option. See the [DeepSeek-V4 example](source:examples/kv_cache_compression/nvfp4_cold_page.md#deepseek-v4)
for the three formats.

Preserving RoPE increases cold-cache storage relative to single NVFP4. These
formats are exploratory; validate accuracy on your model and workload. Skipping
RoPE is available for DeepSeek-V4, GLM-5 (`glm_moe_dsa`), and the Qwen3.5 series;
2FP4 is available only for DeepSeek-V4. To add model support, follow the layout
requirements in the
[development guide](../developer-guide/kv-cache-compression-development.md#which-numbers-of-a-k-or-v-vector-become-nvfp4).

```yaml
kv_cache_compression_config:
  algorithm: quantization_for_cold_page
  quant: nvfp4
  skip_rope_quantization: true
```

#### Keeping the First and Last Tokens Unquantized

Cold-page quantization stores every page that leaves the GPU in the compact
format selected by `quant`. The first tokens of a sequence, which attention
uses as anchors, and its most recent tokens are the ones generation is most
sensitive to. `mixed_precision_first_n` and `mixed_precision_last_n` take them
out of the quantization: the leading N and the most recent N tokens of every
sequence are stored in the cold tiers at the runtime KV type, and only the
tokens in between are stored in the compact format. This first/last-N mixed
precision applies per attention layer: full-attention layers take it;
sliding-window layers do not take part, as with the mixed-precision KV cache,
and their pages are stored as ordinary cold pages. The high copies are kept
with a retention of `mixed_precision_last_n + 1` tokens plus
`mixed_precision_first_n` sink tokens. A sliding-window layer whose window and
sink pages match that retention would share the high copies' page group,
which the codec cannot split, so the manager rejects that first/last-N
combination (`mixed_precision_first_n: 0` with `mixed_precision_last_n: 127`
for a 128-token window) and asks for another `mixed_precision_last_n`.

This is the same split as the
[mixed-precision KV cache](kvcache.md#mixed-precision-kv-cache-prototype),
which keeps the first/last tokens at the runtime KV type while the rest of the
GPU KV cache is NVFP4. The difference is where the compact format lives. With
`dtype: mixed_nvfp4_*` the GPU history itself is compact. With the cold-page
option the GPU keeps the whole history at the runtime KV type, and only pages in
the Host or Disk tier are compact. Both keep the first/last tokens in whole
cache pages, and the two options cannot be combined.

The runtime KV type is the one `kv_cache_config.dtype` resolves to: FP8 in the
example below, or the checkpoint's KV type under the default `auto`.

```yaml
kv_cache_config:
  dtype: fp8
  host_cache_size: 8589934592
kv_cache_compression_config:
  algorithm: quantization_for_cold_page
  quant: nvfp4
  mixed_precision_first_n: 256
  mixed_precision_last_n: 256
```

The cost in steady decode is one extra GPU copy of the first/last tokens per
attention layer, `mixed_precision_first_n + mixed_precision_last_n` tokens
rounded up to whole pages, plus the full-size storage of those tokens in the
cold tiers. The two fields describe the retained history, not the peak GPU
memory: during prefill the copy also has to hold every token of the chunk being
processed, so its peak per layer is that window plus one prefill chunk (bounded
by `max_num_tokens`), and the pages beyond the window are released once the
chunk is history, as for a native sliding-window layer. Attention kernels are
unchanged: the page tables point the first/last tokens at that copy, and each
step's new tokens are copied into the history pages as well.

`mixed_precision_reuse` sets how a prefix whose GPU copy of the last N tokens was
evicted is reused, as described for the [mixed-precision KV cache](kvcache.md).

The option is a prototype and has the limits of the mixed-precision KV cache:
the TRTLLM attention backend, the standard KV cache manager, the hybrid Mamba
manager and the DSA and DeepSeek-V4 sparse backends, single-beam decoding,
speculative decoding except dynamic-tree drafting, no KV connector, not the
`fp8_ds_mla` cache layout, and not sparse KV cache offload
(`enable_kv_cache_offload`). Drafter layers appended to the target cache (MTP,
Eagle3) keep their first/last tokens like the target layers; a separate drafter
with its own architecture keeps a plain cache.

### TriAttention

[TriAttention](https://arxiv.org/abs/2604.04921) (ICML 2026) periodically scores
generation KV tokens, retains the most useful tokens, and physically compacts
the cache. The prompt remains preserved, and the model's standard Attention
implementation runs over the compacted cache.

TriAttention requires an offline calibration file. The Blackwell TopK selector
supports `budget` values from 1 through 16384; larger values are rejected when
the compression manager is constructed, before calibration loading or workspace
initialization.

A minimal configuration is:

```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import (
    KvCacheConfig,
    TriAttentionKvCacheCompressionConfig,
)

llm = LLM(
    model="<path_or_hf_id>",
    backend="pytorch",
    kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True),
    kv_cache_compression_config=TriAttentionKvCacheCompressionConfig(
        budget=2048,
        beta=128,
        eviction_mode="union",
        calibration_path="/path/to/model-calibration.pt",
    ),
)
```

For calibration, configuration parameters, and current requirements, see the
[detailed TriAttention example](source:examples/kv_cache_compression/triattention.md).

### Level Methods

Status: prototype.

KVCacheManagerV2 can keep its Pages in cache levels. A cache level is one
hardware at one precision: a high-precision and a low-precision level on the
GPU, on the Host, and on Disk. A Page lives in exactly one level, and changing
the precision of a block is moving its Page. A level method decides which
committed blocks of the running requests move to the low-precision GPU level,
where Attention reads them in place. New tokens are always written in high
precision, and a token is stored once.

| Method | Which blocks move to the low-precision GPU level |
| --- | --- |
| `first_last_n` | Every block outside the first `first_n` and the last `last_n` tokens of a sequence (mixed precision by position) |
| `least_recently_selected` | The blocks Sparse Attention selected longest ago (needs a Sparse Attention backend that reports its selection) |
| `age_out` | A block, a number of executor iterations after it was committed (the minimal example of the developer guide) |

A level method is selected like every other compression method, with
`kv_cache_compression_config`:

```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import FirstLastNLevelConfig, KvCacheConfig

llm = LLM(
    model="<path_or_hf_id>",
    backend="pytorch",
    kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True),
    kv_cache_compression_config=FirstLastNLevelConfig(first_n=256, last_n=256),
)
```

That is the whole configuration. The method builds the cache levels it needs
and takes its own default shares of each hardware's KV budget. To pin a share,
give it in `kv_cache_config.level_mix`, which holds the shares of the levels
and nothing else:

```yaml
kv_cache_compression_config:
  algorithm: first_last_n
  first_n: 256
  last_n: 256
kv_cache_config:
  use_kv_cache_manager_v2: true
  level_mix:
    gpu_lo_fraction: 0.5    # share of the GPU KV budget held in low precision
```

`host_lo_fraction` and `disk_lo_fraction` do the same for a Host and a Disk
cache. A request must fit the high-precision GPU level by itself, so a larger
`gpu_lo_fraction` holds more tokens in total and shortens the longest request;
the startup log prints the share of every level, whether it was given or is the
method's default, and the resulting longest request.

Level methods require the PyTorch backend, KVCM V2 with the native C++ backend,
and an SM100-family GPU. They do not change the physical KV length, so block
reuse keeps working. They cannot be combined with another compression method,
with the `mixed_*` KV cache dtypes, or with beam search, and disaggregated
serving is refused at startup. A model family whose Attention cannot read the
low-precision GPU level yet runs with its high-precision levels and logs why.
They have been run with GLM-5.2 and DeepSeek-V4-Flash. See the
[level methods example](source:examples/kv_cache_compression/level_methods.md).

## Support

The two methods share the compression framework but support different cache
structures. Both share the same general platform requirements.[^general-requirements]

| Cache structure | NVFP4 cold-page quantization[^cold-page-requirements] | TriAttention[^triattention-requirements] |
| --- | --- | --- |
| MHA Attention KV | Supported | Supported |
| MQA Attention KV | Supported | Supported |
| GQA Attention KV | Supported | Supported |
| MLA Attention KV | Supported | Not supported |
| GDN, SSM, and Conv state | Skipped by quantization and preserved losslessly | Not supported |
| DSA and other Attention side buffers | Preserved losslessly | Not supported |
| DeepSeek-V4 CSA cache | Supported[^deepseek-v4]; NoPE uses NVFP4 and RoPE defaults to 2FP4, or keeps its original precision when `skip_rope_quantization` is `true`; the indexer cache is preserved losslessly | Not supported |
| DeepSeek-V4 SWA, HCA, and compressor state | Preserved losslessly | Not supported |

[^general-requirements]: Both methods currently require the PyTorch backend,
    KVCM V2, and an NVIDIA GPU with compute capability SM100, SM103, or SM107.
[^deepseek-v4]: DeepSeek-V4 requires `tokens_per_block` of 128 or 256 (the
    DeepSeek-V4 cache manager's constraint) and cold-page compression does not
    cover the FP8 `fp8_ds_mla` footer-scale KV layout; use the ordinary FP8 or
    BF16 runtime KV layout. If `scale_checkpoint_path` supplies ModelOpt KV
    scales, only the per-layer K scale is applied to the CSA cache; the V scale
    is not used.
[^cold-page-requirements]: NVFP4 cold-page quantization additionally requires
    the native C++ KVCM V2 backend and a nonzero Host or Disk cache. See the
    [NVFP4 cold-page compression example](source:examples/kv_cache_compression/nvfp4_cold_page.md)
    for its remaining requirements and validated modes.
[^triattention-requirements]: TriAttention requires a model-specific offline
    calibration file. See the
    [detailed TriAttention example](source:examples/kv_cache_compression/triattention.md)
    for its remaining requirements and validated modes.

### Tested Models

NVFP4 cold-page quantization has been tested with the following model families:

- Qwen3 family
- Qwen3.5 family
- GLM family, including GLM-5.2
- DeepSeek-R1 family
- DeepSeek-V4 family

TriAttention has been tested with the following model families:

- Qwen3 family
- GPT-OSS family
- Llama 3 family

These are tested-model lists, not exhaustive support lists. Other models that
use a supported KV-cache structure are expected to work; consult the method
examples for method-specific requirements.

## Further Reading

- [NVFP4 Cold-Page KV-Cache Compression example](source:examples/kv_cache_compression/nvfp4_cold_page.md)
- [TriAttention KV-Cache Compression example](source:examples/kv_cache_compression/triattention.md)
- [Level methods example](source:examples/kv_cache_compression/level_methods.md)
- [KV Cache Compression Development Guide](../developer-guide/kv-cache-compression-development.md)
- [KVCacheManagerV2 Cold-Page Codec Design](../developer-guide/kv-cache-cold-page-codec.md)
- [KV Cache System](kvcache.md)
- [Sparse Attention](sparse-attention.md)
