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
    - [TurboQuant Cold Pages](#turboquant-cold-pages)
  - [TriAttention](#triattention)
  - [Cache Levels (prototype)](#cache-levels-prototype)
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
| Cold-page quantization (NVFP4 or TurboQuant) | When Pages move between the GPU and a Host or Disk cache tier, or a `mooncake-store` pool | The stored representation of cold Attention KV | More KV Pages per cold-tier byte and fewer bytes transferred |
| TriAttention | Periodically during generation | The set of KV tokens retained in the cache | Lower KV-cache memory usage and Attention work for long generation |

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
the model's normal runtime KV type, such as FP16, BF16, or FP8. TurboQuant is a
second, prototype format that stores 2 to 4 bits per value; see
[TurboQuant Cold Pages](#turboquant-cold-pages).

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
cache, or a transferring role (`both`, `producer`, or `consumer`) of the
`mooncake-store` KV connector:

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

With a transferring role (`both`, `producer`, or `consumer`) of the
`mooncake-store` KV connector, its pool takes the place of the Host and Disk
tiers and stores pages in the cold-page encoding whenever the manager supplies a
codec (if the active KV cache is already NVFP4 and NVFP4 cold-page quantization
is selected, no codec is supplied and Mooncake stores the active pages unchanged
under raw keys); a `capacity` server keeps its local Host and Disk tiers and
does not transfer pages to the pool. See
[Compressed pages](kv-cache-connector.md#compressed-pages).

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

TurboQuant cold pages apply `skip_rope_quantization` with the same semantics and
model support; only their DeepSeek-V4 rows differ, as described below.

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

#### TurboQuant Cold Pages

[TurboQuant](https://arxiv.org/abs/2504.19874) is a data-oblivious vector
quantizer with near-optimal distortion. TensorRT-LLM provides it as a prototype
cold-page format, selected with `quant: turboquant`, that stores 2 to 4 bits per
value plus small per-vector scales, compared with NVFP4's 4.5 bits. Like NVFP4
cold pages, it changes only the Host and Disk representation: the GPU cache
keeps the runtime KV type, and Attention never reads TurboQuant data. Unlike
NVFP4, TurboQuant is not an active-KV format in TensorRT-LLM; it is used only
for cold pages.

TurboQuant encodes each quantized K or V vector, one per token and KV head, on
its own:

1. Rotate the vector with a random orthogonal matrix. After the rotation, every
   coordinate of a unit vector follows the same known distribution whatever the
   input was, which spreads outlier channels over all coordinates and removes
   the need for calibration.
2. Replace each rotated coordinate with the index of the nearest value of a
   Lloyd-Max codebook for that distribution, and store one BF16 scale for the
   vector.
3. To decode, look up the codebook values, apply the scale, and rotate back.

These steps are the paper's TurboQuant-mse (Algorithm 1), which minimizes the
reconstruction error. The paper's TurboQuant-prod (Algorithm 2), which spends
one bit on a Quantized Johnson-Lindenstrauss (QJL) sign of the residual to make
inner products unbiased, is not offered: KVCacheManagerV2 re-encodes a Page each
time it offloads the Page again after an onboard, and the QJL error of `prod`
compounds over these round trips, whereas the error of `mse` stays the same.

Fractional widths (2.5 and 3.5 bits) treat outlier channels
separately, as the paper's KV cache experiments do: a quarter of the channels,
those with the largest energy, use `turboquant_bits + 0.5` bits and the other
three quarters use `turboquant_bits - 0.5` bits, each group with its own
rotation, codebook, and scale. With the two BF16 scales, a 128-value vector
then takes `turboquant_bits` bits per value, as in the paper; 3.5 bits, for
example, is 32 channels at 4 bits and 96 at 3 bits plus 2 x 16 scale bits. For
each layer, buffer, and KV head, the codec chooses the split once, without any
offline calibration: from the energy of every channel over the first tokens of
the head that it encodes (at most 1024, from the first encode that holds
non-zero values of the head). It keeps that split for the life of the KV cache,
and every page stores the split of each KV head as a channel mask. Because a KV
head's split never changes after its first page is encoded, a page that is
decoded and encoded again is coded with the split its codes came from, so pages
that migrate repeatedly do not accumulate error. The paper reports quality
neutrality for the KV cache at 3.5 bits; the default is 4 bits. Fractional
bit widths need quantized widths divisible by 64 (not, for example, head
dimension 96, or 128 with 32 RoPE values kept by `skip_rope_quantization`) and
a head-major KV cache (not `attn_backend: VANILLA`); other configurations fail
at startup.

The rotations depend only on `turboquant_seed` and the vector
width and are generated the same way in every process, so with integer bit
widths equal configurations produce equal cold pages. With fractional bit widths
a cold page also depends on the channel split, which follows the first values
the process encodes.

```yaml
kv_cache_config:
  host_cache_size: 8589934592  # 8 GiB
kv_cache_compression_config:
  algorithm: quantization_for_cold_page
  quant: turboquant
  turboquant_bits: 3     # 2, 2.5, 3, 3.5, or 4
```

| Field | Values | Default | Meaning |
| --- | --- | --- | --- |
| `quant` | `nvfp4`, `turboquant` | `nvfp4` | Cold-page format |
| `turboquant_bits` | `2`, `2.5`, `3`, `3.5`, `4` | `4` | Bits per quantized value: codebook bits plus one BF16 scale per vector for 2, 3, and 4; for 2.5 and 3.5, a quarter of the channels at one bit more and two BF16 scales per 128 values, as in the paper |
| `turboquant_seed` | Integer `>= 0` | `5` | Seed of the random rotations |
| `skip_rope_quantization` | `true`, `false` | `false` | Same as for NVFP4; see [Skipping RoPE Quantization](#skipping-rope-quantization) |

A configuration fails when it is constructed if it sets `turboquant_*` fields
with `quant: nvfp4`, or sets `nvfp4_residual_dim` or `scale_checkpoint_path` with
`quant: turboquant`. When the
executor builds the KV cache, TensorRT-LLM also rejects TurboQuant on a GPU with
compute capability below 8.0, with an FP8 active KV cache below compute
capability 8.9, and when the active KV cache is NVFP4; TurboQuant decodes into an
FP16, BF16, or FP8 active KV cache.

| `turboquant_bits` | Stored for each vector of `n` quantized values | Bits per value, `n` = 128 |
| --- | --- | --- |
| `2`, `3`, `4` | `n * b` codebook bits and one BF16 scale | 2.125, 3.125, 4.125 |
| `2.5`, `3.5` | `n/4 * (b + 0.5)` plus `3n/4 * (b - 0.5)` codebook bits and two BF16 scales, plus one `n`-bit channel mask per KV head and page | 2.53, 3.53[^turboquant-mask] |
| NVFP4, for comparison | `n` FP4 values and one E4M3 scale per 16 values | 4.5 |

[^turboquant-mask]: With `tokens_per_block` of 32, the default; the channel
    mask is shared by the tokens of a page, so it costs less with larger pages.

A BF16 hot page shrinks by a factor of 16 divided by these numbers and an FP8 hot
page by 8 divided by them. Each lifecycle's cold page is the sum of its
buffers, with every region rounded up to 16 bytes:

```text
quantized buffer:  H * T * (n * c / 8 + 2 * s)    codebook bits, per-vector BF16 scales
                 + H * n / 8                       channel masks (fractional bits only)
                 + H * T * (r - n) * e             values kept at the hot-cache precision
lossless buffer:   its hot size

H: KV heads of the buffer (1 for an MLA latent)    T: tokens_per_block
n: quantized values per vector                     r: values per vector in the hot cache
c: codebook bits per value: turboquant_bits, or turboquant_bits - 0.25 for fractional bits
e: bytes per hot value (2 for FP16/BF16, 1 for FP8)
s: BF16 scales per vector: 1 for 2, 3, or 4 bits, 2 for fractional bits, or one per instance for n > 512 (3 for 576)
```

Vectors with more than 512 quantized values, such as the 576-value MLA latent,
are stored as several independent TurboQuant instances, each rotated and
quantized on its own and with its own scale (instances of the same width use the
same rotation and codebook), because decoding accumulates all output values of
an instance on chip: instances of 256 values plus the rest (576 = 256 + 256 +
64, three BF16 scales). The per-vector side information stays within 64 bits.
Fractional bit widths are not split this way: their two groups (144 + 432 values
of a 576-value vector) already are two instances.

For example, Llama-3.1-8B (32 layers, 8 KV heads, head dimension 128) with
32-token Pages and a BF16 cache has 4 MiB hot Pages. TurboQuant stores them in
1,081,344 bytes at 4 bits and 819,200 bytes at 3 bits, compared with
1,179,648 bytes for NVFP4.

TurboQuant supports the same cache layouts as NVFP4 cold-page quantization (with
the limits of fractional bit widths above): K and V of MHA, MQA, and GQA; the key-only MLA latent, including widths that are
not a power of two such as DeepSeek's 576 values; and DeepSeek-V4 compressed
(CSA) rows, whose 448 NoPE values are quantized, and their 64 RoPE values too
unless `skip_rope_quantization` is set; the indexer cache is stored losslessly.
Auxiliary Attention buffers, such as DSA index keys, are stored losslessly in
the same cold page, and DeepSeek-V4 SWA, HCA, and compressor state and GDN, SSM,
and Conv state are preserved losslessly. See [Support](#support).

- Hot KV can be FP16, BF16, or FP8, and Host and Disk tiers share one TurboQuant
  representation.
- Block reuse remains supported because Page and token identity are unchanged.
- One-model MTP-EAGLE and EAGLE3 are supported. Target and draft KVCMs encode
  their cold Pages independently, and draft cold Pages always quantize whole
  vectors, ignoring `skip_rope_quantization`.
- TurboQuant kernels are written in Triton and need compute capability 8.0 or
  newer (8.9 with an FP8 KV cache); NVFP4 cold pages need an SM100-family GPU.

Integer bit widths reach the paper's distortion (normalized MSE 0.117, 0.034, and
0.0094 at 2, 3, and 4 bits for head dimension 128) on Gaussian input and stay within 8% of it on
every structured input tested, and
re-encoding a decoded Page settles within a few round trips without changing the error, so Pages
that migrate repeatedly do not accumulate error. Fractional bit widths keep each KV head's
channel split and do not accumulate error either: on GLM-5.3 MLA latents their error does not
change over 16 round trips.
With integer bit widths, encode and decode are bound by the host link for
conventional K/V Pages, so they take about the NVFP4 time scaled by the cold-page size. MLA
latents and DeepSeek-V4 CSA rows need more decode work; with a fast host link (about 200 GB/s)
their decode takes about 1.1-1.25x the NVFP4 time. Fractional bit widths code every KV head of a
Page on its own and are bound by compute: on GB300, with the cold pages on the GPU's own CPU
socket, they take 0.9-1.7x the NVFP4 time for conventional K/V and DeepSeek-V4 CSA Pages, and for
MLA latents 3.6-4.2x to encode and about 6.2x to decode (0.6-1.2x, 2.3-2.7x, and 4.4x on the other
socket, where NVFP4 is slower).

For measured quality, encode and decode times, an end-to-end smoke test, a complete configuration,
and how to confirm that Pages pass through the cold tier, see the
[TurboQuant cold-page compression example](source:examples/kv_cache_compression/turboquant_cold_page.md).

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

### Cache Levels (prototype)

The mixed-precision KV dtype and cold-page quantization store each page once, in one cache level of
KVCacheManagerV2. A cache level is one hardware tier at one precision: `gpu.hi` (where new tokens are
written), `gpu.lo` (low-precision Pages that Attention reads in place), `host.hi`, `host.lo`, `disk.hi`
and `disk.lo`. Both features are configured as before:

- The mixed-precision KV dtype (`kv_cache_config.dtype: mixed_nvfp4_<dtype>` with
  `mixed_precision_first_n` and `mixed_precision_last_n`): the first and the last N tokens of a sequence
  stay in `gpu.hi`, and the blocks between them move to `gpu.lo`. A token is stored once instead of once
  per precision.
- Cold-page quantization (`algorithm: quantization_for_cold_page`): Pages are quantized when they leave
  the GPU. With `cold_page_v2: true`, a Page under GPU memory pressure is quantized once into `gpu.lo`,
  where Attention reads it; it moves between `gpu.lo`, the host and the disk by plain copies and is never
  decoded back. `cold_page_v2` cannot be combined with `quant: turboquant`, and TurboQuant cold pages run
  as before.

`kv_cache_config.cache_levels` sets the share of each hardware's KV budget that its low-precision level
takes (`gpu_low_precision_fraction`, `host_low_precision_fraction`, `disk_low_precision_fraction`), or, as
a list of one to three numbers, the same fractions in the order GPU, host, disk. A share that is left out
takes the feature's default:

- The mixed-precision KV dtype: `gpu.hi` keeps the first and last N tokens of the running requests and one
  iteration's new tokens (plus one extra iteration when overlap scheduling is active), and `gpu.lo` takes the
  rest of the GPU budget (at least 0.1). With chunked
  prefill a request's earlier chunks move to `gpu.lo`, so only its first and last N tokens and its current
  chunk must fit `gpu.hi`; without chunked prefill a request must fit `gpu.hi` by itself. The host and the
  disk are split like the GPU.
- `cold_page_v2`: `gpu.lo` takes 0.1 of the GPU budget.

When `cache_levels` fractions and `cold_page_v2` are left unset, an unsupported deployment falls back to the
existing implementation and logs why; explicit `cache_levels` fractions or `cold_page_v2: true` fail fast with
a validation error.

```yaml
kv_cache_config:
  dtype: mixed_nvfp4_fp8
  mixed_precision_first_n: 256
  mixed_precision_last_n: 256
  cache_levels:
    gpu_low_precision_fraction: 0.5
```

The short form `cache_levels: [0.5]` gives the same GPU share; `[0.5, 1.0]` also keeps only low-precision
Pages in the host cache.

## Support

The methods share the compression framework but support different cache
structures and GPUs.[^general-requirements]

| Cache structure | NVFP4 cold-page quantization[^cold-page-requirements] | TurboQuant cold-page quantization[^cold-page-requirements] | TriAttention[^triattention-requirements] |
| --- | --- | --- | --- |
| MHA Attention KV | Supported | Supported | Supported |
| MQA Attention KV | Supported | Supported | Supported |
| GQA Attention KV | Supported | Supported | Supported |
| MLA Attention KV | Supported | Supported | Not supported |
| GDN, SSM, and Conv state | Skipped by quantization and preserved losslessly | Skipped by quantization and preserved losslessly | Not supported |
| DSA and other Attention side buffers | Preserved losslessly | Preserved losslessly | Not supported |
| DeepSeek-V4 CSA cache | Supported[^deepseek-v4]; NoPE uses NVFP4 and RoPE defaults to 2FP4, or keeps its original precision when `skip_rope_quantization` is `true`; the indexer cache is preserved losslessly | Supported[^deepseek-v4]; the whole 512-value row uses TurboQuant, or only the 448 NoPE values (RoPE kept at its original precision) when `skip_rope_quantization` is `true`; the indexer cache is preserved losslessly | Not supported |
| DeepSeek-V4 SWA, HCA, and compressor state | Preserved losslessly | Preserved losslessly | Not supported |

[^general-requirements]: All methods currently require the PyTorch backend and
    KVCM V2. NVFP4 cold-page quantization and TriAttention require an NVIDIA GPU
    with compute capability SM100, SM103, or SM107; TurboQuant cold-page
    quantization requires compute capability 8.0 or newer.
[^deepseek-v4]: DeepSeek-V4 requires `tokens_per_block` of 128 or 256 (the
    DeepSeek-V4 cache manager's constraint) and cold-page compression does not
    cover the FP8 `fp8_ds_mla` footer-scale KV layout; use the ordinary FP8 or
    BF16 runtime KV layout. If `scale_checkpoint_path` supplies ModelOpt KV
    scales to NVFP4 cold pages, only the per-layer K scale is applied to the CSA
    cache; the V scale is not used.
[^cold-page-requirements]: Cold-page quantization additionally requires the
    native C++ KVCM V2 backend and a nonzero Host or Disk cache, or the pool of
    a transferring role (`both`, `producer`, or `consumer`) of the
    `mooncake-store` KV connector in their place (a `capacity` server keeps its
    local tiers). See the
    [NVFP4](source:examples/kv_cache_compression/nvfp4_cold_page.md) and
    [TurboQuant](source:examples/kv_cache_compression/turboquant_cold_page.md)
    cold-page compression examples for their remaining requirements and
    validated modes.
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

TurboQuant cold-page quantization has been tested with the following model
families:

- Qwen3.8 family, including Qwen3.8-Flash-Next (GQA with partial RoPE, QSA and GDN layers)
- GLM family, including GLM-5.3 (MLA latent with DSA) and GLM-5.3-Flash (sparse MLA latent,
  KDA layers)
- DeepSeek-V4 CSA and HCA cache layouts, covered by KVCacheManagerV2 integration tests

TriAttention has been tested with the following model families:

- Qwen3 family
- GPT-OSS family
- Llama 3 family

These are tested-model lists, not exhaustive support lists. Other models that
use a supported KV-cache structure are expected to work; consult the method
examples for method-specific requirements.

## Further Reading

- [NVFP4 Cold-Page KV-Cache Compression example](source:examples/kv_cache_compression/nvfp4_cold_page.md)
- [TurboQuant Cold-Page KV-Cache Compression example](source:examples/kv_cache_compression/turboquant_cold_page.md)
- [TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](https://arxiv.org/abs/2504.19874)
- [TriAttention KV-Cache Compression example](source:examples/kv_cache_compression/triattention.md)
- [KV Cache Compression Development Guide](../developer-guide/kv-cache-compression-development.md)
- [KVCacheManagerV2 Cold-Page Codec Design](../developer-guide/kv-cache-cold-page-codec.md)
- [KV Cache System](kvcache.md)
- [Sparse Attention](sparse-attention.md)
