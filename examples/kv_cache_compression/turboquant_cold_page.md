<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# TurboQuant Cold-Page KV-Cache Compression (Prototype)

TurboQuant cold-page compression stores supported Attention KV buffers with
[TurboQuant](https://arxiv.org/abs/2504.19874) at 2 to 4 bits per value while
their Pages reside in a Host or Disk cache tier. Like
[NVFP4 cold-page compression](nvfp4_cold_page.md), it is a storage-boundary
optimization: the active GPU cache and Attention kernels continue to use the
model's normal runtime KV type.

For an overview of all available compression methods, see
[KV Cache Compression](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/kv-cache-compression.md).

## Motivation

A cold tier that holds more reusable prefixes avoids recomputing them. NVFP4
cold Pages need 4.5 bits per value; TurboQuant reaches 2 to 4 bits per value,
plus a few bytes of scale per vector, so the same Host or Disk quota holds up
to about twice as many Pages and each offload or onboard moves fewer bytes. The
benefit is largest for workloads with substantial prefix reuse and real
cold-tier pressure, and it comes with a larger, setting-dependent quantization
error that must be validated for the workload.

## Feature Behavior

TurboQuant is data-oblivious: it needs no calibration and no checkpoint
metadata. For every quantized K or V vector, one per token and KV head, the
encoder rotates the vector with a random orthogonal matrix, replaces each
rotated coordinate with the index of the nearest value of a Lloyd-Max codebook,
and stores one BF16 scale for the vector. The decoder looks up the codebook
values, applies the scale, and rotates back.

| `turboquant_bits` | Algorithm | Use it for |
| --- | --- | --- |
| 2, 3, or 4 | The paper's TurboQuant-mse (Algorithm 1): the smallest reconstruction error for the bit width | K and V reconstruction whose error stays the same when a Page is re-encoded; 4 bits is the default |
| 2.5 or 3.5 | Two Algorithm 1 instances per vector, as in the paper's KV cache experiments: for each layer, buffer, and KV head, the quarter of the channels with the largest energy uses one bit more than the other three quarters (3.5 bits: 32 of 128 channels at 4 bits, 96 at 3 bits, and two BF16 scales) | Bit widths between the integer settings, with outlier channels kept more precise; the paper reports quality neutrality for the KV cache at 3.5 bits |

The fractional settings choose the high-bit quarter of the channels of every
layer, buffer, and KV head once, without calibration, from the channel energies
of the first tokens of the head that the codec encodes (at most 1024, from the
first encode that holds values of the head), and keep it from then on, so that
a Page decoded and encoded again is coded with the split its codes came from.
They need quantized widths divisible by 64 and a head-major KV cache (not
`attn_backend: VANILLA`). At 2.5 bits three quarters of the channels keep only
2 bits, which can cost long-context retrieval accuracy well beyond what 3 bits
costs; prefer 3.5 or 4 bits where accuracy matters. The rotation matrices are
fixed by `turboquant_seed` and generated identically in every process.

The paper's TurboQuant-prod (Algorithm 2), which spends one bit on a QJL sign
of the residual so that inner products with decoded keys are unbiased, is not
offered. KVCacheManagerV2 re-encodes a Page each time it offloads the Page
again after an onboard, and the QJL error of `prod` compounds over these round
trips, whereas the error of TurboQuant-mse stays the same (see
[Reconstruction Quality](#reconstruction-quality)).

Each cold Page is one compact storage blob. For conventional MHA, MQA, and GQA,
the K and V buffers are encoded; for key-only MLA, the latent Attention key is
encoded, including widths that are not a power of two, such as 576 values.
Values that are not quantized, such as RoPE when `skip_rope_quantization` is
`true`, are copied at the hot-cache precision into the same blob, and auxiliary
roles in the same Attention lifecycle, such as a DSA index key, are appended
losslessly. Non-Attention lifecycles, including GDN, SSM, and Conv state, use
the default lossless cold-page codec.

Disk migration uses pinned Host staging, exactly as for NVFP4: the Host and
Disk tiers share one TurboQuant representation.

| `turboquant_bits` | Bits per stored value, head dimension 128[^bits] | BF16 Page compression |
| --- | --- | --- |
| `2`, `2.5`, `3`, `3.5`, `4` | 2.125, 2.53, 3.125, 3.53, 4.125 | 7.5x, 6.3x, 5.1x, 4.5x, 3.9x |
| NVFP4, for comparison | 4.5 | 3.6x |

[^bits]: Including per-vector scales and, for 2.5 and 3.5
    bits, the channel masks at the default 32 tokens per Page. The cold-page
    size formula is in the
    [feature documentation](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/kv-cache-compression.md#turboquant-cold-pages).

This is different from an active quantized KV cache. Do not set
`kv_cache_config.dtype: nvfp4` for this feature: TurboQuant decodes into an
FP16, BF16, or FP8 active KV cache, and TensorRT-LLM rejects the configuration
when the active KV cache is NVFP4. Cold-page compression does not change Page
identity, token count, block reuse, scheduling, or the Attention-visible GPU
layout.

## Supported Cache Types

| Cache type | Cold-page behavior |
| --- | --- |
| MHA, MQA, and GQA Attention KV | Supported; K and V are encoded with TurboQuant |
| Key-only MLA Attention KV | Supported; the latent Attention key is encoded with TurboQuant |
| GDN, SSM, and Conv state | Skipped by quantization and preserved losslessly |
| DSA and other auxiliary buffers | Skipped by quantization and preserved losslessly |
| DeepSeek-V4 CSA cache | Supported; each 512-value row is encoded with TurboQuant (only its 448 NoPE values with `skip_rope_quantization`), and the indexer cache is preserved losslessly |
| DeepSeek-V4 SWA, HCA, and compressor state | Preserved losslessly |

The current implementation requires the PyTorch backend, the native C++
KVCacheManagerV2, and a GPU with compute capability 8.0 or newer (8.9 or newer
for an FP8 active KV cache); its kernels are written in Triton. Hot Attention KV
can use FP16, BF16, or FP8. KV-cache
block reuse remains supported because Page and token identity are unchanged.
One-model MTP-EAGLE and EAGLE3 are supported: target and draft KVCMs encode
their cold Pages independently, and draft cold Pages always quantize whole
vectors. HELIX context parallelism is not currently supported.

KVCacheManagerV2 is required and is the default
(`kv_cache_config.use_kv_cache_manager_v2: true`), so there is nothing to set;
`false`, or `auto` on a model without a V2 preference, selects V1, which cold
Pages reject. A nonzero Host or Disk cache is also required for Pages to cross
a compression boundary, unless a transferring role (`both`, `producer`, or
`consumer`) of the `mooncake-store` KV connector is configured: its pool takes
the place of those tiers and holds the Pages in the same TurboQuant
representation (a `capacity` server keeps its local tiers; connector
restrictions such as no speculative decoding or recurrent-state layers still
apply — see [KV cache connector restrictions](../../docs/source/features/kv-cache-connector.md#restrictions)).

### Tested Models

- Qwen3.8-Flash-Next (GQA with partial RoPE, QSA sparse attention, GDN layers)
- GLM-5.3-Flash (kpool sparse MLA latent, KDA layers)

This is a tested-model list, not an exhaustive support list. Other models that
use the supported cache types above are expected to work, subject to their
checkpoint, parallelism, Attention-backend, and hardware requirements.

## Qwen3-8B on One GPU

The following example uses a regular BF16 checkpoint. Attention KV stays BF16
on the GPU and uses 3-bit TurboQuant only while it resides in the 8 GiB Host
tier.

```python
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import (
    ColdPageQuantizationCompressionConfig,
    KvCacheConfig,
)

with LLM(
    model="Qwen/Qwen3-8B",
    backend="pytorch",
    max_seq_len=4096,
    max_batch_size=4,
    kv_cache_config=KvCacheConfig(
        dtype="auto",
        enable_block_reuse=False,
        host_cache_size=8 << 30,
    ),
    kv_cache_compression_config=ColdPageQuantizationCompressionConfig(
        quant="turboquant",
        turboquant_bits=3,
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

kv_cache_config:
  dtype: auto
  enable_block_reuse: false
  host_cache_size: 8589934592  # 8 GiB

kv_cache_compression_config:
  algorithm: quantization_for_cold_page
  quant: turboquant
  turboquant_bits: 3     # 2, 2.5, 3, 3.5, or 4
```

```bash
trtllm-serve Qwen/Qwen3-8B --config qwen3-cold-turboquant.yaml
```

With 2, 3, or 4 bits, the same configuration is available from the LLM API
example script:

```bash
python examples/llm-api/llm_kv_cache_compression.py \
  --compression-method turboquant-cold-page \
  --model Qwen/Qwen3-8B \
  --turboquant-bits 3
```

This smoke test disables block reuse and covers basic inference and
configuration; a short request can remain entirely on the GPU. To exercise the
cold tier, use the workload in the next section.

## Verify Activation

Configuration alone does not prove that a Page crossed the compression
boundary. The following script keeps the GPU KV cache small, enables block
reuse, pushes a set of long prefixes out to the Host tier, and then asks new
questions about the first prefixes so that their Pages are onboarded and
decoded again. It prints the KV-cache iteration statistics that show the
movement.

```python
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import (
    ColdPageQuantizationCompressionConfig,
    KvCacheConfig,
)

documents = [
    f"Document {index}: " + " ".join(f"fact-{index}-{word}" for word in range(400))
    for index in range(8)
]
sampling = SamplingParams(max_tokens=16, temperature=0.0)


def collect(llm):
    """Drain the iteration statistics recorded since the previous call and total them."""
    totals = {"offload": 0, "onboard": 0, "cached_tokens": {}, "cold_slot_sizes": set()}
    records = []
    while batch := llm.get_stats(timeout=2):
        records += batch
    for stats in records:
        for pool in stats.get("kvCacheIterationStatsByPoolGroup", {}).values():
            totals["offload"] += pool["iterOffloadBytes"]
            totals["onboard"] += pool["iterOnboardBytes"]
        tiers = stats.get("kvCacheLevelTiers", [])
        for tier, tokens in zip(tiers, stats.get("iterCachedTokensByLevel", [])):
            totals["cached_tokens"][tier] = totals["cached_tokens"].get(tier, 0) + tokens
        for pool in stats.get("kvCacheIterationStatsByColdPoolGroup", {}).values():
            totals["cold_slot_sizes"].update(pool["slotSize"])
    return totals


with LLM(
    model="Qwen/Qwen3-8B",
    backend="pytorch",
    max_seq_len=4096,
    max_batch_size=1,
    enable_iter_perf_stats=True,
    kv_cache_config=KvCacheConfig(
        enable_block_reuse=True,
        max_tokens=8192,  # a GPU tier that the documents overflow
        host_cache_size=8 << 30,
    ),
    kv_cache_compression_config=ColdPageQuantizationCompressionConfig(
        quant="turboquant",
        turboquant_bits=4,
    ),
) as llm:
    for document in documents:  # fill the GPU tier and offload the oldest prefixes
        llm.generate([document + "\nSummarize the document."], sampling)
    fill = collect(llm)
    for document in documents[:2]:  # reuse prefixes that now live in the Host tier
        llm.generate([document + "\nWhich fact comes first?"], sampling)
    reuse = collect(llm)  # only the two reuse requests

    print("fill: offload bytes:", fill["offload"])
    print("reuse: onboard bytes:", reuse["onboard"])
    print("reuse: reused prompt tokens by tier:", reuse["cached_tokens"])
    print("cold slot sizes:", sorted(fill["cold_slot_sizes"] | reuse["cold_slot_sizes"]))
```

Look for these signals:

* Offload bytes (`iterOffloadBytes`) of the fill phase become nonzero while the
  later documents push the earlier prefixes out of the GPU tier, and onboard
  bytes (`iterOnboardBytes`) of the reuse phase become nonzero when the last two
  requests reuse them.
* The reused prompt tokens of the reuse phase, which holds only the last two
  requests, are attributed to the `host` tier (`iterCachedTokensByLevel`,
  labeled by `kvCacheLevelTiers`).
* The cold slot size (`slotSize` of `kvCacheIterationStatsByColdPoolGroup`) is
  the TurboQuant cold-page size rather than the hot Page size: about 1.2 MiB
  instead of 4.5 MiB for Qwen3-8B (36 layers, 8 KV heads, head dimension 128)
  at 4 bits. This shows that the cold tier holds TurboQuant Pages, not lossless
  copies.

For a scripted version of this check on a multi-GPU model, see
`examples/kv_cache_compression/cold_tier_accuracy.py`: it prints the offload and onboard bytes,
the per-tier reuse, and the cold and hot page sizes, and marks a run invalid when no prefix
block was reused from a cold tier.

With `trtllm-serve`, run enough concurrent or reusable long-context requests to
create GPU KV pressure, then inspect the server's `/metrics` endpoint. Both of
the following counters should become nonzero when the workload offloads and
later reuses cold Pages:

* `trtllm_kv_cache_offload_bytes_total`
* `trtllm_kv_cache_onboard_bytes_total`

The counters cover all KVCM migrations, including lifecycles that use the
lossless fallback. In disaggregated serving, each context or generation worker
owns its own local KVCM and cold-tier quota, so put `kv_cache_config` and
`kv_cache_compression_config` on every worker that uses a local Host or Disk
tier, and check each worker.

## Disk Tier

Add a Disk tier behind the Host tier with a positive `disk_cache_size` and an
existing `disk_cache_path` directory. TensorRT-LLM writes the same TurboQuant
cold Pages to Disk through pinned Host staging.

```yaml
kv_cache_config:
  host_cache_size: 8589934592    # 8 GiB
  disk_cache_size: 68719476736   # 64 GiB
  disk_cache_path: /path/to/kv-cache-dir

kv_cache_compression_config:
  algorithm: quantization_for_cold_page
  quant: turboquant
  turboquant_bits: 4
```

## Skipping RoPE Quantization

`skip_rope_quantization` has the same meaning and model support as for NVFP4
cold pages: by default all values are quantized, and with
`skip_rope_quantization: true` the position-encoded (RoPE) part of each K vector
is copied at its hot-cache precision while the rest is encoded with TurboQuant.
RoPE preservation is available for DeepSeek-V4, GLM-5 (`glm_moe_dsa`), and the
Qwen3.5 series; other models log a warning and quantize whole vectors, and
draft-model cold Pages always quantize whole vectors.

```yaml
kv_cache_compression_config:
  algorithm: quantization_for_cold_page
  quant: turboquant
  turboquant_bits: 4
  skip_rope_quantization: true
```

DeepSeek-V4 compressed (CSA) rows follow the option too: by default TurboQuant
encodes all 512 values of a row as one instance, and with
`skip_rope_quantization: true` it copies the 64 RoPE values and encodes the 448
NoPE values. There is no TurboQuant counterpart of the NVFP4 2FP4 RoPE format,
and `nvfp4_residual_dim` is rejected with `quant: turboquant`. DeepSeek-V4 requires
`tokens_per_block` of 128 or 256, and cold-page compression does not cover the
FP8 `fp8_ds_mla` footer-scale KV layout.

## Accuracy and Performance

TurboQuant is lossy, and its error depends on the bit width. Measure
the accuracy effect on your model and workload before deployment, and compare
it with NVFP4 cold pages at the same cold-tier quota.

### Reconstruction Quality

BF16 K/V vectors with head dimension 128, encoded into cold Pages and decoded back, have this
normalized MSE `||x - x_hat||^2 / ||x||^2` on structured inputs ("outlier channels" has two
channels 10-25x larger than the rest, like real K):

| Bits | Paper (d = 128) | Gaussian | Outlier channels | Sparse | One-hot | All-equal | Norms 1e-6..1e6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.117 | 0.115 | 0.110 | 0.116 | 0.115 | 0.127 | 0.115 |
| 2.5 | between | 0.092 | 0.056 | 0.088 | 0.085 | 0.093 | 0.092 |
| 3 | 0.034 | 0.034 | 0.032 | 0.034 | 0.034 | 0.035 | 0.033 |
| 3.5 | between | 0.027 | 0.017 | 0.025 | 0.024 | 0.030 | 0.027 |
| 4 | 0.0094 | 0.0092 | 0.0086 | 0.0092 | 0.0092 | 0.0094 | 0.0091 |
| NVFP4 | | 0.0091 | 0.0084 | 0.0014 | 0 | 0 | 0.51 |

The per-vector least-squares scale puts TurboQuant slightly below the paper's distortion on most
inputs; the all-equal vector, a single direction and so a single sample of the error, lands up
to 8% above it.
Fractional bits give their extra bit to the quarter of the channels with the largest energy over
the first tokens of each head (here, those of the first encode). Inputs whose large channels stay the same from token to token
(the outlier-channel column, like real K) gain the most; inputs whose large values move between
channels (sparse, one-hot) gain little over the Gaussian case.

KVCacheManagerV2 re-encodes a Page each time it offloads the Page again after an onboard.
Repeating the round trip on the outlier-channel input, each time re-encoding the decoded Page,
gives:

| Bits | 1 round trip | 4 round trips | 16 round trips |
| --- | --- | --- | --- |
| 4 / 3 / 2 | 0.0086 / 0.0314 / 0.1092 | 0.0086 / 0.0314 / 0.1092 | 0.0086 / 0.0314 / 0.1092 |
| 3.5 / 2.5 | 0.0176 / 0.0593 | 0.0185 / 0.0593 | 0.0185 / 0.0593 |
| NVFP4 | 0.0084 | 0.0084 | 0.0084 |

The cold bytes settle after a few round trips and then repeat with period 1 or 2: most vectors
reproduce their codes, and a few alternate between two codes (the unit tests run 32 round trips
and check that the last 8 repeat with period 1 or 2). At integer bit widths the error stays where
one round trip leaves it (within 1.5% with an FP8 KV cache, whose decoded values are rounded
again). Fractional bits keep each KV head's channel split, so their codes settle the same way: on
this input the 3.5-bit error moves once, by 5%, as a few codes next to a decision boundary change,
and then stays; on the GLM-5.3 latents below it does not move. The paper's TurboQuant-prod is not
offered because its
error compounds instead; a prototype measured 0.55, 16.9, and 2.3e6 after 1, 4, and 16 round trips
at 2 bits, and 0.051, 0.31, and 7.0 at 4 bits.

The same round trips on real vectors, 24,576 MLA latents of GLM-5.3 (BF16, 512 NoPE + 64 RoPE
values; 48 layers x 512 tokens read from the KV cache of an end-to-end run), give this normalized
MSE for the whole latent:

| Bits | 1 / 4 / 16 round trips | 1 / 4 / 16 round trips with `skip_rope_quantization` |
| --- | --- | --- |
| 2 | 0.1148 / 0.1148 / 0.1148 | 0.0213 / 0.0213 / 0.0213 |
| 2.5 | 0.0468 / 0.0468 / 0.0468 | 0.0175 / 0.0175 / 0.0175 |
| 3 | 0.0328 / 0.0328 / 0.0328 | 0.0062 / 0.0062 / 0.0062 |
| 3.5 | 0.0131 / 0.0131 / 0.0131 | 0.0051 / 0.0051 / 0.0051 |
| 4 | 0.0089 / 0.0089 / 0.0089 | 0.0017 / 0.0017 / 0.0017 |

The 64 RoPE values carry most of a latent's energy (median norm 13.5, against 4.2 for the 512 NoPE
values), so keeping them lossless lowers the error of the whole latent. Every setting keeps the
error of one round trip, the fractional ones too, since each latent head keeps the channel split
chosen from its first tokens; 3.5 bits stays well below the error of 3 bits.

### Encode and Decode Time

Each time below is one encode or one decode call (256 Pages per call unless noted, cold Pages in
pinned host memory, median of 20) for TurboQuant and NVFP4 on the same GPU, measured with the
speed of light (SOL) of the same transfer. On one GB300, with the pinned memory on the GPU's own
CPU socket (the GPU reads it at 211 GB/s and writes it at 193 GB/s) and on the other socket
(126 GB/s and 122 GB/s):

| Case | Geometry and TurboQuant setting | Cold Page KiB, TurboQuant / NVFP4 | Own socket: encode / decode us (vs NVFP4) | Other socket: encode / decode us (vs NVFP4) |
| --- | --- | --- | --- | --- |
| `glm5-bf16-mse4` | GLM-5 MLA latent, 78 x {K} x 1 x 32 x 576, BF16, 4 bits | 717 / 790 | 1078 / 1200 (0.98x / 1.20x) | 1591 / 1566 (0.92x / 0.94x) |
| `glm5-bf16-mse3` | same, 3 bits | 541 / 790 | 847 / 1248 (0.77x / 1.25x) | 1227 / 1541 (0.71x / 0.93x) |
| `glm5-bf16-mse3.5` | same, 3.5 bits | 586 / 790 | 3286 / 5646 (2.99x / 5.67x) | 3291 / 6582 (1.91x / 3.94x) |
| `glm5-skiprope-bf16-mse4` | same, 4 bits, `skip_rope_quantization` (512 values quantized) | 941 / 1014 | 1782 / 1403 (1.27x / 1.10x) | 2045 / 2037 (0.93x / 0.96x) |
| `mla-fp8-mse4` | DeepSeek-V3.2 / Kimi-K3 MLA latent, 61 x {K} x 1 x 32 x 576, FP8, 4 bits | 560 / 618 | 796 / 920 (0.94x / 1.18x) | 1240 / 1230 (0.93x / 0.94x) |
| `mla-fp8-mse3.5` | same, 3.5 bits | 458 / 618 | 3085 / 4264 (3.62x / 5.47x) | 3088 / 4973 (2.30x / 3.79x) |
| `dsv4-csa-bf16-mse4` | DeepSeek-V4 CSA, 18 x {compressed, indexer} x 1 x 32 x {512, 34}, BF16, 4 bits | 183 / 220 | 449 / 380 (0.63x / 1.19x) | 482 / 450 (0.47x / 0.83x) |
| `dsv4-csa-bf16-mse3.5` | same, 3.5 bits | 159 / 220 | 513 / 500 (0.75x / 1.59x) | 547 / 593 (0.52x / 1.08x) |
| `dsv4-csa-skiprope-bf16-mse4` | same, `skip_rope_quantization` (both formats keep RoPE) | 237 / 252 | 364 / 392 (1.03x / 1.20x) | 548 / 537 (1.00x / 0.99x) |
| `llama8b-bf16-mse4` | Llama-3.1-8B GQA, 32 x {K, V} x 8 x 32 x 128, BF16, 4 bits | 1056 / 1152 | 1458 / 1334 (0.92x / 0.92x) | 2292 / 2247 (0.92x / 0.93x) |
| `llama8b-bf16-mse3.5` | same, 3.5 bits | 904 / 1152 | 1635 / 2005 (1.03x / 1.39x) | 2016 / 2239 (0.81x / 0.92x) |
| `gqa-hd64-bf16-mse4` | GQA, 36 x {K, V} x 8 x 32 x 64, BF16, 4 bits | 612 / 648 | 849 / 784 (0.94x / 0.96x) | 1333 / 1322 (0.94x / 0.96x) |
| `glm5-bf16-mse4-8pages` | as `glm5-bf16-mse4`, 8 Pages per call | 717 / 790 | 64 / 84 (1.25x / 1.75x) | 74 / 102 (1.04x / 1.50x) |

Conventional K/V Pages are bound by the host link in both formats (96-100% of SOL), so
TurboQuant takes about the NVFP4 time scaled by the cold-page size. MLA latents and DeepSeek-V4
CSA rows need more decode work per byte, because every instance (up to 512 values) is rotated
back on tensor cores: on the faster link their decode takes 1.1-1.25x the NVFP4 time, while
encode stays at or below it; on the slower link both are link bound and TurboQuant is faster.
With `skip_rope_quantization` the GLM-5 latent is a single 512-value instance, whose encode takes
1.27x the NVFP4 time; its decode accumulates the output in two halves from codes read once.
DeepSeek-V4 CSA rows are one 512-value instance by default; NVFP4's default format quantizes
their RoPE as two FP4 components, which makes its encode slow, so `dsv4-csa-skiprope-bf16-mse4`
compares like with like. Small calls are bound by fixed costs, such as the one decode launch per
instance of a 576-value latent.

Fractional bit widths code every KV head of a Page on its own, 32 rows at a time, whereas integer
bit widths code larger tiles across heads and Pages, so the fractional rows above are bound by
compute rather than by the host link: their times hardly change between the two sockets, while
NVFP4 gets faster on the faster link. There, Llama-3.1-8B K/V Pages take 1.0x the NVFP4 time to
encode and 1.4x to decode, DeepSeek-V4 CSA rows 0.75x and 1.6x, and MLA latents 3.0-3.6x and about
5.5-5.7x (on the slower link 0.8x and 0.9x, 0.5x and 1.1x, and 1.9-2.3x and 3.8-3.9x). A 576-value latent
forms groups of 144 and 432 values, which the kernels code in chunks of 16. Where the migration
time matters more than a 14% smaller cold Page, 4 bits is faster and more accurate. The launch shapes of rows wider than 256 values were
measured on GB300 (SM103) and apply to SM100-family GPUs; other GPUs use generic shapes. Measure on
your system before relying on these numbers.

### End-to-End Smoke Test

`examples/kv_cache_compression/cold_tier_accuracy.py` checks that a model still answers through
decoded cold Pages; it is a smoke test, not accuracy evidence. It prefills synthetic prefixes of
name-and-code facts, pushes their Pages to the Host tier with unrelated prompts, and then asks
easy exact-match questions whose prefixes must be onboarded and decoded again. A run counts only
if the iteration statistics of its question phase show Attention Pages reused from the cold tier
(Disk with `--disk`) and bytes onboarded; they do not show which questions those Pages served,
and each Page goes to the cold tier and back once. With TP4/EP4 on four GB300 GPUs, greedy
decoding, two 6144-token prefixes, and 400 questions:

The counts below were measured with an earlier version of the synthetic name pools; they are
historical results, not measurements of the datasets generated by the current script.

| Model | none | NVFP4 | TurboQuant 4 | TurboQuant 3 |
| --- | --- | --- | --- | --- |
| Qwen3.8-Flash-Next-FP8 | 400/400 | 400/400 | 400/400 | 400/400 |
| GLM-5.3-Flash | not run | not run | 400/400 | 397/400 |

## Enablement Checklist

1. Run the PyTorch backend on a GPU with compute capability 8.0 or newer, or
   8.9 or newer with an FP8 active KV cache.
2. Keep the native C++ KVCacheManagerV2, the default: do not set
   `use_kv_cache_manager_v2` to `false`, or to `auto` on a model without a V2
   preference.
3. Keep `kv_cache_config.dtype` at the model's intended runtime KV type:
   `auto`, FP16/BF16, or FP8. An active NVFP4 KV cache is rejected.
4. Provision a nonzero Host cache and, optionally, a Disk cache. A positive
   `disk_cache_size` also requires `disk_cache_path` to name an existing
   directory. With a transferring role (`both`, `producer`, or `consumer`) of
   the `mooncake-store` KV connector, leave both at 0: its pool holds the
   TurboQuant Pages instead (a `capacity` server does not transfer Pages to the
   pool and retains the local cold-tier requirement).
5. Set `kv_cache_compression_config.algorithm` to
   `quantization_for_cold_page`, `quant` to `turboquant`, and choose
   `turboquant_bits`.
6. Apply both cache configurations to every worker that owns a local cold tier
   (or apply the same `kv_cache_compression_config` to every server sharing a
   `mooncake-store` pool).
7. Verify nonzero offload and onboard bytes, and a cold slot size smaller than
   the hot Page, under a workload that creates real KV pressure (this also
   applies to a `mooncake-store` `capacity` server, which keeps its local cold
   tiers and runs no Mooncake codec). For transferring roles (`both`,
   `producer`, or `consumer`) of `mooncake-store`, local tier counters stay 0:
   check the worker startup log for `stores pages through the KV cache's
   cold-page codec` to confirm setup. On a `consumer` or `both` server sharing
   a populated pool, run a reusable-prefix workload with debug logging enabled
   and verify a nonzero `loaded <N> encoded pages` message; a `producer` never
   loads pages and emits no save-success log, so verify it by the startup line
   and the absence of `failed to save <N> of <M> encoded pages` warnings.

`KvCacheConfig` and KVCacheManagerV2 own capacity, Page/Slot allocation,
cache-level routing, migration batching, completion events, and mapping
publication. `ColdPageQuantizationCompressionConfig` and its codec own only the
cold representation and its encode/decode policy.

For the underlying KVCM lifecycle and codec ABI, see
[KVCacheManagerV2 Cold-Page Codec Design](https://nvidia.github.io/TensorRT-LLM/developer-guide/kv-cache-cold-page-codec.html).
