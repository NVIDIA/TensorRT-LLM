<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Level Methods: Mixed Precision by Cache Level

Status: prototype.

This document describes enabling a level method of KVCacheManagerV2 in TensorRT-LLM.

For an overview of all available compression methods, see
[KV Cache Compression](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/kv-cache-compression.md).

## Overview

KVCacheManagerV2 can keep its Pages in cache levels. A cache level is one hardware at one precision:

| Level | Hardware | Precision | Role |
| --- | --- | --- | --- |
| `gpu.hi` | GPU | high | New tokens are written here. Attention reads it |
| `gpu.lo` | GPU | low | Low-precision records. Attention reads it in place |
| `host.hi`, `host.lo` | Host | high, low | Where GPU Pages go under memory pressure, keeping their precision |
| `disk.hi`, `disk.lo` | Disk | high, low | The same, below the Host |

A Page lives in exactly one level, so a token is stored once. A level method decides which committed blocks of
the running requests move from `gpu.hi` to `gpu.lo`. It runs between model iterations, as a KV-cache
compression manager; memory pressure, admission, and Page migration stay with the cache manager.

| `algorithm` | Which blocks move to `gpu.lo` | Parameters |
| --- | --- | --- |
| `first_last_n` | Every block outside the first `first_n` and the last `last_n` tokens of a sequence | `first_n` (256), `last_n` (256) |
| `least_recently_selected` | The blocks Sparse Attention selected longest ago, once the running requests hold more than `hot_fraction` of `gpu.hi` | `hot_fraction` (0.5), `period` (16), `sample_period` (1), `max_blocks_per_round` (64), `protect_first_n` (256), `protect_last_n` (256) |
| `age_out` | A block, `max_age_steps` executor iterations after it was committed | `max_age_steps` (64) |

## Enable a Level Method

Name the method in `kv_cache_compression_config`. Nothing else is required: the method builds the cache levels
it needs and takes its own default shares of the KV budget.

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

The same as a `trtllm-serve` configuration file:

```yaml
kv_cache_compression_config:
  algorithm: first_last_n
  first_n: 256
  last_n: 256
kv_cache_config:
  use_kv_cache_manager_v2: true
```

## Set the Shares of the Levels

`kv_cache_config.level_mix` holds the shares of the cache levels, and nothing else. Each field is optional; a
share that is left out is the method's own default.

| Field | Meaning | Default |
| --- | --- | --- |
| `gpu_lo_fraction` | Share of the GPU KV budget held in `gpu.lo` | The method's own: 0.7; `first_last_n` derives it from `kv_cache_config.avg_seq_len` when that is set |
| `host_lo_fraction` | Share of the Host cache held in `host.lo` | The GPU share, so that a block keeps its precision when it leaves the GPU |
| `disk_lo_fraction` | Share of the Disk cache held in `disk.lo` | The Host share |

```yaml
kv_cache_compression_config:
  algorithm: first_last_n
kv_cache_config:
  use_kv_cache_manager_v2: true
  host_cache_size: 34359738368
  level_mix:
    gpu_lo_fraction: 0.5
    host_lo_fraction: 0.5
```

A request must fit `gpu.hi` by itself, exactly as it must fit the GPU cache without a level method. A larger
`gpu_lo_fraction` therefore holds more tokens in total and shortens the longest request. The startup log prints
both:

```text
Level-mix share: gpu.hi 0.50 of the gpu KV budget (22.13 GiB): given
Level-mix share: gpu.lo 0.50 of the gpu KV budget (22.13 GiB): given
Level-mix shares: the longest request (prompt and generated tokens) is ... tokens: it must fit gpu.hi by itself; gpu.hi and gpu.lo together hold ... tokens
```

With no `level_mix` the lines end in `default of first_last_n`.

## Support Matrix

* NVIDIA SM100-family GPU
* Paged KV Cache (`KVCacheManagerV2`) with the native C++ backend
* PyTorch backend

**Notes:**
1. A level method never changes the physical KV length, and it moves committed blocks only, so KV-cache block
   reuse keeps working.
2. Only one KV-cache compression method can be enabled for each LLM instance: a level method cannot be combined
   with cold-page quantization or TriAttention, and not with the `mixed_*` KV cache dtypes.
3. Beam search is not supported. Disaggregated serving is refused at startup.
4. Attention must be able to read `gpu.lo`. A model family that cannot do so yet runs with its high-precision
   levels only and logs the reason at startup.
5. Level methods have been run with GLM-5.2 and DeepSeek-V4-Flash.

## Write a New Level Method

A level method is written and exposed like every KV-cache compression algorithm: a config class in
`kv_cache_compression_config`, one branch of the factory, and a subclass of `KvLevelPolicy`. The method's
class declares the levels and the transition-matrix cells it needs and acts through one API (`self.kv`: page
information, `transfer`, retention hints). See the
[KV Cache Compression Development Guide](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/developer-guide/kv-cache-compression-development.md)
and the author's guide in `tensorrt_llm/_torch/kv_cache_compression/level_method.py`;
`tensorrt_llm/_torch/kv_cache_compression/age_out/age_out.py` is the smallest complete method.
