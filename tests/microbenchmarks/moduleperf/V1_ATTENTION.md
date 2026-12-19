<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# V1 attention timing

The `v1_attention` recipe measures one production attention-layer `forward`
per iteration:

| CSV `impl` | Production class | Measured work |
| --- | --- | --- |
| `v1_gqa` | `LlamaAttention` | QKV projection, RoPE, paged TRTLLM attention, output projection |
| `v1_mla` | `DeepseekV3Attention` | Q/KV down and up projections, RMSNorms, YaRN RoPE, TRTLLM decode over the paged latent cache, output projection |

The timed inputs are packed hidden states, position IDs, and prepared attention
metadata. Model construction, deterministic synthetic checkpoint loading,
cache allocation, and initialization of any cached prefix are outside timing.
The same logical step is replayed each iteration; the benchmark does not grow
sequences across iterations. CUDA graph capture, warmup, iteration count and
subprocess isolation are controlled by the same runner settings as before.

For example, the existing GQA context smoke row now runs a full Llama attention
layer on `[16, 256]` hidden states instead of passing a precomputed `[16, 512]`
fused QKV tensor to the backend. The CSV schema and existing case IDs are
unchanged, but plot the whole-module timings separately from old backend-only
results. The weight provenance `layout_version` ends in `/v2` for these results.
`--resume_from` reuses only V1 attention rows with the matching layout version;
older backend-only rows are discarded and their candidates run again.

For MLA, CSV `num_kv_heads=1` describes the latent cache, not the expanded
projection head count. MLA remains decode-only. Its production absorbed
projections support BF16 activations here, with an unquantized or FP8 cache.

Run the three smoke rows on a CUDA machine with a matching TensorRT-LLM build:

```bash
PYTHONPATH=tests/microbenchmarks python3 -m moduleperf \
  --case_file tests/microbenchmarks/moduleperf/cases/smoke_attention.csv \
  --output_file /tmp/v1-attention-smoke.json
```

Repeat with `--mode cuda_graph` to check graph capture and replay.
