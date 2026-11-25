<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Developing MiniMax-H3 with Modeling V2

Base H3 and FastH3 follow the [VisualGen Modeling V2 developer guide](../../README.md).

## Run a target

Set `H3_CHECKPOINT` to the checkpoint directory and run from the repository root:

```bash
python examples/visual_gen/models/minimax_h3.py \
    --model "$H3_CHECKPOINT" \
    --visual_gen_args examples/visual_gen/configs/minimax-h3-bf16-1gpu.yaml
```

| Checkpoint | V2 target | Denoising schedule |
| --- | --- | --- |
| Base H3 | [h3_pipeline/](h3_pipeline/) supports BF16, FP8, block-scaled FP8 and NVFP4. | The default 50 sigma points include zero and give 49 updates. |
| FastH3 | [fasth3/](fasth3/) uses the checkpoint's learned compression gate and video sparse attention. | The released eight-step checkpoint supplies nine sigma points. |

The [H3 router](pipeline_registry.py) checks `fastvideo_inference.json`. A `fasth3-` schema selects FastH3, and an ordinary base checkpoint selects the base pipeline. Each worker logs its target in `AutoPipeline: Creating`.

## Attention and parallelism

[components/attention.py](components/attention.py) owns projections, normalization, RoPE, and layer-boundary input validation; [components/attention_adapters/](components/attention_adapters/) wraps one [catalog/attention/](../../catalog/attention/) entry per adapter module, selected once at load in [dispatch.py](components/attention_adapters/dispatch.py), with model-facing capabilities declared on the adapter classes; [scheduled_sparse.py](components/attention_adapters/scheduled_sparse.py) composes dense and sparse adapters across layers and denoising steps.

H3-specific deviations from catalog defaults:

- `vanilla.py` calls PyTorch SDPA directly with no catalog entry, and `sol.py` falls back to `cute_fmha` or SDPA when `sol_attention` is ineligible for the runtime shape.
- Unquantized TRTLLM context and TRTLLM SOL provide `KeyPadding.PREFIX` by trimming trailing padding via a host `valid_seq_len` prefix inside the H3 adapter, whereas their catalog ops declare `KeyPadding.NONE`.

```text
TP       project local heads -> attention on those heads -> output projection and sum
Ulysses  local tokens -> exchange Q/K/V -> attention on all tokens for local heads -> return exchange
```

For TP, attention assigns heads and [Linear](components/linear.py) owns the projection shards and output reduction. The [Ulysses component](components/ulysses_attention.py) coordinates both exchanges around attention.

With the default `async_ulysses: false` and `ulysses_head_plan: null`, it uses native Ulysses. Setting `ulysses_head_plan: auto` tries copy-engine head grouping for eligible dense `VANILLA` or `FA4` BF16 attention on single-node SM100/SM103 groups, with native fallback. `whole`, `per_head`, or a split requests copy engines on this supported path and reports a failure if an eligible call cannot run. `auto` falls back to native Ulysses with one INFO log when CE is ineligible. On a CE-capable layer, an ineligible call with an explicit plan errors before the exchange. An attention backend without a copy-engine adapter keeps native Ulysses with one WARNING for an explicit plan.

Setting `async_ulysses: true` selects the separate schedule that starts each transfer as its Q, K, or V projection finishes and requires `ulysses_head_plan: null`.

## Key verification paths

- Unit tests: [tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/](../../../../../../tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/)
- Quality and lifecycle tests: [tests/integration/defs/visual_gen/modeling_v2/minimax_h3/](../../../../../../tests/integration/defs/visual_gen/modeling_v2/minimax_h3/) (including [test_minimax_h3_sleep.py](../../../../../../tests/integration/defs/visual_gen/modeling_v2/minimax_h3/h3_pipeline/test_minimax_h3_sleep.py))
- Import allowlist: [test_dependencies.py](../../../../../../tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_dependencies.py)
- CBTS native dependency rules: [jenkins/scripts/cbts/cbts/rules/visual_gen.py](../../../../../../jenkins/scripts/cbts/cbts/rules/visual_gen.py)
