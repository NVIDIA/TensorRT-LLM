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

| Checkpoint | V2 target | Selection and denoising schedule |
| --- | --- | --- |
| Base H3 (general) | [h3_pipeline/](h3_pipeline/) supports BF16, FP8, block-scaled FP8, NVFP4, and other GPU architectures or backends. | The default 50 sigma points include zero and give 49 updates. |
| Base H3 (1x SM100 BF16 CUTEDSL) | [h3_bf16__sm_100__u1/](h3_bf16__sm_100__u1/) | Selected for 1-GPU SM100 (`sm_100`) dense BF16 `CUTEDSL` with `cuda_graph.enable=false` and `torch_compile.enable=true`. |
| Base H3 (2x SM100 BF16 CUTEDSL) | [h3_bf16__sm_100__u2/](h3_bf16__sm_100__u2/) | Selected for 2-GPU SM100 dense BF16 `CUTEDSL` with `ulysses_size=2`, `parallel_vae_size` in `{1, 2}`, and `text_encoder_tp_size=1`. |
| Base H3 (4x SM100 BF16 CUTEDSL) | [h3_bf16__sm_100__u4/](h3_bf16__sm_100__u4/) | Selected for 4-GPU SM100 dense BF16 `CUTEDSL` with `ulysses_size=4`, `parallel_vae_size` in `{1, 4}`, and `text_encoder_tp_size=1`. |
| Base H3 (8x SM100 BF16 CUTEDSL) | [h3_bf16__sm_100__u8/](h3_bf16__sm_100__u8/) | Selected for 8-GPU SM100 dense BF16 `CUTEDSL` with `ulysses_size=8`, `parallel_vae_size=8`, and `text_encoder_tp_size=4`. |
| FastH3 | [fasth3/](fasth3/) uses the checkpoint's learned compression gate and video sparse attention. | The released eight-step checkpoint supplies nine sigma points. |

The [H3 router](pipeline_registry.py) checks `fastvideo_inference.json` first for FastH3, then matches the SM100 BF16 `CUTEDSL` targets above (SM103 stays on `h3_pipeline`), and falls back to `h3_pipeline`. Each worker logs its target in `AutoPipeline: Creating`. The four SM100 targets disable `torch_compile.enable_autotune` on their internal config copy and log an INFO notice when doing so. On `u4` and `u8`, peer-write workspaces size slots for the cross-host packed-row budget (about 115k rows) with an automatic smaller-slot retry on allocation pressure and NCCL fallback beyond slot capacity. Multi-GPU SM100 targets calibrate per-GPU load balancing once at startup against the host's hardware clocks, so outputs for a fixed seed stay deterministic within a running server while differing up to BF16 diffusion sensitivity across distinct physical nodes.

## Attention and parallelism

[components/attention.py](components/attention.py) owns projections, normalization, RoPE, and layer-boundary input validation; [components/attention_adapters/](components/attention_adapters/) wraps one [catalog/attention/](../../catalog/attention/) entry per adapter module, selected once at load in [dispatch.py](components/attention_adapters/dispatch.py), with model-facing capabilities declared on the adapter classes; [scheduled_sparse.py](components/attention_adapters/scheduled_sparse.py) composes dense and sparse adapters across layers and denoising steps.

H3-specific deviations from catalog defaults:

- `vanilla.py` calls PyTorch SDPA directly with no catalog entry, and `sol.py` falls back to `cute_fmha` or SDPA when `sol_attention` is ineligible for the runtime shape.
- Unquantized TRTLLM context, TRTLLM SOL, and unquantized dense CUTEDSL provide `KeyPadding.PREFIX` by trimming trailing padding via a host `valid_seq_len` prefix inside the H3 adapter, whereas their catalog ops declare `KeyPadding.NONE`.
- On SM 107, `fa4.py` asks the catalog FA4 entry for its 2-CTA forward (`two_cta=True`), which the catalog leaves off by default. `FA_DISABLE_2CTA=1` disables this per-call opt-in; FA4's own configuration and shape rules still apply.
- On SM 100 and SM 103, unquantized dense `cute_fmha.py` (`backend: CUTEDSL`) routes eligible BF16 calls to `ops/dit_attn_cute.py`. See `H3DitAttnCute.can_use` for eligibility rules. The kernel compiles one binary per device and mode on first use for all sequence lengths, head counts, and aligned strides. When a partial 512-row tail adds a scheduling round and FA4 is available, FA4 split-key attention runs those trailing rows. On other GPUs such as SM 107, unpadded dense calls use `cute_fmha`, while prefix-padded dense calls use PyTorch SDPA on the trimmed prefix.

With the FA4 backend on B200-class GPUs, when a request's packed sequence length leaves a partial last 256-row block that costs FA4 one more scheduling round, [flash_attention_4.py](../../catalog/attention/flash_attention_4.py) runs that block as a second FA4 call. The default warmup request's length does not select that call, so its kernels compile on first use in a server process, inside a live request, which then takes a few seconds longer. Shorter and longer partial blocks use separate kernels, so this can happen on two requests. Results match the single call up to rounding.

```text
TP       project local heads -> attention on those heads -> output projection and sum
Ulysses  local tokens -> exchange Q/K/V -> attention on all tokens for local heads -> return exchange
```

For TP, attention assigns heads and [Linear](components/linear.py) owns the projection shards and output reduction. The [Ulysses component](components/ulysses_attention.py) coordinates both exchanges around attention; its async path starts transfers as each projection becomes ready. Sync Ulysses selects the [peer-write exchange](components/ulysses_peer_write_attention.py) by rule for an FA4 or unquantized dense CUTEDSL layer whose Ulysses group is all 2, 4 or 8 ranks of SM100, SM103 or SM107 GPUs, placed either on one node or on several nodes of one multi-node NVLink domain in which every rank can export and import fabric memory: it stores Q/K/V and the attention output straight into its peers' receive buffers. Every other layer, group or call keeps the all-to-all exchange. Across nodes, the receive buffers are reserved at load for a fixed packed-row budget based on the maximum output canvas and duration, with room for keyframes and context; a longer sequence keeps the all-to-all exchange. On SM100 for FA4 and on SM100 or SM103 for unquantized dense CUTEDSL, a layer with at least two heads a rank can also return the output of all its heads but the last by copy engine while the last head attends. For calls that use peer write, a sequence length that the adapter declines, or a group spanning hosts, uses the store kernel for the full output. Unlike the all-to-all exchange, the peer-write exchange keeps state between the two halves of an attention call: a request whose attention raises on every rank leaves that call open, and the pipeline closes it collectively at the start of the next request, which is served. When a rank fails alone, or inside a store launch, the ranks cannot be realigned and the worker processes have to be restarted.

With the default `async_ulysses: false` and `ulysses_head_plan: null`, eligible FA4 and unquantized dense CUTEDSL layers select peer write as described above. Setting `ulysses_head_plan: auto` selects copy-engine head grouping for eligible dense `VANILLA` or `FA4` BF16 attention on single-node SM100/SM103 groups, with native all-to-all fallback and one INFO log when CE is ineligible. An explicit `whole`, `per_head`, or split plan requests copy engines on this supported path and reports a failure if an eligible call cannot run. An attention backend without a copy-engine adapter keeps native Ulysses with one WARNING for an explicit plan. A non-null head plan takes precedence over peer-write selection.

Setting `async_ulysses: true` starts each transfer as its Q, K, or V projection finishes and requires `ulysses_head_plan: null`.

## Key verification paths

- Unit tests: [tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/](../../../../../../tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/)
- Quality and lifecycle tests: [tests/integration/defs/visual_gen/modeling_v2/minimax_h3/](../../../../../../tests/integration/defs/visual_gen/modeling_v2/minimax_h3/) (including [test_minimax_h3_sleep.py](../../../../../../tests/integration/defs/visual_gen/modeling_v2/minimax_h3/h3_pipeline/test_minimax_h3_sleep.py))
- Import allowlist: [test_dependencies.py](../../../../../../tests/unittest/_torch/visual_gen/modeling_v2/models/minimax_h3/test_dependencies.py)
- CBTS native dependency rules: [jenkins/scripts/cbts/cbts/rules/visual_gen.py](../../../../../../jenkins/scripts/cbts/cbts/rules/visual_gen.py)
