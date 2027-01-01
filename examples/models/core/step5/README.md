<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Step-5-Preview-NVFP4 on GB300 and B300

The experimental `modeling_v2` implementation loads the
`stepfun-ai/Step-5-Preview-NVFP4` vision-language checkpoint
(`Step5ForConditionalGeneration`, `step5_vl`) with
ModelOpt NVFP4 routed-expert weights. Attention, shared/dense experts, the final
three routed-expert layers, and the vision tower retain their checkpoint dtypes.
The target is limited to SM103 (GB300/B300).

## Serving text

Set `STEP5_MODEL` to the local `Step-5-Preview-NVFP4` checkpoint directory. It must include
the text and vision configurations, tokenizer assets, and indexed safetensors.
No remote Python code is required.

```bash
trtllm-serve "$STEP5_MODEL" --tp_size 4 --ep_size 4 \
  --config examples/models/core/step5/adp4.yml
```

The configuration enables attention DP4 and expert parallelism across four GPUs,
chunked prefill, block reuse, padded CUDA graphs, and a 9216-token sequence budget
for an 8192-token input plus 1024-token output. `modeling_v2: require` prevents
silently falling back to another implementation. Choose the request's output
length separately, for example `max_tokens: 1024` in an OpenAI request.

For attention TP4 with EP4 (TEP4), set `enable_attention_dp: false`. For TP4 with
MoE tensor parallelism, also use `--ep_size 1`. The router accepts these layouts.
Keep ranks in one NVLink domain when attention uses tensor parallelism.

| GPUs | Attention | MoE TP × EP |
| --- | --- | --- |
| 4 | TP4 | 4 × 1 or 1 × 4 |
| 8 | TP8 | 1 × 8, 2 × 4 or 4 × 2 |
| 16 | TP16 | 1 × 16 |
| 2, 4, 8, 16 or 32 | DP across all ranks | TP1, EP across all ranks |

Keep `kv_cache_config.dtype: auto` and `use_kv_cache_manager_v2: true`. The
checkpoint uses BF16 for attention K/V. Step-5 also keeps the sparse indexer's
token state and region summaries in BF16, with region summaries on the full
history and per-token `[k | z]` rows in a compact sliding-window pool.
Sliding-window attention pads the 192-wide heads to 256 and adjusts the softmax
scale, while full-attention pages store the 192 active columns natively.

For linear one-model MTP, add the following block to the serving configuration.
The checkpoint has three draft heads sharing one BF16 sliding-window cache.
Choose a draft length from one to three tokens.

```yaml
speculative_config:
  decoding_type: MTP
  use_mtp_vanilla: false
  max_draft_len: 3
```

## Images

The registered input processor accepts images through the standard OpenAI
`image_url` content format and LLM API `multi_modal_data={"image": ...}`. Use the
checkpoint's chat template so each image has an `<im_patch>` placeholder. The
processor creates the overview and crops, expands image spans, and the vision
tower replaces their token embeddings. Video and audio inputs are unsupported.

The processor records image spans and crop boundaries for chunked prefill.
The replicated tower runs inline during prefill. Encoder caching across requests,
item scheduling, encoder parallelism and breakable multimodal CUDA graphs are
disabled. Text-only and generation steps skip the tower.

## Disaggregated serving

Use the standard [disaggregated serving examples](../../../disaggregated/README.md)
with compatible Step-5 context and generation instances. Both roles require:

```yaml
cache_transceiver_config:
  backend: NIXL
  transceiver_runtime: PYTHON
kv_cache_config:
  use_kv_cache_manager_v2: true
```

The Python NIXL transceiver moves every V2 pool, including sliding-window K/V,
full-attention K/V and sparse indexer state. Both roles must use matching page
widths. The manager rejects other transceiver routes before allocation.
Pool-transfer unit tests cover ADP2, ADP4, TEP4-to-ADP4 and ADP2-to-ADP4
layouts. Whole-model disaggregated generation requires separate validation.

## Validation and limits

CPU CI covers configuration, weight sharding, image preprocessing, tokenizer
fidelity, request EOS handling, and deterministic MoE selection. GB300 unit tests
cover the operators and real cache managers. Whole-model GSM8K tests are in
`tests/integration/defs/accuracy/modeling_v2/step5/step5_preview_nvfp4__sm_103__unified/test_accuracy.py`;
the multi-GPU CI list selects the core layouts and chunked prefill with BF16 K/V.

For checkpoint-dependent unit tests, set `STEP5_PREVIEW_CHECKPOINT`, or stage the
checkpoint as `$LLM_MODELS_ROOT/Step-5-Preview-NVFP4`. Large cache-address and long
context stress tests use `pytest -m large` and are excluded from the regular
single-GPU list.

The TEP4 accuracy case reuses the loaded engine for MMMU after GSM8K. It evaluates
image prompts with greedy decoding and a 512-token output budget. MTP acceptance
length and full disaggregated generation require separate validation.
Pipeline and context parallelism, guided decoding and GPUs other than SM103
remain unsupported.
