<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ModelExpress (MX) Checkpoint Loading

The MX checkpoint-loading integration is intended to reduce repeated disk
reads when multiple TensorRT LLM workers load the same model. A worker that
loads from disk can publish its weights as an MX source, and later workers can
receive those weights directly through MX.

TensorRT LLM can use ModelExpress (MX) as a checkpoint-loading path for
PyTorch backend deployments. `checkpoint_format="MX"` selects this loading
path; it does not identify an MX-specific on-disk checkpoint format, and no
checkpoint conversion is required. TensorRT LLM attempts to fetch compatible
weights from another running TensorRT LLM instance through the MX server. If
no compatible source is available, or if MX transfer fails, loading falls back
to the provided Hugging Face checkpoint.

## Current Support Scope

The post-transform MX receive path currently supports these exact qualification
profiles:

| Profile | Root class | Config identity | Scope | Protocol | Transform-layout ABI | Constraints |
|---------|------------|-----------------|-------|----------|----------------------|-------------|
| `llama-for-causal-lm-target-v1` | `LlamaForCausalLM` | `LlamaForCausalLM` / `llama` | Target model | 1 | `trtllm-llama-target-layout-v1` | Single-node dense BF16, unquantized weights and KV cache, TRTLLM attention, default fused RoPE, untied embeddings, TP=1 or 2, PP/CP=1, no LoRA, sparse attention, attention DP, speculative mode, or separately loaded draft model |
| `qwen2-for-causal-lm-bf16-target-v1` | `Qwen2ForCausalLM` | `Qwen2ForCausalLM` / `qwen2` | Target model | 1 | `trtllm-qwen2-dense-target-layout-v1` | Single-node dense BF16, unquantized weights and KV cache, TRTLLM attention, default fused RoPE, untied embeddings, TP=1 or 2, PP/CP=1, no LoRA, sparse attention, attention DP, speculative mode, or separately loaded draft model |
| `qwen3-for-causal-lm-fp8-block-sm90-target-v1` | `Qwen3ForCausalLM` | `Qwen3ForCausalLM` / `qwen3` | Target model | 1 | `trtllm-qwen3-dense-fp8-block128-fp32scale-target-layout-v1` | Single-node dense BF16, FP8 block-scale (128x128) weights and unquantized KV cache, SM90 only, TRTLLM attention, default fused QK-norm/RoPE, untied embeddings, TP=1 or 2, PP/CP=1, no LoRA, sparse attention, attention DP, speculative mode, or separately loaded draft model |
| `qwen3-for-causal-lm-bf16-target-v1` | `Qwen3ForCausalLM` | `Qwen3ForCausalLM` / `qwen3` | Target model | 1 | `trtllm-qwen3-dense-target-layout-v1` | Single-node dense BF16, unquantized weights and KV cache, TRTLLM attention, default fused QK-norm/RoPE, untied embeddings, TP=1 or 2, PP/CP=1, no LoRA, sparse attention, attention DP, speculative mode, or separately loaded draft model |
| `qwen3-for-causal-lm-bf16-tied-target-v1` | `Qwen3ForCausalLM` | `Qwen3ForCausalLM` / `qwen3` | Target model | 1 | `trtllm-qwen3-dense-tied-target-layout-v1` | Single-node dense BF16, unquantized weights and KV cache, TRTLLM attention, default fused QK-norm/RoPE, tied embeddings, TP=1 or 2, PP/CP=1, no LoRA, sparse attention, attention DP, speculative mode, or separately loaded draft model |
| `mistral-for-causal-lm-bf16-target-v1` | `MistralForCausalLM` | `MistralForCausalLM` / `mistral` | Target model | 1 | `trtllm-mistral-dense-target-layout-v1` | Single-node dense BF16, unquantized weights and KV cache, TRTLLM attention, default fused RoPE, no sliding window, untied embeddings, TP=1 or 2, PP/CP=1, no LoRA, sparse attention, attention DP, speculative mode, or separately loaded draft model |
| `phi3-for-causal-lm-bf16-target-v1` | `Phi3ForCausalLM` | `Phi3ForCausalLM` / `phi3` | Target model | 1 | `trtllm-phi3-dense-target-layout-v1` | Single-node dense BF16, unquantized weights and KV cache, TRTLLM attention, default fused RoPE, untied embeddings, TP=1 or 2, PP/CP=1, no LoRA, sparse attention, attention DP, speculative mode, or separately loaded draft model |
| `qwen3_5-for-conditional-generation-bf16-complete-v1` | `Qwen3_5VLModel` | `Qwen3_5ForConditionalGeneration` / `qwen3_5` | Complete model | 1 | `trtllm-qwen3_5-dense-vl-complete-layout-v1` | Single-node dense BF16 vision-language model with its vision encoder, unquantized weights and KV cache, TRTLLM attention, fused QK-norm/M-RoPE, untied embeddings, TP=1 or 2, PP/CP=1, no LoRA, sparse attention, attention DP, speculative mode, or separately loaded draft model |
| `qwen3-moe-for-causal-lm-bf16-cutlass-target-v1` | `Qwen3MoeForCausalLM` | `Qwen3MoeForCausalLM` / `qwen3_moe` | Target model | 1 | `trtllm-qwen3-moe-cutlass-target-layout-v1` | Single-node MoE BF16, unquantized weights and KV cache, TRTLLM attention, CUTLASS MoE backend, default fused QK-norm/RoPE, untied embeddings, TP=1 or 2, MoE TP=1 or 2 and MoE EP=1 or 2 with MoE TP x MoE EP = TP, MoE cluster=1, PP/CP=1, no LoRA, sparse attention, attention DP, MoE load balancer, DWDP, speculative mode, or separately loaded draft model |
| `deepseek-v3-for-causal-lm-bf16-cutlass-target-v1` | `DeepseekV3ForCausalLM` | `DeepseekV3ForCausalLM` / `deepseek_v3` | Target model | 1 | `trtllm-deepseek-v3-mla-cutlass-target-layout-v1` | Single-node MoE BF16, unquantized weights and KV cache, TRTLLM attention, CUTLASS MoE backend, a dense first layer and MoE in every later layer, default fused RoPE, untied embeddings, TP=1 or 2, MoE TP=1 or 2 and MoE EP=1 or 2 with MoE TP x MoE EP = TP, MoE cluster=1, PP/CP=1, no LoRA, sparse attention, attention DP, MoE load balancer, DWDP, speculative mode, or separately loaded draft model |
| `qwen3_5-moe-for-conditional-generation-bf16-cutlass-complete-v1` | `Qwen3_5MoeVLModel` | `Qwen3_5MoeForConditionalGeneration` / `qwen3_5_moe` | Complete model | 1 | `trtllm-qwen3_5-moe-vl-cutlass-complete-layout-v1` | Single-node MoE BF16 vision-language model with its vision encoder, unquantized weights and KV cache, TRTLLM attention, CUTLASS MoE backend, fused QK-norm/M-RoPE, untied embeddings, TP=1, 2 or 4, MoE TP=1, 2 or 4 and MoE EP=1, 2 or 4 with MoE TP x MoE EP = TP, MoE cluster=1, PP/CP=1, no LoRA, sparse attention, attention DP, MoE load balancer, DWDP, speculative mode, or separately loaded draft model |
| `qwen4_exp-for-conditional-generation-bf16-cutlass-complete-v1` | `Qwen4ExpForConditionalGeneration` | `Qwen4ExpForConditionalGeneration` / `qwen4_exp` | Complete model | 1 | `trtllm-qwen4-exp-vl-cutlass-complete-layout-v1` | Single-node MoE BF16 vision-language model with its vision encoder, unquantized weights and KV cache, TRTLLM QSA sparse attention with a compressed indexer in every full-attention layer, CUTLASS MoE backend, fused QK-norm/M-RoPE, untied embeddings, TP=1, 2 or 4, MoE TP=1, 2 or 4 and MoE EP=1, 2 or 4 with MoE TP x MoE EP = TP, MoE cluster=1, PP/CP=1, no LoRA, attention DP, MoE load balancer, DWDP, speculative mode, or separately loaded draft model |
| `glm-moe-dsa-for-causal-lm-fp8-block-sm90-cutlass-target-v1` | `GlmMoeDsaForCausalLM` | `GlmMoeDsaForCausalLM` / `glm_moe_dsa` | Target model | 1 | `trtllm-glm5-dsa-fp8-block-sm90-target-layout-v1` | Single-node MoE BF16, FP8 block-scale (128x128) weights and unquantized KV cache, SM90 only, TRTLLM DSA sparse attention with an indexer in every layer and fp32 indexer `wk` and `weights_proj` projections, CUTLASS MoE backend, dense first three layers and MoE in every later layer, default fused RoPE, untied embeddings, TP=1 or 2, MoE TP=1 or 2 and MoE EP=1 or 2 with MoE TP x MoE EP = TP, MoE cluster=1, PP/CP=1, no LoRA, attention DP, MoE load balancer, DWDP, speculative mode, or separately loaded draft model |
| `deepseek-v4-for-causal-lm-mxfp4-sm90-cutlass-target-v1` | `DeepseekV4ForCausalLM` | `DeepseekV4ForCausalLM` / `deepseek_v4` | Target model | 1 | `trtllm-deepseek-v4-mxfp4-sm90-target-layout-v1` | Single-node MoE BF16, FP8 block-scale (128x128) weights with W4A16 MXFP4 routed experts and an FP8 (`fp8_ds_mla`) KV cache, SM90 only, TRTLLM DeepSeek-V4 sparse attention with its compressors and indexers, CUTLASS MoE backend, YaRN fused RoPE, untied embeddings, TP=1 or 2, MoE TP=1 or 2 and MoE EP=1 or 2 with MoE TP x MoE EP = TP, MoE cluster=1, PP/CP=1, no LoRA, attention DP, MoE load balancer, DWDP, speculative mode, or separately loaded draft model |

The registry matches the exact root class, the architecture/model type captured
from the resolved config before model construction, the transfer scope that
`ModelLoader` derives from the constructed root, and any runtime constraints
declared by the profile. Profiles whose post-transform layout depends on the GPU
architecture also constrain the SM version of the device that runs the load. An
unregistered subclass, config alias, or undeclared runtime variant does not
inherit support. It falls back to the standard Hugging Face checkpoint path
before any P2P transfer starts, and a donor that does not qualify does not
publish its weights.

The Scope column names the part of the model that one transfer carries. A
text-only root transfers the target model. A multimodal root transfers the
complete model when it owns its multimodal encoder, which is the aggregated
serving case. With `disable_mm_encoder`, or in multimodal encoder/prefill
disaggregation (`TLLM_MULTIMODAL_DISAGGREGATED=1`), the root holds only its
language model; that scope is not qualified, so those workers fall back.
Encoder-only workers (`mm_encoder_only`) build the vision-encoder root, which is
not registered, and fall back too.

The Qwen2 identity includes Qwen2 and Qwen2.5 dense checkpoints that resolve to
the exact `Qwen2ForCausalLM` / `qwen2` pair and satisfy the constraints above.
Other Qwen roots and variants, including checkpoints with tied embeddings, do
not match this profile.

The BF16 Qwen3 identity has two sibling profiles that differ only in
`tie_word_embeddings`. Untied checkpoints match
`qwen3-for-causal-lm-bf16-target-v1`; Qwen3-8B is the untied canary. Tied
checkpoints match `qwen3-for-causal-lm-bf16-tied-target-v1`; Qwen3-4B is the
tied canary, and Qwen3-0.6B, Qwen3-1.7B, and Qwen3-4B-Instruct-2507 are also
tied. A tied model makes `lm_head.weight` an alias of
`model.embed_tokens.weight` at construction on both sides, so MX registers and
transfers the shared table once, as `model.embed_tokens.weight`, and the
`lm_head.weight` tensor that some tied checkpoints also store is never loaded.
Because the two profiles transfer different tensor sets, the tied profile has
its own transform-layout ABI, and a tied source never pairs with an untied
receiver, even under the `ENFORCE` identity policy.
The constructed model must realize the tie that the checkpoint declares: when
the `tie_word_embeddings` flag and the constructed `lm_head` and `embed_tokens`
weights disagree, no profile matches.

The Mistral identity covers dense Hugging Face-format checkpoints that resolve
to the exact `MistralForCausalLM` / `mistral` pair and whose realized attention
runs without a sliding window on every layer; Mistral-7B-Instruct-v0.3 is the
qualified canary. Checkpoints that enable `sliding_window`, including
Ministral-style `layer_types` mixes, do not match this profile. YaRN scaling
and tied embeddings are separate constraints that also exclude a checkpoint.
The native `mistral` checkpoint format (`params.json` with
`consolidated.safetensors`) is a separate `checkpoint_format` that rewrites the
model type to `mistral_common`; it cannot be combined with the MX loading path.
The unregistered Llama-based `MistralForCausalLM` class in `modeling_llama.py`
shares components with the qualified root but is not qualified.

The Phi3 identity covers dense Hugging Face-format checkpoints that resolve to
the exact `Phi3ForCausalLM` / `phi3` pair; Phi-4 is the qualified canary.
Phi-4-reasoning-plus, Phi-3-mini-4k-instruct, and Phi-3-medium-4k-instruct
declare the same identity with BF16 weights, default RoPE, and untied
embeddings, so they match the profile under the same runtime constraints. The
Phi-3 4k configurations set `sliding_window`, but the Phi3 root does not apply
it: every Phi3 checkpoint runs full attention in TensorRT LLM, so this profile
does not constrain the sliding window. The 128k-context Phi-3 checkpoints and
Phi-3.5-mini-instruct use LongRoPE scaling, and Phi-4-mini-instruct also ties
its embeddings, so these checkpoints do not match the profile. Phi-3-small
(`Phi3SmallForCausalLM`), the Phi-3 and Phi-3.5 vision models
(`Phi3VForCausalLM`), Phi-3.5-MoE (`PhiMoEForCausalLM`), and
Phi-4-multimodal (`Phi4MMForCausalLM`, including its quantized variants) use
other roots. Phi4MM builds a Phi3 language model internally, but qualification
matches the outer root, so these checkpoints fall back as well.

Phi3 has one known limitation. `Phi3Attention.__init__` in
`tensorrt_llm/_torch/models/modeling_phi3.py` writes the runtime `max_seq_len`
into the shared pretrained configuration for LongRoPE, and `SourceIdentity`
hashes that configuration. A donor and a receiver with different `max_seq_len`
values therefore get different model fingerprints: the receiver logs a
`SourceIdentity mismatch` warning and falls back to non-shared weight loading,
even though no transferred weight of a default-RoPE checkpoint depends on the
value. Until the model code stops recording it, run both sides with the same
`max_seq_len`.

The Qwen3.5 dense vision-language identity covers Hugging Face-format
checkpoints that resolve to the exact `Qwen3_5ForConditionalGeneration` /
`qwen3_5` pair, served with the vision encoder in the same instance.
Qwen3.5-9B is the qualified canary and the only checkpoint that the
donor/receiver rows cover. Checkpoints with tied embeddings, such as
Qwen3.5-0.8B, 2B, and 4B, quantized checkpoints such as the FP8 and NVFP4
variants, the Qwen3.5 MoE vision-language root (which has its own profile
below), the text-only `Qwen3_5ForCausalLM` root, and the Qwen3-VL roots do not
match this profile.
The root sizes its M-RoPE buffers by `max_num_tokens` (and the PP size), and
`SourceIdentity` hashes every realized buffer shape, so a donor and a receiver
must use the same `max_num_tokens` to share weights. The vision configuration
is bound by the checkpoint artifact identity and the realized vision parameter
shapes rather than by the model fingerprint, which hashes the text
configuration.

The Qwen3.5 MoE vision-language identity covers Hugging Face-format checkpoints
that resolve to the exact `Qwen3_5MoeForConditionalGeneration` /
`qwen3_5_moe` pair, served with the vision encoder in the same instance, and
combines the dense Qwen3.5 vision-language constraints with the Qwen3 MoE
backend and partition pins: every decoder layer holds a replicated router,
CUTLASS routed experts, a fused shared expert, and a replicated shared-expert
gate. Qwen3.5-35B-A3B is the qualified canary; Qwen3.6-35B-A3B declares the same
identity and layout. FP8 and GPTQ variants fall back. Qwen3.5-122B-A10B shares
the identity and the per-layer tensor layout. It qualifies wherever TP=2 or TP=4
holds its roughly 234 GiB of BF16 weights. At TP=2 that takes GPUs with more
than about 120 GiB of memory each, such as B200 or B300. At TP=4 it takes about
59 GiB per GPU, which H200 holds. Qwen3.5-397B-A17B shares the identity too. At
TP=4 its roughly 807 GB of BF16 weights take about 188 GiB per GPU. It qualifies
on GPUs with more memory than that, such as B300 or GB300. The Qwen3.5-35B-A3B
rows exercise the TP=2 and TP=4 layouts, and no row loads the 122B or the 397B.

The Qwen4Exp identity covers Hugging Face-format checkpoints that resolve to the
exact `Qwen4ExpForConditionalGeneration` / `qwen4_exp` pair, served with the
vision encoder in the same instance. The config loader resolves both
Qwen3.8-Flash-Next (`qwen4_exp`) and Qwen4-35B-A3B
(`Qwen4MoeForConditionalGeneration` / `qwen4_moe`) to that pair, so one profile
covers both. Three of every four decoder layers are Gated DeltaNet layers. The
fourth runs full attention with a QSA indexer, which the model's defaults turn
on. Every layer holds a MoE block and two hyper-connection blocks, and one layer
holds the PLE side path with its n-gram table. The profile adds QSA sparse
attention to the constraints of the Qwen3.5 MoE vision-language profile. The
receiver rebuilds only the fused Gated DeltaNet in-projection. Qwen3.8-Flash-Next
is the qualified canary. Its PLE table alone takes about 102 GB, split by rows
over the TP ranks, so the full model needs TP=4 on H200. With
`TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD=1`, the table stays in pinned host memory. An
MX load then fails with an error and does not fall back. FP8 and NVFP4
checkpoints and MTP fall back. Where Modeling V2 serves a checkpoint, such as
Qwen4-35B-A3B BF16 on SM103, the default `modeling_v2=auto` builds another root,
which falls back too.
A deployment at TP greater than 4 falls back at the TP constraint. The text-only
`Qwen3_5MoeForCausalLM` root is a different identity and falls back. The profile
pins the CUTLASS MoE backend, which `moe_config.backend: AUTO` selects for BF16
weights. At TP=2 it admits MoE TP=2 or MoE EP=2, like the Qwen3 MoE profile. At
TP=4 it admits MoE TP=4 (the default), MoE TP=2 x MoE EP=2
(`moe_expert_parallel_size: 2`), or MoE EP=4 (`moe_expert_parallel_size: 4`).
Qwen3.5-35B-A3B holds about 66 GiB of BF16 weights after loading, so a TP=1
donor or receiver needs an 80 GB GPU. The stacked expert tensors of the checkpoint are
unfused into the CUTLASS layout while loading; the receiver never loads, and the
loader-only `weight_loading_mode` of the expert backend that this changes does
not affect forward.

The Qwen3 MoE identity covers Hugging Face-format checkpoints that resolve to
the exact `Qwen3MoeForCausalLM` / `qwen3_moe` pair; Qwen3-30B-A3B is the
qualified canary. Its Instruct-2507 and Thinking-2507 releases declare the same
identity with BF16 weights, default RoPE, and untied embeddings. The
Qwen3-235B-A22B checkpoints share the identity and the per-layer tensor layout,
so they qualify too wherever TP=2 holds their roughly 470 GB of BF16 weights,
which takes GPUs with more than about 240 GB of memory each, such as B300 or
GB300. The Qwen3-30B-A3B rows exercise that layout; no row loads Qwen3-235B-A22B
itself. Quantized checkpoints, such as the FP8 and NVFP4 variants, fail the
quantization constraints. Qwen3-VL-MoE checkpoints use another root:
`Qwen3VLMoeForConditionalGeneration` builds a `Qwen3MoeForCausalLM` internally,
but qualification matches the outer root, so these checkpoints fall back. The
profile pins the CUTLASS MoE backend, which `moe_config.backend: AUTO` selects
for these checkpoints; an explicitly requested other MoE backend falls back. At
TP=2 the profile admits MoE TP=2 (the default) and MoE EP=2
(`moe_expert_parallel_size: 2`), so MoE TP x MoE EP always equals TP. MoE
cluster parallelism, the MoE load balancer, and DWDP fall back.

The DeepSeek-V3 identity covers Hugging Face-format checkpoints that resolve to
the exact `DeepseekV3ForCausalLM` / `deepseek_v3` pair, the Multi-head Latent
Attention (MLA) path, and routed plus shared experts, with a dense first layer
and MoE in every later layer (`first_k_dense_replace: 1` and
`moe_layer_freq: 1` in the checkpoint config; any other layer layout falls
back); DeepSeek-V3-Lite BF16 is the qualified canary and the only checkpoint
that the donor/receiver rows cover. The Hugging Face `kv_b_proj` weight is re-laid out
at load into all K-nope rows followed by all V rows per tensor-parallel head
split, and the absorption weight `v_b_proj` is a view of those V rows. A
staged receiver rebinds that view before its weights arrive, in the
receiver-only `setup_post_transform_receiver_aliases()` hook, instead of
loading it; GMS read-only peers and ordinary loads never run that hook.
The full DeepSeek-V3, R1, and V3.1 checkpoints share the identity but use YaRN
RoPE scaling, FP8 weights, three dense layers, and TP=8, so the RoPE,
quantization, layer-layout, and TP constraints exclude them. Checkpoints with another model type or root do not
match even though they reuse this implementation: Kimi K2 declares
`DeepseekV3ForCausalLM` with `model_type` `kimi_k2`, DeepSeek-V3.2 declares
`DeepseekV32ForCausalLM`, and GLM-5 (`GlmMoeDsaForCausalLM`, which has its own
profile below) and Mistral Large 3 (`MistralLarge3ForCausalLM`) are subclasses
of the root, which the exact-class match excludes. The profile pins the CUTLASS
MoE backend like the Qwen3 MoE profile, which also keeps the router correction
bias in FP32 and the shared experts separate from the routed experts; the same
TP=2 MoE TP and MoE EP partitions apply. Multi-token prediction (MTP) and other
speculative decoding, context parallelism, attention DP, FP8, and the TRTLLM
MoE backend fall back. The checkpoint's MTP tensors are never read when no
speculative configuration builds the MTP layers.

The GLM-5 identity covers Hugging Face-format FP8 checkpoints that resolve to
the exact `GlmMoeDsaForCausalLM` / `glm_moe_dsa` pair. MX captures the pair
before construction, because the constructor rewrites the model type to
`deepseek_v32`. The root runs the DeepSeek-V3 MLA and MoE layers with DeepSeek
Sparse Attention (DSA): every layer owns a DSA indexer (an FP8 `wq_b`, fp32 `wk`
and `weights_proj` projections, and an fp32 `k_norm`), the first three layers
run dense MLPs, and every later layer is MoE (`first_k_dense_replace: 3` and
`moe_layer_freq: 1` in the checkpoint config). The quantization must resolve to
`FP8_BLOCK_SCALES` with a declared `weight_block_size: [128, 128]`, and the load
must run on SM90: there the FP8 Linears keep the checkpoint layout, and the
pinned CUTLASS MoE backend realizes the DeepGEMM Hopper FP8 block-scale routed
experts. `kv_b_proj` is dequantized to BF16 at load, so the receiver rebinds
`v_b_proj` as for DeepSeek-V3, and each receiver rebuilds its indexers' fused
`wk`/`weights_proj` projection in `cache_derived_state()` instead of receiving
it. Two realized dimensions pin the indexer layout: `dsa_indexer_sharing`
rejects checkpoints whose layers reuse another layer's top-k
(`index_topk_freq`, `index_skip_topk_offset`, or `index_topk_pattern`), and
`dsa_indexer_projection_dtype` rejects loads that set
`TRTLLM_DSA_INDEXER_BF16=1`, which builds BF16 indexer projections. GLM-5-FP8 is
the qualified canary. A full instance needs eight H200 GPUs, so the
donor/receiver rows load only its first four layers, and the profile's TP limit
of 2 keeps full-size deployments on the Hugging Face path until wider TP is
qualified.

The DeepSeek-V4 identity covers checkpoints that resolve to the exact
`DeepseekV4ForCausalLM` / `deepseek_v4` pair, in DeepSeek's own tensor layout.
DeepSeek-V4-Flash is the qualified canary. Every layer is MoE, and the root runs
DeepSeek-V4's own sparse attention. A compressed layer holds a compressor, and a
layer with compression ratio 4 also holds an indexer. The first
`num_hash_layers` layers route each token by a hash table, and every layer mixes
its residual streams through hyper-connections. The routed experts are MXFP4,
and every other quantized Linear is FP8 with 128x128 blocks. The load must run
on SM90. There the FP8 Linears keep the checkpoint layout, and the pinned
CUTLASS MoE backend runs the MXFP4 experts as W4A16 MXFP4. The profile pins
both formats: `FP8_BLOCK_SCALES` for the model, and `W4A16_MXFP4` for the
per-layer expert configs (`layerwise_quant_algorithm`). Experts that run as
another format, such as W4A8 MXFP4, fall back. The experts arrive packed, with
two FP4 values in each byte. The loader puts the w3 rows before the w1 rows and
interleaves the UE8M0 scales. On SM90 the model also forces the `fp8_ds_mla` KV
cache, so the profile admits an FP8 KV cache. It also pins the `deepseek_v4`
sparse-attention algorithm (`sparse_attention_algorithm`). The receiver's
`setup_aliases()` wires each decoder layer to the next layer's input norm and
hyper-connection, and no hook rebuilds a tensor. A receiver without weight
shards reads the expert format from the `expert_dtype` field of `config.json`,
where `fp4` means MXFP4.

MTP, DeepSeek-V4.1 (`DeepseekV41ForCausalLM`), Blackwell GPUs, and
DeepSeek-V4-Flash-Base, whose routed experts are FP8, fall back. A checkpoint
that has no attention sink (`attn_sink`) in some layer also falls back. Its
donor publishes no sink tensor for that layer, so the receiver's tensor list
does not match. At TP=2, each H200 GPU holds about 75 GiB of DeepSeek-V4-Flash.
DeepSeek-V4-Pro does not fit at TP=2, so the TP limit of the profile keeps it on
the Hugging Face path. The donor/receiver rows load only the first four layers
of DeepSeek-V4-Flash, which hold every layer type.

The Qwen3 FP8 block-scale identity covers `Qwen3ForCausalLM` / `qwen3`
checkpoints whose quantization resolves to `FP8_BLOCK_SCALES`, whose Hugging
Face quantization config declares `weight_block_size: [128, 128]`, and that run
with an unquantized KV cache; Qwen3-8B-FP8 (`quant_method: fp8`, dynamic
activations) is the qualified canary. Sources that resolve to the same algorithm
without declaring that block size, such as static-activation FP8 checkpoints or
ModelOpt and compressed-tensors block FP8 exports, do not match this profile,
and neither do per-tensor FP8 checkpoints (ModelOpt `FP8`), an FP8 KV cache, or
any GPU other than SM90. On SM100-family GPUs (by default) and SM120/121 GPUs,
`transform_weights()` resmooths the weights to power-of-two scales and repacks
the scales for DeepGEMM, and SM107 can use a CuTe DSL scale layout, so the SM90
tensors are not valid there. Such loads fall back to the Hugging Face path.
`SourceIdentity` does not record the SM version, so this profile constraint is
what keeps the SM90 layout on SM90.

TensorRT LLM applies two independent compatibility gates:

- The qualification profile records that a model/config/lifecycle combination
  has passed full-load versus staged-load equivalence testing.
- `SourceIdentity` format version 4 binds two concrete runs to the same
  checkpoint artifact, runtime layout choices, local shard layout, and
  transform-layout ABI. Quantization exclusion patterns compare as a set, so
  their order in the checkpoint's config does not matter.

The transfer protocol version identifies the staged receiver protocol. The
transform-layout ABI identifies the meaning of the transferred tensor names,
layouts, aliases, and receiver finalization. An identity of another format
version, a missing ABI, or a different ABI is rejected rather than treated as
compatible.

Loads that require a separately loaded draft model also fall back to the
standard checkpoint path. Target-plus-draft post-transform transfer remains
disabled until layout state is tracked and qualified independently for each
submodel.

The Llama, Qwen2, Qwen3, Mistral, Phi3, Qwen3 MoE, DeepSeek-V3, GLM-5, and
DeepSeek-V4 profiles are text-only. They do not enable reward-model, embedding,
or vision-language roots. Qwen3 MoE, DeepSeek-V3, GLM-5, DeepSeek-V4, and the
Qwen3.5 MoE and Qwen4Exp vision-language roots are the only qualified MoE roots. Each of these
requires separate qualification rows:

- FP16;
- quantized weight formats other than SM90 FP8 block scales on Qwen3, GLM-5,
  and DeepSeek-V4;
- a quantized KV cache;
- alternate attention backends;
- YaRN or LongRoPE scaling;
- tied embeddings;
- TP greater than 2, PP greater than 1, or CP greater than 1;
- LoRA;
- sparse attention other than the GLM-5 DSA layout;
- attention DP;
- multi-node transfer;
- speculative decoding.

The Qwen3.5 MoE vision-language root also qualifies TP=4. The Qwen4Exp profile also
qualifies TP=4 and QSA sparse attention. The DeepSeek-V4 profile also
qualifies W4A16 MXFP4 routed experts, the FP8 `fp8_ds_mla` KV cache, YaRN scaling,
and DeepSeek-V4 sparse attention. The Qwen3 FP8 block-scale, GLM-5, and
DeepSeek-V4 profiles pin SM90, because their realized weight and scale layouts
differ on other GPU architectures. Each profile also pins its qualified RoPE
realization: Llama, Qwen2, Mistral, Phi3, DeepSeek-V3, GLM-5, and DeepSeek-V4
require RoPE fused into the attention op. DeepSeek-V4 fuses YaRN RoPE, and the
others fuse default RoPE. Unfused RoPE requires separate qualification for
them. Qwen3 and Qwen3 MoE fuse RoPE into the QK-norm kernel, so they require
`rope_fusion=False` in the realized configuration.
The Mistral profile additionally pins the realized attention window: every
attention layer must run without a sliding window, so sliding-window
checkpoints such as Ministral fall back to the Hugging Face path until they are
qualified separately. The dense profiles do not constrain MoE-only backend and
mapping settings because dense roots do not consume them; the Qwen3 MoE,
Qwen3.5 MoE, and Qwen4Exp profiles pin them as the table above lists. The DeepSeek-V3, GLM-5,
and DeepSeek-V4 profiles pin the same MoE settings, and DeepSeek-V3 and GLM-5
also pin their MoE layer layouts.
`SourceIdentity` still requires donor and receiver configurations to match.

The Qwen3.5 dense vision-language profile carries the vision encoder together
with the language model and realizes interleaved M-RoPE (`rope_type=mrope`),
applied by the fused QK-norm/RoPE kernel (`rope_fusion=False`). A YaRN
`rope_parameters` entry also realizes `mrope`, so the RoPE constraint alone does
not exclude it; the transferred tensor layout is the same, and `SourceIdentity`
still requires donor and receiver configurations to match.

### Adding a Model Family

Support for another model family requires a focused qualification change:

1. Audit every post-load hook in the family and its nested modules. Move
   structural wiring to `setup_aliases()`, one-time tensor-layout changes to
   `transform_weights()`, and process-local derived state to
   `cache_derived_state()`. An alias that only the family's weight loader
   creates goes to `setup_post_transform_receiver_aliases()`, which MX runs
   on a qualified receiver before its weights arrive, because a staged
   receiver never runs the loader.
2. Verify that every one-time transform is guarded by `_weights_transformed`
   and that the staged receiver can skip `transform_weights()` without
   changing aliases, derived state, tensor layout, or outputs. Declare the guard
   before any weight load: staged receivers mark only modules that already carry
   it, and a later transform walk would run any module left unmarked on already
   transformed bytes. For quantized rows, audit each quantization method's
   `transform_weights()` per GPU architecture and constrain `sm_versions` to the
   architectures whose realized layout the row's ABI describes.
3. Add an exact qualification profile only after the reusable harness in
   `tests/unittest/utils/post_transform_qualification.py` proves tensor,
   alias, transform-guard, derived-state, and deterministic output
   equivalence. Include an unregistered-root negative control. Set the
   case's `prepare_producer` so the producer runs the family's real
   `load_weights()`; without it the harness cannot see state that only the
   load path or the weight mapper sets, which a staged receiver never
   computes.
4. Cover compatible transfer, source-identity mismatch, unsupported layout or
   protocol/ABI, no-disk staged reception, and unqualified-profile fallback.
   Keep target-plus-draft loading disabled unless that combination has its own
   mixed-layout tests.
5. Run a real ModelExpress donor/receiver test with the model configurations
   being claimed, including the supported quantization and TP/PP/EP layouts.
   Compare deterministic output token IDs with the standard Hugging Face load
   path, and require the per-rank weight manifests to match (see the
   qualification test below), before documenting the family as supported.
6. For a multimodal root, audit the encoder's hooks and load path as well, and
   register the scope that was qualified. `ModelLoader` derives the scope from
   parameter ownership: the complete model when the root owns parameters
   outside its language model, and the language model otherwise.
7. For a MoE root, pin the MoE backend in the profile, because routed-expert
   layouts differ per MoE implementation and each needs its own
   transform-layout ABI. The pinned backend and quantization must name exactly
   one implementation. Also pin every MoE partition dimension (`moe_tp_sizes`,
   `moe_ep_sizes`, and `moe_cluster_sizes`); the qualification harness rejects
   a profile that qualifies a model with routed experts but leaves any of them
   unconstrained. The size pins cannot exclude the MoE load balancer (EPLB) or
   DWDP: EPLB changes which experts a rank stores without changing the MoE TP
   or EP size, and DWDP forces the MoE TP and EP sizes to 1, which a TP=1 or
   TP=2 profile admits, while each rank stores its own expert range.
   `ModelLoader` reports both as features instead. Keep them unsupported
   unless they are qualified separately, and add one donor/receiver row per
   admitted MoE partition.

### Qualification Test

The reusable GPU harness is
`tests/integration/defs/model_express/test_model_express.py`. It launches an HF
baseline, a live MX donor, and an MX receiver on disjoint GPU sets. The receiver
uses a metadata-only view of the donor's canonical snapshot and contains no
weight shards. A positive result therefore requires direct transfer; disk
fallback cannot accidentally satisfy the test.

Each role generates eight fixed prompts for exactly 32 greedy tokens
(`end_id=-1`, so no sequence stops early), and the test requires exact
token-ID equality of the donor and the receiver against the HF baseline.
A row can add one longer token-ID prompt (`long_prompt_tokens`) for layers
that act only on longer sequences. The engine limits of every role then fit it.
Exact-token comparison roles opt in with `--exact-token-comparison`, requesting
`FORCE_ATTENTION_KERNEL_DETERMINISTIC=1` and the compatible
`FORCE_MULTI_BLOCK_MODE=OFF` in every rank, even when multi-block mode is forced
in the parent environment. Model dtype and the full prompt workload stay
unchanged. Accuracy-evaluation workers and their unscored donors retain their
inherited attention configuration.
Each exact-token comparison role submits one prompt per `LLM.generate` call.
It completes that generation before it submits the next prompt.
This fixes the request count at one for the comparison.
All donor/receiver qualification rows use this mode, including TP2 and MoE-EP rows.
These rows do not compare concurrent requests across the three roles.
They cannot detect an output error that occurs only when requests execute together.
Other worker modes retain batched generation.
Vision-language rows use an image probe instead of token-ID prompts: each of
`seashore.png` and `inpaint.png` from `LLM_MODELS_ROOT/multimodals/test_data`
is asked the same four questions, so every role also runs the vision encoder
and M-RoPE positions, with the same 32-token greedy equality and the same
engine limits for all roles.

**Weight manifests.** Every rank also writes a SHA-256 manifest of all
registered parameters and buffers
(`tensorrt_llm/_torch/weight_sharing/weight_manifest.py`) when
`MX_WEIGHT_MANIFEST_DIR` is set; the harness sets it for all three roles and
production loads never write one. Two manifest families are compared byte for
byte:

- `manifest.final.<role>.rank<N>.json` is written at the end of
  `ModelLoader.load`, after every post-load hook and MoE load-balancer
  finalization. Baseline, donor, and receiver must be pairwise identical:
  same tensor names, dtypes, shapes, strides, storage offsets, digests,
  skipped-tensor sets, and storage-alias partitions.
- `manifest.transfer.<role>.rank<N>.json` is written inside the MX checkpoint
  loader at the donor's publish point and at the receiver's P2P success point
  (MX roles only). Donor and receiver parameters must be identical at this
  boundary; derived buffers are enforced at the final tier because the
  receiver's `cache_derived_state()` runs after the transfer.

Each manifest entry also records a checksum per 1 MiB chunk of the tensor,
computed on the tensor's device before and after the digest is taken. The
checksums never decide pass or fail; they explain a digest difference. The
report names the differing byte ranges at 1 MiB resolution. When a change to one
byte would explain a chunk, it also gives that byte and amount, as consistent
with the difference rather than certain, because several changed bytes can add
up to the same checksum change. When every chunk of a GPU tensor agrees, it says
the device bytes most likely match and the hashed host copies differ. A
final-tier failure reports every differing pair of roles and names the
role that differs from the two others. Receiver parameters are the donor's
transferred bytes, so a baseline that differs from both on a parameter can also
mean a bad donor load.

A row may list `final_manifest_exempt_patterns` on its `MxE2ECase` to exempt
named tensors from the final-tier digest comparison. That is never a numeric
tolerance and never applies to the transfer tier, and every pattern needs a
code comment explaining why; the current rows exempt nothing.
Manifests carry a `manifest_format_version`. Versions 1 and 2 share the digest
and metadata definitions and compare with each other; other differing versions
never compare.

Run the TP=1 smoke test against an isolated ModelExpress 0.5.1 service with
NIXL enabled:

```bash
TRTLLM_MX_E2E_REQUIRED=1 \
MODEL_EXPRESS_URL=http://127.0.0.1:8001 \
LLM_MODELS_ROOT=/path/to/llm-models \
pytest -v tests/integration/defs/model_express/test_model_express.py \
  -k llama-bf16-tp1 --output-dir /path/to/artifacts
```

With `--output-dir` (always set in CI), the worker payloads, worker logs,
transfer logs, weight manifests, and `timing.json` are copied to
`model_express/<case-id>/` under that directory, so they are part of the stage
results archive even when the test fails. A case archived again into the same
directory (a CI rerun, or a repeated run with the same `--output-dir`) goes to
`model_express/<case-id>.attempt-<n>/`, and `<case-id>/` keeps the first
attempt. The test also prints one
`MX E2E timing` line per role and rank with the load, generation, and manifest
durations.

Run the TP=2 rank-mapping qualification on four GPUs by selecting
`llama-bf16-tp2`. `TRTLLM_MX_LLAMA_MODEL` can override the default TinyLlama
checkpoint path. The Qwen2, Qwen3, Mistral, Phi3, and Qwen3.5 profile rows use
`qwen2-bf16-tp1` / `qwen2-bf16-tp2`, `qwen3-bf16-tp1` / `qwen3-bf16-tp2`,
`mistral-bf16-tp1` / `mistral-bf16-tp2`, `phi3-bf16-tp1` / `phi3-bf16-tp2`, and
`qwen3_5-bf16-tp1` / `qwen3_5-bf16-tp2`, with optional model path overrides in
`TRTLLM_MX_QWEN2_MODEL`, `TRTLLM_MX_QWEN3_MODEL`, `TRTLLM_MX_MISTRAL_MODEL`,
`TRTLLM_MX_PHI3_MODEL`, and `TRTLLM_MX_QWEN3_5_MODEL`. The Qwen3 MoE rows use
`qwen3-moe-bf16-tp1`, `qwen3-moe-bf16-tp2` (MoE TP=2), and
`qwen3-moe-bf16-tp2-ep2` (MoE EP=2), with `TRTLLM_MX_QWEN3_MOE_MODEL` overriding
the default `Qwen3/Qwen3-30B-A3B` checkpoint. The DeepSeek-V3 rows use
`deepseek-v3-bf16-tp1`, `deepseek-v3-bf16-tp2` (MoE TP=2), and
`deepseek-v3-bf16-tp2-ep2` (MoE EP=2), with `TRTLLM_MX_DEEPSEEK_V3_MODEL`
overriding the default `DeepSeek-V3-Lite/bf16` checkpoint. The TP=1 row needs a
GPU with at least 80 GB of memory, as the Qwen3 MoE TP=1 row does. The Qwen3.5
MoE rows are `qwen3_5-moe-bf16-tp1`, `qwen3_5-moe-bf16-tp2` (MoE TP=2),
`qwen3_5-moe-bf16-tp2-ep2` (MoE EP=2), `qwen3_5-moe-bf16-tp4` (MoE TP=4),
`qwen3_5-moe-bf16-tp4-ep2` (MoE TP=2 x MoE EP=2), and `qwen3_5-moe-bf16-tp4-ep4`
(MoE EP=4). `TRTLLM_MX_QWEN3_5_MOE_MODEL` overrides their default
`Qwen3.5-35B-A3B` checkpoint. They probe with images. Their TP=1 row holds about
66 GiB of weights after loading and about 71 GiB at the memory-profiling peak.
Thus it also needs an 80 GB GPU. The model has two KV heads, fewer than the four
ranks of TP=4, so in the TP=4 rows two ranks hold each KV head. The GLM-5 rows use
`glm5-fp8-block-tp1`, `glm5-fp8-block-tp2` (MoE TP=2), and
`glm5-fp8-block-tp2-ep2` (MoE EP=2), with `TRTLLM_MX_GLM5_MODEL` overriding the
default `GLM-5-FP8` checkpoint. Every role of these rows loads only the first
four decoder layers (`model_kwargs={"num_hidden_layers": 4}`), and the donor
snapshot links only the checkpoint shards that hold the embedding, those
layers, the final norm, and the LM head, with a SafeTensors index restricted to
them, so the test never reads the rest of the checkpoint. Like the Qwen3 FP8
block-scale rows, they run only on SM90 GPUs and skip elsewhere. The DeepSeek-V4
rows are `deepseek-v4-mxfp4-tp1`, `deepseek-v4-mxfp4-tp2` (MoE TP=2), and
`deepseek-v4-mxfp4-tp2-ep2` (MoE EP=2). `TRTLLM_MX_DEEPSEEK_V4_MODEL` overrides
their default `DeepSeek-V4-Flash` checkpoint. They also load only the first four
decoder layers, which hold every DeepSeek-V4 layer type, and they run only on
SM90 GPUs. Their snapshot leaves out the checkpoint's MTP layers (`mtp.`), which
a target-only load does not build. They also send one 129-token prompt, so that
the layer with compression ratio 128 writes and reads a compressed KV entry.
The Qwen4Exp rows load only the first four decoder layers: three Gated DeltaNet
layers and one QSA full-attention layer, with the PLE table on layer 1. Their
`model_kwargs` set `num_hidden_layers` and the matching `layer_types` under
`text_config`. The rows `qwen4-35b-bf16-tp1`, `qwen4-35b-bf16-tp2` (MoE TP=2),
and `qwen4-35b-bf16-tp2-ep2` (MoE EP=2) load Qwen4-35B-A3B.
`TRTLLM_MX_QWEN4_35B_MODEL` overrides their default `Qwen4-35B-A3B` checkpoint.
The rows `qwen3_8-flash-next-bf16-tp4` (MoE TP=4),
`qwen3_8-flash-next-bf16-tp4-ep2` (MoE TP=2 x MoE EP=2), and
`qwen3_8-flash-next-bf16-tp4-ep4` (MoE EP=4) load Qwen3.8-Flash-Next.
`TRTLLM_MX_QWEN3_8_FLASH_NEXT_MODEL` overrides their default
`Qwen3.8-Flash-Next` checkpoint. All six rows probe with images. The image
prompts stay below the 2048-token threshold of QSA, so the full-attention layer
runs dense. The manifests still compare the indexer tensors byte for byte. All
roles of
the MoE rows set `moe_config.disable_finalize_fusion=True`: the CUTLASS
FC2+finalize fusion is not deterministic for top-k greater than 2, and the test
requires exact token equality. MoE rows also require every rank's routed-expert
tensor shapes in the final manifests to match the row's MoE EP x MoE TP
partition, so the comparisons cannot pass on a partition that all roles share
but the row did not request. The Qwen3 FP8 block-scale profile rows use
`qwen3-fp8-block-tp1` / `qwen3-fp8-block-tp2` with Qwen3-8B-FP8, overridable
through `TRTLLM_MX_QWEN3_FP8_MODEL`; they run only on SM90 GPUs, which the H100
CI stages provide, and skip elsewhere. `TRTLLM_MX_E2E_REQUIRED=1` converts
missing service, model, or NIXL prerequisites from skips into failures and must
be set by a CI qualification stage. That stage must also allocate the GPUs
declared by the selected test row. `TRTLLM_MX_E2E_TIMEOUT_S` controls the
1200-second timeout used for the baseline worker, receiver worker, and
donor-readiness wait; increase it for slow model storage or startup. The tied
Qwen3 profile rows `qwen3-tied-bf16-tp1` / `qwen3-tied-bf16-tp2` load the tied
Qwen3-4B checkpoint, with an optional model path override in
`TRTLLM_MX_QWEN3_TIED_MODEL`.

The H100 and H200 stages run isolated Redis and ModelExpress 0.5.1 servers as
pod sidecars; the Blackwell stage runs them as Slurm job steps (below). Coverage is
tiered so that pull requests pay for one lightweight end-to-end canary while
every qualified family still runs on each main commit:

| Stage | When it runs | Rows |
| --- | --- | --- |
| `DGX_H100-2_GPUs-PyTorch-ModelExpress-1` | Pre-merge and post-merge | `llama-bf16-tp1` and `test_mx_source_identity_gate.py` |
| `DGX_H100-2_GPUs-PyTorch-ModelExpress-Post-Merge-1` | Post-merge only | The other TP=1 rows and the accuracy canaries below |
| `DGX_H100-4_GPUs-PyTorch-ModelExpress-OnDemand-1` | On demand only | Every TP=2 row |
| `DGX_H200-8_GPUs-PyTorch-ModelExpress-OnDemand-1` | On demand only | Every TP=4 row |
| `DGX_B200-2_GPUs-PyTorch-ModelExpress-OnDemand-1` | On demand only | `llama-bf16-tp1` and `qwen3-bf16-tp1` on Blackwell |

Every ModelExpress stage is multi-GPU, so running any of them on a pull
request requires the `ci: full pre-merge approved` label; the pre-merge
stage is also selected automatically when a multi-GPU file changes. Trigger
them directly with:

```text
/bot run --stage-list "DGX_H100-2_GPUs-PyTorch-ModelExpress-1"
/bot run --stage-list "DGX_H100-2_GPUs-PyTorch-ModelExpress-Post-Merge-1"
```

TP=2 is the minimum evidence for adding or changing a parallel profile. Its
four-GPU stage is intentionally on demand and does not join ordinary
multi-GPU runs:

```text
/bot run --stage-list "DGX_H100-4_GPUs-PyTorch-ModelExpress-OnDemand-1"
```

A TP=4 row needs eight GPUs, a TP=4 donor and a TP=4 receiver, so the TP=4
rows run in their own on-demand stage on 8xH200:

```text
/bot run --stage-list "DGX_H200-8_GPUs-PyTorch-ModelExpress-OnDemand-1"
```

The Blackwell stage runs under Slurm, where there are no Kubernetes sidecars:
the job starts Redis and the ModelExpress server as extra steps from the same
images, on ports chosen per job (see
`jenkins/scripts/slurm_model_express_services.sh`), and keeps their logs in the
`model_express_services/` folder of the stage results. Trigger it with:

```text
/bot run --stage-list "DGX_B200-2_GPUs-PyTorch-ModelExpress-OnDemand-1"
```

All stages set `TRTLLM_MX_E2E_REQUIRED=1`, so missing service, model,
client, or NIXL prerequisites fail instead of skipping. Do not grow pre-merge
coverage with each new family. Put its TP=1 row in the `post_merge` block of
`tests/integration/test_lists/test-db/l0_model_express.yml`. Put its TP=2 rows
in the four-GPU on-demand stage. Put any TP=4 rows in the eight-GPU on-demand
stage. Keep a single representative row in the pre-merge block.

### Accuracy Canaries (Post-Merge)

`tests/integration/defs/model_express/test_model_express_accuracy.py` runs
reference-backed accuracy canaries on an MX receiver. The donor publishes exactly as in the smoke test and never evaluates; the receiver starts
from the metadata-only snapshot and, right after load, confirms that every rank
wrote its transfer manifest at the MX P2P success boundary. If any rank did
not, the receiver exits with status 3 before spending any evaluation time.
Otherwise it evaluates the task with `tensorrt_llm.evaluate` inside its own
subprocess and writes the score to JSON. The pytest process never constructs an `LLM`: it loads the
accuracy reference YAMLs, asserts the same hypothesis-testing threshold as
`tests/integration/defs/accuracy/`, and additionally requires the transfer
evidence and the donor/receiver weight manifests to match. There is no paired
HF baseline evaluation because the reference value is that baseline.

Current rows (TP=1, BF16; `references/*.yaml` holds the expected values):

| Test ID | Model | Task | Model path override |
| --- | --- | --- | --- |
| `qwen3-8b-gsm8k-tp1` | `Qwen3/Qwen3-8B` | GSM8K | `TRTLLM_MX_QWEN3_MODEL` |

A canary needs a bare BF16 reference for its task that was measured on the
PyTorch backend. The Qwen3 GSM8K entry is the one gated by
`tests/integration/defs/accuracy/test_disaggregated_serving.py::TestQwen3_8B`,
so re-run that test to re-measure it if the value drifts. No in-envelope Llama,
Qwen2, Mistral, Phi3, Qwen3.5, or tied Qwen3 checkpoint has such a reference
today, so those profiles are covered by their smoke rows until one is added. The
bare Qwen3-30B-A3B GSM8K and MMLU entries are shared with its quantized variants
and have no recorded PyTorch-backend measurement, so Qwen3 MoE is covered by its
smoke rows too, as are DeepSeek-V3 and the four-layer GLM-5 rows, and the Qwen3
FP8 block-scale profile has no accuracy canary either. A Qwen3.5 canary must
also size its donor exactly like its receiver, because `SourceIdentity` binds
`max_num_tokens` for that root.

The rows are registered as `stage: post_merge` entries in
`tests/integration/test_lists/test-db/l0_model_express.yml`, so they run in
`DGX_H100-2_GPUs-PyTorch-ModelExpress-Post-Merge-1` on every main commit and
are never selected automatically in pre-merge pipelines. Trigger the stage on a
pull request, which requires the `ci: full pre-merge approved` label, with:

```text
/bot run --stage-list "DGX_H100-2_GPUs-PyTorch-ModelExpress-Post-Merge-1"
```

GSM8K needs the `lm_eval` package from `requirements-dev.txt`; the test checks
for it and, under `TRTLLM_MX_E2E_REQUIRED=1`, fails instead of skipping when it
is absent. The receiver gets its own `TRTLLM_MX_ACCURACY_TIMEOUT_S` budget
(default 3600 seconds) for load, transfer, and the whole evaluation, while
`TRTLLM_MX_E2E_TIMEOUT_S` still bounds the donor-readiness wait. The reference
guard `test_mx_accuracy_cases_have_references` needs no GPU and also runs in the
pre-merge CPU stage, so a pruned reference fails on the pull request that prunes
it. Each run records the donor and receiver load times, the evaluation
time, the score, and the threshold as junit properties and as
`model_express_accuracy/<test-id>.json` under `--output-dir`; load times are
observed only, not gated. To run one canary locally:

```bash
TRTLLM_MX_E2E_REQUIRED=1 \
MODEL_EXPRESS_URL=http://127.0.0.1:8001 \
LLM_MODELS_ROOT=/path/to/llm-models \
pytest -v tests/integration/defs/model_express/test_model_express_accuracy.py \
  -k qwen3-8b-gsm8k-tp1 --output-dir /path/to/artifacts
```

Adding a canary is one `MxAccuracyCase` row (the model must be inside the
family's qualified runtime envelope and have a bare BF16 reference entry for
the task, measured on the PyTorch backend with the task's default evaluator
settings), one line in the `post_merge` block of `l0_model_express.yml`, and a
row in the table above.

### Transform-Layout ABI Rules

An existing transform-layout ABI ID is immutable. Introduce a new ID when a
change affects any transferred tensor name, shape, dtype, packing, sharding,
alias relationship, one-shot transform result, or receiver-side
`setup_aliases()`/`cache_derived_state()` interpretation. Keep the existing ID
for implementation-only changes that preserve all of those observable
semantics.

Admitting a new partition, such as a new TP size, keeps the ID when no
partition that the profile already admits changes its layout. Builds that
predate the change do not admit the new partition, so they never publish or
receive it. `SourceIdentity` records the parallel sizes, the rank indices, and
the shape and dtype of each local tensor. Thus, except under the `ENFORCE`
identity policy, a receiver does not take weights from a donor of another
partition. Describe the layout of the new partition at the definition of the ID.

When adding an ABI ID:

1. Give the qualified profile the new ID and propagate it through
   `SourceIdentity` and MX source metadata.
2. Add matching, missing, and mismatched producer/receiver compatibility
   tests. ABI mismatches remain incompatible even under the `ENFORCE` identity
   policy.
3. Re-run the qualification harness and the real donor/receiver GPU test for
   every profile that adopts the ID.
4. Never reinterpret an already published ID. Supporting two ABIs requires an
   explicit compatibility decision and tests for each producer/receiver pair.
5. When a quantization method realizes a different tensor layout per GPU
   architecture, give each realized layout its own ID and pin the profile's
   `sm_versions` to the architectures it was qualified on. `SourceIdentity`
   does not record the SM version, so the pin is what keeps a receiver from
   accepting bytes laid out for another architecture.

Routed-expert layouts differ per MoE implementation: the CUTLASS implementation
for unquantized weights keeps the loaded layout, while the TRTLLM-Gen BF16
method shuffles and block-converts the expert weights at load. A MoE profile
therefore pins the MoE backend together with the quantization, which must name
exactly one implementation, and each implementation gets its own ABI ID. A
backend that gains a second implementation for the pinned quantization needs a
realized-implementation constraint before its profile stays exact.
The Qwen3 MoE, Qwen3.5 MoE, Qwen4Exp, and DeepSeek-V3 profiles all realize the
CUTLASS implementation for unquantized weights, yet keep separate ABI IDs because each
root's tensor set, aliases, and finalization differ. The GLM-5 profile pins the
same CUTLASS literal with FP8 block-scale weights, which realizes the DeepGEMM
Hopper implementation on SM90 only, so the profile also pins the SM version.
The DeepSeek-V4 profile pins the CUTLASS literal with MXFP4 routed experts. On
SM90 that realizes the W4A16 MXFP4 implementation, which exists on SM90 only,
so this profile pins SM90 too.

## Installation

TensorRT LLM release containers that include this feature already install a
compatible MX Python client; no additional client installation is needed for
P2P transfer. For earlier TensorRT LLM releases, use a release or container
built with this feature; upgrading the MX package alone does not add the
missing TensorRT LLM integration. MX remains opt-in at runtime: TensorRT LLM
uses the client only when the MX checkpoint-loading path and a server URL are
configured. Installing the client does not expand the model support scope
described above.

For pip installations outside the official release container, install the MX
Python client through the optional `mx` extra:

```bash
pip install "tensorrt-llm[mx]"
```

The extra accepts ModelExpress client versions `>=0.5.1,<0.6.0`. Version
`0.5.1` is the minimum client release that provides the TensorRT LLM adapter,
while the upper bound prevents resolving unqualified `0.6.0` or newer client
APIs. Deploy a compatible MX server version.
The extra can be added to an existing TensorRT LLM installation. If the MX
loading path is configured but the client cannot be imported, TensorRT LLM
logs a warning and uses the Hugging Face fallback described above. Source
discovery and transfer failures use the same fallback.

## Deploy the MX Service

Deploy the MX server and its Redis metadata backend independently of
TensorRT LLM. One MX service can be shared by multiple TensorRT LLM launches,
provided every instance can reach the MX endpoint. TensorRT LLM does not start,
stop, or otherwise manage either service.

The following commands illustrate a standalone Docker deployment. Production
deployments should manage service lifecycle, persistence, networking, and
security according to their environment.

```bash
docker network create modelexpress
docker run -d --name modelexpress-redis \
  --network modelexpress \
  redis:8-alpine
docker run -d --name modelexpress-server \
  --network modelexpress \
  -p 8001:8001 \
  -e MODEL_EXPRESS_SERVER_PORT=8001 \
  -e MODEL_EXPRESS_LOG_LEVEL=info \
  -e MX_METADATA_BACKEND=redis \
  -e REDIS_URL=redis://modelexpress-redis:6379 \
  nvcr.io/nvidia/ai-dynamo/modelexpress-server:0.5.1
```

## Configure TensorRT LLM

Select the MX checkpoint-loading path and provide the MX server URL in a
`trtllm-serve` config. The model argument remains a standard Hugging Face model
ID or checkpoint path:

```yaml
checkpoint_format: MX
mx_config:
  server_url: http://mx-server.example.com:8001
```

```bash
trtllm-serve /path/to/model --config config.yaml
```

The `MODEL_EXPRESS_URL` environment variable can also provide the server URL
when `mx_config.server_url` is not set.

Multiple TensorRT LLM launches can use the same configuration. A worker that
does not find a compatible source loads from Hugging Face storage and publishes
its weights through MX. Later compatible workers can receive those weights by
P2P transfer.

If neither `mx_config.server_url` nor `MODEL_EXPRESS_URL` is set, MX transfer is
not attempted and checkpoint loading falls back to the standard Hugging Face
path.

## Configuration

| Field | Default | Description |
|-------|---------|-------------|
| `mx_config.server_url` | `null` | URL of the separately managed MX server. |
| `mx_config.server_query_timeout_s` | `null` | Deprecated and ignored. MX checks once for a compatible source, then falls back to native checkpoint loading. |

## Notes and Limitations

- Post-transform MX reception is currently limited to the exact Llama,
  Qwen2/Qwen2.5 dense, Qwen3 dense (BF16 or SM90 FP8 block-scale), Mistral
  dense, Phi3 dense, Qwen3.5 dense vision-language, Qwen3 MoE, DeepSeek-V3 MoE,
  Qwen3.5 MoE, Qwen4Exp MoE vision-language, GLM-5 MoE (SM90 FP8 block-scale),
  and DeepSeek-V4 MoE (SM90) profiles above. Other roots
  and variants that do not match the documented identity and runtime envelope
  safely fall back to Hugging Face loading until explicitly qualified.
- Mistral checkpoints served through the native `mistral` checkpoint format
  (`mistral_common` model type), sliding-window or Ministral `layer_types`
  variants, YaRN variants, Mistral3 vision-language roots, and Mistral Large 3
  are not qualified and use the Hugging Face fallback.
- Phi LongRoPE variants (128k-context Phi-3, Phi-3.5-mini, and Phi-4-mini),
  tied-embedding variants, and the Phi-3-small, vision, MoE, and Phi4MM
  multimodal roots are not qualified and use the Hugging Face fallback.
- Qwen3.5 dense and MoE vision-language checkpoints fall back when they run
  with speculative decoding (MTP or DFlash), without a local vision encoder (`disable_mm_encoder`
  or multimodal encoder/prefill disaggregation), as encoder-only workers, with
  tied embeddings, or with quantized weights.
- DeepSeek-V3 checkpoints fall back when they run with MTP or other
  speculative decoding, context parallelism, attention DP, FP8 or other
  quantized weights, a quantized KV cache, YaRN scaling (the full DeepSeek-V3,
  R1, and V3.1 checkpoints), a layer layout other than a dense first layer
  followed by MoE layers, TP greater than 2, or an explicitly requested MoE
  backend other than CUTLASS. Kimi K2, DeepSeek-V3.2, and Mistral Large 3 use
  the Hugging Face fallback; GLM-5 has its own profile.
- GLM-5 checkpoints fall back when they load on a GPU other than SM90
  (including Blackwell), with BF16 or NVFP4 weights, with TP greater than 2 (a
  full GLM-5-FP8 instance needs TP=8 on H200), with layers that reuse another
  layer's DSA top-k, with `TRTLLM_DSA_INDEXER_BF16=1`, with MTP or other
  speculative decoding, context parallelism, attention DP, a quantized KV
  cache, or an explicitly requested MoE backend other than CUTLASS. On
  SM100-family GPUs (B200, B300, GB200, GB300), `AUTO` also selects the TRTLLM
  MoE backend for these checkpoints. GLM-5.2 and GLM-5.3 checkpoints declare the
  same root but share each indexer across layers (`index_topk_freq: 4`), so they
  always fall back.
- DeepSeek-V4 checkpoints fall back when they load on a GPU other than SM90,
  including Blackwell. They also fall back with MTP or other speculative
  decoding, attention DP, context parallelism, TP greater than 2, or a MoE
  backend other than CUTLASS. On SM100-family GPUs, `AUTO` selects the TRTLLM
  MoE backend for these checkpoints. DeepSeek-V4.1 (`DeepseekV41ForCausalLM`)
  has its own root and always falls back.
- The MX server and Redis lifecycle is external to TensorRT LLM. Every
  TensorRT LLM instance must be able to reach the configured MX server URL.
- The MX server coordinates source discovery but does not store model weights.
  A source TensorRT LLM process must remain running and network-reachable until
  receiver transfers finish.
- The first worker may still load weights from disk if no compatible MX source
  is already registered.
- This page describes the MX checkpoint-loading path only. GPU Memory Service
  (GMS) integration is configured separately.
