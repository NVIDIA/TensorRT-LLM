<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention — Standard Ops & Consolidation Candidates

Uses the [Attention Dashboard](README.md) to separate `attention/` optimizations into existing `catalog/` / engine ops, proposed **Standalone `OpWrapper`** candidates, and architecture/fusion-coupled paths kept outside `catalog/`.

## 1. Existing `catalog/attention/` & Shared Engine Ops

| Op / Backend | Location | Behavior & Contract | Primary Adopters |
|---|---|---|---|
| `fused_qk_norm_rope` | `catalog/attention/fused_qk_norm_rope.py` | Per-head QK RMSNorm + RoPE in place on packed QKV buffer | `gpt_oss`, `minimax_m3` |
| `load_paged_kv_cache_for_mla` | `catalog/attention/load_paged_kv_cache_for_mla.py` | Gather context rows from paged MLA latent cache | `deepseek_v3` |
| `mla_rope_append_paged_kv_assign_q` | `catalog/attention/mla_rope_append_paged_kv_assign_q.py` | Context RoPE + append MLA latents into paged KV pool | `deepseek_v3`, `kimi_k31`, `glm_moe_dsa` |
| `mla_rope_generation` | `catalog/attention/mla_rope_generation.py` | Decode MLA RoPE + latent append + FMHA scheduler fill | `deepseek_v3`, `kimi_k31`, `glm_moe_dsa` |
| `thop_attention` | `catalog/attention/thop_attention.py` | Explicit-state paged KV append + masked FMHA | `deepseek_v3`, `gpt_oss`, `kimi_k31`, `glm_moe_dsa` |
| `TRTLLM-Gen` / `FlashMLA` / `fla.ops.kda` | `_torch/attention/` & `fla` | Shared dense/sparse MLA & KDA backends | `kimi_k31`, `kimi_k3_vl`, `glm5_next`, `glm_moe_dsa`, `mistral_large4`, `minimax_m3` |

## 2. Proposed `catalog/` Standalone Ops (`OpWrapper` Candidates)

| Proposed `catalog/` Op | Target Spectrum (`Attn Family`, `M`, `Arch`) | Dashboard Evidence | Currently Duplicated Implementations |
|---|---|---|---|
| `catalog/attention/mla_rope_append_cute_dsl` | `MLA` prefill/decode RoPE + paged KV append (`M = 1..>512`) | **12+ Targets** (**3+ Models**) | `glm_moe_dsa`, `kimi_k31`, `mistral_large4` (`ds_mla_rope_append`), `minimax_m3` (`m3_qkv_insert`) |
| `catalog/attention/primts_splitk_mla_decode` | `MLA` / Dense Decode `M <= 32..64` long-context Split-KV | **8/44** Decode Targets (**3** Models) | `kimi_k31` (`mla_decode_2cta`), `minimax_m3` (`m3_fullctx_decode`), `glm5_next` (`mla_ts.cu`) |
| `catalog/attention/kda_prefill_segments_and_verify` | `KDA` segment-parallel prefill (`few heads/rank`) & speculative verify | **18/27** KDA/GDN Targets (**5** Models) | `kimi_k31` (`kda_prefill_segments`), `kimi_k3_vl` (`akk_inverse`, `fused_k123`, `kda/ull`), `glm5_next` (`kda_decode`) |

## 3. Intentionally Kept Outside `catalog/` (Model-Specific or Fusion-Boundary Paths)

- `MsaRuntimePolicy` + `NVFP4 index-K` + `Q8KV4` (`minimax_m3`), `CSA2 ratio-2 compress + SWA` (`deepseek_v41`), `kpool=4` (`glm5_next`), `qkv_gemma_rmsnorm_rope_gate` (`qwen3_5`), `16-CTA sparse decode` (`m3_attn_lc` / `k3_mla_attn`), and `dsa_prefill_share` ADP cross-rank prefix reuse.
