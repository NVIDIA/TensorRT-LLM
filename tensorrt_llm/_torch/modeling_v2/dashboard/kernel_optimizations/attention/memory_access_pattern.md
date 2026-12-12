<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention — Memory Access Pattern Optimization

- **Blackwell 4-Row TMA Gather & Bank-Conflict-Free Staging**:
  - `kimi_k31/sm_103__tep/mla_decode_helpers_gather.py`: sparse KV source selection with 4-row TMA gather for PrimTS MLA decode.
  - `deepseek_v41/ops/attention/csa2_shared_stage.py`: shared-bank staging (`stage_shared_rows`) for the FP8 sparse context kernel.
- **Head-Major vs. Row-Major Alignment & Head Padding**:
  - `glm5_next/fp8_tp4/head_major.py` & `latent_values.py`: converts head-major `[H, R, D]` BMM outputs to row-major `[R, H*D]` / FP8 for contiguous `o_proj` and `sparse_mla_decode`.
  - `kimi_k31/rubin_pad_heads.py` & `deepseek_v41/csa2_staged_context.py`: pads query heads to 64/128 (with E4M3 staging when `<64` heads) to satisfy TRTLLM-Gen TMA alignment.
- **Compressed / Quantized KV & Recurrent Pool Layouts**:
  - `minimax_m3` (`msa/kernels/nvfp4_index_k.py` & `msa_v1_decode.py`): compresses index keys to NVFP4 (`indexer_kv_dtype="nvfp4"`) and supports `Q8KV4` decode KV pools.
  - `kimi_k3_vl` (`_fp4_mla_cache_update.py`, `_k3_fp4_mla_v_repack.py`): packed FP4 MLA KV pool with dedicated V-cache repacking for coalesced decode reads.
  - `deepseek_v41` (`csa2_pack_rows.py`, `csa2_compress.py`): three packed byte-row formats (sliding window FP8, compressed ratio-2 FP4 rows, FP8 index keys).
  - `mistral_large4`: 656B `fp8_ds_mla` latent layout with cross-layer pointer sharing on NoPE layers past layer 35.
  - `qwen3_5` (`_gdn_state_q8.py`): packs `int16` GDN recurrent states + `fp32` scales inside an `int8` KV-manager pool.
  - `kimi_k31/sm_103__tep/shard_cold_page_codec.py`: cold-page sharding + checksums across replicated TP KV pools.
- **Reverse CSR & KPool Grouping**:
  - `minimax_m3/csrc/msa_aot/build_k2q_extension.py`: builds reverse `k2q` CSR mappings ahead of sparse attention.
  - `glm5_next` (`kpool_update.py`, `glm_kpool_index_state_dim=288`): groups 4 consecutive tokens per index-K pool for coalesced pool-level scoring.
