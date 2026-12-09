<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Fused Speculative Decoding

## Introduction

Sets `self.spec_worker = None` and executes target verification, token sampling/acceptance, state commits, and the draft chain inside the ModelCore's own `forward`, enabling the entire speculative step to capture into a single CUDA graph.

## Usage in Modeling V2

```python
class MyFusedSpecForCausalLM(DecoderModelForCausalLM):
    def __init__(self, model_config):
        super().__init__(...)
        self.spec_worker = None  # disable external SpecWorker

    def validate_request(self, request) -> None:
        # Required if forward samples in-kernel and returns empty logits
        if getattr(request, "py_logits_post_processors", None):
            raise ValueError("logits post-processors are not supported")

    def set_guided_decoder(self, guided_decoder) -> bool:
        return False  # if guided decoding is not run in-forward

    def forward(self, attn_metadata, input_ids=None, position_ids=None, spec_metadata=None, **kwargs):
        hidden, logits = self.model.forward_verify(attn_metadata, input_ids, position_ids)
        accepted, accepted_lens = self._accept(logits, spec_metadata)
        attn_metadata.kv_cache_manager.update_mamba_states(...)  # commit accepted recurrent state
        try:
            attn_metadata.prepare_for_spec_dec("_seq_lens", "_seq_lens_cuda")
            next_drafts = self._draft_loop(
                hidden, accepted, accepted_lens, attn_metadata, spec_metadata
            )
        finally:
            attn_metadata.restore_from_spec_dec()  # restore even if warmup / capture fails

        last_tok = accepted[spec_metadata.batch_indices_cuda[:attn_metadata.num_seqs], accepted_lens - 1]
        next_new = torch.cat([last_tok.unsqueeze(1), next_drafts], dim=1)
        attn_metadata.use_spec_decoding = True
        return {
            "logits": logits,                 # or torch.empty(max(int(input_ids.numel()), 1), 0, ...)
            "new_tokens": accepted,           # [B, K + 1]
            "new_tokens_lens": accepted_lens, # [B]
            "next_draft_tokens": next_drafts, # [B, K]
            "next_new_tokens": next_new,      # [B, K + 1]
        }
```

## Reference

- **In-forward MTP-Eagle in PyTorch** (`glm5_next/glm_5_3_flash_nvfp4__sm_100__default_mtp_fused`): sets `self.spec_worker = None` and runs target verify, `strict_accept`, KDA `update_mamba_states`, and the 1-layer MTP draft loop inside `forward` via `Glm5NextMtpStep` for uniform linear speculative decoding.
- **In-forward MTP-Eagle via native C++ `StepProgram`** (`glm5_next/glm_5_3_flash_nvfp4__sm_10x__tp4`): runs verify, in-kernel greedy/Gumbel-max sampling, KDA replay updates, and the 3-draft MTP chain in a single `StepProgram` call (`spec_step`), returning empty `logits`.
- **Route fallback & split peers** (`glm5_next/routing.py`): prioritizes the fused ModelCore for supported deployments and falls back to the split sibling (`glm_5_3_flash_nvfp4__sm_100__default`) for dynamic trees, `draft_len_schedule`, guided decoding, or DWDP. Other Modeling V2 families (`deepseek_v3`, `qwen4_exp`, `kimi_k3_vl`, `kimi_k31`, `minimax_m3`, `mistral_large4`) use split speculative workers.

## Pitfalls & Notes

- Always pair `prepare_for_spec_dec` and `restore_from_spec_dec` inside `try ... finally`; CUDA graph warmup reuses the same `attn_metadata` across calls and breaks if lengths remain mutated after a failure.
- Keep all tensor shapes in the draft loop dependent only on host scalars (`batch_size`, `runtime_draft_len`) so the full verify + draft sequence captures into one CUDA graph.
- Write draft KV only into engine-allocated spec layers (`get_num_spec_layers`), update `kv_lens` per draft step, and if returning empty `logits`, refuse dependent requests in `validate_request` and return `False` from `set_guided_decoder`.
