# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 FP8-KV B1/MTP7 verifier and embedded drafter on TP8 GB300."""

import os

from tensorrt_llm._torch.modeling_v2 import disable_v2_by_default

from ..glm_5_3.attention import _generation_selection, select_decode_scores
from ..glm_5_3.indexer import mtp7_paged_scores
from ..glm_5_3.modeling import Glm53ForCausalLM, Glm53Model


class Glm53Tp8Model(Glm53Model):
    def __init__(self, model_config):
        super().__init__(model_config)
        value = os.environ.get("TRTLLM_GLM53_TP8_INDEXER_EPILOGUE_SUBTILES", "2")
        if value not in ("1", "2"):
            raise ValueError("GLM-5.3 TP8 indexer epilogue subtiles must be 1 or 2")
        self.indexer_subtiles = int(value)

    def generation_selection(self, q, weights, cache, md, ends):
        # The runtime packs this single-request verify into 1-, 2- or 4-row
        # atoms according to KV length. Draft steps have separate causal windows.
        if (
            q.shape != (8, 32, 128)
            or md.in_mtp_draft_loop
            or not md.use_cute_dsl_paged_mqa_logits
            or md.dsl_atom not in (1, 2, 4)
            or md.dsl_expand_factor * md.dsl_atom != 8
        ):
            return _generation_selection(q, weights, cache, md, ends)
        # The runtime's expanded tables and schedule cover each atom's
        # distinct causal window; tiling the epilogue only changes how the
        # same 32 index heads' partial scores are reduced.
        scores = mtp7_paged_scores(
            q,
            cache,
            weights,
            md.kv_lens_expanded_cuda,
            md.block_table_expanded,
            md.scheduler_metadata_buffer_expanded,
            md.get_indexer_max_seq_len(),
            atom=md.dsl_atom,
            epilogue_subtiles=self.indexer_subtiles if md.dsl_atom == 4 else 1,
        )
        return select_decode_scores(
            scores, md.kv_lens_cuda[:1], 8, md.get_indexer_max_seq_len(), md
        )


@disable_v2_by_default
class ModelingV2Glm53Nvfp4Sm103Tp8(Glm53ForCausalLM):
    model_cls = Glm53Tp8Model
