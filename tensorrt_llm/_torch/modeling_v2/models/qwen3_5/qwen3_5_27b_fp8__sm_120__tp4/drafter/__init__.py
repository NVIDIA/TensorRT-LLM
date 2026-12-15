# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFlash drafter of the Qwen3.6-27B-FP8 / sm_120 / tp4 target, standalone (the target does not import it yet).

Modules::

    config.py              DrafterDims.from_config(config.json, tp_size, block_size): dims, per-layer masks
    weights.py             CheckpointReader / DictReader, weight_manifest, iter_rank_weights, load_rank_weights
    ops/block_attention.py block_attention OpWrapper (flash_attn_with_kvcache, reference, CELLS, is_valid)
    model.py               Qwen3DFlashDrafter: the module the engine's DFlashWorker drives (VANILLA backend)
    worker.py              Qwen3DFlashWorker(DFlashWorker): the engine worker plus construction-time checks

Integration (target side). The target keeps its forward and adds three things.

1. Capture. ``spec_config.target_layer_ids`` (the checkpoint's ``dflash_config.target_layer_ids``, ``[1, 16, 31, 46,
   61]``) name the decoder layers whose output stream the worker projects (the engine builds ``DFlashSpecMetadata``
   with ``layers_to_capture`` from it). In the core's layer loop the fused add + norm that closes layer ``i`` returns
   the stream ``x + residual`` rounded once to bf16, which is what the engine's legacy callers capture (they pass
   ``hidden_states, residual`` and the metadata adds them)::

       if spec_metadata is not None and spec_metadata.is_layer_capture(i):
           spec_metadata.maybe_capture_hidden_states(
               i, residual_out
           )  # residual=None: already summed

2. Drafter and worker, built by the shell (``SpecDecOneEngineForCausalLM`` builds neither for DFlash here, as the
   Kimi K3.1 shell does)::

       dims = DrafterDims.from_config(draft_hf_config, tp_size)  # block_size: the trained 16
       drafter = Qwen3DFlashDrafter(
           dims,
           rank=mapping.tp_rank,
           allreduce=self._sum_allreduce,
           embed_tokens=MtpEmbedTokens(lambda: self.w["embed_tokens.weight"]),
       )
       drafter.load_weights(draft_weights)  # the draft checkpoint's dict (or load_checkpoint)
       drafter.load_weights_from_target_model(shell)  # lm_head, logits_processor
       worker = Qwen3DFlashWorker(
           spec_config, mapping.mapping_for_full_rows(), use_separate_draft_kv_cache=False
       )
       worker.set_draft_model(drafter)
       worker.set_target_model(shell)
       shell.draft_model, shell.spec_worker = drafter, worker
       shell.epilogue.extend([drafter, worker])

   ``_sum_allreduce`` is the target's TP sum: ``lambda x: tp_allreduce(x, None, None, None, None, op=NONE, **group)``.
   ``use_separate_draft_kv_cache`` is false: the worker keeps the drafter's context in its own arena.

3. Claim and routing. ``check_speculative`` admits ``is_dflash()`` (``max_draft_len`` 1..7,
   ``attention_backend`` VANILLA) beside MTP-Eagle; the draft checkpoint's tensors are read by the
   engine's draft loader and reach
   ``drafter.load_weights``.

The target's ``_LMHead`` is not the engine's ``LMHead``, so the worker takes the gathered-logits path
(``logits_processor(hidden, lm_head)``, an all-gather per draft step) and not the vocabulary-parallel argmax. The
vocabulary-parallel head is the optimization that closes that gap.
"""
