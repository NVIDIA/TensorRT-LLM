# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from bisect import bisect_left
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Collection, Dict, Optional, Type, Union

import torch

from tensorrt_llm._errors import UnsupportedError
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig

from ..pyexecutor.config_utils import match_nemotron_h_layer_types
from ..pyexecutor.sampler import TorchSampler
from ..pyexecutor.sampler.watermark import WatermarkSpecState
from ..speculative.interface import SpecMetadata, SpeculativeDecodingMode
from .dflash import DFlashSpecMetadata, DFlashWorker
from .draft_target import (DraftTargetOneModelSpecMetadata,
                           DraftTargetOneModelWorker)
from .dspark import DSparkSpecMetadata, DSparkWorker, DSv4DSparkWorker
from .eagle3 import (Eagle3OneModelDynamicTreeResourceManager,
                     Eagle3OneModelSpecMetadata, Eagle3OneModelWorker,
                     Eagle3ResourceManager, MTPEagleWorker)
from .eagle3_dynamic_tree import Eagle3OneModelDynamicTreeWorker
from .mtp import MTPHiddenStatesManager, MTPSpecMetadata, MTPWorker
from .mtp_dynamic_tree import (MTPEagleDynamicTreeResourceManager,
                               MTPEagleDynamicTreeWorker)
from .ngram import NGramDrafter, NGramPoolManager
from .pard import PARDSpecMetadata, PARDWorker
from .sa_worker import SASpecMetadata, SAWorker
from .save_hidden_state import (SaveHiddenStatesResourceManager,
                                SaveHiddenStatesSpecMetadata)
from .spec_sampler_base import (SpecSampler, logit_edits_unsupported_reason,
                                penalty_unsupported_reason,
                                target_logprobs_unsupported_reason,
                                verifies_through_edit_pass)
from .suffix_automaton import SuffixAutomatonManager

_GEMMA4_SHARED_KV_TARGET_ARCHITECTURES = (
    "Gemma4ForCausalLM",
    "Gemma4ForConditionalGeneration",
)

# MTP structure fields copied from a separate MTP-head checkpoint onto the
# target pretrained config when ``speculative_model`` is set.
# Prefer writable HF fields: NemotronHConfig exposes mtp_hybrid_override_pattern
# as a read-only property derived from mtp_layers_block_type.
_MTP_STRUCTURE_FIELDS_FROM_DRAFT = (
    "num_nextn_predict_layers",
    "mtp_layers_block_type",
    "mtp_block_configs",
)

_MTP_PATTERN_TO_LAYER = {
    "M": "mamba",
    "E": "moe",
    "*": "attention",
    "-": "mlp",
}


def _set_pretrained_config_attr(model_config,
                                name: str,
                                value,
                                *,
                                required: bool = True) -> bool:
    """Set a config field, tolerating read-only properties / strict dataclasses.

    Each write is verified by reading the value back: a class-level property
    shadows ``__dict__``, so writing through ``vars()`` can appear to succeed
    while the config keeps reporting its old value. When ``required`` is False,
    failures are logged and ignored (used for optional fields like
    ``mtp_block_configs``).
    """
    writes = (
        lambda: setattr(model_config, name, value),
        lambda: vars(model_config).__setitem__(name, value),
    )
    for write in writes:
        try:
            write()
        except (TypeError, AttributeError):
            continue
        if getattr(model_config, name, None) == value:
            return True

    message = (f"Unable to set MTP config field '{name}' on "
               f"{type(model_config).__name__}")
    if required:
        raise AttributeError(message)
    logger.warning("%s; keeping the target checkpoint's value.", message)
    return False


def _pattern_to_mtp_layers_block_type(pattern: str) -> list:
    try:
        return [_MTP_PATTERN_TO_LAYER[char] for char in pattern]
    except KeyError as exc:
        raise ValueError(
            f"Invalid mtp_hybrid_override_pattern {pattern!r}: "
            f"expected characters in {sorted(_MTP_PATTERN_TO_LAYER)}") from exc


def _is_mtp_checkpoint_weight_key(key: str) -> bool:
    """Return True for checkpoint keys that belong to MTP heads."""
    return key.startswith("mtp.") or key.startswith("mtp/")


def filter_mtp_checkpoint_weights(weights: dict) -> dict:
    """Drop ``mtp.*`` keys so embedded MTP heads do not override a separate MTP checkpoint."""
    return {
        k: v
        for k, v in weights.items() if not _is_mtp_checkpoint_weight_key(k)
    }


def select_mtp_checkpoint_weights(weights: dict) -> dict:
    """Keep only ``mtp.*`` keys from a (possibly full) checkpoint dict.

    Separate MTP-head checkpoints may still ship unrelated tensors (or a full
    target copy). Loading those into the one-engine model would overwrite the
    already-loaded target backbone and corrupt generation.
    """
    return {
        k: v
        for k, v in weights.items() if _is_mtp_checkpoint_weight_key(k)
    }


def remap_preprocessed_mtp_weights_for_draft_model(
    weights: dict,
    num_hidden_layers: int,
    num_mtp_layers: int,
) -> dict:
    """Map ``model.layers.{{N[+h]}}.*`` keys onto ``mtp_layers.{{h}}.*``.

    Nemotron preprocess rewrites ``mtp.layers.*`` onto the target module path
    ``model.layers.{{num_hidden_layers}}.*``. For a strict draft-only load we
    re-home those keys under ``draft_model.mtp_layers``.
    """
    remapped: dict = {}
    unused: list[str] = []
    for key, value in weights.items():
        matched = False
        for head_idx in range(num_mtp_layers):
            prefix = f"model.layers.{num_hidden_layers + head_idx}."
            if key.startswith(prefix):
                remapped[f"mtp_layers.{head_idx}.{key[len(prefix):]}"] = value
                matched = True
                break
        if not matched:
            unused.append(key)
    if unused:
        sample = ", ".join(unused[:8])
        more = "" if len(unused) <= 8 else f" (+{len(unused) - 8} more)"
        raise ValueError(
            "After MTP preprocess, expected keys under "
            f"'model.layers.{{{num_hidden_layers}+h}}.*' for "
            f"h in [0, {num_mtp_layers}), but found unmatched keys: "
            f"{sample}{more}")
    return remapped


def skip_modules_for_separate_mtp_checkpoint(weights: dict) -> list[str]:
    """Modules to skip when loading a separate MTP checkpoint into draft_model.

    ``shared_head`` is optional across MTP architectures:
    - Nemotron ``mtp.*`` checkpoints omit it (final_layernorm on the last
      sublayer is the trained norm; ``shared_head`` only wraps ``lm_head``).
    - DeepSeek / Qwen / Exaone / Step3 ship ``shared_head.norm`` (and Step3
      also ships a dedicated ``shared_head.output``).

    Skip only when the remapped weight dict has no ``shared_head`` keys so
    strict loading stays architecture-agnostic.
    """
    skip: list[str] = []
    if not any("shared_head" in key for key in weights):
        skip.append("shared_head")
    return skip


def uses_mtp_head_checkpoint(spec_config) -> bool:
    """True when `speculative_model` contains replacement MTP heads."""
    if spec_config is None:
        return False
    return spec_config.uses_replacement_heads


def _refers_to_same_checkpoint(lhs, rhs) -> bool:
    """True when two model references point at the same checkpoint."""
    if lhs is None or rhs is None:
        return False
    if str(lhs) == str(rhs):
        return True
    try:
        return os.path.samefile(str(lhs), str(rhs))
    except OSError:
        # At least one side is not an existing local directory (e.g. a Hub
        # model id), so string equality above was the only comparison.
        return False


def resolve_mtp_checkpoint_source(spec_config, checkpoint_dir) -> None:
    """Keep one-model MTP on the target checkpoint when both paths match.

    Before separate MTP checkpoints were supported, ``speculative_model`` was
    ignored for one-model MTP and the heads always came from the target
    weights. Configs that point ``speculative_model`` at the target checkpoint
    keep that behavior instead of switching to the separate-heads load path,
    which the target checkpoint's key layout may not even satisfy.
    """
    from tensorrt_llm.llmapi.llm_args import (MTPDecodingConfig,
                                              _MTPDraftCheckpointType)
    if not isinstance(spec_config, MTPDecodingConfig):
        return
    if spec_config.speculative_model is None:
        return
    if not _refers_to_same_checkpoint(spec_config.speculative_model,
                                      checkpoint_dir):
        return
    if (spec_config._mtp_draft_checkpoint_type
            != _MTPDraftCheckpointType.TARGET):
        logger.info(
            "speculative_model points at the target checkpoint "
            f"({checkpoint_dir}); loading MTP heads from the target weights.")
        spec_config._mtp_draft_checkpoint_type = _MTPDraftCheckpointType.TARGET


def _load_speculative_model_config_dict(spec_config) -> Optional[dict]:
    """Read ``config.json`` from ``spec_config.speculative_model``, if present."""
    draft_dir = getattr(spec_config, "speculative_model", None)
    if not draft_dir:
        return None
    try:
        cfg_path = os.path.join(str(draft_dir), "config.json")
        if not os.path.isfile(cfg_path):
            return None
        with open(cfg_path) as f:
            return json.load(f)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        logger.warning(
            f"Unable to read speculative_model config from {draft_dir}: {exc}")
        return None


def _merge_mtp_fields_from_speculative_model(spec_config,
                                             model_config) -> Optional[int]:
    """Overlay MTP structure fields from ``speculative_model`` onto ``model_config``.

    Returns the MTP layer count from the draft checkpoint when available.
    """
    draft_cfg = _load_speculative_model_config_dict(spec_config)
    if not draft_cfg:
        return None

    draft_nextn = draft_cfg.get("num_nextn_predict_layers")
    if draft_nextn is None:
        draft_nextn = draft_cfg.get("mtp_num_hidden_layers")

    for field in _MTP_STRUCTURE_FIELDS_FROM_DRAFT:
        if field in draft_cfg and draft_cfg[field] is not None:
            value = draft_cfg[field]
            if field == "mtp_layers_block_type":
                # draft_cfg is the draft checkpoint's config.json, read raw, so
                # it may use the transformers 5.13 spelling.
                value = match_nemotron_h_layer_types(model_config, value)
            _set_pretrained_config_attr(
                model_config,
                field,
                value,
                required=(field != "mtp_block_configs"),
            )

    # HF NemotronHConfig: mtp_hybrid_override_pattern is a read-only property
    # derived from mtp_layers_block_type. Expand the pattern when the draft
    # checkpoint provides only the packed string form.
    if (draft_cfg.get("mtp_layers_block_type") is None
            and draft_cfg.get("mtp_hybrid_override_pattern") is not None):
        _set_pretrained_config_attr(
            model_config,
            "mtp_layers_block_type",
            match_nemotron_h_layer_types(
                model_config,
                _pattern_to_mtp_layers_block_type(
                    draft_cfg["mtp_hybrid_override_pattern"])),
        )

    if draft_nextn is not None:
        _set_pretrained_config_attr(model_config, "num_nextn_predict_layers",
                                    draft_nextn)
        return int(draft_nextn)
    return None


def _is_effective_dynamic_tree(spec_config) -> bool:
    # At dynamic_tree_max_topK == 1 the tree collapses to a linear chain; route
    # to the linear Eagle3 one-model path to avoid divergence in tree bookkeeping.
    return (getattr(spec_config, 'use_dynamic_tree', False)
            and getattr(spec_config, 'dynamic_tree_max_topK', 0) > 1)


def _get_draft_vocab_size(spec_config, target_vocab_size: int) -> int:
    """Draft-model vocab size, used to decide whether rejection sampling needs
    the d2t-expanded ``full_draft_probs`` buffer (only when it differs from the
    target vocab).

    Reads the draft model's ``config.json`` from ``spec_config.speculative_model``.
    Eagle3 configs store the target vocab in ``vocab_size`` and the reduced head
    width in ``draft_vocab_size``, so ``draft_vocab_size`` is read first, falling
    back to ``vocab_size`` (or a nested ``text_config.vocab_size``). Returns
    ``target_vocab_size`` (shared vocab, no buffer needed) when there is no
    separate draft model or the config cannot be read.
    """
    draft_dir = getattr(spec_config, "speculative_model", None)
    if not draft_dir:
        return target_vocab_size
    try:
        import json
        import os
        cfg_path = os.path.join(str(draft_dir), "config.json")
        if not os.path.isfile(cfg_path):
            return target_vocab_size
        with open(cfg_path) as f:
            cfg = json.load(f)
        vs = cfg.get("draft_vocab_size") or cfg.get("vocab_size")
        if vs is None:
            vs = (cfg.get("text_config") or {}).get("vocab_size")
        return int(vs) if vs else target_vocab_size
    except (OSError, ValueError, TypeError, AttributeError):
        return target_vocab_size


def get_spec_metadata(spec_config,
                      model_config,
                      max_num_requests,
                      max_num_tokens,
                      spec_resource_manager=None,
                      max_seq_len=262144,
                      num_seq_slots=None,
                      temperature_only_graphs=False,
                      watermark_config=None):
    metadata = _build_spec_metadata(spec_config,
                                    model_config,
                                    max_num_requests,
                                    max_num_tokens,
                                    spec_resource_manager=spec_resource_manager,
                                    max_seq_len=max_seq_len)
    # Set here rather than in each branch below: every one-model mode needs it and
    # the per-mode constructors are easy to miss one of.
    if metadata is not None:
        # The pass enable_penalty turns on only reaches the workers that verify
        # through it; elsewhere it stays off, so no step runs it and no workspace
        # is allocated for requests admission rejects anyway.
        metadata.enable_penalty = bool(
            getattr(spec_config, "enable_penalty", False)
            and verifies_through_edit_pass(spec_config))
        # advanced_sampling_mode has exactly that property, and getting it wrong fails
        # silently rather than loudly: SpecSampler.validate_request reads the mode off the
        # *config* to decide whether a min_p request is admitted, while the buffer fill
        # (fill_min_p) and the sampling dispatcher read it off the *metadata*. If the two
        # disagree the request is accepted, its buffers are never filled, and the
        # dispatcher routes to a backend that takes no min_p argument -- so the filter is
        # dropped with nothing raised. One assignment here keeps them in step.
        metadata.advanced_sampling_mode = spec_config.advanced_sampling_mode
        metadata.rejection_sample_method = spec_config.rejection_sample_method
        if num_seq_slots is not None:
            metadata.num_seq_slots = num_seq_slots
        metadata.temperature_only_graphs = temperature_only_graphs
        if watermark_config is not None:
            metadata.watermark = WatermarkSpecState(watermark_config,
                                                    max_seq_len=max_seq_len)
    return metadata


def _build_spec_metadata(spec_config,
                         model_config,
                         max_num_requests,
                         max_num_tokens,
                         spec_resource_manager=None,
                         max_seq_len=262144):
    use_rejection_sampling = getattr(spec_config, "use_rejection_sampling",
                                     False)
    vocab_size = getattr(model_config, "vocab_size", 0)
    # Draft-model vocab size, used to gate the d2t-expanded full_draft_probs
    # buffer allocation (see SpecMetadata.prepare_rejection_sampling_buffers).
    draft_vocab_size = _get_draft_vocab_size(spec_config, vocab_size)
    if spec_config.spec_dec_mode.is_mtp_eagle_one_model():
        # MTP Eagle one-model reuses Eagle3 one-model metadata for the
        # unified worker/sampler/slot_ids plumbing, but skips per-layer
        # hidden-state capture: the worker feeds the target model's
        # hidden_states directly into the MTP layer, so we leave
        # layers_to_capture unset and let Eagle3OneModelSpecMetadata default
        # it to an empty tuple. This also keeps post-MLP/MoE fusion enabled
        # on models that gate it on is_layer_capture().
        return Eagle3OneModelSpecMetadata(
            max_draft_len=spec_config.max_draft_len,
            max_total_draft_tokens=spec_config.tokens_per_gen_step - 1,
            spec_dec_mode=spec_config.spec_dec_mode,
            max_num_requests=max_num_requests,
            num_layers=model_config.num_hidden_layers,
            hidden_size=model_config.hidden_size,
            max_num_tokens=max_num_tokens,
            use_rejection_sampling=use_rejection_sampling,
            vocab_size=vocab_size,
            draft_vocab_size=draft_vocab_size,
            spec_resource_manager=spec_resource_manager,
            use_dynamic_tree=getattr(spec_config, 'use_dynamic_tree', False),
        )
    if spec_config.spec_dec_mode.is_mtp_vanilla():
        return MTPSpecMetadata(
            max_draft_len=spec_config.max_draft_len,
            max_total_draft_tokens=spec_config.tokens_per_gen_step - 1,
            spec_dec_mode=spec_config.spec_dec_mode,
            mtp_num_modules=spec_config.max_draft_len,
            max_num_requests=max_num_requests,
            mtp_hidden_states_manager=spec_resource_manager,
            use_rejection_sampling=use_rejection_sampling,
            vocab_size=vocab_size,
            draft_vocab_size=draft_vocab_size,
        )
    if spec_config.spec_dec_mode.is_eagle3_one_model():
        return Eagle3OneModelSpecMetadata(
            max_draft_len=spec_config.max_draft_len,
            max_total_draft_tokens=spec_config.tokens_per_gen_step - 1,
            spec_dec_mode=spec_config.spec_dec_mode,
            max_num_requests=max_num_requests,
            num_layers=model_config.num_hidden_layers,
            hidden_size=model_config.hidden_size,
            max_num_tokens=max_num_tokens,
            layers_to_capture=spec_config.eagle3_layers_to_capture,
            use_rejection_sampling=use_rejection_sampling,
            vocab_size=vocab_size,
            draft_vocab_size=draft_vocab_size,
            spec_resource_manager=spec_resource_manager,
            use_dynamic_tree=_is_effective_dynamic_tree(spec_config),
        )
    if spec_config.spec_dec_mode.is_pard():
        return PARDSpecMetadata(
            max_draft_len=spec_config.max_draft_len,
            max_total_draft_tokens=spec_config.tokens_per_gen_step - 1,
            spec_dec_mode=spec_config.spec_dec_mode,
            max_num_requests=max_num_requests,
            spec_resource_manager=spec_resource_manager,
            use_rejection_sampling=use_rejection_sampling,
            vocab_size=vocab_size,
            draft_vocab_size=draft_vocab_size,
        )
    # A standalone DSpark drafter is drafted by DFlashWorker, so it needs the
    # DFlash metadata (paged draft KV, DFlash capture buffer). Only the
    # embedded DeepSeek-V4-Pro draft uses DSparkSpecMetadata and its rolling
    # window. See DSparkDecodingConfig.draft_is_embedded_in_target.
    if spec_config.spec_dec_mode.is_dflash() or (
            spec_config.spec_dec_mode.is_dspark()
            and not spec_config.draft_is_embedded_in_target):
        target_layer_ids = getattr(spec_config, 'target_layer_ids', None)
        return DFlashSpecMetadata(
            max_draft_len=spec_config.max_draft_len,
            max_total_draft_tokens=spec_config.tokens_per_gen_step - 1,
            spec_dec_mode=spec_config.spec_dec_mode,
            max_num_requests=max_num_requests,
            layers_to_capture=target_layer_ids,
            project_captures=(spec_config.spec_dec_mode.is_dspark()
                              and spec_config.context_kv_only),
            hidden_size=model_config.hidden_size,
            max_num_tokens=max_num_tokens,
            dtype=model_config.torch_dtype,
            use_rejection_sampling=use_rejection_sampling,
            vocab_size=vocab_size,
            draft_vocab_size=draft_vocab_size,
        )
    if spec_config.spec_dec_mode.is_dspark():
        target_layer_ids = getattr(spec_config, 'target_layer_ids', None)
        if not target_layer_ids:
            raise ValueError(
                "Embedded DSpark requires nonempty target_layer_ids before "
                "creating capture metadata. Resolve dspark_target_layer_ids "
                "from the checkpoint's text_config for multimodal models.")
        return DSparkSpecMetadata(
            max_draft_len=spec_config.max_draft_len,
            max_total_draft_tokens=spec_config.tokens_per_gen_step - 1,
            spec_dec_mode=spec_config.spec_dec_mode,
            max_num_requests=max_num_requests,
            layers_to_capture=target_layer_ids,
            hidden_size=model_config.hidden_size,
            max_num_tokens=max_num_tokens,
            dtype=model_config.torch_dtype,
            use_rejection_sampling=use_rejection_sampling,
            vocab_size=vocab_size,
            draft_vocab_size=draft_vocab_size,
        )
    if spec_config.spec_dec_mode.is_draft_target_one_model():
        return DraftTargetOneModelSpecMetadata(
            max_draft_len=spec_config.max_draft_len,
            max_total_draft_tokens=spec_config.max_total_draft_tokens,
            spec_dec_mode=spec_config.spec_dec_mode,
            max_num_requests=max_num_requests,
            max_num_tokens=max_num_tokens,
            use_rejection_sampling=use_rejection_sampling,
            vocab_size=vocab_size,
            draft_vocab_size=draft_vocab_size,
        )
    if spec_config.spec_dec_mode.is_save_hidden_states():
        return SaveHiddenStatesSpecMetadata(
            max_draft_len=spec_config.max_draft_len,
            max_total_draft_tokens=1,
            spec_dec_mode=spec_config.spec_dec_mode,
            max_num_requests=max_num_requests,
            num_model_layers=model_config.num_hidden_layers,
            hidden_size=model_config.hidden_size,
            max_num_tokens=max_num_tokens,
            dtype=model_config.torch_dtype,
            resource_manager=spec_resource_manager,
            layers_to_capture=spec_config.eagle3_layers_to_capture,
        )
    if spec_config.spec_dec_mode.is_sa():
        return SASpecMetadata(
            max_draft_len=spec_config.max_draft_len,
            max_total_draft_tokens=spec_config.max_total_draft_tokens,
            spec_dec_mode=spec_config.spec_dec_mode,
            max_num_requests=max_num_requests,
            sa_manager=spec_resource_manager,
            max_matching_ngram_size=spec_config.max_matching_ngram_size,
        )
    if spec_config.spec_dec_mode.is_ngram(
    ) or spec_config.spec_dec_mode.is_user_provided():
        return SpecMetadata(
            max_draft_len=spec_config.max_draft_len,
            max_total_draft_tokens=spec_config.tokens_per_gen_step - 1,
            spec_dec_mode=spec_config.spec_dec_mode,
            max_num_requests=max_num_requests,
        )
    return None


def get_mtp_hidden_size(model_config: Any,
                        model_cls: Optional[type] = None) -> int:
    from ..models.modeling_utils import resolve_mtp_hidden_size

    pretrained_config = getattr(model_config, "pretrained_config", model_config)
    declared = resolve_mtp_hidden_size(pretrained_config, model_cls=model_cls)
    if declared is not None:
        return declared
    hidden_size = getattr(pretrained_config, "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(model_config, "hidden_size")
    return hidden_size


def seat_pool_or_none(model_engine) -> Optional[int]:
    """The engine's sequence-slot pool size, or None if it publishes none."""
    return getattr(model_engine, "max_num_seq_slots", None)


def get_spec_resource_manager(model_engine):
    from ..models.modeling_utils import model_class_of

    spec_config = model_engine.spec_config
    if spec_config is None:
        return None
    model_cls = model_class_of(model_engine.model)
    model_config = model_engine.model.config
    max_num_requests = model_engine.batch_size
    max_seq_len = model_engine.max_seq_len
    max_num_tokens = model_engine.max_num_tokens
    num_seq_slots = seat_pool_or_none(model_engine)
    spec_dec_mode = spec_config.spec_dec_mode
    if spec_dec_mode.is_mtp_eagle_one_model():
        sa_manager = None
        sa_cfg = getattr(spec_config, 'sa_config', None)
        if sa_cfg is not None:
            sa_manager = SuffixAutomatonManager(sa_cfg,
                                                max_num_requests,
                                                max_seq_len,
                                                num_seq_slots=num_seq_slots)
        # Dynamic tree combines SpecTreeManager with MTP hidden-state slots.
        if getattr(spec_config, 'use_dynamic_tree', False):
            return MTPEagleDynamicTreeResourceManager(
                spec_config,
                model_config.torch_dtype,
                get_mtp_hidden_size(model_config, model_cls=model_cls),
                max_num_requests,
                sa_manager=sa_manager,
                num_seq_slots=num_seq_slots,
            )
        if spec_config.use_relaxed_acceptance_for_thinking or sa_manager is not None:
            # Unified resource manager: the unified worker reads
            # ``relaxed_delta_pool`` from ``Eagle3ResourceManager`` (mirrors the
            # pool ``MTPHiddenStatesManager`` used to provide).
            return Eagle3ResourceManager(
                spec_config,
                model_config.torch_dtype,
                get_mtp_hidden_size(model_config, model_cls=model_cls),
                max_num_requests,
                max_seq_len,
                max_num_tokens,
                sa_manager=sa_manager,
                num_seq_slots=num_seq_slots,
            )
        else:
            return None
    if spec_dec_mode.is_mtp_vanilla():
        sa_manager = None
        sa_cfg = getattr(spec_config, 'sa_config', None)
        if sa_cfg is not None:
            sa_manager = SuffixAutomatonManager(sa_cfg,
                                                max_num_requests,
                                                max_seq_len,
                                                num_seq_slots=num_seq_slots)
        return MTPHiddenStatesManager(
            spec_config,
            model_config.torch_dtype,
            get_mtp_hidden_size(model_config, model_cls=model_cls),
            max_num_requests,
            sa_manager=sa_manager,
            num_seq_slots=num_seq_slots,
        )
    if spec_dec_mode.is_eagle3_one_model() and _is_effective_dynamic_tree(
            spec_config):
        return Eagle3OneModelDynamicTreeResourceManager(
            spec_config, max_num_requests, num_seq_slots=num_seq_slots)
    if spec_dec_mode.is_eagle3_one_model():
        sa_manager = None
        sa_cfg = getattr(spec_config, 'sa_config', None)
        if sa_cfg is not None:
            sa_manager = SuffixAutomatonManager(sa_cfg,
                                                max_num_requests,
                                                max_seq_len,
                                                num_seq_slots=num_seq_slots)
        return Eagle3ResourceManager(
            spec_config,
            model_config.torch_dtype,
            model_config.hidden_size,
            max_num_requests,
            max_seq_len,
            max_num_tokens,
            sa_manager=sa_manager,
            num_seq_slots=num_seq_slots,
        )
    if spec_dec_mode.is_save_hidden_states():
        return SaveHiddenStatesResourceManager(
            spec_config,
            model_engine.model.config.torch_dtype,
            model_config.hidden_size,
            max_num_requests,
            max_num_tokens,
        )
    if spec_dec_mode.is_parallel_draft():
        sa_cfg = getattr(spec_config, 'sa_config', None)
        if sa_cfg is not None:
            return SuffixAutomatonManager(sa_cfg,
                                          max_num_requests,
                                          max_seq_len,
                                          num_seq_slots=num_seq_slots)
        return None
    if spec_dec_mode.is_ngram():
        return NGramPoolManager(spec_config, max_num_requests)
    if spec_dec_mode.is_sa():
        return SuffixAutomatonManager(spec_config,
                                      max_num_requests,
                                      max_seq_len,
                                      num_seq_slots=num_seq_slots)
    if spec_dec_mode.is_user_provided():
        return spec_config.resource_manager
    return None


def _watermark_unsupported_reason(spec_config,
                                  watermark_config=None) -> Optional[str]:
    """Why text watermarking cannot be served by this one-model configuration, or None.

    With exact-match verification the watermark relies on the target's own sample at every
    verified position, committed in order. Tree rows follow root paths and relaxed
    acceptance commits non-matching tokens, so neither is supported. Rejection sampling
    accepts drafts that the target did not sample: it needs either dual-key watermarking
    (the drafts are drawn under one key, the token after the accepted prefix under a second
    one) or the explicit opt-in to leave accepted drafts unmarked.
    """
    if _is_effective_dynamic_tree(spec_config):
        return (
            "Text watermarking is not supported with tree (dynamic tree) speculative "
            "decoding. Use a linear speculation mode or disable speculative decoding."
        )
    if (getattr(spec_config, "use_rejection_sampling", False)
            and watermark_config is not None):
        dual_key = watermark_config.algorithm == "gumbel_dual_key"
        if not dual_key and not watermark_config.allow_target_only_watermarking:
            return (
                "Text watermarking with use_rejection_sampling needs "
                "watermark_config.algorithm='gumbel_dual_key', or "
                "allow_target_only_watermarking=True to leave accepted draft tokens "
                "unmarked (the signal weakens with the acceptance rate). Alternatively "
                "disable use_rejection_sampling to keep exact-match verification."
            )
        if dual_key and spec_config.spec_dec_mode.is_parallel_draft():
            return (
                "watermark_config.algorithm='gumbel_dual_key' is not supported "
                "with parallel-draft speculation. Use an autoregressive drafter "
                "(Eagle3, MTP, DraftTarget) or allow_target_only_watermarking=True."
            )
    if getattr(spec_config, "use_relaxed_acceptance_for_thinking", False):
        return (
            "Text watermarking is not supported with relaxed acceptance for thinking. "
            "Disable use_relaxed_acceptance_for_thinking.")
    return None


def get_spec_decoder(
    sampler_args: TorchSampler.Args,
    spec_config: "DecodingBaseConfig",
):
    spec_dec_mode = spec_config.spec_dec_mode
    if spec_dec_mode.use_one_engine():
        # One sampler for every one-model mode (use_one_engine covers MTP,
        # MTP Eagle, Eagle3, PARD/DFlash/DSpark, DraftTarget and SA): it only
        # moves the worker's pre-sampled output around, and its buffer shapes
        # derive from sampler_args alone.
        #
        # Occurrence penalties assume the linear row layout: one logits row per
        # speculative position, so a position's prefix is the positions before it.
        # A tree's rows are nodes whose prefix is their root path instead, and
        # sibling branches must not penalize each other -- so tree modes are not
        # supported yet and are rejected at admission rather than mispenalized.
        # Likewise the workers that verify outside the pass that applies them.
        fused_sampling = (spec_config.advanced_sampling_mode.is_fused)
        return SpecSampler(
            sampler_args,
            enable_penalty=spec_config.enable_penalty,
            penalty_unsupported_reason=penalty_unsupported_reason(spec_config),
            fused_sampling=fused_sampling,
            watermark_unsupported_reason=_watermark_unsupported_reason(
                spec_config, sampler_args.watermark_config),
            logit_edits_unsupported=logit_edits_unsupported_reason(spec_config),
            target_logprobs_unsupported=target_logprobs_unsupported_reason(
                spec_config))
    raise ValueError(
        f"Unsupported speculative decoding mode: {spec_config.spec_dec_mode}")


def get_spec_drafter(model_engine, spec_resource_manager):
    spec_config = model_engine.spec_config
    if spec_config is None:
        return None

    if spec_config.spec_dec_mode.is_user_provided():
        return spec_config.drafter

    if spec_config.spec_dec_mode.is_ngram():
        return NGramDrafter(spec_config, spec_resource_manager)

    return None


def get_num_spec_layers(spec_config):
    if getattr(spec_config, "_use_shared_kv_cache", False):
        return 0
    if spec_config.spec_dec_mode.is_mtp_eagle_one_model():
        return 1
    if spec_config.spec_dec_mode.is_mtp_vanilla():
        return spec_config.num_nextn_predict_layers
    if spec_config.spec_dec_mode.is_eagle3_one_model():
        num_draft_hidden_layers = spec_config._num_draft_hidden_layers
        return num_draft_hidden_layers if num_draft_hidden_layers is not None else 1
    return 0


def update_spec_config_from_draft_model_config(spec_config,
                                               draft_pretrained_config) -> None:
    """Populate Eagle draft-layer fields from the loaded draft model config."""
    from tensorrt_llm.llmapi.llm_args import EagleDecodingConfig

    if not isinstance(spec_config, EagleDecodingConfig):
        return

    num_layers = getattr(draft_pretrained_config, "num_hidden_layers", None)
    if num_layers is None:
        logger.warning(
            "Draft model pretrained config is missing num_hidden_layers; "
            "defaulting _num_draft_hidden_layers to 1.")
        num_layers = 1
    spec_config._num_draft_hidden_layers = num_layers


_OneEngineWorkerCls = Union[
    Type[MTPWorker],
    Type[MTPEagleWorker],
    Type[MTPEagleDynamicTreeWorker],
    Type[Eagle3OneModelWorker],
    Type[Eagle3OneModelDynamicTreeWorker],
    Type[PARDWorker],
    Type[DFlashWorker],
    Type[DSparkWorker],
    Type[DSv4DSparkWorker],
    Type[SAWorker],
    Type[DraftTargetOneModelWorker],
]


def resolve_spec_worker_cls(
    spec_config: "DecodingBaseConfig",
    model_config: Optional["ModelConfig"] = None,
    *,
    standalone_dspark_worker_cls: Optional[type[DSparkWorker]] = None,
) -> Optional[_OneEngineWorkerCls]:
    """Return the one-engine worker class for ``spec_config``, or ``None``.

    Args:
        spec_config: Speculative decoding configuration.
        model_config: Optional target model configuration used to distinguish
            embedded DSpark variants.
        standalone_dspark_worker_cls: Optional target-declared worker class
            overriding ``DSparkWorker`` for standalone DSpark checkpoints.
    """
    spec_dec_mode = spec_config.spec_dec_mode
    if spec_dec_mode.is_mtp_vanilla():
        return MTPWorker
    if spec_dec_mode.is_mtp_eagle_one_model():
        if getattr(spec_config, 'use_dynamic_tree', False):
            return MTPEagleDynamicTreeWorker
        return MTPEagleWorker
    if spec_dec_mode.is_eagle3_one_model():
        if _is_effective_dynamic_tree(spec_config):
            return Eagle3OneModelDynamicTreeWorker
        return Eagle3OneModelWorker
    if spec_dec_mode.is_pard():
        return PARDWorker
    if spec_dec_mode.is_dflash():
        return DFlashWorker
    if spec_dec_mode.is_dspark():
        if getattr(spec_config, "draft_is_embedded_in_target", False):
            sparse_cfg = (model_config.sparse_attention_config
                          if model_config is not None else None)
            if sparse_cfg is not None and sparse_cfg.algorithm == "csa2":
                from .dspark_v41 import DSv41DSparkWorker

                return DSv41DSparkWorker
            return DSv4DSparkWorker
        return standalone_dspark_worker_cls or DSparkWorker
    if spec_dec_mode.is_sa():
        return SAWorker
    if spec_dec_mode.is_draft_target_one_model():
        return DraftTargetOneModelWorker
    return None


def validate_recurrent_spec_config(
    spec_config: Optional["DecodingBaseConfig"],
    *,
    model_config: Optional["ModelConfig"] = None,
    supported_host_drafter_modes: Collection[SpeculativeDecodingMode] = (),
    supports_tree_spec_acceptance: Optional[bool] = None,
    context: Optional[str] = None,
    standalone_dspark_worker_cls: Optional[type[DSparkWorker]] = None,
) -> None:
    """Reject speculative decoding modes incompatible with recurrent-state targets.

    Args:
        spec_config: Speculative decoding configuration to validate, or ``None``.
        model_config: Optional target model configuration for worker resolution.
        supported_host_drafter_modes: Host-drafter ``SpeculativeDecodingMode``
            members whose accepted recurrent state the cache manager promotes.
        supports_tree_spec_acceptance: Whether the recurrent verifier accepts
            branching tree verification. ``None`` skips the tree check.
        context: Optional singular component name (such as a cache manager class
            name) to include in error messages.
        standalone_dspark_worker_cls: Optional target-declared worker class
            overriding ``DSparkWorker`` for standalone DSpark checkpoints.
    """
    if spec_config is None:
        return
    spec_dec_mode = getattr(spec_config, "spec_dec_mode", None)
    if not isinstance(spec_dec_mode, SpeculativeDecodingMode):
        return
    if (spec_dec_mode.is_none() or spec_dec_mode == SpeculativeDecodingMode.AUTO
            or spec_dec_mode.is_save_hidden_states()):
        return
    mode_name = getattr(spec_config, "decoding_type",
                        None) or spec_dec_mode.name
    subject = (f"{context} does not support"
               if context else "Recurrent-state models do not support")
    if spec_dec_mode.use_one_engine():
        worker_cls = resolve_spec_worker_cls(
            spec_config,
            model_config,
            standalone_dspark_worker_cls=standalone_dspark_worker_cls,
        )
        if worker_cls is None or not worker_cls.commits_recurrent_base_state:
            worker_desc = (worker_cls.__name__
                           if worker_cls is not None else "this mode")
            raise UnsupportedError(
                f"{subject} speculative decoding mode {mode_name!r}: "
                f"{worker_desc} does not commit accepted recurrent state "
                "(missing BASE_STATE or tree leaf positions).")
        if worker_cls is MTPEagleDynamicTreeWorker:
            retained_draft_tokens = spec_config.max_total_draft_tokens
            if (supports_tree_spec_acceptance is False
                    and _is_effective_dynamic_tree(spec_config) and
                (retained_draft_tokens is None or retained_draft_tokens > 1)):
                raise UnsupportedError(
                    f"{subject} tree speculative decoding mode {mode_name!r}: "
                    f"{worker_cls.__name__} verifies a branching tree that "
                    "this recurrent verifier does not support.")
            return
        max_draft_len = spec_config.max_draft_len
        if (max_draft_len is not None
                and spec_config.tokens_per_gen_step != max_draft_len + 1):
            raise UnsupportedError(
                f"{subject} speculative decoding mode {mode_name!r}: target "
                f"verification requires {max_draft_len + 1} tokens per "
                f"generation step, got {spec_config.tokens_per_gen_step}.")
        return
    if spec_dec_mode not in supported_host_drafter_modes:
        raise UnsupportedError(
            f"{subject} host-drafter speculative decoding mode {mode_name!r}: "
            "accepted recurrent state is not committed for this mode.")


def get_spec_worker(
        spec_config,
        model_config,
        mapping,
        use_separate_draft_kv_cache: bool = False,
        key_exchange=None,
        spec_decode_fast_paths: bool = False,
        *,
        standalone_dspark_worker_cls: Optional[type[DSparkWorker]] = None):
    """The one-engine worker of spec_config. key_exchange: the TP key
    exchange (ll_exchange.TPKeyExchange) the linear Eagle3 / MTP-Eagle
    worker samples vocabulary-sharded logits with, or None.
    spec_decode_fast_paths: the model takes the one-engine speculative fast
    paths (SpecDecOneEngineForCausalLM.spec_decode_fast_paths).
    standalone_dspark_worker_cls: the target's worker for a standalone
    DSpark checkpoint. Other worker selections are unchanged."""
    worker_cls = resolve_spec_worker_cls(
        spec_config,
        model_config,
        standalone_dspark_worker_cls=standalone_dspark_worker_cls,
    )
    if worker_cls is None:
        return None
    if (worker_cls is standalone_dspark_worker_cls and model_config is not None
            and getattr(model_config, "get_num_mamba_layers", lambda: 0)() > 0):
        validate_recurrent_spec_config(
            spec_config,
            model_config=model_config,
            standalone_dspark_worker_cls=standalone_dspark_worker_cls,
        )
    if worker_cls is MTPWorker:
        return MTPWorker(spec_config,
                         model_config,
                         use_separate_draft_kv_cache,
                         mapping=mapping)
    if worker_cls is MTPEagleDynamicTreeWorker:
        return MTPEagleDynamicTreeWorker(spec_config,
                                         model_config,
                                         use_separate_draft_kv_cache,
                                         mapping=mapping)
    if worker_cls is MTPEagleWorker:
        return MTPEagleWorker(spec_config,
                              model_config,
                              use_separate_draft_kv_cache,
                              mapping=mapping,
                              key_exchange=key_exchange,
                              spec_decode_fast_paths=spec_decode_fast_paths)
    if worker_cls is Eagle3OneModelWorker:
        return Eagle3OneModelWorker(
            spec_config,
            mapping=mapping,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
            key_exchange=key_exchange,
            spec_decode_fast_paths=spec_decode_fast_paths)
    if issubclass(worker_cls, SAWorker):
        return SAWorker(spec_config, model_config, mapping)
    if (spec_config.spec_dec_mode.is_dspark()
            and spec_config.draft_is_embedded_in_target
            and spec_config.use_ancestral_draft_sampling):
        raise ValueError(
            "use_ancestral_draft_sampling=True is not supported with a "
            "drafter embedded in the target checkpoint.")
    return worker_cls(spec_config, mapping, use_separate_draft_kv_cache)


def get_num_extra_kv_tokens(spec_config):
    """
    Implementation detail for one model implementations of speculative decoding. Extra
    KV cache tokens are required.
    """
    if spec_config is None:
        return 0
    if getattr(spec_config, "_use_shared_kv_cache", False):
        return 0
    if spec_config.spec_dec_mode.use_one_engine():
        return spec_config.max_draft_len - 1
    return 0


def get_draft_block_width(spec_config, *, shift_label: bool = True) -> int:
    """Block width the worker drafting for ``spec_config`` appends per request.

    0 when that worker does not append a block to a paged draft KV cache.
    ``shift_label`` selects the checkpoint's slot convention for standalone DSpark.
    """
    if spec_config is None:
        return 0
    if spec_config.spec_dec_mode.is_dflash():
        return DFlashWorker.block_width_for(spec_config)
    if (spec_config.spec_dec_mode.is_dspark()
            and not spec_config.draft_is_embedded_in_target):
        return DSparkWorker.block_width_for(spec_config,
                                            shift_label=shift_label)
    return 0


def get_draft_request_manager(spec_config, resource_manager):
    """Only a separately registered one-engine draft cache owns request bookkeeping."""
    from ..pyexecutor.resource_manager import ResourceManagerType

    if spec_config is None or not spec_config.spec_dec_mode.use_one_engine():
        return None
    draft = resource_manager.get_resource_manager(
        ResourceManagerType.DRAFT_KV_CACHE_MANAGER)
    if draft is not None and draft is resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER):
        return None
    return draft


def get_draft_kv_for_metadata(spec_config, resource_manager):
    """Return a separate manager or a backend view with its own attention metadata."""
    from ..pyexecutor.resource_manager import ResourceManagerType

    if spec_config is None or not spec_config.spec_dec_mode.use_one_engine():
        return None
    draft = get_draft_request_manager(spec_config, resource_manager)
    if draft is not None:
        return draft
    target = resource_manager.get_resource_manager(
        ResourceManagerType.KV_CACHE_MANAGER)
    get_view = getattr(target, "get_draft_kv_cache_view", None)
    view = get_view() if get_view is not None else None
    return None if view is target else view


def update_spec_config_from_model_config(spec_config,
                                         model_config,
                                         target_model_cls=None):
    from tensorrt_llm.llmapi.llm_args import (MTPDecodingConfig,
                                              _MTPDraftCheckpointType)

    from ..models.modeling_utils import (resolve_allows_separate_draft_kv_cache,
                                         resolve_language_model_config,
                                         resolve_num_mtp_layers)
    if not isinstance(spec_config, MTPDecodingConfig):
        return

    architectures = getattr(model_config, "architectures", None) or ()
    if (architectures
            and architectures[0] in _GEMMA4_SHARED_KV_TARGET_ARCHITECTURES):
        spec_config._use_shared_kv_cache = (
            spec_config.spec_dec_mode.is_mtp_eagle_one_model())
    if not resolve_allows_separate_draft_kv_cache(model_config,
                                                  target_model_cls):
        spec_config._allow_separate_draft_kv_cache = False

    # The target implementation owns the contract for its MTP drafter. Some one-model MTP
    # implementations construct `MTPForCausalLM` from the target config, and optionally load a
    # head replacement checkpoint (e.g. NemotronH).
    # Other implementations advertise an external assistant architecture, which must be
    # constructed from the assistant's own config.
    checkpoint_type = spec_config._mtp_draft_checkpoint_type
    if spec_config.speculative_model is None:
        checkpoint_type = _MTPDraftCheckpointType.TARGET
    elif checkpoint_type != _MTPDraftCheckpointType.TARGET:
        if target_model_cls is not None:
            checkpoint_type = (
                _MTPDraftCheckpointType.EXTERNAL_DRAFT_MODEL if getattr(
                    target_model_cls, "build_mtp_draft_model_from_config",
                    False) else _MTPDraftCheckpointType.HEAD_REPLACEMENT)
        elif checkpoint_type == _MTPDraftCheckpointType.UNRESOLVED:
            checkpoint_type = _MTPDraftCheckpointType.HEAD_REPLACEMENT
    spec_config._mtp_draft_checkpoint_type = checkpoint_type

    model_config = resolve_language_model_config(model_config, target_model_cls)

    # When MTP heads live in a separate checkpoint, prefer that checkpoint's
    # layer count / pattern over the target model's (which may have no MTP or
    # an older embedded MTP head that will be overridden at weight load).
    draft_nextn = None
    if uses_mtp_head_checkpoint(spec_config):
        draft_nextn = _merge_mtp_fields_from_speculative_model(
            spec_config, model_config)

    # Resolve the physical MTP layer count to select EAGLE vs vanilla MTP.
    # A model declaration answers first, and the config fields apply when it
    # returns None (`num_nextn_predict_layers` for DeepSeek-style configs,
    # `mtp_num_hidden_layers` for Qwen3Next-style configs). Fall back to 1 when
    # neither field is present.
    if draft_nextn is not None:
        num_nextn_predict_layers = draft_nextn
    else:
        num_nextn_predict_layers = resolve_num_mtp_layers(
            model_config, target_model_cls)
        if num_nextn_predict_layers is None:
            num_nextn_predict_layers = getattr(model_config,
                                               "num_nextn_predict_layers", None)
        if num_nextn_predict_layers is None:
            num_nextn_predict_layers = getattr(model_config,
                                               "mtp_num_hidden_layers", None)
        if num_nextn_predict_layers is None:
            num_nextn_predict_layers = 1
    if (draft_nextn is None and num_nextn_predict_layers == 0
            and spec_config.uses_replacement_heads):
        # A target without embedded MTP does not declare the replacement's count.
        # Resolve the shared head before selecting the mode and draft length.
        num_nextn_predict_layers = 1
        _set_pretrained_config_attr(model_config, "num_nextn_predict_layers", 1)
    if spec_config.uses_replacement_heads and num_nextn_predict_layers <= 0:
        raise ValueError(
            "A replacement MTP checkpoint must contain at least one head")
    spec_config.num_nextn_predict_layers = num_nextn_predict_layers
    is_vanilla = spec_config.spec_dec_mode.is_mtp_vanilla()

    # Resolve max_draft_len when the user didn't set it:
    #   vanilla MTP -> use all checkpoint MTP heads
    #   MTP-Eagle   -> replay the single head once
    if spec_config.max_draft_len is None:
        spec_config.max_draft_len = (spec_config.num_nextn_predict_layers
                                     if is_vanilla else 1)
    elif is_vanilla and spec_config.max_draft_len != spec_config.num_nextn_predict_layers:
        effective_draft_len = min(spec_config.max_draft_len,
                                  spec_config.num_nextn_predict_layers)
        logger.warning(
            f"MTP: max_draft_len ({spec_config.max_draft_len}) does not match "
            f"num_nextn_predict_layers ({spec_config.num_nextn_predict_layers}); "
            f"using max_draft_len={effective_draft_len} draft tokens.")
        spec_config.max_draft_len = effective_draft_len

    if not spec_config.use_dynamic_tree:
        spec_config.max_total_draft_tokens = spec_config.max_draft_len


def update_spec_config_from_loaded_model(spec_config, model) -> None:
    """Populate spec config fields from loaded target and draft model configs."""
    from ..models.modeling_utils import model_class_of

    update_spec_config_from_model_config(spec_config, model.config,
                                         model_class_of(model))
    draft_config = getattr(model, 'draft_config', None)
    if draft_config is not None:
        update_spec_config_from_draft_model_config(
            spec_config, draft_config.pretrained_config)


@dataclass
class SpecDecodingTensor:
    """
    Container for speculative decoding tensor parameters.

    Attributes:
        position_offsets: Position offsets for speculative decoding
        packed_mask: Packed attention mask for speculative decoding
        generation_lengths: Optional generation lengths for speculative decoding
    """
    position_offsets: torch.Tensor
    packed_mask: torch.Tensor
    generation_lengths: Optional[torch.Tensor] = None


def get_draft_len_for_batch_size(draft_len_schedule: Dict[int, int],
                                 batch_size: int, max_draft_len: int) -> int:
    """
    Get the appropriate draft length for the given batch size using binary search.

    This is a standalone function that can be used by both drafters (e.g. NGram)
    and the model engine / spec workers (one-model path).

    New semantics: Keys represent specific batch sizes (transition points).
    Values represent draft_len to use for batch sizes UP TO that key.

    Args:
        draft_len_schedule: Mapping from batch size thresholds to draft lengths.
                            Example: {4: 4, 8: 2, 32: 1} means:
                            - batch size 1-4:   use draft_len=4 (up to key 4)
                            - batch size 5-8:   use draft_len=2 (up to key 8)
                            - batch size 9-32:  use draft_len=1 (up to key 32)
                            - batch size 33+:   use draft_len=0 (speculation disabled, implicit)
        batch_size: Current batch size.
        max_draft_len: Maximum draft length to use if no schedule is provided.

    Returns:
        The draft length to use for this batch size.
    """
    if draft_len_schedule is None:
        return max_draft_len

    # Binary search to find the first threshold >= batch_size
    # draft_len_schedule is already sorted by config validator
    schedule_batch_sizes = list(draft_len_schedule.keys())

    # bisect_left finds where to insert batch_size to keep list sorted
    # This gives us the index of the first key >= batch_size
    idx = bisect_left(schedule_batch_sizes, batch_size)

    if idx < len(schedule_batch_sizes):
        return draft_len_schedule[schedule_batch_sizes[idx]]

    # batch_size > all batch sizes in draft_len_schedule: speculation disabled (implicit)
    return 0


def get_static_draft_len(spec_config: Optional["DecodingBaseConfig"]) -> int:
    """Return logical K for linear modes or total tree tokens for tree modes.

    This selects the static maximum without applying a batch-size schedule.
    PARD's physical buffer width is derived separately.
    """
    if spec_config is None:
        return 0
    if spec_config.is_linear_tree:
        return spec_config.max_draft_len
    return spec_config.tokens_per_gen_step - 1


def resolve_draft_len(spec_config: Optional["DecodingBaseConfig"],
                      scheduled_batch: "ScheduledRequests",
                      *,
                      max_draft_len: int,
                      static_draft_len: int,
                      draft_len: Optional[int] = None,
                      speculation_permanently_disabled: bool = False) -> int:
    """Synchronize this batch's draft buffers and return its draft length.

    Dynamic and explicit lengths pad or truncate generation-request buffers to
    a uniform width, as required by CUDA graph replay and the attention kernel.
    Static decoding preserves the drafter's proposals instead.
    """
    if speculation_permanently_disabled:
        for request in scheduled_batch.generation_requests:
            request.py_draft_tokens = []
        return 0

    if draft_len is None:
        if (spec_config is not None
                and spec_config.draft_len_schedule is not None
                and spec_config.spec_dec_mode.support_dynamic_draft_len()):
            draft_len = get_draft_len_for_batch_size(
                spec_config.draft_len_schedule, scheduled_batch.batch_size,
                max_draft_len)
        else:
            # Static decoding preserves the proposals produced by the drafter,
            # including requests intentionally entering with no draft tokens.
            return static_draft_len

    draft_buffer_pad = 0  # Buffer sentinel, not PARD mask_token_id.
    rejection_on = getattr(spec_config, "use_rejection_sampling", False)
    for request in scheduled_batch.generation_requests:
        current_num_draft_tokens = len(request.py_draft_tokens)
        # A generation request without a prior proposal has no draft-probability
        # scatter. Preserve that fact before padding so input preparation can
        # populate the one-hot placeholder instead of reading a stale row.
        request.py_needs_onehot_draft_probs |= (rejection_on and
                                                current_num_draft_tokens == 0)
        if spec_config is not None and spec_config.spec_dec_mode.is_pard():
            # PARD carries K proposals followed by K-1 placeholders.
            buffer_width = spec_config.get_runtime_tokens_per_gen_step(
                draft_len) - 1
            current_draft_len = ((current_num_draft_tokens + 1) //
                                 2 if current_num_draft_tokens > 0 else 0)
            draft_tokens = request.py_draft_tokens[:min(current_draft_len,
                                                        draft_len)]
            draft_tokens.extend([draft_buffer_pad] *
                                (draft_len - len(draft_tokens)))
            request.py_draft_tokens = draft_tokens + [draft_buffer_pad] * (
                buffer_width - len(draft_tokens))
        elif current_num_draft_tokens < draft_len:
            request.py_draft_tokens.extend(
                [draft_buffer_pad] * (draft_len - current_num_draft_tokens))
        elif current_num_draft_tokens > draft_len:
            request.py_draft_tokens = request.py_draft_tokens[:draft_len]

    return draft_len


def update_draft_len(model_engine: "ModelEngine",
                     scheduled_batch: "ScheduledRequests",
                     *,
                     draft_len: Optional[int] = None,
                     speculation_permanently_disabled: bool = False) -> int:
    """Synchronize this batch's draft buffers and return its draft length.

    Normal iterations must call this before ``prepare_resources`` so KV cache
    allocation uses the selected draft length.
    """
    return resolve_draft_len(
        model_engine.spec_config,
        scheduled_batch,
        max_draft_len=model_engine.max_draft_len,
        static_draft_len=get_static_draft_len(model_engine.spec_config),
        draft_len=draft_len,
        speculation_permanently_disabled=speculation_permanently_disabled)
