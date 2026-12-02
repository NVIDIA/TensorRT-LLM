# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration interpretation shared by the MiniMax-M3 and MiniMax-M3.1-Flash targets."""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Dict, List

from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig


def _is_vl_config(pretrained_config: PretrainedConfig) -> bool:
    model_type = getattr(pretrained_config, "model_type", None)
    if model_type == "minimax_m3_vl":
        return True
    if model_type == "minimax_m3":
        return False
    return any(
        "ForConditionalGeneration" in a
        for a in (getattr(pretrained_config, "architectures", None) or [])
    )


def _text_model_config(model_config: ModelConfig) -> ModelConfig:
    """The model config with the language model's ``text_config`` as its pretrained config.

    The checkpoint declares the vision-language wrapper; its ``text_config`` arrives as a plain dict (no typed
    sub-config is registered), so it is materialized into a ``PretrainedConfig`` with the wrapper's dtype and
    embedding tie carried over. A text config is returned unchanged.
    """
    if not _is_vl_config(model_config.pretrained_config):
        return model_config
    cfg = copy.deepcopy(model_config)
    text = getattr(cfg.pretrained_config, "text_config", None)
    if text is None:
        raise ValueError("MiniMax-M3 VL config has no `text_config`")
    if isinstance(text, dict):
        out = PretrainedConfig()
        for k, v in text.items():
            setattr(out, k, v)
        text = out
    if (
        getattr(text, "torch_dtype", None) is None
        and getattr(cfg.pretrained_config, "torch_dtype", None) is not None
    ):
        text.torch_dtype = cfg.pretrained_config.torch_dtype
    if (
        getattr(text, "tie_word_embeddings", None) is None
        and getattr(cfg.pretrained_config, "tie_word_embeddings", None) is not None
    ):
        text.tie_word_embeddings = cfg.pretrained_config.tie_word_embeddings
    return dataclasses.replace(cfg, pretrained_config=text)


def _wrap_dict_as_config(d: Dict[str, Any]) -> PretrainedConfig:
    """Wrap a plain ``dict`` text_config as a ``PretrainedConfig`` instance.

    ``AutoConfig.from_pretrained`` on the M3 checkpoint returns the VL
    config, but the nested ``text_config`` arrives as a raw ``dict``
    because the M3 ``configuration_minimax_m3_vl.py`` does not register a
    typed ``text_config_class``. The rest of this module expects attribute
    access (``cfg.num_hidden_layers``), so we materialise a
    ``PretrainedConfig`` and copy every key onto it.
    """
    out = PretrainedConfig()
    for k, v in d.items():
        setattr(out, k, v)
    return out


def get_text_config(pretrained_config: PretrainedConfig) -> PretrainedConfig:
    """Extract the language-model text config from a possibly-VL config.

    Returns the text config unchanged when ``pretrained_config`` is
    already a text config; raises if a VL config is missing
    ``text_config``. When the VL wrapper stores ``text_config`` as a
    plain ``dict`` (the M3 checkpoint case), it is materialised into a
    ``PretrainedConfig`` so downstream attribute access works.
    """
    if not _is_vl_config(pretrained_config):
        return pretrained_config
    text_config = getattr(pretrained_config, "text_config", None)
    if text_config is None:
        raise ValueError(
            "MiniMax-M3 VL config has no `text_config`; expected the text "
            "language model under config.text_config"
        )
    if isinstance(text_config, dict):
        text_config = _wrap_dict_as_config(text_config)
    # Propagate fields that some loaders expect on the text config.
    if (
        getattr(text_config, "torch_dtype", None) is None
        and getattr(pretrained_config, "torch_dtype", None) is not None
    ):
        text_config.torch_dtype = pretrained_config.torch_dtype
    if (
        getattr(text_config, "tie_word_embeddings", None) is None
        and getattr(pretrained_config, "tie_word_embeddings", None) is not None
    ):
        text_config.tie_word_embeddings = pretrained_config.tie_word_embeddings
    return text_config


def get_text_model_config(
    model_config: ModelConfig,
) -> ModelConfig:
    """Return a ``ModelConfig`` whose pretrained_config is the M3 text config."""
    cfg = copy.deepcopy(model_config)
    text_cfg = get_text_config(cfg.pretrained_config)
    cfg = dataclasses.replace(cfg, pretrained_config=text_cfg)
    return cfg


def _sparse_layer_ids(cfg: PretrainedConfig) -> List[int]:
    freq = cfg.sparse_attention_config["sparse_attention_freq"]
    return [i for i, f in enumerate(freq) if int(f) != 0]


def _moe_layer_ids(cfg: PretrainedConfig) -> List[int]:
    freq = getattr(cfg, "moe_layer_freq", None)
    if freq is None:
        return list(range(cfg.num_hidden_layers))
    return [i for i, f in enumerate(freq) if int(f) != 0]
