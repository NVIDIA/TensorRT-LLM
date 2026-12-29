# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the Kimi K3.1 targets read off a standalone DSpark drafter's ``config.json`` before they build it.

The K3.1 DSpark drafter is a GQA drafter (per-head Q, K and V, no MLA latent) that decodes its block with one causal
sliding window over all its layers, and declares the DSpark heads. Its ``config.json`` comes in two layouts:

* the speculators layout (``speculators_model_type: dspark``): the backbone nested under
  ``transformer_layer_config``, the head switches at the top level;
* the flat layout: the backbone at the top level, the head switches at the top level or under ``dspark_config`` /
  ``dflash_config``.

The engine's config loader flattens the speculators layout for the drafter's ``ModelConfig`` and drops its sliding
window on the way, so the window and its causality are read here from the file as it ships. Routing, the KV cache
manager's draft window and the drafter's constructor read them through this module, so they agree. It imports
nothing heavier than ``json``: routing reads it without building a model.

The family serves the drafter with two context layouts. A disaggregated context server and its generation server
must use the same layout:

* the family's drafter (``ops/spec/dspark_drafter``) keeps one ``[K | V]`` row per token and layer. The general
  target and the Helix perf target build it.
* the engine's GQA drafter keeps K / V planes. The ``tep`` and ``dep`` perf targets build it.

``ENV_DSPARK_CONTEXT_ROWS`` asks a ``tep`` perf context server for the rows (:func:`dspark_context_rows_server`).
``DSPARK_CONTEXT_LAYOUT_HINT`` is the advice that a registration between servers of different layouts gets.
"""

from __future__ import annotations

import functools
import json
import os
from typing import TYPE_CHECKING, Any, Mapping, Optional

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

#: Head switches a DSpark drafter spells more than one way.
_HEAD_KEY_ALIASES = {"use_confidence_head": ("use_confidence_head", "enable_confidence_head")}

#: Opt-in switch for a disaggregated context server of the sm_103 MXFP4 ``tep`` perf target. Default: unset (off).
#: When off, the server builds the engine's GQA drafter and stores K / V planes. A ``tep`` or ``dep`` generation server
#: reads them. Set it to 1 when the generation server runs the general or the Helix target. The server then builds
#: the family's drafter, context only, and stores the rows that those targets read. The switch exists because each
#: server routes on its own and cannot see the target of its peer. Generation and aggregated servers ignore it.
#: A context server refuses a value other than 0 or 1.
#: Routing refuses it on a context server of another perf target.
ENV_DSPARK_CONTEXT_ROWS = "TRTLLM_K31_DSPARK_CONTEXT_ROWS"

#: What a generation server on the family's drafter logs at load: the context server it can register with.
DSPARK_GENERATION_CONTEXT_NOTE = (
    "K3.1 DSpark: this generation server reads the drafter's context as one [K | V] row per token and layer, so "
    "its context server must store those rows: the general target does, and an MXFP4 tep perf context server does "
    f"with {ENV_DSPARK_CONTEXT_ROWS}=1 (without it that server keeps K / V planes and registration is refused)"
)

#: What a disaggregated registration is told when the peers hold the DSpark drafter's layers under different roles.
DSPARK_CONTEXT_LAYOUT_HINT = (
    "The Kimi K3.1 DSpark drafter's context has two layouts, and both servers must hold the same one: one "
    "[K | V] row per token and layer (role key: the general and the Helix targets, and an MXFP4 tep perf context "
    f"server with {ENV_DSPARK_CONTEXT_ROWS}=1), or K / V planes (roles key and value: the tep and dep perf "
    f"targets). Set {ENV_DSPARK_CONTEXT_ROWS}=1 on an MXFP4 tep perf context server whose generation server runs "
    "the general or the Helix target, and leave it unset when the generation server runs a tep or dep perf "
    "target. A dep or NVFP4 perf context server cannot store the rows: use an MXFP4 tep context server, or run "
    "the generation server on a tep or dep perf target"
)


def is_standalone_dspark(spec_config: Any) -> bool:
    """Whether ``spec_config`` is one-engine DSpark with a separately shipped drafter."""
    if spec_config is None:
        return False
    mode = spec_config.spec_dec_mode
    return (
        mode.is_dspark()
        and mode.use_one_engine()
        and not bool(getattr(spec_config, "draft_is_embedded_in_target", False))
    )


def dspark_context_rows_requested(env_overrides: Optional[Mapping[str, str]] = None) -> bool:
    """Whether ``ENV_DSPARK_CONTEXT_ROWS`` is set to 1. ``env_overrides`` take precedence over the environment.

    The caller checks the server's role, because only a context server honors the switch
    (:func:`dspark_context_rows_server`).

    Raises:
        ValueError: when the value is not empty, 0 or 1.
    """
    value = (env_overrides or {}).get(
        ENV_DSPARK_CONTEXT_ROWS, os.environ.get(ENV_DSPARK_CONTEXT_ROWS, "0")
    )
    value = str(value).strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"{ENV_DSPARK_CONTEXT_ROWS} must be 0 or 1, got {value!r}")
    return value == "1"


def dspark_context_rows_server(llm_args: Optional["TorchLlmArgs"] = None) -> bool:
    """Whether this server is a disaggregated context server that stores the family drafter's rows.

    The role is resolved as the runtime resolves it (``configured_disagg_role``). Thus ``context``, ``CONTEXT`` and
    ``ctx0`` all name a context server. Routing passes its arguments, whose ``env_overrides`` take precedence over
    the environment. A target passes None: the workers applied those overrides to the environment before the build.
    """
    from tensorrt_llm._torch.pyexecutor.config_utils import configured_disagg_role

    overrides = getattr(llm_args, "env_overrides", None)
    return configured_disagg_role(llm_args) == "context" and dspark_context_rows_requested(
        overrides
    )


@functools.lru_cache(maxsize=8)
def _read_config(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dspark_checkpoint_config(checkpoint: Any) -> Optional[dict]:
    """The drafter checkpoint's ``config.json`` as it ships, or None when it is not a readable local file."""
    if checkpoint is None:
        return None
    return _read_config(os.path.join(str(checkpoint), "config.json"))


def dspark_backbone_config(raw: dict) -> dict:
    """The backbone fields of a drafter ``config.json``: ``transformer_layer_config`` of the speculators layout,
    the file itself otherwise."""
    nested = raw.get("transformer_layer_config")
    if raw.get("speculators_model_type") == "dspark" and isinstance(nested, dict):
        return nested
    return raw


def dspark_head_setting(raw: dict, key: str) -> Any:
    """One DSpark head switch of a drafter ``config.json``, in the order the engine resolves it (``dspark_config``,
    ``dflash_config``, ``dspark_<key>``, ``<key>``, for each spelling of ``key``); None where it is declared nowhere."""
    for name in _HEAD_KEY_ALIASES.get(key, (key,)):
        for value in (
            (raw.get("dspark_config") or {}).get(name),
            (raw.get("dflash_config") or {}).get(name),
            raw.get(f"dspark_{name}"),
            raw.get(name),
        ):
            if value is not None:
                return value
    return None


def _declared_causal(raw: dict, backbone: dict) -> Optional[bool]:
    """Whether the config states its window is causal: ``is_causal``, else the speculators spelling
    ``sliding_window_non_causal``; None when it states neither."""
    for source in (raw, backbone):
        if source.get("is_causal") is not None:
            return bool(source["is_causal"])
    for source in (raw, backbone):
        if source.get("sliding_window_non_causal") is not None:
            return not bool(source["sliding_window_non_causal"])
    return None


def _window_field(raw: dict, key: str) -> Any:
    """A sliding-window field of a drafter ``config.json``: the backbone's, else the top level's."""
    value = dspark_backbone_config(raw).get(key)
    return raw.get(key) if value is None else value


def dspark_window_mismatch(raw: dict) -> Optional[str]:
    """Why the drafter does not decode with one causal sliding window over all its layers, or None.

    The targets keep a window of the drafter's context per request (the context ring, the draft pages of the
    unified draft cache), so every layer must be a ``sliding_attention`` layer of one ``sliding_window``, and the
    config must state that the window is causal (a non-causal window also reads the block rows after the query).
    """
    backbone = dspark_backbone_config(raw)
    window = _window_field(raw, "sliding_window")
    layer_types = _window_field(raw, "layer_types") or []
    use_sliding_window = _window_field(raw, "use_sliding_window")
    if (
        use_sliding_window is False
        or type(window) is not int
        or window <= 0
        or not layer_types
        or any(layer_type != "sliding_attention" for layer_type in layer_types)
    ):
        return (
            "the Kimi K3.1 DSpark drafter decodes with one sliding window over all its layers: every layer a "
            f"sliding_attention layer of one sliding_window; got sliding_window={window!r}, "
            f"use_sliding_window={use_sliding_window!r}, layer_types={layer_types!r}"
        )
    causal = _declared_causal(raw, backbone)
    if causal is not True:
        return (
            "the Kimi K3.1 DSpark drafter's window attention is causal, and the drafter's config must say so "
            "(is_causal: true or sliding_window_non_causal: false); got "
            f"is_causal={raw.get('is_causal')!r}, "
            f"sliding_window_non_causal={raw.get('sliding_window_non_causal')!r}"
        )
    return None


def dspark_sliding_window(raw: dict) -> int:
    """The drafter's attention window in positions, the query's own included.

    Raises:
        ValueError: the drafter does not decode with one causal sliding window (:func:`dspark_window_mismatch`).
    """
    mismatch = dspark_window_mismatch(raw)
    if mismatch is not None:
        raise ValueError(mismatch)
    return int(_window_field(raw, "sliding_window"))


def dspark_draft_window(spec_config: Any) -> Optional[int]:
    """The sliding window of the standalone DSpark drafter ``spec_config`` names: the window the KV cache manager
    keeps of the drafter's context. None for any other speculative config, or a drafter that is not a local
    directory.

    Raises:
        ValueError: the drafter does not decode with one causal sliding window.
    """
    if not is_standalone_dspark(spec_config):
        return None
    raw = dspark_checkpoint_config(getattr(spec_config, "speculative_model", None))
    if raw is None:
        return None
    return dspark_sliding_window(raw)


def dspark_drafter_mismatch(raw: dict) -> Optional[str]:
    """Why the Kimi K3.1 targets do not build this DSpark drafter, or None: the first check that fails.

    They build a GQA drafter on a Qwen3 backbone (per-head RMSNorm of Q and K, plain RoPE, no attention bias) with
    the vanilla Markov head or none, decoding with one causal sliding window.
    """
    backbone = dspark_backbone_config(raw)
    if backbone.get("kv_lora_rank") and backbone.get("qk_rope_head_dim"):
        return (
            "the Kimi K3.1 targets build the GQA DSpark drafter; this drafter is MLA-shaped (kv_lora_rank and "
            "qk_rope_head_dim)"
        )
    model_type = backbone.get("model_type")
    if model_type != "qwen3":
        return f"the Kimi K3.1 DSpark drafter is a Qwen3 backbone (model_type 'qwen3'), got {model_type!r}"
    if backbone.get("attention_bias"):
        return "the Kimi K3.1 DSpark drafter's attention projections have no bias (attention_bias false)"
    rope = backbone.get("rope_parameters") or backbone.get("rope_scaling") or {}
    rope_type = rope.get("rope_type") or rope.get("type") or "default"
    if rope_type != "default":
        return f"the Kimi K3.1 DSpark drafter rotates with plain RoPE, got rope_type {rope_type!r}"
    for field in ("hidden_size", "num_attention_heads", "num_key_value_heads", "num_hidden_layers"):
        if type(backbone.get(field)) is not int or backbone[field] <= 0:
            return f"the DSpark drafter's config declares no {field}"
    heads, kv_heads = backbone["num_attention_heads"], backbone["num_key_value_heads"]
    if heads % kv_heads:
        return f"the DSpark drafter's {heads} query heads do not group over its {kv_heads} KV heads"
    markov_rank = int(dspark_head_setting(raw, "markov_rank") or 0)
    head_type = str(dspark_head_setting(raw, "markov_head_type") or "vanilla").lower()
    if markov_rank > 0 and head_type != "vanilla":
        return f"the Kimi K3.1 DSpark drafter runs the vanilla Markov head, got markov_head_type {head_type!r}"
    return dspark_window_mismatch(raw)


__all__ = [
    "DSPARK_CONTEXT_LAYOUT_HINT",
    "DSPARK_GENERATION_CONTEXT_NOTE",
    "ENV_DSPARK_CONTEXT_ROWS",
    "dspark_backbone_config",
    "dspark_checkpoint_config",
    "dspark_context_rows_requested",
    "dspark_context_rows_server",
    "dspark_draft_window",
    "dspark_drafter_mismatch",
    "dspark_head_setting",
    "dspark_sliding_window",
    "dspark_window_mismatch",
    "is_standalone_dspark",
]
