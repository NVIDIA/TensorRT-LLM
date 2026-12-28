# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP4 communication decisions shared by the target and the MTP head."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, NamedTuple

from tensorrt_llm._torch.speculative.interface import DISABLE_DRAFT_ROW_PICK_ENV_VAR

from ..adp_moe_config import compact_moe_enabled, compact_moe_forced, selected_moe_backend

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig


class ExchangePolicy(NamedTuple):
    compact: bool
    required: bool
    pick_rows: bool


_POLICY = "nemotron_h_dep4_exchange"


def _configured_policy(config: ModelConfig) -> ExchangePolicy:
    compact = compact_moe_enabled(selected_moe_backend(config))
    # Off by default. Enable to reduce the MTP MoE payload after writing all
    # attention rows. The worker-wide disable switch takes precedence.
    pick = (
        os.environ.get("TRTLLM_ULTRA_MTP_ROW_PICK", "0") == "1"
        and os.environ.get(DISABLE_DRAFT_ROW_PICK_ENV_VAR, "0") != "1"
    )
    return ExchangePolicy(compact, compact and compact_moe_forced(), pick)


def freeze_exchange_policy(config: ModelConfig) -> ExchangePolicy:
    """Include the settings that change collective participation in rank agreement."""
    policy = _configured_policy(config)
    if config.spec_config is None:
        policy = policy._replace(pick_rows=False)
    config.extra_attrs[_POLICY] = policy
    return policy


def exchange_policy(config: ModelConfig) -> ExchangePolicy:
    """One-engine drafters share the target's resolved extra attributes."""
    policy = getattr(config, "extra_attrs", {}).get(_POLICY)
    return policy if policy is not None else _configured_policy(config)
