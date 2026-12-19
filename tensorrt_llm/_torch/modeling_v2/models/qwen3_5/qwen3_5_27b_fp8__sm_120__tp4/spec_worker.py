# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-model MTP-Eagle wiring of the target."""

from __future__ import annotations

from tensorrt_llm._torch.speculative import get_spec_worker, should_use_separate_draft_kv_cache


def make_spec_worker(spec_config, model_config, mapping):
    """The engine's MTP-Eagle one-model worker for `spec_config`; routing admits only that mode."""
    assert spec_config.spec_dec_mode.is_mtp_eagle_one_model(), spec_config.spec_dec_mode
    worker = get_spec_worker(
        spec_config,
        model_config,
        mapping,
        use_separate_draft_kv_cache=should_use_separate_draft_kv_cache(spec_config),
    )
    assert worker is not None, (
        f"the engine resolved no spec worker for {spec_config.spec_dec_mode!r}"
    )
    return worker
