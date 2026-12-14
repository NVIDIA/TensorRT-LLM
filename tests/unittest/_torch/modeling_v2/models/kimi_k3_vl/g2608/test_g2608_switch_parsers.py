# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two opt-in switches the Kimi K3 Helix16 target reads next to its engine switch parse like this
tree's: only ``"1"`` turns them on. Block verification is the same switch, with the same parser, as
for this tree's own samplers; the shared-noise draft reads like this tree's DSpark switches."""

import pytest

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kernels.k3r_spec import vocab_parallel_verify
from tensorrt_llm._torch.speculative import fast_block_verification, shared_noise_draft

VALUES = [None, "", "0", "1", "true", "True", "yes", "2", " 1"]


def _set(monkeypatch, name, value):
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("value", VALUES)
def test_block_verification_switch_is_this_trees(monkeypatch, value):
    _set(monkeypatch, "TLLM_SPEC_BLOCK_VERIFY", value)
    expected = value == "1"
    assert fast_block_verification.block_verify_enabled() is expected
    assert vocab_parallel_verify.block_verify_enabled() is expected
    assert vocab_parallel_verify.ENV_BLOCK_VERIFY == fast_block_verification.BLOCK_VERIFY_ENV_VAR


@pytest.mark.parametrize("value", VALUES)
def test_shared_noise_draft_switch_reads_like_this_trees_dspark_switches(monkeypatch, value):
    _set(monkeypatch, shared_noise_draft.ENV_SHARED_NOISE_DRAFT, value)
    assert shared_noise_draft.ENV_SHARED_NOISE_DRAFT == "TLLM_DSPARK_SHARED_NOISE_DRAFT"
    assert shared_noise_draft.shared_noise_draft_enabled() is (value == "1")
