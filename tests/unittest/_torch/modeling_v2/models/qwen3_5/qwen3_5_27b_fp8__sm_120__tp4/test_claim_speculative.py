# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`check_speculative`: which speculation the Qwen3.6-27B-FP8 / sm_120 / tp4 target admits."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.claim import (
    MAX_SPECULATIVE_BATCH,
    check_speculative,
)

pytestmark = pytest.mark.cpu_only


def _spec(kind, draft_len=3, backend="VANILLA", dynamic_tree=False):
    mode = SimpleNamespace(
        name=kind,
        is_mtp_eagle_one_model=lambda: kind == "MTP_EAGLE_ONEMODEL",
        is_dflash=lambda: kind == "DFLASH",
    )
    return SimpleNamespace(
        spec_dec_mode=mode,
        max_draft_len=draft_len,
        attention_backend=backend,
        use_dynamic_tree=dynamic_tree,
    )


def test_no_speculation():
    check_speculative(None)


@pytest.mark.parametrize("kind", ["MTP_EAGLE_ONEMODEL", "DFLASH"])
@pytest.mark.parametrize("draft_len", [1, 3, 7])
def test_admitted(kind, draft_len):
    check_speculative(_spec(kind, draft_len))


@pytest.mark.parametrize("kind", ["MTP_EAGLE_ONEMODEL", "DFLASH"])
@pytest.mark.parametrize("draft_len", [0, None, 8])
def test_draft_length_out_of_range(kind, draft_len):
    with pytest.raises(NoTarget, match="max_draft_len"):
        check_speculative(_spec(kind, draft_len))


def test_other_mode_declined():
    with pytest.raises(NoTarget, match="EAGLE3"):
        check_speculative(_spec("EAGLE3", 3))


def test_dflash_backend_admitted():
    check_speculative(_spec("DFLASH", 7, "VANILLA"))


@pytest.mark.parametrize("backend", ["TRTLLM", "FA4"])
def test_dflash_backend_declined(backend):
    with pytest.raises(NoTarget, match="attention_backend"):
        check_speculative(_spec("DFLASH", 7, backend))


def test_dynamic_tree_declined():
    with pytest.raises(NoTarget, match="dynamic draft tree"):
        check_speculative(_spec("MTP_EAGLE_ONEMODEL", 3, dynamic_tree=True))


@pytest.mark.parametrize("kind", ["MTP_EAGLE_ONEMODEL", "DFLASH"])
def test_batch_limit(kind):
    check_speculative(_spec(kind), MAX_SPECULATIVE_BATCH)
    with pytest.raises(NoTarget, match="15 requests"):
        check_speculative(_spec(kind), MAX_SPECULATIVE_BATCH + 1)
    check_speculative(None, 4096)  # no speculation: no limit


def test_batch_limit_matches_the_cache_manager_threshold():
    from tensorrt_llm._torch.modules.fla.cached_replay import CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE

    assert MAX_SPECULATIVE_BATCH + 1 == CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE
