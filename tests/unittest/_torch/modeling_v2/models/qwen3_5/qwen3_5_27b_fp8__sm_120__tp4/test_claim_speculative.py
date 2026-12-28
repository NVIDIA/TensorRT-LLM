# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`check_speculative`: which speculation the Qwen3.6-27B-FP8 / sm_120 / tp4 target admits."""

import json
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.claim import (
    MAX_SPECULATIVE_BATCH,
    check_speculative,
)

pytestmark = pytest.mark.cpu_only


def _spec(kind, draft_len=3, backend="VANILLA", dynamic_tree=False, **extra):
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
        **extra,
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


@pytest.mark.parametrize("kind", ["MTP_EAGLE_ONEMODEL", "DFLASH"])
@pytest.mark.parametrize(
    "extra",
    [
        dict(draft_len_schedule={4: 3, 8: 1}),
        dict(draft_len_schedule={16: 3}),
        dict(acceptance_rate_window_size=16, acceptance_rate_threshold=0.5),
        dict(acceptance_rate_window_size=16, acceptance_rate_threshold=0.0),
    ],
    ids=["schedule", "schedule-never-shortens", "cutoff", "cutoff-zero-threshold"],
)
def test_run_time_draft_length_declined(kind, extra):
    with pytest.raises(NoTarget, match="draft_len_schedule.*acceptance_rate"):
        check_speculative(_spec(kind, **extra), 8)


@pytest.mark.parametrize("kind", ["MTP_EAGLE_ONEMODEL", "DFLASH"])
@pytest.mark.parametrize(
    "extra",
    [
        dict(draft_len_schedule=None, acceptance_rate_window_size=None),
        dict(acceptance_rate_threshold=0.5),  # a threshold without a window sets no cutoff
        dict(acceptance_rate_window_size=16),
    ],
    ids=["unset", "threshold-only", "window-only"],
)
def test_fixed_draft_length_admitted(kind, extra):
    check_speculative(_spec(kind, **extra))


def test_gdn_replay_off_declined_with_speculation_only(monkeypatch):
    monkeypatch.setenv("TRTLLM_USE_GDN_REPLAY", "0")
    check_speculative(None)
    for kind in ("MTP_EAGLE_ONEMODEL", "DFLASH"):
        with pytest.raises(NoTarget, match="TRTLLM_USE_GDN_REPLAY=0"):
            check_speculative(_spec(kind))
    monkeypatch.delenv("TRTLLM_USE_GDN_REPLAY")
    check_speculative(_spec("MTP_EAGLE_ONEMODEL"))


def test_replacement_heads_declined_for_mtp_only():
    with pytest.raises(NoTarget, match="replacement heads"):
        check_speculative(_spec("MTP_EAGLE_ONEMODEL", uses_replacement_heads=True))
    check_speculative(_spec("MTP_EAGLE_ONEMODEL", uses_replacement_heads=False))


def test_dflash_guided_decoding_declined():
    with pytest.raises(NoTarget, match="guided_decoding_backend='xgrammar'"):
        check_speculative(_spec("DFLASH"), guided_decoding_backend="xgrammar")
    check_speculative(_spec("DFLASH"), guided_decoding_backend=None)
    check_speculative(_spec("MTP_EAGLE_ONEMODEL"), guided_decoding_backend="xgrammar")


def _drafter(tmp_path, **overrides):
    from .drafter._synthetic import HF_CONFIG

    cfg = dict(HF_CONFIG, hidden_size=5120, **overrides)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return _spec("DFLASH", 7, speculative_model=str(tmp_path))


def test_dflash_drafter_config_admitted(tmp_path):
    check_speculative(_drafter(tmp_path), target_hidden_size=5120)
    check_speculative(_drafter(tmp_path))  # no target size: not compared


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(architectures=["Qwen3DFlash2DraftModel"]), "DFlash 2"),
        (
            dict(dflash_config=dict(mask_token_id=7, target_layer_ids=[1], conv_kernel_size=4)),
            "DFlash 2",
        ),
        (dict(architectures=["LiLiCorrDraftModel"]), "LiLiCorr"),
        (
            dict(
                dflash_config=dict(mask_token_id=7, target_layer_ids=[1], projector_type="lilicorr")
            ),
            "LiLiCorr",
        ),
        (dict(dflash_config=dict(target_layer_ids=[1])), "mask_token_id"),
        (dict(dflash_config=dict(mask_token_id=7)), "target_layer_ids"),
        (dict(num_key_value_heads=3), "does not split"),
        (dict(layer_types=["full_attention"]), "layer_types"),
        (dict(hidden_size=4096), "hidden_size=4096 for a target of 5120"),
        (dict(block_size=4), "blocks of 4"),
    ],
    ids=[
        "dflash2-arch",
        "dflash2-conv",
        "lilicorr-arch",
        "lilicorr-projector",
        "no-mask-token",
        "no-target-layers",
        "kv-heads-not-split",
        "layer-types-mismatch",
        "hidden-mismatch",
        "block-too-small",
    ],
)
def test_dflash_drafter_config_declined(tmp_path, overrides, match):
    spec = _drafter(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg.update(overrides)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(NoTarget, match=match):
        check_speculative(spec, target_hidden_size=5120)


def test_dflash_drafter_config_unreadable_is_skipped(tmp_path):
    check_speculative(_spec("DFLASH", 7, speculative_model=str(tmp_path)), target_hidden_size=5120)
    (tmp_path / "config.json").write_text("{not json")
    check_speculative(_spec("DFLASH", 7, speculative_model=str(tmp_path)), target_hidden_size=5120)
    check_speculative(_spec("DFLASH", 7, speculative_model="org/hub-id"), target_hidden_size=5120)
