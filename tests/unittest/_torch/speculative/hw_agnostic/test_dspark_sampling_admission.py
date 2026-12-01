# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unsupported confidence/sampler combinations fail before model execution."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.metadata import (
    supports_advanced_draft_sampling,
    sync_group_all_greedy_sample,
    validate_dspark_draft_sampling,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.speculative import utils as spec_utils
from tensorrt_llm._torch.speculative.dspark import validate_confidence_request
from tensorrt_llm._torch.speculative.interface import SpecMetadata
from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, Eagle3DecodingConfig, TorchLlmArgs
from tensorrt_llm.watermark.config import WatermarkConfig

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("enabled,rejection", [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize(
    "controls,greedy",
    [
        ({}, True),
        ({"temperature": 0.0}, True),
        ({"temperature": 1.0}, False),
        ({"temperature": 1.0, "top_k": 1}, True),
        ({"min_p": 0.2}, False),
        ({"min_p": 1.0}, True),
    ],
)
def test_request_admission_matches_actual_draft_sampling_controls(
    enabled, rejection, controls, greedy
):
    config = SimpleNamespace(enable_confidence_scheduling=enabled, use_rejection_sampling=rejection)
    sampling = SimpleNamespace(temperature=None, top_k=None, top_p=None, min_p=None)
    sampling.__dict__.update(controls)
    request = SimpleNamespace(sampling_config=sampling, py_logits_post_processors=None)
    if enabled and rejection and not greedy:
        with pytest.raises(ValueError, match="advanced rejection draft sampling"):
            validate_confidence_request(config, request)
    else:
        validate_confidence_request(config, request)


@pytest.mark.parametrize("enabled", [False, True])
def test_per_request_logit_processor_is_rejected_at_confidence_admission(enabled):
    config = SimpleNamespace(enable_confidence_scheduling=enabled, use_rejection_sampling=False)
    request = SimpleNamespace(sampling_config=None, py_logits_post_processors=[object()])
    if enabled:
        with pytest.raises(ValueError, match="per-request logits post-processors"):
            validate_confidence_request(config, request)
    else:
        validate_confidence_request(config, request)


@pytest.mark.parametrize(
    "enabled,rejection,flags",
    [
        (True, True, [True, True]),
        (True, True, [True, False]),
        (True, True, [False, True]),
        (True, True, [False]),
        (True, False, [False, True]),
        (False, True, [False, True]),
    ],
)
def test_host_sampler_guard_is_group_uniform_before_graph_lookup(enabled, rejection, flags):
    errors = []
    for local_flag in flags:
        runner = SimpleNamespace()
        runner._dspark_confidence_enabled = enabled
        runner.mapping = SimpleNamespace(
            enable_attention_dp=False, enable_lm_head_tp_in_adp=False, tp_size=len(flags)
        )
        exchange = Mock(return_value=torch.tensor([[flag] for flag in flags], dtype=torch.int64))
        runner.dist = SimpleNamespace(tp_allgather_int64=exchange)
        metadata = object.__new__(SpecMetadata)
        metadata.use_rejection_sampling = rejection
        metadata.is_all_greedy_sample = local_flag
        metadata.group_all_greedy_sample = None
        sync_group_all_greedy_sample(
            metadata, runner.mapping, runner.dist, confidence_enabled=enabled
        )
        if enabled and rejection and not all(flags):
            with pytest.raises(ValueError, match="advanced rejection draft sampling"):
                validate_dspark_draft_sampling(metadata, confidence_enabled=enabled)
            errors.append(True)
        else:
            validate_dspark_draft_sampling(metadata, confidence_enabled=enabled)
            errors.append(False)
        assert exchange.call_count == int(enabled and rejection and len(flags) > 1)
    assert len(set(errors)) == 1


@pytest.mark.parametrize(
    "enabled,rejection", [(False, False), (False, True), (True, False), (True, True)]
)
def test_capture_gate_retains_only_supported_advanced_variants(enabled, rejection):
    runner = SimpleNamespace()
    runner._dspark_confidence_enabled = enabled
    runner._config = SimpleNamespace(
        spec_config=SimpleNamespace(
            use_rejection_sampling=rejection, enable_confidence_scheduling=enabled
        )
    )
    assert supports_advanced_draft_sampling(runner._config.spec_config) is not (
        enabled and rejection
    )


@pytest.mark.parametrize("processors", [False, True])
def test_invalid_confidence_request_is_excluded_before_activation(processors):
    executor = object.__new__(PyExecutor)
    executor.model_engine = SimpleNamespace(
        _dspark_confidence_enabled=True,
        spec_config=SimpleNamespace(enable_confidence_scheduling=True, use_rejection_sampling=True),
    )
    request = SimpleNamespace(
        sampling_config=SimpleNamespace(temperature=1.0, top_k=None, top_p=None, min_p=None),
        py_logits_post_processors=[object()] if processors else None,
    )
    already_active = object()
    executor.waiting_queue = object()
    executor.active_requests = [already_active]
    executor._fetch_new_requests = Mock(return_value=[request])
    executor._handle_errors = Mock()
    executor._configure_csa2_remote_tail = Mock()

    assert executor._fetch_and_activate_new_requests() == []
    assert executor.active_requests == [already_active]
    executor._configure_csa2_remote_tail.assert_not_called()
    executor._handle_errors.assert_called_once()
    assert executor._handle_errors.call_args.kwargs == {
        "requests": [request],
        "charge_budget": False,
    }


@pytest.mark.parametrize("enabled", [False, True])
def test_feature_off_retains_existing_lm_head_tp_group_sync(enabled):
    runner = SimpleNamespace()
    runner._dspark_confidence_enabled = enabled
    runner.mapping = SimpleNamespace(
        enable_attention_dp=True, enable_lm_head_tp_in_adp=True, tp_size=2
    )
    exchange = Mock(return_value=torch.tensor([[True], [False]], dtype=torch.int64))
    runner.dist = SimpleNamespace(tp_allgather_int64=exchange)
    metadata = object.__new__(SpecMetadata)
    metadata.use_rejection_sampling = True
    metadata.is_all_greedy_sample = True
    metadata.group_all_greedy_sample = None

    sync_group_all_greedy_sample(metadata, runner.mapping, runner.dist, confidence_enabled=enabled)

    exchange.assert_called_once_with([True])
    assert not metadata.group_all_greedy_sample
    assert not metadata.is_all_greedy_sample


def _block_watermark_spec(tmp_path: Path) -> DSparkDecodingConfig:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "dspark"}))
    return DSparkDecodingConfig(
        speculative_model=str(tmp_path),
        max_draft_len=7,
        use_rejection_sampling=True,
        rejection_sample_method="block",
    )


def test_standalone_fixed_dspark_block_watermark_is_admitted(tmp_path, monkeypatch):
    """The config and request backstop admit the same full-coverage mode."""
    monkeypatch.delenv("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", raising=False)
    spec = _block_watermark_spec(tmp_path)
    watermark = WatermarkConfig(key=7)
    args = TorchLlmArgs.model_construct(speculative_config=spec, watermark_config=watermark)

    assert args.validate_watermark_config() is args
    assert spec_utils._watermark_unsupported_reason(spec, watermark) is None


@pytest.mark.parametrize("draft_length", [{}, {"max_draft_len": 0}], ids=["omitted", "zero"])
def test_full_dspark_watermark_rejects_missing_or_zero_draft_length(
    tmp_path, monkeypatch, draft_length
):
    """Unset and zero lengths reach the fixed-length admission error."""
    monkeypatch.delenv("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", raising=False)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "dspark"}))
    spec = DSparkDecodingConfig(
        speculative_model=str(tmp_path),
        use_rejection_sampling=True,
        rejection_sample_method="block",
        **draft_length,
    )
    watermark = WatermarkConfig(key=7)
    args = TorchLlmArgs.model_construct(speculative_config=spec, watermark_config=watermark)

    with pytest.raises(ValueError, match="fixed positive draft length"):
        args.validate_watermark_config()
    assert "fixed positive draft length" in spec_utils._watermark_unsupported_reason(
        spec, watermark
    )


@pytest.mark.parametrize(
    "spec_update,watermark_update,error",
    [
        ({}, {"algorithm": "gumbel_dual_key"}, "algorithm='gumbel'"),
        ({}, {"allow_target_only_watermarking": True}, "allow_target_only_watermarking=False"),
        ({"rejection_sample_method": "standard"}, {}, "rejection_sample_method='block'"),
        ({"use_rejection_sampling": False}, {}, "use_rejection_sampling=True"),
        ({"draft_len_schedule": {8: 7, 16: 3}}, {}, "fixed positive draft length"),
        ({"max_concurrency": 8}, {}, "fixed positive draft length"),
        ({"enable_confidence_scheduling": True}, {}, "fixed positive draft length"),
        ({"use_dynamic_tree": True}, {}, "dynamic trees"),
        ({"use_relaxed_acceptance_for_thinking": True}, {}, "relaxed acceptance"),
    ],
)
def test_full_dspark_watermark_rejects_unsupported_compositions(
    tmp_path, monkeypatch, spec_update, watermark_update, error
):
    """Reject alternate target laws and layouts even after an unvalidated config update."""
    monkeypatch.delenv("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", raising=False)
    spec = _block_watermark_spec(tmp_path).model_copy(update=spec_update)
    watermark = WatermarkConfig(key=7, **watermark_update)
    args = TorchLlmArgs.model_construct(speculative_config=spec, watermark_config=watermark)

    with pytest.raises(ValueError, match=error):
        args.validate_watermark_config()
    assert error in spec_utils._watermark_unsupported_reason(spec, watermark)


@pytest.mark.parametrize("forced", ["1", "0.5"])
def test_full_dspark_watermark_rejects_forced_acceptance(tmp_path, monkeypatch, forced):
    """Forced draft acceptance cannot preserve the conditional target law."""
    spec = _block_watermark_spec(tmp_path)
    watermark = WatermarkConfig(key=7)
    monkeypatch.setenv("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", forced)
    args = TorchLlmArgs.model_construct(speculative_config=spec, watermark_config=watermark)

    with pytest.raises(ValueError, match="forced speculative acceptance"):
        args.validate_watermark_config()


@pytest.mark.parametrize("explicit_target", [False, True])
def test_full_dspark_watermark_rejects_embedded_drafter(tmp_path, explicit_target):
    """An explicit target-checkpoint path does not turn its embedded drafter standalone."""
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.0.weight": "model.safetensors"}})
    )
    spec = DSparkDecodingConfig(
        speculative_model=str(tmp_path) if explicit_target else None,
        max_draft_len=7,
        use_rejection_sampling=True,
        rejection_sample_method="block",
    )
    args = TorchLlmArgs.model_construct(
        model=str(tmp_path), speculative_config=spec, watermark_config=WatermarkConfig(key=7)
    )

    with pytest.raises(ValueError, match="standalone drafter"):
        args.validate_watermark_config()


def test_resolved_hub_embedded_drafter_is_rejected_before_metadata(tmp_path, monkeypatch):
    """Recheck the real capability after the loader replaces a hub ID by its local path."""
    monkeypatch.delenv("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", raising=False)
    spec = _block_watermark_spec(tmp_path)
    spec.speculative_model = "organization/unresolved-drafter"
    watermark = WatermarkConfig(key=7)
    args = TorchLlmArgs.model_construct(speculative_config=spec, watermark_config=watermark)
    assert args.validate_watermark_config() is args
    assert spec.draft_is_embedded_in_target is False

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.0.weight": "model.safetensors"}})
    )
    spec.speculative_model = str(tmp_path)
    spec.resolve_from_checkpoint()
    assert spec.draft_is_embedded_in_target is True
    builder = Mock()
    monkeypatch.setattr(spec_utils, "_build_spec_metadata", builder)

    with pytest.raises(ValueError, match="standalone drafter"):
        spec_utils.get_spec_metadata(spec, None, 1, 8, watermark_config=watermark)
    builder.assert_not_called()


def test_other_speculative_modes_still_reject_block_watermarking(tmp_path):
    """The DSpark exception does not admit legacy recovery with another block verifier."""
    spec = Eagle3DecodingConfig(
        speculative_model=str(tmp_path),
        max_draft_len=3,
        use_rejection_sampling=True,
        rejection_sample_method="block",
    )
    watermark = WatermarkConfig(key=7, algorithm="gumbel_dual_key")
    args = TorchLlmArgs.model_construct(speculative_config=spec, watermark_config=watermark)

    with pytest.raises(ValueError, match="rejection_sample_method='block'"):
        args.validate_watermark_config()
    assert "only for standalone fixed-length DSpark" in spec_utils._watermark_unsupported_reason(
        spec, watermark
    )
