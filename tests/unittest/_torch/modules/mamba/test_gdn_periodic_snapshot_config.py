# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the explicit, narrow periodic-prefill opt-in."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch import sm120_decode_gate
from tensorrt_llm._torch.modules.fla.periodic_snapshot import validate_periodic_snapshot_config

pytestmark = pytest.mark.cpu_only
_OPT_IN = "TRTLLM_GDN_INTERMEDIATE_CHECKPOINTS"


def _config(monkeypatch: pytest.MonkeyPatch) -> tuple:
    monkeypatch.setenv(_OPT_IN, "1")
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "1")
    monkeypatch.setattr(sm120_decode_gate, "is_sm120", lambda device=None: True)
    state = SimpleNamespace(
        periodic_snapshot_interval=832,
        additional_snapshot_offsets_from_start=[],
        additional_snapshot_offsets_from_end=[],
    )
    cache = SimpleNamespace(
        enable_block_reuse=True,
        use_kv_cache_manager_v2=True,
        mamba_state_config=state,
    )
    args = SimpleNamespace(
        prefill_cuda_graph_backend="disabled",
        torch_compile_config=None,
        speculative_config=None,
        enable_chunked_prefill=True,
        kv_cache_config=cache,
    )
    mapping = SimpleNamespace(
        tp_size=4, pp_size=1, cp_size=1, world_size=4, enable_attention_dp=False
    )
    config = SimpleNamespace(
        pretrained_config=SimpleNamespace(architectures=["Qwen3_5ForCausalLM"], hidden_size=5120),
        quant_config=SimpleNamespace(quant_algo=SimpleNamespace(name="FP8_BLOCK_SCALES")),
        modeling_v2_target=None,
    )
    return args, mapping, config


def _mtp3() -> SimpleNamespace:
    return SimpleNamespace(
        spec_dec_mode=SimpleNamespace(is_mtp_eagle_one_model=lambda: True),
        max_draft_len=3,
        speculative_model=None,
        use_dynamic_tree=False,
        draft_len_schedule=None,
    )


def test_unset_opt_in_does_not_inspect_hardware_or_configuration(monkeypatch) -> None:
    monkeypatch.delenv(_OPT_IN, raising=False)
    assert validate_periodic_snapshot_config(None, None, None) is False


def test_invalid_opt_in_value_is_reported(monkeypatch) -> None:
    monkeypatch.setenv(_OPT_IN, "true")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        validate_periodic_snapshot_config(None, None, None)


def test_supported_configuration_accepts_plain_decode_and_mtp3(monkeypatch) -> None:
    args, mapping, config = _config(monkeypatch)
    assert validate_periodic_snapshot_config(args, mapping, config) is True
    args.speculative_config = _mtp3()
    assert validate_periodic_snapshot_config(args, mapping, config) is True

    config.pretrained_config = SimpleNamespace(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config=SimpleNamespace(hidden_size=5120),
    )
    assert validate_periodic_snapshot_config(args, mapping, config) is True


def test_unsupported_gpu_is_rejected(monkeypatch) -> None:
    args, mapping, config = _config(monkeypatch)
    monkeypatch.setattr(sm120_decode_gate, "is_sm120", lambda device=None: False)
    with pytest.raises(ValueError, match="SM120"):
        validate_periodic_snapshot_config(args, mapping, config)


def test_disabling_flashinfer_prefill_rejects_the_opt_in(monkeypatch) -> None:
    args, mapping, config = _config(monkeypatch)
    monkeypatch.setenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "0")
    with pytest.raises(ValueError, match="requires FlashInfer GDN prefill"):
        validate_periodic_snapshot_config(args, mapping, config)


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("mapping", "tp_size", 2),
        ("mapping", "cp_size", 2),
        ("mapping", "enable_attention_dp", True),
        ("model", "modeling_v2_target", "variant"),
        ("pretrained", "architectures", ["Qwen3_5MoeForCausalLM"]),
        ("pretrained", "hidden_size", 4096),
        ("quant_algo", "name", "NVFP4"),
        ("args", "prefill_cuda_graph_backend", "piecewise"),
        ("args", "torch_compile_config", SimpleNamespace()),
        ("args", "enable_chunked_prefill", False),
        ("cache", "use_kv_cache_manager_v2", False),
        ("cache", "enable_block_reuse", False),
        ("state", "periodic_snapshot_interval", 0),
        ("state", "additional_snapshot_offsets_from_start", [64]),
        ("state", "additional_snapshot_offsets_from_end", [0]),
    ],
    ids=[
        "tp2",
        "context-parallelism",
        "attention-dp",
        "modeling-v2",
        "other-architecture",
        "other-model-size",
        "other-quantization",
        "prefill-graphs",
        "torch-compile",
        "unchunked",
        "v1-cache",
        "no-reuse",
        "no-periodic-boundaries",
        "extra-start-boundary",
        "extra-end-boundary",
    ],
)
def test_unsupported_configuration_fails_at_startup(monkeypatch, target, field, value) -> None:
    args, mapping, config = _config(monkeypatch)
    objects = {
        "mapping": mapping,
        "model": config,
        "pretrained": config.pretrained_config,
        "quant_algo": config.quant_config.quant_algo,
        "args": args,
        "cache": args.kv_cache_config,
        "state": args.kv_cache_config.mamba_state_config,
    }
    setattr(objects[target], field, value)
    with pytest.raises(ValueError, match=_OPT_IN):
        validate_periodic_snapshot_config(args, mapping, config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_draft_len", 2),
        ("speculative_model", "external-drafter"),
        ("use_dynamic_tree", True),
        ("draft_len_schedule", [1, 3]),
    ],
    ids=["mtp2", "external-drafter", "tree", "adaptive-depth"],
)
def test_unsupported_speculation_is_rejected(monkeypatch, field, value) -> None:
    args, mapping, config = _config(monkeypatch)
    args.speculative_config = _mtp3()
    setattr(args.speculative_config, field, value)
    with pytest.raises(ValueError, match="MTP-3"):
        validate_periodic_snapshot_config(args, mapping, config)
