# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks for the opt-in decode optimizations that are driven by
``linear_attention_config``, ``host_allreduce_config`` and ``draft_vocab_file``."""

from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

from tensorrt_llm._torch import sm120_decode_gate as gate
from tensorrt_llm._torch.speculative import reduced_draft_head as rdh
from tensorrt_llm.llmapi.llm_args import (DFlashDecodingConfig,
                                          HostAllReduceConfig,
                                          LinearAttentionConfig,
                                          MTPDecodingConfig, TorchLlmArgs,
                                          update_llm_args_with_extra_options)

pytestmark = pytest.mark.cpu_only


def test_defaults_are_off():
    la = LinearAttentionConfig()
    assert (la.sm120_ba_kernel, la.replay_value_tile,
            la.keep_fp8_qkvz) == (False, None, False)
    ha = HostAllReduceConfig()
    assert (ha.enabled, ha.max_tokens, ha.num_blocks) == (False, 16, 32)
    assert MTPDecodingConfig(max_draft_len=3).draft_vocab_file is None
    assert DFlashDecodingConfig(max_draft_len=3).draft_vocab_file is None


@pytest.mark.parametrize("bad", [
    {"replay_value_tile": 16},
    {"replay_value_tile": 64},
    {"unknown_field": True},
])
def test_linear_attention_rejects_invalid(bad):
    with pytest.raises(ValidationError):
        LinearAttentionConfig(**bad)


@pytest.mark.parametrize("bad", [{"max_tokens": 0}, {"num_blocks": -1}, {"num_blocks": 257},
                                 {"typo": 1}])
def test_host_allreduce_rejects_invalid(bad):
    with pytest.raises(ValidationError):
        HostAllReduceConfig(**bad)


def test_yaml_round_trip(tmp_path):
    path = tmp_path / "extra.yaml"
    path.write_text(
        yaml.safe_dump({
            "linear_attention_config": {
                "sm120_ba_kernel": True,
                "replay_value_tile": 32,
                "keep_fp8_qkvz": True,
            },
            "host_allreduce_config": {
                "enabled": True,
                "max_tokens": 8
            },
            "speculative_config": {
                "decoding_type": "MTP",
                "max_draft_len": 3,
                "draft_vocab_file": "/tmp/ids.json",
            },
        }))
    args = update_llm_args_with_extra_options({}, str(path))
    assert args["linear_attention_config"].replay_value_tile == 32
    assert args["host_allreduce_config"].max_tokens == 8
    assert args["speculative_config"]["draft_vocab_file"] == "/tmp/ids.json"
    assert {"linear_attention_config",
            "host_allreduce_config"} <= set(TorchLlmArgs.model_fields)


def _llm_args(**kw):
    return SimpleNamespace(
        linear_attention_config=LinearAttentionConfig(**kw.get("la", {})),
        host_allreduce_config=HostAllReduceConfig(**kw.get("ha", {})))


def _model_config(algo="FP8_BLOCK_SCALES", dims=(128, 128),
                  architecture="Qwen3_5ForConditionalGeneration"):
    pc = SimpleNamespace(linear_num_value_heads=32, linear_key_head_dim=dims[0],
                         linear_value_head_dim=dims[1], hidden_size=5120,
                         architectures=[architecture])
    return SimpleNamespace(pretrained_config=pc,
                           quant_config=SimpleNamespace(quant_algo=SimpleNamespace(name=algo)))


def _mapping(**kw):
    base = dict(tp_size=4, pp_size=1, cp_size=1, enable_attention_dp=False, world_size=4,
                gpus_per_node=8)
    base.update(kw)
    return SimpleNamespace(**base)


def test_gate_is_inert_by_default():
    gate.validate(_llm_args(), _mapping(tp_size=1, world_size=1), _model_config("NVFP4"))


@pytest.mark.parametrize("opts,model,mapping", [
    ({"la": {"keep_fp8_qkvz": True}}, _model_config("NVFP4"), _mapping()),
    ({"la": {"keep_fp8_qkvz": True}}, _model_config(architecture="Qwen3NextForCausalLM"),
     _mapping()),
    ({"ha": {"enabled": True, "num_blocks": 200}}, _model_config(), _mapping()),
    ({"la": {"replay_value_tile": 32}}, _model_config(dims=(64, 128)), _mapping()),
    ({"ha": {"enabled": True}}, _model_config(), _mapping(tp_size=2, world_size=2)),
    ({"ha": {"enabled": True}}, _model_config(), _mapping(pp_size=2, world_size=8)),
    ({"ha": {"enabled": True}}, _model_config(), _mapping(enable_attention_dp=True)),
    ({"ha": {"enabled": True}}, _model_config(), _mapping(world_size=8, gpus_per_node=4)),
])
def test_gate_rejects_mismatch_loudly(monkeypatch, opts, model, mapping):
    monkeypatch.setattr(gate, "is_sm120", lambda device_index=None: True)
    monkeypatch.setattr(gate, "_sm_count", lambda: 82)
    with pytest.raises(ValueError):
        gate.validate(_llm_args(**opts), mapping, model)


def test_gate_rejects_non_sm120(monkeypatch):
    monkeypatch.setattr(gate, "is_sm120", lambda device_index=None: False)
    for opts in ({"la": {"sm120_ba_kernel": True}}, {"ha": {"enabled": True}}):
        with pytest.raises(ValueError, match="SM120"):
            gate.validate(_llm_args(**opts), _mapping(), _model_config())


def test_gate_accepts_matching_system(monkeypatch):
    monkeypatch.setattr(gate, "is_sm120", lambda device_index=None: True)
    monkeypatch.setattr(gate, "_sm_count", lambda: 82)
    gate.validate(
        _llm_args(la={"sm120_ba_kernel": True, "replay_value_tile": 32, "keep_fp8_qkvz": True},
                  ha={"enabled": True}), _mapping(), _model_config())


@pytest.mark.parametrize("content,msg", [
    ("[1, 2, 2]", "duplicate"),
    ("[1, -2]", "must lie"),
    ("[1, 100]", "must lie"),
    ("[1, 2.0]", "integers"),
    ("[true]", "integers"),
    ("[]", "non-empty"),
    ('{"a": 1}', "non-empty"),
])
def test_reduced_vocab_ids_validation(tmp_path, content, msg):
    path = tmp_path / "ids.json"
    path.write_text(content)
    with pytest.raises(ValueError, match=msg):
        rdh.load_ids(str(path), 50)
    with pytest.raises(ValueError, match="does not exist"):
        rdh.load_ids(str(tmp_path / "missing.json"), 50)


def test_reduced_vocab_ids_limits(tmp_path):
    path = tmp_path / "ids.json"
    path.write_text("[0, 7, 49]")
    assert rdh.load_ids(str(path), 50) == [0, 7, 49]
    path.write_text(f"[{1 << 24}]")
    with pytest.raises(ValueError, match="must lie"):
        rdh.load_ids(str(path), 1 << 25)


class _FakeDist:
    """Stands in for the TP group: ``tp_allgather`` returns what the peer ranks would report."""

    def __init__(self, peer_errors):
        self.peer_errors = peer_errors
        self.calls = []

    def tp_allgather(self, obj):
        self.calls.append(obj)
        return [obj] + list(self.peer_errors)


def _make_mailbox(monkeypatch, dist, build):
    from tensorrt_llm._torch.distributed import host_mailbox_allreduce as hm
    monkeypatch.setattr(hm.HostMailboxAllReduce, "_build_extension", build)
    mapping = SimpleNamespace(tp_rank=0, tp_size=4)
    config = SimpleNamespace(max_tokens=1, num_blocks=1)
    return hm, lambda: hm.HostMailboxAllReduce(mapping, config, 8, "unit-test-key", dist)


def test_host_allreduce_peer_failure_raises_on_every_rank(monkeypatch):
    """A rank that fails while building must make the other ranks raise instead of waiting."""
    import os
    dist = _FakeDist([None, "RuntimeError: nvcc missing", None])
    hm, make = _make_mailbox(monkeypatch, dist, lambda self: object())
    with pytest.raises(RuntimeError, match="host_allreduce_config.*TP rank 2.*nvcc missing"):
        make()
    assert len(dist.calls) == 1  # stopped at the first collective check
    assert not os.path.exists("/dev/shm/trtllm_hostmail_ar_unit-test-key")


def test_host_allreduce_local_failure_is_reported_to_peers(monkeypatch):
    dist = _FakeDist([None, None, None])

    def failing_build(self):
        raise RuntimeError("host_allreduce_config.enabled needs ninja")

    hm, make = _make_mailbox(monkeypatch, dist, failing_build)
    with pytest.raises(RuntimeError, match="needs ninja"):
        make()
    assert dist.calls == ["RuntimeError: host_allreduce_config.enabled needs ninja"]
