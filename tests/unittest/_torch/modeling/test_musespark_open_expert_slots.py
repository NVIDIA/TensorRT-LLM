# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MuseSparkOpen under a static MoE load balancer, on the host only (no device, no built extension).

``musespark_open_weight_mapper.py`` is loaded from its file with the modules it imports
stubbed (the logger, the decoder module's three helpers) and ``musespark_open_format.py``
loaded from its file. The tests pin:

* the load balancer allowlist names the architecture the config loader writes (and the
  modeling_v2 router keys on), read off the source;
* without a load balancer a rank's experts are its contiguous range, read exactly as before
  (``expert_ids`` None: one slice per stacked tensor, the same entries);
* under a load balancer a rank reads exactly the experts of its slot list
  (``_local_expert_ids``: sorted, unique; one slice per run of consecutive ids), for NVFP4 and
  BF16 layers alike, with every expert's global scales still read;
* a contiguous slot list reads the same bytes and entries as the range.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[4]
_HF = _ROOT / "tensorrt_llm/_torch/models/checkpoints/hf"
_PKG = "tensorrt_llm._torch.models.checkpoints.hf"


def _module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


class _Log:
    def info(self, *args, **kwargs):
        pass

    warning = debug = error = warning_once = info


def _load_mapper():
    stubs = {
        "tensorrt_llm.logger": _module("logger", logger=_Log()),
        "tensorrt_llm._torch.models.modeling_musespark_open": _module(
            "modeling_musespark_open",
            PERCEPTION_KEY_PREFIXES=(),
            excluded_layer_experts_nvfp4_enabled=lambda: False,
            head_interleaved_q_gate=lambda *args: None,
        ),
    }
    saved = {name: sys.modules.get(name) for name in (*stubs, f"{_PKG}.musespark_open_format")}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location(
            f"{_PKG}.musespark_open_format", _HF / "musespark_open_format.py"
        )
        fmt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fmt)
        sys.modules[f"{_PKG}.musespark_open_format"] = fmt
        spec = importlib.util.spec_from_file_location(
            "_musespark_open_weight_mapper_under_test", _HF / "musespark_open_weight_mapper.py"
        )
        mapper = importlib.util.module_from_spec(spec)
        mapper.__package__ = _PKG
        spec.loader.exec_module(mapper)
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return mapper


MAPPER = _load_mapper()
NUM_EXPERTS = 32
INTERMEDIATE = 6
HIDDEN = 8


def test_the_load_balancer_allowlist_names_the_routed_architecture():
    source = (_ROOT / "tensorrt_llm/_torch/moe/fused_moe/moe_load_balancer.py").read_text()
    allowlist = next(
        node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", None) == "moe_model_arch_list" for t in node.targets)
    )
    names = [element.value for element in allowlist.elts]
    assert names.count("MuseSparkOpenOmniForCausalLM") == 1
    router = (_ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/_router_index.py").read_text()
    assert '"MuseSparkOpenOmniForCausalLM": "models.musespark_open.routing"' in router


class _Lazy:
    """A lazy safetensors slice: records every slice it is asked for."""

    def __init__(self, tensor: torch.Tensor, reads: list, key: str) -> None:
        self.tensor, self.reads, self.key = tensor, reads, key

    def get_shape(self):
        return list(self.tensor.shape)

    def __getitem__(self, index):
        self.reads.append((self.key, index))
        return self.tensor[index]


def _checkpoint(quantized: bool, reads: list):
    prefix = "model.layers.3.feed_forward.experts"
    gen = torch.Generator().manual_seed(7)
    tensors = {
        "w13_weight": torch.randn(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN, generator=gen),
        "w2_weight": torch.randn(NUM_EXPERTS, HIDDEN, INTERMEDIATE, generator=gen),
    }
    if quantized:
        tensors.update(
            w13_weight_scale=torch.randn(NUM_EXPERTS, 2 * INTERMEDIATE, 2, generator=gen),
            w2_weight_scale=torch.randn(NUM_EXPERTS, HIDDEN, 2, generator=gen),
            w13_weight_scale_2=torch.rand(NUM_EXPERTS, 2, generator=gen),
            w2_weight_scale_2=torch.rand(NUM_EXPERTS, generator=gen),
            w13_input_scale=torch.rand(NUM_EXPERTS, 2, generator=gen),
            w2_input_scale=torch.rand(NUM_EXPERTS, generator=gen),
        )
    weights = {f"{prefix}.{k}": _Lazy(v, reads, f"{prefix}.{k}") for k, v in tensors.items()}
    return prefix, weights, tensors


def _build(quantized, start, end, expert_ids):
    reads: list = []
    prefix, weights, tensors = _checkpoint(quantized, reads)
    accounting = MAPPER.WeightAccounting()
    entries = MAPPER.build_expert_weights(
        weights,
        prefix,
        start,
        end,
        NUM_EXPERTS,
        INTERMEDIATE,
        quantized,
        accounting,
        expert_ids=expert_ids,
    )
    return entries, reads, accounting, tensors


def _experts(ids, balancer=True):
    return types.SimpleNamespace(
        initial_local_expert_ids=list(ids), layer_load_balancer=object() if balancer else None
    )


def test_without_a_balancer_the_range_is_read_as_before():
    experts = _experts(range(8, 16), balancer=False)
    assert MAPPER._local_expert_ids(experts) is None
    assert MAPPER._local_expert_range(experts, NUM_EXPERTS) == (8, 16)
    entries, reads, _, tensors = _build(True, 8, 16, None)
    stacked = [key for key, index in reads if index == slice(8, 16)]
    assert len(stacked) == 4  # w13, w2 and their block scales: one slice each
    assert {key for key, _ in reads if key.endswith("_2") or "input_scale" in key} == {
        f"model.layers.3.feed_forward.experts.{name}"
        for name in ("w13_weight_scale_2", "w2_weight_scale_2", "w13_input_scale", "w2_input_scale")
    }
    local = sorted({int(key.split(".")[0]) for key in entries if key.endswith(".w2.weight")})
    assert local == list(range(8, 16))
    assert torch.equal(entries["9.w3.weight"], tensors["w13_weight"][9, INTERMEDIATE:])


@pytest.mark.parametrize("quantized", [True, False], ids=["nvfp4", "bf16"])
def test_a_contiguous_slot_list_reads_what_the_range_reads(quantized):
    by_range, range_reads, range_accounting, _ = _build(quantized, 4, 12, None)
    by_list, list_reads, list_accounting, _ = _build(quantized, 4, 12, list(range(4, 12)))
    assert list(by_range) == list(by_list)
    assert all(torch.equal(by_range[key], by_list[key]) for key in by_range)
    assert range_reads == list_reads
    assert range_accounting.consumed == list_accounting.consumed


@pytest.mark.parametrize("quantized", [True, False], ids=["nvfp4", "bf16"])
def test_a_permuted_slot_list_reads_only_its_experts(quantized):
    # A rank's slots in slot order, with a copy of expert 30 (a hot expert another rank owns).
    experts = _experts([17, 3, 30, 4, 5, 22, 3])
    ids = MAPPER._local_expert_ids(experts)
    assert ids == [3, 4, 5, 17, 22, 30]
    entries, reads, accounting, tensors = _build(quantized, 0, NUM_EXPERTS, ids)
    w13_reads = [index for key, index in reads if key.endswith(".w13_weight")]
    assert w13_reads == [slice(3, 6), slice(17, 18), slice(22, 23), slice(30, 31)]
    local = sorted({int(key.split(".")[0]) for key in entries if key.endswith(".w1.weight")})
    assert local == ids
    for expert in ids:
        assert torch.equal(
            entries[f"{expert}.w1.weight"], tensors["w13_weight"][expert, :INTERMEDIATE]
        )
        assert torch.equal(entries[f"{expert}.w2.weight"], tensors["w2_weight"][expert])
        if quantized:
            assert torch.equal(
                entries[f"{expert}.w2.weight_scale"], tensors["w2_weight_scale"][expert]
            )
    if quantized:
        # Every expert's global scales, so the layer's input-scale maximum is the same on
        # every rank.
        scales = {int(key.split(".")[0]) for key in entries if key.endswith(".input_scale")}
        assert scales == set(range(NUM_EXPERTS))
    else:
        assert not any("scale" in key for key in entries)
    assert "model.layers.3.feed_forward.experts.w13_weight" in accounting.consumed


def test_the_runs_of_a_slot_list():
    assert MAPPER._expert_runs([0, 1, 2, 7, 9, 10]) == [(0, 3), (7, 8), (9, 11)]
    assert MAPPER._expert_runs([]) == []
    assert MAPPER._local_expert_ids(_experts([])) is None


class _Balancer:
    def __init__(self, dynamic: bool, shared=()):
        self.dynamic, self.shared = dynamic, list(shared)

    def need_load_shared_weights(self):
        return self.dynamic

    def get_load_expert_ids(self):
        assert self.dynamic, "only a dynamic balancer shares weights"
        return self.shared


def test_a_dynamic_balancer_also_reads_the_experts_it_shares():
    # The MoE method of a dynamic balancer also reads every expert of the node's share
    # (get_load_expert_ids); those entries must exist.
    experts = types.SimpleNamespace(
        initial_local_expert_ids=[17, 3, 30], layer_load_balancer=_Balancer(True, range(8, 12))
    )
    assert MAPPER._local_expert_ids(experts) == [3, 8, 9, 10, 11, 17, 30]
    static = types.SimpleNamespace(
        initial_local_expert_ids=[17, 3, 30], layer_load_balancer=_Balancer(False)
    )
    assert MAPPER._local_expert_ids(static) == [3, 17, 30]


@pytest.mark.parametrize("attention_dp", [True, False], ids=["adp", "attention_tp"])
def test_a_balancer_needs_attention_dp(attention_dp):
    moe = types.SimpleNamespace(
        experts=_experts([3, 17]), mapping=types.SimpleNamespace(enable_attention_dp=attention_dp)
    )
    if attention_dp:
        MAPPER._require_attention_dp_for_balancer(moe, 5)
    else:
        with pytest.raises(ValueError, match="layer 5 has a MoE load balancer"):
            MAPPER._require_attention_dp_for_balancer(moe, 5)
    # Without a balancer every layout loads as before.
    moe.experts = _experts(range(8), balancer=False)
    MAPPER._require_attention_dp_for_balancer(moe, 5)
