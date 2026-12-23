# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Beam NVFP4 target's device-resident expert provider (``routed_experts``), generated data.

CPU: the combination equals the source model's (the catalog ``beam_dispatch_combine`` op and
its fp64-product reference) bit for bit, and each way of dropping one of its roundings or its
order is caught; the grouped GEMM's operands are views of the fused banks, including after a
parameter or its storage changes.

CUDA (sm_103), on generated checkpoint-scale experts (hidden 5120, intermediate 640 per rank, 16
experts): a batch's routes and partials equal each token's alone, bit for bit, and combine
exactly as the source does; where every gate output saturates SiLU (silu(x) = x exactly in
fp32) the provider equals the host-enumerated reference provider (``expert.nvfp4_swiglu_expert``
under ``dispatch_combine``) bit for bit per route and after the combination, with empty
experts, zero weights, one expert selected by every token and few experts; slot order and
padding rows leave the real rows' results unchanged; the call has no host synchronization,
captures in a CUDA graph and replays current inputs; consecutive calls do not share output
storage.

The operator's fused SiLU and the reference's may differ in the last fp32 bit elsewhere. The
real-checkpoint replays (layers 3, 27, 51 on four ranks, against the entry provider and the
approved reference under the approved MoE own-input rule) are not part of this file.

Invocation::

    env -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE -u NVIDIA_TF32_OVERRIDE python -m pytest \\
        tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/\\
test_routed_experts.py
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4 import (  # noqa: E501
    component as nvfp4,
)
from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4 import (
    routed_experts,  # noqa: E501
)
from tensorrt_llm._torch.modeling_v2.models.beam.ops.moe.beam_dispatch_combine import (
    beam_dispatch_combine,
)

__extra_import_path__ = ["../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

op = routed_experts.nvfp4_routed_experts
HIDDEN, INTER, TOP_K, SCALING = 5120, 640, 8, 2.5

cpu_only = pytest.mark.cpu_only


# ------------------------------------------------------------------ CPU: the combination


def _token_hidden(tokens: int, width: int) -> torch.Tensor:
    """Hidden rows whose first element is the token index (exact in bf16 below 256)."""
    h = torch.zeros(tokens, width, dtype=torch.bfloat16)
    h[:, 0] = torch.arange(tokens, dtype=torch.bfloat16)
    return h


def _routes_provider(routes: torch.Tensor, ids: torch.Tensor):
    """An expert provider returning, for each routed row, that token's route to the expert."""

    def provider(expert_id: int, rows: torch.Tensor) -> torch.Tensor:
        tokens = rows[:, 0].long()
        slots = (ids[tokens] == expert_id).int().argmax(dim=-1)
        return routes[tokens, slots]

    return provider


def _routing(tokens: int, experts: int, seed: int) -> tuple:
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(experts, generator=g)[:TOP_K] for _ in range(tokens)])
    weights = torch.rand(tokens, TOP_K, generator=g)
    weights = weights / weights.sum(-1, keepdim=True)
    return ids, weights


def _cancelling_routes(tokens: int, width: int, seed: int) -> torch.Tensor:
    """bf16 routes spanning many binades, so fp32 sums depend on order and rounding."""
    g = torch.Generator().manual_seed(seed)
    magnitude = torch.pow(2.0, torch.randint(-12, 12, (tokens, TOP_K, width), generator=g).float())
    return (torch.randn(tokens, TOP_K, width, generator=g) * magnitude).to(torch.bfloat16)


@cpu_only
@pytest.mark.parametrize("tokens,experts,seed", [(1, 8, 0), (17, 32, 1), (129, 256, 2)])
def test_combination_is_the_source_combination(tokens, experts, seed):
    width = 64
    ids, weights = _routing(tokens, experts, seed)
    weights[0, 3] = 0.0  # a zero weight still contributes its (zero) route
    routes = _cancelling_routes(tokens, width, seed)
    got = routed_experts.ordered_combine(routes, ids, weights, SCALING)
    h = _token_hidden(tokens, width)
    provider = _routes_provider(routes, ids)
    assert torch.equal(got, beam_dispatch_combine(h, ids, weights, provider, SCALING))
    assert torch.equal(got, beam_dispatch_combine.reference(h, ids, weights, provider, SCALING))


def _variant(routes, ids, weights, kind):
    """The combination with one required step changed, for the negative controls."""
    tokens, top_k, width = routes.shape
    order = ids.argsort(-1) if kind != "slot_order" else torch.arange(top_k).expand(tokens, -1)
    acc_dtype = torch.bfloat16 if kind == "bf16_accumulator" else torch.float32
    acc = torch.zeros(tokens, width, dtype=acc_dtype)
    for j in range(top_k):
        route = routes[torch.arange(tokens), order[:, j]].float()
        w = weights.gather(1, order[:, j : j + 1])
        if kind == "scale_in_weights":
            weighted = (route * (w * SCALING)).to(torch.bfloat16).float()
        elif kind == "fp32_routes":
            weighted = route * w
        else:
            weighted = (route * w).to(torch.bfloat16).float()
        acc = (acc.float() + weighted).to(acc_dtype)
    scale = 1.0 if kind == "scale_in_weights" else SCALING
    return (acc.float() * scale).to(torch.bfloat16)


@cpu_only
@pytest.mark.parametrize(
    "kind", ["slot_order", "fp32_routes", "scale_in_weights", "bf16_accumulator"]
)
def test_combination_check_catches_a_dropped_step(kind):
    tokens, width = 64, 64
    ids, weights = _routing(tokens, 256, 7)
    routes = _cancelling_routes(tokens, width, 7)
    # Token 0 cancels exactly in ascending expert order and not in slot order.
    ids[0] = torch.tensor([30, 10, 20, 40, 50, 60, 70, 80])
    weights[0] = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    routes[0, :3, 0] = torch.tensor([1.0, 2.0**24, -(2.0**24)], dtype=torch.bfloat16)
    reference = beam_dispatch_combine.reference(
        _token_hidden(tokens, width), ids, weights, _routes_provider(routes, ids), SCALING
    )
    assert torch.equal(routed_experts.ordered_combine(routes, ids, weights, SCALING), reference)
    assert not torch.equal(_variant(routes, ids, weights, kind), reference), kind


# ------------------------------------------------------------------ CPU: operand views


def _operand_state(experts: int, rows: int = 128, hidden: int = 512, device: str = "cpu"):
    """Allocate one TP4 rank with the production layout. No process group is needed."""
    cls = nvfp4.BeamCheckpointLayoutNvfp4Sm103Tp4
    state = cls.__new__(cls)
    torch.nn.Module.__init__(state)
    state.config = {"num_experts": experts}
    state.rank, state.layers, state.device = 0, (3,), torch.device(device)
    state.schedule = SimpleNamespace(is_sparse=lambda layer: True)
    state.specs = {}
    for kind in ("gate", "up", "down"):
        down = kind == "down"
        shape = (hidden, 4 * rows) if down else (4 * rows, hidden)
        for expert in range(experts):
            name = f"model.layers.3.mlp.experts.{expert}.{kind}_proj"
            state.specs[name] = nvfp4.QuantSpec(name, shape, 3, expert, f"{kind}_proj", int(down))
    state._allocate_storage()
    state.usable = True
    return state


@cpu_only
def test_operands_are_views_of_the_fused_banks():
    state = _operand_state(4)
    bank = state.expert_bank(3)
    ops = state.expert_operands(3)
    assert ops.fc1_weight.dtype == torch.int64 and ops.fc1_weight.shape == (4, 256, 32)
    assert ops.fc1_block_scales.dtype == torch.int32 and ops.fc1_block_scales.shape == (4, 256, 8)
    # The checkpoint can load gate first. The grouped GEMM always reads up first.
    for field, operand in (("weight", ops.fc1_weight), ("weight_scale", ops.fc1_block_scales)):
        packed = state.bank("layers.3.experts.fc1", field)
        assert isinstance(packed, torch.nn.Parameter)
        assert operand.data_ptr() == packed.data_ptr()
        bank["gate"][field].fill_(7)
        bank["up"][field].fill_(3)
        up, gate = operand.view(torch.uint8).chunk(2, dim=1)
        assert (up == 3).all() and (gate == 7).all()
    assert ops.fc1_alpha is bank["gate"]["alpha"]
    assert ops.fc1_input_scale_inv.dim() == 0
    assert ops.fc1_input_scale_inv.data_ptr() == bank["gate"]["g"].data_ptr()
    assert ops.fc2_weight.data_ptr() == bank["down"]["weight"].data_ptr()
    assert ops.fc2_weight.dtype == torch.int64 and ops.fc2_block_scales.dtype == torch.int32
    assert ops.fc2_input_scale_inv is bank["down"]["g"] and ops.fc2_alpha is bank["down"]["alpha"]
    replacement = torch.nn.Parameter(torch.ones(4), requires_grad=False)
    state.layers__3__experts__down__alpha = replacement
    assert state.expert_operands(3).fc2_alpha is replacement


@cpu_only
@pytest.mark.parametrize(
    "kind,field,operand",
    [
        ("fc1", "weight", "fc1_weight"),
        ("fc1", "weight_scale", "fc1_block_scales"),
        ("down", "weight", "fc2_weight"),
    ],
)
def test_operands_follow_in_place_parameter_storage_replacement(kind, field, operand):
    state = _operand_state(4)
    param = state.bank(f"layers.3.experts.{kind}", field)
    original = getattr(state.expert_operands(3), operand)
    param.zero_()
    assert (original == 0).all()
    param.data = torch.full_like(param, 7)
    current = getattr(state.expert_operands(3), operand)
    assert current.data_ptr() == param.data_ptr() != original.data_ptr()
    assert torch.equal(current.view(torch.uint8).reshape_as(param), param)
    if kind == "fc1":
        for projection in ("gate", "up"):
            assert (state.expert_bank(3)[projection][field] == 7).all()


# ------------------------------------------------------------------ CUDA: generated experts


def _sm103() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


needs_sm103 = pytest.mark.skipif(not _sm103(), reason="the NVFP4 grouped GEMM runs on sm_103")

EXPERTS = 16


def _expert_scales(**changes) -> dict:
    """[4]-expert scales in the checkpoint's form: one FC1 and one FC2 input scale per layer,
    gate and up weight_scale_2 equal per expert. ``changes`` maps "kind.field" to an expert and
    the value it takes there."""
    w2 = torch.tensor([1.5e-3, 2.0e-3, 2.5e-3, 3.0e-3])
    scales = {
        "gate": {"input_scale": torch.full((4,), 0.0123), "weight_scale_2": w2.clone()},
        "up": {"input_scale": torch.full((4,), 0.0123), "weight_scale_2": w2.clone()},
        "down": {"input_scale": torch.full((4,), 0.0625), "weight_scale_2": w2 * 0.5},
    }
    for key, (expert, value) in changes.items():
        kind, field = key.split(".")
        scales[kind][field][expert] = value
    return scales


VIOLATIONS = [
    ({"up.input_scale": (2, 0.0124)}, "gate and up input scales differ"),
    (
        {"gate.input_scale": (1, 0.0124), "up.input_scale": (1, 0.0124)},
        "FC1 input scale differs between experts",
    ),
    ({"up.weight_scale_2": (3, 3.1e-3)}, "gate and up weight_scale_2 differ"),
    ({"down.input_scale": (0, 0.0626)}, "FC2 input scale differs between experts"),
]


@cpu_only
@pytest.mark.parametrize(
    "changes,expected", [({}, True), *((change, False) for change, _ in VIOLATIONS)]
)
def test_grouped_dispatch_requires_compatible_scales(changes, expected):
    assert nvfp4._supports_grouped_scales(_expert_scales(**changes)) is expected


@cpu_only
def test_reloading_independent_scales_keeps_the_checkpoint_values(monkeypatch, tmp_path):
    from safetensors.torch import save_file

    from tensorrt_llm._torch.modeling_v2.models.beam._tp4 import component_bf16 as bf16
    from tensorrt_llm._torch.modeling_v2.models.beam._tp4 import loader_bf16 as loader

    specs = {}
    tensors = {}
    for kind in ("up", "gate", "down"):
        for index in range(2):
            name = f"model.layers.3.mlp.experts.{index}.{kind}_proj"
            specs[name] = nvfp4.QuantSpec(name, (128, 128), 3, index, f"{kind}_proj", 0)
            tensors[name + ".weight_scale_2"] = torch.tensor(1.0)
            tensors[name + ".input_scale"] = torch.tensor(1.0)
            tensors[name + ".weight"] = torch.zeros(1, dtype=torch.uint8)

    banks = {}

    def bank(name, field):
        return banks.setdefault((name, field), torch.empty(2))

    cls = nvfp4.BeamCheckpointLayoutNvfp4Sm103Tp4
    state = cls.__new__(cls)
    torch.nn.Module.__init__(state)
    state.config = {"num_experts": 2}
    state.mapping = SimpleNamespace(rank=0, world_size=1)
    state.rank, state.layers = 0, (3,)
    state.schedule = SimpleNamespace(is_sparse=lambda layer: True)
    state.specs, state.bank = specs, bank
    state._check_diagnostics_agree = lambda: None
    # Use real scalar reads but stand in for the full model schema and packed weight copies.
    state._validate_catalog = lambda *_: {}
    state._load_tensor = Mock(return_value={})
    monkeypatch.setattr(bf16, "TileReader", lambda: loader.TileReader(tile_bytes=64, pin=False))
    (tmp_path / "config.json").write_text(json.dumps(state.config))
    shard = "weights.safetensors"
    (tmp_path / loader.INDEX_FILE).write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, shard)})
    )
    save_file(tensors, str(tmp_path / shard))

    state.require_grouped_experts = True
    previous = state.load(str(tmp_path))
    assert previous["scalars"][3]["grouped_dispatch"]
    assert previous["bytes_read"] == len(specs) * 2 * 4
    state._load_tensor.reset_mock()
    tensors["model.layers.3.mlp.experts.1.up_proj.input_scale"].fill_(0.5)
    save_file(tensors, str(tmp_path / shard))
    with pytest.raises(nvfp4.LoadError, match="layer 3.*disable decode CUDA graphs") as exc:
        state.load(str(tmp_path))
    assert isinstance(exc.value.__cause__, nvfp4.CheckpointFormatError)
    state._load_tensor.assert_not_called()
    assert state.usable and state.load_record is previous and state._grouped_layers == {3}
    assert bank("layers.3.experts.up", "g").tolist() == [1.0, 1.0]

    state.require_grouped_experts = False
    record = state.load(str(tmp_path))
    assert not record["scalars"][3]["grouped_dispatch"]
    assert state._load_tensor.call_count == len(specs)
    assert state._grouped_layers == set()
    assert state._shared_fc1[3] == [True, False]
    assert bank("layers.3.experts.up", "g").tolist() == [1.0, 2.0]


def _swizzled(linear: torch.Tensor) -> torch.Tensor:
    """Per-expert 128x4-swizzled bytes of linear block scales ``[E, rows, cols]``."""
    return torch.stack(
        [torch.ops.trtllm.block_scale_interleave(sf).reshape(-1) for sf in linear.unbind(0)]
    )


#: From here up, silu(x) == x in fp32 for every formulation (exp(-x) < 2**-43, so 1 + exp(-x)
#: and tanh(x / 2) round to 1): the operator's activation and the reference's agree exactly.
SILU_EXACT_FROM = 30.0


def _make_layer(seed: int, saturated: bool) -> SimpleNamespace:
    """One generated sparse layer at checkpoint scale: banks, operands and scalars.

    ``saturated``: gate codes without sign and a larger gate/up ``weight_scale_2``, so that with
    non-negative inputs every gate output is at least ``SILU_EXACT_FROM``; the FC2 input scale
    keeps the larger activations' block scales inside the E4M3 range.
    """
    g = torch.Generator().manual_seed(seed)
    dev = torch.device("cuda")

    def codes(*shape, unsigned=False):
        c = torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)
        if unsigned:
            c &= 0x77  # both E2M1 sign bits clear
        return c.to(dev)

    def linear_sf(*shape):
        sf = torch.randint(0x28, 0x48, shape, dtype=torch.uint8, generator=g)
        sf[:, 0, 0] = 0  # one all-zero block scale per expert
        return sf.to(dev)

    up_sf, gate_sf = (
        linear_sf(EXPERTS, INTER, HIDDEN // 16),
        linear_sf(EXPERTS, INTER, HIDDEN // 16),
    )
    state = _operand_state(EXPERTS, INTER, HIDDEN, device="cuda")
    bank = state.expert_bank(3)
    bank["up"]["weight"].copy_(codes(EXPERTS, INTER, HIDDEN // 2))
    bank["gate"]["weight"].copy_(codes(EXPERTS, INTER, HIDDEN // 2, unsigned=saturated))
    bank["up"]["weight_scale"].copy_(_swizzled(up_sf))
    bank["gate"]["weight_scale"].copy_(_swizzled(gate_sf))
    bank["down"]["weight"].copy_(codes(EXPERTS, HIDDEN, INTER // 2))
    bank["down"]["weight_scale"].copy_(_swizzled(linear_sf(EXPERTS, HIDDEN, INTER // 16)))
    one = torch.ones(EXPERTS, dtype=torch.float32)
    s1 = one * 0.0123
    s2 = one * (0.5 if saturated else 0.0625)
    w2_fc1 = (torch.rand(EXPERTS, generator=g) * 3e-3 + (1e-2 if saturated else 1e-3)).float()
    w2_fc2 = (torch.rand(EXPERTS, generator=g) * 1e-3 + 1e-3).float()
    scales = {
        "gate": {"input_scale": s1, "weight_scale_2": w2_fc1},
        "up": {"input_scale": s1, "weight_scale_2": w2_fc1},
        "down": {"input_scale": s2, "weight_scale_2": w2_fc2},
    }
    assert nvfp4._supports_grouped_scales(scales)
    state._load_scalars(3, scales, grouped=True)
    return SimpleNamespace(bank=bank, operands=state.expert_operands(3))


@pytest.fixture(scope="module")
def generated_layer():
    if not _sm103():
        pytest.skip("the NVFP4 grouped GEMM runs on sm_103")
    return _make_layer(11, saturated=False)


@pytest.fixture(scope="module")
def saturated_layer():
    if not _sm103():
        pytest.skip("the NVFP4 grouped GEMM runs on sm_103")
    return _make_layer(12, saturated=True)


def _reference(layer, h, ids, weights):
    """The host-enumerated reference provider: per-route outputs, combined partial, gate outputs."""
    from tensorrt_llm._torch.modeling_v2.models.beam import dispatch_combine
    from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4 import (
        expert,  # noqa: E501
    )

    routes = torch.empty(h.shape[0], TOP_K, HIDDEN, dtype=torch.bfloat16, device=h.device)
    calls = []
    for e in ids.unique().tolist():
        tokens, slots = (ids == e).nonzero(as_tuple=True)
        gate = layer.bank["gate"]
        packed, scale = expert._quantize(h[tokens], gate, e)
        calls.append(expert._gemm(packed, scale, gate, e))
        routes[tokens, slots] = expert.nvfp4_swiglu_expert(h[tokens], layer.bank, e, True)

    def provider(expert_id, rows):
        return expert.nvfp4_swiglu_expert(rows, layer.bank, expert_id, True)

    local = dispatch_combine.dispatch_and_combine(h, ids, weights, provider)
    return routes, local, torch.cat([call.reshape(-1) for call in calls])


def _record_routes(h, ids, weights, operands, *, tune_max_rows, record):
    from unittest.mock import patch

    combine = routed_experts._compiled_ordered_combine

    def observe(routes, ids, weights):
        record["routes"] = routes
        return combine(routes, ids, weights)

    with patch.object(routed_experts, "_compiled_ordered_combine", observe):
        return routed_experts.nvfp4_routed_experts(
            h, ids, weights, operands, tune_max_rows=tune_max_rows
        )


def _case(tokens: int, pattern: str, seed: int, device="cuda", non_negative=False) -> tuple:
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(tokens, HIDDEN, generator=g) * 0.7
    h = (h.abs() + 0.05 if non_negative else h).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(EXPERTS, generator=g)[:TOP_K] for _ in range(tokens)])
    weights = torch.rand(tokens, TOP_K, generator=g)
    if pattern == "concentrated":  # every token selects expert 0, in different slots
        for t in range(tokens):
            if not bool((ids[t] == 0).any()):
                ids[t, t % TOP_K] = 0
    elif pattern == "few_experts":  # experts 8..15 selected by no token
        ids = torch.stack([torch.randperm(8, generator=g) for _ in range(tokens)])
    elif pattern == "zero_weights":
        weights[:, ::3] = 0.0
    weights = weights / weights.sum(-1, keepdim=True).clamp(min=1e-20)
    return h.to(device), ids.to(device), weights.float().to(device)


@cpu_only
@pytest.mark.parametrize("bad_id", [-1, EXPERTS, 1])
def test_invalid_expert_selection_is_rejected(bad_id):
    h, ids, weights = _case(1, "random", seed=0, device="cpu")
    ids[0] = torch.arange(TOP_K)
    ids[0, 0] = bad_id
    operands = _operand_state(EXPERTS).expert_operands(3)
    with pytest.raises(AssertionError, match="duplicate expert|expert out of range"):
        op.is_valid(h, ids, weights, operands, tune_max_rows=TOP_K)


@needs_sm103
@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
def test_batched_routes_equal_each_token_alone_and_combine_exactly(generated_layer, cell):
    tokens = cell.spec["tokens"]
    h, ids, weights = _case(**cell.spec, seed=cell.seed_base())
    # A slice with row padding must give the same result as dense single-token inputs.
    h = torch.nn.functional.pad(h, (0, 16))[:, :HIDDEN]
    record = {}
    local = _record_routes(
        h, ids, weights, generated_layer.operands, tune_max_rows=8 * 1024, record=record
    )
    # Each token alone through the provider: the batch's expansion and dispatch neither mix
    # tokens nor lose a route, and other rows do not change a row's result.
    for t in range(tokens):
        alone = {}
        partial = _record_routes(
            h[t : t + 1],
            ids[t : t + 1],
            weights[t : t + 1],
            generated_layer.operands,
            tune_max_rows=8 * 1024,
            record=alone,
        )
        assert torch.equal(alone["routes"][0], record["routes"][t]), t
        assert torch.equal(partial[0], local[t]), t
    # The combination of the provider's own routes is the source's, exactly.
    provider_routes = _routes_provider(record["routes"].cpu(), ids.cpu())
    exact = beam_dispatch_combine.reference(
        _token_hidden(tokens, HIDDEN), ids.cpu(), weights.cpu(), provider_routes, SCALING
    )
    assert torch.equal(local.cpu(), exact)


@needs_sm103
@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
def test_provider_equals_the_reference_provider_where_silu_is_exact(
    saturated_layer,
    cell,
    certifying,  # noqa: F811
):
    """Every gate output at least ``SILU_EXACT_FROM``: both activations compute silu(x) = x.

    The operator's fused activation and the reference's ``swiglu_fp32`` then agree exactly, so
    any difference is in the operands, the projections, the rounding points or the activation
    quantization. Outside that range the two SiLU evaluations may differ in the last fp32 bit;
    the real-checkpoint replays compare that path against the entry provider.
    """
    certifying(op)
    h, ids, weights = _case(**cell.spec, seed=cell.seed_base(), non_negative=True)
    record = {}
    local = _record_routes(
        h, ids, weights, saturated_layer.operands, tune_max_rows=8 * 1024, record=record
    )
    ref_routes, ref_local, gates = _reference(saturated_layer, h, ids, weights)
    assert float(gates.float().min()) >= SILU_EXACT_FROM, float(gates.float().min())
    assert torch.equal(record["routes"], ref_routes)
    assert torch.equal(local, ref_local)
    expected = op.reference(h, ids, weights, saturated_layer.operands, tune_max_rows=8 * 1024)
    # The exact checks above use native GEMMs on both sides. PyTorch sums FC1 in a
    # different order over 5120 columns. A BF16 rounding difference can change the
    # FP4 input to FC2. On GB300 at 129 tokens this reached two rows and 5.1e-4
    # relative RMS. Use one BF16 unit RMS and four at row scale for the outliers.
    assert_within_ulp(local, expected, element_ulp=4.0, rms_ulp=1.0)


@needs_sm103
def test_provider_applies_silu_to_signed_gates(generated_layer):
    """Check SiLU where replacing it with the identity changes the expert output."""
    h, ids, weights = _case(tokens=1, pattern="random", seed=13)
    _, _, gates = _reference(generated_layer, h, ids, weights)
    assert ((-1 < gates) & (gates < 0)).any()
    assert ((0 < gates) & (gates < 1)).any()

    operands = generated_layer.operands
    local = op(h, ids, weights, operands, tune_max_rows=8 * 1024)
    expected = op.reference(h, ids, weights, operands, tune_max_rows=8 * 1024)
    # SiLU rounding can change the FP4 input to FC2. Use the same BF16 limits as above.
    assert_within_ulp(local, expected, element_ulp=4.0, rms_ulp=1.0)


@needs_sm103
def test_padding_and_slot_order_leave_real_rows_unchanged(generated_layer):
    h, ids, weights = _case(24, "random", seed=3)
    base = routed_experts.nvfp4_routed_experts(
        h, ids, weights, generated_layer.operands, tune_max_rows=8 * 1024
    )
    # Executor padding: extra rows of a dummy token appended after the real ones.
    pad_h, pad_ids, pad_w = _case(8, "random", seed=4)
    padded = routed_experts.nvfp4_routed_experts(
        torch.cat([h, torch.zeros_like(pad_h)]),
        torch.cat([ids, pad_ids]),
        torch.cat([weights, pad_w]),
        generated_layer.operands,
        tune_max_rows=8 * 1024,
    )
    assert torch.equal(padded[:24], base)
    # The router's slot order is not the combination's order.
    perm = torch.stack([torch.randperm(TOP_K) for _ in range(24)]).cuda()
    permuted = routed_experts.nvfp4_routed_experts(
        h,
        ids.gather(1, perm),
        weights.gather(1, perm),
        generated_layer.operands,
        tune_max_rows=8 * 1024,
    )
    assert torch.equal(permuted, base)


@needs_sm103
def test_compiled_combine_preserves_rounding_and_order():
    ids, weights = _routing(17, 256, 7)
    routes = _cancelling_routes(17, HIDDEN, 7)
    expected = routed_experts.ordered_combine(routes, ids, weights)
    actual = routed_experts._compiled_ordered_combine(routes.cuda(), ids.cuda(), weights.cuda())
    assert torch.equal(actual.cpu().view(torch.int16), expected.view(torch.int16))


@needs_sm103
@pytest.mark.parametrize("tokens", [32, 129])
def test_provider_reads_nothing_back_captures_and_replays_current_inputs(generated_layer, tokens):
    h, ids, weights = _case(tokens, "random", seed=5)
    static = {"h": h.clone(), "ids": ids.clone(), "w": weights.clone()}
    out = torch.empty(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")

    def step():
        out.copy_(
            routed_experts.nvfp4_routed_experts(
                static["h"],
                static["ids"],
                static["w"],
                generated_layer.operands,
                tune_max_rows=8 * 1024,
            )
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
        torch.cuda.set_sync_debug_mode("error")
        try:
            step()  # warm: no synchronizing call anywhere in the provider
        finally:
            torch.cuda.set_sync_debug_mode("default")
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for seed, pattern in ((6, "random"), (7, "concentrated"), (8, "zero_weights")):
        h2, ids2, w2 = _case(tokens, pattern, seed=seed)
        static["h"].copy_(h2)
        static["ids"].copy_(ids2)
        static["w"].copy_(w2)
        graph.replay()
        eager = routed_experts.nvfp4_routed_experts(
            h2, ids2, w2, generated_layer.operands, tune_max_rows=8 * 1024
        )
        torch.cuda.synchronize()
        assert torch.equal(out, eager), pattern


@needs_sm103
def test_consecutive_calls_do_not_share_output_storage(generated_layer):
    h, ids, weights = _case(16, "random", seed=9)
    first = routed_experts.nvfp4_routed_experts(
        h, ids, weights, generated_layer.operands, tune_max_rows=8 * 1024
    )
    kept = first.clone()
    h2, ids2, w2 = _case(16, "concentrated", seed=10)
    second = routed_experts.nvfp4_routed_experts(
        h2, ids2, w2, generated_layer.operands, tune_max_rows=8 * 1024
    )
    assert first.data_ptr() != second.data_ptr()
    assert torch.equal(first, kept)
