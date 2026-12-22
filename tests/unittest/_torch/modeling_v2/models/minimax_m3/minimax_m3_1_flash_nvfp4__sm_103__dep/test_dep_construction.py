# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A construction of the MiniMax-M3.1-Flash sm_103 DEP ModelCore that raises (in the base constructor, at the MoE
refusal or in a later area's `install`) gives every process-wide value its areas set back its previous value and
raises the original error; one that succeeds keeps them. The attention, layers and spec areas run for real on stub
ops and a stub model; the MegaMoE area, whose kernel imports need a GPU build, is a stand-in. CPU only."""

import inspect
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.models.modeling_dspark import MiniMaxDSparkForCausalLM
from tensorrt_llm._torch.modules.rms_norm import RMSNorm

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        handoff,
        modeling,
        process_state,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.attention import (  # noqa: E501
        backend as attention_backend,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.attention import (  # noqa: E501
        producer,
        q8kv4_decode,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.layers import (  # noqa: E501
        decoder,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.layers.kernels import (  # noqa: E501
        m31_router_chain,
        solopt_mxfp8_pins,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.spec import (  # noqa: E501
        block_verify,
        lmhead_tp,
        markov,
        markov_vp,
        sampler,
        tail,
        worker,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as sampler_flashinfer
from tensorrt_llm._torch.speculative import dspark as spec_dspark
from tensorrt_llm._torch.speculative import interface as spec_interface

pytestmark = pytest.mark.cpu_only

_WORLD_SIZE = 32
_DRAFT_LEN = 7


class _ConstructionFailed(Exception):
    pass


# Every process-wide value the attention, layers and spec areas set during a construction. Listed here rather than
# taken from the areas' `process_state`, so a value an area sets without declaring it fails the test.
_SHARED_SLOTS = (
    (sampler_flashinfer, "_TOP_P_RENORM_OVERRIDE"),
    (sampler_flashinfer, "_SOFTMAX_OVERRIDE"),
    (sampler_flashinfer, "_COMPUTE_PROBS_OVERRIDE"),
    (spec_interface, "_PADDING_FILL_OVERRIDE"),
    (spec_interface, "_CHEAP_PADDING_ROWS"),
    (spec_dspark, "_ANCESTRAL_BLOCK_OVERRIDE"),
)
_OWN_SLOTS = (
    (sampler._State, "topp_op"),
    (sampler._State, "topp_ws_bytes"),
    (sampler._State, "softmax_op"),
    (sampler._State, "fill_op"),
    (markov._Ops, "pick"),
    (markov._Ops, "draw"),
    (markov._Ops, "proposal"),
    (block_verify._Ops, "residual"),
    (block_verify._Ops, "emit"),
    (block_verify._Ops, "assemble"),
    (handoff, "_GEMM_OVERRIDE"),
    (m31_router_chain, "_LANE_WEIGHTS"),
)
_CONTAINER_SLOTS = (
    (q8kv4_decode, "_configured", list),
    (lmhead_tp, "_WIDE", list),
    (markov_vp, "_NUM_POS", list),
    (solopt_mxfp8_pins, "_WF_EPILOGUE", list),
    (m31_router_chain, "_CLUSTER_OK", dict),
)


class _StockKernel:
    pass


class _DepKernel:
    pass


class _MegaMoeArea:
    """Stands in for the MegaMoE area: `prepare` sets the op's kernel class on `op`, a stand-in for the op module."""

    def __init__(self, op):
        self.op = op

    def process_state(self):
        return ((self.op, "BlackwellInferenceMegaMoE"),)

    def prepare(self, plan) -> None:
        self.op.BlackwellInferenceMegaMoE = _DepKernel

    def install(self, model, plan):
        return {}


def _drafter_backbone():
    """The drafter's backbone norms as the shared loader builds them, Gemma; the spec area builds them plain."""

    def norm():
        return RMSNorm(hidden_size=8, eps=1e-6, dtype=torch.bfloat16, use_gemma=True)

    return SimpleNamespace(
        norm=norm(),
        layers=[SimpleNamespace(input_layernorm=norm(), post_attention_layernorm=norm())],
    )


class _Drafter(MiniMaxDSparkForCausalLM):
    """The MiniMax DSpark drafter as its constructor leaves it, for what the construction reads: its backbone norms
    and, with ``markov_head``, its head set, whose config declares the Markov head that `load_weights` loads later."""

    def __init__(self, markov_head: bool = False):
        torch.nn.Module.__init__(self)
        if markov_head:
            self._init_dspark_heads(SimpleNamespace(dspark_markov_rank=256))
        self.model = _drafter_backbone()


class _Ops:
    """The family ops the sampler, the ancestral block and the router chain take at load."""

    def __getattr__(self, name):
        return lambda *args, **kwargs: 0


def _sentinel(name: str):
    return SimpleNamespace(sentinel=name)


@pytest.fixture
def previous(monkeypatch):
    """Give every slot a value of its own before the construction; returns (slot -> value, slot -> contents)."""
    values, contents = {}, {}
    for holder, name in _SHARED_SLOTS + _OWN_SLOTS:
        value = _sentinel(name)
        monkeypatch.setattr(holder, name, value)
        values[(holder, name)] = value
    for holder, name, kind in _CONTAINER_SLOTS:
        value = kind([_sentinel(name)]) if kind is list else kind({"previous": _sentinel(name)})
        monkeypatch.setattr(holder, name, value)
        values[(holder, name)] = value
        contents[(holder, name)] = kind(value)
    return values, contents


def _changed(values, contents):
    """The names of the slots whose value differs from the one the fixture gave them."""
    changed = []
    for slot, value in values.items():
        now = getattr(*slot)
        if now is not value or (slot in contents and now != contents[slot]):
            changed.append(slot[1])
    return changed


@pytest.fixture
def prepared_sums(monkeypatch):
    """Block verification's `install` makes its look-ahead sums' streams on the current device, which needs a GPU:
    records each call's (device, positions) instead, the current device being 1."""
    prepared = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(
        block_verify,
        "prepare_look_ahead_sums",
        lambda device, positions: prepared.append((device, positions)),
    )
    return prepared


@pytest.fixture
def construct(monkeypatch, prepared_sums):
    """Construct the ModelCore with the base model, the deployment checks and the device-only steps stubbed. Returns
    (run(fail), the MegaMoE op stand-in, what was set when the failing step ran); `fail` is the step that raises:
    "base", "refusal", "install" (the spec area's, the last) or "none". `run(..., dspark=True)` builds the model with
    an in-tree `DSparkWorker` and a drafter whose Markov head is declared but not loaded, and installs the real DSpark
    worker on them."""
    install_dspark_worker = worker.install
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 3))
    monkeypatch.setattr(modeling, "deployment_mismatch", lambda *args: None)
    monkeypatch.setattr(modeling, "megamoe_cap_refusal", lambda *args: None)
    plan = SimpleNamespace(megamoe_per_rank_cap=64, world_size=_WORLD_SIZE, rank=0)
    monkeypatch.setattr(modeling, "DepPlan", SimpleNamespace(from_model_config=lambda config: plan))
    monkeypatch.setattr(
        modeling, "get_text_config", lambda config: SimpleNamespace(num_experts_per_tok=8)
    )
    monkeypatch.setattr(modeling, "get_moe_layer_ids", lambda config: (None, []))
    op = SimpleNamespace(BlackwellInferenceMegaMoE=_StockKernel)
    areas = dict(modeling._AREAS)
    areas["megamoe"] = _MegaMoeArea(op)
    monkeypatch.setattr(modeling, "_AREAS", tuple(areas.items()))

    # The areas' native ops and the Q8KV4 build options.
    monkeypatch.setattr(sampler, "family_ops", _Ops)
    monkeypatch.setattr(markov, "family_ops", _Ops)
    monkeypatch.setattr(m31_router_chain, "_ops", _Ops)
    monkeypatch.setattr(q8kv4_decode, "decode_options", lambda world_size: ("options", world_size))
    # One sparse layer the producer takes (so the attention area sets the weight-first epilogue), and the model's
    # own modules left as they are.
    monkeypatch.setattr(producer, "layer_decline_reason", lambda attn: None)
    monkeypatch.setattr(attention_backend, "use_dep_backend", lambda attn: False)
    monkeypatch.setattr(decoder, "install", lambda layers: {"layers": len(layers)})
    monkeypatch.setattr(worker, "install", lambda model: True)
    monkeypatch.setattr(tail, "install", lambda spec_worker: True)
    # Block verification binds the ModelCore's ops (stand-ins here) and installs on the stub worker below.
    monkeypatch.setattr(
        block_verify,
        "bind",
        lambda ops: [
            setattr(block_verify._Ops, name, _sentinel(f"bound {name}"))
            for name in ("residual", "emit", "assemble")
        ],
    )

    at_failure = {}

    def run(fail: str, values=None, contents=None, dspark=False):
        def record():
            if values is not None:
                at_failure["changed"] = _changed(values, contents)
            at_failure["kernel"] = op.BlackwellInferenceMegaMoE

        def base_init(self, model_config):
            torch.nn.Module.__init__(self)
            if fail == "base":
                record()
                raise _ConstructionFailed
            layer = SimpleNamespace(
                self_attn=SimpleNamespace(is_sparse_attention_layer=True, layer_idx=0, o_proj=None)
            )
            self.model = SimpleNamespace(layers=[layer])
            self.spec_worker = SimpleNamespace(
                max_draft_len=_DRAFT_LEN,
                # Installed only if it takes the fixed-proposal lengths (the count the construction records).
                enable_block_verify_override=lambda verify: (
                    "prob_lens" in inspect.signature(verify).parameters
                ),
                enable_batch_slot_writes=lambda enabled: True,
            )
            self.draft_model = _Drafter()
            if dspark:
                self.spec_worker = spec_dspark.DSparkWorker.__new__(spec_dspark.DSparkWorker)
                self.spec_worker.spec_config = SimpleNamespace(max_draft_len=_DRAFT_LEN)
                self.draft_model = _Drafter(markov_head=True)

        def refusals(*args):
            if fail == "refusal":
                record()
                return ["layer 0: not MegaMoE"]
            return []

        def failing_install(model):
            record()
            raise _ConstructionFailed

        monkeypatch.setattr(modeling.MiniMaxM3VLForConditionalGeneration, "__init__", base_init)
        # The stock post-construction steps (quantization, weight creation and pipeline-parallel pruning) need a real
        # model; these tests cover only what the ModelCore's own constructor sets.
        for hook in ("__post_init__", "__pp_init__"):
            monkeypatch.setattr(
                modeling.MiniMaxM3VLForConditionalGeneration, hook, lambda self: None
            )
        monkeypatch.setattr(modeling, "moe_identity_refusals", refusals)
        if fail == "install":
            monkeypatch.setattr(worker, "install", failing_install)
        elif dspark:
            monkeypatch.setattr(worker, "install", install_dspark_worker)
        model_config = SimpleNamespace(
            mapping=None,
            moe_backend=None,
            spec_config=None,
            quant_config=None,
            sparse_attention_config=None,
            pretrained_config=None,
        )
        return modeling.ModelingV2MiniMaxM31FlashNvfp4Sm103Dep(model_config)

    return run, op, at_failure


_ERRORS = {"base": _ConstructionFailed, "refusal": RuntimeError, "install": _ConstructionFailed}


@pytest.mark.parametrize("fail", ["base", "refusal", "install"])
def test_failed_construction_restores_every_process_wide_value(construct, previous, fail):
    run, op, at_failure = construct
    values, contents = previous
    with pytest.raises(_ERRORS[fail]):
        run(fail, values, contents)

    # The construction had set them when it raised.
    expected = {name for _, name in _SHARED_SLOTS} | {"_configured", "_WIDE", "topp_op", "pick"}
    if fail == "install":
        expected |= {"_WF_EPILOGUE", "_CLUSTER_OK", "_LANE_WEIGHTS", "_GEMM_OVERRIDE"}
    assert expected <= set(at_failure["changed"])
    assert at_failure["kernel"] is _DepKernel

    assert _changed(values, contents) == []
    assert op.BlackwellInferenceMegaMoE is _StockKernel


@pytest.mark.parametrize("fail", ["base", "install"])
def test_failed_construction_keeps_a_kernel_class_set_earlier(construct, previous, fail):
    run, op, _ = construct
    op.BlackwellInferenceMegaMoE = _DepKernel
    with pytest.raises(_ConstructionFailed):
        run(fail)
    assert op.BlackwellInferenceMegaMoE is _DepKernel


def test_successful_construction_keeps_its_process_wide_values(construct, previous, prepared_sums):
    run, op, _ = construct
    model = run("none")
    assert model._dep_plan.world_size == _WORLD_SIZE
    assert sampler_flashinfer._TOP_P_RENORM_OVERRIDE is sampler.top_p_renorm
    assert sampler_flashinfer._SOFTMAX_OVERRIDE is sampler.softmax
    assert sampler_flashinfer._COMPUTE_PROBS_OVERRIDE is sampler.compute_probs
    assert spec_interface._PADDING_FILL_OVERRIDE is sampler.pad_rows_fill
    assert spec_interface._CHEAP_PADDING_ROWS is True
    assert spec_dspark._ANCESTRAL_BLOCK_OVERRIDE is markov.draw_block
    assert handoff._GEMM_OVERRIDE is solopt_mxfp8_pins.handoff_gemm
    assert lmhead_tp._WIDE == [lmhead_tp.WIDE_GROUP[_WORLD_SIZE]]
    assert markov_vp._NUM_POS == [_DRAFT_LEN]
    assert block_verify._Ops.residual.sentinel == "bound residual"
    assert model._dep_installed["spec"]["block verification"] == 1
    assert prepared_sums == [(1, _DRAFT_LEN - 1)]
    assert model.draft_model.draft_kv_dtype is torch.float8_e4m3fn
    assert model._dep_installed["spec"]["FP8 draft KV pool"] == 1
    assert model._dep_installed["spec"]["plain drafter backbone norms"] == 3
    backbone = model.draft_model.model
    for norm in (backbone.norm, *vars(backbone.layers[0]).values()):
        assert not norm.use_gemma
        assert torch.equal(norm.weight, torch.ones_like(norm.weight))
    assert op.BlackwellInferenceMegaMoE is _DepKernel


def test_construction_installs_the_dspark_worker_before_the_drafter_loads(construct, previous):
    # The drafter's Markov head weights arrive with load_weights, after the construction installs the worker.
    run, _, _ = construct
    model = run("none", dspark=True)
    assert type(model.spec_worker) is worker.DepDSparkWorker
    assert model.draft_model.declares_markov_head and not model.draft_model.has_markov_head
    assert model._dep_installed["spec"]["DSpark worker"] == 1
    assert markov_vp._NUM_POS == [_DRAFT_LEN]
    with pytest.raises(RuntimeError, match="declared a Markov head but loaded none"):
        worker.check_loaded(model.draft_model)


def test_areas_declare_the_values_their_construction_sets():
    declared = {
        slot for name, area in modeling._AREAS if name != "megamoe" for slot in area.process_state()
    }
    expected = set(_SHARED_SLOTS + _OWN_SLOTS) | {
        (holder, name) for holder, name, _ in _CONTAINER_SLOTS
    }
    assert declared == expected


def test_snapshot_restores_containers_in_place():
    holder = SimpleNamespace(items=[1, 2], table={"a": 1}, seen={1}, value=3)
    items, table, seen = holder.items, holder.table, holder.seen
    snapshot = process_state.Snapshot(
        ((holder, "items"), (holder, "table"), (holder, "seen"), (holder, "value"))
    )
    items[:] = [9]
    table["b"] = 2
    seen.add(2)
    holder.value = 4
    holder.items = [7]
    snapshot.restore()
    assert holder.items is items and items == [1, 2]
    assert holder.table is table and table == {"a": 1}
    assert holder.seen is seen and seen == {1}
    assert holder.value == 3
