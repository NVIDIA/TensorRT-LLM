# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deepseek default target's per-rank weight shares under static EPLB, checked on the CPU.

Under static EPLB a rank holds a contiguous range of expert slots, and each slot holds the
expert the load balancer's placement puts there, possibly an expert another slot also holds.
The checks reuse the shares test's synthetic checkpoint and its world-size-1 oracle
(``test_modeling_v2_deepseek_default_shards``): the slots tile every expert of every routed
layer, and ``load`` fills each slot with exactly the oracle's tensors for its expert, reading
each expert once per slot that holds it. Under online EPLB ``load`` also hands each layer's
balancer handle this rank's share of the experts.
"""

from __future__ import annotations

import inspect
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from test_modeling_v2_deepseek_default_shards import (
    _TINY,
    _WS1,
    _assert_slot_scales_are_the_expert_products,
    _Checkpoint,
    _default_core,
    _layout_id,
    _mapping,
    _ranks,
    _tiny,
    _tiny_keys,
)
from torch import nn

from tensorrt_llm._torch.distributed import communicator
from tensorrt_llm._torch.modeling_v2.catalog.moe import trtllm_gen_nvfp4_moe as nvfp4_op
from tensorrt_llm._torch.modeling_v2.eplb import eplb as eplb_runtime
from tensorrt_llm._torch.modeling_v2.eplb.eplb import EplbLayer, EplbLayers, EplbSlots, TokenView
from tensorrt_llm._torch.modeling_v2.models.deepseek_v3 import routing
from tensorrt_llm._torch.modeling_v2.models.deepseek_v3.r1_0528_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v3.r1_0528_nvfp4__sm_10x__default import (
    weights as D,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v3.r1_0528_nvfp4__sm_10x__default.modeling import (  # noqa: E501
    ModelingV2DeepseekR10528Nvfp4Sm10xDefault,
    _DpRows,
)
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _one_torch_thread():
    """These checks run many small tensor ops: one torch thread a process keeps them from
    contending with the other test processes of a shared CPU node."""
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(saved)


_EPLB_LAYOUTS = sorted(routing._EPLB_LAYOUTS)


def _load_cases() -> list:
    """The (layout, mtp) cases of the load checks. Up to dep8 every layout with and without
    the MTP layer; at wide EP, dep16 (the first alltoall layout) and dep36 (the EPLB-only
    one) with the MTP layer, which loads the trunk's layers as well. Dep32 splits its slots
    the way dep36 does, and every layout's slot windows are checked above."""
    cases = []
    for layout in _EPLB_LAYOUTS:
        ws = layout[0]
        if ws <= 8:
            cases += [pytest.param(layout, False, id=f"{_layout_id(layout)}-no_mtp")]
        if ws <= 8 or ws in (16, 36):
            cases += [pytest.param(layout, True, id=f"{_layout_id(layout)}-mtp")]
    return cases


def _placement(layer: int, num_experts: int, ep_size: int, spare: int) -> list[int]:
    """A placement unlike the default one: the experts shuffled per layer, then `spare`
    more slots a rank holding other experts again -- on rank 0 a second copy of an expert
    it already holds."""
    order = torch.randperm(num_experts, generator=torch.Generator().manual_seed(layer)).tolist()
    per_rank = num_experts // ep_size
    out = []
    for rank in range(ep_size):
        own = order[rank * per_rank : (rank + 1) * per_rank]
        extra = [order[(rank * per_rank + per_rank + k) % num_experts] for k in range(spare)]
        if rank == 0:
            extra[0] = own[0]
        out += own + extra
    return out


def _eplb_core(layout, rank: int, cfg, mtp: bool, spare: int = 2, updates: int = 0):
    """`_default_core` under EPLB, static unless `updates` layers move per forward: the
    config names the architecture the engine balances, and the load balancer config places
    the experts of every routed layer."""
    ep = layout[3]
    layers = range(cfg.first_k_dense_replace, cfg.num_hidden_layers + int(mtp))
    assignments = {i: _placement(i, cfg.n_routed_experts, ep, spare) for i in layers}
    pretrained = SimpleNamespace(**vars(cfg), architectures=["DeepseekV3ForCausalLM"])
    core = SimpleNamespace(
        model_config=SimpleNamespace(
            pretrained_config=pretrained,
            mapping=_mapping(layout, rank),
            torch_dtype=torch.bfloat16,
            spec_config=object() if mtp else None,
            moe_load_balancer=MoeLoadBalancerConfig(
                num_slots=cfg.n_routed_experts + ep * spare,
                initial_global_assignments=assignments,
                layer_updates_per_iter=updates,
            ),
        ),
        eplb_layers={},
    )
    core.dims = D.MODEL_WEIGHTS.dims(core)
    return core, assignments


@pytest.mark.parametrize("layout", _EPLB_LAYOUTS, ids=_layout_id)
def test_eplb_slots_hold_the_placed_experts(layout):
    """Rank r holds slots [r * S, (r + 1) * S) of every routed layer, S = num_slots / ep,
    and each slot the expert the placement puts there; together the ranks hold every
    expert of every layer, the MTP layer's included."""
    cfg = _tiny(layout)
    ep = layout[3]
    held: dict = {}
    for rank in range(layout[0]):
        core, assignments = _eplb_core(layout, rank, cfg, mtp=True)
        d = core.dims
        local = (cfg.n_routed_experts + 2 * ep) // ep
        assert (d.eplb, d.num_slots, d.local_slots, d.slot_offset) == (
            "static",
            local * ep,
            local,
            rank * local,
        )
        for i, placement in assignments.items():
            mine = tuple(placement[rank * local : (rank + 1) * local])
            assert d.slots[i].slot_experts == mine, (layout, rank, i)
            held.setdefault(i, set()).update(mine)
    assert all(experts == set(range(cfg.n_routed_experts)) for experts in held.values())


@pytest.mark.parametrize("layout, mtp", _load_cases())
def test_eplb_load_fills_every_slot_with_its_expert(layout, mtp, monkeypatch):
    """`load` under static EPLB: coverage holds both ways, a rank reads each expert's
    tensors once per slot that holds it and no expert it does not hold, and every slot
    holds exactly what the world-size-1 table, which has no EPLB, loads for that slot's
    expert."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a, **k: None)
    cfg = _tiny(layout)
    keys = _tiny_keys(cfg)
    oracle = _default_core(_WS1, 0, cfg, mtp)
    oracle.manifest = D.MODEL_WEIGHTS.manifest(oracle)
    for rank in _ranks(layout[0]):
        core, assignments = _eplb_core(layout, rank, cfg, mtp)
        d = core.dims
        core.w = D.MODEL_WEIGHTS.declare(d)
        lm_head = nn.Parameter(torch.empty(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16))
        params = [("lm_head.weight", lm_head)] + [(f"model.w.{k}", p) for k, p in core.w.items()]
        model = SimpleNamespace(
            model=core, lm_head=SimpleNamespace(weight=lm_head), named_parameters=lambda: params
        )
        ckpt = _Checkpoint(cfg, keys)
        D.MODEL_WEIGHTS.load(model, ckpt)
        # Every key has left the dict: unread ones at the start, read ones after their last read.
        assert not set(ckpt.keys()), sorted(ckpt.keys())[:4]

        _assert_slot_scales_are_the_expert_products(core)
        reads = Counter(k for k, _, _ in ckpt.reads)
        for i in assignments:
            mine = d.slots[i].slot_experts
            names = _slot_names(i, cfg)
            assert tuple(D.MODEL_WEIGHTS.slot_weights(core, i)) == names, i
            for e in range(cfg.n_routed_experts):
                key = f"model.layers.{i}.mlp.experts.{e}.down_proj.weight"
                assert reads[key] == mine.count(e), (layout, rank, i, e)
            for slot, e in enumerate(mine):
                for name in names:
                    want = _ws1_expert(oracle, cfg, i, name, e)
                    assert torch.equal(core.w[f"l{i}_{name}"][slot], want), (rank, i, slot, name)


def _slot_names(layer: int, cfg) -> tuple[str, ...]:
    """A routed layer's slot weights: the trunk's NVFP4 operands and output scales, the MTP
    layer's bf16 operands."""
    if layer < cfg.num_hidden_layers:
        return ("fc1_w", "fc1_s", "fc2_w", "fc2_s", "out1_scale", "out1_gate_scale", "out2_scale")
    return ("fc1", "fc2")


def _ws1_expert(oracle, cfg, layer: int, name: str, expert: int) -> torch.Tensor:
    """What the world-size-1 table, which has no EPLB, loads into expert `expert`'s slot."""
    ckpt_key, _, cut, transform = oracle.manifest[f"l{layer}_{name}"][expert]
    return D.MODEL_WEIGHTS.read(_Checkpoint(cfg), ckpt_key, cut, transform, oracle)


class _HostSharer:
    """The balancer's host-tensor sharer: keeps the host copies `EplbLayer.share_experts`
    hands it and the experts it only announces."""

    def __init__(self):
        self.copies: dict = {}
        self.announced: set = set()
        self.finalized = 0

    def share_host_tensor_with_shape(self, expert, name, t):
        self.copies[(name, expert)] = t

    def pre_register_host_tensor_with_shape(self, expert, name, dtype, shape):
        self.announced.add((name, expert))

    def finalize_layer_weights(self):
        self.finalized += 1


class _OnlineHandle:
    """A balancer layer handle under online EPLB whose rank keeps host copies of `experts`,
    and whose slot memory needs no move."""

    def __init__(self, experts):
        self.experts = list(experts)
        self.host_tensor_sharer = _HostSharer()

    def is_dynamic_routing(self):
        return True

    def get_load_expert_ids(self):
        return self.experts

    def make_tensor_host_accessible(self, t):
        pass

    def register_weight_slot(self, local, name, t):
        pass


@pytest.mark.parametrize("layout, mtp", _load_cases())
def test_online_eplb_load_hands_over_this_ranks_experts(layout, mtp, monkeypatch):
    """`load` under online EPLB, with the ranks on one node, through each routed layer's
    `EplbLayer`: each rank hands the balancer every slot weight of its share of the experts
    -- each one what the world-size-1 table loads for that expert -- and announces the
    others, reads each of those experts' tensors once more, whether or not a slot already
    did, and coverage still holds both ways. Once the slots are bound, so that the
    balancer may move experts between them, `load` refuses to fill them again."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a, **k: None)
    cfg = _tiny(layout)
    keys = _tiny_keys(cfg)
    oracle = _default_core(_WS1, 0, cfg, mtp)
    oracle.manifest = D.MODEL_WEIGHTS.manifest(oracle)
    experts, ranks = cfg.n_routed_experts, layout[0]
    for rank in _ranks(ranks):
        core, assignments = _eplb_core(layout, rank, cfg, mtp, updates=2)
        d = core.dims
        assert d.eplb == "online"
        share = range(rank * experts // ranks, (rank + 1) * experts // ranks)
        core.eplb_layers = {i: EplbLayer(_OnlineHandle(share), d.slots[i]) for i in assignments}
        core.w = D.MODEL_WEIGHTS.declare(d)
        lm_head = nn.Parameter(torch.empty(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16))
        params = [("lm_head.weight", lm_head)] + [(f"model.w.{k}", p) for k, p in core.w.items()]
        model = SimpleNamespace(
            model=core, lm_head=SimpleNamespace(weight=lm_head), named_parameters=lambda: params
        )
        ckpt = _Checkpoint(cfg, keys)
        D.MODEL_WEIGHTS.load(model, ckpt)
        # Every key has left the dict: unread ones at the start, read ones after their last read.
        assert not set(ckpt.keys()), sorted(ckpt.keys())[:4]

        reads = Counter(k for k, _, _ in ckpt.reads)
        for i, eplb in core.eplb_layers.items():
            names = _slot_names(i, cfg)
            sharer = eplb.balancer_layer.host_tensor_sharer
            assert sharer.finalized == 1, i
            assert set(sharer.copies) == {(n, e) for n in names for e in share}, i
            others = set(range(experts)) - set(share)
            assert sharer.announced == {(n, e) for n in names for e in others}, i
            mine = d.slots[i].slot_experts
            for e in range(experts):
                key = f"model.layers.{i}.mlp.experts.{e}.down_proj.weight"
                assert reads[key] == mine.count(e) + (e in share), (layout, rank, i, e)
            for e in share:
                for name in names:
                    want = _ws1_expert(oracle, cfg, i, name, e)
                    assert torch.equal(sharer.copies[(name, e)], want), (rank, i, e, name)

        for i, eplb in core.eplb_layers.items():
            eplb.bind_slots(D.MODEL_WEIGHTS.slot_weights(core, i))
        with pytest.raises(NotImplementedError, match="online EPLB"):
            D.MODEL_WEIGHTS.load(model, _Checkpoint(cfg, keys))


class _Recording:
    """An online balancer layer that records each step a forward asks of it, by name."""

    def __init__(self, events: list, name: str):
        self.events, self.name = events, name

    def is_dynamic_routing(self) -> bool:
        return True

    def start_wait_gpu_stage(self) -> None:
        self.events.append(f"wait {self.name}")

    def done_wait_gpu_stage(self) -> None:
        self.events.append(f"waited {self.name}")

    def update_statistic_with_global_ids(self, ids, is_first_stage, is_last_stage) -> None:
        self.events.append(
            (f"count {self.name}", ids.flatten().tolist(), is_first_stage, is_last_stage)
        )

    def start_set_cpu_stage(self) -> None:
        self.events.append(f"release {self.name}")

    def done_set_cpu_stage(self) -> None:
        self.events.append(f"join {self.name}")


class _Core:
    """The shell's core: the last trunk layer (60) and the MTP layer (61) registered in an
    `EplbLayers`, and a forward that stands in for the trunk -- in its own scope, as the
    core's is, releasing layer 60 after its expert call as `_experts` does."""

    def __init__(self, events: list):
        self.events = events
        self.eplb = EplbLayers()
        slots = EplbSlots.without_eplb(8, 2, 0)
        self.trunk, self.mtp = (
            self.eplb.add(EplbLayer(_Recording(events, name), slots)) for name in ("60", "61")
        )

    def __call__(self, **kwargs) -> torch.Tensor:
        with self.eplb.forward_scope():
            self.events.append("trunk")
            self.trunk.prepare()
            self.trunk.release()
        return torch.zeros(4, 8)


@pytest.fixture
def draft_core(monkeypatch: pytest.MonkeyPatch) -> _Core:
    """Run the R1 MTP chunk loop on CPU, recording the slot IDs read by each expert call."""
    core = _Core([])
    core.model_config = SimpleNamespace(
        moe_max_num_tokens=2,
        pretrained_config=SimpleNamespace(
            n_group=1, topk_group=1, num_experts_per_tok=1, routed_scaling_factor=1.0
        ),
    )
    core.dims = SimpleNamespace(moe_tp=1, moe_tp_rank=0, moe_ep=2, moe_ep_rank=0)
    monkeypatch.setattr(M, "cublas_mm", lambda chunk, *args: chunk)
    monkeypatch.setattr(M, "noaux_tc_op", lambda logits, *args: (logits, logits.int()))
    monkeypatch.setattr(eplb_runtime, "eplb_route", lambda ids, layer, offset: ids + 1)

    def experts(
        input: torch.Tensor, token_selected_experts: torch.Tensor, **kwargs: object
    ) -> tuple[torch.Tensor]:
        core.events.append(("slots", token_selected_experts.flatten().tolist()))
        return (input,)

    monkeypatch.setattr(M, "fused_moe", experts)
    return core


def _shell_forward(core: _Core, draft_steps: int, fail: bool = False) -> str:
    """Run the production shell and MTP expert calls on the same registered layers each step."""
    weights = SimpleNamespace(eplb=core.mtp, router=None, router_bias=None, moe=None)

    def worker(**kwargs: object) -> str:
        for _ in range(draft_steps):
            if draft_steps == 2:
                # Rank 0 pads its second row. Route expert 6 but exclude it from the count.
                rows = _DpRows.of([1, 2], 1)
                M._mtp_experts(core, weights, torch.tensor([[0], [6], [1], [2]]), rows.tokens)
            else:
                M._mtp_experts(core, weights, torch.arange(3).view(3, 1))
        if fail:
            raise MemoryError("the draft steps ran out of memory")
        return "outputs"

    shell = SimpleNamespace(
        spec_worker=worker,
        model=core,
        logits_processor=SimpleNamespace(forward=lambda *a: core.events.append("logits")),
        lm_head=object(),
        draft_model=object(),
    )
    return ModelingV2DeepseekR10528Nvfp4Sm10xDefault.forward(
        shell,
        attn_metadata=None,
        input_ids=torch.zeros(4, dtype=torch.int32),
        position_ids=torch.zeros(1, 4, dtype=torch.int32),
        spec_metadata=SimpleNamespace(gather_ids=torch.tensor([3])),
    )


@pytest.mark.parametrize(
    "draft_steps", [0, 1, 2], ids=["no_draft", "early_stop", "two_drafts_two_chunks"]
)
def test_the_shell_hands_the_mtp_layer_back_once_after_the_worker(
    draft_core: _Core, draft_steps: int
) -> None:
    assert _shell_forward(draft_core, draft_steps) == "outputs"
    trunk = ["trunk", "wait 60", "waited 60", "release 60", "logits"]
    mtp = ["wait 61", "waited 61"]
    if draft_steps == 1:
        mtp.extend([("count 61", [0, 1], True, False), ("slots", [1, 2])])
        mtp.extend([("count 61", [2], False, False), ("slots", [3])])
    elif draft_steps == 2:
        for step in range(draft_steps):
            mtp.extend([("count 61", [0], step == 0, False), ("slots", [1, 7])])
            mtp.extend([("count 61", [1, 2], False, False), ("slots", [2, 3])])
    if draft_steps:
        mtp.append(("count 61", [], False, True))
    assert draft_core.events == [*trunk, *mtp, "release 61", "join 60", "join 61"]


def test_the_shell_hands_every_layer_back_when_the_worker_raises(draft_core: _Core) -> None:
    with pytest.raises(MemoryError):
        _shell_forward(draft_core, 1, fail=True)
    assert draft_core.events[-4:] == [
        ("count 61", [], False, True),
        "release 61",
        "join 60",
        "join 61",
    ]

    draft_core.events.clear()
    assert _shell_forward(draft_core, 1) == "outputs"
    assert draft_core.events.count("wait 61") == draft_core.events.count("release 61") == 1
    assert ("count 61", [0, 1], True, False) in draft_core.events
    assert draft_core.events.count(("slots", [3])) == 1
    assert draft_core.events[-1] == "join 61"


@pytest.mark.parametrize(
    "counts, rows, want",
    [
        ([3, 5, 0, 5], 5, _DpRows(0, ((0, 3), (5, 10), (10, 10), (15, 20)), (3, 5, 0, 5))),
        ([3, 5, 0, 5], 3, _DpRows(2, ((0, 3), (5, 10), (10, 10), (15, 20)), (3, 5, 0, 5))),
        ([3, 5, 0, 5], 0, _DpRows(5, ((0, 3), (5, 10), (10, 10), (15, 20)), (3, 5, 0, 5))),
        ([4, 4, 4, 4], 4, _DpRows(0, None, (4, 4, 4, 4))),
    ],
    ids=["largest", "smaller", "empty", "equal"],
)
def test_dp_rows_pad_to_the_largest_rank_and_name_the_token_rows(counts, rows, want):
    """Each rank pads its block to the largest count, and the gathered rows that are tokens
    are each rank's first `count` rows of its block; with equal counts nothing is padded and
    every gathered row is a token. A wrong range would skew the online EPLB statistic. Every
    rank's count stays with them, for the alltoall's rounds."""
    assert _DpRows.of(counts, rows) == want


@pytest.fixture
def nvfp4_layer(
    request: pytest.FixtureRequest,
) -> tuple[SimpleNamespace, int, list[M._LayerWeights]]:
    """A routed R1 layer whose first rank holds an expert twice in a shuffled placement. Its
    per-slot output scales are read through the weight table, as `load` reads them, from
    expert scalars whose gate and up `weight_scale_2` differ."""
    cfg = SimpleNamespace(
        **_TINY, num_experts_per_tok=2, n_group=2, topk_group=1, routed_scaling_factor=2.5
    )
    core, _ = _eplb_core(_EPLB_LAYOUTS[0], 0, cfg, mtp=True, updates=getattr(request, "param", 0))
    i = cfg.first_k_dense_replace
    core.w = D.MODEL_WEIGHTS.declare(core.dims)
    for j in range(cfg.num_hidden_layers):
        core.w[f"l{j}_mlp_isc1"].fill_(0.25)
        core.w[f"l{j}_mlp_isc2"].fill_(0.5)
        core.w[f"l{j}_mlp_ws2_1"].fill_(1.0)
        core.w[f"l{j}_mlp_ws2_2"].fill_(1.0)
    # Expert e's gate and down `weight_scale_2` are e + 1 and its up one e + 3; its FC2
    # `input_scale` is 0.5 and the shared expert's FC1 `input_scale` 0.25, as above.
    scalars = {}
    for j in range(i, cfg.num_hidden_layers):
        scalars[f"model.layers.{j}.mlp.shared_experts.gate_proj.input_scale"] = 0.25
        for e in range(cfg.n_routed_experts):
            q = f"model.layers.{j}.mlp.experts.{e}"
            scalars[f"{q}.gate_proj.weight_scale_2"] = e + 1.0
            scalars[f"{q}.up_proj.weight_scale_2"] = e + 3.0
            scalars[f"{q}.down_proj.input_scale"] = 0.5
            scalars[f"{q}.down_proj.weight_scale_2"] = e + 1.0
    ckpt = {key: torch.tensor(value) for key, value in scalars.items()}
    manifest = D.MODEL_WEIGHTS.manifest(core)
    for j in range(i, cfg.num_hidden_layers):
        for name in ("out1_scale", "out1_gate_scale", "out2_scale"):
            param = core.w[f"l{j}_{name}"]
            for key, index, cut, transform in manifest[f"l{j}_{name}"]:
                param.data[index].copy_(D.MODEL_WEIGHTS.read(ckpt, key, cut, transform, core))
    return core, i, M._layer_views(core)


@pytest.mark.parametrize("nvfp4_layer", [1], indirect=True, ids=["online"])
def test_online_post_load_builds_views_on_the_registered_storage(
    nvfp4_layer: tuple[SimpleNamespace, int, list[M._LayerWeights]], monkeypatch: pytest.MonkeyPatch
) -> None:
    core, i, old_layers = nvfp4_layer
    assert core.dims.eplb == "online"
    registered: dict[tuple[int, str], torch.Tensor] = {}

    class MovingHandle(_OnlineHandle):
        def make_tensor_host_accessible(self, t: torch.Tensor) -> None:
            t.set_(t.clone())

        def register_weight_slot(self, local: int, name: str, t: torch.Tensor) -> None:
            registered[local, name] = t

    slots = core.dims.slots[i]
    handle = MovingHandle([slots.slot_experts[0]])
    core.eplb_layers[i] = EplbLayer(handle, slots)
    slot_weights = D.MODEL_WEIGHTS.slot_weights(core, i)
    core.eplb_layers[i].share_experts(
        slot_weights,
        lambda name, expert: slot_weights[name][slots.slot_experts.index(expert)].clone(),
    )
    assert handle.host_tensor_sharer.finalized == 1
    core.model_config.pretrained_config.max_position_embeddings = 1
    core.use_moe_alltoall = M._moe_alltoall(core.model_config.mapping)
    core._rope_tables = lambda *args: None
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: None)
    monkeypatch.setattr(M, "_residual_norm", lambda core: None)
    monkeypatch.setattr(M, "PrefillTarget", lambda core, layers: layers)
    monkeypatch.setattr(M, "DecodeTarget", lambda core, layers: layers)

    M.DeepseekV3DefaultModelingV2.post_load_weights(core)
    names = _slot_names(i, core.model_config.pretrained_config)
    assert set(registered) == {
        (local, name) for local in range(core.dims.local_slots) for name in names
    }
    for local in range(core.dims.local_slots):
        for index, name in enumerate(names):
            registered[local, name].fill_(local * len(names) + index + 1)
    old_weights = old_layers[i].moe
    assert old_weights is not None
    for target in (core._prefill, core._decode):
        weights = target[i].moe
        assert weights.fc1_weight_scale.data_ptr() != old_weights.fc1_weight_scale.data_ptr()
        for name, operand in (
            ("fc1_w", weights.fc1_weight),
            ("fc2_w", weights.fc2_weight),
            ("fc1_s", weights.fc1_weight_scale),
            ("fc2_s", weights.fc2_weight_scale),
            ("out1_gate_scale", weights.fc1_alpha),
            ("out1_scale", weights.fc1_scale_c),
            ("out2_scale", weights.fc2_alpha),
        ):
            for local in range(core.dims.local_slots):
                slot = registered[local, name]
                assert operand[local].data_ptr() == slot.data_ptr()
                expected = local * len(names) + names.index(name) + 1
                assert torch.all(operand[local].view(slot.dtype) == expected)


def test_nvfp4_layer_binds_final_slot_scales_and_uses_shared_launcher(nvfp4_layer, monkeypatch):
    core, i, layers = nvfp4_layer
    layer = layers[i]
    weights = layer.moe
    slot_experts = core.dims.slots[i].slot_experts
    assert slot_experts != tuple(sorted(slot_experts))
    assert len(set(slot_experts)) < len(slot_experts)
    assert len(layers) == core.dims.num_layers and all(item.moe is None for item in layers[:i])
    assert weights is not None
    assert tuple(entry.name for entry in D.MODEL_WEIGHTS.MOE_SPEC.entries()) == tuple(
        D.MODEL_WEIGHTS.slot_weights(core, i)
    )
    direct = D.MODEL_WEIGHTS.moe_weights(core, i)
    assert direct.fc1_weight is weights.fc1_weight and direct.fc2_weight is weights.fc2_weight
    assert direct.fc1_alpha is weights.fc1_alpha and direct.fc1_scale_c is weights.fc1_scale_c
    assert weights.layout is core.dims.moe_launch_layout
    assert direct.layout is core.dims.moe_launch_layout
    assert weights.fc1_weight is core.w[f"l{i}_fc1_w"]
    assert weights.fc2_weight is core.w[f"l{i}_fc2_w"]
    assert weights.fc1_weight_scale.data_ptr() == core.w[f"l{i}_fc1_s"].data_ptr()
    assert weights.fc2_weight_scale.data_ptr() == core.w[f"l{i}_fc2_s"].data_ptr()
    # The output scales are the slot weights themselves, which online EPLB rewrites in place
    # when it moves an expert, not copies of them.
    assert weights.fc1_alpha is core.w[f"l{i}_out1_gate_scale"]
    assert weights.fc1_scale_c is core.w[f"l{i}_out1_scale"]
    assert weights.fc2_alpha is core.w[f"l{i}_out2_scale"]
    expected = torch.tensor(slot_experts, dtype=torch.float32) + 1
    assert weights.input_quant_scale is not None
    torch.testing.assert_close(weights.input_quant_scale, torch.tensor([4.0]))
    torch.testing.assert_close(weights.fc1_alpha, expected * 0.25)
    torch.testing.assert_close(weights.fc1_scale_c, (expected + 2.0) * 0.5)
    torch.testing.assert_close(weights.fc2_alpha, expected * 0.5)

    d = core.dims
    hidden = torch.empty(1, d.hidden, dtype=torch.bfloat16)
    x_fp4 = torch.empty(1, d.hidden // 2, dtype=torch.uint8)
    x_sf = torch.empty(d.hidden // 16, dtype=torch.uint8)
    topk_weights = torch.tensor([[0.5, 0.5]])
    expert_ids = torch.tensor([[0, 1]], dtype=torch.int32)
    slot_ids = torch.tensor([[d.slot_offset + 1, d.slot_offset]], dtype=torch.int32)

    def quantize(chunk, scale, sf_vec, use_ue8m0, swizzled):
        assert chunk.data_ptr() == hidden.data_ptr()
        assert scale is weights.input_quant_scale
        assert (sf_vec, use_ue8m0, swizzled) == (16, False, False)
        return x_fp4, x_sf

    @contextmanager
    def map_experts_to_slots(eplb, ids, *, rows, last):
        assert ids is expert_ids and eplb is layer.eplb
        # One chunk of rows that are all tokens: it is the layer's last call this step.
        assert rows is None and last is True
        yield slot_ids, None

    launch_sig = inspect.signature(nvfp4_op.launcher.run_fp4_block_scale_moe)
    launch_calls = []

    def launch(*args, **kwargs):
        launch_calls.append((args, kwargs, launch_sig.bind(*args, **kwargs).arguments))
        return [hidden]

    monkeypatch.setattr(M, "cublas_mm", lambda *_: None)
    monkeypatch.setattr(M, "noaux_tc_op", lambda *_: (topk_weights, expert_ids))
    monkeypatch.setattr(M, "eplb_call", map_experts_to_slots)
    monkeypatch.setattr(M, "fp4_quantize", quantize)
    monkeypatch.setattr(nvfp4_op.launcher, "run_fp4_block_scale_moe", launch)
    assert M._experts(core, layer, hidden) is hidden
    [(args, kwargs, bound)] = launch_calls
    assert not kwargs
    assert args[:2] == (None, None)
    assert bound["hidden_states"] is x_fp4
    assert (
        bound["hidden_states_scale"].dtype == torch.float8_e4m3fn
        and bound["hidden_states_scale"].data_ptr() == x_sf.data_ptr()
    )
    assert (
        bound["gemm1_weights"] is weights.fc1_weight
        and bound["output1_scale_scalar"] is weights.fc1_scale_c
        and bound["output1_scale_gate_scalar"] is weights.fc1_alpha
    )
    assert bound["num_experts"] == d.num_slots
    assert (bound["local_expert_offset"], bound["local_num_experts"]) == (
        d.slot_offset,
        d.local_slots,
    )
    assert bound["do_finalize"] is True
    assert bound["topk_ids"] is slot_ids and bound["topk_weights"] is topk_weights


class _AlltoallHandle:
    """A balancer layer handle under online EPLB that records what an alltoall layer asks of
    it, in order."""

    def __init__(self, histogram: torch.Tensor):
        self.histogram = histogram
        self.calls: list = []

    def is_dynamic_routing(self):
        return True

    def start_wait_gpu_stage(self):
        self.calls.append("wait")

    def done_wait_gpu_stage(self):
        self.calls.append("waited")

    def update_local_statistic(self, ids, is_first_stage, is_last_stage):
        self.calls.append(("count_own", ids.shape[0], is_first_stage, is_last_stage))

    def get_local_statistic_tensor(self):
        self.calls.append("histogram")
        return self.histogram

    def update_statistic_with_gathered_statistic(self, statistic):
        self.calls.append(("gathered", statistic.tolist()))

    def start_set_cpu_stage(self):
        self.calls.append("set")


@pytest.mark.parametrize("rank", [0, 1], ids=["with_tokens", "without_tokens"])
def test_the_alltoall_trunk_hands_its_histogram_to_the_last_rounds_dispatch(rank, monkeypatch):
    """`_experts_alltoall` under online EPLB, over two alltoall rounds in which only rank 0
    holds tokens (5 at a capacity of 4): every round counts this rank's own tokens -- none on
    rank 1 -- the last round's dispatch alone carries the rank's histogram, the balancer gets
    what that dispatch gathered, once, and the layer goes back after the last round."""
    experts, top_k, hidden, cap, counts = 8, 2, 32, 4, (5, 0)
    histogram = torch.arange(experts, dtype=torch.int32)
    gathered = torch.arange(2 * experts, dtype=torch.int32).reshape(2, experts)
    dispatched: list = []

    def route(chunk, *args):
        n = chunk.shape[0]
        ids = torch.arange(n * top_k, dtype=torch.int32).reshape(n, top_k) % experts
        return torch.ones(n, top_k), ids

    def dispatch(a2a, xq, xsf, slot_ids, topk_w, sizes, statistic):
        dispatched.append((list(sizes), statistic))
        return xq, xsf, slot_ids, topk_w

    def quantize(chunk, *args):
        n = chunk.shape[0]
        return (
            torch.zeros(n, hidden // 2, dtype=torch.uint8),
            torch.zeros(n * hidden // 16, dtype=torch.uint8),
        )

    monkeypatch.setattr(eplb_runtime, "eplb_route", lambda ids, layer, offset: ids)
    monkeypatch.setattr(M, "cublas_mm", lambda chunk, router: chunk)
    monkeypatch.setattr(M, "noaux_tc_op", route)
    monkeypatch.setattr(M, "fp4_quantize", quantize)
    monkeypatch.setattr(M, "moe_alltoall_dispatch", dispatch)
    monkeypatch.setattr(M, "moe_alltoall_gathered_statistic", lambda a2a: gathered)
    monkeypatch.setattr(M, "moe_alltoall_combine_rows", lambda a2a, n, h: torch.zeros(n, h))
    monkeypatch.setattr(M, "_received_in_runner_calls", lambda run, cap, rows, *received: rows)
    monkeypatch.setattr(
        M, "moe_alltoall_combine", lambda a2a, rows: torch.zeros(dispatched[-1][0][rank], hidden)
    )

    handle = _AlltoallHandle(histogram)
    layer = EplbLayer(
        handle, EplbSlots.without_eplb(experts, 2, rank), top_k=top_k, view=TokenView.ALLTOALL
    )
    pretrained = SimpleNamespace(
        n_group=1, topk_group=1, num_experts_per_tok=top_k, routed_scaling_factor=1.0
    )
    core = SimpleNamespace(
        model_config=SimpleNamespace(pretrained_config=pretrained),
        alltoall=SimpleNamespace(trunk=SimpleNamespace(max_num_tokens_per_rank=cap)),
        rank=rank,
    )
    weights = SimpleNamespace(
        eplb=layer,
        router=None,
        router_bias=None,
        moe=SimpleNamespace(input_quant_scale=torch.ones(1)),
    )
    out = M._experts_alltoall(core, weights, torch.zeros(counts[rank], hidden), counts)

    assert out.shape == (counts[rank], hidden)
    assert [sizes for sizes, _ in dispatched] == [[4, 0], [1, 0]]
    assert dispatched[0][1] is None and dispatched[1][1] is histogram
    own = (4, 1) if rank == 0 else (0, 0)
    assert handle.calls == [
        "wait",
        "waited",
        ("count_own", own[0], True, False),
        ("count_own", own[1], False, True),
        "histogram",
        ("gathered", gathered.tolist()),
        "set",
    ]


def test_a_forward_no_rank_holds_a_row_of_skips_the_exchange(monkeypatch):
    """The exchange refuses a round no rank holds a row of, so every rank skips it alike;
    under online EPLB the layer completes an empty statistic on release, as on every rank."""
    experts, top_k, hidden = 8, 2, 32
    dispatched: list = []

    def no_call(*args):
        dispatched.append(args)

    monkeypatch.setattr(eplb_runtime, "eplb_route", lambda ids, layer, offset: ids)
    monkeypatch.setattr(M, "moe_alltoall_dispatch", no_call)
    monkeypatch.setattr(M, "moe_alltoall_combine", no_call)
    handle = _AlltoallHandle(torch.zeros(experts, dtype=torch.int32))
    layer = EplbLayer(
        handle, EplbSlots.without_eplb(experts, 2, 0), top_k=top_k, view=TokenView.ALLTOALL
    )
    pretrained = SimpleNamespace(
        n_group=1, topk_group=1, num_experts_per_tok=top_k, routed_scaling_factor=1.0
    )
    core = SimpleNamespace(
        model_config=SimpleNamespace(pretrained_config=pretrained),
        alltoall=SimpleNamespace(trunk=SimpleNamespace(max_num_tokens_per_rank=4)),
        rank=0,
    )
    weights = SimpleNamespace(
        eplb=layer,
        router=None,
        router_bias=None,
        moe=SimpleNamespace(input_quant_scale=torch.ones(1)),
    )
    out = M._experts_alltoall(core, weights, torch.zeros(0, hidden), (0, 0))

    assert out.shape == (0, hidden) and dispatched == []
    assert handle.calls[-1] == "set"
    assert handle.calls[-2][0] == "gathered" and not any(map(any, handle.calls[-2][1]))


@pytest.mark.parametrize(
    "ep, mine, others, want",
    [
        (16, True, [True] * 15, True),
        (16, True, [True] * 14 + [False], False),
        (16, False, [True] * 15, False),
        (16, False, [False] * 15, False),
        (8, True, None, False),
    ],
    ids=["every_rank", "one_rank_without", "this_rank_without", "no_rank", "dep8"],
)
def test_the_ranks_agree_on_the_alltoall(ep, mine, others, want, monkeypatch):
    """Every rank probes multi-node NVLink on its own; the ranks take the alltoall only if
    every one of them has it and all gather otherwise, so no rank enters the alltoall's
    collectives while another gathers. Below `ALLTOALL_MIN_EP` the ranks gather without
    asking each other."""
    gathered: list = []

    def allgather(ok):
        gathered.append(ok)
        return [ok, *others]

    monkeypatch.setattr(M, "_multi_node_nvlink", lambda: mine)
    monkeypatch.setattr(
        communicator.Distributed,
        "get",
        staticmethod(lambda m: SimpleNamespace(allgather=allgather)),
    )
    mapping = SimpleNamespace(
        enable_attention_dp=True, moe_tp_size=1, moe_ep_size=ep, world_size=ep
    )
    assert M._moe_alltoall(mapping) is want
    assert gathered == ([] if others is None else [mine])


def test_a_forced_allgather_gathers_on_every_rank(monkeypatch):
    """TRTLLM_FORCE_COMM_METHOD=ALLGATHER votes False in the collective without probing
    NVLink, so peers that did not set the variable still agree to gather instead of hanging."""
    gathered: list = []

    def allgather(ok):
        gathered.append(ok)
        return [ok, *([True] * 15)]

    monkeypatch.setenv("TRTLLM_FORCE_COMM_METHOD", "allgather")
    monkeypatch.setattr(M, "_multi_node_nvlink", lambda: pytest.fail("should not probe NVLink"))
    monkeypatch.setattr(
        communicator.Distributed,
        "get",
        staticmethod(lambda m: SimpleNamespace(allgather=allgather)),
    )
    mapping = SimpleNamespace(
        enable_attention_dp=True, moe_tp_size=1, moe_ep_size=16, world_size=16
    )
    assert M._moe_alltoall(mapping) is False
    assert gathered == [False]


def test_r1_layer_and_mtp_bind_attention_mlp_and_moe_layouts(nvfp4_layer, monkeypatch):
    from dataclasses import replace

    from tensorrt_llm._torch.attention.weights.mla import MlaAttentionWeights
    from tensorrt_llm._torch.modeling_v2.weight_layout.attention.mla import (
        build_mla_attention_weight_layout,
    )
    from tensorrt_llm._torch.moe.core.cutlass.unquantized import CutlassUnquantizedMoEWeights
    from tensorrt_llm._torch.moe.core.gated_mlp import (
        Nvfp4GatedMlpWeights,
        UnquantizedGatedMlpWeights,
    )

    core, i, layers = nvfp4_layer
    d = core.dims
    j = d.num_layers

    # Trunk attention + dense/shared MLP bundles carry their layout contracts and zero-copy views.
    assert isinstance(layers[0].attn, MlaAttentionWeights)
    assert layers[0].attn.layout is d.attn_layout
    assert layers[0].attn.k_b_proj_trans.data_ptr() == core.w["l0_kvb"].data_ptr()
    assert isinstance(layers[0].mlp, Nvfp4GatedMlpWeights)
    assert layers[0].mlp.layout is d.mlp_layout
    assert isinstance(layers[i].mlp, Nvfp4GatedMlpWeights)
    assert layers[i].mlp.layout is d.mlp_layout

    # MTP attention, bf16 routed experts, and bf16 shared expert carry their layout contracts.
    mtp = M._mtp_views(core)
    assert isinstance(mtp.attn, MlaAttentionWeights)
    assert mtp.attn.layout is d.attn_layout
    assert isinstance(mtp.moe, CutlassUnquantizedMoEWeights)
    assert mtp.moe.layout is d.mtp_moe_launch_layout
    assert mtp.moe.fc1_weight is core.w[f"l{j}_fc1"]
    assert mtp.moe.fc2_weight is core.w[f"l{j}_fc2"]
    assert isinstance(mtp.shared, UnquantizedGatedMlpWeights)
    assert mtp.shared.layout is d.mtp_shared_layout
    assert mtp.shared.fc1_weight.data_ptr() == core.w[f"l{j}_sh_gu"].data_ptr()
    assert mtp.shared.fc2_weight.data_ptr() == core.w[f"l{j}_sh_dn"].data_ptr()

    core._mtp = mtp
    M._validate_core_weight_contracts(core, layers)

    # _validate_core_weight_contracts fails fast when any attached layout contract drifts.
    bad_attn = layers[0]._replace(
        attn=replace(
            layers[0].attn,
            layout=build_mla_attention_weight_layout(
                num_heads=d.heads,
                qk_nope_head_dim=d.nope,
                v_head_dim=d.v_dim,
                has_q_lora=d.q_lora is not None,
                dtype=d.dtype,
                kv_b_group_order="interleaved",
            ),
        ),
    )
    with pytest.raises(AssertionError, match="MLA attention weight layout mismatch"):
        M._validate_core_weight_contracts(core, [bad_attn, *layers[1:]])

    bad_mlp = layers[0]._replace(
        mlp=replace(layers[0].mlp, layout=replace(d.mlp_layout, fc1_half_order="up_gate")),
    )
    with pytest.raises(AssertionError, match="NVFP4 gated MLP weight layout mismatch"):
        M._validate_core_weight_contracts(core, [bad_mlp, *layers[1:]])

    core._mtp = mtp._replace(
        moe=replace(mtp.moe, layout=replace(d.mtp_moe_launch_layout, fc1_half_order="gate_up")),
    )
    with pytest.raises(AssertionError, match="CUTLASS unquantized MoE weight layout mismatch"):
        M._validate_core_weight_contracts(core, layers)

    trimmed_slots = d.local_slots - 1
    trimmed_trunk = replace(
        layers[i].moe,
        fc1_weight=layers[i].moe.fc1_weight[:trimmed_slots].contiguous(),
        fc1_weight_scale=layers[i].moe.fc1_weight_scale[:trimmed_slots].contiguous(),
        fc2_weight=layers[i].moe.fc2_weight[:trimmed_slots].contiguous(),
        fc2_weight_scale=layers[i].moe.fc2_weight_scale[:trimmed_slots].contiguous(),
        fc1_alpha=layers[i].moe.fc1_alpha[:trimmed_slots].contiguous(),
        fc1_scale_c=layers[i].moe.fc1_scale_c[:trimmed_slots].contiguous(),
        fc2_alpha=layers[i].moe.fc2_alpha[:trimmed_slots].contiguous(),
    )
    with pytest.raises(AssertionError, match=r"layer\.moe\.local_num_experts.*d\.local_slots"):
        M._validate_core_weight_contracts(
            core, [*layers[:i], layers[i]._replace(moe=trimmed_trunk), *layers[i + 1 :]]
        )

    trimmed_mtp = replace(
        mtp.moe,
        fc1_weight=mtp.moe.fc1_weight[:trimmed_slots].contiguous(),
        fc2_weight=mtp.moe.fc2_weight[:trimmed_slots].contiguous(),
    )
    core._mtp = mtp._replace(moe=trimmed_mtp)
    with pytest.raises(AssertionError, match=r"core\._mtp\.moe\.local_num_experts.*d\.local_slots"):
        M._validate_core_weight_contracts(core, layers)
    core._mtp = mtp

    from tensorrt_llm._torch.modeling_v2.models.deepseek_v3.r1_0528_nvfp4__sm_10x__default.ops.moe.fused_moe import (  # noqa: E501
        fused_moe,
    )

    with pytest.raises(AssertionError, match=r"input\.shape\[-1\].*weights\.hidden_size"):
        fused_moe.is_valid(
            torch.empty((1, d.hidden // 2), dtype=d.dtype),
            torch.zeros((1, 2), dtype=torch.int32),
            torch.ones((1, 2), dtype=torch.float32),
            None,
            None,
            None,
            None,
            d.dtype,
            [],
            weights=mtp.moe,
        )

    # _mtp_experts forwards the tagged CutlassUnquantizedMoEWeights bundle to fused_moe.
    hidden = torch.empty(1, d.hidden, dtype=torch.bfloat16)
    topk_weights = torch.tensor([[0.5, 0.5]])
    expert_ids = torch.tensor([[0, 1]], dtype=torch.int32)
    slot_ids = torch.tensor([[d.slot_offset + 1, d.slot_offset]], dtype=torch.int32)
    calls = []

    @contextmanager
    def map_slots(eplb, ids, *, rows, last=False):
        yield slot_ids, None

    def fake_fused_moe(*args, **kwargs):
        calls.append((args, kwargs))
        return [hidden]

    monkeypatch.setattr(M, "cublas_mm", lambda *_: None)
    monkeypatch.setattr(M, "noaux_tc_op", lambda *_: (topk_weights, expert_ids))
    monkeypatch.setattr(M, "eplb_call", map_slots)
    monkeypatch.setattr(M, "fused_moe", fake_fused_moe)
    assert M._mtp_experts(core, mtp, hidden) is hidden
    assert len(calls) == 1
    assert calls[0][1]["weights"] is mtp.moe
    assert calls[0][1]["fc1_expert_weights"] is None
    assert calls[0][1]["fc2_expert_weights"] is None


def test_mtp_alltoall_caps_runner_calls_at_moe_max_num_tokens(monkeypatch):
    """MTP alltoall chunks received rows at `min(_MTP_MAX_T, model_config.moe_max_num_tokens)`."""
    top_k = 2
    hidden = 8
    cfg = SimpleNamespace(
        n_group=1, topk_group=1, num_experts_per_tok=top_k, routed_scaling_factor=1.0
    )
    dims = SimpleNamespace(moe_tp=1, moe_tp_rank=0, moe_ep=4, moe_ep_rank=0)
    a2a = SimpleNamespace(max_num_tokens_per_rank=4)
    core = SimpleNamespace(
        model_config=SimpleNamespace(pretrained_config=cfg, moe_max_num_tokens=5),
        dims=dims,
        rank=0,
        alltoall=M._Alltoall(trunk=None, mtp=a2a),
    )
    assert M._mtp_max_t(core) == 5
    core.model_config.moe_max_num_tokens = M._MTP_MAX_T + 1024
    assert M._mtp_max_t(core) == M._MTP_MAX_T
    core.model_config.moe_max_num_tokens = 5

    received_x = torch.empty((12, hidden), dtype=torch.bfloat16)
    received_ids = torch.zeros((12, top_k), dtype=torch.int32)
    received_w = torch.ones((12, top_k), dtype=torch.float32)
    combine_buf = torch.empty((12, hidden), dtype=torch.bfloat16)
    call_rows: list[int] = []

    def fake_fused_moe(**kwargs):
        call_rows.append(kwargs["input"].shape[0])
        return [] if kwargs.get("out_tensor") is not None else [kwargs["input"]]

    monkeypatch.setattr(M, "cublas_mm", lambda x, *_: x)
    monkeypatch.setattr(
        M,
        "noaux_tc_op",
        lambda logits, *_: (
            torch.ones((logits.shape[0], top_k), dtype=torch.float32),
            torch.zeros((logits.shape[0], top_k), dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        M,
        "moe_alltoall_dispatch",
        lambda *_: (received_x, None, received_ids, received_w),
    )
    monkeypatch.setattr(M, "moe_alltoall_combine_rows", lambda *_: combine_buf)
    monkeypatch.setattr(M, "moe_alltoall_combine", lambda _a2a, out: out[:3])
    monkeypatch.setattr(M, "fused_moe", fake_fused_moe)

    mtp = SimpleNamespace(router=None, router_bias=None, moe=object(), eplb=None)
    x = torch.empty((3, hidden), dtype=torch.bfloat16)
    out = M._mtp_experts_alltoall(core, mtp, x, (3, 3, 3, 3))
    assert out.shape == (3, hidden)
    assert call_rows == [5, 5, 2]

    call_rows.clear()
    out_gathered = M._mtp_experts(core, mtp, torch.empty((12, hidden), dtype=torch.bfloat16))
    assert out_gathered.shape == (12, hidden)
    assert call_rows == [5, 5, 2]
