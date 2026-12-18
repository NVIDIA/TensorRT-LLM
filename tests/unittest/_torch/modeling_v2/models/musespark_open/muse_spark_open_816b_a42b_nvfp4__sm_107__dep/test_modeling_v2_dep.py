# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The musespark_open DEP target on the host only (no device, no built extension).

``routing.py``, the DEP target's ``dispatch.py`` / ``placement.py`` / ``weights.py`` /
``moe.py`` and the TEP target's ``levers.py`` / ``dispatch.py`` are loaded from their files
with the leaf modules they import stubbed (``_router_index``, the communicator, the logger);
the DEP compositions are ``modeling.py``'s ``_SM107*`` / ``TARGET_PATHS`` statements run over
the loaded ``dispatch``. The tests pin:

* routing: with ``MUSESPARK_OPEN_DEP_TARGET=1``, attention DP 4 / 8 / 16 with EP over the same
  ranks -> the DEP target at sm107; without it (unset, or any other value) every layout lands
  where it did before (``NoTarget`` for DEP, with the same message; TEP and PP unchanged); no
  layout satisfies two predicates; the forced-acceptance policy stays a TEP-only call;
* the composition: a decoding server (gen / agg) on an NVFP4 checkpoint at the DEP topology
  of its size (whole nodes of four GPUs); a context server, another GPU or topology has none;
* the lever table: every DEP lever off under ``auto`` (knob-only), on by its knob; no TEP
  fast path served (the tensor-parallel families by name), a TEP knob set ``on`` raises;
* the expert placement: the contiguous table is the built-in assignment, the balanced deal
  (permutation and copies), the windows, validation, the host reference of the static
  routing (copy choice, rank offset, block restart, invalid ids), config and YAML round trips;
* the slot windows read off the MoE modules (NVFP4 and BF16 layers alike) against the table;
* the decode MoE call selection (rank-uniform facts only, a rank whose rows differ from its
  gathered count raises), the static slot route and the mixin install, on stand-ins;
* the import seam: the DEP target reads the TEP target through ``_tep.py`` only.
"""

from __future__ import annotations

import ast
import contextlib
import enum
import importlib
import importlib.util
import re
import sys
import types
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[7]
_FAMILY = _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
_TEP_DIR = _FAMILY / "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
_DEP_DIR = _FAMILY / "muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
_V2 = "tensorrt_llm._torch._experimental.modeling_v2"
_FAMILY_PKG = f"{_V2}.models.musespark_open"
_TEP_PKG = f"{_FAMILY_PKG}.muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
_TEP103_PKG = f"{_FAMILY_PKG}.muse_spark_open_816b_a42b_nvfp4__sm_103__tep"
_PP_PKG = f"{_FAMILY_PKG}.muse_spark_open_816b_a42b_nvfp4__sm_107__pp"
_DEP_PKG = f"{_FAMILY_PKG}.muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
_TEP_ALIAS = "_musespark_open_tep_under_dep_test"
_DEP_ALIAS = "_musespark_open_dep_under_test"
_KNOB = "MUSESPARK_OPEN_DEP_TARGET"


class _Mode(str, enum.Enum):
    OFF = "off"
    AUTO = "auto"
    REQUIRE = "require"


class _NoTarget(Exception):
    pass


class _Log:
    def __init__(self) -> None:
        self.records: list = []

    def _add(self, kind, message, *args, **kwargs) -> None:
        self.records.append((kind, str(message)))

    def info(self, message, *args, **kwargs) -> None:
        self._add("info", message)

    def warning(self, message, *args, **kwargs) -> None:
        self._add("warning", message)

    def warning_once(self, message, *args, **kwargs) -> None:
        self._add("warning", message)

    def debug(self, message, *args, **kwargs) -> None:
        self._add("debug", message)

    def error(self, message, *args, **kwargs) -> None:
        self._add("error", message)


class _World:
    """``Distributed.get``: ``tp_allgather`` over ``world`` ranks, each other rank's item made
    from this rank's by ``others`` (the same item by default)."""

    def __init__(self) -> None:
        self.world = 1
        self.others = None

    def tp_allgather(self, item, small_payload: bool = False):
        others = self.others or (lambda x: x)
        return [item] + [others(item) for _ in range(self.world - 1)]

    def pp_allgather(self, item):
        return [item]


class _Distributed:
    world = _World()

    @classmethod
    def get(cls, mapping):
        cls.world.world = int(getattr(mapping, "tp_size", 1))
        return cls.world


_LOG = _Log()


def _module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _package(name: str, path: Path) -> types.ModuleType:
    package = types.ModuleType(name)
    package.__path__ = [str(path)]
    return package


def _file_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ROUTER_INDEX = _module("_router_index", ModelingV2Mode=_Mode, NoTarget=_NoTarget)
_STUBS = {
    f"{_V2}._router_index": _ROUTER_INDEX,
    # The retired-variable helper (standard library only), loaded from its file.
    "tensorrt_llm._torch.retired_env": _file_module(
        "tensorrt_llm._torch.retired_env", _ROOT / "tensorrt_llm/_torch/retired_env.py"
    ),
    "tensorrt_llm._torch.distributed.communicator": _module(
        "communicator", Distributed=_Distributed
    ),
    "tensorrt_llm.logger": _module("logger", logger=_LOG),
}


def _load():
    saved = {name: sys.modules.get(name) for name in _STUBS}
    sys.modules.update(_STUBS)
    names = (f"{_TEP_PKG}.levers", f"{_TEP_PKG}.dispatch")
    try:
        sys.modules[_TEP_ALIAS] = _package(_TEP_ALIAS, _TEP_DIR)
        tep_levers = importlib.import_module(f"{_TEP_ALIAS}.levers")
        tep_dispatch = importlib.import_module(f"{_TEP_ALIAS}.dispatch")
        # The DEP target imports the TEP modules by their own names (``_tep.py``).
        sys.modules[names[0]] = tep_levers
        sys.modules[names[1]] = tep_dispatch
        sys.modules[_DEP_ALIAS] = _package(_DEP_ALIAS, _DEP_DIR)
        loaded = {
            name: importlib.import_module(f"{_DEP_ALIAS}.{name}")
            for name in ("_tep", "dispatch", "placement", "weights", "moe", "kernels.decode_moe")
        }
        loaded["dispatch"].known_levers()  # reads the TEP registry while it is reachable
        spec = importlib.util.spec_from_file_location(
            f"{_FAMILY_PKG}.routing", _FAMILY / "routing.py"
        )
        routing = importlib.util.module_from_spec(spec)
        routing.__package__ = _FAMILY_PKG
        spec.loader.exec_module(routing)
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        for name in names:
            sys.modules.pop(name, None)
    return tep_levers, tep_dispatch, loaded, routing


def _assigned(node) -> list:
    if isinstance(node, ast.Assign):
        return [target.id for target in node.targets if isinstance(target, ast.Name)]
    if isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


def _statements(path: Path, pattern: str, namespace: dict) -> dict:
    """Run ``path``'s module-level assignments whose names match ``pattern`` in ``namespace``."""
    wanted = re.compile(pattern)
    body = [
        node
        for node in ast.parse(path.read_text()).body
        if _assigned(node) and all(wanted.match(name) for name in _assigned(node))
    ]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


TEP_LEVERS, TEP_DISPATCH, _LOADED, ROUTING = _load()
DISPATCH = _LOADED["dispatch"]
PLACEMENT = _LOADED["placement"]
WEIGHTS = _LOADED["weights"]
MOE = _LOADED["moe"]
DECODE_MOE = _LOADED["kernels.decode_moe"]
_MODELING = _statements(
    _DEP_DIR / "modeling.py",
    r"^(_SM107\w*|TARGET_PATHS|CONSTRUCT_PATHS|LOAD_PATHS|INSTALLED_PATHS)$",
    {"_dispatch": DISPATCH},
)
TARGET_PATHS = _MODELING["TARGET_PATHS"]
ROLE = TEP_LEVERS.ROLE_KNOB
SHAPE = dict(zip(ROUTING._SHAPE_FIELDS, ROUTING._SHAPE))
HEADS = (SHAPE["num_attention_heads"], SHAPE["num_key_value_heads"])
NUM_EXPERTS = SHAPE["num_experts"]


def knobs(**values) -> dict:
    """Lever knobs: ``name="on"``, or ``name__KEY="value"`` for a parameter."""
    out = {}
    for spec, value in values.items():
        name, _, key = spec.partition("__")
        out[TEP_LEVERS.knob_name(name, key or None)] = str(value)
    return out


# --------------------------------------------------------------------------
# A mapping: the real ``Mapping`` where it imports, else loaded from its file
# --------------------------------------------------------------------------
def _mapping_class():
    try:
        from tensorrt_llm.mapping import Mapping

        Mapping(world_size=4, tp_size=4, moe_ep_size=4, enable_attention_dp=True, gpus_per_node=4)
        return Mapping
    except Exception:  # noqa: BLE001 - no built package on this host: load the file
        pass
    stubs = {
        "tensorrt_llm._torch.device_mesh": _module(
            "device_mesh", DeviceMeshTopologyImpl=type("DeviceMeshTopologyImpl", (), {})
        ),
        "tensorrt_llm._utils": _module("_utils", mpi_disabled=lambda: False),
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location(
            "_mapping_under_dep_test", _ROOT / "tensorrt_llm/mapping.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    return module.Mapping


Mapping = _mapping_class()


def mapping(**kwargs):
    kwargs.setdefault("gpus_per_node", 4)
    return Mapping(**kwargs)


def dep(size: int, **kwargs) -> dict:
    return dict(world_size=size, tp_size=size, moe_ep_size=size, enable_attention_dp=True, **kwargs)


# --------------------------------------------------------------------------
# Routing
# --------------------------------------------------------------------------
class _Config:
    def __init__(self, **overrides):
        values = dict(SHAPE, **overrides)
        for name, value in values.items():
            setattr(self, name, value)


_TEP_CLASS = type("ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Tep", (), {})
_TEP103_CLASS = type("ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep", (), {})
_PP_CLASS = type("ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Pp", (), {})
_DEP_CLASS = type("ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep", (), {})
_DEP8_CLASS = type("ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8", (), {})

#: The sm107 TEP route's forced-acceptance policy calls, as (sm, tp).
_FORCED_POLICY: list = []


@pytest.fixture
def targets(monkeypatch):
    """``route``'s five target imports and the sm107 TEP route's forced-acceptance policy,
    answered by stand-in modules; the DEP knob unset."""
    monkeypatch.delenv(_KNOB, raising=False)
    for package, cls in (
        (_TEP_PKG, _TEP_CLASS),
        (_TEP103_PKG, _TEP103_CLASS),
        (_PP_PKG, _PP_CLASS),
        (_DEP_PKG, _DEP_CLASS),
        (f"{_FAMILY_PKG}.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8", _DEP8_CLASS),
    ):
        monkeypatch.setitem(sys.modules, package, _package(package, _FAMILY))
        monkeypatch.setitem(
            sys.modules, f"{package}.modeling", _module("modeling", **{cls.__name__: cls})
        )
    rs_common = _module(
        "rs_common",
        apply_forced_policy_to_spec_config=lambda spec, sm, tp: _FORCED_POLICY.append((sm, tp)),
    )
    rs_sampler = _package(f"{_TEP_PKG}.kernels.rs_sampler", _FAMILY)
    rs_sampler.rs_common = rs_common
    monkeypatch.setitem(
        sys.modules, f"{_TEP_PKG}.kernels", _package(f"{_TEP_PKG}.kernels", _FAMILY)
    )
    monkeypatch.setitem(sys.modules, f"{_TEP_PKG}.kernels.rs_sampler", rs_sampler)
    monkeypatch.setitem(sys.modules, f"{_TEP_PKG}.kernels.rs_sampler.rs_common", rs_common)
    monkeypatch.setitem(sys.modules, f"{_V2}._router_index", _ROUTER_INDEX)
    _FORCED_POLICY.clear()


def _outcome(m, capability=(10, 7), config=None):
    """What ``route`` does for ``m``: the class it returns, or the ``NoTarget`` message."""
    try:
        return ROUTING.route(config or _Config(), m, capability, None)
    except _NoTarget as error:
        return f"NoTarget: {error}"


_LAYOUTS = [
    pytest.param(dict(world_size=1, tp_size=1, moe_ep_size=1), id="tep1"),
    pytest.param(dict(world_size=4, tp_size=4, moe_ep_size=4), id="tep4"),
    pytest.param(dict(world_size=8, tp_size=8, moe_ep_size=8), id="tep8"),
    pytest.param(dict(world_size=4, tp_size=1, pp_size=4), id="pp4"),
    pytest.param(dep(2), id="dep2"),
    pytest.param(dep(4), id="dep4"),
    pytest.param(dep(8), id="dep8"),
    pytest.param(dep(16), id="dep16"),
    pytest.param(dep(32), id="dep32"),
    pytest.param(
        dict(world_size=4, tp_size=4, moe_tp_size=4, enable_attention_dp=True), id="adp-moetp4"
    ),
]


@pytest.mark.parametrize("size", [4, 8, 16])
def test_dep_with_the_knob_routes_to_the_dep_target(targets, monkeypatch, size):
    monkeypatch.setenv(_KNOB, "1")
    for rank in (0, size - 1):
        m = mapping(rank=rank, **dep(size))
        assert ROUTING.route(_Config(), m, (10, 7), None) is _DEP_CLASS
        assert ROUTING._dep(m) and not ROUTING._tep(m) and not ROUTING._pp_ctx(m)
    # The target serves the built-in sampler: no forced-acceptance policy is applied.
    assert _FORCED_POLICY == []


@pytest.mark.parametrize("size", [4, 8, 16])
@pytest.mark.parametrize("value", [None, "", "0", "true", "on", " 2"])
def test_dep_without_the_knob_keeps_the_builtin_model(targets, monkeypatch, size, value):
    if value is not None:
        monkeypatch.setenv(_KNOB, value)
    with pytest.raises(_NoTarget) as error:
        ROUTING.route(_Config(), mapping(**dep(size)), (10, 7), None)
    # The message is the one the layout got before the DEP target existed.
    assert "MUSESPARK_OPEN_DEP_TARGET" not in str(error.value)
    assert "no attention DP" in str(error.value)


@pytest.mark.parametrize("kwargs", _LAYOUTS)
@pytest.mark.parametrize("capability", [(10, 7), (10, 3)])
def test_the_knob_changes_nothing_but_dep_on_sm107(targets, monkeypatch, kwargs, capability):
    m = mapping(**kwargs)
    unset = _outcome(m, capability)
    for value in ("", "0", "yes"):
        monkeypatch.setenv(_KNOB, value)
        assert _outcome(m, capability) == unset
    monkeypatch.setenv(_KNOB, "1")
    routed = _outcome(m, capability)
    if capability == (10, 7) and ROUTING._dep(m):
        assert routed is _DEP_CLASS
    else:
        assert routed == unset


def test_tep_and_pp_route_as_before_with_the_knob_on(targets, monkeypatch):
    monkeypatch.setenv(_KNOB, "1")
    for tp in (1, 4, 8):
        m = mapping(world_size=tp, tp_size=tp, moe_ep_size=tp)
        assert ROUTING.route(_Config(), m, (10, 7), None) is _TEP_CLASS
        assert ROUTING.route(_Config(), m, (10, 3), None) is _TEP103_CLASS
    assert _FORCED_POLICY == [(107, 1), (107, 4), (107, 8)]
    assert ROUTING.route(_Config(), mapping(world_size=4, tp_size=1, pp_size=4), (10, 7), None) is (
        _PP_CLASS
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(dep(2), id="dep2"),
        pytest.param(dep(32), id="dep32"),
        pytest.param(dict(world_size=8, tp_size=8, moe_ep_size=4, moe_tp_size=2,
                          enable_attention_dp=True), id="ep4xtp2-adp"),
        pytest.param(dict(world_size=8, tp_size=4, pp_size=2, moe_ep_size=4,
                          enable_attention_dp=True), id="dep4-pp2"),
    ],
)  # fmt: skip
def test_other_attention_dp_layouts_have_no_target(targets, monkeypatch, kwargs):
    monkeypatch.setenv(_KNOB, "1")
    m = mapping(**kwargs)
    assert not ROUTING._dep(m)
    with pytest.raises(_NoTarget):
        ROUTING.route(_Config(), m, (10, 7), None)


def test_dep_on_sm103_routes_to_the_gb300_dep_target_and_another_shape_has_no_target(
    targets, monkeypatch
):
    # sm103 attention DP is the GB300 DEP target's (``..._sm_107__dep8``), with or without the sm107 knob.
    dep8_pkg = f"{_FAMILY_PKG}.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8"
    dep8_class = type("ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8", (), {})
    monkeypatch.setitem(sys.modules, dep8_pkg, _package(dep8_pkg, _FAMILY))
    monkeypatch.setitem(
        sys.modules,
        f"{dep8_pkg}.modeling",
        _module("modeling", **{dep8_class.__name__: dep8_class}),
    )
    monkeypatch.setenv(_KNOB, "1")
    m = mapping(**dep(8))
    assert ROUTING.route(_Config(), m, (10, 3), None) is dep8_class
    with pytest.raises(_NoTarget):
        ROUTING.route(_Config(num_experts=128), m, (10, 7), None)


def test_the_predicates_never_claim_the_same_layout():
    for param in _LAYOUTS:
        m = mapping(**param.values[0])
        claims = [ROUTING._tep(m), ROUTING._pp_ctx(m), ROUTING._dep(m)]
        assert sum(claims) <= 1, param.id


def test_the_claims_suite_reads_the_dep_target_off_routing():
    claims = re.compile(r"^\s*from \.(\w+)\.modeling import (\w+)$", re.MULTILINE)
    routed = claims.findall((_FAMILY / "routing.py").read_text())
    assert (
        "muse_spark_open_816b_a42b_nvfp4__sm_107__dep",
        "ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep",
    ) in routed
    # The PP target, the sm103 TEP, TEP8 and DWDP targets, the GB300 DEP target, the sm107 TEP target, and this one.
    assert len(routed) == 7
    on_disk = {p.parent.name for p in _FAMILY.glob("*/modeling.py")}
    assert on_disk == {target for target, _ in routed}


# --------------------------------------------------------------------------
# Topology and composition
# --------------------------------------------------------------------------
class _QuantConfig:
    def __init__(self, nvfp4):
        self.quant_algo = types.SimpleNamespace(name="NVFP4" if nvfp4 else "FP8")


def _model_config(m, nvfp4=True, spec=None):
    return types.SimpleNamespace(
        mapping=m, spec_config=spec, quant_config=_QuantConfig(nvfp4), pretrained_config=_Config()
    )


@pytest.fixture
def nvfp4(monkeypatch):
    """The TEP target's NVFP4 predicate read off the stand-in quant config."""
    monkeypatch.setattr(
        DISPATCH,
        "nvfp4_checkpoint",
        lambda config: getattr(config.quant_config.quant_algo, "name", None) == "NVFP4",
    )


@pytest.mark.parametrize(
    "size,topology",
    [(4, DISPATCH.ONE_NODE_DEP4), (8, DISPATCH.TWO_NODE_DEP8), (16, DISPATCH.FOUR_NODE_DEP16)],
)
def test_the_topology_is_dep_on_whole_nodes(size, topology):
    for rank in (0, size - 1):
        assert topology.holds(mapping(rank=rank, **dep(size)))
    assert not topology.holds(mapping(world_size=size, tp_size=size, moe_ep_size=size))
    assert not topology.holds(mapping(**dep(size, gpus_per_node=8)))
    other = 8 if size != 8 else 16
    assert not topology.holds(mapping(**dep(other)))


@pytest.mark.parametrize("size", [4, 8, 16])
@pytest.mark.parametrize("role", ["gen", "agg"])
@pytest.mark.parametrize("spec", [None, object()])
def test_a_decoding_server_is_served(nvfp4, size, role, spec):
    m = mapping(**dep(size))
    served = DISPATCH.composition(_model_config(m, spec=spec), TARGET_PATHS, (10, 7), {ROLE: role})
    assert served is TARGET_PATHS[(107, size)]


@pytest.mark.parametrize(
    "role,nvfp4_ckpt,sm",
    [
        ("ctx", True, (10, 7)),
        ("", True, (10, 7)),
        ("gen", False, (10, 7)),
        ("gen", True, (10, 3)),
        ("gen", True, None),
    ],
)
def test_every_other_deployment_has_no_composition(nvfp4, role, nvfp4_ckpt, sm):
    m = mapping(**dep(8))
    snapshot = {ROLE: role} if role else {}
    assert DISPATCH.composition(_model_config(m, nvfp4_ckpt), TARGET_PATHS, sm, snapshot) is None


def test_ranks_that_disagree_on_the_composition_all_run_the_builtin(nvfp4):
    m = mapping(**dep(4))
    _Distributed.world.others = lambda items: ["composition: none"]
    try:
        decision = DISPATCH.agreed_composition(
            _model_config(m), TARGET_PATHS, (10, 7), {ROLE: "gen"}
        )
    finally:
        _Distributed.world.others = None
    assert decision.served is None and decision.split
    agreed = DISPATCH.agreed_composition(_model_config(m), TARGET_PATHS, (10, 7), {ROLE: "gen"})
    assert agreed.served is TARGET_PATHS[(107, 4)] and not agreed.split


def test_require_without_a_composition_raises(nvfp4):
    m = mapping(**dep(4))
    with pytest.raises(ValueError, match="serves no fast path"):
        DISPATCH.require_served(
            _model_config(m), _Mode.REQUIRE, TARGET_PATHS, (10, 7), {ROLE: "ctx"}
        )
    DISPATCH.require_served(_model_config(m), _Mode.AUTO, TARGET_PATHS, (10, 7), {ROLE: "ctx"})


# --------------------------------------------------------------------------
# The lever table
# --------------------------------------------------------------------------
def table(size=16, role="gen", **values):
    return DISPATCH.table_for(TARGET_PATHS, 107, size, HEADS, 40, role, knobs(**values), 320)


@pytest.mark.parametrize("size", [4, 8, 16])
def test_every_dep_lever_is_off_under_auto(size):
    resolved = table(size)
    assert set(resolved.paths()) == set()
    for name in DISPATCH.FAST_PATH_NAMES:
        assert resolved.decisions[name].source in ("structural", "dependency"), name


MOE_PATHS = {"dep_decode_moe", "dep_expert_quant", "dep_finalize_into_combine"}


def test_the_knob_turns_the_sequence_and_its_refinements_on():
    on = dict(dep_decode_moe="on", dep_expert_quant="on", dep_finalize_into_combine="on")
    assert set(table(**on).paths()) == MOE_PATHS
    assert set(table(dep_decode_moe="on").paths()) == {"dep_decode_moe"}


DENSE_PATHS = {"dep_dense_gemm_pin"}
# The megakernel region levers (``mk/``; their own tests: ``test_dep_mk_*.py``).
MK_PATHS = set(DISPATCH.MK_PATHS)


def test_the_attention_levers_are_knob_only_and_the_grouped_fmha_builds_on_the_selection():
    assert DISPATCH.ATTENTION_PATHS == (
        set(DISPATCH.FAST_PATH_NAMES) - MOE_PATHS - DISPATCH.BITWISE_PATHS - DENSE_PATHS - MK_PATHS
    )
    assert DISPATCH.DEPENDS_ON["dep_full_attention_mr"] == ("dep_decode_fmha",)
    assert DISPATCH.DEPENDS_ON["dep_decode_fmha"] == ()
    for name in DISPATCH.ATTENTION_PATHS:
        assert "golden AL and GSM8K" in DISPATCH.KNOB_ONLY[name]
    assert set(table(dep_decode_fmha="on").paths()) == {"dep_decode_fmha"}
    both = dict(dep_decode_fmha="on", dep_full_attention_mr="on")
    assert set(table(**both).paths()) == DISPATCH.ATTENTION_PATHS
    with pytest.raises(ValueError, match="builds on dep_decode_fmha"):
        table(dep_full_attention_mr="on")
    every = dict(both, dep_decode_moe="on", dep_expert_quant="on", dep_finalize_into_combine="on")
    unbitwise = set(DISPATCH.FAST_PATH_NAMES) - DISPATCH.BITWISE_PATHS - DENSE_PATHS - MK_PATHS
    assert set(table(**every).paths()) == unbitwise
    every["dep_dense_gemm_pin"] = "on"
    assert set(table(**every).paths()) == unbitwise | DENSE_PATHS
    bitwise = dict(
        every,
        dep_preattn_prep="on",
        dep_router_overlap="on",
        dep_logits_bf16="on",
        dep_finalize_skip_pad="on",
        dep_router_feed="on",
        dep_prep_append="on",
        dep_prep_append_swa="on",
        dep_cute_experts="on",
        dep_cute_pdl="on",
        dep_cute_handoff="on",
    )
    assert set(table(**bitwise).paths()) == set(DISPATCH.FAST_PATH_NAMES) - MK_PATHS


def test_the_dense_pin_is_knob_only_bitwise_and_independent_of_the_other_levers():
    assert DISPATCH.DENSE_PATHS == DENSE_PATHS
    assert DISPATCH.DEPENDS_ON["dep_dense_gemm_pin"] == ()
    assert "bitwise" in DISPATCH.KNOB_ONLY["dep_dense_gemm_pin"]
    assert "dep_dense_gemm_pin" not in table().paths()
    assert set(table(dep_dense_gemm_pin="on").paths()) == DENSE_PATHS
    moe = dict(dep_decode_moe="on", dep_expert_quant="on", dep_finalize_into_combine="on")
    assert set(table(**moe).paths()) == MOE_PATHS
    assert set(table(dep_dense_gemm_pin="on", **moe).paths()) == MOE_PATHS | DENSE_PATHS


def test_a_refinement_without_the_sequence_is_an_error():
    with pytest.raises(ValueError, match="builds on dep_decode_moe"):
        table(dep_expert_quant="on")
    with pytest.raises(ValueError, match="builds on dep_decode_moe"):
        table(dep_router_overlap="on")


def test_the_bitwise_levers_are_knob_only_and_stand_alone():
    assert DISPATCH.BITWISE_PATHS == {
        "dep_preattn_prep",
        "dep_router_overlap",
        "dep_logits_bf16",
        "dep_finalize_skip_pad",
        "dep_router_feed",
        "dep_prep_append",
        "dep_prep_append_swa",
        "dep_cute_experts",
        "dep_cute_pdl",
        "dep_cute_handoff",
    }
    assert DISPATCH.BITWISE_PATHS <= DISPATCH.FAST_PATH_NAMES
    for name in DISPATCH.BITWISE_PATHS:
        assert DISPATCH.KNOB_ONLY[name].startswith("bit-identical"), name
    assert DISPATCH.DEPENDS_ON["dep_preattn_prep"] == ()
    assert DISPATCH.DEPENDS_ON["dep_router_overlap"] == ("dep_decode_moe",)
    assert set(table(dep_preattn_prep="on").paths()) == {"dep_preattn_prep"}
    assert set(table(dep_logits_bf16="on").paths()) == {"dep_logits_bf16"}
    assert DISPATCH.DEPENDS_ON["dep_logits_bf16"] == ()
    overlap = dict(dep_decode_moe="on", dep_router_overlap="on")
    assert set(table(**overlap).paths()) == {"dep_decode_moe", "dep_router_overlap"}
    assert TEP_LEVERS.knob_name("dep_preattn_prep") == "MUSESPARK_OPEN_LEVER_DEP_PREATTN_PREP"
    assert TEP_LEVERS.knob_name("dep_router_overlap") == "MUSESPARK_OPEN_LEVER_DEP_ROUTER_OVERLAP"


def test_the_step_cut_levers_build_on_their_sequence_and_are_off_without_a_knob():
    assert DISPATCH.DEPENDS_ON["dep_finalize_skip_pad"] == ("dep_finalize_into_combine",)
    assert DISPATCH.DEPENDS_ON["dep_router_feed"] == ("dep_decode_moe",)
    assert not {"dep_finalize_skip_pad", "dep_router_feed"} & set(table().paths())
    moe = dict(dep_decode_moe="on", dep_expert_quant="on", dep_finalize_into_combine="on")
    assert set(table(dep_finalize_skip_pad="on", **moe).paths()) == MOE_PATHS | {
        "dep_finalize_skip_pad"
    }
    feed = dict(dep_decode_moe="on", dep_router_feed="on")
    assert set(table(**feed).paths()) == {"dep_decode_moe", "dep_router_feed"}
    with pytest.raises(ValueError, match="builds on dep_finalize_into_combine"):
        table(dep_decode_moe="on", dep_finalize_skip_pad="on")
    with pytest.raises(ValueError, match="builds on dep_decode_moe"):
        table(dep_router_feed="on")
    assert TEP_LEVERS.knob_name("dep_finalize_skip_pad") == (
        "MUSESPARK_OPEN_LEVER_DEP_FINALIZE_SKIP_PAD"
    )
    assert TEP_LEVERS.knob_name("dep_router_feed") == "MUSESPARK_OPEN_LEVER_DEP_ROUTER_FEED"


def test_the_served_set_is_every_fast_path_and_the_installers_cover_it():
    for key, paths in TARGET_PATHS.items():
        assert set(paths.served) == set(DISPATCH.FAST_PATH_NAMES), key
        assert paths.topology.ranks == key[1]
    assert set(TARGET_PATHS) == {(107, size) for size in DISPATCH.RANKS}
    construct, load = _MODELING["CONSTRUCT_PATHS"], _MODELING["LOAD_PATHS"]
    # Two disjoint install points: construction and after the weights load.
    assert not construct & load
    assert construct | load == DISPATCH.FAST_PATH_NAMES
    assert "dep_cute_experts" in load
    for path in DISPATCH.FAST_PATHS:
        want = "load" if path.name in load else "construct"
        assert path.hook == want, path.name
    assert _MODELING["INSTALLED_PATHS"] == set(DISPATCH.FAST_PATH_NAMES)


def test_adopt_admits_every_planned_path_its_shell_installs():
    """``adopt`` refuses a planned path no installer covers; the load-hook paths are installed
    by the shell after the weights load, so ``adopt`` must not refuse them."""
    tree = ast.parse((_DEP_DIR / "modeling.py").read_text())
    adopt = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "adopt"
    )
    names = {node.id for node in ast.walk(adopt) if isinstance(node, ast.Name)}
    assert "INSTALLED_PATHS" in names
    assert "CONSTRUCT_PATHS" not in names
    for key, paths in TARGET_PATHS.items():
        assert not set(paths.served) - _MODELING["INSTALLED_PATHS"], key


def test_no_tep_fast_path_is_served_and_the_tp_families_are_tep_names():
    assert not DISPATCH.FAST_PATH_NAMES & TEP_DISPATCH.FAST_PATH_NAMES
    missing = sorted(set(DISPATCH.TP_ONLY_FAMILIES) - TEP_DISPATCH.FAST_PATH_NAMES)
    assert not missing, f"TP-only families the TEP target no longer names: {missing}"
    on = dict(dep_decode_moe="on", dep_expert_quant="on", dep_finalize_into_combine="on")
    for size in DISPATCH.RANKS:
        assert not set(table(size, **on).paths()) & set(DISPATCH.TP_ONLY_FAMILIES)


@pytest.mark.parametrize("family", ["hot_replicas", "finalize_two_shot", "pool_into_route"])
def test_a_tep_knob_on_raises_and_off_warns(family):
    with pytest.raises(ValueError, match="does not serve"):
        table(**{family: "on"})
    assert any("no effect" in warning for warning in table(**{family: "off"}).warnings)


def test_the_tep_rule_table_is_untouched():
    assert not set(TEP_LEVERS.LEVERS) & DISPATCH.FAST_PATH_NAMES


# --------------------------------------------------------------------------
# The expert placement
# --------------------------------------------------------------------------
LAYERS = range(62)


def _builtin_assignment(num_experts, ep_size, num_local_slots):
    """``MoE._init_load_balancer``'s default ``initial_global_assignments``."""
    return [
        (ep_rank * num_experts // ep_size + local_slot_id) % num_experts
        for ep_rank in range(ep_size)
        for local_slot_id in range(num_local_slots)
    ]


@pytest.mark.parametrize("ep", [4, 8, 16])
def test_the_contiguous_placement_is_the_builtin_assignment(ep):
    placement = PLACEMENT.ExpertPlacement.contiguous(NUM_EXPERTS, ep, LAYERS)
    builtin = tuple(_builtin_assignment(NUM_EXPERTS, ep, NUM_EXPERTS // ep))
    assert all(placement.assignments[layer] == builtin for layer in LAYERS)
    assert placement.slots_per_rank == NUM_EXPERTS // ep and placement.copies == 0
    window = placement.window(61, ep - 1)
    assert window.slot_start == (ep - 1) * NUM_EXPERTS // ep
    assert window.experts() == list(range(window.slot_start, NUM_EXPERTS))


def _zipf_loads(layers, num_experts=NUM_EXPERTS, skew=0.8):
    loads = {}
    for layer in layers:
        order = [(e * 37 + layer * 11) % num_experts for e in range(num_experts)]
        loads[layer] = [0.0] * num_experts
        for rank, expert in enumerate(order):
            loads[layer][expert] = 1000.0 / (rank + 1) ** skew
    return loads


def _busiest(placement, loads, layer):
    per_rank = [0.0] * placement.ep_size
    counts = placement.replica_counts(layer)
    for slot, expert in enumerate(placement.assignments[layer]):
        per_rank[placement.rank_of_slot(slot)] += loads[layer][expert] / counts[expert]
    return max(per_rank) / (sum(per_rank) / len(per_rank))


@pytest.mark.parametrize("ep", [8, 16])
def test_a_balanced_permutation_deals_the_load_evenly(ep):
    # A skew under which no single expert outweighs a rank's mean share.
    loads = _zipf_loads([0, 30, 61], skew=0.3)
    contiguous = PLACEMENT.ExpertPlacement.contiguous(NUM_EXPERTS, ep, loads)
    balanced = PLACEMENT.ExpertPlacement.balanced(loads, ep)
    assert balanced.num_slots == NUM_EXPERTS and balanced.copies == 0
    for layer in loads:
        assert sorted(balanced.assignments[layer]) == list(range(NUM_EXPERTS))
        assert _busiest(balanced, loads, layer) < _busiest(contiguous, loads, layer)
        assert _busiest(balanced, loads, layer) < 1.02
        for rank in range(ep):
            window = balanced.window(layer, rank).expert_ids
            assert list(window) == sorted(window)
    # Deterministic.
    assert PLACEMENT.ExpertPlacement.balanced(loads, ep).digest() == balanced.digest()


def test_copies_go_to_the_hottest_experts_on_distinct_ranks():
    loads = _zipf_loads([5])
    placement = PLACEMENT.ExpertPlacement.balanced(loads, 16, copies_per_rank=1)
    # At Zipf 0.8 the hottest expert outweighs a rank's mean share: only copies relieve it.
    permutation = PLACEMENT.ExpertPlacement.balanced(loads, 16)
    assert _busiest(placement, loads, 5) < _busiest(permutation, loads, 5)
    assert placement.num_slots == NUM_EXPERTS + 16 and placement.slots_per_rank == 17
    counts = placement.replica_counts(5)
    hottest = sorted(range(NUM_EXPERTS), key=lambda e: -loads[5][e])[:16]
    assert {e for e in range(NUM_EXPERTS) if counts[e] > 1} <= set(hottest)
    assert sum(counts) == placement.num_slots
    for expert in range(NUM_EXPERTS):
        ranks = [placement.rank_of_slot(s) for s in placement.replica_slots(5, expert)]
        assert len(ranks) == len(set(ranks)) == counts[expert]


@pytest.mark.parametrize(
    "num_slots,assignment,match",
    [
        (255, list(range(255)), "not a multiple"),
        (256, list(range(255)) + [254], "places no slot for experts \\[255\\]"),
        (256, list(range(255)) + [256], "outside"),
        (240, list(range(240)), "below num_experts"),
        (272, list(range(256)) + [1] * 16, "holds experts \\[1\\] twice"),
        (272, list(range(250)), "lists 250 slots"),
    ],
)
def test_an_invalid_table_is_refused(num_slots, assignment, match):
    with pytest.raises(ValueError, match=match):
        PLACEMENT.ExpertPlacement(NUM_EXPERTS, 16, num_slots, {3: tuple(assignment)})


def test_the_route_of_a_permutation_is_the_expert_slot():
    loads = _zipf_loads([7])
    placement = PLACEMENT.ExpertPlacement.balanced(loads, 16)
    slot_of = {e: s for s, e in enumerate(placement.assignments[7])}
    ids = [[(t * 8 + k) % NUM_EXPERTS for k in range(8)] for t in range(40)]
    ids[3][2] = -1
    for rank in (0, 9):
        routed = placement.route(7, ids, rank)
        for row, out in zip(ids, routed):
            assert out == [slot_of[e] if e >= 0 else placement.num_slots for e in row]


def test_the_route_of_copies_is_round_robin_offset_by_rank_and_restarts_per_block():
    # Rank r holds experts [16 r, 16 r + 16) and one copy of an expert another rank holds;
    # rank 1's copy is expert 0 (slot 33), whose own slot is 0 on rank 0.
    base = list(range(NUM_EXPERTS))
    slots = base[0:16] + [16] + base[16:32] + [0]
    for r in range(2, 16):
        slots += base[r * 16 : (r + 1) * 16] + [r]
    placement = PLACEMENT.ExpertPlacement(NUM_EXPERTS, 16, 272, {0: tuple(slots)})
    assert placement.replica_slots(0, 0) == (0, 33)
    ids = [[0] * 8 for _ in range(4)]
    flat = [s for row in placement.route(0, ids, 0) for s in row]
    assert flat == [0, 33] * 16
    flat = [s for row in placement.route(0, ids, 1) for s in row]
    assert flat == [33, 0] * 16
    assert [s for row in placement.route(0, ids, 1, offset_by_ep_rank=False) for s in row] == (
        [0, 33] * 16
    )
    # 1024 entries per block: block 1 starts its count at 1 (the block index).
    long = [[0] * 8 for _ in range(129)]
    flat = [s for row in placement.route(0, long, 0) for s in row]
    assert flat[1022:1026] == [0, 33, 33, 0]
    assert placement.rank_rows(flat) == [516, 516] + [0] * 14


def test_config_and_yaml_round_trips(tmp_path):
    placement = PLACEMENT.ExpertPlacement.balanced(_zipf_loads(LAYERS), 8, copies_per_rank=1)
    config = placement.to_config()
    assert config["num_slots"] == 264 and config["layer_updates_per_iter"] == 0
    assert sorted(config["initial_global_assignments"]) == list(LAYERS)
    again = PLACEMENT.ExpertPlacement.from_config(config, NUM_EXPERTS, 8)
    assert again == placement and again.digest() == placement.digest()
    as_object = types.SimpleNamespace(**config)
    assert PLACEMENT.ExpertPlacement.from_config(as_object, NUM_EXPERTS, 8) == placement
    path = tmp_path / "eplb.yaml"
    PLACEMENT.dump_yaml(placement, str(path), comment="test placement")
    assert path.read_text().startswith("# test placement\n")
    assert PLACEMENT.load_yaml(str(path), NUM_EXPERTS, 8) == placement
    with pytest.raises(ValueError, match="static"):
        PLACEMENT.ExpertPlacement.from_config(dict(config, layer_updates_per_iter=2), 256, 8)


# --------------------------------------------------------------------------
# Slot windows read off the MoE modules
# --------------------------------------------------------------------------
class _Experts:
    """The fields an expert module carries after ``MoE._init_load_balancer``."""

    def __init__(self, placement, layer, rank, balancer=None, nvfp4=True):
        window = placement.window(layer, rank)
        self.layer_idx = layer
        self.num_slots = placement.num_slots
        self.initial_global_assignments = list(placement.assignments[layer])
        self.slot_start = window.slot_start
        self.slot_end = window.slot_end
        self.expert_size_per_partition = window.local_slots
        self.initial_local_expert_ids = list(window.expert_ids)
        self.layer_load_balancer = balancer
        self.backend = types.SimpleNamespace(has_nvfp4=nvfp4)


def _text_model(placement, rank, balancer=None):
    layers = [
        types.SimpleNamespace(
            layer_idx=layer,
            feed_forward=types.SimpleNamespace(
                experts=_Experts(placement, layer, rank, balancer, nvfp4=layer not in (0, 61))
            ),
        )
        for layer in placement.layers
    ]
    config = types.SimpleNamespace(pretrained_config=types.SimpleNamespace(num_experts=NUM_EXPERTS))
    return types.SimpleNamespace(layers=layers, model_config=config)


@pytest.mark.parametrize("ep,copies", [(8, 0), (16, 0), (16, 1)])
def test_the_windows_on_the_modules_are_the_placement(ep, copies):
    placement = PLACEMENT.ExpertPlacement.balanced(_zipf_loads(LAYERS), ep, copies)
    for rank in (0, ep - 1):
        m = mapping(rank=rank, **dep(ep))
        model = _text_model(placement, rank, balancer=object())
        found, balanced = WEIGHTS.check_placement(model, m)
        assert found == placement and balanced
        bf16 = [layer.feed_forward.experts for layer in model.layers if layer.layer_idx in (0, 61)]
        assert {e.expert_size_per_partition for e in bf16} == {placement.slots_per_rank}


def test_the_contiguous_windows_without_a_balancer():
    placement = PLACEMENT.ExpertPlacement.contiguous(NUM_EXPERTS, 16, LAYERS)
    found, balanced = WEIGHTS.check_placement(_text_model(placement, 3), mapping(rank=3, **dep(16)))
    assert found == placement and not balanced


def test_a_window_that_is_not_the_placement_is_refused():
    placement = PLACEMENT.ExpertPlacement.balanced(_zipf_loads(LAYERS), 16)
    model = _text_model(placement, 2, balancer=object())
    experts = model.layers[10].feed_forward.experts
    experts.initial_local_expert_ids = list(reversed(experts.initial_local_expert_ids))
    with pytest.raises(ValueError, match="layer 10 rank 2 holds slots"):
        WEIGHTS.check_placement(model, mapping(rank=2, **dep(16)))
    experts.initial_local_expert_ids = experts.initial_local_expert_ids[:-1]
    with pytest.raises(ValueError, match="holds 15 experts"):
        WEIGHTS.check_placement(model, mapping(rank=2, **dep(16)))


def test_ranks_holding_different_tables_are_refused():
    placement = PLACEMENT.ExpertPlacement.contiguous(NUM_EXPERTS, 4, LAYERS)

    def others(item):
        is_digest = isinstance(item, list) and item and str(item[0]).startswith("placement")
        return ["placement 0000"] if is_digest else item

    _Distributed.world.others = others
    try:
        with pytest.raises(ValueError, match="different tables"):
            WEIGHTS.check_placement(_text_model(placement, 0), mapping(**dep(4)))
    finally:
        _Distributed.world.others = None


# --------------------------------------------------------------------------
# The decode MoE call
# --------------------------------------------------------------------------
class _Balancer:
    def __init__(self, placement, layer, rank, static=True):
        self.placement, self.layer, self.rank, self.static = placement, layer, rank, static
        self.calls = []

    def is_static_routing(self):
        return self.static

    def route(self, ids, offset_by_ep_rank=False):
        self.calls.append(offset_by_ep_rank)
        routed = self.placement.route(self.layer, ids.tolist(), self.rank, offset_by_ep_rank)
        return torch.tensor(routed, dtype=torch.int32)


class _OneSided:
    pass


class _MoE:
    def __init__(self, m, comm=True, nvfp4=True, balancer=None):
        self.mapping = m
        self._dep = MOE.DepMoeConfig()
        self.experts = types.SimpleNamespace(
            comm=_OneSided() if comm else None,
            backend=types.SimpleNamespace(has_nvfp4=nvfp4),
            layer_load_balancer=balancer,
            calculate_num_chunks=lambda counts: 1,
        )


@pytest.fixture
def one_sided(monkeypatch):
    monkeypatch.setattr(MOE, "is_one_sided", lambda comm: isinstance(comm, _OneSided))


def _metadata(counts):
    return types.SimpleNamespace(all_rank_num_tokens=list(counts))


def test_a_decode_call_is_taken_on_shared_facts(one_sided):
    m = mapping(rank=1, **dep(4))
    moe = _MoE(m)
    call = MOE.DepMoeCall.takes(moe, torch.zeros(24, 8), _metadata([16, 24, 8, 32]), (), {})
    assert call == MOE.DepMoeCall((16, 24, 8, 32), 128)


@pytest.mark.parametrize(
    "change",
    ["no_config", "args", "counts_none", "counts_short", "zero_rows", "no_comm", "bf16",
     "dynamic", "chunks"],
)  # fmt: skip
def test_a_call_outside_the_sequence_is_the_builtin(one_sided, change):
    m = mapping(rank=0, **dep(4))
    placement = PLACEMENT.ExpertPlacement.contiguous(NUM_EXPERTS, 4, [5])
    moe = _MoE(
        m,
        comm=change != "no_comm",
        nvfp4=change != "bf16",
        balancer=_Balancer(placement, 5, 0, static=change != "dynamic"),
    )
    counts = [8, 8, 8, 8]
    args, metadata = (), _metadata(counts)
    if change == "no_config":
        moe._dep = None
    elif change == "args":
        args = (3,)
    elif change == "counts_none":
        metadata = types.SimpleNamespace()
    elif change == "counts_short":
        metadata = _metadata([8, 8])
    elif change == "zero_rows":
        metadata = _metadata([8, 0, 8, 8])
    elif change == "chunks":
        moe.experts.calculate_num_chunks = lambda counts: 2
    assert MOE.DepMoeCall.takes(moe, torch.zeros(8, 8), metadata, args, {}) is None


def test_a_rank_whose_rows_differ_from_its_count_raises(one_sided):
    moe = _MoE(mapping(rank=2, **dep(4)))
    with pytest.raises(RuntimeError, match="the ranks of one call must run one path"):
        MOE.DepMoeCall.takes(moe, torch.zeros(5, 8), _metadata([8, 8, 8, 8]), (), {})


def test_the_slot_route_is_the_balancers_offset_by_rank():
    placement = PLACEMENT.ExpertPlacement.balanced(_zipf_loads([4]), 16, copies_per_rank=1)
    balancer = _Balancer(placement, 4, 5)
    ids = torch.tensor([[(t * 7 + k * 13) % NUM_EXPERTS for k in range(8)] for t in range(27)])
    experts = types.SimpleNamespace(layer_load_balancer=balancer)
    slots = MOE.route_slots(experts, ids.to(torch.int32))
    assert balancer.calls == [True]
    assert slots.tolist() == placement.route(4, ids.tolist(), 5)
    assert MOE.route_slots(types.SimpleNamespace(layer_load_balancer=None), ids) is ids


class MuseSparkOpenMoE:
    """Stands in for the built-in MoE class (the mixin checks the class name)."""

    def forward(self, hidden_states, attn_metadata, *args, **kwargs):
        return ("builtin", hidden_states)


def test_the_mixin_reclasses_every_layer_and_declines_to_the_builtin(one_sided):
    m = mapping(rank=0, **dep(4))
    layers = []
    for idx in range(3):
        moe = MuseSparkOpenMoE()
        moe.mapping = m
        moe.experts = _MoE(m, comm=False).experts
        layers.append(types.SimpleNamespace(layer_idx=idx, feed_forward=moe))
    model = types.SimpleNamespace(layers=layers)
    config = MOE.DepMoeConfig(expert_quant=False)
    assert MOE.install(model, config) == [0, 1, 2]
    moe = layers[0].feed_forward
    assert isinstance(moe, MOE.DepDecodeMoE) and moe._dep is config
    # No comm on the stand-in: every call is the built-in one.
    hidden = torch.zeros(8, 8)
    assert moe.forward(hidden, _metadata([8, 8, 8, 8]))[0] == "builtin"
    # Re-installing keeps one class per base.
    MOE.install(model, config)
    assert type(layers[1].feed_forward) is type(moe)
    wrong = types.SimpleNamespace(
        layers=[types.SimpleNamespace(layer_idx=9, feed_forward=object())]
    )
    with pytest.raises(ValueError, match="layers \\[9\\]"):
        MOE.check(wrong)


class _SequenceComm:
    """A one-sided all-to-all stand-in that records the calls and the payload flag."""

    def __init__(self, events, ep, t_max, hidden):
        self.events, self.ep, self.t_max, self.hidden = events, ep, t_max, hidden
        self.payload_in_workspace = False
        self.workspace = None
        self.resets = 0

    def dispatch(self, hidden_states, hidden_states_sf, token_selected_slots,
                 token_final_scales, all_rank_num_tokens, use_dp_padding):  # fmt: skip
        self.events.append("dispatch")
        rows = self.ep * self.t_max
        top_k = token_selected_slots.shape[1]
        return (
            torch.zeros(rows, hidden_states.shape[1], dtype=torch.uint8),
            torch.zeros(rows, hidden_states_sf.shape[1], dtype=torch.uint8),
            torch.zeros(rows, top_k, dtype=torch.int32),
            torch.full((rows, top_k), 0.5, dtype=token_final_scales.dtype),
        )

    def get_combine_payload_tensor_in_workspace(self, t_max, hidden, dtype):
        assert self.events[-1] == "experts", "the payload view is taken after the experts"
        self.events.append("payload")
        self.workspace = torch.zeros(self.ep, t_max, hidden, dtype=dtype)
        return self.workspace

    def combine(self, payload, all_rank_max_num_tokens):
        self.events.append(("combine", self.payload_in_workspace, payload is self.workspace))
        self.combined_payload = payload.reshape(-1, self.hidden).clone()
        return torch.ones(3, self.hidden, dtype=torch.bfloat16)

    def reset_state(self):
        self.resets += 1


def _sequence_moe(events, finalize_into_combine, fail_experts=False):
    ep, t_max, hidden, top_k, local = 4, 5, 8, 2, 3
    comm = _SequenceComm(events, ep, t_max, hidden)

    def build_run_context(**kwargs):
        # The scheduler's comm plan for do_finalize=False: payload not in the workspace.
        comm.payload_in_workspace = False
        assert (
            kwargs["do_finalize"] is False and kwargs["token_final_scales"].dtype == torch.bfloat16
        )
        return kwargs

    def run_moe(ctx, workspace):
        events.append("experts")
        if fail_experts:
            raise RuntimeError("expert op failed")
        rows = ctx["x"].shape[0]
        return torch.zeros(rows, hidden), None, torch.zeros(rows * top_k, dtype=torch.int32)

    def apply(logits):
        return torch.zeros(logits.shape[0], top_k, dtype=torch.int64), torch.ones(
            logits.shape[0], top_k
        )

    backend = types.SimpleNamespace(
        input_requirement=types.SimpleNamespace(routing_scales_dtype=torch.bfloat16),
        quantize_input=lambda x: (
            torch.zeros(x.shape[0], hidden // 2, dtype=torch.uint8),
            torch.zeros(x.shape[0], hidden // 16 or 1, dtype=torch.uint8),
        ),
        run_moe=run_moe,
    )
    moe = types.SimpleNamespace(
        _dep=MOE.DepMoeConfig(expert_quant=False, finalize_into_combine=finalize_into_combine),
        experts=types.SimpleNamespace(
            routing_method=types.SimpleNamespace(apply=apply, clear_routing_memo=lambda: None),
            comm=comm,
            backend=backend,
            layer_load_balancer=None,
            scheduler=types.SimpleNamespace(_build_run_context=build_run_context),
        ),
        expert_hidden_size=hidden,
        nvtx=lambda name: contextlib.nullcontext(),
        router_logits=lambda h: torch.zeros(h.shape[0], 16),
        pooler=lambda h: h,
        pre_expert_norm=lambda h: h,
        finalize=lambda gemm2, permuted, weights, rows, out_dtype: (
            events.append(("finalize", rows, weights.dtype, out_dtype))
            or torch.full((rows, hidden), 2.0, dtype=out_dtype)
        ),
        unpooler=None,
        _unpool_gather_workspace=None,
        _replicated_projection=lambda module, x, workspace: ("unpooled", x),
    )
    call = MOE.DepMoeCall((t_max, local, 1, 2), ep * t_max)
    return moe, comm, call, torch.zeros(local, hidden, dtype=torch.bfloat16)


@pytest.fixture
def builtin_finalize(monkeypatch):
    """The built-in module ``finalize_into`` swaps its sparse launch in, as a stand-in."""
    parent = "tensorrt_llm._torch.models"
    builtin = _module(
        f"{parent}.modeling_musespark_open", _sparse_post_expert_norm_combine=object()
    )
    package = sys.modules.get(parent)
    if package is None:
        # No built package on this host: a stand-in parent, so the import does not run the
        # real package's bootstrap.
        package = _package(parent, _ROOT / "tensorrt_llm/_torch/models")
        monkeypatch.setitem(sys.modules, parent, package)
    monkeypatch.setitem(sys.modules, builtin.__name__, builtin)
    monkeypatch.setattr(package, "modeling_musespark_open", builtin, raising=False)
    return builtin


@pytest.mark.parametrize("finalize_into_combine", [True, False], ids=["into_combine", "staged"])
def test_the_decode_sequence_order_and_the_payload_flag(builtin_finalize, finalize_into_combine):
    events = []
    moe, comm, call, hidden = _sequence_moe(events, finalize_into_combine)
    launch = builtin_finalize._sparse_post_expert_norm_combine
    out = MOE.decode_moe(moe, hidden, call)
    assert out[0] == "unpooled"
    finalize = ("finalize", call.rows, torch.float32, torch.bfloat16)
    if finalize_into_combine:
        # The payload view after the experts, the finalize stored into it, the combine told
        # the payload is in the workspace and handed that very view.
        assert events == ["dispatch", "experts", "payload", finalize, ("combine", True, True)]
        assert torch.equal(comm.combined_payload, torch.full_like(comm.combined_payload, 2.0))
    else:
        assert events == ["dispatch", "experts", finalize, ("combine", False, False)]
    # The flag is the scheduler's again after the call, and the built-in launch is restored.
    assert comm.payload_in_workspace is False and comm.resets == 0
    assert builtin_finalize._sparse_post_expert_norm_combine is launch


def test_a_failure_after_the_dispatch_resets_the_transport(builtin_finalize):
    events = []
    moe, comm, call, hidden = _sequence_moe(events, True, fail_experts=True)
    with pytest.raises(RuntimeError, match="expert op failed"):
        MOE.decode_moe(moe, hidden, call)
    assert events == ["dispatch", "experts"] and comm.resets == 1


class _Stream:
    """A CUDA stream stand-in that records the waits."""

    def __init__(self, name, events):
        self.name, self.events = name, events

    def wait_stream(self, other):
        self.events.append(f"{self.name} waits {other.name}")


def _overlap_moe(events, monkeypatch):
    """``_sequence_moe`` with a router stream, the stream calls of ``torch.cuda`` recorded."""
    moe, comm, call, hidden = _sequence_moe(events, True)
    main, side = _Stream("main", events), _Stream("side", events)
    current = [main]

    @contextlib.contextmanager
    def on_stream(stream):
        current.append(stream)
        try:
            yield
        finally:
            current.pop()

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: current[-1])
    monkeypatch.setattr(torch.cuda, "stream", on_stream)
    # Under a capture: no ``record_stream`` (the host tensors here could not take it).
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    router_logits, pooler = moe.router_logits, moe.pooler

    def logged_router(h):
        events.append(("router", current[-1].name))
        return router_logits(h)

    def logged_pool(h):
        events.append(("pool", current[-1].name))
        return pooler(h)

    moe.router_logits, moe.pooler = logged_router, logged_pool
    moe._dep = MOE.DepMoeConfig(expert_quant=False, finalize_into_combine=True, router_stream=side)
    return moe, comm, call, hidden


def test_the_router_runs_beside_the_pool_and_the_dispatch_waits_for_it(
    builtin_finalize, monkeypatch
):
    events = []
    moe, comm, call, hidden = _overlap_moe(events, monkeypatch)
    out = MOE.decode_moe(moe, hidden, call)
    assert out[0] == "unpooled"
    assert events[:5] == [
        "side waits main",
        ("router", "side"),
        ("pool", "main"),
        "main waits side",
        "dispatch",
    ]
    assert events[-1] == ("combine", True, True)


def test_the_overlapped_router_hands_the_dispatch_the_same_slots_and_weights(
    builtin_finalize, monkeypatch
):
    seen = []
    for overlap in (False, True):
        events = []
        moe, comm, call, hidden = (
            _overlap_moe(events, monkeypatch) if overlap else _sequence_moe(events, True)
        )
        dispatch = comm.dispatch

        def recording(*args, **kwargs):
            seen.append(
                {k: kwargs[k].clone() for k in ("token_selected_slots", "token_final_scales")}
            )
            return dispatch(*args, **kwargs)

        comm.dispatch = recording
        MOE.decode_moe(moe, hidden, call)
    for key in seen[0]:
        assert torch.equal(seen[0][key], seen[1][key]) and seen[0][key].dtype == seen[1][key].dtype


def test_the_installer_reads_the_plan():
    plan = DISPATCH.plan_of("dep_decode_moe", "dep_finalize_into_combine")
    seen = {}

    def fake_install(model, config):
        seen["config"] = config
        return [0]

    original = MOE.install
    MOE.install = fake_install
    try:
        DECODE_MOE.install(types.SimpleNamespace(layers=[]), mapping(**dep(4)), plan)
    finally:
        MOE.install = original
    assert seen["config"].finalize_into_combine and not seen["config"].expert_quant
    assert plan.reports["dep_decode_moe"] == (True, "")


# --------------------------------------------------------------------------
# The import seam
# --------------------------------------------------------------------------
def test_the_target_reads_other_targets_through_its_seam_only():
    for path in sorted(_DEP_DIR.rglob("*.py")):
        text = path.read_text()
        if path.name == "_tep.py":
            continue
        assert "__sm_107__tep" not in text, path.name
        assert "__sm_107__pp" not in text, path.name
        for match in re.finditer(r"^from (\.+)([\w.]*) import", text, re.MULTILINE):
            # A module of a subpackage (kernels/, mk/, mk/<region>/) may go up once per level,
            # never above the target's package.
            level = len(path.relative_to(_DEP_DIR).parts) - 1
            depth = len(match.group(1)) - level
            assert 1 - level <= depth <= 1, (
                f"{path.name} reaches outside the target: {match.group(0)}"
            )
