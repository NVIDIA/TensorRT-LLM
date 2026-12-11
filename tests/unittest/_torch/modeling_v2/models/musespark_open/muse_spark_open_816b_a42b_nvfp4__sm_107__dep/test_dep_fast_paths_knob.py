# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEP target's decode fast-path switch (``dispatch.master_snapshot``) on the host only.

``dispatch.py`` and the TEP target's ``levers.py`` / ``dispatch.py`` are loaded from their files
with the leaf modules they import stubbed; the compositions are ``modeling.py``'s ``_SM107*`` /
``TARGET_PATHS`` statements run over the loaded ``dispatch``. The tests pin:

* ``MUSESPARK_OPEN_DEP_FAST_PATHS=on`` selects every lever of ``FAST_PATHS``, which is exactly
  ``FULL_STACK``, the levers of the whole DEP16 decode stack;
  ``MUSESPARK_OPEN_DEP_DRAFT_GLUE_FOLD=off`` leaves out ``dep_mk_glue_draft`` alone; unset or
  ``off`` selects none;
* the lever table the switch resolves at DEP16 on a generation server is the table the same
  levers resolve as per-lever knobs: the same levers, each from the ``knob`` source, with the
  same parameters, and the TEP lever knobs and the role hint of a generation server still
  parse;
* a per-lever ``MUSESPARK_OPEN_LEVER_DEP_*`` knob is retired: setting one raises and names the
  switch; a value outside on / off raises.
"""

from __future__ import annotations

import ast
import enum
import importlib
import importlib.util
import re
import sys
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[7]
_FAMILY = _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
_TEP_DIR = _FAMILY / "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
_DEP_DIR = _FAMILY / "muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
_V2 = "tensorrt_llm._torch._experimental.modeling_v2"
_TEP_PKG = f"{_V2}.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
_TEP_ALIAS = "_musespark_open_tep_under_dep_fast_paths_test"
_DEP_ALIAS = "_musespark_open_dep_fast_paths_under_test"

#: The levers of the whole DEP16 decode stack.
FULL_STACK = frozenset(
    {
        "dep_cute_experts",
        "dep_cute_handoff",
        "dep_cute_pdl",
        "dep_decode_fmha",
        "dep_decode_moe",
        "dep_dense_gemm_pin",
        "dep_expert_quant",
        "dep_finalize_into_combine",
        "dep_finalize_skip_pad",
        "dep_full_attention_mr",
        "dep_logits_bf16",
        "dep_mk_attn",
        "dep_mk_front_join",
        "dep_mk_front_prep",
        "dep_mk_front_prep_x2",
        "dep_mk_glue",
        "dep_mk_glue_draft",
        "dep_preattn_prep",
        "dep_prep_append",
        "dep_prep_append_swa",
        "dep_router_feed",
        "dep_router_overlap",
    }
)

#: Lever variables of a generation server other than the DEP levers: TEP lever knobs set
#: ``off`` and the role hint.
OTHER_LEVER_KNOBS = {
    "MUSESPARK_OPEN_LEVER_CONTEXT_FP8_ATTN_GATHER": "off",
    "MUSESPARK_OPEN_LEVER_CONTEXT_FP8_DENSE": "off",
    "MUSESPARK_OPEN_LEVER_DECODE_QKV_MXFP8": "off",
    "MUSESPARK_OPEN_LEVER_SWA_ONE_CLUSTER_BLOCK": "off",
    "MUSESPARK_OPEN_LEVER__ROLE": "gen",
}


class _Mode(str, enum.Enum):
    OFF = "off"
    AUTO = "auto"
    REQUIRE = "require"


class _Log:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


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


#: The retired-variable helper (standard library only), loaded from its file.
RETIRED_ENV = _file_module(
    "tensorrt_llm._torch.retired_env", _ROOT / "tensorrt_llm/_torch/retired_env.py"
)

_STUBS = {
    f"{_V2}._router_index": _module("_router_index", ModelingV2Mode=_Mode),
    "tensorrt_llm._torch.retired_env": RETIRED_ENV,
    "tensorrt_llm._torch.distributed.communicator": _module("communicator", Distributed=None),
    "tensorrt_llm.logger": _module("logger", logger=_Log()),
}


def _load():
    saved = {name: sys.modules.get(name) for name in _STUBS}
    sys.modules.update(_STUBS)
    names = (f"{_TEP_PKG}.levers", f"{_TEP_PKG}.dispatch")
    try:
        sys.modules[_TEP_ALIAS] = _package(_TEP_ALIAS, _TEP_DIR)
        levers = importlib.import_module(f"{_TEP_ALIAS}.levers")
        sys.modules[names[0]] = levers
        sys.modules[names[1]] = importlib.import_module(f"{_TEP_ALIAS}.dispatch")
        sys.modules[_DEP_ALIAS] = _package(_DEP_ALIAS, _DEP_DIR)
        dispatch = importlib.import_module(f"{_DEP_ALIAS}.dispatch")
        dispatch.known_levers()  # reads the TEP registry while it is reachable
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        for name in names:
            sys.modules.pop(name, None)
    return levers, dispatch


def _compositions(dispatch) -> dict:
    """``modeling.py``'s ``_SM107*`` / ``TARGET_PATHS`` statements run over ``dispatch``."""
    wanted = re.compile(r"^(_SM107\w*|TARGET_PATHS)$")
    body = [
        node
        for node in ast.parse((_DEP_DIR / "modeling.py").read_text()).body
        if isinstance(node, ast.Assign)
        and all(isinstance(t, ast.Name) and wanted.match(t.id) for t in node.targets)
    ]
    namespace = {"_dispatch": dispatch}
    exec(compile(ast.Module(body=body, type_ignores=[]), "modeling.py", "exec"), namespace)
    return namespace["TARGET_PATHS"]


LEVERS, DISPATCH = _load()
TARGET_PATHS = _compositions(DISPATCH)
ON = {DISPATCH.FAST_PATHS_KNOB: "on"}


def _table(snapshot):
    """A DEP16 generation server's lever table (sm107; a test shape of 40 requests and 320
    tokens per rank)."""
    return DISPATCH.table_for(TARGET_PATHS, 107, 16, (128, 16), 40, "gen", snapshot, 320)


def _per_lever_snapshot(names) -> dict:
    return {**OTHER_LEVER_KNOBS, **{LEVERS.knob_name(name): "on" for name in names}}


def test_the_switch_selects_every_fast_path_and_they_are_the_full_stack():
    assert DISPATCH.FAST_PATH_NAMES == FULL_STACK
    assert DISPATCH.selected_fast_paths(ON) == FULL_STACK
    assert DISPATCH.closure(FULL_STACK) == FULL_STACK
    assert DISPATCH.selected_fast_paths({**ON, DISPATCH.DRAFT_GLUE_FOLD_KNOB: "off"}) == (
        FULL_STACK - {"dep_mk_glue_draft"}
    )
    assert DISPATCH.selected_fast_paths({**ON, DISPATCH.DRAFT_GLUE_FOLD_KNOB: "on"}) == FULL_STACK
    for off in ({}, {DISPATCH.FAST_PATHS_KNOB: ""}, {DISPATCH.FAST_PATHS_KNOB: "off"}):
        assert DISPATCH.selected_fast_paths(off) == frozenset(), off
        assert DISPATCH.selected_fast_paths({**off, DISPATCH.DRAFT_GLUE_FOLD_KNOB: "off"}) == (
            frozenset()
        )
    assert not any(DISPATCH.DEPENDS_ON[name] == (DISPATCH.DRAFT_GLUE_FOLD,) for name in FULL_STACK)


@pytest.mark.parametrize("fold", ["on", "off"])
def test_the_switch_resolves_the_table_the_per_lever_knobs_resolved(fold):
    environ = {**ON, DISPATCH.DRAFT_GLUE_FOLD_KNOB: fold}
    stack = FULL_STACK if fold == "on" else FULL_STACK - {"dep_mk_glue_draft"}
    new = _table(DISPATCH.master_snapshot(OTHER_LEVER_KNOBS, environ))
    old = _table(_per_lever_snapshot(stack))
    assert set(new.paths()) == set(old.paths()) == stack
    for name in DISPATCH.FAST_PATH_NAMES:
        assert new.decisions[name].source == old.decisions[name].source, name
        assert new.decisions[name].on == old.decisions[name].on, name
    for name in stack:
        assert new.decisions[name].source == "knob", name
    assert new.as_json({}) == old.as_json({})
    assert new.describe() == old.describe()


def test_without_the_switch_the_table_has_no_dep_lever():
    table = _table(DISPATCH.master_snapshot(OTHER_LEVER_KNOBS, {}))
    assert set(table.paths()) == set()


def test_the_snapshot_keeps_the_other_lever_knobs_and_adds_only_the_selected_levers():
    snapshot = DISPATCH.master_snapshot(OTHER_LEVER_KNOBS, ON)
    assert {k: v for k, v in snapshot.items() if k in OTHER_LEVER_KNOBS} == OTHER_LEVER_KNOBS
    added = set(snapshot) - set(OTHER_LEVER_KNOBS)
    assert added == {LEVERS.knob_name(name) for name in FULL_STACK}
    assert all(snapshot[name] == "on" for name in added)
    assert DISPATCH.master_snapshot(OTHER_LEVER_KNOBS, {}) == OTHER_LEVER_KNOBS


@pytest.mark.parametrize(
    "name", ["MUSESPARK_OPEN_LEVER_DEP_DECODE_MOE", "MUSESPARK_OPEN_LEVER_DEP_MK_GLUE_DRAFT"]
)
@pytest.mark.parametrize("value", ["on", "off", "auto"])
def test_a_per_lever_knob_is_retired(name, value):
    with pytest.raises(
        RETIRED_ENV.RetiredEnvError,
        match=f"{name} is retired: use MUSESPARK_OPEN_DEP_FAST_PATHS=on",
    ):
        DISPATCH.master_snapshot({**OTHER_LEVER_KNOBS, name: value}, ON)
    with pytest.raises(RETIRED_ENV.RetiredEnvError, match="retired"):
        DISPATCH.master_snapshot({name: value}, {})


@pytest.mark.parametrize(
    "knob", ["MUSESPARK_OPEN_DEP_FAST_PATHS", "MUSESPARK_OPEN_DEP_DRAFT_GLUE_FOLD"]
)
def test_a_value_outside_on_and_off_raises(knob):
    with pytest.raises(ValueError, match="expected on or off"):
        DISPATCH.selected_fast_paths({**ON, knob: "auto"})
    assert DISPATCH.selected_fast_paths({**ON, knob: " ON "}) == FULL_STACK
    assert DISPATCH.selected_fast_paths({**ON, knob: "1"}) == FULL_STACK


def test_the_switches_are_the_documented_names():
    assert DISPATCH.FAST_PATHS_KNOB == "MUSESPARK_OPEN_DEP_FAST_PATHS"
    assert DISPATCH.DRAFT_GLUE_FOLD_KNOB == "MUSESPARK_OPEN_DEP_DRAFT_GLUE_FOLD"
    assert DISPATCH.RETIRED_LEVER_PREFIX == LEVERS.PREFIX + "DEP_"
    assert not any(
        name.startswith("dep_") for name in DISPATCH.known_levers() if name not in FULL_STACK
    )
