# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEP shell's load hooks on the host only: where the world-1 T path installs.

``modeling.py`` is loaded from its file inside a stand-in package whose sibling modules
(``dispatch``, ``moe``, ``placement``, ``weights``, ``t_path``) and heavy imports (the
built-in model classes, the attention metadata, the model config, the router index, the
logger) are stand-ins, so only the shell's own methods run. The tests pin:

* ``load_draft_weights``: the built-in drafter load first, then ``t_path.install(shell)``
  once, the built-in result returned; a refusal propagates;
* ``post_load_weights``: ``t_path.install(shell)`` on every call, with or without a
  composed lever plan, before the lever table is logged (once);
* ``cache_derived_state`` reaches the same hook;
* with ``dep_dense_gemm_pin`` in the plan, the hook proves and arms the dense pins once (agreed
  over the ranks), before the lever table is logged; without it, it never touches them;
* with ``dep_cute_experts`` in the plan, the hook installs the CuTe expert op once (after the
  dense pins, before the lever table); without it, the installer is never reached;
* with the real ``t_path.install`` and its knob unset, nothing of the shell is read.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[7]
_DEP_DIR = (
    _ROOT
    / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
    / "muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
)
_PKG = "_musespark_open_dep_shell_under_test"


def _module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


class _Log:
    def __init__(self) -> None:
        self.records: list = []

    def info(self, message, *args, **kwargs) -> None:
        self.records.append(str(message))

    warning = info


class _BuiltinShell:
    """``MuseSparkOpenOmniForConditionalGeneration``: records the drafter load."""

    def __init__(self, *args, **kwargs) -> None:
        self.events: list = []

    def load_draft_weights(self, *args, **kwargs):
        self.events.append(("builtin_load_draft_weights", args, kwargs))
        return "builtin-result"


class _Plan:
    def __init__(self, composed: bool, paths=()) -> None:
        self.composed = composed
        self.rank0 = True
        self.paths = frozenset(paths)
        self.reports: dict = {}

    def enabled(self, name: str) -> bool:
        return name in self.paths

    def installed(self, name: str, ok: bool, why: str = "") -> None:
        self.reports[name] = ok

    def report(self) -> str:
        return "{}"


class _DensePin:
    """``dense_pin``: records ``check`` / ``arm`` on the shell's event list."""

    def __init__(self, events: list) -> None:
        self.events = events

    def check(self, model):
        self.events.append(("dense_pin.check", model))
        return types.SimpleNamespace(version=130800)

    def arm(self, model, pins):
        self.events.append(("dense_pin.arm", model))
        return {"qkv": 62}

    def describe(self):
        return "qkv at 5 row counts (96..128)"


class _TPath:
    """``t_path``: records ``install`` calls on the shell's event list."""

    def __init__(self, error: Exception = None) -> None:
        self.calls: list = []
        self.error = error

    def install(self, shell, environ=None, sm=None):
        self.calls.append(shell)
        shell.events.append(("t_path.install",))
        if self.error is not None:
            raise self.error
        return ("draft_head",)


def _load_modeling(t_path, log, dense_pin=None):
    dispatch = _module(
        "dispatch",
        NO_PATHS=_Plan(False),
        TAG="[dep]",
        TargetPaths=lambda **kw: kw,
        agreed_install=lambda mapping, install, refusals=(ValueError,): install(),
        MK_PATHS=frozenset(),
    )
    for name in ("ONE_NODE_DEP4", "TWO_NODE_DEP8", "FOUR_NODE_DEP16"):
        setattr(dispatch, name, name)
    stubs = {
        "tensorrt_llm._torch._experimental.modeling_v2._router_index": _module(
            "_router_index", resolved_facts=lambda cls: None, resolved_mode=lambda cls: None
        ),
        "tensorrt_llm._torch.attention.backends.interface": _module(
            "interface", AttentionMetadata=object
        ),
        "tensorrt_llm._torch.model_config": _module("model_config", ModelConfig=object),
        "tensorrt_llm._torch.models.modeling_musespark_open": _module(
            "modeling_musespark_open", MuseSparkOpenModel=type("MuseSparkOpenModel", (), {})
        ),
        "tensorrt_llm._torch.models.modeling_musespark_open_omni": _module(
            "modeling_musespark_open_omni",
            MuseSparkOpenOmniForConditionalGeneration=_BuiltinShell,
        ),
        "tensorrt_llm.logger": _module("logger", logger=log),
        _PKG: _module(_PKG, __path__=[str(_DEP_DIR)]),
        f"{_PKG}.dispatch": dispatch,
        f"{_PKG}.moe": _module("moe"),
        f"{_PKG}.placement": _module("placement"),
        f"{_PKG}.weights": _module("weights"),
        f"{_PKG}.t_path": t_path,
        f"{_PKG}.dense_pin": dense_pin or _module("dense_pin"),
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location(f"{_PKG}.modeling", _DEP_DIR / "modeling.py")
        module = importlib.util.module_from_spec(spec)
        module.__package__ = _PKG
        spec.loader.exec_module(module)
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    return module


def _shell(modeling, composed: bool = False, paths=()):
    cls = modeling.ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep
    shell = cls.__new__(cls)
    shell.events = []
    shell._plan = _Plan(composed, paths)
    shell.llm = types.SimpleNamespace(
        model=types.SimpleNamespace(model_config=types.SimpleNamespace(mapping="mapping"))
    )
    return shell


def test_the_drafter_load_then_installs_the_t_path():
    t_path = _TPath()
    modeling = _load_modeling(t_path, _Log())
    shell = _shell(modeling)
    result = shell.load_draft_weights("weights", weight_mapper="mapper")
    assert result == "builtin-result"
    assert shell.events == [
        ("builtin_load_draft_weights", ("weights",), {"weight_mapper": "mapper"}),
        ("t_path.install",),
    ]
    assert t_path.calls == [shell]


def test_a_t_path_refusal_at_the_drafter_load_propagates():
    t_path = _TPath(ValueError("draft_head cannot run here"))
    modeling = _load_modeling(t_path, _Log())
    shell = _shell(modeling)
    with pytest.raises(ValueError, match="draft_head cannot run here"):
        shell.load_draft_weights("weights")
    assert shell.events[0][0] == "builtin_load_draft_weights"


@pytest.mark.parametrize("composed", [False, True], ids=["no_plan", "composed"])
def test_the_post_load_hook_installs_the_t_path_with_or_without_a_plan(composed):
    t_path, log = _TPath(), _Log()
    modeling = _load_modeling(t_path, log)
    shell = _shell(modeling, composed)
    shell.post_load_weights()
    shell.post_load_weights()
    shell.cache_derived_state()
    assert t_path.calls == [shell, shell, shell]
    tables = [record for record in log.records if "lever table" in record]
    assert len(tables) == (1 if composed else 0)


def test_with_the_knob_unset_install_reads_nothing_of_the_shell(monkeypatch):
    """The real ``t_path.install`` with ``MUSESPARK_OPEN_DEP_T_PATH`` unset returns () before it
    reads anything of the shell."""
    source = (_DEP_DIR / "t_path.py").read_text()
    origin = str(_DEP_DIR / "t_path.py")
    # The selection and the entry only: the module's other code reaches the TEP target.
    head = source.partition("# ---- the forced-acceptance policy")[0]
    head = head.replace("import torch\n\nfrom . import _tep\n", "")
    namespace: dict = {}
    exec(compile(head, origin, "exec"), namespace)
    monkeypatch.delenv(namespace["KNOB"], raising=False)
    assert namespace["selected_parts"]() == ()
    # ``install`` imports the drafter entry relatively; run the real drafter.py (with its knob
    # unset) in place of that import, as the head above runs without ``_tep``.
    drafter_path = _DEP_DIR / "drafter.py"
    drafter_ns: dict = {"__name__": "dep_drafter_under_test"}
    exec(
        compile(
            drafter_path.read_text().replace("from . import _tep\n", ""),
            str(drafter_path),
            "exec",
        ),
        drafter_ns,
    )
    monkeypatch.delenv(drafter_ns["KNOB"], raising=False)
    namespace["_drafter"] = types.SimpleNamespace(install=drafter_ns["install"])
    install_source = source[source.index("def install(shell") :].replace(
        "    from . import drafter as _drafter\n", ""
    )
    exec(compile(install_source, origin, "exec"), namespace)

    class _Untouchable:
        def __getattr__(self, name):
            raise AssertionError(f"install read shell.{name} with the knob unset")

    assert namespace["install"](_Untouchable()) == ()


@pytest.mark.parametrize("paths", [(), ("dep_dense_gemm_pin",)], ids=["pin_off", "pin_on"])
def test_the_post_load_hook_arms_the_dense_pins_once_when_planned(paths):
    t_path, log = _TPath(), _Log()
    events: list = []
    modeling = _load_modeling(t_path, log, _DensePin(events))
    shell = _shell(modeling, True, paths)
    shell.post_load_weights()
    shell.post_load_weights()
    shell.cache_derived_state()
    model = shell.llm.model
    if paths:
        assert events == [("dense_pin.check", model), ("dense_pin.arm", model)]
        assert shell._plan.reports == {"dep_dense_gemm_pin": True}
        armed = [i for i, r in enumerate(log.records) if "armed 62 projections" in r]
        tables = [i for i, r in enumerate(log.records) if "lever table" in r]
        assert len(armed) == 1 and len(tables) == 1 and armed[0] < tables[0]
    else:
        assert events == []
        assert shell._plan.reports == {}


class _DecodeMoe:
    """``kernels.decode_moe``: records ``install_cute_experts``."""

    def __init__(self, events: list) -> None:
        self.events = events

    def install_cute_experts(self, model, mapping, plan, config, compute_capability):
        self.events.append(("install_cute_experts", model, mapping, config, compute_capability))
        plan.installed("dep_cute_experts", True)
        return [1, 2]


@pytest.mark.parametrize("paths", [(), ("dep_cute_experts",)], ids=["cute_off", "cute_on"])
def test_the_post_load_hook_installs_the_cute_experts_once_when_planned(paths, monkeypatch):
    t_path, log = _TPath(), _Log()
    events: list = []
    modeling = _load_modeling(t_path, log)
    decode_moe = _DecodeMoe(events)
    kernels = _module(f"{_PKG}.kernels", __path__=[], decode_moe=decode_moe)
    monkeypatch.setitem(sys.modules, _PKG, _module(_PKG, __path__=[str(_DEP_DIR)]))
    monkeypatch.setitem(sys.modules, f"{_PKG}.kernels", kernels)
    monkeypatch.setitem(sys.modules, f"{_PKG}.kernels.decode_moe", decode_moe)
    shell = _shell(modeling, True, paths)
    shell._capability = (10, 7)
    config = types.SimpleNamespace(cute_experts=False)
    shell.llm.model._moe_config = config
    shell.post_load_weights()
    shell.post_load_weights()
    shell.cache_derived_state()
    model = shell.llm.model
    if paths:
        assert events == [("install_cute_experts", model, "mapping", config, (10, 7))]
        assert shell._plan.reports == {"dep_cute_experts": True}
    else:
        assert events == []
        assert shell._plan.reports == {}
    assert len([r for r in log.records if "lever table" in r]) == 1


def test_the_cute_experts_need_the_decode_moe_config(monkeypatch):
    modeling = _load_modeling(_TPath(), _Log())
    events: list = []
    decode_moe = _DecodeMoe(events)
    kernels = _module(f"{_PKG}.kernels", __path__=[], decode_moe=decode_moe)
    monkeypatch.setitem(sys.modules, _PKG, _module(_PKG, __path__=[str(_DEP_DIR)]))
    monkeypatch.setitem(sys.modules, f"{_PKG}.kernels", kernels)
    monkeypatch.setitem(sys.modules, f"{_PKG}.kernels.decode_moe", decode_moe)
    shell = _shell(modeling, True, ("dep_cute_experts",))
    shell.llm.model._moe_config = None
    with pytest.raises(ValueError, match="builds on dep_decode_moe"):
        shell.post_load_weights()
    assert events == []
