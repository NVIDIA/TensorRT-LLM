# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEP target's drafter block decode (``drafter.py``) and its entry through ``t_path.install``,
on the host only (no device, no build).

``drafter.py`` and ``t_path.py`` are loaded from their files under a stand-in package whose
``_tep`` names a stand-in TEP target: the block decode and wide window attention installers
record their calls, the agreement over the ranks gathers stand-in peers. The tests pin:

* the knob: parts, ``all``, order, errors; unset installs nothing, imports nothing and makes no
  collective call;
* the refusals (attention TP, no drafter, no convolutions, the TEP block decode's refusal, the
  wide geometry), agreed over the ranks with the selection, and a refusal installs nothing;
* the install: the TEP installers called with the selected parts, in order, idempotently;
* ``t_path.install``: the drafter parts first, ahead of the T-path parts, and with both knobs
  unset nothing at all.
"""

from __future__ import annotations

import importlib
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
_DEP = "_dep_drafter_under_test"
_TEP = "_dep_drafter_tep_stand_in"
_KNOB = "MUSESPARK_OPEN_DEP_DRAFTER"
_T_KNOB = "MUSESPARK_OPEN_DEP_T_PATH"
_BLOCK_DECODE = f"{_TEP}.kernels.drafter_block_decode.block_decode"
_WIDE = f"{_TEP}.kernels.wide_drafter_window_attention.attention"


class _Calls(list):
    pass


def _tep_stand_ins(calls: _Calls) -> dict:
    """The TEP modules the drafter reads, recording what the drafter asks of them."""

    def install(draft_model, block_conv, block_decode):
        calls.append(("block_decode.install", block_conv, block_decode))
        if block_conv:
            draft_model.conv_class = "fused"
        if block_decode:
            draft_model.forward_name = "windowed_block_decode"

    def wide_install(draft_model):
        calls.append(("wide.install",))
        fresh = not getattr(draft_model, "wide", False)
        draft_model.wide = True
        return fresh

    block_decode = types.ModuleType(_BLOCK_DECODE)
    block_decode.install = install
    block_decode.block_decode_unsupported_reason = lambda d: getattr(d, "decode_refusal", None)
    wide = types.ModuleType(_WIDE)
    wide.install = wide_install
    wide.wide_geometry_unsupported_reason = lambda m: None if m <= 64 else f"{m} rows"

    def agreed_refusal(mapping, local, facts=None):
        calls.append(("agreed_refusal", local, facts))
        others = getattr(mapping, "others", None)
        if others is None or int(getattr(mapping, "tp_size", 1)) <= 1:
            return local
        peers = [(local, facts)] + [others for _ in range(int(mapping.tp_size) - 1)]
        if any(value != facts for _, value in peers):
            return "the TP ranks disagree"
        reasons = sorted({why for why, _ in peers if why is not None})
        return "; ".join(reasons) or None

    dispatch = types.ModuleType(f"{_TEP}.dispatch")
    dispatch.agreed_refusal = agreed_refusal
    packages = {
        name: types.ModuleType(name)
        for name in (
            _TEP,
            f"{_TEP}.kernels",
            f"{_TEP}.kernels.drafter_block_decode",
            f"{_TEP}.kernels.wide_drafter_window_attention",
        )
    }
    for package in packages.values():
        package.__path__ = []
    return {**packages, _BLOCK_DECODE: block_decode, _WIDE: wide, f"{_TEP}.dispatch": dispatch}


@pytest.fixture
def L(monkeypatch):
    """``drafter`` and ``t_path`` loaded from their files, the stand-ins in ``sys.modules``."""
    calls = _Calls()
    dep = types.ModuleType(_DEP)
    dep.__path__ = [str(_DEP_DIR)]
    seam = types.ModuleType(f"{_DEP}._tep")
    seam.TEP_PACKAGE = _TEP
    stubs = {_DEP: dep, f"{_DEP}._tep": seam, **_tep_stand_ins(calls)}
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in (f"{_DEP}.drafter", f"{_DEP}.t_path"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    loaded = types.SimpleNamespace(
        drafter=importlib.import_module(f"{_DEP}.drafter"),
        t_path=importlib.import_module(f"{_DEP}.t_path"),
        calls=calls,
    )
    yield loaded
    for name in (f"{_DEP}.drafter", f"{_DEP}.t_path"):
        sys.modules.pop(name, None)


def _mapping(tp=16, adp=True, others=None):
    return types.SimpleNamespace(tp_size=tp, tp_rank=0, enable_attention_dp=adp, others=others)


def _drafter(convs=5, block_size=8, decode_refusal=None):
    return types.SimpleNamespace(
        attention_convs=[object()] * convs,
        mlp_convs=[object()] * convs,
        block_size=block_size,
        decode_refusal=decode_refusal,
        conv_class="builtin",
        forward_name="dflash_forward",
    )


def _shell(draft_model, mapping):
    model = types.SimpleNamespace(model_config=types.SimpleNamespace(mapping=mapping))
    return types.SimpleNamespace(llm=types.SimpleNamespace(draft_model=draft_model, model=model))


# --------------------------------------------------------------------------
# The knob
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "value, parts",
    [
        (None, ()),
        ("", ()),
        (" ", ()),
        ("all", ("block_conv", "block_decode")),
        ("ALL", ("block_conv", "block_decode")),
        ("block_conv", ("block_conv",)),
        ("block_decode", ("block_decode",)),
        ("block_decode, block_conv", ("block_conv", "block_decode")),
    ],
)
def test_the_knob_selects_parts_in_install_order(L, value, parts):
    env = {} if value is None else {_KNOB: value}
    assert L.drafter.selected_parts(env) == parts


@pytest.mark.parametrize("value", ["on", "1", "drafter", "block_conv,fork"])
def test_the_knob_refuses_unknown_parts(L, value):
    with pytest.raises(ValueError, match=_KNOB):
        L.drafter.selected_parts({_KNOB: value})


def test_unset_knob_installs_nothing_imports_nothing_and_gathers_nothing(L, monkeypatch):
    def forbidden(name):
        raise AssertionError(f"imported {name}")

    monkeypatch.setattr(L.drafter, "tep", forbidden)
    shell = _shell(_drafter(), _mapping())
    assert L.drafter.install(shell, environ={}) == ()
    assert L.drafter.install(shell, environ={_KNOB: ""}) == ()
    assert shell.llm.draft_model.conv_class == "builtin"
    assert L.calls == []


def test_the_declared_tep_modules_only(L):
    with pytest.raises(KeyError):
        L.drafter.tep("kernels.context_kv_fork.fork")
    assert L.drafter.tep("kernels.drafter_block_decode.block_decode") is sys.modules[_BLOCK_DECODE]


# --------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "draft_model, mapping, parts, match",
    [
        (_drafter(), _mapping(tp=4, adp=False), ("block_conv",), "4-way tensor parallel"),
        (None, _mapping(), ("block_conv",), "no drafter"),
        (_drafter(convs=0), _mapping(), ("block_conv",), "no DFlash 2 block convolutions"),
        (
            _drafter(decode_refusal="geometry"),
            _mapping(),
            ("block_decode",),
            "block_decode: geometry",
        ),
        (_drafter(block_size=96), _mapping(), ("block_decode",), "wide window attention: 96 rows"),
    ],
)
def test_a_rank_that_cannot_take_a_part_refuses(L, draft_model, mapping, parts, match):
    assert match in L.drafter.unsupported_reason(draft_model, mapping, parts)


@pytest.mark.parametrize("tp", [1, 4, 8, 16])
def test_an_attention_dp_rank_takes_both_parts(L, tp):
    assert L.drafter.unsupported_reason(_drafter(), _mapping(tp=tp), L.drafter.PARTS) is None


def test_a_drafter_without_convolutions_still_takes_the_block_decode(L):
    assert L.drafter.unsupported_reason(_drafter(convs=0), _mapping(), ("block_decode",)) is None


def test_a_refusal_raises_on_every_rank_and_installs_nothing(L):
    draft_model = _drafter(convs=0)
    with pytest.raises(ValueError, match="no DFlash 2 block convolutions"):
        L.drafter.install(_shell(draft_model, _mapping()), environ={_KNOB: "all"})
    assert draft_model.conv_class == "builtin"
    assert [c[0] for c in L.calls] == ["agreed_refusal"]


def test_a_peer_refusal_refuses_here_too(L):
    draft_model = _drafter()
    mapping = _mapping(others=("peer has no drafter", ("block_conv", "block_decode")))
    with pytest.raises(ValueError, match="peer has no drafter"):
        L.drafter.install(_shell(draft_model, mapping), environ={_KNOB: "all"})
    assert draft_model.forward_name == "dflash_forward"


def test_ranks_that_select_differently_refuse(L):
    mapping = _mapping(others=(None, ("block_conv",)))
    with pytest.raises(ValueError, match="disagree"):
        L.drafter.install(_shell(_drafter(), mapping), environ={_KNOB: "all"})


# --------------------------------------------------------------------------
# The install
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "value, expected",
    [
        ("block_conv", [("block_decode.install", True, False)]),
        ("block_decode", [("block_decode.install", False, True), ("wide.install",)]),
        ("all", [("block_decode.install", True, True), ("wide.install",)]),
    ],
)
def test_the_install_calls_the_tep_installers_for_the_selected_parts(L, value, expected):
    draft_model = _drafter()
    parts = L.drafter.install(_shell(draft_model, _mapping()), environ={_KNOB: value})
    assert parts == L.drafter.selected_parts({_KNOB: value})
    assert L.calls[0] == ("agreed_refusal", None, parts)
    assert L.calls[1:] == expected
    assert (draft_model.conv_class == "fused") == ("block_conv" in parts)
    assert (draft_model.forward_name == "windowed_block_decode") == ("block_decode" in parts)


def test_a_second_install_changes_nothing(L):
    draft_model = _drafter()
    shell = _shell(draft_model, _mapping())
    first = L.drafter.install(shell, environ={_KNOB: "all"})
    state = dict(vars(draft_model))
    assert L.drafter.install(shell, environ={_KNOB: "all"}) == first
    assert vars(draft_model) == state


# --------------------------------------------------------------------------
# The entry through t_path.install
# --------------------------------------------------------------------------
def test_t_path_with_both_knobs_unset_does_nothing(L, monkeypatch):
    def forbidden(name):
        raise AssertionError(f"imported {name}")

    monkeypatch.setattr(L.drafter, "tep", forbidden)
    monkeypatch.setattr(L.t_path, "tep", forbidden)
    assert L.t_path.install(_shell(_drafter(), _mapping()), environ={}, sm=107) == ()
    assert L.calls == []


class _Untouchable:
    """A shell whose every attribute read fails the test."""

    def __getattr__(self, name):
        raise AssertionError(f"install read shell.{name} with the knobs unset")


def test_with_both_knobs_unset_install_reads_nothing_of_the_shell(L):
    assert L.drafter.install(_Untouchable(), environ={}) == ()
    assert L.t_path.install(_Untouchable(), environ={}, sm=107) == ()
    assert L.calls == []


def test_t_path_alone_makes_no_drafter_collective(L, monkeypatch):
    # Only the T-path knob set: the drafter adds no agreement, so the collectives a rank makes
    # are the T path's alone.
    monkeypatch.setattr(L.t_path, "forced_state_reason", lambda sm, mapping: None)
    monkeypatch.setattr(L.t_path, "tep", lambda name: sys.modules[f"{_TEP}.{name}"])
    monkeypatch.setattr(L.t_path, "install_draft_head", lambda llm, m: None)
    draft_model = _drafter()
    parts = L.t_path.install(
        _shell(draft_model, _mapping()), environ={_T_KNOB: "draft_head"}, sm=107
    )
    assert parts == ("draft_head",)
    assert L.calls == [("agreed_refusal", None, ("draft_head",))]
    assert draft_model.conv_class == "builtin"
    assert draft_model.forward_name == "dflash_forward"


def test_t_path_installs_the_drafter_alone(L, monkeypatch):
    def forbidden(name):
        raise AssertionError(f"t_path imported {name}")

    monkeypatch.setattr(L.t_path, "tep", forbidden)
    draft_model = _drafter()
    parts = L.t_path.install(_shell(draft_model, _mapping()), environ={_KNOB: "all"}, sm=107)
    assert parts == ("block_conv", "block_decode")
    assert draft_model.forward_name == "windowed_block_decode"


def test_t_path_installs_the_drafter_first(L, monkeypatch):
    order = []
    monkeypatch.setattr(L.t_path, "forced_state_reason", lambda sm, mapping: None)
    monkeypatch.setattr(L.t_path, "tep", lambda name: sys.modules[f"{_TEP}.{name}"])
    monkeypatch.setattr(L.t_path, "install_draft_head", lambda llm, m: order.append("draft_head"))
    monkeypatch.setattr(
        L.t_path, "install_split_sampler", lambda llm, m: order.append("split_sampler")
    )
    real = L.drafter.install

    def drafter_install(shell, environ=None):
        order.append("drafter")
        return real(shell, environ)

    monkeypatch.setattr(L.drafter, "install", drafter_install)
    env = {_KNOB: "block_conv", _T_KNOB: "draft_head,split_sampler"}
    parts = L.t_path.install(_shell(_drafter(), _mapping()), environ=env, sm=107)
    assert parts == ("block_conv", "draft_head", "split_sampler")
    assert order == ["drafter", "draft_head", "split_sampler"]
