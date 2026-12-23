# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the Muse Spark Open GB300 and Vera Rubin deployment defaults (``deployment_defaults``)."""

import types
from pathlib import Path

import pytest

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open import (
    deployment_defaults as dd,
)

pytestmark = pytest.mark.cpu_only


def _facts(max_batch_size, max_num_tokens, disaggregated):
    return types.SimpleNamespace(
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        disaggregated=disaggregated,
    )


def _mapping(tp):
    return types.SimpleNamespace(tp_size=tp)


@pytest.mark.parametrize(
    "env, facts, role",
    [
        ({}, _facts(64, 8192, False), "agg"),
        ({}, _facts(64, 8192, True), "ctx"),
        ({}, _facts(4, 32, True), "gen"),
        ({}, _facts(31, 512, True), "gen"),
        ({}, _facts(1, 512, True), "gen"),
        ({dd.ROLE_ENV: "ctx"}, _facts(4, 32, True), "ctx"),
        ({}, None, None),
    ],
)
def test_infer_role(env, facts, role):
    assert dd.infer_role(env, facts)[0] == role


@pytest.mark.parametrize(
    "mbs, point", [(1, None), (2, 2), (3, 4), (4, 4), (5, 8), (8, 8), (9, 16), (31, 31), (32, None)]
)
def test_f11_point(mbs, point):
    assert dd.f11_point(mbs) == point


def test_profiles_by_layout():
    switches, name = dd.profile(103, 4, "agg", 64)
    assert name == "tep4-agg"
    assert switches["MUSESPARK_OPEN_SWA_CL8"] == "all"
    assert "MUSESPARK_OPEN_SP_TAIL_PIPELINE" not in switches
    assert "early_expert_ids" in switches["MUSESPARK_OPEN_SM103_TEP4_EXTRA_PATHS"]
    switches, name = dd.profile(103, 4, "ctx", 64)
    assert switches["MUSESPARK_OPEN_SP_DROP_PARTS"] == "ce_gather"
    # A context server runs no decode step: none of the decode-path extra paths (early_expert_ids
    # refuses to start without the persistent expert window a static placement leaves unbuilt).
    assert not set(dd.TEP4_DECODE) & set(switches)
    assert "MUSESPARK_OPEN_SM103_TEP4_EXTRA_PATHS" in dd.profile(103, 4, "gen", 8)[0]
    switches, name = dd.profile(103, 8, "gen", 4)
    assert name == "tep8-gen-f11-b4" and switches[dd.F11_ENV] == "1"
    # TEP4-only switches never reach a TEP8 process (F11 reads MUSESPARK_OPEN_SWA_CL8 too).
    assert not set(dd.TEP4) & set(switches)
    switches, name = dd.profile(103, 8, "gen", 1)
    assert name == "tep8-gen-tep" and dd.F11_ENV not in switches
    assert "MUSESPARK_OPEN_LARGE_NORM_GATE" not in switches
    assert dd.profile(103, 8, "agg", 6)[1] == "tep8-agg-tep"
    assert dd.profile(107, 8, "gen", 5) == ({}, "none")
    assert dd.profile(103, 16, "gen", 4) == ({}, "none")


def test_apply_keeps_the_environment():
    env = {"MUSESPARK_OPEN_SWA_CL8": "0"}
    applied = dd.apply((10, 3), _mapping(4), _facts(64, 8192, False), env)
    assert env["MUSESPARK_OPEN_SWA_CL8"] == "0"
    assert "MUSESPARK_OPEN_SWA_CL8" not in applied
    assert env["MUSESPARK_OPEN_FMK_CONTEXT_FMHA"] == "1"
    assert dd.ROLE_ENV not in env  # agg: the lever table derives it


def test_apply_sets_the_inferred_role_and_f11():
    env = {}
    dd.apply((10, 3), _mapping(8), _facts(16, 128, True), env)
    assert env[dd.ROLE_ENV] == "gen"
    assert env[dd.F11_ENV] == "1"
    assert env["MUSESPARK_OPEN_TEP8_WIDE_WINDOW_GEOMETRY"] == "1"


def test_apply_f11_opt_out_keeps_tep_target():
    env = {dd.F11_ENV: "0"}
    applied = dd.apply((10, 3), _mapping(8), _facts(4, 32, True), env)
    assert env[dd.F11_ENV] == "0"
    assert not [
        k for k in applied if k.startswith(("MUSESPARK_OPEN_SM103_TEP8_", "MUSESPARK_OPEN_TEP8_"))
    ]


def test_apply_off():
    env = {dd.ENABLE_ENV: "0"}
    assert dd.apply((10, 3), _mapping(4), _facts(64, 8192, False), env) == {}
    assert env == {dd.ENABLE_ENV: "0"}


def test_apply_off_sm103():
    # sm107 TP8 generation at an unmeasured max_batch_size (2, 3, 4, 6, 8, 10, 16, 32 and 64 have profiles).
    env = {}
    assert dd.apply((10, 7), _mapping(8), _facts(5, 40, True), env) == {}
    assert env == {}


# ---- sm107 (Vera Rubin): the measured points, exact keys only ----

_SM107_KEYS = [
    ((8, 1, "agg", 1), "sm107-tep8-agg-b1"),
    ((1, 4, "ctx", 64), "sm107-pp4-tep1-ctx-b64"),
    ((4, 1, "gen", 96), "sm107-tep4-gen-b96"),
    ((4, 1, "ctx", 32), "sm107-tep4-ctx-b32"),
    ((8, 1, "gen", 2), "sm107-tep8-gen-b2"),
    ((8, 1, "gen", 3), "sm107-tep8-gen-b3"),
    ((8, 1, "gen", 4), "sm107-tep8-gen-b4"),
    ((8, 1, "gen", 6), "sm107-tep8-gen-b6"),
    ((8, 1, "gen", 8), "sm107-tep8-gen-b8"),
    ((8, 1, "gen", 10), "sm107-tep8-gen-b10"),
    ((8, 1, "gen", 16), "sm107-tep8-gen-b16"),
    ((8, 1, "gen", 32), "sm107-tep8-gen-b32"),
    ((8, 1, "gen", 64), "sm107-tep8-gen-b64"),
]


@pytest.mark.parametrize("key, name", _SM107_KEYS)
def test_sm107_points_resolve_exactly(key, name):
    tp, pp, role, mbs = key
    switches, got = dd.profile(107, tp, role, mbs, pp)
    assert got == name
    assert switches == dict(dd.SM107_POINTS[key]) and switches
    # Switches only: the role comes from infer_role, never from the table.
    assert dd.ROLE_ENV not in switches


# ---- the release line (SM107_RELEASE): its recipes' switches, per server ----

#: The release servers per key (dsb agentx/musespark/verarubin/vr_e2el_line).
_RELEASE_KEYS = {
    (8, 1, "agg", 1): "x1170_c1",
    (1, 4, "ctx", 64): "x240_c252 / x391_c620 / x700m10_c275 / x833_c170 context",
    (4, 1, "ctx", 32): "x523_c220 context",
    (8, 1, "gen", 8): "x833_c170 generation",
    (8, 1, "gen", 10): "x700m10_c275 generation",
    (8, 1, "gen", 16): "x523_c220 generation",
    (8, 1, "gen", 32): "x391_c620 generation",
    (8, 1, "gen", 64): "x240_c252 generation",
}


def test_sm107_release_points():
    assert set(dd.SM107_RELEASE) == set(_RELEASE_KEYS)
    for key, release in dd.SM107_RELEASE.items():
        tp, pp, role, mbs = key
        switches, _ = dd.profile(107, tp, role, mbs, pp)
        # The release switches are in the point's profile, and add to its measured switches without overriding one.
        assert {k: switches[k] for k in release} == dict(release), _RELEASE_KEYS[key]
        assert not set(release) & set(dd._SM107_MEASURED.get(key, {})), _RELEASE_KEYS[key]
        assert switches == {**dd._SM107_MEASURED.get(key, {}), **release}
        # Never the table's own switch or the role: those stay inputs.
        assert not {dd.ENABLE_ENV, dd.ROLE_ENV} & set(release)
    # Every release decode server runs the exact rejection-sampler fast paths; every TEP8 generation server the
    # shared generation block.
    for key, release in dd.SM107_RELEASE.items():
        if key[2] in ("agg", "gen"):
            assert dict(dd._RELEASE_RS).items() <= dict(release).items()
        if key[2] == "gen":
            assert dict(dd._RELEASE_TEP8_GEN).items() <= dict(release).items()


def test_sm107_release_apply_keeps_the_environment():
    # A recipe value still wins over the release default (the candidate x700_c260 keeps its burst base this way).
    env = {"TLLM_GEN_BURST_GATE": "0", dd.ROLE_ENV: "gen"}
    mapping = types.SimpleNamespace(tp_size=8, pp_size=1)
    applied = dd.apply((10, 7), mapping, _facts(10, 80, True), env)
    assert env["TLLM_GEN_BURST_GATE"] == "0" and "TLLM_GEN_BURST_GATE" not in applied
    assert env["MUSESPARK_OPEN_EXPERT_CUBINS"] == "v53_dlc2"
    assert env["TLLM_GEN_BURST_BASE"] == "6"


@pytest.mark.parametrize(
    "tp, pp, role, mbs",
    [
        (8, 1, "agg", 2),
        (8, 1, "gen", 1),
        (8, 1, "gen", 5),
        (8, 1, "gen", 12),
        (8, 1, "gen", 31),
        (4, 1, "ctx", 64),
        (4, 1, "gen", 32),
        (4, 1, "agg", 32),
        (1, 4, "ctx", 32),
        (4, 2, "ctx", 64),
        (8, 1, "ctx", 32),
    ],
)
def test_sm107_other_deployments_get_nothing(tp, pp, role, mbs):
    assert dd.profile(107, tp, role, mbs, pp) == ({}, "none")


_V53_ON_AGENTX = (
    Path(__file__).resolve().parents[6] / "examples/musespark_open/vr_sm107/v53_on_agentx"
)

#: The v5.3 profiles and the v53_on_agentx file each was built with (the point's =off knobs on this branch).
_V53_FILES = [
    ((4, 1, "ctx", 32), "ctx_tep4_mbs32.env"),
    ((8, 1, "gen", 2), "gen_tep8_mbs2-3-4.env"),
    ((8, 1, "gen", 3), "gen_tep8_mbs2-3-4.env"),
    ((8, 1, "gen", 4), "gen_tep8_mbs2-3-4.env"),
    ((8, 1, "gen", 8), "gen_tep8_mbs8.env"),
    ((8, 1, "gen", 16), "gen_tep8_mbs16.env"),
    ((8, 1, "gen", 32), "gen_tep8_mbs32.env"),
]


def _env_file(path):
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        out[key.strip()] = value.strip().strip("\"'")
    return out


@pytest.mark.parametrize("key, name", _V53_FILES)
def test_sm107_v53_points_carry_their_v53_on_agentx_knobs(key, name):
    """Every kernel switch of the point's v53_on_agentx file is in its profile, with the same value."""
    path = _V53_ON_AGENTX / name
    if not path.is_file():
        pytest.skip(f"{path} is not in this checkout")
    switches = {k: v for k, v in _env_file(path).items() if k.startswith("MUSESPARK_OPEN")}
    assert switches
    point = dd.SM107_POINTS[key]
    assert {k: point.get(k) for k in switches} == switches


def test_sm107_apply_sets_the_point_and_its_role():
    env = {"MUSESPARK_OPEN_ALLREDUCE": "NCCL"}
    mapping = types.SimpleNamespace(tp_size=8, pp_size=1)
    applied = dd.apply((10, 7), mapping, _facts(16, 128, True), env)
    point = dd.SM107_POINTS[(8, 1, "gen", 16)]
    # The environment wins; everything else of the point is set, plus the inferred role.
    assert env["MUSESPARK_OPEN_ALLREDUCE"] == "NCCL"
    assert "MUSESPARK_OPEN_ALLREDUCE" not in applied
    assert env[dd.ROLE_ENV] == "gen"
    assert {k: env[k] for k in point if k != "MUSESPARK_OPEN_ALLREDUCE"} == {
        k: v for k, v in point.items() if k != "MUSESPARK_OPEN_ALLREDUCE"
    }


def test_sm107_apply_reads_the_pipeline_stages():
    env = {}
    mapping = types.SimpleNamespace(tp_size=1, pp_size=4)
    dd.apply((10, 7), mapping, _facts(64, 4096, True), env)
    assert env[dd.ROLE_ENV] == "ctx"
    assert all(env[k] == v for k, v in dd.SM107_POINTS[(1, 4, "ctx", 64)].items())


def test_sm107_apply_can_be_turned_off():
    env = {dd.ENABLE_ENV: "0"}
    mapping = types.SimpleNamespace(tp_size=8, pp_size=1)
    assert dd.apply((10, 7), mapping, _facts(1, 8192, False), env) == {}
    assert set(env) == {dd.ENABLE_ENV}
