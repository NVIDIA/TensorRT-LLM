# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The named packaged expert cubin sets (``musespark_open/expert_cubins.py``): files present and matching their MD5
lists, packaged by setup.py, and the knob's precedence (explicit ``TLLM_BMM_CUBIN_OVERRIDE_DIR`` > knob > unset)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO = next(
    p for p in Path(__file__).resolve().parents if (p / "tensorrt_llm" / "_torch").is_dir()
)
_PKG = _REPO / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"


def _load():
    # Load the module by path: it imports nothing from tensorrt_llm at import time (no CUDA needed).
    spec = importlib.util.spec_from_file_location("_ms_expert_cubins", _PKG / "expert_cubins.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EC = _load()


@pytest.mark.parametrize("name", sorted(EC.SETS))
def test_set_matches_md5(name):
    d = Path(EC.SETS[name])
    lines = [ln.split() for ln in (d / "MD5").read_text().splitlines() if ln.strip()]
    assert len(lines) == 4
    for want, fname in lines:
        assert fname.endswith(".cubin")
        assert hashlib.md5((d / fname).read_bytes()).hexdigest() == want, fname
    assert (d / "PROVENANCE").is_file()
    assert sorted(p.name for p in d.iterdir()) == sorted(
        [f for _, f in lines] + ["MD5", "PROVENANCE"]
    )


def test_sets_are_packaged():
    setup = (_REPO / "setup.py").read_text()
    for name in EC.SETS:
        assert f"replicated_experts/cubins/expert_cubins_{name}/*" in setup
    assert "musespark_open/chat_templates/*.jinja" in setup


def test_unset_changes_nothing():
    env = {}
    assert EC.apply(env) is None and env == {}
    env = {EC.ENV: " "}
    assert EC.apply(env) is None and EC.OVERRIDE_ENV not in env


def test_knob_sets_override():
    env = {EC.ENV: "v53_dlc2"}
    assert EC.apply(env) == EC.SETS["v53_dlc2"]
    assert env[EC.OVERRIDE_ENV] == EC.SETS["v53_dlc2"]


def test_explicit_override_wins():
    env = {EC.ENV: "v53_exk1c", EC.OVERRIDE_ENV: EC.SETS["v53_exk1c"]}
    assert EC.apply(env) is None
    assert env[EC.OVERRIDE_ENV] == EC.SETS["v53_exk1c"]


def test_unknown_name_raises():
    with pytest.raises(ValueError):
        EC.apply({EC.ENV: "v4_exk1c"})


def test_nodate_template_has_no_date_line():
    tpl = (_PKG / "chat_templates" / "chat_template-nodate-ab7a0b67.jinja").read_bytes()
    assert hashlib.sha256(tpl).hexdigest().startswith("ab7a0b67c0c018cb")
    assert b"strftime_now" not in tpl and b"'Current date: '" not in tpl
    assert (
        os.path.getsize(_PKG / "chat_templates" / "chat_template-nodate-ab7a0b67.jinja") < 32 * 1024
    )
