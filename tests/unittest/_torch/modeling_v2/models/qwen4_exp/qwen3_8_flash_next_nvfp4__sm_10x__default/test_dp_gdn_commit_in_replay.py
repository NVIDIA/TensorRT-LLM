# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An attention-DP rank's commit in the replay (`DP_GDN_COMMIT_IN_REPLAY_ENV`, CPU).

The switch's parsing, the per-step decision (inside its request range, on a lean step only),
the wrapped all-layer commit (the flag consumed once, the stock method otherwise, a mismatch
raised), and that a committing step's verify hands the replay its work items with
`in_kernel_commit=True`, no `use_all_layer_commit` and the switch's launch mapping. That the
kernel's own commit equals the all-layer commit at rounding level is the GPU test of the op
(`ssm/test_modeling_v2_gdn_cached_replay_cute__verify.py`, the `in_kernel_commit` cells).
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as M,
)

_MAP = dict(tpc=8, warps=4, pf=0, minb=4, early_acc=True)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "env, spec, expected",
    [
        (None, None, (16, 96, _MAP)),
        ("0", None, None),
        ("1", None, (16, 96, _MAP)),
        ("20:32", None, (20, 32, _MAP)),
        ("24", None, (24, 24, _MAP)),
        ("1", "8,4,5,1,0", (16, 96, dict(tpc=8, warps=4, pf=1, minb=5, early_acc=False))),
    ],
)
def test_parse(monkeypatch, env, spec, expected):
    monkeypatch.setattr(M, "_GDN_IKC_DEFAULT", (16, 96))
    for name, value in (
        (M.DP_GDN_COMMIT_IN_REPLAY_ENV, env),
        (M.DP_GDN_COMMIT_IN_REPLAY_MAP_ENV, spec),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert M._gdn_ikc_parse() == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("env", ["8:16", "16:300", "x"])
def test_parse_refuses(monkeypatch, env):
    monkeypatch.setenv(M.DP_GDN_COMMIT_IN_REPLAY_ENV, env)
    with pytest.raises(ValueError):
        M._gdn_ikc_parse()


def _core(ikc=(16, 24, _MAP), max_batch=32, t=4):
    return SimpleNamespace(
        dp_rank=0,
        _gdn_step=M._GdnStep(),
        _gdn_xsave_all=torch.zeros(2, max_batch, t, 8),
        _gdn_ikc=ikc,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "ikc, gens, expected",
    [
        ((16, 24, _MAP), 16, True),
        ((16, 24, _MAP), 24, True),
        ((16, 24, _MAP), 15, False),
        ((16, 24, _MAP), 25, False),
        (None, 20, False),
    ],
)
def test_step_decision(monkeypatch, ikc, gens, expected):
    monkeypatch.delenv(M.DP_LOWROWS_ENV, raising=False)
    monkeypatch.setattr(M, "_gdn_lean_seen", lambda *a: None)
    core = _core(ikc)
    M._gdn_lean_step(core, gens, 4 * gens, 4)
    assert core._gdn_step.lean
    assert core._gdn_step.ikc is expected
    M._gdn_step_clear(core)
    assert not core._gdn_step.ikc


@pytest.mark.cpu_only
def test_no_lean_step_no_commit_in_replay(monkeypatch):
    monkeypatch.setattr(M, "_gdn_lean_seen", lambda *a: None)
    core = _core()
    M._gdn_lean_step(core, 20, 80, 2)  # rows a request other than xsave's: not lean
    assert not core._gdn_step.lean and not core._gdn_step.ikc


class _State:
    def __init__(self):
        self.calls = []

    def commit_all_layers(self, attention_metadata, num_decodes):
        self.calls.append(num_decodes)


def _bind(monkeypatch, core, state):
    """`_gdn_ikc_bind` with the kernel compile stubbed out (CPU)."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default.ops.ssm import (  # noqa: E501
        gdn_cached_replay_cute__verify as cr,
    )

    compiled = []
    monkeypatch.setattr(cr, "_compile", lambda key, kern: compiled.append(dict(key)))
    monkeypatch.setattr(cr, "_Replay", lambda **kw: None)
    monkeypatch.setattr(M, "_has_replay_slots", lambda cm: False)
    core._gdn_wi_width = 5
    core._binds = 1
    core.num_k_heads, core.num_v_heads = 16, 48
    core._gdn_lean_state_ref = state
    M._gdn_ikc_bind(core, "cm", state)
    return compiled


@pytest.mark.cpu_only
def test_bind_compiles_the_committing_replay_and_wraps_once(monkeypatch):
    monkeypatch.setenv(M.DP_GDN_COMMIT_IN_REPLAY_ENV, "1")
    monkeypatch.delenv(M.DP_GDN_COMMIT_IN_REPLAY_MAP_ENV, raising=False)
    core, state = _core(ikc=None), _State()
    compiled = _bind(monkeypatch, core, state)
    # xsave holds 32 requests: the range is cut there.
    assert core._gdn_ikc == (16, 32, _MAP)
    assert len(compiled) == 2 and all(k["commit"] and k["use_wi"] for k in compiled)
    assert {bool(k.get("norm")) for k in compiled} == {False, True}
    assert getattr(state, M._GDN_IKC_WRAPPED) is core
    # Not committing in the replay: the stock commit.
    state.commit_all_layers(None, 20)
    assert state.calls == [20]
    # A committing step: no launch, the flag consumed once.
    core._gdn_step.ikc, core._gdn_step.gens = True, 20
    state.commit_all_layers(None, 20)
    assert state.calls == [20] and not core._gdn_step.ikc
    state.commit_all_layers(None, 20)
    assert state.calls == [20, 20]
    # A mismatch between the step and the state update is refused.
    core._gdn_step.ikc, core._gdn_step.gens = True, 20
    with pytest.raises(RuntimeError, match="committed 20 requests"):
        state.commit_all_layers(None, 21)


@pytest.mark.cpu_only
def test_bind_off_touches_nothing(monkeypatch):
    monkeypatch.setenv(M.DP_GDN_COMMIT_IN_REPLAY_ENV, "0")
    core, state = _core(ikc=None), _State()
    compiled = _bind(monkeypatch, core, state)
    assert core._gdn_ikc is None and not compiled
    assert getattr(state, M._GDN_IKC_WRAPPED, None) is None


@pytest.mark.cpu_only
def test_a_state_this_core_no_longer_binds_takes_the_stock_commit(monkeypatch):
    monkeypatch.setenv(M.DP_GDN_COMMIT_IN_REPLAY_ENV, "1")
    core, old = _core(ikc=None), _State()
    _bind(monkeypatch, core, old)
    core._gdn_lean_state_ref = _State()
    core._gdn_step.ikc, core._gdn_step.gens = True, 20
    old.commit_all_layers(None, 20)
    assert old.calls == [20] and not core._gdn_step.ikc


def _verify_core(ikc):
    n, p = 20, 4
    pools = SimpleNamespace(ssm={0: torch.zeros(1, dtype=torch.bfloat16)}, conv={0: "pool0"})
    replay = SimpleNamespace(
        ring=None, old={0: (None, None, None, None)}, cache_buf_idx=None, prev_num_accepted=None,
        history=16,
    )  # fmt: skip
    step = M._GdnStep()
    step.lean, step.gens, step.ikc = True, n, ikc
    core = SimpleNamespace(
        _bound=SimpleNamespace(pools=pools, replay=replay, int_conv={0: "snaps0"}),
        gdn_replay_map=True,
        conv_dim=48,
        key_dim=16,
        value_dim=16,
        num_k_heads=1,
        head_k_dim=16,
        num_v_heads=1,
        head_v_dim=16,
        _gdn_step=step,
        _gdn_xsave={0: "xsave0"},
        _gdn_ikc=(16, 48, _MAP),
    )
    return core, torch.zeros(n * p, 48), torch.zeros(n * p, 1), n, p


@pytest.mark.cpu_only
@pytest.mark.parametrize("ikc", [True, False])
def test_verify_hands_the_replay_the_commit(monkeypatch, ikc):
    seen = []
    monkeypatch.setattr(M, "_GDN_REPLAY_PDL", True)
    monkeypatch.setattr(M, "gdn_conv_lean", lambda mq, *a, **kw: torch.zeros(mq.shape[0], 48))
    monkeypatch.setattr(
        M,
        "gdn_cached_replay_cute",
        lambda **kw: seen.append(kw) or torch.zeros(kw["q"].shape[0] * kw["q"].shape[1] * 16),
    )
    core, mq, a, n, p = _verify_core(ikc)
    verify = ("rows", "work_items", "n_writes", True, None)
    L = SimpleNamespace(conv_w="taps", a_log=None, dt_bias=None)
    M._gdn_verify(core, mq, a, a, 0, L, "slots", n, p, verify)
    kw = seen[0]
    assert kw["replay_work_items"] == "work_items" and kw["n_writes"] == "n_writes"
    if ikc:
        assert kw["in_kernel_commit"] is True and kw["use_all_layer_commit"] is False
        assert kw["config"] == _MAP
    else:
        assert "in_kernel_commit" not in kw and kw["use_all_layer_commit"] is True
        assert kw["config"] == M._gdn_replay_map(n)


@pytest.mark.cpu_only
def test_ikc_bind_silent_when_unset_and_norm_follows_commit_mapping(monkeypatch):
    """Unset default-on `DP_GDN_COMMIT_IN_REPLAY_ENV` emits no warning when max_batch < lo, and
    `_gdn_lean_step` skips `step.rnorm` when the committing mapping does not support norm mode."""
    warned = []
    monkeypatch.delenv(M.DP_GDN_COMMIT_IN_REPLAY_ENV, raising=False)
    monkeypatch.delenv(M.DP_GDN_COMMIT_IN_REPLAY_MAP_ENV, raising=False)
    monkeypatch.setattr(M.logger, "warning", warned.append)
    small_core = _core(ikc=None)
    small_core._gdn_xsave_all = torch.empty(1, 8, 4, 1)  # max_batch=8 < lo=16
    _bind(monkeypatch, small_core, _State())
    assert small_core._gdn_ikc is None and warned == []

    # When commit-in-replay mapping does not support norm (`tpc=4`), step.rnorm stays False.
    monkeypatch.delenv(M.DP_LOWROWS_ENV, raising=False)
    monkeypatch.setattr(M, "_gdn_lean_seen", lambda *a: None)
    core = _core(ikc=(16, 32, dict(tpc=4, warps=4, pf=0, minb=4, early_acc=True)))
    core._gdn_rnorm = frozenset({16})
    core._gdn_ikc_norm_ok = False
    M._gdn_lean_step(core, 16, 64, 4)
    assert core._gdn_step.ikc is True
    assert core._gdn_step.rnorm is False
