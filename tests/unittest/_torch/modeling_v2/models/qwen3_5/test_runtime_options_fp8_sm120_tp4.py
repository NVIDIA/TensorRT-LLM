# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the post-load option builder of qwen3_5_27b_fp8__sm_120__tp4."""

import json
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.options import (
    Sm120Tp4Options,
    parse_options,
    resolve_options,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.runtime_options import (  # noqa: E501
    build_runtime,
    describe_active,
)

pytestmark = pytest.mark.cpu_only

_RT = "tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.runtime_options"


# Every optimization switched off explicitly (what the options did before they became default).
ALL_OFF = dict(
    replay_value_tile=None,
    ba_kernel=False,
    keep_fp8_qkvz=False,
    host_allreduce=False,
    reduced_draft_head=False,
)


class _Warnings:
    """Stands in for the logger of runtime_options and keeps the warning lines."""

    def __init__(self):
        self.lines = []

    def warning(self, message):
        self.lines.append(message)

    def info(self, message):
        pass


@pytest.fixture
def warnings_seen(monkeypatch):
    seen = _Warnings()
    monkeypatch.setattr(f"{_RT}.logger", seen)
    return seen


def _build(options, **over):
    args = dict(
        mapping=SimpleNamespace(tp_rank=0, tp_size=4, pp_size=1, cp_size=1, world_size=4),
        hidden_size=5120,
        vocab_size=248320,
        device=torch.device("cpu"),
        lm_head_weight=None,
        speculative=False,
        broadcast=lambda o: o,
        barrier=lambda: None,
        all_gather=None,
    )
    args.update(over)
    return build_runtime(options, **args)


def test_all_off_builds_nothing():
    rt = _build(parse_options(ALL_OFF))
    assert rt.ba_workspace is None and rt.host_allreduce is None and rt.draft_head is None


def test_draft_vocab_needs_speculation(tmp_path):
    f = tmp_path / "v.json"
    f.write_text(json.dumps([1, 2, 3]))
    with pytest.raises(ValueError, match="speculative"):
        _build(
            Sm120Tp4Options(host_allreduce=False, reduced_draft_head=True, draft_vocab_file=str(f))
        )


def test_host_allreduce_refused_for_unsupported_topology():
    with pytest.raises(RuntimeError, match="unavailable"):
        _build(
            parse_options({"host_allreduce": True}),
            mapping=SimpleNamespace(tp_rank=0, tp_size=2, pp_size=1, cp_size=1, world_size=2),
        )


def test_host_allreduce_refused_on_unsupported_hardware(monkeypatch):
    """A valid TP4 mapping on a device the kernel is not built for must raise, not fall back."""
    from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.comm import (
        host_mailbox_allreduce as mb,
    )

    mapping = SimpleNamespace(tp_rank=0, tp_size=4, pp_size=1, cp_size=1, world_size=4)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))
    reason = mb.is_supported(mapping, False)
    assert reason is not None and "SM120" in reason
    with pytest.raises(RuntimeError, match="unavailable"):
        _build(parse_options({"host_allreduce": True}), mapping=mapping)


def test_failed_draft_head_load_closes_the_mailbox(tmp_path, monkeypatch):
    closed = []

    class _Mailbox:
        def close(self):
            closed.append(True)

    monkeypatch.setattr(f"{_RT}.HostMailbox.create", lambda *a, **k: _Mailbox())

    def _boom(*a, **k):
        raise ValueError("head build failed")

    monkeypatch.setattr(f"{_RT}.ReducedVocabDraftHead", _boom)
    f = tmp_path / "v.json"
    f.write_text(json.dumps([1, 2, 3, 4]))
    with pytest.raises(ValueError, match="head build failed"):
        _build(
            Sm120Tp4Options(host_allreduce=True, reduced_draft_head=True, draft_vocab_file=str(f)),
            vocab_size=64,
            lm_head_weight=torch.zeros(16, 16, dtype=torch.bfloat16),
            speculative=True,
        )
    assert closed == [True]


def test_bad_draft_vocab_is_refused_before_the_mailbox_registers_memory(tmp_path, monkeypatch):
    created = []
    monkeypatch.setattr(f"{_RT}.HostMailbox.create", lambda *a, **k: created.append(1))
    f = tmp_path / "v.json"
    f.write_text("[3, 3]")
    with pytest.raises(ValueError, match="unique"):
        _build(
            Sm120Tp4Options(host_allreduce=True, reduced_draft_head=True, draft_vocab_file=str(f)),
            vocab_size=64,
            lm_head_weight=torch.zeros(16, 16, dtype=torch.bfloat16),
            speculative=True,
        )
    assert created == []


def test_every_rank_takes_the_draft_vocabulary_rank_zero_read(tmp_path):
    """Rank 1 does not open the file: it uses what rank 0 broadcast, so two ranks cannot hold two versions."""
    f = tmp_path / "v.json"
    f.write_text(json.dumps([9, 8, 7, 6]))  # what a replaced file would hold on this rank
    sent = []

    def broadcast(obj):
        sent.append(obj)
        return ([3, 5, 7, 11], None)  # rank 0's read

    rt = _build(
        Sm120Tp4Options(host_allreduce=False, reduced_draft_head=True, draft_vocab_file=str(f)),
        mapping=SimpleNamespace(tp_rank=1, tp_size=4, pp_size=1, cp_size=1, world_size=4),
        vocab_size=64,
        lm_head_weight=torch.randn(16, 16, dtype=torch.bfloat16),
        speculative=True,
        broadcast=broadcast,
        all_gather=lambda t: t.repeat(4, *[1] * (t.dim() - 1)),
    )
    assert sent == [(None, None)]  # a non-zero rank reads nothing
    assert rt.draft_head.m == 1  # ids[k] with k % 4 == 1 of rank 0's four ids
    assert rt.draft_head.global_ids.tolist() == [
        5
    ]  # rank 0's ids[1]; the local file would give [8]


def _two_ranks_with_one_shared_result(options):
    """Build on rank 0, then replay rank 0's exact broadcast payload on rank 1; return both payload lists."""
    published = []
    payloads = {0: [], 1: []}
    outcomes = {}
    for rank in (0, 1):

        def broadcast(obj, rank=rank):
            payloads[rank].append(obj)
            if rank == 0:
                published.append(obj)
                return obj
            return published[0]

        try:
            _build(
                options,
                mapping=SimpleNamespace(
                    tp_rank=rank, tp_size=4, pp_size=1, cp_size=1, world_size=4
                ),
                vocab_size=64,
                lm_head_weight=torch.zeros(16, 16, dtype=torch.bfloat16),
                speculative=True,
                broadcast=broadcast,
            )
            outcomes[rank] = None
        except ValueError as exc:
            outcomes[rank] = str(exc)
    return payloads, outcomes


def test_a_bad_draft_vocabulary_raises_on_every_rank(tmp_path):
    f = tmp_path / "v.json"
    f.write_text("[3, 3]")
    payloads, outcomes = _two_ranks_with_one_shared_result(
        Sm120Tp4Options(host_allreduce=False, reduced_draft_head=True, draft_vocab_file=str(f))
    )
    # Both ranks call broadcast once. Rank 0 publishes its own validation error; rank 1 sends nothing.
    assert len(payloads[0]) == len(payloads[1]) == 1
    assert payloads[0][0][0] is None and "unique" in payloads[0][0][1]
    assert payloads[1][0] == (None, None)
    assert "unique" in outcomes[0] and outcomes[0] == outcomes[1]


def test_a_draft_vocabulary_that_cannot_be_read_raises_on_every_rank(tmp_path, monkeypatch):
    """The file can change after routing read it: rank 0 must publish the error, not leave its peers waiting."""
    f = tmp_path / "v.json"
    f.write_text(json.dumps([3, 5, 7, 11]))
    options = Sm120Tp4Options(
        host_allreduce=False, reduced_draft_head=True, draft_vocab_file=str(f)
    )

    def _denied(path, vocab_size):
        raise PermissionError(13, "Permission denied", path)  # the file changed after the check

    monkeypatch.setattr(f"{_RT}.load_draft_vocab", _denied)
    payloads, outcomes = _two_ranks_with_one_shared_result(options)
    assert len(payloads[0]) == len(payloads[1]) == 1
    assert payloads[0][0][0] is None and payloads[0][0][1]
    assert payloads[1][0] == (None, None)
    assert "Permission denied" in outcomes[0] and outcomes[0] == outcomes[1]


def test_all_five_options_are_reflected_in_the_runtime(tmp_path, monkeypatch):
    """Every option set through `sm120_tp4_options` shows up in the built objects and the log line."""
    created = []

    class _Mailbox:
        def close(self):
            pass

    monkeypatch.setattr(
        f"{_RT}.HostMailbox.create", lambda *a, **k: created.append((a, k)) or _Mailbox()
    )
    f = tmp_path / "v.json"
    f.write_text(json.dumps([3, 5, 7, 11]))
    options = parse_options(
        {
            "replay_value_tile": 32,
            "ba_kernel": True,
            "keep_fp8_qkvz": True,
            "host_allreduce": True,
            "reduced_draft_head": True,
            "draft_vocab_file": str(f),
        }
    )
    assert options.any_enabled and not options.fuse_projections
    rt = _build(
        options,
        mapping=SimpleNamespace(tp_rank=0, tp_size=1, pp_size=1, cp_size=1, world_size=1),
        vocab_size=64,
        lm_head_weight=torch.randn(64, 16, dtype=torch.bfloat16),
        speculative=True,
    )
    assert rt.ba_workspace is not None
    assert rt.host_allreduce is not None and len(created) == 1
    assert rt.draft_head is not None and rt.draft_head.m == 4
    line = describe_active(options, rt, speculative=True)
    for needle in (
        "optimized path",
        "host_allreduce=on",
        "ba_kernel=on",
        "replay_value_tile=32",
        "reduced_head=on(ids/rank=4",
        "keep_fp8_qkvz=on",
        "fused_in_proj=False",
        "speculative=True",
    ):
        assert needle in line, (needle, line)


def test_all_off_selects_the_unoptimized_path():
    options = parse_options(ALL_OFF)
    assert not options.any_enabled and options.fuse_projections
    rt = _build(options)
    line = describe_active(options, rt, speculative=True)
    for needle in (
        "default path",
        "host_allreduce=off",
        "ba_kernel=off",
        "replay_value_tile=default",
        "reduced_head=off",
        "keep_fp8_qkvz=off",
        "fused_in_proj=True",
    ):
        assert needle in line, (needle, line)


@pytest.mark.parametrize("name", ["ba_kernel", "keep_fp8_qkvz"])
def test_each_projection_option_unfuses_the_in_projection(name):
    assert not parse_options({**ALL_OFF, name: True}).fuse_projections


# --- defaults: everything on except ba_kernel and reduced_draft_head ------------------------------


def test_defaults_are_on_except_the_ba_kernel_and_the_reduced_head():
    d = Sm120Tp4Options()
    assert d.replay_value_tile == 32
    assert d.keep_fp8_qkvz and d.host_allreduce
    assert not d.ba_kernel and not d.reduced_draft_head
    assert d.draft_vocab_file is None and d.draft_vocab_size == 32768
    assert d.explicit == frozenset()
    assert not d.fuse_projections  # keep_fp8_qkvz selects the unfused projections


def test_parse_options_records_what_the_user_set():
    options = parse_options({"host_allreduce": False, "ba_kernel": True})
    assert options.explicit == {"host_allreduce", "ba_kernel"}
    assert not options.host_allreduce and options.ba_kernel
    assert options.keep_fp8_qkvz and not options.reduced_draft_head  # the rest stay default
    assert options.explicit_on("ba_kernel") and not options.explicit_on("host_allreduce")


@pytest.mark.parametrize(
    "name,off",
    [
        ("replay_value_tile", None),
        ("keep_fp8_qkvz", False),
        ("host_allreduce", False),
    ],
)
def test_each_default_option_switches_off_alone(name, off):
    options = parse_options({name: off})
    assert getattr(options, name) == off
    others = [n for n in ("replay_value_tile", "keep_fp8_qkvz", "host_allreduce") if n != name]
    assert all(getattr(options, n) for n in others)


def test_the_ba_kernel_turns_on_when_asked():
    assert parse_options({"ba_kernel": True}).ba_kernel
    assert not parse_options({"ba_kernel": True}).fuse_projections


def test_a_vocabulary_file_with_the_head_off_is_refused(tmp_path):
    f = tmp_path / "v.json"
    f.write_text("[1, 2, 3, 4]")
    with pytest.raises(ValueError, match="reduced_draft_head is false"):
        parse_options({"draft_vocab_file": str(f), "reduced_draft_head": False})


def test_explicit_is_not_an_option_key():
    with pytest.raises(ValueError, match="unknown"):
        parse_options({"explicit": ["host_allreduce"]})


def test_the_enabled_reduced_head_without_a_file_is_the_lowest_ids():
    rt = _build(
        Sm120Tp4Options(reduced_draft_head=True, draft_vocab_size=8),
        mapping=SimpleNamespace(tp_rank=0, tp_size=1, pp_size=1, cp_size=1, world_size=1),
        vocab_size=64,
        lm_head_weight=torch.randn(64, 16, dtype=torch.bfloat16),
        speculative=True,
    )
    assert rt.draft_head is not None and rt.draft_head.m == 8
    assert rt.draft_head.global_ids.tolist() == list(range(8))


def test_the_lowest_ids_are_capped_by_the_model_vocabulary():
    rt = _build(
        Sm120Tp4Options(reduced_draft_head=True),
        mapping=SimpleNamespace(tp_rank=0, tp_size=1, pp_size=1, cp_size=1, world_size=1),
        vocab_size=64,
        lm_head_weight=torch.randn(64, 16, dtype=torch.bfloat16),
        speculative=True,
    )
    assert rt.draft_head.m == 64


# --- fallbacks of default options: one warning, no crash -------------------------------------------


def test_no_speculation_leaves_the_default_head_silently_off(warnings_seen):
    rt = _build(Sm120Tp4Options(host_allreduce=False))
    assert rt.draft_head is None and warnings_seen.lines == []


def test_explicit_head_without_speculation_raises():
    with pytest.raises(ValueError, match="speculative"):
        _build(parse_options({"reduced_draft_head": True}))


def test_a_default_host_allreduce_falls_back_on_a_non_tp4_mapping(monkeypatch, warnings_seen):
    # Report an SM120 device so the mapping check is the one that refuses, also on a node with no GPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 0))
    rt = _build(
        Sm120Tp4Options(),
        mapping=SimpleNamespace(tp_rank=0, tp_size=2, pp_size=1, cp_size=1, world_size=2),
    )
    assert rt.host_allreduce is None
    assert len(warnings_seen.lines) == 1
    assert "host_allreduce is off" in warnings_seen.lines[0] and "TP4" in warnings_seen.lines[0]


def test_a_default_host_allreduce_falls_back_when_the_group_fails_to_start(
    monkeypatch, warnings_seen
):
    def _fail(*a, **k):  # what `create` raises on every rank when the build or /dev/shm fails
        raise RuntimeError("host all-reduce shared file was not created: no shared memory")

    monkeypatch.setattr(f"{_RT}.HostMailbox.create", _fail)
    rt = _build(Sm120Tp4Options())
    assert rt.host_allreduce is None
    assert len(warnings_seen.lines) == 1
    assert "no shared memory" in warnings_seen.lines[0]


def test_a_failed_jit_build_falls_back_for_the_default_and_raises_for_an_explicit_request(
    monkeypatch, warnings_seen
):
    def _fail(*a, **k):
        raise OSError("nvcc not found")

    monkeypatch.setattr(f"{_RT}.HostMailbox.create", _fail)
    assert _build(Sm120Tp4Options()).host_allreduce is None
    assert len(warnings_seen.lines) == 1
    with pytest.raises(OSError, match="nvcc"):
        _build(parse_options({"host_allreduce": True}))
    assert len(warnings_seen.lines) == 1  # the explicit request logged nothing more


def test_only_rank_zero_logs_the_fallback(warnings_seen):
    rt = _build(
        Sm120Tp4Options(),
        mapping=SimpleNamespace(tp_rank=2, tp_size=2, pp_size=1, cp_size=1, world_size=2),
    )
    assert rt.host_allreduce is None and warnings_seen.lines == []


def test_the_default_leaves_the_head_off_and_the_full_vocabulary_in_use(warnings_seen):
    """Speculation on (MTP and DFlash build the same runtime), no options: no reduced head, no warning."""
    mapping = SimpleNamespace(tp_rank=0, tp_size=1, pp_size=1, cp_size=1, world_size=1)
    options = Sm120Tp4Options(host_allreduce=False)
    rt = _build(
        options,
        mapping=mapping,
        vocab_size=64,
        lm_head_weight=torch.randn(64, 16, dtype=torch.bfloat16),
        speculative=True,
    )
    assert rt.draft_head is None and warnings_seen.lines == []
    assert "reduced_head=off" in describe_active(options, rt, speculative=True)


def test_an_explicit_head_with_a_bad_head_weight_raises():
    with pytest.raises(ValueError, match="reduced draft head needs a bf16"):
        _build(
            parse_options({"reduced_draft_head": True, "host_allreduce": False}),
            vocab_size=64,
            lm_head_weight=torch.zeros(16, 16, dtype=torch.float32),
            speculative=True,
        )


def test_an_explicit_head_without_the_head_weight_raises():
    with pytest.raises(ValueError, match="lm_head weight shard"):
        _build(
            parse_options({"reduced_draft_head": True, "host_allreduce": False}),
            speculative=True,
        )


def test_an_explicit_head_smaller_than_the_group_raises():
    with pytest.raises(ValueError, match="cannot cover"):
        _build(
            parse_options({"reduced_draft_head": True, "host_allreduce": False}),
            vocab_size=2,
            lm_head_weight=torch.zeros(1, 16, dtype=torch.bfloat16),
            speculative=True,
        )


def test_a_vocabulary_size_with_the_head_off_is_refused():
    with pytest.raises(ValueError, match="draft_vocab_size is set but reduced_draft_head is false"):
        parse_options({"draft_vocab_size": 1024})


def test_a_vocabulary_file_without_enabling_the_head_is_refused(tmp_path):
    f = tmp_path / "v.json"
    f.write_text("[1, 2, 3, 4]")
    with pytest.raises(ValueError, match="reduced_draft_head is false"):
        parse_options({"draft_vocab_file": str(f)})


class _Dims(SimpleNamespace):
    pass


def test_resolve_keeps_the_defaults_on_a_supported_setup():
    options, messages = resolve_options(None, dims=_Dims(lk=512, lv=1536), sm_count=188)
    assert options == Sm120Tp4Options() and messages == []


def test_resolve_turns_off_the_default_host_allreduce_below_the_sm_gate():
    options, messages = resolve_options(None, dims=_Dims(lk=512, lv=1536), sm_count=24)
    assert not options.host_allreduce and options.keep_fp8_qkvz
    assert len(messages) == 1 and "24 SMs" in messages[0]


def test_resolve_turns_off_the_default_fp8_qkvz_when_the_layout_does_not_allow_it():
    options, messages = resolve_options(None, dims=_Dims(lk=500, lv=1536), sm_count=188)
    assert not options.keep_fp8_qkvz and options.fuse_projections
    assert len(messages) == 1 and "keep_fp8_qkvz is off" in messages[0]


def test_resolve_never_changes_an_explicit_option():
    raw = parse_options({"keep_fp8_qkvz": True, "host_allreduce": True})
    options, messages = resolve_options(raw, dims=_Dims(lk=500, lv=1536), sm_count=24)
    assert options.keep_fp8_qkvz and options.host_allreduce and messages == []


def test_resolve_skips_the_sm_gate_when_the_sm_count_is_unknown():
    options, messages = resolve_options(None, dims=_Dims(lk=512, lv=1536), sm_count=None)
    assert options.host_allreduce and messages == []


def _shell_failure_case(fail_in):
    from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.modeling import (
        Qwen3527BTp4ModelingV2,
        _Qwen3527BShell,
    )

    closed = []
    core = SimpleNamespace(runtime=SimpleNamespace(close=lambda: closed.append(1)))
    core.release_runtime = lambda: Qwen3527BTp4ModelingV2.release_runtime(core)

    def finalize():
        if fail_in == "finalize":
            raise RuntimeError("finalize failed")

    def attach():
        if fail_in == "attach":
            raise RuntimeError("attach failed")

    shell = SimpleNamespace(model=core, _finalize_core=finalize)
    return _Qwen3527BShell._finalize_and_attach, shell, attach, core, closed


def test_a_failure_after_finalize_load_releases_the_runtime():
    run, shell, attach, core, closed = _shell_failure_case("attach")
    with pytest.raises(RuntimeError, match="attach failed"):
        run(shell, attach)
    assert closed == [1] and core.runtime is None


def test_a_successful_load_keeps_the_runtime_until_it_is_released():
    from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.modeling import (
        Qwen3527BTp4ModelingV2,
    )

    run, shell, attach, core, closed = _shell_failure_case(None)
    run(shell, attach)
    assert closed == [] and core.runtime is not None
    Qwen3527BTp4ModelingV2.release_runtime(core)
    Qwen3527BTp4ModelingV2.release_runtime(core)  # idempotent
    assert closed == [1] and core.runtime is None
