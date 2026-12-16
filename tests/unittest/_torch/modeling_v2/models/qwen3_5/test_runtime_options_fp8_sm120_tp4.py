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
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.runtime_options import (  # noqa: E501
    build_runtime,
    describe_active,
)

pytestmark = pytest.mark.cpu_only

_RT = "tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.runtime_options"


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
    rt = _build(Sm120Tp4Options())
    assert rt.ba_workspace is None and rt.host_allreduce is None and rt.draft_head is None


def test_draft_vocab_needs_speculation(tmp_path):
    f = tmp_path / "v.json"
    f.write_text(json.dumps([1, 2, 3]))
    with pytest.raises(ValueError, match="speculative"):
        _build(Sm120Tp4Options(draft_vocab_file=str(f)))


def test_host_allreduce_refused_for_unsupported_topology():
    with pytest.raises(RuntimeError, match="unavailable"):
        _build(
            Sm120Tp4Options(host_allreduce=True),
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
        _build(Sm120Tp4Options(host_allreduce=True), mapping=mapping)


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
            Sm120Tp4Options(host_allreduce=True, draft_vocab_file=str(f)),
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
            Sm120Tp4Options(host_allreduce=True, draft_vocab_file=str(f)),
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
        Sm120Tp4Options(draft_vocab_file=str(f)),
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
    payloads, outcomes = _two_ranks_with_one_shared_result(Sm120Tp4Options(draft_vocab_file=str(f)))
    # Both ranks call broadcast once. Rank 0 publishes its own validation error; rank 1 sends nothing.
    assert len(payloads[0]) == len(payloads[1]) == 1
    assert payloads[0][0][0] is None and "unique" in payloads[0][0][1]
    assert payloads[1][0] == (None, None)
    assert "unique" in outcomes[0] and outcomes[0] == outcomes[1]


def test_a_draft_vocabulary_that_cannot_be_read_raises_on_every_rank(tmp_path, monkeypatch):
    """The file can change after routing read it: rank 0 must publish the error, not leave its peers waiting."""
    f = tmp_path / "v.json"
    f.write_text(json.dumps([3, 5, 7, 11]))
    options = Sm120Tp4Options(draft_vocab_file=str(f))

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


def test_no_options_selects_the_default_path():
    options = parse_options({})
    assert not options.any_enabled and options.fuse_projections
    rt = _build(options)
    line = describe_active(options, rt, speculative=False)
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
    assert not parse_options({name: True}).fuse_projections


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
