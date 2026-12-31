# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The copy plan is opt-in: without a copier the shared call sites take their step-input pack path unchanged, and a
model uses one path or the other, never both."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.pyexecutor import device_copy, step_inputs
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, DeviceCopier
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import check_one_copy_path
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.pyexecutor.step_inputs import StepInputPack
from tensorrt_llm._torch.speculative.interface import _upload_host_values

_PLAN = CopyPlan(merge={CopySite.GRAPH_INPUT_IDS, CopySite.SPEC_RNG_SEEDS})


def _scatter_op_registered() -> bool:
    return torch.cuda.is_available() and hasattr(torch.ops.trtllm, "step_inputs_scatter")


_needs_scatter = pytest.mark.skipif(
    not _scatter_op_registered(),
    reason="CUDA and torch.ops.trtllm.step_inputs_scatter (built from "
    "cpp/tensorrt_llm/thop/minimaxM3/stepInputsScatterOp.cpp) are required",
)


def _device():
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize(
    "hooks", [RuntimeHooks(pack_step_inputs=True), RuntimeHooks(skip_unchanged_h2d=True)]
)
def test_a_model_with_a_plan_cannot_also_turn_on_the_step_input_pack(hooks):
    with pytest.raises(ValueError, match="as a whole"):
        check_one_copy_path(SimpleNamespace(), _PLAN, hooks)


@pytest.mark.parametrize(
    "plan, hooks",
    [
        (CopyPlan(), RuntimeHooks(pack_step_inputs=True, skip_unchanged_h2d=True)),
        (_PLAN, RuntimeHooks()),
        (CopyPlan(), RuntimeHooks()),
    ],
)
def test_either_path_alone_is_accepted(plan, hooks):
    check_one_copy_path(SimpleNamespace(), plan, hooks)


@pytest.mark.parametrize("pack", [False, True])
def test_a_routed_upload_without_a_copier_keeps_its_pack_choice(monkeypatch, pack):
    calls = []
    monkeypatch.setattr(step_inputs, "copy_", lambda dst, src: calls.append("pack"))
    monkeypatch.setattr(device_copy, "copy", lambda *args, **kwargs: calls.append("plan"))
    dst = torch.zeros(4, dtype=torch.int64)
    _upload_host_values(dst, np.arange(3, dtype=np.int64), pack, CopySite.SPEC_RNG_SEEDS)
    if pack:
        assert calls == ["pack"]
    else:
        assert calls == [] and dst.tolist() == [0, 1, 2, 0]


@pytest.mark.parametrize("pack", [False, True])
def test_a_routed_upload_with_a_copier_goes_through_its_site(monkeypatch, pack):
    calls = []
    monkeypatch.setattr(step_inputs, "copy_", lambda dst, src: calls.append("pack"))
    monkeypatch.setattr(device_copy, "copy", lambda site, dst, src: calls.append(site))
    monkeypatch.setattr(device_copy, "current", lambda: object())
    _upload_host_values(
        torch.zeros(4, dtype=torch.int64),
        np.arange(3, dtype=np.int64),
        pack,
        CopySite.SPEC_RNG_SEEDS,
    )
    assert calls == [CopySite.SPEC_RNG_SEEDS]


@_needs_scatter
def test_a_static_input_copy_without_a_copier_is_staged_into_the_open_step_input_pack():
    dst = torch.zeros(4, dtype=torch.int32, device="cuda")
    src = torch.arange(4, dtype=torch.int32, device="cuda")
    pack = StepInputPack(_device())
    with step_inputs.active(pack):
        step_inputs.begin()
        CUDAGraphRunner._copy_static_input(CopySite.GRAPH_INPUT_IDS, dst, src)
        torch.cuda.synchronize()
        # Staged into the pack, not issued: it lands at the pack's flush.
        assert dst.tolist() == [0, 0, 0, 0]
        step_inputs.flush()
    torch.cuda.synchronize()
    assert dst.tolist() == [0, 1, 2, 3]


@_needs_scatter
def test_a_static_input_copy_with_a_copier_is_merged_through_its_site():
    dst = torch.zeros(4, dtype=torch.int32, device="cuda")
    src = torch.arange(4, dtype=torch.int32, device="cuda")
    copier = DeviceCopier(_PLAN, _device())
    with device_copy.active(copier):
        device_copy.begin()
        CUDAGraphRunner._copy_static_input(CopySite.GRAPH_INPUT_IDS, dst, src)
        assert copier.pending_sites(dst) == [CopySite.GRAPH_INPUT_IDS]
        assert not step_inputs.is_open()
        device_copy.flush()
    torch.cuda.synchronize()
    assert dst.tolist() == [0, 1, 2, 3]


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_copier", [False, True])
def test_helix_param_updates_route_through_device_copy(monkeypatch, use_copier):
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

    calls = []
    monkeypatch.setattr(step_inputs, "copy_", lambda dst, src: calls.append(("pack", dst.numel())))
    if use_copier:
        monkeypatch.setattr(
            device_copy, "copy", lambda site, dst, src: calls.append((site, dst.numel()))
        )

    meta = TrtllmAttentionMetadata.__new__(TrtllmAttentionMetadata)
    meta.helix_position_offsets_cpu = torch.zeros(4, dtype=torch.int32)
    meta.helix_position_offsets = torch.zeros(4, dtype=torch.int32)
    meta.helix_is_inactive_rank_cpu = torch.zeros(4, dtype=torch.bool)
    meta.helix_is_inactive_rank = torch.zeros(4, dtype=torch.bool)
    meta.helix_global_kv_lens_cpu = torch.zeros(4, dtype=torch.int32)
    meta.helix_global_kv_lens = torch.zeros(4, dtype=torch.int32)

    meta.update_helix_param(helix_position_offsets=[5, 7], helix_is_inactive_rank=[False, True])
    if use_copier:
        assert calls == [
            (CopySite.ATTN_HELIX_POSITION_OFFSETS, 2),
            (CopySite.ATTN_HELIX_IS_INACTIVE_RANK, 2),
            (CopySite.ATTN_HELIX_GLOBAL_KV_LENS, 2),
        ]
    else:
        assert calls == []
        assert meta.helix_position_offsets.tolist() == [5, 7, 0, 0]
        assert meta.helix_is_inactive_rank.tolist() == [False, True, False, False]
        assert meta.helix_global_kv_lens.tolist() == [6, 8, 0, 0]


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_copier", [False, True])
@pytest.mark.parametrize("adp_idle", [False, True])
def test_token_inputs_coexistence_and_attention_dp_idle_unwritten_rows(
    monkeypatch, use_copier, adp_idle
):
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import inputs as dec_inputs

    calls = []
    zero_spans = []
    monkeypatch.setattr(step_inputs, "copy_", lambda dst, src: calls.append(("pack", dst.numel())))
    if use_copier:
        monkeypatch.setattr(
            device_copy, "copy", lambda site, dst, src: calls.append((site, dst.numel()))
        )
        monkeypatch.setattr(device_copy, "merges_now", lambda site: True)
    monkeypatch.setattr(device_copy, "is_open", lambda: False)
    monkeypatch.setattr(dec_inputs, "prefer_pinned", lambda: False)
    monkeypatch.setattr(
        dec_inputs, "_zero_fill_row_spans", lambda buf, spans: zero_spans.extend(spans)
    )

    inp = dec_inputs.DecoderInputPreparer.__new__(dec_inputs.DecoderInputPreparer)
    inp._spec_overlap_staging = False
    inp._step_input_gather = None
    inp._config = SimpleNamespace(
        max_num_tokens=16,
        disable_overlap_scheduler=True,
        max_beam_width=1,
        is_spec_decode=False,
    )
    inp._buffers = SimpleNamespace(
        input_ids_cuda=torch.zeros(16, dtype=torch.int32),
        draft_tokens_cuda=torch.zeros(16, dtype=torch.int32),
    )

    host = SimpleNamespace(
        ctx_slot=None,
        lists=SimpleNamespace(
            input_ids=[] if adp_idle else [10, 11],
            draft_tokens=[20, 21, 22],
            position_ids=[0, 1, 2],
            draft_lens=[],
            previous_batch_indices=[],
            extend_requests=[],
            extend_dummy_requests=[],
            unwritten_input_id_rows=[(0, 3)] if adp_idle else [(2, 3)],
        ),
    )
    scheduled = SimpleNamespace(is_attention_dp_phase_idle=adp_idle)
    inp._copy_token_ids_to_device(
        host,
        scheduled,
        None,
        None,
        None,
        0,
        attn_metadata=SimpleNamespace(),
        enable_spec_decode=False,
    )
    expected_ids = 3 if adp_idle else 2
    if use_copier:
        assert calls == [
            (CopySite.INPUT_IDS, expected_ids),
            (CopySite.INPUT_DRAFT_TOKENS, 3),
        ]
    else:
        assert calls == []
        assert inp._buffers.input_ids_cuda[:expected_ids].tolist() == (
            [1, 1, 1] if adp_idle else [10, 11]
        )
        assert inp._buffers.draft_tokens_cuda[:3].tolist() == [20, 21, 22]
    assert zero_spans == ([] if adp_idle else [(2, 3)])


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_copier", [False, True])
def test_spec_batch_slot_ids_coexistence(monkeypatch, use_copier):
    from tensorrt_llm._torch.speculative import interface as spec_iface

    calls = []
    monkeypatch.setattr(step_inputs, "copy_", lambda dst, src: calls.append(("pack", src.tolist())))
    if use_copier:
        monkeypatch.setattr(
            device_copy, "copy", lambda site, dst, src: calls.append((site, src.tolist()))
        )
        monkeypatch.setattr(device_copy, "merges_now", lambda site: True)
    monkeypatch.setattr(spec_iface, "prefer_pinned", lambda: False)

    meta = spec_iface.SpecMetadata.__new__(spec_iface.SpecMetadata)
    meta.spec_dec_mode = SimpleNamespace(use_one_engine=lambda: True)
    meta.max_num_requests = 4
    meta.max_draft_len = 2
    meta.max_total_draft_tokens = 2
    meta.is_spec_dec_tree = False
    meta.use_rejection_sampling = True
    meta.enable_penalty = False
    meta.watermark = None
    meta.logit_edit_state = None
    meta.temperatures = torch.ones(12, dtype=torch.float32)
    meta.batch_slot_ids = torch.zeros(4, dtype=torch.long)
    meta.prepare_rejection_sampling_buffers = lambda: None
    meta.prepare_logprob_buffers = lambda: None
    meta.prepare_penalty_buffers = lambda: None
    meta.prepare_logit_edit_buffers = lambda: None
    meta.prepare_watermark_buffers = lambda: None
    meta._scan_one_model_sampling = lambda reqs: (
        [(0.0, 0, 1.0, 0.0, 1), (0.0, 0, 1.0, 0.0, 1)],
        [2, 0],
    )
    meta._populate_request_rng_state = lambda *a, **kw: None
    meta._populate_penalty_params = lambda reqs: None
    meta._populate_watermark_params = lambda reqs: None
    meta._populate_logprob_params = lambda: None
    meta.is_all_greedy_sample = True

    meta.populate_sampling_params_for_one_model([SimpleNamespace(), SimpleNamespace()])
    if use_copier:
        assert calls == [(CopySite.SPEC_BATCH_SLOT_IDS, [2, 0])]
    else:
        assert calls == []
        assert meta.batch_slot_ids.tolist() == [2, 0, 0, 0]
