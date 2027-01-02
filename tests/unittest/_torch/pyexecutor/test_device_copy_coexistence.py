# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared decoder and sampling inputs work with both eager and merged copies."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.copy_plan import msa_copy_plan
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, DeviceCopier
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


@pytest.mark.cpu_only
def test_an_upload_without_a_copier_is_eager():
    dst = torch.zeros(4, dtype=torch.int64)
    _upload_host_values(dst, np.arange(3, dtype=np.int64), site=CopySite.SPEC_RNG_SEEDS)
    assert dst.tolist() == [0, 1, 2, 0]


@_needs_scatter
def test_a_static_input_copy_with_a_copier_is_merged_through_its_site():
    dst = torch.zeros(4, dtype=torch.int32, device="cuda")
    src = torch.arange(4, dtype=torch.int32, device="cuda")
    copier = DeviceCopier(_PLAN, _device())
    with device_copy.active(copier):
        device_copy.begin()
        CUDAGraphRunner._copy_static_input(CopySite.GRAPH_INPUT_IDS, dst, src)
        assert copier.pending_sites(dst) == [CopySite.GRAPH_INPUT_IDS]
        device_copy.flush()
    torch.cuda.synchronize()
    assert dst.tolist() == [0, 1, 2, 3]


@_needs_scatter
def test_minimax_gather_miss_and_hit_keep_positions_pending() -> None:
    positions = torch.zeros(4, dtype=torch.int32, device="cuda")
    gather = device_copy.DeviceCopyBuffer(
        torch.zeros_like(positions), site=CopySite.INPUT_GATHER_IDS
    )
    gather.update(torch.tensor([3], dtype=torch.int32))
    identity = torch.arange(4, dtype=torch.int32)
    copier = DeviceCopier(msa_copy_plan(), _device())
    with device_copy.active(copier):
        for miss in (True, False):
            device_copy.begin()
            device_copy.copy(CopySite.INPUT_POSITION_IDS, positions, identity + 4)
            assert gather.update(identity) is miss
            assert copier.writes_pending(positions)
            assert copier.writes_pending(gather.tensor) is miss
            device_copy.flush()
            assert torch.equal(gather.tensor.cpu(), identity)
            assert torch.equal(positions.cpu(), identity + 4)


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_copier", [False, True])
def test_helix_param_updates_route_through_device_copy(monkeypatch, use_copier):
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

    calls = []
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
    meta._logprob_state = [None, None]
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
