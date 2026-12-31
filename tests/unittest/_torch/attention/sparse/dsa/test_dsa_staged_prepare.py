# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DSA metadata uploads merged through ``device_copy`` match the eager copy path.

When a model declares a ``CopyPlan`` that merges DSA copy sites,
``DSAtrtllmAttentionMetadata`` and ``Indexer`` stage H2D copies into the
step's ``DeviceCopier``. They clamp padding block indices on the host and
defer DeepGEMM schedule builds on Helix speculative decode steps when
``_indexer_compress_ratio <= 1``. Each path runs eager and merged under
``CHECK_MODE`` and must produce bitwise-identical device buffers.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = "cuda"


def _meta():
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata,
    )

    class _Meta(DSAtrtllmAttentionMetadata):
        pass

    md = object.__new__(_Meta)
    md.sparse_offload_state = None
    md.is_cuda_graph = False
    md._dsa_defer_decode_outputs = False
    return md


def _plan(flush_after=None, extra_merge=()):
    from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite

    dsa_copy_sites = frozenset(
        {
            CopySite.DSA_BLOCK_TABLE,
            CopySite.DSA_INDEXER_BLOCK_OFFSETS,
            CopySite.DSA_KV_LENS_EXPANDED,
            CopySite.DSA_BLOCK_TABLE_EXPANDED,
            CopySite.DSA_GEN_CACHED_TOKEN_INDPTR,
            CopySite.DSA_GEN_KV_INDPTR,
            CopySite.DSA_REQ_IDX_PER_TOKEN,
            CopySite.DSA_SLOT_MAPPING_FP8,
            CopySite.DSA_SLOT_MAPPING_SCALE,
        }
    )
    return CopyPlan(
        merge=dsa_copy_sites | frozenset(extra_merge),
        flush_after=frozenset() if flush_after is None else flush_after,
        parallel_scatter=True,
    )


def _run(fn, staged, *, monkeypatch, plan=None, require_staged=True):
    """Run ``fn()`` eagerly, or inside an open ``DeviceCopier`` with ``CHECK_MODE`` enabled."""
    from tensorrt_llm._torch.pyexecutor import device_copy

    if not staged:
        fn()
        torch.cuda.synchronize()
        return None

    monkeypatch.setattr(device_copy, "CHECK_MODE", True)
    copier = device_copy.DeviceCopier(plan or _plan(), torch.device(DEV))
    assert copier.check and copier.merges
    staged_any = False
    orig_stage = copier._pack.stage

    def _recording_stage(*args, **kwargs):
        nonlocal staged_any
        ok = orig_stage(*args, **kwargs)
        if ok:
            staged_any = True
        return ok

    with patch.object(copier._pack, "stage", _recording_stage), device_copy.active(copier):
        copier.begin()
        try:
            fn()
            copier.flush()
        except Exception:
            copier.discard()
            raise
    torch.cuda.synchronize()
    if require_staged:
        assert staged_any, "expected at least one copy to be staged into the pack"
    return copier


def _block_offset_meta(num_seqs, max_seqs, width, seed):
    md = _meta()
    gen = torch.Generator().manual_seed(seed)
    pool = torch.randint(-1, 5000, (num_seqs, width - 2), dtype=torch.int32, generator=gen)
    md._seq_lens = torch.ones(num_seqs, dtype=torch.int32)
    md._seq_lens_kv = None
    md.request_ids = list(range(num_seqs))
    md._num_contexts = 0
    md._num_generations = num_seqs
    md.beam_width = 1
    md.enable_helix = False
    md.kv_cache_params = SimpleNamespace(num_cached_tokens_per_seq=[3] * num_seqs)
    md.kv_cache_manager = SimpleNamespace(
        get_pool_block_indices=lambda *a, **k: pool,
        indexer_k_cache_page_scale=2,
        tokens_per_block=4,
    )
    md.host_indexer_k_cache_block_offsets = torch.full((max_seqs, width), -3, dtype=torch.int32)
    md.indexer_k_cache_block_offsets = torch.full(
        (max_seqs, width), -4, dtype=torch.int32, device=DEV
    )
    md.block_table = torch.full((max_seqs, width), -9, dtype=torch.int32, device=DEV)
    return md


def test_indexer_k_cache_and_2d_block_table_staged_match_copy(monkeypatch):
    """``prepare_for_indexer_k_cache`` stages both ``DSA_INDEXER_BLOCK_OFFSETS`` (clamped on
    host over multi-step shrinking/growing batches) and the non-contiguous 2D slice
    ``DSA_BLOCK_TABLE``."""
    from tensorrt_llm._torch.memory_buffer_utils import Buffers

    max_seqs, width = 8, 16
    out = {}
    for staged in (False, True):
        pool = Buffers()
        offsets_buf = torch.full((max_seqs, width), -4, dtype=torch.int32, device=DEV)
        bt_buf = torch.full((max_seqs, width), -9, dtype=torch.int32, device=DEV)
        for step, num_seqs in enumerate((4, 2, 6, 1)):
            md = _block_offset_meta(num_seqs, max_seqs, width, seed=step)
            md.cuda_graph_buffers = pool
            md.indexer_k_cache_block_offsets = offsets_buf
            md.block_table = bt_buf
            _run(md.prepare_for_indexer_k_cache, staged, monkeypatch=monkeypatch)
        out[staged] = (offsets_buf.clone(), bt_buf.clone())
    # Rows 6..7 were never written by host uploads, proving _DSACopyState.clamp_once ran.
    assert (out[False][0] >= 0).all()
    assert (out[True][0][6:] == 0).all()
    assert torch.equal(out[False][0], out[True][0])
    assert torch.equal(out[False][1], out[True][1])


def test_mla_rope_append_and_indices_conversion_staged_match_copy(monkeypatch):
    """``prepare_for_mla_rope_append`` and ``prepare_for_indices_conversion`` stage their
    generation indptrs and per-token request indices."""
    out = {}
    cached = torch.tensor([12, 5, 33], dtype=torch.int32)
    kv_lens = torch.tensor([16, 9, 37], dtype=torch.int32)
    for staged in (False, True):
        md = _meta()
        md._num_contexts = 0
        md._num_generations = 3
        md._seq_lens = torch.tensor([4, 4, 4], dtype=torch.int32)
        md._num_tokens = 12
        md.host_gen_cached_token_indptr = torch.zeros(8, dtype=torch.int64)
        md.host_gen_kv_indptr = torch.zeros(8, dtype=torch.int64)
        md.gen_cached_token_indptr = torch.full((8,), -1, dtype=torch.int64, device=DEV)
        md.gen_kv_indptr = torch.full((8,), -1, dtype=torch.int64, device=DEV)
        md.host_req_idx_per_token = torch.full((16,), -2, dtype=torch.int32)
        md.req_idx_per_token = torch.full((16,), -5, dtype=torch.int32, device=DEV)

        def _prep():
            md.prepare_for_mla_rope_append(cached, kv_lens)
            md.prepare_for_indices_conversion()
            if staged:
                from tensorrt_llm._torch.pyexecutor import device_copy

                staged_ptrs = {dst_ptr for dst_ptr, _, _ in device_copy.current()._pack.h2d}
                assert md.gen_cached_token_indptr.data_ptr() in staged_ptrs
                assert md.gen_kv_indptr.data_ptr() in staged_ptrs
                assert md.req_idx_per_token.data_ptr() in staged_ptrs

        _run(_prep, staged, monkeypatch=monkeypatch)
        out[staged] = (
            md.gen_cached_token_indptr.clone(),
            md.gen_kv_indptr.clone(),
            md.req_idx_per_token.clone(),
        )
    for idx in range(3):
        assert torch.equal(out[False][idx], out[True][idx]), idx


@pytest.mark.parametrize(
    "enable_helix, spec_valid, compress_ratio, vals, expected",
    [
        pytest.param(True, False, 1, [30, 40], [[30], [40]], id="helix_non_spec"),
        pytest.param(False, False, 1, [50, 60], [[50], [60]], id="non_helix"),
        pytest.param(True, True, 4, [80, 120], [[20], [30]], id="compressed_indexer"),
    ],
)
def test_staged_prepare_barriers_before_eager_schedule_build(
    monkeypatch, enable_helix, spec_valid, compress_ratio, vals, expected
):
    """Outside deferred pure-decode replay (non-spec Helix, direct non-Helix prepare, or
    compressed indexer > 1), ``prepare_scheduler_metadata`` issues ``device_copy.barrier()``
    before building schedules so ``CHECK_MODE`` passes and the scheduler sees fresh lengths."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import indexer as indexer_mod
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopySite

    md = _meta()
    md._num_contexts = 0
    md._num_generations = 2
    md._indexer_compress_ratio = compress_ratio
    md.enable_helix = enable_helix
    md._helix_spec_tokens_valid = spec_valid
    md.enable_ragged_verification = False
    md.ragged_verify_lens = None
    md.use_expanded_buffers_for_mtp = False
    md.max_draft_tokens = 0
    md.num_sms = 8
    md.kv_lens_cuda_runtime = torch.full((4,), 999, dtype=torch.int32, device=DEV)
    md.scheduler_metadata_buffer = torch.zeros((9, 2), dtype=torch.int32, device=DEV)
    md.update_indexer_kv_lens_2d = lambda lens: lens.view(-1, 1)

    seen_lens = []

    def record_schedule(lens_2d, block_kv, num_sms):
        seen_lens.append(lens_2d.clone().cpu().tolist())
        return torch.zeros((num_sms + 1, 2), dtype=torch.int32, device=DEV)

    monkeypatch.setattr(indexer_mod, "get_paged_mqa_logits_metadata", record_schedule)
    plan = _plan(extra_merge=(CopySite.ATTN_KV_LENS,))

    def _step():
        device_copy.copy(
            CopySite.ATTN_KV_LENS,
            md.kv_lens_cuda_runtime[:2],
            torch.tensor(vals, dtype=torch.int32),
        )
        indexer_mod.Indexer.prepare_scheduler_metadata(md)
        assert device_copy.is_open()
        assert device_copy.current().pending_sites(md.kv_lens_cuda_runtime[:2]) == []
        assert md.indexer_schedule_stale is False

    _run(_step, True, monkeypatch=monkeypatch, plan=plan)
    assert seen_lens == [expected]
    assert md.gen_indexer_kv_lens_cuda_runtime.tolist() == [r[0] for r in expected]


@pytest.mark.parametrize("use_expanded", [False, True], ids=["compact", "expanded"])
def test_staged_prepare_helix_spec_replay_rebuilds_deepgemm_schedules(monkeypatch, use_expanded):
    """Two consecutive Helix speculative graph replays with different accepted-token counts
    must rebuild DeepGEMM scheduler metadata (including the expanded schedule when enabled)
    to match eager execution bitwise, even though ``Indexer.prepare_scheduler_metadata``
    deferred schedule construction while the ``CopyPlan`` pack was open."""
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("DeepGEMM paged MQA logits schedule requires SM90+")
    deep_gemm = None
    try:
        from tensorrt_llm import deep_gemm
    except ModuleNotFoundError:
        pass
    if deep_gemm is None or getattr(deep_gemm, "get_paged_mqa_logits_metadata", None) is None:
        pytest.skip("DeepGEMM not available")

    from tensorrt_llm._torch.attention.backends.sparse.dsa import indexer as indexer_mod
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopySite

    num_gen = 2
    # DeepGEMM SM90 requires next_n in {1, 2, 4}; max_draft_tokens=3 gives tokens_per_seq=4.
    max_draft_tokens = 3
    tokens_per_seq = 1 + max_draft_tokens
    num_tokens = num_gen * tokens_per_seq
    tokens_per_block = 64
    cp_size = 2
    cp_rank = 0
    num_sms = deep_gemm.get_num_sms()

    # Provisional positions land on rank-1 odd blocks 3 and 7 (rank-0 local kv_lens = [128, 256]).
    # Step 1 accepts 0 extra tokens -> local kv_lens [128, 256] (2 + 4 DeepGEMM 64-token blocks).
    # Step 2 accepts [1, 2] extra tokens -> crosses into rank-0 even blocks 4 and 8, giving
    # local kv_lens [129, 258] (3 + 5 DeepGEMM 64-token blocks) and a distinct schedule.
    provisional_pos = torch.tensor([252, 253, 254, 255, 508, 509, 510, 511], dtype=torch.int32)
    provisional_kv_lens = torch.tensor([128, 256], dtype=torch.int32)
    provisional_kv_lens_expanded = provisional_kv_lens.repeat_interleave(tokens_per_seq)
    step_accepted_deltas = (
        torch.tensor([0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32),
        torch.tensor([1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.int32),
    )

    def _build_md():
        md = _meta()
        md._num_contexts = 0
        md._num_generations = num_gen
        md._num_ctx_tokens = 0
        md._num_tokens = num_tokens
        md._seq_lens = torch.full((num_gen,), tokens_per_seq, dtype=torch.int32)
        md._seq_lens_kv = None
        md._seq_lens_kv_cuda = None
        md._indexer_compress_ratio = 1
        md.is_cuda_graph = True
        md.enable_helix = True
        md._helix_spec_tokens_valid = True
        md.enable_ragged_verification = False
        md.ragged_verify_lens = None
        md.use_expanded_buffers_for_mtp = use_expanded
        md.sparse_metadata_params = SimpleNamespace(use_cute_dsl_paged_mqa_logits=False)
        md.max_draft_tokens = max_draft_tokens
        md.runtime_tokens_per_gen_step = tokens_per_seq
        md.num_sms = num_sms
        md.expand_for_dsl = False
        md.dsl_kernel_atoms = 1
        md.dsl_expand_factor = 1
        md.needs_gvr_prior = False
        md.skip_indexer_for_ctx_reqs = False
        md.skip_indexer_for_gen_reqs = False
        md.enable_flash_mla = False
        md.locality_domain_cute_dsl_mla_split_plans = None
        md.locality_domain_enabled = False
        md.mixed_precision_staging = None
        md._group_remap_batched = {}
        md.kv_cache_manager = SimpleNamespace(
            tokens_per_block=tokens_per_block, index_head_dim=128, use_fp4=False
        )
        md._tokens_per_block = tokens_per_block
        md.indexer_quant_block_size = 128
        md.use_fp8_ds_mla = False
        md.mapping = SimpleNamespace(cp_size=cp_size, cp_rank=cp_rank)
        kv_lens_buf = torch.full((num_gen,), 999, dtype=torch.int32, device=DEV)
        md.kv_lens_cuda = kv_lens_buf
        md.kv_lens_cuda_runtime = kv_lens_buf
        md.kv_lens_cuda_2d = torch.full(
            (num_gen, tokens_per_seq), -1, dtype=torch.int32, device=DEV
        )
        md.kv_lens_expanded_cuda = torch.full((num_tokens,), -1, dtype=torch.int32, device=DEV)
        md.scheduler_metadata_buffer = torch.full(
            (num_sms + 1, 2), -1, dtype=torch.int32, device=DEV
        )
        md.scheduler_metadata_buffer_full_next_n = torch.full(
            (num_sms + 1, 2), -1, dtype=torch.int32, device=DEV
        )
        md.scheduler_metadata_buffer_expanded = torch.full(
            (num_sms + 1, 2), -1, dtype=torch.int32, device=DEV
        )
        md._seq_lens_cuda = torch.full((num_gen,), tokens_per_seq, dtype=torch.int32, device=DEV)
        md.indexer_k_cache_block_offsets = torch.arange(
            num_gen * 16, dtype=torch.int32, device=DEV
        ).view(num_gen, 16)
        md.req_idx_per_token = torch.zeros(num_tokens, dtype=torch.int32, device=DEV)
        md.slot_mapping_fp8 = torch.zeros(num_tokens, dtype=torch.int64, device=DEV)
        md.slot_mapping_scale = torch.zeros(num_tokens, dtype=torch.int64, device=DEV)
        md.gen_kv_indptr = torch.zeros(num_gen + 1, dtype=torch.int64, device=DEV)
        md.gen_cached_token_indptr = torch.zeros(num_gen + 1, dtype=torch.int64, device=DEV)
        md.helix_position_offsets = torch.zeros(num_tokens, dtype=torch.int32, device=DEV)
        md.helix_local_slots = torch.zeros(num_tokens, dtype=torch.int32, device=DEV)
        md.helix_kv_bounds = torch.zeros(num_tokens, dtype=torch.int32, device=DEV)
        md.helix_global_kv_lens = torch.zeros(num_gen, dtype=torch.int32, device=DEV)
        return md

    def _snapshot(md):
        snap = {
            "kv_lens": md.kv_lens_cuda[:num_gen].clone(),
            "sched": md.scheduler_metadata_buffer.clone(),
        }
        if use_expanded:
            snap["kv_lens_expanded"] = md.kv_lens_expanded_cuda[:num_tokens].clone()
            snap["sched_expanded"] = md.scheduler_metadata_buffer_expanded.clone()
        else:
            snap["kv_lens_2d"] = md.kv_lens_cuda_2d[:num_gen, :tokens_per_seq].clone()
            snap["sched_full_next_n"] = md.scheduler_metadata_buffer_full_next_n.clone()
        return snap

    orig_dg_meta = indexer_mod.get_paged_mqa_logits_metadata
    prepare_calls = [0]

    def _counting_dg_meta(*args, **kwargs):
        prepare_calls[0] += 1
        return orig_dg_meta(*args, **kwargs)

    monkeypatch.setattr(indexer_mod, "get_paged_mqa_logits_metadata", _counting_dg_meta)

    plan = _plan(extra_merge=(CopySite.ATTN_KV_LENS,))
    results = {}

    for staged in (False, True):
        md = _build_md()
        prev_pos_offsets = torch.zeros(num_tokens, dtype=torch.int32, device=DEV)

        def _replay_body():
            md.helix_position_offsets[:num_tokens] += prev_pos_offsets[:num_tokens]
            md.recompute_helix_spec_buffers(num_tokens, tokens_per_seq)
            md.on_update_kv_lens()

        graph = None
        if staged:
            monkeypatch.setattr(device_copy, "CHECK_MODE", True)
            copier = device_copy.DeviceCopier(plan, torch.device(DEV))
            # Warm up Triton and DeepGEMM kernels before graph capture.
            md.helix_position_offsets[:num_tokens].copy_(provisional_pos)
            capture_stream = torch.cuda.Stream()
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                _replay_body()
            capture_stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                _replay_body()
            torch.cuda.synchronize()
            # Reset schedules before step 1 so capture warmup cannot mask a missing rebuild.
            md.scheduler_metadata_buffer.fill_(-1)
            md.scheduler_metadata_buffer_full_next_n.fill_(-1)
            md.scheduler_metadata_buffer_expanded.fill_(-1)
            md.kv_lens_cuda_2d.fill_(-1)
            md.kv_lens_expanded_cuda.fill_(-1)
        else:
            copier = None

        step_snaps = []
        for delta in step_accepted_deltas:
            prepare_calls[0] = 0
            if staged:
                assert copier is not None and graph is not None
                with device_copy.active(copier):
                    copier.begin()
                    try:
                        md.helix_position_offsets[:num_tokens].copy_(
                            provisional_pos, non_blocking=True
                        )
                        device_copy.copy(
                            CopySite.ATTN_KV_LENS,
                            md.kv_lens_cuda_runtime[:num_gen],
                            provisional_kv_lens,
                        )
                        if use_expanded:
                            device_copy.copy(
                                CopySite.DSA_KV_LENS_EXPANDED,
                                md.kv_lens_expanded_cuda[:num_tokens],
                                provisional_kv_lens_expanded,
                            )
                        with md.defer_cuda_graph_decode_outputs():
                            indexer_mod.Indexer.prepare_scheduler_metadata(md)
                        assert prepare_calls[0] == 0
                        assert CopySite.ATTN_KV_LENS in copier.pending_sites(
                            md.kv_lens_cuda_runtime[:num_gen]
                        )
                        if use_expanded:
                            assert CopySite.DSA_KV_LENS_EXPANDED in copier.pending_sites(
                                md.kv_lens_expanded_cuda[:num_tokens]
                            )
                        copier.flush()
                    except Exception:
                        copier.discard()
                        raise
                torch.cuda.synchronize()
                assert torch.equal(md.kv_lens_cuda_runtime[:num_gen].cpu(), provisional_kv_lens)
                if use_expanded:
                    assert torch.equal(
                        md.kv_lens_expanded_cuda[:num_tokens].cpu(),
                        provisional_kv_lens_expanded,
                    )
                prev_pos_offsets[:num_tokens].copy_(delta, non_blocking=True)
                graph.replay()
            else:
                md.helix_position_offsets[:num_tokens].copy_(provisional_pos, non_blocking=True)
                md.kv_lens_cuda_runtime[:num_gen].copy_(provisional_kv_lens, non_blocking=True)
                if use_expanded:
                    md.kv_lens_expanded_cuda[:num_tokens].copy_(
                        provisional_kv_lens_expanded, non_blocking=True
                    )
                indexer_mod.Indexer.prepare_scheduler_metadata(md)
                assert prepare_calls[0] > 0
                prev_pos_offsets[:num_tokens].copy_(delta, non_blocking=True)
                _replay_body()
            torch.cuda.synchronize()
            step_snaps.append(_snapshot(md))
        results[staged] = step_snaps

    expected_kv_lens = ([128, 256], [129, 258])
    block_kv = indexer_mod._DG_SCHEDULE_BLOCK_KV
    for step_idx, exp_lens in enumerate(expected_kv_lens):
        eager_snap = results[False][step_idx]
        staged_snap = results[True][step_idx]
        assert staged_snap["kv_lens"].tolist() == exp_lens
        for key in eager_snap:
            assert torch.equal(eager_snap[key], staged_snap[key]), (step_idx, key)

        # Independently check against DeepGEMM metadata built directly from expected kv_lens
        # so a shared bug in on_update_kv_lens cannot mask a stale or wrong schedule.
        exp_t = torch.tensor(exp_lens, dtype=torch.int32, device=DEV)
        ref_sched = orig_dg_meta(exp_t.view(-1, 1), block_kv, num_sms)
        assert torch.equal(staged_snap["sched"], ref_sched), (step_idx, "ref_sched")
        if use_expanded:
            ref_exp_lens = exp_t.repeat_interleave(tokens_per_seq)
            ref_sched_exp = orig_dg_meta(ref_exp_lens.view(-1, 1), block_kv, num_sms)
            assert torch.equal(staged_snap["kv_lens_expanded"], ref_exp_lens)
            assert torch.equal(staged_snap["sched_expanded"], ref_sched_exp), (
                step_idx,
                "ref_sched_expanded",
            )
        else:
            ref_lens_2d = exp_t.unsqueeze(-1).expand(-1, tokens_per_seq).contiguous()
            ref_sched_full = orig_dg_meta(ref_lens_2d, block_kv, num_sms)
            assert torch.equal(staged_snap["kv_lens_2d"], ref_lens_2d)
            assert torch.equal(staged_snap["sched_full_next_n"], ref_sched_full), (
                step_idx,
                "ref_sched_full_next_n",
            )

    # Confirm the two steps actually produce distinct DeepGEMM schedules so a leftover
    # schedule from step 1 cannot silently pass step 2.
    assert not torch.equal(results[True][0]["sched"], results[True][1]["sched"])
    if use_expanded:
        assert not torch.equal(
            results[True][0]["sched_expanded"], results[True][1]["sched_expanded"]
        )
    else:
        assert not torch.equal(
            results[True][0]["sched_full_next_n"], results[True][1]["sched_full_next_n"]
        )


@pytest.mark.parametrize(
    "seq_lens, helix_gen_rows",
    [
        pytest.param((8, 8), None, id="non_helix"),
        pytest.param((4, 4), slice(4, 12), id="helix_overlapping"),
        pytest.param((4, 4), slice(16, 24), id="helix_disjoint"),
    ],
)
def test_slot_mappings_staged_match_copy(monkeypatch, seq_lens, helix_gen_rows):
    """``Indexer.recompute_slot_mappings`` stages ``DSA_SLOT_MAPPING_FP8`` and
    ``DSA_SLOT_MAPPING_SCALE`` through ``device_copy`` (both direct and Helix host-row
    rewrite paths) and matches eager copy bitwise under ``CHECK_MODE``."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer, IndexerParams

    n = len(seq_lens)
    num_tokens = sum(seq_lens)
    tpb, head_dim, qbs = 64, 128, 128
    gen = torch.Generator().manual_seed(n)
    cached = torch.randint(0, 5 * tpb, (n,), generator=gen).tolist()
    params = IndexerParams(
        num_contexts=0,
        num_generations=n,
        num_ctx_tokens=0,
        head_dim=head_dim,
        quant_block_size=qbs,
        tokens_per_block=tpb,
        compress_ratio=1,
        request_ids=list(range(n)),
        num_past_tokens=cached,
        seq_lens=torch.tensor(seq_lens),
    )
    block_offsets = torch.randint(0, 1000, (n, 8), dtype=torch.int32, generator=gen)
    out = {}
    for staged in (False, True):
        md = _meta()
        md._num_contexts = 0
        md._num_generations = n
        md._seq_lens = torch.tensor(seq_lens, dtype=torch.int32)
        md._seq_lens_kv = None
        md._num_ctx_tokens = 0
        md._num_tokens = num_tokens
        md.enable_helix = helix_gen_rows is not None
        md.host_indexer_k_cache_block_offsets = block_offsets
        md.host_slot_mapping_fp8 = torch.full((64,), -3, dtype=torch.int64)
        md.host_slot_mapping_scale = torch.full((64,), -3, dtype=torch.int64)
        md.slot_mapping_fp8 = torch.full((64,), -5, dtype=torch.int64, device=DEV)
        md.slot_mapping_scale = torch.full((64,), -5, dtype=torch.int64, device=DEV)
        if helix_gen_rows is not None:

            def _rewrite_gen_rows(_params, _rows=helix_gen_rows, _md=md):
                vals = torch.arange(1000, 1000 + (_rows.stop - _rows.start), dtype=torch.int64)
                _md.host_slot_mapping_fp8[_rows] = vals
                _md.host_slot_mapping_scale[_rows] = vals + 500
                return _rows

            md.helix_host_gen_slot_rows = _rewrite_gen_rows

        _run(
            lambda: Indexer.recompute_slot_mappings(md, params),
            staged,
            monkeypatch=monkeypatch,
        )
        out[staged] = (md.slot_mapping_fp8.clone(), md.slot_mapping_scale.clone())
    assert torch.equal(out[False][0], out[True][0])
    assert torch.equal(out[False][1], out[True][1])
    assert (out[True][0][:num_tokens] >= 0).all()
    assert (out[True][1][:num_tokens] >= 0).all()
    if helix_gen_rows is not None:
        assert (out[True][0][helix_gen_rows] >= 1000).all()
        assert (out[True][1][helix_gen_rows] >= 1500).all()


def test_indexer_block_table_changed_span_stages_only_new_column(monkeypatch):
    """Under ``changed_span={DSA_BLOCK_TABLE, DSA_INDEXER_BLOCK_OFFSETS}``, an unchanged step
    stages 0 descriptors and a single new block stages only the 4-byte changed span."""
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite

    monkeypatch.setattr(device_copy, "CHECK_MODE", True)
    md = _block_offset_meta(1, 2, 16, seed=3)
    pool = torch.tensor(
        [[10, 20, 30, 40, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]], dtype=torch.int32
    )
    md.kv_cache_manager = SimpleNamespace(
        get_pool_block_indices=lambda *a, **k: pool,
        indexer_k_cache_page_scale=2,
        tokens_per_block=4,
    )
    md.kv_cache_params = SimpleNamespace(num_cached_tokens_per_seq=[15])  # 4 blocks used
    plan = CopyPlan(
        merge={CopySite.DSA_BLOCK_TABLE, CopySite.DSA_INDEXER_BLOCK_OFFSETS},
        changed_span={CopySite.DSA_BLOCK_TABLE, CopySite.DSA_INDEXER_BLOCK_OFFSETS},
        parallel_scatter=True,
    )
    copier = device_copy.DeviceCopier(plan, torch.device(DEV))
    with device_copy.active(copier):
        # Step 1: full upload.
        copier.begin()
        md.prepare_for_indexer_k_cache()
        copier.flush()
        torch.cuda.synchronize()

        # Step 2: identical tables -> 0 staged bytes.
        copier.begin()
        md.prepare_for_indexer_k_cache()
        assert len(copier._pack.h2d) == 0
        copier.flush()
        torch.cuda.synchronize()

        # Step 3: sequence grows into a 5th block -> only 1 int32 (4 B) per table.
        pool[0, 4] = 50
        md.kv_cache_params = SimpleNamespace(num_cached_tokens_per_seq=[19])
        copier.begin()
        md.prepare_for_indexer_k_cache()
        staged_sizes = [nbytes for _, _, nbytes in copier._pack.h2d]
        copier.flush()
        torch.cuda.synchronize()
    assert staged_sizes == [4, 4]
    assert md.block_table[0, :5].tolist() == [10, 20, 30, 40, 50]
    assert md.indexer_k_cache_block_offsets[0, :5].tolist() == [20, 40, 60, 80, 100]


def test_pool_copy_buffer_invalidates_overlapping_views_and_reuses_same_layout(monkeypatch):
    """Equivalent views over the same backing pointer reuse one DeviceCopyBuffer record, and
    a write through an overlapping view invalidates any aliased view record."""
    from tensorrt_llm._torch.memory_buffer_utils import Buffers
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopySite

    backing = torch.zeros((4, 16), dtype=torch.int32, device=DEV)
    pool = Buffers()
    md_a = _meta()
    md_a.cuda_graph_buffers = pool
    md_b = _meta()
    md_b.cuda_graph_buffers = pool

    state_a = md_a._get_copy_state(create=True)
    state_b = md_b._get_copy_state(create=True)
    assert state_a is state_b

    view_a1 = backing.view(4, 16)
    view_a2 = backing.view(4, 16)

    copier = device_copy.DeviceCopier(_plan(), torch.device(DEV))
    src = torch.arange(64, dtype=torch.int32).view(4, 16)
    with device_copy.active(copier):
        copier.begin()
        assert state_a.copies.update(view_a1, CopySite.DSA_BLOCK_TABLE, src, view=view_a1)
        assert len(copier._pack.h2d) == 1
        copier.flush()
        torch.cuda.synchronize()
        assert len(state_a.copies) == 1

        # Identical values via the equivalent view reuse the same cache entry and skip upload.
        copier.begin()
        assert not state_b.copies.update(view_a2, CopySite.DSA_BLOCK_TABLE, src, view=view_a2)
        assert len(copier._pack.h2d) == 0
        assert len(state_a.copies) == 1
        copier.flush()
        torch.cuda.synchronize()

        # Write through a narrower view sharing the same base pointer must automatically
        # invalidate the wider view's record so wide re-writing its earlier values re-uploads.
        narrow = backing[:2, :]
        narrow_src = torch.full((2, 16), 99, dtype=torch.int32)
        copier.begin()
        assert state_b.copies.update(narrow, CopySite.DSA_BLOCK_TABLE, narrow_src, view=narrow)
        assert len(copier._pack.h2d) == 1
        copier.flush()
        torch.cuda.synchronize()
        assert torch.equal(backing[:2, :].cpu(), narrow_src)

        copier.begin()
        assert state_a.copies.update(view_a1, CopySite.DSA_BLOCK_TABLE, src, view=view_a1)
        assert len(copier._pack.h2d) == 1
        copier.flush()
        torch.cuda.synchronize()
        assert torch.equal(backing.cpu(), src)

        # Strided 2-D slice (rows 0..3, cols 0..4 with row stride 16) touches row 2 at offset
        # 2*16*4 > numel*4; writing through it must invalidate a view starting at row 2.
        row2 = backing[2:4, :]
        row2_src = torch.full((2, 16), 7, dtype=torch.int32)
        copier.begin()
        assert state_a.copies.update(row2, CopySite.DSA_BLOCK_TABLE, row2_src, view=row2)
        copier.flush()
        torch.cuda.synchronize()

        strided = backing[:, :4]
        strided_src = torch.full((4, 4), 55, dtype=torch.int32)
        copier.begin()
        assert state_b.copies.update(strided, CopySite.DSA_BLOCK_TABLE, strided_src, view=strided)
        copier.flush()
        torch.cuda.synchronize()

        # Re-writing row2_src must re-upload (not stale-hit) because strided overwrote row 2 cols 0..4.
        copier.begin()
        assert state_a.copies.update(row2, CopySite.DSA_BLOCK_TABLE, row2_src, view=row2)
        assert len(copier._pack.h2d) == 1
        copier.flush()
        torch.cuda.synchronize()
        assert torch.equal(row2.cpu(), row2_src)


@pytest.mark.parametrize("ragged", [False, True], ids=["mixed-ctx", "ragged-verify"])
def test_non_deferred_expanded_scheduler_flushes_staged_kv_lens_under_check_mode(
    monkeypatch, ragged
):
    """When a mixed-context or ragged batch uses expanded scheduler metadata without deferring,
    ``Indexer.prepare_scheduler_metadata`` flushes both staged ``ATTN_KV_LENS`` and
    ``DSA_KV_LENS_EXPANDED`` before reading them so ``CHECK_MODE`` passes under a CopyPlan
    merging both sites."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import indexer as indexer_mod
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopySite

    monkeypatch.setattr(device_copy, "CHECK_MODE", True)
    seen = {}

    def fake_schedule(lens_2d, block_kv, num_sms):
        seen["lens"] = lens_2d.clone()
        return torch.zeros((num_sms + 1, 2), dtype=torch.int32, device=DEV)

    monkeypatch.setattr(indexer_mod, "get_paged_mqa_logits_metadata", fake_schedule)

    md = _meta()
    md._num_contexts = 0 if ragged else 1
    md._num_generations = 1
    md._num_ctx_tokens = 0 if ragged else 4
    md._num_tokens = 4 if ragged else 8
    md.num_sms = 8
    md.enable_helix = True
    md._helix_spec_tokens_valid = True
    md.enable_ragged_verification = ragged
    md.ragged_verify_lens = [4] if ragged else None
    md.use_expanded_buffers_for_mtp = True
    md.max_draft_tokens = 3
    md._indexer_compress_ratio = 1
    md.gen_token_repeat_list = lambda: [4]
    md.kv_lens_cuda = torch.full((2,), 999, dtype=torch.int32, device=DEV)
    md.kv_lens_cuda_runtime = md.kv_lens_cuda
    md.kv_lens_expanded_cuda = torch.full((8,), -1, dtype=torch.int32, device=DEV)
    md.scheduler_metadata_buffer_expanded = torch.zeros((9, 2), dtype=torch.int32, device=DEV)

    # Merge ATTN_KV_LENS alongside DSA copy sites, matching real CopyPlans.
    copier = device_copy.DeviceCopier(
        _plan(extra_merge=(CopySite.ATTN_KV_LENS,)), torch.device(DEV)
    )
    host_kv_lens = torch.tensor([16] if ragged else [4, 16], dtype=torch.int32)
    host_expanded = torch.tensor([13, 14, 15, 16], dtype=torch.int32)
    with device_copy.active(copier):
        copier.begin()
        device_copy.copy(CopySite.ATTN_KV_LENS, md.kv_lens_cuda[: len(host_kv_lens)], host_kv_lens)
        device_copy.copy(CopySite.DSA_KV_LENS_EXPANDED, md.kv_lens_expanded_cuda[:4], host_expanded)
        assert len(copier._pack.h2d) == 2
        indexer_mod.Indexer.prepare_scheduler_metadata(md)
        assert len(copier._pack.h2d) == 0
        assert device_copy.is_open()
        copier.flush()
        torch.cuda.synchronize()
    assert seen["lens"].view(-1).tolist() == [13, 14, 15, 16]
    assert md.gen_indexer_kv_lens_cuda_runtime.tolist() == [16]


def test_large_indexer_block_tables_skip_per_step_pin_memory_under_copy_plan(monkeypatch):
    """Tables larger than the 64 KiB pack capacity routed through ``DeviceCopyBuffer``
    must not perform per-step ``pin_memory`` / ``cudaHostAlloc`` on unchanged or ``changed_span``
    decode steps, and must still match eager bitwise on cold overflow."""
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite
    from tensorrt_llm._utils import prefer_pinned

    monkeypatch.setattr(device_copy, "CHECK_MODE", True)
    num_seqs, width = 8, 2048  # 64 KiB > 48 KiB threshold
    pool = torch.randint(0, 10000, (num_seqs, width), dtype=torch.int32)
    md_eager = _block_offset_meta(num_seqs, num_seqs, width, seed=19)
    md_staged = _block_offset_meta(num_seqs, num_seqs, width, seed=19)
    for md in (md_eager, md_staged):
        md.kv_cache_manager = SimpleNamespace(
            get_pool_block_indices=lambda *a, **k: pool,
            indexer_k_cache_page_scale=2,
            tokens_per_block=4,
        )
        md.kv_cache_params = SimpleNamespace(num_cached_tokens_per_seq=[width * 4 - 1] * num_seqs)

    plan = CopyPlan(
        merge={CopySite.DSA_BLOCK_TABLE, CopySite.DSA_INDEXER_BLOCK_OFFSETS},
        changed_span={CopySite.DSA_BLOCK_TABLE, CopySite.DSA_INDEXER_BLOCK_OFFSETS},
        parallel_scatter=True,
    )
    copier = device_copy.DeviceCopier(plan, torch.device(DEV))

    pin_calls = []
    orig_pin = torch.Tensor.pin_memory
    orig_empty = torch.empty
    orig_empty_like = torch.empty_like

    def _track_pin(self, *args, **kwargs):
        pin_calls.append(("pin_memory", tuple(self.shape)))
        return orig_pin(self, *args, **kwargs)

    def _track_empty(*args, **kwargs):
        if kwargs.get("pin_memory"):
            pin_calls.append(("empty_pinned", args[0] if args else kwargs.get("size")))
        return orig_empty(*args, **kwargs)

    def _track_empty_like(tensor, *args, **kwargs):
        if kwargs.get("pin_memory"):
            pin_calls.append(("empty_like_pinned", tuple(tensor.shape)))
        return orig_empty_like(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "pin_memory", _track_pin)
    monkeypatch.setattr(torch, "empty", _track_empty)
    monkeypatch.setattr(torch, "empty_like", _track_empty_like)

    md_eager.prepare_for_indexer_k_cache()
    torch.cuda.synchronize()

    with device_copy.active(copier):
        # Step 1: cold upload overflows 64 KiB pack and uses DeviceCopyBuffer's single pinned stage
        # (once per table = 2 empty_like_pinned, zero redundant caller pin_memory / empty_pinned).
        pin_calls.clear()
        copier.begin()
        md_staged.prepare_for_indexer_k_cache()
        copier.flush()
        torch.cuda.synchronize()
        assert torch.equal(md_staged.block_table, md_eager.block_table)
        assert torch.equal(
            md_staged.indexer_k_cache_block_offsets, md_eager.indexer_k_cache_block_offsets
        )
        assert not [c for c in pin_calls if c[0] in ("pin_memory", "empty_pinned")]
        expected_cold_pins = 2 if prefer_pinned() else 0
        assert len([c for c in pin_calls if c[0] == "empty_like_pinned"]) == expected_cold_pins

        # Step 2: unchanged steady step -> zero pinned allocations and zero staged descriptors.
        pin_calls.clear()
        copier.begin()
        md_staged.prepare_for_indexer_k_cache()
        assert len(copier._pack.h2d) == 0
        copier.flush()
        torch.cuda.synchronize()
        assert pin_calls == []

        # Step 3: 1-element changed_span -> zero pinned allocations and only two 4-byte descriptors.
        pool[0, 5] += 1
        pin_calls.clear()
        copier.begin()
        md_staged.prepare_for_indexer_k_cache()
        staged_sizes = [nbytes for _, _, nbytes in copier._pack.h2d]
        copier.flush()
        torch.cuda.synchronize()
        assert pin_calls == []
        assert staged_sizes == [4, 4]

        # Step 4: changed_span overflow across both tables -> eager fallback receives pinned snapshot
        # via DeviceCopyBuffer._stage (empty_like_pinned) when prefer_pinned() is True.
        pool[:, :1024] += (
            1  # 8 rows * 4 KiB = 32 KiB per table -> 64 KiB total overflows 64 KiB pack
        )
        pin_calls.clear()
        copier.begin()
        md_staged.prepare_for_indexer_k_cache()
        copier.flush()
        torch.cuda.synchronize()
        if prefer_pinned():
            assert [c for c in pin_calls if c[0] == "empty_like_pinned"]
        else:
            assert pin_calls == []

    md_eager.prepare_for_indexer_k_cache()
    torch.cuda.synchronize()
    assert torch.equal(md_staged.block_table, md_eager.block_table)
    assert torch.equal(
        md_staged.indexer_k_cache_block_offsets, md_eager.indexer_k_cache_block_offsets
    )


def test_device_copy_pins_pageable_kv_lens_only_on_overflow_fallback(monkeypatch):
    """``device_copy.copy`` skips pinning when a pageable copy fits in the pack and pins it on
    overflow fallback when ``prefer_pinned()`` is True."""
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite
    from tensorrt_llm._utils import prefer_pinned

    monkeypatch.setattr(device_copy, "CHECK_MODE", True)
    num_seqs = 8
    kv_lens = torch.tensor([11, 22, 33, 44, 55, 66, 77, 88], dtype=torch.int32)
    assert not kv_lens.is_pinned()
    kv_lens_cuda = torch.full((num_seqs,), -1, dtype=torch.int32, device=DEV)

    plan = CopyPlan(
        merge={CopySite.ATTN_KV_LENS, CopySite.DSA_BLOCK_TABLE},
        parallel_scatter=True,
    )
    copier = device_copy.DeviceCopier(plan, torch.device(DEV))

    pin_calls = []
    eager_copy_srcs = []
    orig_pin = torch.Tensor.pin_memory
    orig_copy_ = torch.Tensor.copy_

    def _track_pin(self, *args, **kwargs):
        pin_calls.append(tuple(self.shape))
        return orig_pin(self, *args, **kwargs)

    def _track_copy_(self, src, *args, **kwargs):
        if self.data_ptr() == kv_lens_cuda.data_ptr():
            eager_copy_srcs.append(src.is_pinned())
        return orig_copy_(self, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "pin_memory", _track_pin)
    monkeypatch.setattr(torch.Tensor, "copy_", _track_copy_)

    with device_copy.active(copier):
        # Fitting path: staged into the open pack with zero pin_memory calls.
        kv_lens_cuda.fill_(-1)
        pin_calls.clear()
        eager_copy_srcs.clear()
        copier.begin()
        device_copy.copy(CopySite.ATTN_KV_LENS, kv_lens_cuda, kv_lens)
        assert len(copier._pack.h2d) == 1
        assert pin_calls == []
        assert eager_copy_srcs == []
        copier.flush()
        torch.cuda.synchronize()
        fitting_result = kv_lens_cuda.clone()

        # Overflow fallback: fill pack to CAPACITY so ATTN_KV_LENS cannot stage and falls back
        # to eager copy_; the fallback source must be pinned when prefer_pinned() is True.
        kv_lens_cuda.fill_(-1)
        pin_calls.clear()
        eager_copy_srcs.clear()
        copier.begin()
        pack = copier._pack
        first_offset = (pack.used + pack.ALIGN - 1) // pack.ALIGN * pack.ALIGN
        filler_numel = (pack.CAPACITY - first_offset) // 4
        filler_dst = torch.empty(filler_numel, dtype=torch.int32, device=DEV)
        filler_src = torch.zeros(filler_numel, dtype=torch.int32)
        device_copy.copy(CopySite.DSA_BLOCK_TABLE, filler_dst, filler_src)
        assert len(pack.h2d) == 1
        device_copy.copy(CopySite.ATTN_KV_LENS, kv_lens_cuda, kv_lens)
        copier.flush()
        torch.cuda.synchronize()
        overflow_result = kv_lens_cuda.clone()

    assert torch.equal(fitting_result.cpu(), kv_lens)
    assert torch.equal(overflow_result, fitting_result)
    assert eager_copy_srcs == [prefer_pinned()]
    if prefer_pinned():
        assert pin_calls == [(num_seqs,)]
    else:
        assert pin_calls == []


def test_pool_copy_buffers_evicted_deterministically_without_cyclic_gc(monkeypatch):
    """Selective retirement drops only the retired graph's records, pool release evicts records
    and clamp marks inside ``release_guard()``, and refcounting frees tensors with GC disabled."""
    import gc
    import weakref

    from tensorrt_llm._torch import memory_buffer_utils
    from tensorrt_llm._torch.memory_buffer_utils import BufferBlock, Buffers
    from tensorrt_llm._torch.pyexecutor import cuda_graph_runner as cgr_mod
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
    from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, DeviceCopier

    pool = Buffers()
    raw_a = torch.empty(4096, dtype=torch.uint8, device=DEV)
    raw_b = torch.empty(4096, dtype=torch.uint8, device=DEV)
    pool.buffers["dsa_offsets_a"] = [BufferBlock(buffer=raw_a, is_reserved=True, pool_id=(1, 1))]
    pool.buffers["dsa_offsets_b"] = [BufferBlock(buffer=raw_b, is_reserved=True, pool_id=(2, 2))]
    buf_a = Buffers._view_as(raw_a, [4, 16], torch.int32)
    buf_b = Buffers._view_as(raw_b, [4, 16], torch.int32)
    ptr_a = raw_a.untyped_storage().data_ptr()
    ptr_b = raw_b.untyped_storage().data_ptr()
    del raw_a, raw_b

    md_a = _meta()
    md_a.cuda_graph_buffers = pool
    md_a.indexer_k_cache_block_offsets = buf_a
    md_b = _meta()
    md_b.cuda_graph_buffers = pool
    md_b.indexer_k_cache_block_offsets = buf_b

    plan = CopyPlan(merge={CopySite.DSA_INDEXER_BLOCK_OFFSETS}, parallel_scatter=True)
    copier = DeviceCopier(plan, DEV)
    with device_copy.active(copier):
        copier.begin()
        md_a._copy_clamped_rows(
            CopySite.DSA_INDEXER_BLOCK_OFFSETS,
            buf_a,
            torch.arange(32, dtype=torch.int32).view(2, 16),
            2,
        )
        md_b._copy_clamped_rows(
            CopySite.DSA_INDEXER_BLOCK_OFFSETS,
            buf_b,
            torch.arange(32, dtype=torch.int32).view(2, 16),
            2,
        )
        copier.flush()
        torch.cuda.synchronize()

    state = md_a._get_copy_state(create=False)
    assert state is not None
    assert len(state.copies) == 2
    assert (ptr_a, torch.int32) in state._clamped_prefixes
    assert (ptr_b, torch.int32) in state._clamped_prefixes

    rec_a_ref = weakref.ref(state.copies._get(buf_a, CopySite.DSA_INDEXER_BLOCK_OFFSETS))
    rec_b_ref = weakref.ref(state.copies._get(buf_b, CopySite.DSA_INDEXER_BLOCK_OFFSETS))
    buf_a_ref = weakref.ref(buf_a)
    buf_b_ref = weakref.ref(buf_b)
    del buf_a, buf_b

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        # Selective retirement of graph A drops only A's record while keeping graph B live,
        # and stub attn_metadata objects without forget_copy_records() do not raise.
        CUDAGraphRunner._drop_retired_block_offset_copies(
            {("a",): {"attn_metadata": md_a}, ("stub",): {"attn_metadata": SimpleNamespace()}}
        )
        assert rec_a_ref() is None
        assert rec_b_ref() is not None
        assert len(state.copies) == 1
        # Dropping md_a and releasing pool (1, 1) frees buf_a without cyclic GC.
        del md_a

        # Pool release evicts remaining copy records and clamp marks inside release_guard().
        guard_depth = [0]
        seen_depths = []
        orig_release_guard = memory_buffer_utils.release_guard

        from contextlib import contextmanager

        @contextmanager
        def _tracking_guard():
            guard_depth[0] += 1
            try:
                with orig_release_guard():
                    yield
            finally:
                guard_depth[0] -= 1

        pool.register_release_hook(lambda _ptrs: seen_depths.append(guard_depth[0]))
        monkeypatch.setattr(memory_buffer_utils, "release_guard", _tracking_guard)
        pool.clear_for_pool((1, 1))
        assert (ptr_a, torch.int32) not in state._clamped_prefixes
        assert (ptr_b, torch.int32) in state._clamped_prefixes
        assert buf_a_ref() is None
        assert seen_depths == [1]

        del md_b
        pool.clear_all()
        assert rec_b_ref() is None
        assert buf_b_ref() is None
        assert len(state.copies) == 0
        assert len(state._clamped_prefixes) == 0
        assert seen_depths == [1, 1]

        # Buffers.get_buffer() replacing an unreserved block with a larger allocation must
        # also notify release hooks inside release_guard() and evict its cache + clamp state.
        small_unres = pool.get_buffer((2, 8), torch.int32, "growable", reserve_buffer=False)
        small_ptr = small_unres.untyped_storage().data_ptr()
        md_grow = _meta()
        md_grow.cuda_graph_buffers = pool
        with device_copy.active(copier):
            copier.begin()
            md_grow._copy_clamped_rows(
                CopySite.DSA_INDEXER_BLOCK_OFFSETS,
                small_unres,
                torch.ones((2, 8), dtype=torch.int32),
                2,
            )
            copier.flush()
            torch.cuda.synchronize()
        assert len(state.copies) == 1
        assert (small_ptr, torch.int32) in state._clamped_prefixes
        small_ref = weakref.ref(small_unres)
        del small_unres, md_grow
        _larger = pool.get_buffer((4, 8), torch.int32, "growable", reserve_buffer=False)
        assert len(state.copies) == 0
        assert (small_ptr, torch.int32) not in state._clamped_prefixes
        assert small_ref() is None
        assert seen_depths == [1, 1, 1]
        del _larger
        pool.clear_all()

        # retire_graphs() must drop the final graph_metadata reference inside release_guard().
        retire_guard_depth = [0]
        destroyed_depth = []

        @contextmanager
        def _retire_guard():
            retire_guard_depth[0] += 1
            try:
                yield
            finally:
                retire_guard_depth[0] -= 1

        class _GuardSentinel:
            def __del__(self):
                destroyed_depth.append(retire_guard_depth[0])

        monkeypatch.setattr(cgr_mod, "release_guard", _retire_guard)
        runner = object.__new__(CUDAGraphRunner)
        runner.memory_pool = None
        runner.graphs = {"k": SimpleNamespace(reset=lambda: None)}
        runner.graph_outputs = {"k": None}
        runner.graph_metadata = {"k": {"attn_metadata": SimpleNamespace(), "s": _GuardSentinel()}}
        runner._step_input_prologue_keys = {}
        runner._prologue_copiers = {}
        runner._hostfunc_graph_keys = set()
        runner._adp_replay_key = None
        runner.forward_scratch_buffers = Buffers()
        runner.retire_graphs(lambda k: k == "k")
        assert destroyed_depth == [1]
    finally:
        if was_enabled:
            gc.enable()


def test_clamped_buffer_tracks_high_water_and_reclamps_after_check_mode_discard(monkeypatch):
    """Growing a dense prefix view clamps the newly exposed tail, strided/offset views do not
    pollute prefix watermarks, and CHECK_MODE discard clears clamp marks on backing storage."""
    from tensorrt_llm._torch.memory_buffer_utils import BufferBlock, Buffers
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, DeviceCopier

    pool = Buffers()
    raw = torch.full((4096,), 0xFF, dtype=torch.uint8, device=DEV)
    pool.buffers["shared"] = [BufferBlock(buffer=raw, is_reserved=True, pool_id=(1, 1))]
    small_view = Buffers._view_as(raw, [2, 8], torch.int32)
    large_view = Buffers._view_as(raw, [4, 8], torch.int32)
    assert small_view.data_ptr() == large_view.data_ptr()

    md = _meta()
    md.cuda_graph_buffers = pool
    plan = CopyPlan(
        merge={CopySite.DSA_INDEXER_BLOCK_OFFSETS, CopySite.DSA_BLOCK_TABLE_EXPANDED},
        parallel_scatter=True,
    )
    copier = DeviceCopier(plan, DEV)
    with device_copy.active(copier):
        copier.begin()
        md._copy_clamped_rows(
            CopySite.DSA_BLOCK_TABLE_EXPANDED,
            small_view,
            torch.arange(8, dtype=torch.int32).view(1, 8),
            1,
        )
        copier.flush()
        torch.cuda.synchronize()
    # Rows 0..1 were clamped; rows 2..3 still hold negative (-1) bytes from raw.
    assert (small_view >= 0).all()
    assert (large_view[2:] < 0).all()

    # Expanding to large_view must clamp the newly exposed tail rows 2..3.
    with device_copy.active(copier):
        copier.begin()
        md._copy_clamped_rows(
            CopySite.DSA_BLOCK_TABLE_EXPANDED,
            large_view,
            torch.arange(8, dtype=torch.int32).view(1, 8),
            1,
        )
        copier.flush()
        torch.cuda.synchronize()
    assert (large_view >= 0).all()

    # Strided non-contiguous and contiguous nonzero-offset views must clamp directly
    # without recording a dense-prefix watermark that would mask negative elements.
    strided_backing = torch.full((4, 8), -1, dtype=torch.int32, device=DEV)
    state = md._get_copy_state(create=True)
    state.clamp_once(strided_backing[:, :4])
    assert (strided_backing[:, :4] == 0).all()
    assert (strided_backing[:, 4:] == -1).all()
    state.clamp_once(strided_backing)
    assert (strided_backing == 0).all()

    offset_backing = torch.full((32,), -1, dtype=torch.int32, device=DEV)
    state.clamp_once(offset_backing[8:16])
    assert (offset_backing[:8] == -1).all()
    assert (offset_backing[8:16] == 0).all()
    assert (offset_backing[16:] == -1).all()
    # Clamping [:8] directly exposes a false 8-element prefix watermark if
    # storage_offset() != 0 were erroneously recorded as a dense prefix.
    state.clamp_once(offset_backing[:8])
    assert (offset_backing[:8] == 0).all()
    assert (offset_backing[16:] == -1).all()
    state.clamp_once(offset_backing)
    assert (offset_backing == 0).all()

    # Under CHECK_MODE, discarding a staged upload leaves 0xA5A5A5A5 (negative int32) poison;
    # on_drop invalidates the backing storage's clamp marker so the next step re-clamps.
    monkeypatch.setattr(device_copy, "CHECK_MODE", True)
    check_copier = DeviceCopier(plan, DEV)
    assert check_copier.check is True
    idx_buf = torch.zeros((4, 8), dtype=torch.int32, device=DEV)
    with device_copy.active(check_copier):
        check_copier.begin()
        md._copy_clamped_rows(
            CopySite.DSA_INDEXER_BLOCK_OFFSETS,
            idx_buf,
            torch.ones((3, 8), dtype=torch.int32),
            3,
        )
        check_copier.discard()
        torch.cuda.synchronize()
    assert (idx_buf[:3] < 0).all()

    with device_copy.active(check_copier):
        check_copier.begin()
        md._copy_clamped_rows(
            CopySite.DSA_INDEXER_BLOCK_OFFSETS,
            idx_buf,
            torch.full((1, 8), 5, dtype=torch.int32),
            1,
        )
        check_copier.flush()
        torch.cuda.synchronize()
    assert (idx_buf[0] == 5).all()
    assert (idx_buf[1:] >= 0).all()

    pool.clear_all()
    state = md._get_copy_state(create=False)
    assert state is not None
    assert len(state.copies) == 0
    assert len(state._clamped_prefixes) == 0


def test_decode_graph_scope_gates_scheduler_metadata_deferral(monkeypatch):
    """DeepGEMM schedule deferral requires the runner scope, CUDA-graph decode, and staged
    ``kv_lens``; direct prepare() callers, non-graph steps, and non-merged plans stay eager."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import indexer as indexer_mod
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, DeviceCopier

    md = _meta()
    md.is_cuda_graph = True
    md._num_contexts = 0
    md._num_generations = 2
    md.enable_helix = False
    md._helix_spec_tokens_valid = False
    md.enable_ragged_verification = False
    md.ragged_verify_lens = None
    md.use_expanded_buffers_for_mtp = False
    md._indexer_compress_ratio = 1
    md.num_sms = 8
    md.kv_lens_cuda_runtime = torch.tensor([16, 24], dtype=torch.int32, device=DEV)
    md.scheduler_metadata_buffer = torch.zeros((9, 2), dtype=torch.int32, device=DEV)
    md.update_indexer_kv_lens_2d = lambda lens: lens.view(-1, 1)

    builds = []
    monkeypatch.setattr(
        indexer_mod,
        "get_paged_mqa_logits_metadata",
        lambda lens_2d, block_kv, num_sms: (
            builds.append(lens_2d.tolist())
            or torch.zeros((num_sms + 1, 2), dtype=torch.int32, device=DEV)
        ),
    )

    assert not md._defers_scheduler_metadata_to_refresh()

    # Even Helix speculative metadata must NOT defer outside defer_cuda_graph_decode_outputs().
    md.enable_helix = True
    md._helix_spec_tokens_valid = True
    assert not md._defers_scheduler_metadata_to_refresh()
    md.enable_helix = False
    md._helix_spec_tokens_valid = False

    merged_copier = DeviceCopier(
        CopyPlan(merge={CopySite.ATTN_KV_LENS}, parallel_scatter=True), DEV
    )
    unmerged_copier = DeviceCopier(
        CopyPlan(merge={CopySite.DSA_BLOCK_TABLE}, parallel_scatter=True), DEV
    )
    with md.defer_cuda_graph_decode_outputs():
        assert md._defers_scheduler_metadata_to_refresh()
        with device_copy.active(merged_copier):
            merged_copier.begin()
            indexer_mod.Indexer.prepare_scheduler_metadata(md)
            assert md.indexer_schedule_stale is True
            assert builds == []
            merged_copier.flush()

        # When ATTN_KV_LENS is not merged, prepare_scheduler_metadata stays eager.
        with device_copy.active(unmerged_copier):
            unmerged_copier.begin()
            indexer_mod.Indexer.prepare_scheduler_metadata(md)
            assert md.indexer_schedule_stale is False
            assert len(builds) == 1
            unmerged_copier.flush()

        md.is_cuda_graph = False
        assert not md._defers_scheduler_metadata_to_refresh()
        md.is_cuda_graph = True
        md._num_contexts = 1
        assert not md._defers_scheduler_metadata_to_refresh()
        md._num_contexts = 0
        md._indexer_compress_ratio = 2
        assert not md._defers_scheduler_metadata_to_refresh()
        md._indexer_compress_ratio = 1

    assert not md._defers_scheduler_metadata_to_refresh()


def test_prepare_for_indexer_k_cache_allocates_zero_copy_state_when_not_merged():
    """Prefill or non-merged steps must allocate no DSA copy state or clamp bookkeeping."""
    from tensorrt_llm._torch.memory_buffer_utils import Buffers
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, DeviceCopier

    pool = Buffers()
    md = _block_offset_meta(2, 4, 8, seed=0)
    md.cuda_graph_buffers = pool
    md._num_contexts = 1
    md._num_generations = 1
    plan = CopyPlan(merge={CopySite.DSA_BLOCK_TABLE}, parallel_scatter=True)
    copier = DeviceCopier(plan, DEV)
    with device_copy.active(copier):
        # Pack is closed (prefill / eager step): merges_now(...) is False.
        md.prepare_for_indexer_k_cache()
        torch.cuda.synchronize()
    assert getattr(pool, "_dsa_copy_state", None) is None
    assert getattr(md, "_dsa_copy_state", None) is None
    rings = list(getattr(pool, "_dsa_staging_rings", {}).values())
    assert rings and any(r.allocated_bytes() > 0 for r in rings)
    pool.clear_all()
    assert getattr(pool, "_dsa_staging_rings", {}) == {}
    assert all(r.allocated_bytes() == 0 for r in rings)
    assert getattr(pool, "_dsa_copy_state", None) is None
    assert getattr(md, "_dsa_copy_state", None) is None


def test_draft_snapshot_paths_barrier_before_clamp_and_forget_draft_buffers():
    """Draft snapshot copies flush before clamping when merged, keep draft block_table eager,
    and forget_copy_records() evicts cached records for draft_* buffers as well."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSACopySite
    from tensorrt_llm._torch.memory_buffer_utils import Buffers
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, DeviceCopier

    pool = Buffers()
    md = _block_offset_meta(2, 4, 8, seed=1)
    md.cuda_graph_buffers = pool
    md._snapshot_draft_host_copies = True
    pool_indices = torch.tensor(
        [[10, -1, 11, -1, -1, -1], [20, 21, -1, -1, -1, -1]], dtype=torch.int32
    )
    md.kv_cache_manager.get_pool_block_indices = lambda *a, **k: pool_indices
    md.kv_cache_manager.tokens_per_block = 4
    md.kv_cache_manager.indexer_k_cache_page_scale = 1
    md.kv_cache_params = SimpleNamespace(num_cached_tokens_per_seq=[8, 8])
    md.indexer_k_cache_block_offsets.zero_()
    md.block_table.zero_()
    md.block_table_expanded = torch.zeros((4, 8), dtype=torch.int32, device=DEV)
    md.host_block_table_expanded = torch.zeros((4, 8), dtype=torch.int32)
    md.use_expanded_buffers_for_mtp = True
    md.num_draft_tokens = 1
    md.enable_ragged_verification = False

    plan = CopyPlan(
        merge={
            CopySite.DSA_BLOCK_TABLE,
            DSACopySite.DRAFT_INDEXER_BLOCK_OFFSETS,
            DSACopySite.DRAFT_EXPANDED_BLOCK_TABLE,
        },
        parallel_scatter=True,
    )
    copier = DeviceCopier(plan, DEV)
    with device_copy.active(copier):
        copier.begin()
        md.prepare_for_indexer_k_cache()
        # Draft prepare_block_table stays eager (no DSA_BLOCK_TABLE staged in pack),
        # while DRAFT_INDEXER_BLOCK_OFFSETS flushed via barrier() BEFORE clamp_(min=0).
        assert len(copier._pack.h2d) == 0
        copier.flush()
        torch.cuda.synchronize()
    assert (md.indexer_k_cache_block_offsets >= 0).all()
    assert int(md.indexer_k_cache_block_offsets[0, 0].item()) == 10
    assert int(md.block_table[0, 0].item()) == 10
    assert int(md.block_table[0, 1].item()) == -1
    assert getattr(pool, "_dsa_copy_state", None) is None

    with device_copy.active(copier):
        copier.begin()
        md._refresh_expanded_block_table(repeat_factor=2)
        assert len(copier._pack.h2d) == 0
        copier.flush()
        torch.cuda.synchronize()
    assert (md.block_table_expanded >= 0).all()
    assert int(md.block_table_expanded[0, 0].item()) == 10

    # forget_copy_records() must evict cached records attached to draft_* attributes too.
    draft_buf = torch.zeros((2, 8), dtype=torch.int32, device=DEV)
    md.draft_block_table = draft_buf
    state = md._get_copy_state(create=True)
    with device_copy.active(copier):
        copier.begin()
        state.copies.update(
            draft_buf,
            CopySite.DSA_BLOCK_TABLE,
            torch.ones((2, 8), dtype=torch.int32),
            view=draft_buf,
        )
        copier.flush()
        torch.cuda.synchronize()
    assert state.copies.has_valid_record(draft_buf, CopySite.DSA_BLOCK_TABLE)
    md.forget_copy_records()
    assert not state.copies.has_valid_record(draft_buf, CopySite.DSA_BLOCK_TABLE)


def test_non_helix_decode_graph_defers_and_rebuilds_scheduler_metadata(monkeypatch):
    """Non-Helix decode CUDA graph defers DeepGEMM schedule build and rebuilds it on replay."""
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("DeepGEMM paged MQA logits schedule requires SM90+")
    deep_gemm = None
    try:
        from tensorrt_llm import deep_gemm
    except ModuleNotFoundError:
        pass
    if deep_gemm is None or getattr(deep_gemm, "get_paged_mqa_logits_metadata", None) is None:
        pytest.skip("DeepGEMM not available")

    from tensorrt_llm._torch.attention.backends.sparse.dsa import indexer as indexer_mod
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopySite

    num_gen = 2
    max_draft_tokens = 3
    tokens_per_seq = 1 + max_draft_tokens
    num_tokens = num_gen * tokens_per_seq
    tokens_per_block = 64
    num_sms = deep_gemm.get_num_sms()
    step_kv_lens = (
        torch.tensor([128, 256], dtype=torch.int32),
        torch.tensor([192, 320], dtype=torch.int32),
    )

    def _build_md():
        md = _meta()
        md.is_cuda_graph = True
        md._num_contexts = 0
        md._num_generations = num_gen
        md._num_ctx_tokens = 0
        md._num_tokens = num_tokens
        md._seq_lens = torch.full((num_gen,), tokens_per_seq, dtype=torch.int32)
        md._seq_lens_kv = None
        md._seq_lens_kv_cuda = None
        md.max_draft_tokens = max_draft_tokens
        md.runtime_tokens_per_gen_step = tokens_per_seq
        md.enable_helix = False
        md._helix_spec_tokens_valid = False
        md.enable_ragged_verification = False
        md.ragged_verify_lens = None
        md.use_expanded_buffers_for_mtp = False
        md.expand_for_dsl = False
        md.dsl_kernel_atoms = 1
        md.dsl_expand_factor = 1
        md.needs_gvr_prior = False
        md.skip_indexer_for_ctx_reqs = False
        md.skip_indexer_for_gen_reqs = False
        md.enable_flash_mla = False
        md.locality_domain_cute_dsl_mla_split_plans = None
        md.locality_domain_enabled = False
        md.mixed_precision_staging = None
        md._group_remap_batched = {}
        md.use_cute_dsl_topk = False
        md.enable_gvr_topk = False
        md.enable_indexer_skip = False
        md._indexer_compress_ratio = 1
        md.num_sms = num_sms
        md.num_sparse_topk = 64
        md.sparse_metadata_params = SimpleNamespace(
            use_cute_dsl_paged_mqa_logits=False,
            mtp_index_share=False,
        )
        md.kv_cache_manager = SimpleNamespace(
            tokens_per_block=tokens_per_block,
            index_head_dim=128,
            use_fp4=False,
            indexer_k_cache_block_size=tokens_per_block,
            get_indexer_k_cache_pool_data=lambda: None,
        )
        md._tokens_per_block = tokens_per_block
        md.indexer_quant_block_size = 128
        md.use_fp8_ds_mla = False
        md.mapping = SimpleNamespace(cp_size=1, cp_rank=0)
        md.kv_lens_cuda = torch.tensor([64, 64], dtype=torch.int32, device=DEV)
        md.kv_lens_cuda_runtime = md.kv_lens_cuda[:num_gen]
        md.kv_lens_cuda_2d = torch.zeros((num_gen, tokens_per_seq), dtype=torch.int32, device=DEV)
        md.gen_kv_lens_range = torch.arange(tokens_per_seq, dtype=torch.int32, device=DEV)
        md._seq_lens_cuda = torch.full((num_gen,), tokens_per_seq, dtype=torch.int32, device=DEV)
        md.scheduler_metadata_buffer = torch.zeros((num_sms + 1, 2), dtype=torch.int32, device=DEV)
        md.scheduler_metadata_buffer_full_next_n = torch.zeros(
            (num_sms + 1, 2), dtype=torch.int32, device=DEV
        )
        md.gen_kv_indptr = torch.zeros(num_gen + 1, dtype=torch.int64, device=DEV)
        md.gen_cached_token_indptr = torch.zeros(num_gen + 1, dtype=torch.int64, device=DEV)
        md.req_idx_per_token = torch.zeros(num_tokens, dtype=torch.int32, device=DEV)
        md.slot_mapping_fp8 = torch.zeros(num_tokens, dtype=torch.int64, device=DEV)
        md.slot_mapping_scale = torch.zeros(num_tokens, dtype=torch.int64, device=DEV)
        md.indexer_k_cache_block_offsets = torch.arange(
            num_gen * 16, dtype=torch.int32, device=DEV
        ).view(num_gen, 16)
        return md

    def _snapshot(md):
        return {
            "kv_lens": md.kv_lens_cuda[:num_gen].clone(),
            "kv_lens_2d": md.kv_lens_cuda_2d[:num_gen, :tokens_per_seq].clone(),
            "sched": md.scheduler_metadata_buffer.clone(),
            "sched_full_next_n": md.scheduler_metadata_buffer_full_next_n.clone(),
        }

    orig_dg_meta = indexer_mod.get_paged_mqa_logits_metadata
    prepare_calls = [0]

    def _counting_dg_meta(*args, **kwargs):
        prepare_calls[0] += 1
        return orig_dg_meta(*args, **kwargs)

    monkeypatch.setattr(indexer_mod, "get_paged_mqa_logits_metadata", _counting_dg_meta)

    plan = _plan(extra_merge=(CopySite.ATTN_KV_LENS,))
    results = {}

    for staged in (False, True):
        md = _build_md()
        graph = None
        copier = None
        if staged:
            monkeypatch.setattr(device_copy, "CHECK_MODE", True)
            copier = device_copy.DeviceCopier(plan, torch.device(DEV))
            capture_stream = torch.cuda.Stream()
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                md.on_update_kv_lens()
            capture_stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                md.on_update_kv_lens()
            torch.cuda.synchronize()
            # Poison schedules before step 1 so warmup cannot hide a skipped rebuild.
            md.scheduler_metadata_buffer.fill_(-1)
            md.scheduler_metadata_buffer_full_next_n.fill_(-1)
            md.kv_lens_cuda_2d.fill_(-1)

        step_snaps = []
        for kv_lens in step_kv_lens:
            prepare_calls[0] = 0
            if staged:
                assert copier is not None and graph is not None
                with device_copy.active(copier):
                    copier.begin()
                    try:
                        device_copy.copy(
                            CopySite.ATTN_KV_LENS,
                            md.kv_lens_cuda_runtime[:num_gen],
                            kv_lens,
                        )
                        with md.defer_cuda_graph_decode_outputs():
                            indexer_mod.Indexer.prepare_scheduler_metadata(md)
                        assert md.indexer_schedule_stale is True
                        assert prepare_calls[0] == 0
                        assert CopySite.ATTN_KV_LENS in copier.pending_sites(
                            md.kv_lens_cuda_runtime[:num_gen]
                        )
                        copier.flush()
                    except Exception:
                        copier.discard()
                        raise
                torch.cuda.synchronize()
                graph.replay()
            else:
                md.kv_lens_cuda_runtime[:num_gen].copy_(kv_lens, non_blocking=True)
                indexer_mod.Indexer.prepare_scheduler_metadata(md)
                assert md.indexer_schedule_stale is False
                assert prepare_calls[0] > 0
                md.on_update_kv_lens()
            torch.cuda.synchronize()
            step_snaps.append(_snapshot(md))
        results[staged] = step_snaps

    block_kv = indexer_mod._DG_SCHEDULE_BLOCK_KV
    for step_idx, exp_lens in enumerate(step_kv_lens):
        eager_snap = results[False][step_idx]
        staged_snap = results[True][step_idx]
        assert staged_snap["kv_lens"].tolist() == exp_lens.tolist()
        for key in eager_snap:
            assert torch.equal(eager_snap[key], staged_snap[key]), (step_idx, key)

        exp_dev = exp_lens.to(device=DEV)
        ref_sched = orig_dg_meta(exp_dev.view(-1, 1), block_kv, num_sms)
        ref_2d = exp_dev.unsqueeze(-1).expand(-1, tokens_per_seq).contiguous()
        ref_sched_full = orig_dg_meta(ref_2d, block_kv, num_sms)
        assert torch.equal(staged_snap["kv_lens_2d"], ref_2d), (step_idx, "ref_2d")
        assert torch.equal(staged_snap["sched"], ref_sched), (step_idx, "ref_sched")
        assert torch.equal(staged_snap["sched_full_next_n"], ref_sched_full), (
            step_idx,
            "ref_sched_full",
        )


def test_production_graph_metadata_lifecycle_and_draft_cleanup():
    """Production ``create_cuda_graph_metadata`` lifecycle evicts target and draft records without GC."""
    import gc
    import weakref

    from tensorrt_llm._torch.attention.backends.interface import KVCacheParams
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManager
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata,
    )
    from tensorrt_llm._torch.memory_buffer_utils import Buffers, release_guard
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, DeviceCopier
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    batch_size = 2
    max_seq_len = 256
    tokens_per_block = 64
    head_dim = 128
    kv_lens = [128, 192]
    sparse_config = DeepSeekSparseAttentionConfig(
        index_n_heads=32,
        index_head_dim=head_dim,
        index_topk=2048,
        indexer_k_dtype="fp8",
        skip_indexer_for_short_seqs=False,
        index_share_for_mtp_iteration=False,
        use_cute_dsl_paged_mqa_logits=False,
    )
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    kv_cache_manager = DSACacheManager(
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False, max_tokens=max_seq_len * batch_size
        ),
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=1,
        num_kv_heads=1,
        head_dim=head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=max_seq_len,
        max_batch_size=batch_size,
        mapping=mapping,
        dtype=DataType.HALF,
        sparse_attention_config=sparse_config,
    )
    pool = Buffers()
    copier = DeviceCopier(_plan(), torch.device(DEV))
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        request_ids = list(range(batch_size))
        kv_cache_manager.add_dummy_requests(
            request_ids=request_ids, token_nums=kv_lens, is_gen=False
        )
        cached = [kv_len - 1 for kv_len in kv_lens]
        base_md = DSAtrtllmAttentionMetadata(
            seq_lens=torch.ones(batch_size, dtype=torch.int),
            request_ids=request_ids,
            max_num_requests=batch_size,
            num_contexts=0,
            prompt_lens=cached,
            max_num_tokens=batch_size * 2,
            kv_cache_manager=kv_cache_manager,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=cached),
            mapping=mapping,
            sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
        )
        graph_md = base_md.create_cuda_graph_metadata(
            max_batch_size=batch_size,
            max_draft_tokens=1,
            buffers=pool,
        )
        graph_md.request_ids = request_ids
        graph_md.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=cached)

        with device_copy.active(copier):
            copier.begin()
            graph_md.prepare_for_indexer_k_cache()
            copier.flush()
            torch.cuda.synchronize()

        state = graph_md._get_copy_state(create=False)
        assert state is not None
        assert state.copies.has_valid_record(
            graph_md.indexer_k_cache_block_offsets,
            CopySite.DSA_INDEXER_BLOCK_OFFSETS,
        )

        # Attach a dedicated draft buffer, swap in and restore via production helpers,
        # and verify selective forget_copy_records() releases both record and tensor refs.
        draft_buf = torch.zeros_like(graph_md.block_table)
        graph_md.draft_block_table = draft_buf
        graph_md.swap_for_draft("block_table", graph_md.draft_block_table)
        with device_copy.active(copier):
            copier.begin()
            state.copies.update(
                graph_md.block_table,
                CopySite.DSA_BLOCK_TABLE,
                torch.ones(graph_md.block_table.shape, dtype=torch.int32),
                view=graph_md.block_table,
            )
            copier.flush()
            torch.cuda.synchronize()
        graph_md.restore_draft_swaps()
        assert state.copies.has_valid_record(draft_buf, CopySite.DSA_BLOCK_TABLE)

        # A second graph metadata with a distinct batch size on the same shared pool retains
        # its own block_table_expanded record when graph_md retires selectively.
        base_md_b = DSAtrtllmAttentionMetadata(
            seq_lens=torch.ones(1, dtype=torch.int),
            request_ids=request_ids[:1],
            max_num_requests=1,
            num_contexts=0,
            prompt_lens=cached[:1],
            max_num_tokens=2,
            kv_cache_manager=kv_cache_manager,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=cached[:1]),
            mapping=mapping,
            sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
        )
        graph_md_b = base_md_b.create_cuda_graph_metadata(
            max_batch_size=1,
            max_draft_tokens=1,
            buffers=pool,
        )
        assert graph_md_b.block_table_expanded.shape != graph_md.block_table_expanded.shape
        with device_copy.active(copier):
            copier.begin()
            state.copies.update(
                graph_md_b.block_table_expanded,
                CopySite.DSA_BLOCK_TABLE_EXPANDED,
                torch.ones(graph_md_b.block_table_expanded.shape, dtype=torch.int32),
                view=graph_md_b.block_table_expanded,
            )
            copier.flush()
            torch.cuda.synchronize()
        assert state.copies.has_valid_record(
            graph_md_b.block_table_expanded, CopySite.DSA_BLOCK_TABLE_EXPANDED
        )

        draft_ref = weakref.ref(draft_buf)
        target_offsets_ref = weakref.ref(graph_md.indexer_k_cache_block_offsets)
        del draft_buf
        with release_guard():
            graph_md.forget_copy_records()
            assert not state.copies.has_valid_record(
                graph_md.indexer_k_cache_block_offsets,
                CopySite.DSA_INDEXER_BLOCK_OFFSETS,
            )
            assert not state.copies.has_valid_record(
                graph_md.draft_block_table,
                CopySite.DSA_BLOCK_TABLE,
            )
            assert state.copies.has_valid_record(
                graph_md_b.block_table_expanded, CopySite.DSA_BLOCK_TABLE_EXPANDED
            )
            graph_md.draft_block_table = None
        assert draft_ref() is None

        # Retire the pool and metadata; weakref on target offsets must clear without cyclic GC.
        del graph_md
        del graph_md_b
        del base_md
        del base_md_b
        pool.clear_all()
        assert len(state.copies) == 0
        del state
        assert target_offsets_ref() is None
    finally:
        if gc_was_enabled:
            gc.enable()
        kv_cache_manager.shutdown()
