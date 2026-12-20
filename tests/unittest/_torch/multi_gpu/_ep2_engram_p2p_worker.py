# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Worker implementation for test_ep2_engram_p2p_and_adp_v256 (isolated from cloudpickle by-value)."""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41Engram
from tensorrt_llm._torch.modules.engram import EngramConfig, adp_exchange
from tensorrt_llm.mapping import Mapping


def run_ep2_p2p_and_adp_v256_rank(_worker: int = 0) -> str | None:
    import os

    from tensorrt_llm._torch.distributed import allgather, ep2_ctx_p2p
    from tensorrt_llm._torch.modules.engram import ShardedFp8MultiHeadEmbedding

    rank = tensorrt_llm.mpi_rank()
    local_comm = MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED)
    local_rank = local_comm.Get_rank()
    local_comm.Free()

    # Check device availability collectively before any rank calls set_device or probes P2P.
    device_count = torch.cuda.device_count()
    local_skip = (
        None
        if device_count > local_rank
        else f"rank {rank} needs local device {local_rank}, only {device_count} visible"
    )
    skip_reasons = [r for r in MPI.COMM_WORLD.allgather(local_skip) if r is not None]
    if skip_reasons:
        return skip_reasons[0]

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    mapping = Mapping(
        world_size=2,
        rank=rank,
        tp_size=2,
        enable_attention_dp=True,
        gpus_per_node=max(2, device_count),
    )
    tp_group = list(getattr(mapping, "tp_group"))

    saved_env = os.environ.get("TRTLLM_ENGRAM_EP2_P2P")
    try:
        ep2_ctx_p2p.reset_ep2_p2p_state()

        # 1. Cross-rank config inconsistency assertion must raise RuntimeError at startup.
        os.environ["TRTLLM_ENGRAM_EP2_P2P"] = "1" if rank == 0 else "0"
        with pytest.raises(RuntimeError, match="Inconsistent TRTLLM_ENGRAM_EP2_P2P"):
            ep2_ctx_p2p.probe_ep2_p2p_capability(mapping)
        ep2_ctx_p2p.reset_ep2_p2p_state()

        # 2. Explicit disable via TRTLLM_ENGRAM_EP2_P2P=0 cleanly falls back to NCCL.
        os.environ["TRTLLM_ENGRAM_EP2_P2P"] = "0"
        assert ep2_ctx_p2p.probe_ep2_p2p_capability(mapping) is False
        sample = torch.arange(16, dtype=torch.int64, device=device).view(4, 4)
        assert (
            ep2_ctx_p2p.ep2_allgather_dim0_p2p(
                sample, mapping, [4, 4], "disabled_test", 1024 * 1024
            )
            is None
        )
        ep2_ctx_p2p.reset_ep2_p2p_state()

        # 3. Simulated single-rank hardware/SM103 unavailability fails closed on BOTH ranks.
        os.environ["TRTLLM_ENGRAM_EP2_P2P"] = "1"
        with patch.object(ep2_ctx_p2p, "_local_nvlink_p2p_capable", return_value=(rank == 0)):
            assert ep2_ctx_p2p.probe_ep2_p2p_capability(mapping) is False
        ep2_ctx_p2p.reset_ep2_p2p_state()

        # 3b. Single-rank peer-access RuntimeError must still join tp_allgather and fall back cleanly.
        from unittest.mock import Mock

        from tensorrt_llm import _ipc_utils
        from tensorrt_llm._torch.modules.engram import functional as engram_functional

        injected_calls = [0]

        def _fail_on_rank0(m):
            injected_calls[0] += 1
            if rank == 0:
                raise RuntimeError("simulated cudaDeviceCanAccessPeer failure")
            return True

        with (
            patch.object(engram_functional, "engram_sm103_supported", return_value=True),
            patch.object(mapping, "is_multi_node", return_value=False),
            patch.object(_ipc_utils, "can_access_peer", side_effect=_fail_on_rank0),
        ):
            probe_res = ep2_ctx_p2p.probe_ep2_p2p_capability(mapping)
        # Gather both probe verdict and injection call count across ranks before asserting.
        inj_state = MPI.COMM_WORLD.allgather((probe_res, injected_calls[0]))
        assert all(res is False and calls == 1 for res, calls in inj_state), inj_state
        ep2_ctx_p2p.reset_ep2_p2p_state()

        # 4. Determine SM103 + P2P hardware prerequisites independently of probe_ep2_p2p_capability
        #    so a probe regression on a supported GB300 target fails instead of passing silently.
        sm103_built = bool(getattr(torch.ops.trtllm, "engram_sm103_supported", lambda: False)())
        local_prereq_ok = sm103_built and ep2_ctx_p2p._local_nvlink_p2p_capable(mapping)
        all_prereqs_ok = all(MPI.COMM_WORLD.allgather(local_prereq_ok))
        capable = ep2_ctx_p2p.probe_ep2_p2p_capability(mapping)
        if not all_prereqs_ok:
            assert capable is False
            return "EP=2 SM103 NVLink P2P prerequisites unavailable on this cluster"
        assert capable is True, (
            "probe_ep2_p2p_capability returned False on supported SM103 NVLink GPUs"
        )

        # 4b. Verify DeepseekV41Model._precompute_engram deferred collective KV-quota latch.
        from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41Model

        recorded_allow: list[bool] = []
        stub_model = DeepseekV41Model.__new__(DeepseekV41Model)
        stub_model.model_config = SimpleNamespace(mapping=mapping)
        stub_model._engram_ep2_p2p_ready = True
        stub_model._engram_ep2_p2p_active = None
        stub_model._engram_ep2_p2p_zero_quota_probes = 0
        stub_model._engram_lookup_ctas = {1: 32}
        stub_model._use_engram_context_overlap = lambda _meta: True
        stub_engram = SimpleNamespace(
            precompute_lookup=lambda _h,
            _counts,
            max_ctas=None,
            allow_p2p=False,
            **_kw: recorded_allow.append(bool(allow_p2p))
        )
        stub_model.layers = {1: SimpleNamespace(engram=stub_engram)}
        dummy_h = torch.zeros((4, 24), dtype=torch.int64, device=device)

        def _meta_with_quota(quota_bytes: int | None):
            impl = (
                SimpleNamespace(get_quota=lambda _lvl: quota_bytes)
                if quota_bytes is not None
                else SimpleNamespace()
            )
            return SimpleNamespace(
                all_rank_num_tokens=[4, 4],
                kv_cache_manager=SimpleNamespace(impl=impl),
            )

        def _assert_quota_case(
            case_name: str,
            expected_active: bool | None,
            expected_allow: bool,
            prev_len: int,
        ) -> None:
            local_ok = (
                stub_model._engram_ep2_p2p_active is expected_active
                and len(recorded_allow) == prev_len + 1
                and recorded_allow[-1] is expected_allow
            )
            local_err = (
                None
                if local_ok
                else (
                    f"rank {rank} {case_name}: active={stub_model._engram_ep2_p2p_active}, "
                    f"len_delta={len(recorded_allow) - prev_len}, "
                    f"allow={recorded_allow[-1] if recorded_allow else None}"
                )
            )
            errs = [e for e in MPI.COMM_WORLD.allgather(local_err) if e is not None]
            assert not errs, errs

        # Case 0: missing get_quota on any rank immediately latches False on call 1.
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(
            1, dummy_h, torch.bfloat16, _meta_with_quota(None if rank == 0 else (20 << 30))
        )
        _assert_quota_case("missing_get_quota", False, False, prev_len)

        # Case A: rank 0 still in KV profiling (quota=0), rank 1 > 16 GiB -> stays undecided (None).
        stub_model._engram_ep2_p2p_active = None
        stub_model._engram_ep2_p2p_zero_quota_probes = 0
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(
            1, dummy_h, torch.bfloat16, _meta_with_quota(0 if rank == 0 else (20 << 30))
        )
        _assert_quota_case("profiling_zero_quota", None, False, prev_len)

        # Case B: rank 0 at exact 16 GiB threshold (not strictly >) -> both ranks latch False.
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(
            1, dummy_h, torch.bfloat16, _meta_with_quota((16 << 30) if rank == 0 else (20 << 30))
        )
        _assert_quota_case("exact_16g_threshold", False, False, prev_len)

        # Case C: both ranks strictly above 16 GiB -> both ranks latch True and cache decision.
        stub_model._engram_ep2_p2p_active = None
        stub_model._engram_ep2_p2p_zero_quota_probes = 0
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, _meta_with_quota((16 << 30) + 1))
        _assert_quota_case("above_16g_latch_true", True, True, prev_len)

        # Case D: cached latch stays True and must NOT call get_quota again.
        prev_len = len(recorded_allow)
        mock_get_quota = Mock(return_value=0)
        cached_meta = SimpleNamespace(
            all_rank_num_tokens=[4, 4],
            kv_cache_manager=SimpleNamespace(impl=SimpleNamespace(get_quota=mock_get_quota)),
        )
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, cached_meta)
        _assert_quota_case("cached_latch_true", True, True, prev_len)
        quota_calls = MPI.COMM_WORLD.allgather(mock_get_quota.call_count)
        assert quota_calls == [0, 0], f"cached path unexpectedly called get_quota: {quota_calls}"

        # Case E: terminal zero-quota transition on the same kv_cache_manager.impl (1st call stays
        # None, 2nd latches False, 3rd on the same impl does not call get_quota again).
        stub_model._engram_ep2_p2p_active = None
        stub_model._engram_ep2_p2p_checked_kv_impl = None
        stub_model._engram_ep2_p2p_zero_quota_probes = 0
        mock_zero_quota = Mock(return_value=(0 if rank == 0 else (20 << 30)))
        zero_impl = SimpleNamespace(get_quota=mock_zero_quota)
        zero_meta = SimpleNamespace(
            all_rank_num_tokens=[4, 4],
            kv_cache_manager=SimpleNamespace(impl=zero_impl),
        )
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, zero_meta)
        _assert_quota_case("terminal_zero_1st", None, False, prev_len)
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, zero_meta)
        _assert_quota_case("terminal_zero_2nd_latches_false", False, False, prev_len)
        prev_len = len(recorded_allow)
        mock_zero_quota.reset_mock()
        mock_zero_quota.return_value = 20 << 30
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, zero_meta)
        _assert_quota_case("terminal_zero_3rd_same_impl_cached_false", False, False, prev_len)
        post_zero_calls = MPI.COMM_WORLD.allgather(mock_zero_quota.call_count)
        assert post_zero_calls == [0, 0], (
            f"latched-False path unexpectedly called get_quota on same impl: {post_zero_calls}"
        )

        # Case F: PyExecutor memory-profiling (~4 GiB impl) -> final serving (>16 GiB new impl)
        # transition re-evaluates once when kv_cache_manager.impl changes and then caches True.
        stub_model._engram_ep2_p2p_active = None
        stub_model._engram_ep2_p2p_checked_kv_impl = None
        stub_model._engram_ep2_p2p_zero_quota_probes = 0
        prof_quota = Mock(return_value=(4 << 30))
        prof_meta = SimpleNamespace(
            all_rank_num_tokens=[4, 4],
            kv_cache_manager=SimpleNamespace(impl=SimpleNamespace(get_quota=prof_quota)),
        )
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, prof_meta)
        _assert_quota_case("profiling_4g_latches_false", False, False, prev_len)
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, prof_meta)
        _assert_quota_case("profiling_4g_cached_no_reprobe", False, False, prev_len)
        prof_calls = MPI.COMM_WORLD.allgather(prof_quota.call_count)
        assert prof_calls == [1, 1], f"expected 1 probe on profiling impl, got {prof_calls}"

        serve_quota = Mock(return_value=(150 << 30))
        serve_meta = SimpleNamespace(
            all_rank_num_tokens=[4, 4],
            kv_cache_manager=SimpleNamespace(impl=SimpleNamespace(get_quota=serve_quota)),
        )
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, serve_meta)
        _assert_quota_case("serving_150g_transitions_true", True, True, prev_len)
        prev_len = len(recorded_allow)
        stub_model._precompute_engram(1, dummy_h, torch.bfloat16, serve_meta)
        _assert_quota_case("serving_150g_cached_true", True, True, prev_len)
        serve_calls = MPI.COMM_WORLD.allgather(serve_quota.call_count)
        assert serve_calls == [1, 1], f"expected 1 probe on serving impl, got {serve_calls}"

        # 5. EP=2 NVLink-5 P2P AllGather vs NCCL allgather: 100% bitwise exact across shapes.
        ag_cases = [
            ([3000, 3000], 24),
            ([2500, 4100], 24),
            ([0, 3000], 24),
            ([3000, 0], 24),
        ]
        for step, (sizes, cols) in enumerate(ag_cases):
            gen = torch.Generator(device="cpu").manual_seed(100 + step * 10 + rank)
            local_t = torch.randint(
                0, 100000, (sizes[rank], cols), dtype=torch.int64, generator=gen
            ).to(device)
            expected = allgather(local_t, mapping, dim=0, sizes=sizes)
            actual = ep2_ctx_p2p.ep2_allgather_dim0_p2p(
                local_t, mapping, sizes, "engram_hash_ag_test", 16 * 1024 * 1024
            )
            if actual is None:
                ag_err = f"rank {rank}: EP2 P2P AllGather returned None for sizes={sizes}"
            elif not torch.equal(actual, expected):
                ag_err = f"rank {rank}: EP2 P2P AllGather mismatch for sizes={sizes}"
            else:
                ag_err = None
            ag_errs = [e for e in MPI.COMM_WORLD.allgather(ag_err) if e is not None]
            assert not ag_errs, ag_errs

        # 6. Fused EngramLookupDirectP2P vs packed lookup + NCCL alltoallv_tokens (MXFP4 & MXFP8)
        #    plus M476 multi-stream decoupled-epoch stress with distinct payloads per step.
        num_heads = 24
        dim = 256
        buckets = [64 + (h * 17) % 61 for h in range(num_heads)]
        total_tbl_rows = sum(buckets)
        for mxfp4 in (True, False):
            gen = torch.Generator().manual_seed(777 if mxfp4 else 778)
            if mxfp4:
                w = torch.randint(
                    0, 256, (total_tbl_rows, dim // 2), dtype=torch.uint8, generator=gen
                )
            else:
                w = (torch.randn(total_tbl_rows, dim, generator=gen) * 0.25).to(torch.float8_e4m3fn)
            sc = torch.randint(
                120, 134, (total_tbl_rows, dim // 32), dtype=torch.uint8, generator=gen
            )
            with torch.device(device):
                table = ShardedFp8MultiHeadEmbedding(
                    list_of_N=buckets,
                    D=dim,
                    block_size=32,
                    dtype=torch.bfloat16,
                    tp_size=2,
                    tp_rank=rank,
                    mxfp4=mxfp4,
                )
            table.load_weights([{"weight": w, "scale": sc.view(torch.float8_e8m0fnu)}])

            side_stream = torch.cuda.Stream(device=device)
            done_ev = torch.cuda.Event()
            patterns = [(2500, 3100), (0, 2600), (2600, 0), (2049, 2049)]
            for idx_step, (r0, r1) in enumerate(patterns):
                g_ids = torch.Generator().manual_seed(900 + idx_step)
                full_ids = torch.cat(
                    [
                        torch.randint(0, n, (r0 + r1, 1), dtype=torch.int64, generator=g_ids)
                        for n in buckets
                    ],
                    dim=1,
                ).to(device)
                # Reference: forward_packed + NCCL alltoallv_tokens
                packed_ref = table.empty_packed(r0 + r1, device)
                table.forward_packed(full_ids, None, out=packed_ref)
                expected_rows = torch.ops.trtllm.alltoallv_tokens(
                    packed_ref, [r0, r1], tp_group, rank
                )

                # Under test: fused direct P2P on side stream + decoupled wait/release
                main_stream = torch.cuda.current_stream()
                side_stream.wait_stream(main_stream)
                with torch.cuda.stream(side_stream):
                    info = ep2_ctx_p2p.ep2_engram_direct_lookup_launch(
                        table,
                        full_ids,
                        (r0, r1),
                        mapping,
                        max_ctas=32,
                        min_tokens=2048,
                        max_tokens=4096,
                    )
                    assert info is not None
                    done_ev.record()
                main_stream.wait_event(done_ev)
                actual_rows = ep2_ctx_p2p.ep2_engram_direct_wait(info, device, auto_ack=False)
                actual_copy = actual_rows.clone()
                ep2_ctx_p2p.ep2_engram_direct_release(info, device)
                torch.cuda.synchronize()
                dir_err: str | None = (
                    None
                    if torch.equal(actual_copy, expected_rows)
                    else f"rank {rank}: Direct P2P mismatch mxfp4={mxfp4} sizes={(r0, r1)}"
                )
                dir_errs = [e for e in MPI.COMM_WORLD.allgather(dir_err) if e is not None]
                assert not dir_errs, dir_errs

            # 64 rapid back-to-back steps using 5 distinct precomputed payloads
            # (coprime to both 2-slot buffer and 16-slot ready ring so stale reads cannot pass).
            if mxfp4:
                num_payloads = 5
                stress_ids_list: list[torch.Tensor] = []
                expected_stress_list: list[torch.Tensor] = []
                for p_idx in range(num_payloads):
                    g_ids = torch.Generator().manual_seed(1234 + p_idx * 97)
                    s_ids = torch.cat(
                        [
                            torch.randint(0, n, (4200, 1), dtype=torch.int64, generator=g_ids)
                            for n in buckets
                        ],
                        dim=1,
                    ).to(device)
                    packed_ref = table.empty_packed(4200, device)
                    table.forward_packed(s_ids, None, out=packed_ref)
                    exp_s = torch.ops.trtllm.alltoallv_tokens(
                        packed_ref, [2100, 2100], tp_group, rank
                    )
                    stress_ids_list.append(s_ids)
                    expected_stress_list.append(exp_s)
                torch.cuda.synchronize()

                for step in range(64):
                    p_idx = step % num_payloads
                    main_stream = torch.cuda.current_stream()
                    side_stream.wait_stream(main_stream)
                    with torch.cuda.stream(side_stream):
                        info = ep2_ctx_p2p.ep2_engram_direct_lookup_launch(
                            table,
                            stress_ids_list[p_idx],
                            (2100, 2100),
                            mapping,
                            max_ctas=32,
                            min_tokens=2048,
                            max_tokens=4096,
                        )
                        assert info is not None
                        done_ev.record()
                    main_stream.wait_event(done_ev)
                    got = ep2_ctx_p2p.ep2_engram_direct_wait(info, device, auto_ack=False)
                    if step in (0, 2, 15, 16, 17, 31, 32, 63):
                        snap = got.clone()
                    else:
                        snap = None
                    # Consume on side stream and release on side stream (exact production order).
                    side_stream.wait_stream(main_stream)
                    with torch.cuda.stream(side_stream):
                        ep2_ctx_p2p.ep2_engram_direct_release(info, device)
                    if snap is not None:
                        torch.cuda.synchronize()
                        st_err: str | None = (
                            None
                            if torch.equal(snap, expected_stress_list[p_idx])
                            else (
                                f"rank {rank}: direct-P2P slot-reuse stress mismatch "
                                f"step={step} payload={p_idx}"
                            )
                        )
                        st_errs = [e for e in MPI.COMM_WORLD.allgather(st_err) if e is not None]
                        assert not st_errs, st_errs
                torch.cuda.synchronize()

        # 6b. End-to-end DeepseekV41Engram.precompute_lookup() + project_lookup() with [0, 2049]
        #     across three distinct rounds verifying direct P2P staging, WKV parity, and slot reuse.
        engram_cfg = EngramConfig(
            max_ngram_size=4,
            n_head_per_ngram=num_heads // 3,
            n_embed_per_ngram=(num_heads // 3) * dim,
            layer_ids=[1],
            hidden_size=128,
            hc_mult=4,
            dtype=torch.bfloat16,
        )
        with torch.device(device):
            staged_engram = DeepseekV41Engram(
                1,
                engram_cfg,
                mapping=mapping,
                vocab_sizes_flat=buckets,
                stream=torch.cuda.Stream(device=device),
                table_mxfp4=True,
            )
        gen_w = torch.Generator().manual_seed(2028)
        w_tbl = torch.randint(
            0, 256, (total_tbl_rows, dim // 2), dtype=torch.uint8, generator=gen_w
        )
        s_tbl = torch.randint(
            120, 134, (total_tbl_rows, dim // 32), dtype=torch.uint8, generator=gen_w
        )
        staged_engram.multi_head_embedding.load_weights(
            [{"weight": w_tbl, "scale": s_tbl.view(torch.float8_e8m0fnu)}]
        )
        in_f = num_heads * dim
        out_f = (engram_cfg.hc_mult + 1) * engram_cfg.hidden_size
        w_kv = (torch.randn((out_f, in_f), generator=gen_w) * 0.1).to(torch.float8_e4m3fn)
        s_kv = torch.randint(
            122, 128, (out_f // 32, in_f // 32), dtype=torch.uint8, generator=gen_w
        )
        staged_engram.kv_proj.load_weights([{"weight": w_kv, "scale": s_kv}])
        staged_engram.post_load_weights()

        staged_counts = [0, 2049]
        prev_kv_r1: torch.Tensor | None = None
        used_slots: list[int] = []
        for round_idx in range(3):
            g_st = torch.Generator().manual_seed(3000 + round_idx * 17 + rank)
            local_h = torch.cat(
                [
                    torch.randint(0, n, (staged_counts[rank], 1), dtype=torch.int64, generator=g_st)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            p2p_lookup = staged_engram.precompute_lookup(
                local_h, staged_counts, max_ctas=32, allow_p2p=True
            )
            assert p2p_lookup.direct_p2p_info is not None
            used_slots.append(int(p2p_lookup.direct_p2p_info.slot))
            p2p_kv = staged_engram.project_lookup(p2p_lookup).kv
            torch.cuda.current_stream().wait_event(staged_engram.sync_event)

            nccl_lookup = staged_engram.precompute_lookup(
                local_h, staged_counts, max_ctas=32, allow_p2p=False
            )
            assert nccl_lookup.direct_p2p_info is None
            nccl_kv = staged_engram.project_lookup(nccl_lookup).kv
            torch.cuda.current_stream().wait_event(staged_engram.sync_event)
            torch.cuda.synchronize()

            # Exchange local parity & distinct-payload status across ranks before next transfer.
            local_err: str | None = None
            if not torch.equal(p2p_kv, nccl_kv):
                local_err = f"rank {rank}: staged WKV mismatch on round={round_idx}"
            elif rank == 1 and prev_kv_r1 is not None and torch.equal(p2p_kv, prev_kv_r1):
                local_err = f"rank {rank}: staged WKV repeated stale payload on round={round_idx}"
            if rank == 1:
                prev_kv_r1 = p2p_kv.clone()
            round_errs = [e for e in MPI.COMM_WORLD.allgather(local_err) if e is not None]
            assert not round_errs, round_errs
        slot_seq_err = (
            None
            if (used_slots[1] != used_slots[0] and used_slots[2] == used_slots[0])
            else f"rank {rank}: unexpected staged slot sequence {used_slots}"
        )
        slot_seq_errs = [e for e in MPI.COMM_WORLD.allgather(slot_seq_err) if e is not None]
        assert not slot_seq_errs, slot_seq_errs

        # 6c. 32-bit epoch wraparound regression (0xFFFFFFFE -> 0xFFFFFFFF -> 0 -> 1) verifying
        #     kOffCreditArmed keeps 2-slot back-pressure active on both direct lookup and V256 P2P.
        import time

        from tensorrt_llm._torch.kernels.blackwell.engram.lookup import packed_row_bytes

        wrap_t = 2049
        wrap_row_bytes = packed_row_bytes(
            int(staged_engram.multi_head_embedding.num_local_heads), dim, 32
        )
        wrap_slot_bytes = 2 * wrap_t * wrap_row_bytes
        ch_w = ep2_ctx_p2p.get_ep2_ctx_channel(mapping, "wrap_direct_test", wrap_slot_bytes)
        assert ch_w is not None
        wrap_ctrl = ep2_ctx_p2p._cuda_view(
            ch_w.local_ptr + 2 * ch_w.slot_bytes, (64,), torch.int32, device
        )
        wrap_ctrl.zero_()
        wrap_ctrl[:16].fill_(-2)  # ready_flags = 0xFFFFFFFE
        wrap_ctrl[16] = -2  # wait_epoch = 0xFFFFFFFE
        wrap_ctrl[17] = -2  # rel_epoch = 0xFFFFFFFE
        wrap_ctrl[22] = 1  # kOffCreditArmed = 1
        wrap_ctrl[23] = -2  # kOffCreditCleared = 0xFFFFFFFE
        wrap_ctrl[32] = -2  # ack_epoch = 0xFFFFFFFE
        ch_w.state[0] = -2
        ch_w.state[1] = 0
        ch_w.host_epoch = 0xFFFFFFFE
        ch_w.wait_host_epoch = 0xFFFFFFFE
        ch_w.rel_host_epoch = 0xFFFFFFFE

        wrap_tbl = staged_engram.multi_head_embedding
        wrap_w, wrap_sc = wrap_tbl.storage()
        wrap_ids_list: list[torch.Tensor] = []
        wrap_refs: list[torch.Tensor] = []
        for idx_w in range(3):
            gw = torch.Generator().manual_seed(4100 + idx_w * 31)
            w_ids = torch.cat(
                [
                    torch.randint(0, n, (2 * wrap_t, 1), dtype=torch.int64, generator=gw)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            p_ref = wrap_tbl.empty_packed(2 * wrap_t, device)
            wrap_tbl.forward_packed(w_ids, None, out=p_ref)
            r_ref = torch.ops.trtllm.alltoallv_tokens(p_ref, [wrap_t, wrap_t], tp_group, rank)
            wrap_ids_list.append(w_ids)
            wrap_refs.append(r_ref)
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()

        wrap_side = torch.cuda.Stream(device=device)
        wrap_ev0, wrap_ev1, wrap_ev2 = (
            torch.cuda.Event(),
            torch.cuda.Event(),
            torch.cuda.Event(),
        )
        started_ev = torch.cuda.Event()
        main_s = torch.cuda.current_stream()

        def _launch_wrap_direct(
            ids_t: torch.Tensor, ev: torch.cuda.Event, mark_start: bool = False
        ) -> None:
            assert ch_w is not None
            with torch.cuda.stream(wrap_side):
                if mark_start:
                    started_ev.record()
                torch.ops.trtllm.ep2_engram_lookup_direct_p2p(
                    wrap_w.view(torch.uint8),
                    wrap_sc.view(torch.uint8),
                    ids_t,
                    wrap_tbl.offsets,
                    ch_w.local_ptr,
                    ch_w.peer_ptr,
                    ch_w.slot_bytes,
                    ch_w.state,
                    2 * wrap_t,
                    wrap_t,
                    rank,
                    num_heads,
                    int(wrap_tbl.head_start),
                    int(wrap_tbl.num_local_heads),
                    wrap_row_bytes,
                    32,
                    ch_w.spin_ns,
                    True,
                )
                ev.record()

        # Launch epoch 0xFFFFFFFF (slot 1 -> payload 0) and 0x00000000 (slot 0 -> payload 1),
        # holding both consumers' releases so slot 1 credit is NOT yet returned.
        info_ep_ff = ep2_ctx_p2p.Ep2EngramDirectHandle(ch_w, wrap_t, wrap_row_bytes, 0xFFFFFFFF)
        info_ep_0 = ep2_ctx_p2p.Ep2EngramDirectHandle(ch_w, wrap_t, wrap_row_bytes, 0)
        info_ep_1 = ep2_ctx_p2p.Ep2EngramDirectHandle(ch_w, wrap_t, wrap_row_bytes, 1)
        _launch_wrap_direct(wrap_ids_list[0], wrap_ev0)
        main_s.wait_event(wrap_ev0)
        slot1_view = ep2_ctx_p2p.ep2_engram_direct_wait(info_ep_ff, device, auto_ack=False)
        _launch_wrap_direct(wrap_ids_list[1], wrap_ev1)
        main_s.wait_event(wrap_ev1)
        slot0_view = ep2_ctx_p2p.ep2_engram_direct_wait(info_ep_0, device, auto_ack=False)
        main_s.synchronize()
        # Enqueue wrapping epoch 0x00000001 (slot 1 -> payload 2): MUST wait on slot 1 credit!
        _launch_wrap_direct(wrap_ids_list[2], wrap_ev2, mark_start=True)
        started_ev.synchronize()
        credit_cleared_before = int(wrap_ctrl[23].item())
        wrap_direct_blocked = not wrap_ev2.query()
        slot1_before = slot1_view.clone()
        slot0_before = slot0_view.clone()
        main_s.synchronize()
        MPI.COMM_WORLD.Barrier()
        # Release ONLY slot 1 (epoch 0xFFFFFFFF) first and confirm epoch 1 unblocks without
        # needing slot 0 (epoch 0x00000000) to be released yet.
        ep2_ctx_p2p.ep2_engram_direct_release(info_ep_ff, device)
        main_s.synchronize()
        MPI.COMM_WORLD.Barrier()
        deadline = time.monotonic() + 5.0
        while not wrap_ev2.query() and time.monotonic() < deadline:
            time.sleep(0.0005)
        unblocked_by_slot1_only = wrap_ev2.query()
        # Now release slot 0 (epoch 0), consume epoch 1, and release epoch 1.
        ep2_ctx_p2p.ep2_engram_direct_release(info_ep_0, device)
        main_s.wait_event(wrap_ev2)
        slot1_after = ep2_ctx_p2p.ep2_engram_direct_wait(info_ep_1, device, auto_ack=False).clone()
        ep2_ctx_p2p.ep2_engram_direct_release(info_ep_1, device)
        dup_rel_caught = False
        try:
            ep2_ctx_p2p.ep2_engram_direct_release(info_ep_1, device)
        except RuntimeError as exc:
            dup_rel_caught = "release epoch mismatch" in str(exc)
        torch.cuda.synchronize()

        wrap_err: str | None = None
        if not wrap_direct_blocked or credit_cleared_before == 1:
            wrap_err = (
                f"rank {rank}: wrapping direct lookup did not wait for held slot 1 credit "
                f"(blocked={wrap_direct_blocked}, cleared={credit_cleared_before})"
            )
        elif not unblocked_by_slot1_only:
            wrap_err = f"rank {rank}: releasing slot 1 credit alone did not unblock epoch 1"
        elif not dup_rel_caught:
            wrap_err = f"rank {rank}: duplicate release on epoch 1 was not rejected"
        elif not torch.equal(slot1_before, wrap_refs[0]):
            wrap_err = f"rank {rank}: wrapping direct lookup overwrote slot 1 before release"
        elif not torch.equal(slot0_before, wrap_refs[1]):
            wrap_err = f"rank {rank}: epoch 0 direct lookup payload mismatch"
        elif not torch.equal(slot1_after, wrap_refs[2]):
            wrap_err = f"rank {rank}: epoch 1 direct lookup payload mismatch after release"
        wrap_errs = [e for e in MPI.COMM_WORLD.allgather(wrap_err) if e is not None]
        assert not wrap_errs, wrap_errs

        # Also verify ep2_p2p_exchange_v256 credit wait across 32-bit epoch wrap (epoch = 1).
        ch_v = ep2_ctx_p2p.get_ep2_ctx_channel(mapping, "wrap_v256_test", 1024 * 1024)
        assert ch_v is not None
        v_ctrl = ep2_ctx_p2p._cuda_view(
            ch_v.local_ptr + 2 * ch_v.slot_bytes, (64,), torch.int32, device
        )
        v_ctrl.zero_()
        v_ctrl[17] = -2  # rel_epoch = 0xFFFFFFFE
        v_ctrl[22] = 1  # kOffCreditArmed = 1
        v_ctrl[23] = -2  # kOffCreditCleared = 0xFFFFFFFE
        v_ctrl[32] = -2  # ack_epoch = 0xFFFFFFFE (one behind need = 0xFFFFFFFF for epoch = 1)
        ch_v.state[0] = 0  # next epoch = 1 (wraps across 0)
        ch_v.state[1] = 0
        v_slot1 = ep2_ctx_p2p._cuda_view(
            ch_v.local_ptr + ch_v.slot_bytes, (4096,), torch.uint8, device
        )
        v_slot1.fill_(0x5A)
        v_src = torch.full((4096,), 0xA1 if rank == 0 else 0xB2, dtype=torch.uint8, device=device)
        v_dst = torch.zeros((4096,), dtype=torch.uint8, device=device)
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()

        v_done_ev = torch.cuda.Event()
        with torch.cuda.stream(wrap_side):
            started_ev.record()
            torch.ops.trtllm.ep2_p2p_exchange_v256(
                int(v_src.data_ptr()),
                4096,
                0,
                0,
                0,
                int(v_dst.data_ptr()),
                4096,
                ch_v.local_ptr,
                ch_v.peer_ptr,
                ch_v.slot_bytes,
                ch_v.state,
                16,
                ch_v.spin_ns,
                False,
            )
            v_done_ev.record()
        started_ev.synchronize()
        v_cleared_before = int(v_ctrl[23].item())
        v256_blocked = not v_done_ev.query()
        v_slot1_before = v_slot1.clone()
        main_s.synchronize()
        MPI.COMM_WORLD.Barrier()
        # Release 0xFFFFFFFF -> sets peer's ack_epoch = 0xFFFFFFFF, unblocking epoch = 1 push.
        torch.ops.trtllm.ep2_p2p_release(ch_v.local_ptr, ch_v.peer_ptr, ch_v.slot_bytes, local_rank)
        deadline = time.monotonic() + 5.0
        while not v_done_ev.query() and time.monotonic() < deadline:
            time.sleep(0.0005)
        v_unblocked = v_done_ev.query()
        torch.cuda.synchronize()

        expected_v_byte = 0xB2 if rank == 0 else 0xA1
        v_err: str | None = None
        if not v256_blocked or v_cleared_before == 1:
            v_err = (
                f"rank {rank}: wrapping V256 exchange did not wait for held ack credit "
                f"(blocked={v256_blocked}, cleared={v_cleared_before})"
            )
        elif not v_unblocked:
            v_err = f"rank {rank}: wrapping V256 exchange did not unblock after credit release"
        elif not bool(torch.all(v_slot1_before == 0x5A)):
            v_err = f"rank {rank}: wrapping V256 exchange overwrote slot 1 before credit release"
        elif not bool(torch.all(v_dst == expected_v_byte)):
            v_err = f"rank {rank}: wrapping V256 exchange delivered unexpected payload"
        v_errs = [e for e in MPI.COMM_WORLD.allgather(v_err) if e is not None]
        assert not v_errs, v_errs

        # 6d. Dropped staged lookup regression: launching epoch N and skipping its wait causes
        #     waiting on epoch N+1 to raise RuntimeError loudly rather than reading stale rows.
        ep2_ctx_p2p.reset_ep2_p2p_state()
        MPI.COMM_WORLD.Barrier()
        dropped_info_1 = ep2_ctx_p2p.ep2_engram_direct_lookup_launch(
            wrap_tbl,
            wrap_ids_list[0],
            (wrap_t, wrap_t),
            mapping,
            max_ctas=32,
            min_tokens=2048,
            max_tokens=4096,
        )
        assert dropped_info_1 is not None
        # Deliberately drop dropped_info_1 without calling wait/release, then launch epoch 2.
        dropped_info_2 = ep2_ctx_p2p.ep2_engram_direct_lookup_launch(
            wrap_tbl,
            wrap_ids_list[1],
            (wrap_t, wrap_t),
            mapping,
            max_ctas=32,
            min_tokens=2048,
            max_tokens=4096,
        )
        assert dropped_info_2 is not None
        torch.cuda.synchronize()
        drop_caught = False
        try:
            ep2_ctx_p2p.ep2_engram_direct_wait(dropped_info_2, device, auto_ack=False)
        except RuntimeError as exc:
            drop_caught = "epoch mismatch" in str(exc)
        drop_errs = [
            f"rank {r}: dropped staged lookup did not raise epoch mismatch"
            for r, ok in enumerate(MPI.COMM_WORLD.allgather(drop_caught))
            if not ok
        ]
        ep2_ctx_p2p.reset_ep2_p2p_state()
        assert not drop_errs, drop_errs

        # 6d2. Bounds-check guard on ep2_engram_lookup_direct_p2p: oversized remote write, invalid
        #      r0_tokens, and short ids tensor must fail fast on host before writing past slot_bytes.
        bounds_ch = ep2_ctx_p2p.get_ep2_ctx_channel(mapping, "bounds_direct_test", wrap_slot_bytes)
        assert bounds_ch is not None
        bounds_checks = [
            (
                "short_aligned_stride",
                2 * wrap_t,
                wrap_t,
                wrap_ids_list[0],
                wrap_row_bytes - 16,
                "packed_row_bytes must be >=",
            ),
            (
                "r0_gt_total",
                2 * wrap_t,
                2 * wrap_t + 1,
                wrap_ids_list[0],
                wrap_row_bytes,
                "0 <= r0_tokens <= total_tokens",
            ),
            (
                "slot_overflow",
                2 * (wrap_t + 1),
                wrap_t + 1,
                torch.zeros((2 * (wrap_t + 1), num_heads), dtype=torch.int64, device=device),
                wrap_row_bytes,
                "exceeds channel slot capacity",
            ),
            (
                "short_ids",
                2 * wrap_t,
                wrap_t,
                wrap_ids_list[0][:1],
                wrap_row_bytes,
                "ids must be 2D",
            ),
        ]
        bounds_err: str | None = None
        for b_name, b_total, b_r0, b_ids, b_stride, b_msg in bounds_checks:
            try:
                torch.ops.trtllm.ep2_engram_lookup_direct_p2p(
                    wrap_w.view(torch.uint8),
                    wrap_sc.view(torch.uint8),
                    b_ids,
                    wrap_tbl.offsets,
                    bounds_ch.local_ptr,
                    bounds_ch.peer_ptr,
                    bounds_ch.slot_bytes,
                    bounds_ch.state,
                    b_total,
                    b_r0,
                    rank,
                    num_heads,
                    int(wrap_tbl.head_start),
                    int(wrap_tbl.num_local_heads),
                    b_stride,
                    32,
                    bounds_ch.spin_ns,
                    True,
                )
                bounds_err = f"rank {rank}: bounds check '{b_name}' did not raise RuntimeError"
                break
            except RuntimeError as exc:
                if b_msg not in str(exc):
                    bounds_err = f"rank {rank}: bounds check '{b_name}' unexpected error: {exc}"
                    break
        bounds_errs = [e for e in MPI.COMM_WORLD.allgather(bounds_err) if e is not None]
        ep2_ctx_p2p.reset_ep2_p2p_state()
        assert not bounds_errs, bounds_errs

        # 6e. Aborted-forward recovery regression exercising real DeepseekV41Model.forward()
        #     finally: hook — parent forward stages a real direct-P2P lookup and raises a sentinel
        #     exception before projection, verifying propagation and seamless next-forward recovery.
        from tensorrt_llm._torch.models.modeling_deepseekv4 import DeepseekV4Model

        class _AbortForwardSentinel(RuntimeError):
            pass

        MPI.COMM_WORLD.Barrier()
        abort_model = DeepseekV41Model.__new__(DeepseekV41Model)
        abort_model.model_config = SimpleNamespace(mapping=mapping)
        abort_model.use_engram = True
        abort_model.engram_layer_ids = [1]
        abort_model.disagg_context_only = False
        abort_model.encoder_replay_enabled = False
        abort_model._prologue_event = None
        abort_model._prologue_pending = False
        abort_model._prologue_start = None
        abort_model._engram_context_overlap = True
        abort_model._engram_ep2_p2p_ready = True
        abort_model._engram_ep2_p2p_active = True
        abort_model._engram_ep2_p2p_zero_quota_probes = 0
        abort_model._engram_lookup_ctas = {1: 32}
        abort_model._use_engram_context_overlap = lambda _meta: True
        abort_model.layers = {1: SimpleNamespace(engram=staged_engram)}
        abort_meta = SimpleNamespace(
            all_rank_num_tokens=[0, 2049],
            begin_model_forward=lambda: None,
            kv_cache_manager=None,
            join_swa_refresh_fork=None,
        )

        # Forward 1: real DeepseekV41Model.forward() stages direct lookup then raises sentinel;
        # finally: must retire epoch 1 on both ranks while propagating the sentinel exception.
        g_ab0 = torch.Generator().manual_seed(5100)
        ab_h0 = (
            torch.cat(
                [
                    torch.randint(0, n, (2049, 1), dtype=torch.int64, generator=g_ab0)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            if rank == 1
            else torch.empty((0, num_heads), dtype=torch.int64, device=device)
        )
        staged_ok = False

        def _fake_parent_forward(self_m, meta, *_args, **_kwargs):
            nonlocal staged_ok
            staged_aborted = self_m._precompute_engram(1, ab_h0, torch.bfloat16, meta)
            staged_ok = (
                getattr(staged_aborted, "direct_p2p_info", None) is not None
                and self_m._pending_direct_p2p_lookups is not None
                and len(self_m._pending_direct_p2p_lookups) == 1
            )
            raise _AbortForwardSentinel("simulated layer failure before projection")

        sentinel_caught = False
        with patch.object(DeepseekV4Model, "forward", _fake_parent_forward):
            try:
                abort_model.forward(abort_meta)
            except _AbortForwardSentinel:
                sentinel_caught = True
        pending_cleared = abort_model._pending_direct_p2p_lookups is None

        # Forward 2 (NO reset_ep2_p2p_state): must succeed and match NCCL WKV 100% bitwise.
        abort_model._pending_direct_p2p_lookups = []
        g_ab1 = torch.Generator().manual_seed(5101)
        ab_h1 = (
            torch.cat(
                [
                    torch.randint(0, n, (2049, 1), dtype=torch.int64, generator=g_ab1)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            if rank == 1
            else torch.empty((0, num_heads), dtype=torch.int64, device=device)
        )
        assert staged_engram.sync_event is not None
        staged_ref = staged_engram.precompute_lookup(ab_h1, [0, 2049], max_ctas=32, allow_p2p=False)
        ref_kv_ab = staged_engram.project_lookup(staged_ref).kv
        staged_engram.sync_event.synchronize()
        staged_rec = abort_model._precompute_engram(1, ab_h1, torch.bfloat16, abort_meta)
        rec_kv_ab = staged_engram.project_lookup(staged_rec).kv
        staged_engram.sync_event.synchronize()
        abort_model._pending_direct_p2p_lookups = None
        torch.cuda.synchronize()

        ab_err: str | None = None
        if not staged_ok:
            ab_err = f"rank {rank}: aborted forward did not track staged direct-P2P lookup"
        elif not sentinel_caught:
            ab_err = f"rank {rank}: aborted DeepseekV41Model.forward did not propagate sentinel"
        elif not pending_cleared:
            ab_err = f"rank {rank}: DeepseekV41Model.forward finally did not clear pending list"
        elif getattr(staged_rec, "direct_p2p_info", None) is None:
            ab_err = f"rank {rank}: post-abort forward did not use direct P2P"
        elif not torch.equal(rec_kv_ab, ref_kv_ab):
            ab_err = f"rank {rank}: post-abort direct P2P WKV mismatch"
        ab_errs = [e for e in MPI.COMM_WORLD.allgather(ab_err) if e is not None]
        assert not ab_errs, ab_errs

        # 6f. Asymmetric DEP2 c=1/c=4 dummy & empty-rank stress ([4096,0], [0,4096], [4096,1],
        #     [1,4096], [8192,1], [1,8192] x2 rounds = 12 steps) covering both P2P hash gather
        #     and direct lookup + WKV projection with zero deadlocks and 100% bitwise parity.
        asym_shapes = [
            [4096, 0],
            [0, 4096],
            [4096, 1],
            [1, 4096],
            [8192, 1],
            [1, 8192],
        ] * 2
        for asym_idx, asym_counts in enumerate(asym_shapes):
            my_asym_t = asym_counts[rank]
            g_as = torch.Generator().manual_seed(6200 + asym_idx * 17 + rank)
            local_as_h = (
                torch.cat(
                    [
                        torch.randint(0, n, (my_asym_t, 1), dtype=torch.int64, generator=g_as)
                        for n in buckets
                    ],
                    dim=1,
                ).to(device)
                if my_asym_t > 0
                else torch.empty((0, num_heads), dtype=torch.int64, device=device)
            )
            st_ref = staged_engram.precompute_lookup(
                local_as_h, asym_counts, max_ctas=32, allow_p2p=False
            )
            kv_ref = staged_engram.project_lookup(st_ref).kv
            staged_engram.sync_event.synchronize()
            st_p2p = staged_engram.precompute_lookup(
                local_as_h, asym_counts, max_ctas=32, allow_p2p=True
            )
            kv_p2p = staged_engram.project_lookup(st_p2p).kv
            staged_engram.sync_event.synchronize()
            as_err: str | None = None
            if st_p2p.direct_p2p_info is None:
                as_err = f"rank {rank}: asymmetric shape {asym_counts} did not engage direct P2P"
            elif not torch.equal(kv_p2p, kv_ref):
                as_err = f"rank {rank}: asymmetric shape {asym_counts} WKV mismatch"
            as_errs = [e for e in MPI.COMM_WORLD.allgather(as_err) if e is not None]
            assert not as_errs, as_errs

        # 6g. EncoderPassGraph asymmetric empty-rank deadlock regression (live.rows=2049 on rank 0,
        #     live.rows=0 on rank 1): exercises REAL DeepseekV41Model._run_encoder_pass() project()
        #     closures (layers 0 & 6) and REAL DeepseekV41DecoderLayer._engram_live_rows() (layer 1)
        #     so rank 1 participates in every collective even when live.rows == 0.
        from tensorrt_llm._torch.models.deepseekv41_decoder_graph import PassRows
        from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41DecoderLayer

        epg_counts = [2049, 0]
        g_epg0 = torch.Generator().manual_seed(7301)
        g_epg14 = torch.Generator().manual_seed(7314)
        epg_h1 = (
            torch.cat(
                [
                    torch.randint(0, n, (2049, 1), dtype=torch.int64, generator=g_epg0)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            if rank == 0
            else torch.empty((0, num_heads), dtype=torch.int64, device=device)
        )
        epg_h14 = (
            torch.cat(
                [
                    torch.randint(0, n, (2049, 1), dtype=torch.int64, generator=g_epg14)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            if rank == 0
            else torch.empty((0, num_heads), dtype=torch.int64, device=device)
        )
        ref_epg1 = staged_engram.project_lookup(
            staged_engram.precompute_lookup(epg_h1, epg_counts, max_ctas=32, allow_p2p=False)
        ).kv
        staged_engram.sync_event.synchronize()
        ref_epg14 = staged_engram.project_lookup(
            staged_engram.precompute_lookup(epg_h14, epg_counts, max_ctas=32, allow_p2p=False)
        ).kv
        staged_engram.sync_event.synchronize()

        epg_model = DeepseekV41Model.__new__(DeepseekV41Model)
        epg_model.model_config = SimpleNamespace(mapping=mapping)
        epg_model.hc_mult = 4
        epg_model.decoder_replay_split = 7
        epg_model._engram_ep2_p2p_ready = True
        epg_model._engram_ep2_p2p_active = True
        epg_model._engram_ep2_p2p_checked_kv_impl = None
        epg_model._engram_ep2_p2p_zero_quota_probes = 0
        epg_model._engram_context_overlap = True
        epg_model._engram_overlap_decision = True
        epg_model._engram_lookup_ctas = {1: 32, 14: 32}
        epg_model._engram_projection_layers = {0: 1, 6: 14}
        epg_model._pending_direct_p2p_lookups = []
        epg_model._use_engram_context_overlap = lambda _meta: True
        epg_model._init_hc_state = lambda x: x
        epg_model._resolve_hc_state = lambda x: x

        epg_layer1 = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
        torch.nn.Module.__init__(epg_layer1)
        epg_layer1.layer_idx = 1
        epg_layer1.engram = staged_engram
        epg_kv_seen: dict[int, torch.Tensor | None] = {}

        def _make_stub_layer(layer_i: int):
            def _call(
                *,
                hc_state,
                live_rows=None,
                after_live_rows=None,
                **_kw,
            ):
                if after_live_rows is not None:
                    after_live_rows()
                if layer_i == 1 and live_rows is not None:
                    # Invoke the REAL DeepseekV41DecoderLayer._engram_live_rows eager break
                    # (with engram.__call__ stubbed to record the resolved WKV without running gate).
                    with patch.object(
                        staged_engram,
                        "forward",
                        side_effect=lambda tgt, emb, **_fk: (
                            epg_kv_seen.__setitem__(1, staged_engram.resolve_kv(tgt.shape[0], emb))
                            or tgt
                        ),
                    ):
                        epg_layer1._engram_live_rows(hc_state, live_rows, None)
                return hc_state

            stub = SimpleNamespace(engram=(staged_engram if layer_i in (1, 14) else None))
            return type(
                "_EpgStubLayer",
                (),
                {"engram": stub.engram, "__call__": staticmethod(_call)},
            )()

        epg_layers = [_make_stub_layer(i) for i in range(15)]
        epg_model.layers = epg_layers  # type: ignore[assignment]
        epg_meta = SimpleNamespace(all_rank_num_tokens=list(epg_counts))
        epg_cache: dict[int, object] = {
            1: epg_model._precompute_engram(1, epg_h1, torch.bfloat16, epg_meta)
        }
        epg_events = {1: staged_engram.sync_event}

        def _epg_launch(start_layer: int) -> None:
            if start_layer == 1:
                epg_cache[14] = epg_model._precompute_engram(14, epg_h14, torch.bfloat16, epg_meta)
                epg_events[14] = staged_engram.sync_event

        epg_live = PassRows(
            rows=2049 if rank == 0 else 0,
            attn_metadata=epg_meta,
            all_rank_num_tokens=list(epg_counts),
            engram=epg_cache,
            engram_events=epg_events,
            launch_engram=_epg_launch,
        )
        epg_dummy_in = torch.zeros((2049, 16), dtype=torch.bfloat16, device=device)
        epg_dummy_pos = torch.zeros((2049,), dtype=torch.int32, device=device)
        epg_model._run_encoder_pass(epg_dummy_in, epg_dummy_pos, epg_dummy_pos, epg_meta, epg_live)
        assert epg_live.engram_events is not None
        ev14 = epg_live.engram_events.get(14)
        if ev14 is not None:
            ev14.wait(torch.cuda.current_stream())
        epg_kv1 = epg_kv_seen.get(1)
        epg_kv14 = staged_engram.resolve_kv(epg_live.rows, epg_cache[14])
        epg_model._pending_direct_p2p_lookups = None
        torch.cuda.synchronize()

        epg_err: str | None = None
        if rank == 0:
            if epg_kv1 is None or not torch.equal(epg_kv1, ref_epg1):
                epg_err = "rank 0: EncoderPassGraph asymmetric L1 WKV mismatch"
            elif epg_kv14 is None or not torch.equal(epg_kv14, ref_epg14):
                epg_err = "rank 0: EncoderPassGraph asymmetric L14 WKV mismatch"
        else:
            if epg_kv1 is not None or epg_kv14 is not None:
                epg_err = "rank 1: EncoderPassGraph empty rank expected None WKV"
        epg_errs = [e for e in MPI.COMM_WORLD.allgather(epg_err) if e is not None]
        assert not epg_errs, epg_errs

        # 6h. Direct-P2P external-memory record_stream guard regression (cudaMallocAsync raises
        #     "ptr not found in ptr_info" on PeerBuffers views): project_lookup must skip
        #     record_stream on externally owned direct-P2P rows while still recording kv and
        #     PyTorch-owned fallback alltoallv rows.
        rs_counts = [2049, 2049]
        g_rs = torch.Generator().manual_seed(7400 + rank)
        rs_h = torch.cat(
            [torch.randint(0, n, (2049, 1), dtype=torch.int64, generator=g_rs) for n in buckets],
            dim=1,
        ).to(device)
        st_rs_p2p = staged_engram.precompute_lookup(rs_h, rs_counts, max_ctas=32, allow_p2p=True)
        assert isinstance(st_rs_p2p.direct_p2p_info, ep2_ctx_p2p.Ep2EngramDirectHandle)
        rs_chan = st_rs_p2p.direct_p2p_info.channel
        assert isinstance(rs_chan, ep2_ctx_p2p.Ep2CtxP2pChannel)
        peer_lo = rs_chan.local_ptr
        peer_hi = peer_lo + 2 * rs_chan.slot_bytes + 256
        orig_record_stream = torch.Tensor.record_stream
        recorded_ptrs: list[int] = []

        def _guarded_record_stream(self_t: torch.Tensor, s: torch.cuda.Stream) -> None:
            ptr = int(self_t.data_ptr())
            if peer_lo <= ptr < peer_hi:
                raise RuntimeError("ptr not found in ptr_info")
            recorded_ptrs.append(ptr)
            orig_record_stream(self_t, s)

        with patch.object(torch.Tensor, "record_stream", _guarded_record_stream):
            kv_rs_p2p = staged_engram.project_lookup(st_rs_p2p).kv
            staged_engram.sync_event.synchronize()
            p2p_recorded = list(recorded_ptrs)
            recorded_ptrs.clear()
            st_rs_ref = staged_engram.precompute_lookup(
                rs_h, rs_counts, max_ctas=32, allow_p2p=False
            )
            recorded_ptrs.clear()
            kv_rs_ref = staged_engram.project_lookup(st_rs_ref).kv
            staged_engram.sync_event.synchronize()
            ref_recorded = list(recorded_ptrs)
        rs_err: str | None = None
        if not torch.equal(kv_rs_p2p, kv_rs_ref):
            rs_err = f"rank {rank}: guarded record_stream direct-P2P WKV mismatch"
        elif int(kv_rs_p2p.data_ptr()) not in p2p_recorded:
            rs_err = f"rank {rank}: direct-P2P kv output was not recorded on Engram stream"
        elif len(ref_recorded) < 2 or int(kv_rs_ref.data_ptr()) not in ref_recorded:
            rs_err = f"rank {rank}: fallback alltoallv rows/kv were not recorded on Engram stream"
        rs_errs = [e for e in MPI.COMM_WORLD.allgather(rs_err) if e is not None]
        assert not rs_errs, rs_errs

        # 6i. Engine-owned EP2 channel lifecycle, one-rank counter OOM agreement, reused-worker
        #     config mismatch detection (without reset_ep2_p2p_state), and max_num_tokens sizing.
        engine_store_1: dict[tuple, object] = {}
        ch_4k = ep2_ctx_p2p.prepare_ep2_engram_direct_channel(
            staged_engram.multi_head_embedding,
            (2049, 2049),
            mapping,
            max_tokens=4096,
            channel_store=engine_store_1,
            capability_verified=True,
        )
        assert ch_4k is not None
        # At max_tokens=4096, slot_bytes is 2 * 4096 * row_bytes (~50 MiB), not 32K (~400 MiB).
        expected_4k_slot = (
            (2 * 4096 * packed_row_bytes(num_heads // 2, dim, 32) + 255) // 256
        ) * 256
        assert ch_4k.slot_bytes == expected_4k_slot
        buf_ref = weakref.ref(ch_4k.buffers)
        del ch_4k
        ep2_ctx_p2p.release_ep2_p2p_channels(engine_store_1)  # type: ignore[arg-type]
        gc.collect()
        assert buf_ref() is None, "releasing engine channel_store must free PeerBuffers"

        # One-rank counter allocation OOM during channel creation must abort on BOTH ranks.
        oom_store: dict[tuple, object] = {}
        orig_zeros = torch.zeros

        def _oom_on_rank1(*z_args, **z_kwargs):
            if rank == 1:
                raise RuntimeError("simulated rank-1 counter OOM")
            return orig_zeros(*z_args, **z_kwargs)

        with patch.object(torch, "zeros", side_effect=_oom_on_rank1):
            ch_oom = ep2_ctx_p2p.get_ep2_ctx_channel(
                mapping,
                "engram_oom_test",
                4096,
                channel_store=oom_store,  # type: ignore[arg-type]
                capability_verified=True,
            )
        assert ch_oom is None
        # Reused-worker probe without reset_ep2_p2p_state: rank-1 env change must raise, not hang.
        assert ep2_ctx_p2p.probe_ep2_p2p_capability(mapping) is True
        if rank == 1:
            os.environ["TRTLLM_ENGRAM_EP2_P2P"] = "0"
        with pytest.raises(RuntimeError, match="Inconsistent TRTLLM_ENGRAM_EP2_P2P"):
            ep2_ctx_p2p.probe_ep2_p2p_capability(mapping)
        # Invalid env value on one rank must raise ValueError collectively on both ranks.
        if rank == 1:
            os.environ["TRTLLM_ENGRAM_EP2_P2P"] = "maybe"
        with pytest.raises(ValueError, match="Invalid TRTLLM_ENGRAM_EP2_P2P"):
            ep2_ctx_p2p.probe_ep2_p2p_capability(mapping)
        os.environ["TRTLLM_ENGRAM_EP2_P2P"] = "1"
        assert ep2_ctx_p2p.probe_ep2_p2p_capability(mapping) is True

        # 7. SM103 256-bit EngramAdpExchange at dim=256, capacity=2048 (row 2047 boundary),
        #    owned hash snapshot (gather_hashes=True/False), rollover (0xFFFFFFFE->1->2),
        #    MXFP8 rpt=4 grid sizing, width-64 cap, and mixed-probe agreement.
        assert adp_exchange.engine_capacity(257, nranks=2, dim=64, block_size=32) is None
        assert adp_exchange.engine_capacity(256, nranks=2, dim=64, block_size=32) == 256
        with patch.object(adp_exchange, "_supports_sm103_fast_exchange", return_value=(rank == 0)):
            assert (
                adp_exchange.EngramAdpExchange.create(
                    mapping, 0, 2, 256, num_heads, 256, 2, block_size=32
                )
                is None
            )
            assert (
                adp_exchange.EngramAdpExchange.create(
                    mapping, 0, 2, 512, num_heads, 256, 2, block_size=32
                )
                is None
            )

        exchange = adp_exchange.EngramAdpExchange.create(
            mapping,
            group_start=0,
            group_size=2,
            capacity=2048,
            heads=num_heads,
            dim=256,
            num_layers=2,
            block_size=32,
        )
        assert exchange is not None and exchange._use_sm103_cuda
        assert exchange.takes([2048, 2048])
        assert not exchange.takes([2049, 1])

        gen = torch.Generator().manual_seed(555)
        w4 = torch.randint(0, 256, (total_tbl_rows, 128), dtype=torch.uint8, generator=gen)
        sc4 = torch.randint(120, 134, (total_tbl_rows, 8), dtype=torch.uint8, generator=gen)
        with torch.device(device):
            tbl_adp = ShardedFp8MultiHeadEmbedding(
                list_of_N=buckets,
                D=256,
                block_size=32,
                dtype=torch.bfloat16,
                tp_size=2,
                tp_rank=rank,
                mxfp4=True,
            )
            tbl_full = ShardedFp8MultiHeadEmbedding(
                list_of_N=buckets,
                D=256,
                block_size=32,
                dtype=torch.bfloat16,
                tp_size=1,
                tp_rank=0,
                mxfp4=True,
            )
        ckpt4 = {"weight": w4, "scale": sc4.view(torch.float8_e8m0fnu)}
        tbl_adp.load_weights([ckpt4])
        tbl_full.load_weights([ckpt4])

        # Verify default gather_hashes=True populates owned [nranks, layers, max_count, heads]
        # snapshot, and gather_hashes=False skips copying while still matching lookup bitwise.
        adp_counts = [2048, 1024]
        g_adp = torch.Generator().manual_seed(800 + rank)
        h_layers = [
            torch.cat(
                [
                    torch.randint(0, n, (adp_counts[rank], 1), dtype=torch.int64, generator=g_adp)
                    for n in buckets
                ],
                dim=1,
            ).to(device)
            for _ in range(2)
        ]
        all_h_cpu = MPI.COMM_WORLD.allgather([h.cpu() for h in h_layers])
        for gather_flag in (True, False):
            rnd = exchange.exchange_hashes(h_layers, adp_counts, gather_hashes=gather_flag)
            for li in range(2):
                exchange.push(rnd, li, tbl_adp)
            for li in range(2):
                got_owned = exchange.receive(rnd, li, zero_copy=False)
                got_zc = exchange.receive(rnd, li, zero_copy=True)
                ref_dense = tbl_full(h_layers[li]).flatten(start_dim=-2)
                torch.cuda.synchronize()
                adp_err: str | None = None
                if gather_flag:
                    if rnd.gathered.shape != (2, 2, 2048, num_heads):
                        adp_err = f"rank {rank}: wrong gathered shape {rnd.gathered.shape}"
                    else:
                        for src_r in range(2):
                            want_h = all_h_cpu[src_r][li].to(device)
                            if not torch.equal(
                                rnd.gathered[src_r, li, : adp_counts[src_r]], want_h
                            ):
                                adp_err = f"rank {rank}: gathered hash mismatch for src {src_r} layer {li}"
                                break
                if adp_err is None and (
                    not torch.equal(got_owned.view(torch.int16), ref_dense.view(torch.int16))
                    or not torch.equal(got_zc.view(torch.int16), ref_dense.view(torch.int16))
                ):
                    adp_err = f"rank {rank}: ADP receive mismatch gather={gather_flag} layer={li}"
                adp_errs = [e for e in MPI.COMM_WORLD.allgather(adp_err) if e is not None]
                assert not adp_errs, adp_errs

        # 7b. Native ADP 32-bit epoch rollover (0xFFFFFFFD -> 0xFFFFFFFE -> 1 -> 2) with small
        #     asymmetric [3, 4] MXFP4 batches so both hash slots hold 0xFFFFFFFD / 0xFFFFFFFE
        #     before wrapping to 1 and 2, exercising delayed rank-1 reader across the wrap.
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()
        exchange._state[0] = -3  # uint32 0xFFFFFFFD -> 0xFFFFFFFE -> 1 -> 2
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()
        wrap_counts = [3, 4]
        for wrap_step in range(4):
            g_w = torch.Generator().manual_seed(9100 + wrap_step * 17 + rank)
            hw_layers = [
                torch.cat(
                    [
                        torch.randint(
                            0, n, (wrap_counts[rank], 1), dtype=torch.int64, generator=g_w
                        )
                        for n in buckets
                    ],
                    dim=1,
                ).to(device)
                for _ in range(2)
            ]
            if rank == 1 and wrap_step in (1, 2):
                torch.cuda._sleep(5_000_000)
            rnd_w = exchange.exchange_hashes(hw_layers, wrap_counts, gather_hashes=True)
            for li in range(2):
                exchange.push(rnd_w, li, tbl_adp)
            for li in range(2):
                got_w = exchange.receive(rnd_w, li, zero_copy=False)
                ref_w = tbl_full(hw_layers[li]).flatten(start_dim=-2)
                torch.cuda.synchronize()
                w_err = (
                    None
                    if torch.equal(got_w.view(torch.int16), ref_w.view(torch.int16))
                    else f"rank {rank}: ADP rollover mismatch step={wrap_step} layer={li}"
                )
                w_errs = [e for e in MPI.COMM_WORLD.allgather(w_err) if e is not None]
                assert not w_errs, w_errs

        # 7c. Verify MXFP8 small batch uses rpt=4 grid (not rpt=2 idle CTAs).
        with torch.device(device):
            tbl_adp_fp8 = ShardedFp8MultiHeadEmbedding(
                list_of_N=buckets,
                D=256,
                block_size=32,
                dtype=torch.bfloat16,
                tp_size=2,
                tp_rank=rank,
                mxfp4=False,
            )
        tbl_adp_fp8.load_weights(
            [
                {
                    "weight": torch.zeros((total_tbl_rows, 256), dtype=torch.uint8).view(
                        torch.float8_e4m3fn
                    ),
                    "scale": torch.full((total_tbl_rows, 8), 127, dtype=torch.uint8).view(
                        torch.float8_e8m0fnu
                    ),
                }
            ]
        )
        orig_push_op = torch.ops.trtllm.engram_adp_owner_push
        push_grid_rpt: list[tuple[int, int]] = []

        def _spy_push_op(*p_args, **p_kwargs):
            # args[11] = grid, args[21] = rpt
            push_grid_rpt.append((int(p_args[11]), int(p_args[21])))
            return orig_push_op(*p_args, **p_kwargs)

        h_small = [torch.zeros((64, num_heads), dtype=torch.int64, device=device) for _ in range(2)]
        rnd_s = exchange.exchange_hashes(h_small, [64, 64], gather_hashes=False)
        with patch.object(torch.ops.trtllm, "engram_adp_owner_push", side_effect=_spy_push_op):
            exchange.push(rnd_s, 0, tbl_adp_fp8)
            exchange.push(rnd_s, 1, tbl_adp_fp8)
        for li in range(2):
            _ = exchange.receive(rnd_s, li, zero_copy=False)
        torch.cuda.synchronize()
        # 2 ranks * 64 tokens * 12 local_heads = 1536 rows; rows_per_iter = 64 * 4 = 256 -> 6 CTAs.
        assert push_grid_rpt == [(6, 4), (6, 4)], f"expected [(6, 4), (6, 4)], got {push_grid_rpt}"

        del exchange
        ep2_ctx_p2p.reset_ep2_p2p_state()
        gc.collect()
        torch.cuda.synchronize()
        return None
    finally:
        ep2_ctx_p2p.reset_ep2_p2p_state()
        if saved_env is None:
            os.environ.pop("TRTLLM_ENGRAM_EP2_P2P", None)
        else:
            os.environ["TRTLLM_ENGRAM_EP2_P2P"] = saved_env
        gc.collect()
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()
