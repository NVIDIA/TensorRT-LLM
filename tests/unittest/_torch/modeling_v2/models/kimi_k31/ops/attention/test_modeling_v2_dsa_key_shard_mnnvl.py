# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""4-GPU MNNVL equivalence test for ``OneShotKeyShardMergeRemapKernel`` (``exchange_oneshot_remap``).

Runs on a 4-GPU NVLink tray (``WORLD = 4``) with real MNNVL multicast workspaces from
``get_key_shard_pruned_exchange`` and verifies on every rank:

1. ``exchange_oneshot_remap`` matches 3-launch ``exchange`` + ``dsa_topk_order_remap_into`` AND
   exact replicated global Top-2048 + ascending sort + KV-pool remap bit for bit across:
   - short fast path (``n_row <= 2048``, zero NVLink traffic),
   - ``kv = 32K`` (1 bitmap segment),
   - ``kv = 450K`` (2 bitmap segments, ``> 262,144``),
   - ``kv = 600K`` (3 bitmap segments, ``> 524,288``),
   - mixed short + multi-segment batches,
   - skewed rank distribution (``failing_only`` exact fallback),
   - all-zero ties (``+0.0`` vs ``-0.0``, full fallback).
2. Alternating ``exchange_oneshot_remap`` and 3-launch ``exchange`` calls on the SAME MNNVL
   workspace preserve ``state[0]`` slot parity, leave zero spin timeouts, and re-arm every
   Lamport word to ``0x80000000`` after every call.

MPI-spawning: under srun the pool hangs, so run it under ``mpirun -n 1`` without the Slurm/PMIx
environment.
"""

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("key-sharded 1-shot merge kernels are CuTe DSL kernels", allow_module_level=True)

__extra_import_path__ = ["../.."]
from _k31_utils import (  # noqa: E402 — needs the path declared above
    on_ranks,
    pickle_by_value,
    run_per_rank,
)

pickle_by_value(__name__)

WORLD = 4
LOCAL_K = 1024
TOPK = 2048
PAGE = 64
ROWS_MAX = 64
MAX_KV = 600_000
MAX_LOCAL = -(-(-(-MAX_KV // PAGE) // WORLD) // 4) * 4 * PAGE
POOL_SCALE = 24
POOL_LAYER = 7

pytestmark = on_ranks(WORLD, 100, 103, cutedsl=True)


def _local_count(n: int, rank: int, world: int) -> int:
    full = n // PAGE
    owned = max((full - rank + (world - 1)) // world, 0)
    part = (n - full * PAGE) if (full % world == rank) else 0
    return owned * PAGE + part


def _mkkey_cuda(scores_f32: torch.Tensor, tokens_i32: torch.Tensor) -> torch.Tensor:
    bits = scores_f32.contiguous().view(torch.int32)
    ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    ordered = torch.where(ordered == -(1 << 31), -(1 << 31) + 1, ordered)
    lo = ((1 << 32) - 1) - tokens_i32.to(torch.int64)
    return (ordered.to(torch.int64) << 32) | lo


def _build_case_tensors(
    kv_lens_list: list[int],
    next_n: int,
    mode: str,
    rank: int,
    seed: int,
    ex,
):
    """Populate ``ex.local_logits`` for this rank and build ``(kv_lens, local_topk, block_table, ref)``."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode_host import (  # noqa: E501
        run_varlen as gvr_topk_run_varlen,
    )

    batch = len(kv_lens_list)
    rows = batch * next_n
    max_kv = max(kv_lens_list)
    table_width = max((max_kv + PAGE - 1) // PAGE, 1)

    g_host = torch.Generator().manual_seed(seed + 999)
    bt_cpu = torch.randint(0, 40_000, (batch, table_width), generator=g_host, dtype=torch.int32)
    if table_width >= 32:
        bt_cpu[:, ::31] = -1
    block_table = bt_cpu.cuda()

    kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32, device="cuda")
    row_lens_list = []
    ref_out = torch.full((rows, TOPK), -1, dtype=torch.int32, device="cuda")
    ex.local_logits[:rows, :MAX_LOCAL].zero_()

    stride_factor = POOL_SCALE * PAGE
    layer_term = POOL_LAYER * PAGE

    for r in range(rows):
        b = r // next_n
        n_row = kv_lens_list[b] - next_n + 1 + (r % next_n)
        nl = _local_count(n_row, rank, WORLD)
        row_lens_list.append(nl)

        g_row = torch.Generator(device="cuda").manual_seed(seed * 1009 + r)
        scores = torch.randn((n_row,), generator=g_row, device="cuda", dtype=torch.float32)
        if mode == "boundary":
            scores.mul_(0.1)
            for pos in (
                0,
                31,
                32,
                262142,
                262143,
                262144,
                262145,
                524286,
                524287,
                524288,
                n_row - 1,
            ):
                if 0 <= pos < n_row:
                    scores[pos] = 100.0
        elif mode == "skewed":
            idx_all = torch.arange(n_row, device="cuda", dtype=torch.int32)
            scores[((idx_all // PAGE) % WORLD) == 0] += 10.0
        elif mode == "zeros":
            scores.zero_()
            scores[1::2] = -0.0
        elif mode == "pos_zero":
            scores.zero_()
        elif mode == "qnan":
            scores = torch.full((n_row,), 0x7FC00000, dtype=torch.int32, device="cuda").view(
                torch.float32
            )
        elif mode == "neginf":
            scores.fill_(float("-inf"))
        elif mode == "const_pos":
            scores.fill_(1.5)
        elif mode == "heavy_tie":
            scores.fill_(-1.0)
            spike_pos = torch.linspace(0, n_row - 1, steps=500, device="cuda").long()
            scores[spike_pos] = torch.linspace(1.0, 5.0, steps=500, device="cuda")
        elif mode == "bf16_mantissa_ties":
            scores.fill_(-2.0)
            top_idx = torch.linspace(0, n_row - 1, steps=2030, device="cuda").long()
            scores[top_idx] = 5.0
            tie_idx = torch.linspace(13, n_row - 17, steps=40, device="cuda").long()
            mant = torch.randint(1, 65000, (40,), generator=g_row, device="cuda", dtype=torch.int32)
            scores[tie_idx] = (0x3F800000 | mant).view(torch.float32)
        elif mode == "bf16_300_ties_subcase_c2":
            scores.fill_(-2.0)
            top_idx = torch.linspace(0, n_row - 1, steps=1900, device="cuda").long()
            scores[top_idx] = 5.0
            tie_idx = torch.linspace(7, n_row - 11, steps=350, device="cuda").long()
            mant = torch.randint(
                1, 65000, (350,), generator=g_row, device="cuda", dtype=torch.int32
            )
            scores[tie_idx] = (0x3F800000 | mant).view(torch.float32)
        elif mode == "wide_outlier_pass2":
            # Force >256 keys into a single Pass-1 adaptive bin via extreme negative outlier
            # so the 2nd adaptive narrowing pass is exercised end-to-end on real silicon.
            scores.fill_(-1e30)
            hi_idx = torch.linspace(0, n_row - 1, steps=1900, device="cuda").long()
            scores[hi_idx] = 100.0
            clus_idx = torch.linspace(5, n_row - 9, steps=500, device="cuda").long()
            scores[clus_idx] = 8.0 + torch.linspace(0.001, 0.5, steps=500, device="cuda")

        if nl > 0:
            li = torch.arange(nl, device="cuda", dtype=torch.int32)
            gidx = ((li >> 6) * WORLD + rank) * PAGE + (li & (PAGE - 1))
            ex.local_logits[r, :nl].copy_(scores[gidx.long()])

        # Exact replicated Top-2048 + ascending sort + KV-pool remap reference.
        if n_row <= TOPK:
            toks = torch.arange(max(n_row, 0), device="cuda", dtype=torch.int32)
        else:
            all_tok = torch.arange(n_row, device="cuda", dtype=torch.int32)
            keys = _mkkey_cuda(scores, all_tok)
            win_keys = torch.sort(keys, descending=True).values[:TOPK]
            toks = ((win_keys & 0xFFFFFFFF) ^ 0xFFFFFFFF).to(torch.int32).sort().values
        if toks.numel() > 0:
            pages = (toks >> 6).long()
            valid_p = pages < table_width
            entries = block_table[b, pages.clamp(max=table_width - 1)].long()
            mapped = entries * stride_factor + layer_term + (toks.long() & (PAGE - 1))
            valid = valid_p & (entries >= 0)
            ref_out[r, : toks.numel()] = torch.where(valid, mapped, torch.full_like(mapped, -1)).to(
                torch.int32
            )

    row_lens = torch.tensor(row_lens_list, dtype=torch.int32, device="cuda")
    local_topk = torch.full((rows, LOCAL_K), -1, dtype=torch.int32, device="cuda")
    max_local_row = max(max(row_lens_list), 256)
    max_local_row = -(-max_local_row // 256) * 256
    logits_view = ex.local_logits[:rows, :max_local_row]
    gvr_topk_run_varlen(
        logits_view,
        row_lens,
        local_topk,
        next_n=1,
        compress_ratio=1,
        max_seq_len=max_local_row,
    )
    return kv_lens, row_lens, local_topk, logits_view, block_table, ref_out


def _check_cross_rank_and_set(
    out: torch.Tensor, ref_out: torch.Tensor, ordered: bool, rank: int
) -> bool:
    from mpi4py import MPI

    if ordered:
        return bool(torch.equal(out, ref_out))
    if not bool(torch.equal(out.sort(dim=1).values, ref_out.sort(dim=1).values)):
        return False
    out0 = MPI.COMM_WORLD.bcast(out.cpu() if rank == 0 else None, root=0)
    return bool(torch.equal(out.cpu(), out0))


def _rank_equivalence(cases: list[tuple[str, list[int], int, str]], seed: int) -> dict:
    from mpi4py import MPI

    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dsa_key_shard_prune import (  # noqa: E501
        SENTINEL,
        get_key_shard_pruned_exchange,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dsa_topk_order_remap import (  # noqa: E501
        dsa_topk_order_remap_into,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode import (  # noqa: E501
        can_use_regclus_push,
        run_regclus_push,
    )
    from tensorrt_llm.mapping import Mapping

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    mapping = Mapping(world_size=WORLD, tp_size=WORLD, rank=rank, gpus_per_node=WORLD)
    ex = get_key_shard_pruned_exchange(mapping, ROWS_MAX, TOPK, MAX_LOCAL, LOCAL_K)
    assert ex.mc != 0, "expected real MNNVL multicast buffer"

    fails = []
    stride_factor = POOL_SCALE * PAGE

    for idx, (name, kv_lens_list, next_n, mode) in enumerate(cases):
        rows = len(kv_lens_list) * next_n
        kv_lens, row_lens, local_topk, logits_view, block_table, ref_out = _build_case_tensors(
            kv_lens_list, next_n, mode, rank, seed + idx * 17, ex
        )
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()

        for ord_flag in (False, True):
            fb_before = int(ex.state[2])
            cnt_before = int(ex.state[0])
            out_oneshot = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
            ex.exchange_oneshot_remap(
                local_topk,
                logits_view,
                kv_lens,
                next_n,
                out_oneshot,
                block_table,
                PAGE,
                POOL_LAYER,
                stride_factor,
                ordered=ord_flag,
            )
            torch.cuda.synchronize()
            MPI.COMM_WORLD.Barrier()

            if not _check_cross_rank_and_set(out_oneshot, ref_out, ord_flag, rank):
                fails.append((name, f"oneshot_ord{int(ord_flag)}_vs_ref"))
            if int(ex.state[0]) != cnt_before + 1:
                fails.append((name, "oneshot_state0", int(ex.state[0]), cnt_before + 1))
            if int(ex.state[1]) != 0 or int(ex.state[3]) != 0:
                fails.append((name, "oneshot_state_err", ex.state.tolist()))
            if not bool((ex.lamport == SENTINEL).all()):
                fails.append((name, "oneshot_not_rearmed"))
            if (
                mode in ("skewed", "zeros", "pos_zero", "qnan", "neginf", "const_pos", "heavy_tie")
                and int(ex.state[2]) <= fb_before
            ):
                fails.append((name, "oneshot_expected_fallback", int(ex.state[2]), fb_before))
            MPI.COMM_WORLD.Barrier()

        # Exercise fused GvrRegClusPush -> OneShot(pre_pushed=True) whenever reg_clus serves this shape.
        env_epush = 65_536
        if max(kv_lens_list) <= env_epush * WORLD:
            tpl_ep = can_use_regclus_push(rows, ex.local_width, LOCAL_K, env_epush, WORLD)
            if tpl_ep is not None:
                lv_ep = ex.local_logits[:rows, :env_epush]
                for ord_flag in (False, True):
                    cnt_ep = int(ex.state[0])
                    out_ep = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
                    run_regclus_push(tpl_ep, lv_ep, row_lens, env_epush, ex, kv_lens, next_n)
                    ex.exchange_oneshot_remap(
                        None,
                        lv_ep,
                        kv_lens,
                        next_n,
                        out_ep,
                        block_table,
                        PAGE,
                        POOL_LAYER,
                        stride_factor,
                        pre_pushed=True,
                        ordered=ord_flag,
                    )
                    torch.cuda.synchronize()
                    MPI.COMM_WORLD.Barrier()
                    if not _check_cross_rank_and_set(out_ep, ref_out, ord_flag, rank):
                        fails.append((name, f"epush_ord{int(ord_flag)}_vs_ref"))
                    if int(ex.state[0]) != cnt_ep + 1:
                        fails.append((name, "epush_state0", int(ex.state[0]), cnt_ep + 1))
                    if int(ex.state[1]) != 0 or int(ex.state[3]) != 0:
                        fails.append((name, "epush_state_err", ex.state.tolist()))
                    if not bool((ex.lamport == SENTINEL).all()):
                        fails.append((name, "epush_not_rearmed"))
                    MPI.COMM_WORLD.Barrier()

        # Compare bit-exact against 3-launch exchange + dsa_topk_order_remap_into on the SAME
        # MNNVL workspace (also tests oneshot -> 3-launch slot-parity handoff!).
        cnt_before_3 = int(ex.state[0])
        out_3launch = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
        ex.exchange(local_topk, kv_lens, next_n, out_3launch)
        dsa_topk_order_remap_into(
            out_3launch,
            out_3launch,
            None,
            block_table,
            PAGE,
            stride_factor,
            POOL_LAYER,
            rows_per_req=next_n,
        )
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()

        if not torch.equal(out_oneshot, out_3launch):
            fails.append((name, "oneshot_vs_3launch"))
        if not torch.equal(out_3launch, ref_out):
            fails.append((name, "3launch_vs_ref"))
        if int(ex.state[0]) != cnt_before_3 + 1:
            fails.append((name, "3launch_state0", int(ex.state[0]), cnt_before_3 + 1))
        if int(ex.state[1]) != 0 or int(ex.state[3]) != 0:
            fails.append((name, "3launch_state_err", ex.state.tolist()))
        if not bool((ex.lamport == SENTINEL).all()):
            fails.append((name, "3launch_not_rearmed"))
        MPI.COMM_WORLD.Barrier()

    return dict(rank=rank, fails=fails)


def _rank_alternating_interop(seed: int) -> dict:
    """Alternate 1-shot (unord/ord/epush) and 3-launch calls across varying shapes without rearm."""
    from mpi4py import MPI

    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dsa_key_shard_prune import (  # noqa: E501
        SENTINEL,
        KeyShardPrunedExchange,
        get_key_shard_pruned_exchange,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dsa_topk_order_remap import (  # noqa: E501
        dsa_topk_order_remap_into,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode import (  # noqa: E501
        can_use_regclus_push,
        run_regclus_push,
    )
    from tensorrt_llm.mapping import Mapping

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    mapping = Mapping(world_size=WORLD, tp_size=WORLD, rank=rank, gpus_per_node=WORLD)
    ex = get_key_shard_pruned_exchange(mapping, ROWS_MAX, TOPK, MAX_LOCAL, LOCAL_K)

    schedule = [
        ("oneshot_unord", [450_000], 8, "randn"),
        ("epush_unord", [262_144], 8, "boundary"),
        ("3launch", [32_768, 600_000], 8, "boundary"),
        ("oneshot_ord", [200], 5, "randn"),
        ("oneshot_unord", [600_000, 500, 450_000, 32_768], 8, "randn"),
        ("epush_ord", [262_144, 262_144], 8, "bf16_mantissa_ties"),
        ("oneshot_unord", [262_144] * 8, 8, "randn"),
        ("3launch", [450_000], 4, "skewed"),
        ("oneshot_unord", [450_000], 8, "skewed"),
        ("oneshot_unord", [320_000] * 12, 5, "const_pos"),
        ("3launch", [262_144] * 8, 6, "randn"),
    ]
    fails = []
    stride_factor = POOL_SCALE * PAGE

    for step, (kind, kv_lens_list, next_n, mode) in enumerate(schedule):
        rows = len(kv_lens_list) * next_n
        kv_lens, row_lens, local_topk, logits_view, block_table, ref_out = _build_case_tensors(
            kv_lens_list, next_n, mode, rank, seed + step * 31, ex
        )
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()

        cnt0 = int(ex.state[0])
        out = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
        expect_ord = kind in ("oneshot_ord", "epush_ord", "3launch")
        if kind in ("oneshot_unord", "oneshot_ord"):
            ex.exchange_oneshot_remap(
                local_topk,
                logits_view,
                kv_lens,
                next_n,
                out,
                block_table,
                PAGE,
                POOL_LAYER,
                stride_factor,
                ordered=(kind == "oneshot_ord"),
            )
        elif kind in ("epush_unord", "epush_ord"):
            env_ep = 65_536
            tpl_ep = can_use_regclus_push(rows, ex.local_width, LOCAL_K, env_ep, WORLD)
            assert tpl_ep is not None
            lv_ep = ex.local_logits[:rows, :env_ep]
            run_regclus_push(tpl_ep, lv_ep, row_lens, env_ep, ex, kv_lens, next_n)
            ex.exchange_oneshot_remap(
                None,
                lv_ep,
                kv_lens,
                next_n,
                out,
                block_table,
                PAGE,
                POOL_LAYER,
                stride_factor,
                pre_pushed=True,
                ordered=(kind == "epush_ord"),
            )
        else:
            ex.exchange(local_topk, kv_lens, next_n, out)
            dsa_topk_order_remap_into(
                out,
                out,
                None,
                block_table,
                PAGE,
                stride_factor,
                POOL_LAYER,
                rows_per_req=next_n,
            )
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()

        if not _check_cross_rank_and_set(out, ref_out, expect_ord, rank):
            fails.append((step, kind, "mismatch_vs_ref"))
        if int(ex.state[0]) != cnt0 + 1:
            fails.append((step, kind, "state0", int(ex.state[0]), cnt0 + 1))
        if int(ex.state[1]) != 0 or int(ex.state[3]) != 0:
            fails.append((step, kind, "state_err", ex.state.tolist()))
        if not bool((ex.lamport == SENTINEL).all()):
            fails.append((step, kind, "not_rearmed"))
        MPI.COMM_WORLD.Barrier()

    # Also exercise the unicast peer-mapping path (mc=0) for both regular & epilogue-push 1-shot.
    ex_uc = KeyShardPrunedExchange(ex.buffers, rank, ROWS_MAX, TOPK, MAX_LOCAL, LOCAL_K, mc=0)
    kv_lens, row_lens, local_topk, logits_view, block_table, ref_out = _build_case_tensors(
        [262_144], 8, "boundary", rank, seed + 777, ex_uc
    )
    torch.cuda.synchronize()
    MPI.COMM_WORLD.Barrier()
    out_uc = torch.full((8, TOPK), -7, dtype=torch.int32, device="cuda")
    ex_uc.exchange_oneshot_remap(
        local_topk,
        logits_view,
        kv_lens,
        8,
        out_uc,
        block_table,
        PAGE,
        POOL_LAYER,
        stride_factor,
        ordered=False,
    )
    torch.cuda.synchronize()
    MPI.COMM_WORLD.Barrier()
    if not _check_cross_rank_and_set(out_uc, ref_out, False, rank):
        fails.append(("uc_mc0", "mismatch_vs_ref"))
    if int(ex_uc.state[0]) != 1 or int(ex_uc.state[1]) != 0 or int(ex_uc.state[3]) != 0:
        fails.append(("uc_mc0", "state_err", ex_uc.state.tolist()))
    if not bool((ex_uc.lamport == SENTINEL).all()):
        fails.append(("uc_mc0", "not_rearmed"))
    MPI.COMM_WORLD.Barrier()

    env_ep = 65_536
    tpl_uc = can_use_regclus_push(8, ex_uc.local_width, LOCAL_K, env_ep, WORLD)
    assert tpl_uc is not None
    lv_uc = ex_uc.local_logits[:8, :env_ep]
    out_uc_ep = torch.full((8, TOPK), -7, dtype=torch.int32, device="cuda")
    run_regclus_push(tpl_uc, lv_uc, row_lens, env_ep, ex_uc, kv_lens, 8)
    ex_uc.exchange_oneshot_remap(
        None,
        lv_uc,
        kv_lens,
        8,
        out_uc_ep,
        block_table,
        PAGE,
        POOL_LAYER,
        stride_factor,
        pre_pushed=True,
        ordered=False,
    )
    torch.cuda.synchronize()
    MPI.COMM_WORLD.Barrier()
    if not _check_cross_rank_and_set(out_uc_ep, ref_out, False, rank):
        fails.append(("uc_mc0_epush", "mismatch_vs_ref"))
    if int(ex_uc.state[0]) != 2 or int(ex_uc.state[1]) != 0 or int(ex_uc.state[3]) != 0:
        fails.append(("uc_mc0_epush", "state_err", ex_uc.state.tolist()))
    if not bool((ex_uc.lamport == SENTINEL).all()):
        fails.append(("uc_mc0_epush", "not_rearmed"))

    return dict(rank=rank, fails=fails)


_EQUIV_CASES = [
    ("short_fast_200", [200], 5, "randn"),
    ("short_fast_2048", [2048], 8, "randn"),
    ("short_local_3000", [3000], 8, "randn"),
    ("seg1_32k", [32_768, 32_768], 8, "randn"),
    ("seg2_262k_epush", [262_144], 8, "boundary"),
    ("seg2_450k", [450_000], 8, "boundary"),
    ("seg3_600k", [600_000], 8, "boundary"),
    ("mixed_short_and_600k", [500, 600_000, 2048, 450_000], 8, "randn"),
    ("bf16_mantissa_ties", [131_072], 8, "bf16_mantissa_ties"),
    ("bf16_300_ties_c2", [131_072], 8, "bf16_300_ties_subcase_c2"),
    ("wide_outlier_pass2", [262_144], 8, "wide_outlier_pass2"),
    ("skewed_failing_only_450k", [450_000], 5, "skewed"),
    ("zeros_full_fallback", [32_768], 5, "zeros"),
    ("all_pos_zero_32k", [32_768], 5, "pos_zero"),
    ("all_qnan_320k", [320_000], 5, "qnan"),
    ("all_neginf_320k", [320_000], 5, "neginf"),
    ("all_const_450k", [450_000], 5, "const_pos"),
    ("heavy_tie_320k", [320_000], 5, "heavy_tie"),
    ("c44_m48_256k", [262_144] * 8, 6, "randn"),
    ("c104_m60_256k", [262_144] * 12, 5, "randn"),
    (
        "max_oneshot_m64_boundary",
        [360_448, 2048, 450_000, 600_000, 32_768, 262_144, 500, 196_608],
        8,
        "boundary",
    ),
    ("max_oneshot_m64_heavy_tie", [131_072] * 8, 8, "heavy_tie"),
]


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
def test_oneshot_mnnvl_bit_exact_equivalence(mpi_pool_executor) -> None:
    results = run_per_rank(mpi_pool_executor, _rank_equivalence, _EQUIV_CASES, 202648, world=WORLD)
    for r in results:
        assert not r["fails"], r


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
def test_oneshot_and_3launch_alternating_interop(mpi_pool_executor) -> None:
    results = run_per_rank(mpi_pool_executor, _rank_alternating_interop, 202699, world=WORLD)
    for r in results:
        assert not r["fails"], r
