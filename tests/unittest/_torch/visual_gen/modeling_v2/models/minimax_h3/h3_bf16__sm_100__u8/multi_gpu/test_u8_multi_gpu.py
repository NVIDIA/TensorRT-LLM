# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tensorrt_llm._utils import get_sm_version


def _is_sm100_multi_gpu(world_size: int) -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= world_size
        and get_sm_version() == 100
    )


def _collective_qkv_sdpa_reference(
    per_rank_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    weight: torch.Tensor,
    norm_q: torch.Tensor,
    norm_k: torch.Tensor,
    *,
    rank: int,
    valid_seq_len: int,
    scale: float,
    shard_rows: tuple[int, ...],
) -> torch.Tensor:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.rope import (
        apply_minimax_h3_rotary_emb,
    )

    num_heads, head_dim = 56, 128
    hd = num_heads * head_dim

    def _rms(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        return (tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(
            torch.bfloat16
        )

    qs, ks, vs = [], [], []
    for x_r, cos_r, sin_r in per_rank_inputs:
        qkv = F.linear(x_r.float(), weight.float()).to(torch.bfloat16)
        s_r = x_r.shape[0]
        q = apply_minimax_h3_rotary_emb(
            _rms(qkv[:, :hd].view(1, s_r, num_heads, head_dim), norm_q), cos_r, sin_r
        )
        k = apply_minimax_h3_rotary_emb(
            _rms(qkv[:, hd : 2 * hd].view(1, s_r, num_heads, head_dim), norm_k), cos_r, sin_r
        )
        v = qkv[:, 2 * hd :].view(1, s_r, num_heads, head_dim)
        qs.append(q)
        ks.append(k)
        vs.append(v)
    q_all = torch.cat(qs, dim=1)
    k_all = torch.cat(ks, dim=1)
    v_all = torch.cat(vs, dim=1)
    s_total = q_all.shape[1]
    s_run = min(valid_seq_len, s_total)
    out = (
        F.scaled_dot_product_attention(
            q_all[:, :s_run].transpose(1, 2).float(),
            k_all[:, :s_run].transpose(1, 2).float(),
            v_all[:, :s_run].transpose(1, 2).float(),
            scale=scale,
        )
        .transpose(1, 2)
        .to(torch.bfloat16)
    )
    if s_run < s_total:
        out = F.pad(out, (0, 0, 0, 0, 0, s_total - s_run))
    row_start = sum(shard_rows[:rank])
    row_end = row_start + shard_rows[rank]
    return out[:, row_start:row_end, :, :].contiguous()


def _check_u8_multi_gpu_ops(rank: int, init_method: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    from types import SimpleNamespace

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.components import (
        sequence_sharder as seq_sharder_mod,
    )

    H3SequenceSharder = seq_sharder_mod.H3SequenceSharder
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        dit_attn_ce_scatter as ce_scatter_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        fmha_delegation as fmha_deleg,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        qkv_qk_rope_p2p_cute as qkv_kernel,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.dit_attn_cute import (
        SCALE,
        can_dispatch,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.qkv_qk_rope import (
        h3_qkv_qk_norm_rope_p2p,
        h3_ulysses_qkv_fmha_out_p2p,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.ulysses_qkv import (
        cleanup_ulysses_p2p_workspaces,
        h3_ulysses_p2p_out,
        h3_ulysses_p2p_qkv,
        register_ulysses_p2p_group,
        ulysses_qkv_all_to_all,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.runtime_state import (
        U8RuntimeState,
        u8_runtime_state_context,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.text_encoder_tp import (
        _projection_reduce,
    )

    HEAD_DIM, K_DIM = qkv_kernel.HEAD_DIM, qkv_kernel.K_DIM
    N_QKV, ROT = qkv_kernel.N_QKV, qkv_kernel.ROT

    world_size = 8
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=180),
    )
    state = U8RuntimeState()
    group_name = dist.group.WORLD.group_name
    tp4_groups = [dist.new_group(ranks=[0, 1, 2, 3]), dist.new_group(ranks=[4, 5, 6, 7])]
    try:
        with u8_runtime_state_context(state):
            group = dist.group.WORLD
            register_ulysses_p2p_group(group_name, group)

            for cell in ulysses_qkv_all_to_all.CELLS:
                spec = cell.spec
                heads = ((spec["heads"] + world_size - 1) // world_size) * world_size
                per_rank = []
                for src in range(world_size):
                    gen = torch.Generator().manual_seed(10 + src)
                    data = torch.randn(3, 1, 4, heads, spec["dim"], generator=gen)
                    per_rank.append(data.to(device=device, dtype=spec["dtype"]).unbind(0))
                q, k, v = per_rank[rank]
                for hnd in (False, True):
                    actual = ulysses_qkv_all_to_all(q, k, v, group, hnd)
                    expected = ulysses_qkv_all_to_all.reference(per_rank, rank, hnd)
                    for got, want in zip(actual, expected, strict=True):
                        torch.testing.assert_close(got, want, rtol=0, atol=0)

            for cell in h3_ulysses_p2p_qkv.CELLS:
                spec = cell.spec
                heads_first = spec["heads_first"]
                per_rank = []
                for src in range(world_size):
                    gen = torch.Generator().manual_seed(20 + src)
                    data = torch.randn(3, 1, 16, spec["heads"], spec["dim"], generator=gen)
                    per_rank.append(data.to(device=device, dtype=torch.bfloat16).unbind(0))
                q, k, v = per_rank[rank]
                assert h3_ulysses_p2p_qkv.can_use(
                    q, k, v, group_name=group_name, world_size=world_size
                )
                h3_ulysses_p2p_qkv.is_valid(q, k, v, group_name, heads_first, world_size)
                actual = h3_ulysses_p2p_qkv(q, k, v, group_name, heads_first, world_size)
                expected = h3_ulysses_p2p_qkv.reference(per_rank, rank, heads_first)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

            for cell in h3_ulysses_p2p_out.CELLS:
                spec = cell.spec
                heads_first = spec["heads_first"]
                local_rows = 16
                seq = local_rows * world_size
                s_in = seq - 7 if spec["trimmed"] else seq
                per_rank_out = []
                for src in range(world_size):
                    gen = torch.Generator().manual_seed(30 + src)
                    shape = (
                        (1, spec["local_heads"], s_in, spec["dim"])
                        if heads_first
                        else (1, s_in, spec["local_heads"], spec["dim"])
                    )
                    per_rank_out.append(
                        torch.randn(*shape, generator=gen).to(device=device, dtype=torch.bfloat16)
                    )
                out_in = per_rank_out[rank]
                assert h3_ulysses_p2p_out.can_use(
                    out_in, group_name=group_name, world_size=world_size
                )
                h3_ulysses_p2p_out.is_valid(out_in, group_name, heads_first, local_rows, world_size)
                actual = h3_ulysses_p2p_out(out_in, group_name, heads_first, local_rows, world_size)
                expected = h3_ulysses_p2p_out.reference(per_rank_out, rank, heads_first, local_rows)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

            gen_w = torch.Generator().manual_seed(50)
            weight = (torch.randn(N_QKV, K_DIM, generator=gen_w) * 0.02).to(
                device=device, dtype=torch.bfloat16
            )
            norm_q = (torch.randn(HEAD_DIM, generator=gen_w) * 0.5 + 1.0).to(
                device=device, dtype=torch.bfloat16
            )
            norm_k = (torch.randn(HEAD_DIM, generator=gen_w) * 0.5 + 1.0).to(
                device=device, dtype=torch.bfloat16
            )
            for cell in h3_qkv_qk_norm_rope_p2p.CELLS:
                tokens = min(cell.spec["tokens"], 256)
                per_rank_inputs = []
                for src in range(world_size):
                    gen_i = torch.Generator().manual_seed(60 + src)
                    x_r = (torch.randn(tokens, K_DIM, generator=gen_i) * 0.2).to(
                        device=device, dtype=torch.bfloat16
                    )
                    angles = torch.randn(tokens, ROT, generator=gen_i).to(
                        device=device, dtype=torch.float32
                    )
                    per_rank_inputs.append((x_r, angles.cos(), angles.sin()))
                x, cos, sin = per_rank_inputs[rank]
                for heads_first in (True, False):
                    h3_qkv_qk_norm_rope_p2p.is_valid(
                        x,
                        weight,
                        norm_q,
                        norm_k,
                        cos,
                        sin,
                        group_name,
                        heads_first=heads_first,
                    )
                    actual = h3_qkv_qk_norm_rope_p2p(
                        x,
                        weight,
                        norm_q,
                        norm_k,
                        cos,
                        sin,
                        group_name,
                        heads_first=heads_first,
                    )
                    expected = h3_qkv_qk_norm_rope_p2p.reference(
                        per_rank_inputs,
                        weight,
                        norm_q,
                        norm_k,
                        rank,
                        heads_first=heads_first,
                    )
                    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)

            # Standalone 8-GPU 2-CTA DiT attention + direct P2P/CE output scatter (valid_seq >= 2048).
            local_rows = 288
            total_seq = local_rows * world_size
            valid_seq = total_seq - 17
            per_rank_qkv_nhd = []
            for src in range(world_size):
                gen_a = torch.Generator().manual_seed(70 + src)
                qkv_r = (torch.randn(3, 1, total_seq, 7, HEAD_DIM, generator=gen_a) * 0.2).to(
                    device=device, dtype=torch.bfloat16
                )
                per_rank_qkv_nhd.append(qkv_r.unbind(0))
            q_r, k_r, v_r = per_rank_qkv_nhd[rank]
            assert can_dispatch(
                q_r[:, :valid_seq], k_r[:, :valid_seq], v_r[:, :valid_seq], scale=SCALE
            )
            out_ce_p2p = ce_scatter_kernel.h3_dit_attn_ce_out_p2p(
                q_r, k_r, v_r, group_name, local_rows, world_size, SCALE, valid_seq_len=valid_seq
            )
            per_rank_sdpa = []
            for q_s, k_s, v_s in per_rank_qkv_nhd:
                o_s = (
                    F.scaled_dot_product_attention(
                        q_s[:, :valid_seq].transpose(1, 2).float(),
                        k_s[:, :valid_seq].transpose(1, 2).float(),
                        v_s[:, :valid_seq].transpose(1, 2).float(),
                        scale=SCALE,
                    )
                    .transpose(1, 2)
                    .to(torch.bfloat16)
                )
                per_rank_sdpa.append(o_s)
            ref_ce_p2p = h3_ulysses_p2p_out.reference(
                per_rank_sdpa, rank, heads_first=False, local_rows=local_rows
            )
            torch.testing.assert_close(out_ce_p2p, ref_ce_p2p, rtol=2e-2, atol=2e-2)

            # End-to-end 8-GPU fused QKV -> 2-CTA DiT attn -> direct-P2P/CE/tail-P2P scatter
            # (both uniform and uneven shard_rows with an active 2-CTA asymmetric delegation plan),
            # plus fused QKV -> FlashInfer FMHA -> P2P out (uniform and delegated ragged + CE W0).
            for shard_rows in (
                (288,) * world_size,
                (288, 320, 288, 256, 288, 320, 288, 256),
            ):
                s_tot = sum(shard_rows)
                v_seq = s_tot - 17
                spec_str = ",".join(str(r) for r in shard_rows) if len(set(shard_rows)) > 1 else ""
                per_rank_inputs = []
                for src, m_r in enumerate(shard_rows):
                    gen_i = torch.Generator().manual_seed(90 + src + (1 if spec_str else 0))
                    x_r = (torch.randn(m_r, K_DIM, generator=gen_i) * 0.15).to(
                        device=device, dtype=torch.bfloat16
                    )
                    angles = torch.randn(m_r, ROT, generator=gen_i).to(
                        device=device, dtype=torch.float32
                    )
                    per_rank_inputs.append((x_r, angles.cos(), angles.sin()))
                x, cos, sin = per_rank_inputs[rank]
                ref_out = _collective_qkv_sdpa_reference(
                    per_rank_inputs,
                    weight,
                    norm_q,
                    norm_k,
                    rank=rank,
                    valid_seq_len=v_seq,
                    scale=SCALE,
                    shard_rows=shard_rows,
                )

                # Clear any active plan first -> uniform 2-CTA DiT attn + direct/tail P2P path.
                state.fmha_active_plans.pop(group_name, None)
                dit_out = ce_scatter_kernel.h3_ulysses_qkv_dit_attn_out_p2p(
                    x,
                    weight,
                    norm_q,
                    norm_k,
                    cos,
                    sin,
                    group_name,
                    SCALE,
                    s_total=s_tot,
                    valid_seq_len=v_seq,
                    shard_rows_spec=spec_str,
                )
                torch.testing.assert_close(dit_out, ref_out, rtol=3e-2, atol=3e-2)

                # Baseline uniform FlashInfer NHD P2P fast path.
                fmha_uniform_out = h3_ulysses_qkv_fmha_out_p2p(
                    x,
                    weight,
                    norm_q,
                    norm_k,
                    cos,
                    sin,
                    group_name,
                    SCALE,
                    s_total=s_tot,
                    valid_seq_len=v_seq,
                    shard_rows_spec=spec_str,
                )
                torch.testing.assert_close(fmha_uniform_out, ref_out, rtol=3e-2, atol=3e-2)

                # Explicit asymmetric FMHA delegation plan (verifies real cross-rank delegation).
                fake_times = (1.35, 1.30, 1.00, 0.95, 0.95, 0.95, 0.95, 0.95)
                num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
                cta_2cta = fmha_deleg.compute_optimal_cta_allocation(
                    fake_times,
                    valid_seq_len=v_seq,
                    num_heads=56,
                    num_sms=num_sms,
                    tile_m=256,
                    alloc_mode="powercap",
                    max_donors=2,
                    min_gain_frac=0.0,
                )
                assert cta_2cta is not None
                plan_2cta = fmha_deleg.build_fmha_delegation_plan(
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    valid_seq_len=v_seq,
                    fmha_times_ms=fake_times,
                    cta_allocation=cta_2cta,
                    num_heads=56,
                    head_dim=HEAD_DIM,
                    num_sms=num_sms,
                    tile_m=256,
                    exec_mode="ragged",
                    ce_heads=0,
                    q_pad_align=256,
                    build_2cta_tables=True,
                )
                assert len(plan_2cta.delegated_heads) > 0
                state.fmha_active_plans[group_name] = plan_2cta
                dit_deleg_out = ce_scatter_kernel.h3_ulysses_qkv_dit_attn_out_p2p(
                    x,
                    weight,
                    norm_q,
                    norm_k,
                    cos,
                    sin,
                    group_name,
                    SCALE,
                    s_total=s_tot,
                    valid_seq_len=v_seq,
                    shard_rows_spec=spec_str,
                )
                torch.testing.assert_close(dit_deleg_out, ref_out, rtol=3e-2, atol=3e-2)

                cta_fi = fmha_deleg.compute_optimal_cta_allocation(
                    fake_times,
                    valid_seq_len=v_seq,
                    num_heads=56,
                    num_sms=num_sms,
                    alloc_mode="powercap",
                    max_donors=2,
                    ce_heads=3,
                    min_gain_frac=0.0,
                )
                assert cta_fi is not None
                plan_fi = fmha_deleg.build_fmha_delegation_plan(
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    valid_seq_len=v_seq,
                    fmha_times_ms=fake_times,
                    cta_allocation=cta_fi,
                    num_heads=56,
                    head_dim=HEAD_DIM,
                    num_sms=num_sms,
                    exec_mode="ragged",
                    ce_heads=3,
                )
                assert len(plan_fi.delegated_heads) > 0
                state.fmha_active_plans[group_name] = plan_fi
                fmha_deleg_out = h3_ulysses_qkv_fmha_out_p2p(
                    x,
                    weight,
                    norm_q,
                    norm_k,
                    cos,
                    sin,
                    group_name,
                    SCALE,
                    s_total=s_tot,
                    valid_seq_len=v_seq,
                    shard_rows_spec=spec_str,
                )
                torch.testing.assert_close(fmha_deleg_out, ref_out, rtol=3e-2, atol=3e-2)
                state.fmha_active_plans.pop(group_name, None)

            # Sequence sharder uneven 8-GPU gather round-trip.
            from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping

            vgm = VisualGenMapping(world_size=8, rank=rank, tp_size=1, ulysses_size=8)
            sharder = H3SequenceSharder(vgm, num_attention_heads=56)
            counts = (5, 4, 5, 3, 5, 4, 5, 3)
            tot_c = sum(counts)
            full_seq = torch.arange(tot_c * 8, device=device, dtype=torch.bfloat16).view(
                1, tot_c, 8
            )
            r0 = sum(counts[:rank])
            gathered_seq = sharder.gather(
                full_seq[:, r0 : r0 + counts[rank]], dim=1, unpad_to=tot_c, shard_rows=counts
            )
            torch.testing.assert_close(gathered_seq, full_seq, rtol=0, atol=0)

            # Text encoder TP4 row-parallel FP32-partial reduction across two 4-GPU subgroups.
            tp_group = tp4_groups[rank // 4]
            tp_rank = rank % 4
            gen_tp = torch.Generator().manual_seed(200)
            x_full = (torch.randn(16, 256, generator=gen_tp) * 0.25).to(
                device=device, dtype=torch.bfloat16
            )
            w_full = (torch.randn(128, 256, generator=gen_tp) * 0.1).to(
                device=device, dtype=torch.bfloat16
            )
            x_shard = x_full.chunk(4, dim=1)[tp_rank].contiguous()
            w_shard = w_full.chunk(4, dim=1)[tp_rank].contiguous()
            reduce_stub = SimpleNamespace(process_group=tp_group)
            tp_out = _projection_reduce(x_shard, w_shard, None, reduce_stub, fp32_partials=True)
            tp_ref = F.linear(x_full.float(), w_full.float()).to(torch.bfloat16)
            torch.testing.assert_close(tp_out, tp_ref, rtol=1e-2, atol=1e-2)

            dist.barrier()
            cleanup_ulysses_p2p_workspaces(group_name)
    finally:
        state.cleanup()
        dist.destroy_process_group()


@pytest.mark.no_xdist
def test_u8_multi_gpu_ops_match_reference(tmp_path, monkeypatch) -> None:
    if not _is_sm100_multi_gpu(8):
        pytest.skip("Requires 8 SM100 CUDA GPUs")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    mp.spawn(_check_u8_multi_gpu_ops, args=((tmp_path / "u8_rendezvous").as_uri(),), nprocs=8)
