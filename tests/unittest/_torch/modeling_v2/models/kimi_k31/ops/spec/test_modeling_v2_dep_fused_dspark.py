# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical parity for four-peer DEP DSpark MLP and narrow SWA graph replay."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import dep_fused_dspark
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dep_fused_dspark import (
    _four_peer_mlp_activation,
    _four_peer_mlp_down,
)


@pytest.mark.cpu_only
@pytest.mark.parametrize("world,batch", [(32, 4), (40, 12)])
def test_mlp_exchange_needs_agreement_and_space(world, batch):
    group = SimpleNamespace(
        first_rank=16,
        max_rows=40 if batch == 4 else 72,
        qkvg_owner_ptrs=object(),
        verify_metadata_width=world,
        draft_column_flags=None,
    )
    if batch == 12:
        group.draft_column_flags = ((), ())
        group.output = torch.empty((315, 12288), dtype=torch.bfloat16, device="meta")
    spec = SimpleNamespace(
        is_ragged_verify=False,
        runtime_draft_len=5,
        all_rank_num_seqs=[batch] * world,
        all_rank_num_gens=[batch] * world,
        all_rank_draft_lens=[5] * world,
        all_rank_num_tokens=[6 * batch] * world,
    )
    cfg = SimpleNamespace(extra_attrs={"kimi_k31_nvfp4_kda_verify_group": group})
    processor = dep_fused_dspark._K31TrayDraftLogitsProcessor(
        None, None, SimpleNamespace(model_config=cfg), spec
    )
    spec.all_rank_num_seqs[3] = 1
    assert processor.uniform_mlp_group(batch, 5) is group
    spec.all_rank_num_seqs[19] = 1
    assert processor.uniform_mlp_group(batch, 5) is None
    spec.all_rank_num_seqs[19] = batch
    if batch == 4:
        group.max_rows -= 1
    else:
        group.output = group.output[:256]
    assert processor.uniform_mlp_group(batch, 5) is None


class _ToySwiGLUMlp(nn.Module):
    """Exact BF16 gate/up + SwiGLU + down MLP matching the DSpark draft block."""

    def __init__(self, hidden: int, intermediate: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.gate_up_proj.weight.copy_(
                (torch.randn(2 * intermediate, hidden, generator=gen) * 0.02).to(torch.bfloat16)
            )
            self.down_proj.weight.copy_(
                (torch.randn(hidden, intermediate, generator=gen) * 0.02).to(torch.bfloat16)
            )

    @staticmethod
    def _apply_activation(x: torch.Tensor) -> torch.Tensor:
        gate, up = x.chunk(2, dim=-1)
        return (F.silu(gate.float()) * up.float()).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self._apply_activation(self.gate_up_proj(x)))


@pytest.mark.cpu_only
@pytest.mark.parametrize("batch", [5, 6, 12])
@torch.no_grad()
def test_four_peer_mlp_numerical_parity(monkeypatch: pytest.MonkeyPatch, batch: int) -> None:
    """Four-peer gate/up and down column sharding matches local layer.mlp(x) on every rank."""
    rows = batch * 5
    mlp = _ToySwiGLUMlp(7168, 14336, seed=310 + batch)
    gen = torch.Generator().manual_seed(710 + batch)
    rank_inputs = [
        (torch.randn(rows, 7168, generator=gen) * 0.25).to(torch.bfloat16) for _ in range(4)
    ]
    gathered_inputs = torch.cat(rank_inputs, dim=0)

    # 1. Exercise the gather/collect path (draft_column_flags=None).
    gate_outputs = [torch.empty((4 * rows, 3584), dtype=torch.bfloat16) for _ in range(4)]

    class _SimGroup:
        def __init__(self, rank: int, peer_outputs: list[torch.Tensor], gathered: torch.Tensor):
            self.rank = rank
            self.draft_column_flags = None
            self._peer_outputs = peer_outputs
            self._gathered = gathered

        def gather(self, x: torch.Tensor, counts: tuple[int, ...], columns: int):
            del x, counts, columns
            return self._gathered, self._peer_outputs

        def collect(self, counts: tuple[int, ...], outputs: list[torch.Tensor]):
            del counts
            start = self.rank * rows
            return [buf[start : start + rows] for buf in outputs]

    for r in range(4):
        grp = _SimGroup(r, gate_outputs, gathered_inputs)
        # Fill rank r's shard in gate_outputs[r].
        _four_peer_mlp_activation(grp, mlp, rank_inputs[r])
    acts_by_rank = [
        torch.cat([gate_outputs[p][r * rows : (r + 1) * rows] for p in range(4)], dim=1)
        for r in range(4)
    ]

    down_outputs = [torch.empty((4 * rows, 1792), dtype=torch.bfloat16) for _ in range(4)]
    gathered_acts = torch.cat(acts_by_rank, dim=0)
    for r in range(4):
        grp = _SimGroup(r, down_outputs, gathered_acts)
        _four_peer_mlp_down(grp, acts_by_rank[r], mlp.down_proj.weight)
    outs_collect = [
        torch.cat([down_outputs[p][r * rows : (r + 1) * rows] for p in range(4)], dim=1)
        for r in range(4)
    ]

    # 2. Exercise the direct exchange_mlp_columns path (draft_column_flags set).
    replicated_shards: dict[int, torch.Tensor] = {}
    down_shards: dict[int, torch.Tensor] = {}

    def _sim_exchange(group, shard: torch.Tensor, owner_rows: int, *, replicate: bool):
        assert owner_rows == rows
        if replicate:
            replicated_shards[group.rank] = shard.clone()
            return shard
        down_shards[group.rank] = shard.clone()
        return shard

    monkeypatch.setattr(dep_fused_dspark, "exchange_mlp_columns", _sim_exchange)
    for r in range(4):
        grp = _SimGroup(r, gate_outputs, gathered_inputs)
        grp.draft_column_flags = ((), ())
        _four_peer_mlp_activation(grp, mlp, rank_inputs[r])
    full_replicated = torch.cat([replicated_shards[p] for p in range(4)], dim=1)
    assert full_replicated.shape == (4 * rows, 14336)
    for r in range(4):
        grp = _SimGroup(r, down_outputs, gathered_acts)
        grp.draft_column_flags = ((), ())
        _four_peer_mlp_down(grp, full_replicated, mlp.down_proj.weight)
    outs_direct = [
        torch.cat([down_shards[p][r * rows : (r + 1) * rows] for p in range(4)], dim=1)
        for r in range(4)
    ]

    for r in range(4):
        ref = mlp(rank_inputs[r])
        for output in (outs_collect[r], outs_direct[r]):
            torch.testing.assert_close(output, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("batch", [5, 6])
def test_narrow_dspark_swa_hpc6_gpu_parity_and_graph_replay(
    monkeypatch: pytest.MonkeyPatch, batch: int
) -> None:
    """Prewarmed HPC=6, M=32 DSpark SWA matches reference & HPC=3 with 0 late compiles in graph replay."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    import triton

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec import (
        k31_dspark_swa_attn as swa_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep import (
        modeling as nvm,
    )
    from tensorrt_llm.mapping import Mapping

    dev = torch.device("cuda", 0)
    hq, hkv, hd, block_size, page_size, window_left = 96, 16, 64, 5, 64, 2047
    # Mirror real post_load_weights() state: _has_qk_norm is still False before first forward
    # (q_norm/k_norm exist on self_attn) and worker._ctx_page_size defaults to 32 before lazy init.
    draft_stub = SimpleNamespace(
        _k31_swa_attn_enabled=True,
        _has_qk_norm=False,
        _resolve_block_attention=lambda _idx: (None, (window_left, 0)),
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(
                        num_heads=hq,
                        num_key_value_heads=hkv,
                        head_dim=hd,
                        q_norm=object(),
                        k_norm=object(),
                    )
                )
            ]
            * 5
        ),
    )
    worker_stub = object.__new__(nvm.K31Nvfp4DepDSparkWorker)
    nn.Module.__init__(worker_stub)
    worker_stub.spec_config = SimpleNamespace(max_draft_len=5)
    worker_stub._ctx_page_size = 32
    model_stub = object.__new__(nvm.ModelingV2KimiK31ProNvfp4Sm103Dep)
    nn.Module.__init__(model_stub)
    model_stub.model_config = SimpleNamespace(
        mapping=Mapping(world_size=40, tp_size=40, gpus_per_node=4, enable_attention_dp=True),
        max_batch_size=12,
        max_num_tokens=72,
        extra_attrs={},
    )
    model_stub.llm = SimpleNamespace(spec_worker=worker_stub, draft_model=draft_stub)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    nvm.ModelingV2KimiK31ProNvfp4Sm103Dep.post_load_weights(model_stub)
    assert "k31_fp32_router_pad64" in model_stub.model_config.extra_attrs
    late_compiles: list[tuple] = []
    orig_compile = triton.compile

    def _watch_compile(*args, **kwargs):
        late_compiles.append((args, kwargs))
        return orig_compile(*args, **kwargs)

    monkeypatch.setattr(triton, "compile", _watch_compile)

    ctx_lens_list = [
        [0, 17, 512, 2047, 3000] if batch == 5 else [0, 17, 512, 2047, 2048, 3000],
        [63, 256, 1024, 2048, 3200] if batch == 5 else [63, 256, 1024, 2048, 2500, 3200],
    ]
    max_seq = max(max(cl) for cl in ctx_lens_list) + block_size
    pages_per_slot = (max_seq + page_size - 1) // page_size
    num_pages = batch * pages_per_slot + 8
    num_tokens = batch * block_size
    qkv_cols = (hq + 2 * hkv) * hd

    gen = torch.Generator(device=dev).manual_seed(901 + batch)
    qw = (torch.randn((hd,), generator=gen, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
    kw = (torch.randn((hd,), generator=gen, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
    inv_freq = 1.0 / (10_000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32, device=dev) / hd))
    angles = torch.outer(
        torch.arange(max(max_seq + 64, 4096), dtype=torch.float32, device=dev), inv_freq
    )
    cos_sin = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).contiguous()

    qkv = torch.empty((num_tokens, qkv_cols), dtype=torch.bfloat16, device=dev)
    block_tables = torch.empty((batch, pages_per_slot), dtype=torch.int32, device=dev)
    seq_lens = torch.empty((batch,), dtype=torch.int32, device=dev)
    block_pages = torch.empty((num_tokens,), dtype=torch.int32, device=dev)
    block_offsets = torch.empty((num_tokens,), dtype=torch.int32, device=dev)
    positions = torch.empty((num_tokens,), dtype=torch.int32, device=dev)
    kv_graph = torch.empty((num_pages, 2, hkv, page_size, hd), dtype=torch.bfloat16, device=dev)
    out_graph = torch.empty((num_tokens, hq, hd), dtype=torch.bfloat16, device=dev)
    scratch = swa_mod.K31DSparkSwaScratch(batch, hq, hd, 8, dev, max_m=32)

    def _fill(seed: int, ctx_lens: list[int]) -> torch.Tensor:
        g = torch.Generator(device=dev).manual_seed(seed)
        qkv.copy_(
            (torch.randn((num_tokens, qkv_cols), generator=g, device=dev) * 0.4).to(torch.bfloat16)
        )
        bt = (
            torch.randperm(num_pages, generator=g, device=dev, dtype=torch.int32)[
                : batch * pages_per_slot
            ]
            .reshape(batch, pages_per_slot)
            .contiguous()
        )
        block_tables.copy_(bt)
        ctx_t = torch.tensor(ctx_lens, dtype=torch.int32, device=dev)
        seq_lens.copy_(ctx_t + block_size)
        ap = ctx_t.view(-1, 1) + torch.arange(block_size, dtype=torch.int32, device=dev).view(1, -1)
        block_pages.copy_(block_tables.gather(1, (ap // page_size).long()).reshape(-1))
        block_offsets.copy_((ap % page_size).reshape(-1))
        positions.copy_(ap.reshape(-1))
        return (torch.randn((num_pages, 2, hkv, page_size, hd), generator=g, device=dev) * 0.4).to(
            torch.bfloat16
        )

    inputs = (qkv, qw, kw, cos_sin, positions)
    pages = (block_tables, seq_lens, block_pages, block_offsets)
    attention = dict(
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=hd,
        block_size=block_size,
        window_left=window_left,
        eps=1e-6,
        k_eps=1e-6,
    )

    def run_swa(kv: torch.Tensor, hpc: int, out: torch.Tensor | None = None) -> torch.Tensor:
        return swa_mod.k31_dspark_swa_attn(
            *inputs,
            kv,
            *pages,
            **attention,
            scale=hd**-0.5,
            out=out,
            scratch=scratch,
            block_n=256,
            tiles=1,
            hpc=hpc,
            num_warps=4,
        )

    kv_graph.copy_(_fill(1000 + batch, ctx_lens_list[0]))
    # Run eager once; prewarm must already cover this exact specialization (0 late compiles).
    run_swa(kv_graph, hpc=6, out=out_graph)
    assert not late_compiles, f"Unexpected late Triton compile after prewarm: {len(late_compiles)}"

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_swa(kv_graph, hpc=6, out=out_graph)
    assert not late_compiles
    monkeypatch.setattr(triton, "compile", orig_compile)

    for step, ctx_lens in enumerate(ctx_lens_list):
        base_kv = _fill(2000 + batch * 10 + step, ctx_lens)
        kv_ref = base_kv.clone()
        kv_hpc3 = base_kv.clone()
        kv_graph.copy_(base_kv)
        out_ref = swa_mod.reference_dspark_swa_attn(*inputs, kv_ref, *pages, **attention)
        out_hpc3 = run_swa(kv_hpc3, hpc=3)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_graph, out_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out_graph, out_hpc3, atol=2e-2, rtol=2e-2)
        assert torch.equal(kv_graph, kv_hpc3)
        torch.testing.assert_close(kv_graph, kv_ref, atol=2e-2, rtol=2e-2)
