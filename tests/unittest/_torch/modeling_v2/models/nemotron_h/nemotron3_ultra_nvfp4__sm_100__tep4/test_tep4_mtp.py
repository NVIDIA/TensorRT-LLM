# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check Ultra TEP4 MTP row selection and input fusion."""

from copy import copy
from types import SimpleNamespace as NS

import pytest
import torch

from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.modeling_v2 import _router_index as router
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__tep4 import (
    mtp,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__tep4.modeling import (
    ModelingV2Nemotron3UltraNvfp4Sm100Tep4 as Target,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.norm import dual_rmsnorm_concat as dual
from tensorrt_llm._torch.speculative.eagle3 import MTPEagleWorker
from tensorrt_llm._torch.speculative.interface import (
    DISABLE_DRAFT_ROW_PICK_ENV_VAR,
    DraftRowPick,
    draft_layer_picks_rows,
)

_PICK = "TRTLLM_ULTRA_MTP_ROW_PICK"
_FUSE = "TRTLLM_ULTRA_MTP_INPUT_FUSION"
_DISABLE = DISABLE_DRAFT_ROW_PICK_ENV_VAR


def _config(rank=0):
    return NS(
        pretrained_config=NS(
            hidden_size=32,
            layer_norm_epsilon=1e-5,
            head_dim=16,
            num_attention_heads=8,
            num_key_value_heads=2,
            moe_shared_expert_intermediate_size=64,
            n_routed_experts=8,
            num_experts_per_tok=2,
            routed_scaling_factor=5.0,
            moe_latent_size=16,
            moe_intermediate_size=32,
        ),
        extra_attrs={},
        spec_config=NS(max_draft_len=5),
        mapping=NS(
            tp_size=4,
            tp_rank=rank,
            moe_ep_size=4,
            moe_ep_rank=rank,
            cp_size=1,
            rank=rank,
            world_size=4,
        ),
        moe_max_num_tokens=3,
        moe_disable_finalize_fusion=False,
    )


@pytest.fixture(autouse=True)
def clear_switches(monkeypatch):
    for name in (_PICK, _FUSE, _DISABLE):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.cpu_only
@pytest.mark.parametrize("change", [_PICK, _FUSE, _DISABLE, "width"])
def test_rank_agreement_precedes_layer_build(monkeypatch, change):
    decisions = []

    def gather(outcome):
        decisions.append(outcome)
        return decisions[:1] * 3 + [outcome]

    monkeypatch.setattr(Distributed, "get", lambda _: NS(allgather=gather))
    monkeypatch.setattr(router, "modeling_v2_resolve", lambda *_: Target)
    args = NS(modeling_v2="require")
    if change == _DISABLE:
        monkeypatch.setenv(_PICK, "1")
    for rank in range(3):
        assert router.modeling_v2_resolve_on_all_ranks(_config(rank), args) is Target
    bad = _config(3)
    if change == "width":
        bad.spec_config.max_draft_len = 4
    else:
        monkeypatch.setenv(change, "1")
    with pytest.raises(RuntimeError, match="ranks disagree"):
        router.modeling_v2_resolve_on_all_ranks(bad, args)
    assert len(decisions) == 4


@pytest.mark.cpu_only
@pytest.mark.parametrize("pick,disable", [(False, False), (True, False), (True, True)])
def test_frozen_worker_policy(monkeypatch, pick, disable):
    cfg = _config()
    if pick:
        monkeypatch.setenv(_PICK, "1")
    if disable:
        monkeypatch.setenv(_DISABLE, "1")
    Target.collective_policy(cfg)
    monkeypatch.setenv(_PICK, str(int(not pick)))
    monkeypatch.setenv(_DISABLE, str(int(not disable)))
    # The embedded MTP CUTLASS override uses a shallow copy of the target config.
    layer = mtp.UltraMtpLayer(copy(cfg), 0)
    expected = pick and not disable
    assert draft_layer_picks_rows(layer, cfg.mapping) is expected
    worker = DraftRowPick("TEP4 MTP")
    assert worker.resolve([layer], cfg.mapping) is expected
    assert not worker.resolve([layer], cfg.mapping, decline="spec-decode fast paths")
    assert not draft_layer_picks_rows(layer, NS(cp_size=2))
    assert not draft_layer_picks_rows(mtp.UltraMtpLayer(_config(), 0), cfg.mapping)
    cfg.spec_config = None
    assert Target.collective_policy(cfg) == mtp.MtpPolicy()


def _run_layer(monkeypatch, rank, advanced, device, fusion=False):
    """Run real layer control flow with small local substitutes for the distributed ops."""
    cfg = _config(rank)
    torch.manual_seed(845 + rank)
    monkeypatch.setenv(_PICK, "1")
    if fusion:
        # The toy width deliberately exercises the op's fallback within forward.
        monkeypatch.setenv(_FUSE, "1")
        monkeypatch.setattr(dual, "flashinfer_rmsnorm", lambda x, *args: x)
    Target.collective_policy(cfg)
    layer = mtp.UltraMtpLayer(cfg, 0).to(device)
    layer.ar_args = {}
    for weight in layer.parameters():
        if device == "cpu":
            weight.normal_(0.0, 0.07)
        else:
            # Keep the graph replay comparison exact across GEMM algorithms.
            weight.zero_()
            if weight.ndim == 2:
                weight.diagonal().fill_(1)
    if device == "cuda":
        layer.w["qkv"][32:].diagonal().fill_(1)
    layer.post_load_weights()
    # Two prompt requests of 2 and 3 tokens, two generation requests of width 6.
    ids = torch.arange(17, device=device)
    if advanced:
        ids[-1] = -1
    hidden = torch.randn(17, 32, dtype=torch.bfloat16, device=device)
    md = NS(kv_cache_manager=NS(layer_offsets=[0]), max_seq_len=1048576)
    spec = NS(
        wants_advanced_draft_sampling=advanced,
        batch_indices_cuda=torch.arange(2, dtype=torch.int32, device=device),
    )
    seq_lens = torch.tensor([2, 3, 6, 6], device=device, dtype=torch.int32)
    accepted = torch.tensor([1, 1, 6, 1], device=device, dtype=torch.int32)
    kv = torch.empty_like(hidden)
    traced = []

    def attention(q, output, **kwargs):
        kv.copy_(q[:, 32:])
        traced.append(("attention", len(q)))
        return output.copy_(q[:, :32])

    def reduce(x, *args, **kwargs):
        traced.append(("reduce", len(x)))
        return x * 2

    def moe(x, indices, weights, *args, **kwargs):
        traced.append(("moe", len(x)))
        return (x * weights.sum(-1, keepdim=True)).to(x.dtype)

    def embed(x):
        if device == "cpu":
            torch.testing.assert_close(x, ids.clamp_min(0))
        return hidden[x]

    monkeypatch.setattr(mtp, "allreduce", reduce)
    monkeypatch.setattr(mtp, "thop_attention", attention)
    monkeypatch.setattr(mtp, "attention_step_args", lambda _: {})
    monkeypatch.setattr(mtp, "flashinfer_rmsnorm", lambda x, *args: x)
    monkeypatch.setattr(mtp, "flashinfer_fused_add_rmsnorm", lambda x, r, *args: (x + r, x + r))
    monkeypatch.setattr(
        mtp,
        "cublas_mm",
        lambda x, w, out_dtype=None: (x.float() @ w.float()).to(out_dtype or x.dtype),
    )
    monkeypatch.setattr(mtp, "noaux_tc_op", lambda logits, *args: torch.topk(logits.sigmoid(), 2))
    monkeypatch.setattr(mtp, "bf16_moe_relu2", moe)

    def run(rows=None):
        traced.clear()
        result = layer(ids, ids, hidden, embed, md, spec, pick_rows=rows)
        n = 17 if rows is None else len(rows)
        assert traced[:2] == [("attention", 17), ("reduce", n)]
        assert traced[-1] == ("reduce", n)
        assert sum(v for k, v in traced if k == "moe" and v <= 3) == n
        return result

    def selected():
        rows = MTPEagleWorker._step0_gather_ids(seq_lens, accepted, spec, 2, 2, 5, 5)
        return run(rows)

    if device == "cpu":
        full = run()
        all_kv = kv.clone()
        assert full.unique(dim=0).shape[0] == 17
        for values in ([15], [0, 4, 7, 15], [12, 3, 0, 3, 5], list(range(17))):
            rows = torch.tensor(values)
            kv.fill_(torch.nan)
            torch.testing.assert_close(run(rows), full[rows], atol=0, rtol=0)
            torch.testing.assert_close(kv, all_kv, atol=0, rtol=0)
        with pytest.raises(ValueError, match="index vector"):
            run(torch.tensor([[1]]))
        with pytest.raises(ValueError, match="index vector"):
            run(torch.tensor([1.0]))
        replay = selected
    else:
        replay = _capture(selected)

    for a, b in ((6, 1), (2, 4), (5, 2)):
        accepted[2:].copy_(torch.tensor([a, b], device=device))
        hidden.normal_()
        expected = run()[[1, 4, 4 + a, 10 + b]]
        all_kv = kv.clone()
        kv.fill_(torch.nan)
        torch.testing.assert_close(replay(), expected, rtol=0, atol=0)
        torch.testing.assert_close(kv, all_kv, rtol=0, atol=0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("advanced", [False, True])
@pytest.mark.parametrize("fusion", [False, True])
@torch.inference_mode()
def test_tep4_step0(monkeypatch, rank, advanced, fusion):
    _run_layer(monkeypatch, rank, advanced, "cpu", fusion=fusion)


def _capture(forward):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = forward()

    def replay():
        graph.replay()
        return out

    return replay


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@torch.inference_mode()
def test_tep4_step0_graph_replay(monkeypatch):
    _run_layer(monkeypatch, 0, True, "cuda")


@pytest.mark.cpu_only
@torch.inference_mode()
def test_tep4_fallback_and_flag_lifetime(monkeypatch):
    cfg = _config()
    monkeypatch.setenv(_FUSE, "1")
    Target.collective_policy(cfg)
    monkeypatch.delenv(_FUSE)
    layer = mtp.UltraMtpLayer(cfg, 0)
    x = torch.arange(32, dtype=torch.bfloat16)[None, :]
    monkeypatch.setattr(dual, "flashinfer_rmsnorm", lambda src, weight, eps: src * weight)
    torch.testing.assert_close(
        layer.input_norms(x, x + 1, x[0], -x[0], 1e-5), torch.cat((x * x, -(x + 1) * x), dim=-1)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@torch.inference_mode()
@pytest.mark.parametrize("pdl", [False, True])
def test_tep4_fused_input_graph_replay(monkeypatch, pdl):
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    cfg = _config()
    monkeypatch.setenv(_FUSE, "1")
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", str(int(pdl)))
    Target.collective_policy(cfg)
    layer = mtp.UltraMtpLayer(cfg, 0)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    emb, hidden, ew, hw = rand(576, 8192), rand(576, 8192), rand(8192), rand(8192)
    assert dual.can_fuse_dual_rmsnorm_concat(emb, hidden, ew, hw, 1e-5)
    replay = _capture(lambda: layer.input_norms(emb, hidden, ew, hw, 1e-5))
    for _ in range(2):
        for t in (emb, hidden, ew, hw):
            t.normal_()
        expected = torch.cat(
            (mtp.flashinfer_rmsnorm(emb, ew, 1e-5), mtp.flashinfer_rmsnorm(hidden, hw, 1e-5)),
            dim=-1,
        )
        torch.testing.assert_close(replay(), expected, rtol=0, atol=0)
