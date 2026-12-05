# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gates of the Kimi K3.1 low-batch decode scheduling knobs in ``modeling_kimi_linear``.

The knobs only move work between CUDA streams (same kernels, same inputs), so their contract
is where they apply: Kimi K3.1 (a text config with ``dsa_config``) generation servers with the
routed-expert backend they were written for. Kimi K3 must never pick them up.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models import modeling_kimi_linear as mkl

_K31 = SimpleNamespace(dsa_config={"dsa_layers": [4], "index_topk": 2048})
_K3 = SimpleNamespace(dsa_config=None)


@pytest.mark.parametrize(
    "switch, backend, expected",
    [
        (True, "TRTLLM", True),
        (False, "TRTLLM", False),
        # The CuteDSL backends always run the latent chain on the aux stream; the switch is
        # only for the TRTLLM-Gen backend.
        (True, "CUTEDSL", False),
        (True, "CUTLASS", False),
    ],
)
def test_latent_down_stream_gate(monkeypatch, switch, backend, expected):
    monkeypatch.setattr(mkl, "_K31_LATENT_DOWN_STREAM", switch)
    assert mkl._k31_latent_down_stream_requested(backend) is expected


_DECODE_SWITCHES = (
    "_K31_LATENT_DOWN_STREAM",
    "_K31_FUSED_MOE_TAIL",
    "_K31_SEPARATED_ROUTING",
    "_K31_L2PF",
    "_K31_PACKED_MOE_FRONT",
    "_K31_SHARDED_MOE_FRONT",
    "_K31_SHARDED_MOE_FRONT_SHARED",
    "_K31_SHARDED_MOE_FRONT_SORT",
    "_K3_AR_PUSH_AMID",
    "_K3_AR_FINISH_FUSED",
    "_K3_ULL_OPROJ_SANDWICH",
    "_K3_ATTN_RES_PDL_MODE",
    "_K3_ATTN_RES_PDL",
    "_K3_ATTN_RES_PDL_MAX_M",
    "_K3_FUSE_MOE_RESIDUAL",
    "_K31_MOE_HEAD_SHARD",
)


@pytest.mark.parametrize(
    "cfg, role, adp, max_num_tokens, expected",
    [
        # TEP32 generation server (MNT 192): every TEP decode switch, the routing sort in the front.
        (_K31, "generation", False, 192, ("tep", "1", 192, True)),
        # TEP16 generation server of the 2 x TEP8 configuration (MNT 288): the PDL kernel stays at 192 rows.
        (_K31, "generation", False, 288, ("tep", "1", 192, True)),
        # DEP16 gen (MNT 256): mode 2 + the MoE block's residual.
        (_K31, "generation", True, 256, ("dep", "2", 256, False)),
        # Context servers, aggregated serving and Kimi K3: nothing.
        (_K31, "context", False, 8192, (None, "0", 0, False)),
        (_K31, "", False, 8192, (None, "0", 0, False)),
        (_K3, "generation", False, 192, (None, "0", 0, False)),
    ],
)
def test_configure_k31_decode(monkeypatch, cfg, role, adp, max_num_tokens, expected):
    from tensorrt_llm._torch.distributed import ops

    for name in _DECODE_SWITCHES:
        monkeypatch.setattr(mkl, name, getattr(mkl, name))
    for name in ("_K3_AR_PUSH", "_K31_BF16_OPROJ_AR_FINISH", "_K31_BF16_OPROJ_AR_PUSH"):
        monkeypatch.setattr(ops, name, getattr(ops, name))
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", role)
    layout, mode, max_m, sort = expected
    model_config = SimpleNamespace(
        mapping=SimpleNamespace(enable_attention_dp=adp, tp_size=32 if layout == "tep" else 16),
        max_num_tokens=max_num_tokens,
    )
    mkl._configure_k31_decode(cfg, model_config)
    tep = layout == "tep"
    for name in _DECODE_SWITCHES[:7] + _DECODE_SWITCHES[8:11]:
        assert getattr(mkl, name) is tep, name
    assert mkl._K31_SHARDED_MOE_FRONT_SORT is sort
    assert mkl._K31_MOE_HEAD_SHARD is tep
    assert mkl._K3_ATTN_RES_PDL_MODE == mode
    assert mkl._K3_ATTN_RES_PDL is (layout is not None)
    assert mkl._K3_ATTN_RES_PDL_MAX_M == max_m
    assert mkl._K3_FUSE_MOE_RESIDUAL is (layout == "dep")
    assert ops._K3_AR_PUSH is ops._K31_BF16_OPROJ_AR_FINISH is ops._K31_BF16_OPROJ_AR_PUSH is tep


def _tep_generation_server(monkeypatch, tp_size):
    """A Kimi K3.1 attention-TP generation server of ``tp_size`` ranks, with the switches
    ``_configure_k31_decode`` sets restored after the test."""
    from tensorrt_llm._torch.distributed import ops

    for name in _DECODE_SWITCHES:
        monkeypatch.setattr(mkl, name, getattr(mkl, name))
    for name in ("_K3_AR_PUSH", "_K31_BF16_OPROJ_AR_FINISH", "_K31_BF16_OPROJ_AR_PUSH"):
        monkeypatch.setattr(ops, name, getattr(ops, name))
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    return SimpleNamespace(
        mapping=SimpleNamespace(enable_attention_dp=False, tp_size=tp_size), max_num_tokens=192
    )


@pytest.mark.parametrize(
    "tp_size, raw, expected",
    [
        # Up to 16 ranks: the early trigger for calls of up to 8 rows, or of the row count the variable names.
        (16, None, 8),
        (16, "48", 48),
        (8, "24", 24),
        (16, "0", 0),
        # TP32 does not turn the early trigger on, so the variable is not read there.
        (32, "48", None),
        (32, "many", None),
    ],
)
def test_configure_k31_decode_early_trigger_limit(monkeypatch, tp_size, raw, expected):
    k3_attn_res = pytest.importorskip("tensorrt_llm._torch.kernels.blackwell.k3_attn_res")
    before = 3  # a value no server sets
    monkeypatch.setattr(k3_attn_res, "_EARLY_TRIGGER_MAX_M", before)
    if raw is None:
        monkeypatch.delenv(k3_attn_res.EARLY_TRIGGER_MAX_M_ENV, raising=False)
    else:
        monkeypatch.setenv(k3_attn_res.EARLY_TRIGGER_MAX_M_ENV, raw)
    mkl._configure_k31_decode(_K31, _tep_generation_server(monkeypatch, tp_size))
    assert k3_attn_res._EARLY_TRIGGER_MAX_M == (before if expected is None else expected)


def test_configure_k31_decode_early_trigger_bad_limit(monkeypatch):
    """A value that is no row count stops the model build of a server that reads the variable."""
    k3_attn_res = pytest.importorskip("tensorrt_llm._torch.kernels.blackwell.k3_attn_res")
    monkeypatch.setattr(k3_attn_res, "_EARLY_TRIGGER_MAX_M", 3)
    monkeypatch.setenv(k3_attn_res.EARLY_TRIGGER_MAX_M_ENV, "many")
    with pytest.raises(ValueError, match=k3_attn_res.EARLY_TRIGGER_MAX_M_ENV):
        mkl._configure_k31_decode(_K31, _tep_generation_server(monkeypatch, 16))
    assert k3_attn_res._EARLY_TRIGGER_MAX_M == 3


@pytest.mark.parametrize("server, max_m", [(False, 96), (True, 0), (True, 32)])
def test_moe_head_shard_stays_off(monkeypatch, server, max_m):
    """The sharded MoE head is opt-in: on another server, with TRTLLM_KIMI_K31_MOE_HEAD_SHARD_MAX_M unset, or with a
    maximum below the head's first row count (33), a layer keeps the replicated head and is asked nothing else (the
    stand-in has no other attribute)."""
    monkeypatch.setattr(mkl, "_K31_MOE_HEAD_SHARD", server)
    monkeypatch.setattr(mkl, "_K31_MOE_HEAD_SHARD_MAX_M", max_m)
    layer = SimpleNamespace(_k31_head_shard=object())
    assert mkl.KimiK3MoERuntime.prepare_k31_moe_head_shard(layer) is False
    assert layer._k31_head_shard is None
    assert mkl.KimiK3MoERuntime._k31_moe_head_shard_plan(layer, torch.zeros(48, 7168)) is None


def test_moe_head_shard_needs_the_fused_tail(monkeypatch):
    """The head's all-gather uses the routed all-reduce's workspace on the main stream. Without the fused MoE tail the
    shared expert all-reduces on its own stream on that workspace, so such a layer keeps the replicated head, and a
    layer with the head keeps it for a step the fused tail does not take."""
    layer = SimpleNamespace(
        _reduce_routed_output=True,
        _decode_gemm_plan=object(),
        _k31_router_sort_wanted=True,
        _fused_tail_wanted=False,
    )
    assert mkl.KimiK3MoERuntime._k31_moe_head_shard_unsupported(layer) == "no fused MoE tail"

    from tensorrt_llm._torch.modules import kimi_k31_moe_head_shard as head

    monkeypatch.setattr(head, "check_inputs", lambda *args: None)
    monkeypatch.setattr(head, "rank_rows", lambda *args: (None, None))
    weight = SimpleNamespace(weight=None, e_score_correction_bias=None)
    workspace = []
    mnnvl = SimpleNamespace(
        mapping=SimpleNamespace(tp_size=8, tp_rank=0),
        lamport_workspace=lambda *args: workspace.append(args) or "view",
    )
    for fused_tail, expected in ((None, None), (object(), ("view",) + _SORT[:3])):
        layer = SimpleNamespace(
            _k31_head_shard=(mnnvl, 0, 96),
            routed_expert_down_proj=weight,
            gate=weight,
            _k31_runner_sort_target=lambda num_tokens, do_finalize: _SORT,
            _select_fused_tail=lambda hidden_states: fused_tail,
        )
        plan = mkl.KimiK3MoERuntime._k31_moe_head_shard_plan(layer, torch.zeros(48, 7168))
        assert plan == expected
        # The workspace is re-armed only for a step that runs the head.
        assert len(workspace) == (0 if fused_tail is None else 1)


_SORT = (16, 0, 112, 112, 129)  # (tile, slot start, local experts, slots, multi-CTA from)


def _moe_runtime_stub(accepts_mxfp8, sort_finalized, sort_unfinalized):
    backend = SimpleNamespace(accepts_mxfp8_input=accepts_mxfp8)
    targets = {True: sort_finalized, False: sort_unfinalized}
    return SimpleNamespace(
        routed_experts=SimpleNamespace(backend=backend),
        _k31_runner_sort_target=lambda num_tokens, do_finalize: targets[do_finalize],
    )


@pytest.mark.parametrize(
    "knob, dtype, accepts_mxfp8, sort_finalized, sort_unfinalized, expected",
    [
        (True, torch.bfloat16, True, _SORT, _SORT, True),
        (False, torch.bfloat16, True, _SORT, _SORT, False),
        (True, torch.float16, True, _SORT, _SORT, False),
        # Backends without MXFP8 activations keep their own input quantization.
        (True, torch.bfloat16, False, _SORT, _SORT, False),
        # Only where the routing sort routes the forward in both finalize modes (else the
        # top-k / quantization chain of the MoE op runs and quantizes itself).
        (True, torch.bfloat16, True, None, _SORT, False),
        (True, torch.bfloat16, True, _SORT, None, False),
    ],
)
def test_latent_stream_quant_gate(
    monkeypatch, knob, dtype, accepts_mxfp8, sort_finalized, sort_unfinalized, expected
):
    monkeypatch.setattr(mkl, "_K31_LATENT_STREAM_QUANT", knob)
    stub = _moe_runtime_stub(accepts_mxfp8, sort_finalized, sort_unfinalized)
    latent = torch.zeros(28, 3584, dtype=dtype)
    assert mkl.KimiK3MoERuntime._k31_latent_stream_quant_applies(stub, latent) is expected


def _l2pf_model(front_weight, shared_cols=0, shared_max_m=16):
    """A one-layer stand-in of the model for ``_k3_l2pf_tensors``: an MoE layer whose sharded front (if any) has
    ``front_weight`` (head rows first: 384 at TP16) and computes ``shared_cols`` shared gate_up columns for forwards
    of up to ``shared_max_m`` rows."""
    gate = torch.empty(4, 8)
    down = SimpleNamespace(weight=torch.empty(16, 8))
    shared = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=torch.empty(6, 8)),
        down_proj=SimpleNamespace(weight=torch.empty(8, 3)),
    )
    moe = SimpleNamespace(
        gate=SimpleNamespace(weight=gate),
        routed_expert_down_proj=down,
        shared_experts=shared,
        latent_down_stream=None,
        _k31f_weight=front_weight,
        _k31f_ws={"world": 16},
        _k31f_shared=(None, shared_cols, 4.0, 25.0) if shared_cols else None,
        _k31f_shared_max_m=shared_max_m,
    )
    runtime = mkl.KimiK3MoERuntime
    moe._k31_sharded_front_shared_cols = lambda n: runtime._k31_sharded_front_shared_cols(moe, n)
    moe.k31_sharded_front_weight = lambda n: runtime.k31_sharded_front_weight(moe, n)
    moe.k31_sharded_front_reads_shared_gate_up = (
        lambda n: runtime.k31_sharded_front_reads_shared_gate_up(moe, n)
    )
    layer = SimpleNamespace(layer_idx=1, is_moe=True, block_sparse_moe=moe)
    return SimpleNamespace(layers=[layer]), moe


def _same(a, b):
    return [(t.data_ptr(), tuple(t.shape)) for t in a] == [
        (t.data_ptr(), tuple(t.shape)) for t in b
    ]


@pytest.mark.parametrize("front", ["off", "head", "shared", "shared_wide"])
@pytest.mark.parametrize("num_tokens", [8, 16, 32, 64])
def test_l2pf_front_follows_the_sharded_front(monkeypatch, front, num_tokens):
    """TRTLLM_K3_L2PF_V2 prefetches the weight the MoE front reads: where the sharded front serves the rows (up to
    TRTLLM_KIMI_K31_SHARDED_MOE_FRONT_MAX_M) its head rows, plus its shared gate_up rows where it computes them (up to
    16 rows, or every row of a wide front; the shared gate_up projection is then not prefetched), else the router and
    latent_down."""
    monkeypatch.setattr(mkl, "_K3_MOE_L2_PREFETCH", "")
    monkeypatch.setattr(
        mkl, "_k3_l2pf_linear_tensors", lambda m: [m.weight] if m is not None else []
    )
    shared = front.startswith("shared")
    shared_max_m = 32 if front == "shared_wide" else mkl._K31_SHARDED_MOE_FRONT_SHARED_MAX_M
    weight = None if front == "off" else torch.empty(384 + (768 if shared else 0), 8)
    model, moe = _l2pf_model(weight, 384 if shared else 0, shared_max_m)
    ref = lambda: model  # noqa: E731
    shared_gate_up, shared_down = (
        moe.shared_experts.gate_up_proj.weight,
        moe.shared_experts.down_proj.weight,
    )
    serves = front != "off" and num_tokens <= mkl._K31_SHARDED_MOE_FRONT_MAX_M
    with_shared = serves and shared and num_tokens <= shared_max_m
    got = mkl._k3_l2pf_tensors(ref, "oproj_down", 1, num_tokens)
    if serves:
        assert _same(got, [weight if with_shared else weight[:384]])
    else:
        assert _same(got, [moe.gate.weight, moe.routed_expert_down_proj.weight])
    got = mkl._k3_l2pf_tensors(ref, "attention_moe", 1, num_tokens)
    if with_shared:
        assert _same(got[-1:], [shared_down]) and not _same(got[-2:-1], [shared_gate_up])
    else:
        assert _same(got[-2:], [shared_gate_up, shared_down])


@pytest.mark.parametrize(
    "one_launch_max, early_tail_min, expected",
    [
        # Both switches unset: two launches, the tail released after the publish.
        (0, 0, {6: (False, False), 12: (False, False)}),
        # The one launch alone keeps the release after the publish.
        (32, 0, {6: (True, False), 30: (True, False)}),
        # The early release starts at the switch's rows and only where the experts are one launch.
        (32, 7, {6: (True, False), 7: (True, True), 30: (True, True)}),
        (8, 7, {6: (True, False), 8: (True, True), 12: (False, False)}),
        (0, 1, {6: (False, False)}),
    ],
)
def test_published_experts_early_tail_gate(monkeypatch, one_launch_max, early_tail_min, expected):
    """The published experts release the one-kernel tail before they publish only in the one launch,
    from ``TRTLLM_KIMI_K31_PUBLISHED_EXPERTS_EARLY_TAIL_MIN_M`` rows on (default: never)."""
    pytest.importorskip("cutlass")
    monkeypatch.setattr(mkl, "_K31_PUBLISHED_EXPERTS_MAX_M", 32)
    monkeypatch.setattr(mkl, "_K31_PUBLISHED_ONE_LAUNCH_MAX_M", one_launch_max)
    monkeypatch.setattr(mkl, "_K31_PUBLISHED_EARLY_TAIL_MIN_M", early_tail_min)
    for m, flags in expected.items():
        assert mkl.KimiK3MoERuntime._k31_published_launches(m)[1:] == flags
