# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import rms_norm
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import routing_weights

if TYPE_CHECKING:
    from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig


@pytest.mark.cpu_only
def test_logit_correction_only_affects_expert_selection():
    # Correcting sigmoid scores would select expert 1 instead of expert 0.
    logits = torch.tensor([[7.0, 2.0, 3.0, -2.0]])
    bias = torch.tensor([-0.5, 0.6, 0.2, 0.0])
    weights, ids = routing_weights(logits, bias, topk=2, scale=3.0)
    order = ids.argsort(1)
    assert ids.gather(1, order).tolist() == [[0, 2]]
    scores = [1 / (1 + math.exp(-v)) for v in (7.0, 3.0)]
    expected = torch.tensor([[3.0 * score / sum(scores) for score in scores]])
    torch.testing.assert_close(weights.gather(1, order), expected)


@pytest.mark.cpu_only
def test_branch_norm_rounds_before_applying_weight():
    x = torch.tensor([[1, 3, 5, 7]], dtype=torch.bfloat16)
    weight = torch.tensor([1.25, 1.5, 1.75, 2.25], dtype=x.dtype)
    expected = torch.tensor([[0.271484375, 0.984375, 1.9140625, 3.4375]], dtype=x.dtype)
    torch.testing.assert_close(rms_norm(x, weight, 1e-6), expected, atol=0, rtol=0)


def _text_config(**overrides: object) -> NemotronShortcutTextConfig:
    from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig

    settings = dict(
        dtype=torch.bfloat16,
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        index_topk=16,
        index_head_dim=64,
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_head_dim=32,
        gdp_key_head_dim=128,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=64,
        moe_latent_size=32,
        block_types=["shortcut_moe_attn"],
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
    )
    settings.update(overrides)
    return NemotronShortcutTextConfig(**settings)


@pytest.mark.cpu_only
def test_graph_decode_comparator_guards_near_tie_flips(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib
    from pathlib import Path

    defs_root = Path(__file__).resolve().parents[5] / "integration/defs"
    monkeypatch.syspath_prepend(str(defs_root))
    graph_mod = importlib.import_module("accuracy.modeling_v2.nemotron_shortcut.test_graph")
    compare = graph_mod._compare_decode_outputs
    allows_flip = graph_mod._allows_near_tie_flip

    # Near-tie flip tolerance is restricted to SM107 BF16 and MXFP8 only.
    assert allows_flip(107, "bf16") and allows_flip(107, "mxfp8")
    assert not allows_flip(107, "nvfp4")
    for sm in (100, 103):
        for precision in ("bf16", "mxfp8", "nvfp4"):
            assert not allows_flip(sm, precision)

    # Identical tokens pass under strict mode (default allow_near_tie_flip=False).
    matched_logits = torch.tensor([[5.0, 0.0], [0.0, 5.0]], dtype=torch.bfloat16)
    assert compare([0, 1], matched_logits, [0, 1], matched_logits)["matching_tokens"] == 2

    # Step 0 agrees, step 1 flips between genuinely near-tied tokens (gap 0.2 < 1.0):
    # rejected under strict mode (SM100/SM103/NVFP4), accepted when allowed (SM107 BF16/MXFP8).
    eager_logits = torch.tensor(
        [[5.0, 0.0, 0.0], [1.2, 1.0, -5.0], [0.0, 0.0, 5.0]], dtype=torch.bfloat16
    )
    replay_logits = torch.tensor(
        [[5.0, 0.0, 0.0], [1.0, 1.2, -5.0], [5.0, 0.0, 0.0]], dtype=torch.bfloat16
    )
    with pytest.raises(AssertionError):
        compare([0, 0, 2], eager_logits, [0, 1, 0], replay_logits)
    metrics = compare([0, 0, 2], eager_logits, [0, 1, 0], replay_logits, allow_near_tie_flip=True)
    assert metrics["matching_tokens"] == 1

    # A combined swing >= 1.35 nats (e.g. +0.95 vs -0.95, each < 1.0) must fail.
    swing_eager = torch.tensor([[5.0, 0.0], [0.95, 0.0]], dtype=torch.bfloat16)
    swing_replay = torch.tensor([[5.0, 0.0], [0.0, 0.95]], dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        compare([0, 0], swing_eager, [0, 1], swing_replay, allow_near_tie_flip=True)

    # A flip whose replay token shifts by >= _LOGPROB_TOLERANCE (~2.58) while the eager token
    # stays below _LOGPROB_TOLERANCE (~2.18) and margins stay near-tied (0.20 each) must fail.
    prefill = [5.0] + [0.0] * 25
    shift_eager = torch.tensor([prefill, [0.0, -0.2] + [-0.3] * 24], dtype=torch.bfloat16)
    shift_replay = torch.tensor([prefill, [-0.2, 0.0] + [-10.0] * 24], dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        compare([0, 0], shift_eager, [0, 1], shift_replay, allow_near_tie_flip=True)

    # A flip before min_matching_tokens must fail so most replayed steps cannot be skipped.
    with pytest.raises(AssertionError):
        compare(
            [0, 0, 2],
            eager_logits,
            [0, 1, 0],
            replay_logits,
            allow_near_tie_flip=True,
            min_matching_tokens=2,
        )

    # Step 0 comes from eager prefill in both runs, so a near-tie flip there must fail.
    step0_eager = torch.tensor([[1.1, 1.0], [5.0, 0.0]], dtype=torch.bfloat16)
    step0_replay = torch.tensor([[1.0, 1.1], [5.0, 0.0]], dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        compare([0, 0], step0_eager, [1, 0], step0_replay, allow_near_tie_flip=True)


@pytest.mark.cpu_only
def test_deterministic_causal_lm_wires_fixed_rows_processor_and_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch import speculative as spec_mod
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_10x__default.modeling import (
        ShortcutBf16ForCausalLM,
    )
    from tensorrt_llm._torch.modules.context_logits import context_logits_heads
    from tensorrt_llm._torch.modules.embedding import LMHead
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        dec_mod.logger,
        "warning_once",
        lambda *message, key: warnings.append((" ".join(message), key)),
    )
    monkeypatch.setattr(dec_mod, "allreduce_group_args", lambda m, strategy=0: {})
    monkeypatch.setattr(spec_mod, "get_spec_worker", lambda *a, **k: None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=1, major=10, minor=7),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def build(
        *,
        det: bool,
        attn_dp: bool = False,
        quantized_head: bool = False,
        mtp: bool = False,
    ) -> ShortcutBf16ForCausalLM:
        warnings.clear()
        monkeypatch.setenv("FORCE_DETERMINISTIC", "1" if det else "0")
        spec = MTPDecodingConfig(max_draft_len=2) if mtp else None
        cfg = (
            _text_config(num_nextn_predict_layers=2, mtp_use_repeated_layer=True)
            if mtp
            else _text_config()
        )
        quant_dict = {"lm_head": QuantConfig(quant_algo=QuantAlgo.FP8)} if quantized_head else None
        mc = ModelConfig(
            pretrained_config=cfg,
            spec_config=spec,
            quant_config=QuantConfig(quant_algo=QuantAlgo.MIXED_PRECISION)
            if quantized_head
            else QuantConfig(),
            quant_config_dict=quant_dict,
            mapping=Mapping(world_size=1, tp_size=1, enable_attention_dp=attn_dp),
        )
        return ShortcutBf16ForCausalLM(mc)

    default_model = build(det=False)
    assert type(default_model.logits_processor) is LogitsProcessor
    assert not warnings

    det_model = build(det=True)
    assert isinstance(det_model.logits_processor, dec_mod.FixedRowsLogitsProcessor)
    assert det_model.logits_processor.allow_context_logits_plan is False
    assert [key for _, key in warnings] == ["shortcut_deterministic_context_logits"]
    monkeypatch.setattr(LMHead, "supports_context_logits_workspace", property(lambda _s: True))
    assert context_logits_heads(det_model, Mapping(world_size=1), is_spec_decode=False) == ()

    dp_model = build(det=True, attn_dp=True)
    assert isinstance(dp_model.logits_processor, dec_mod.FixedRowsLogitsProcessor)
    assert not warnings

    quant_model = build(det=True, quantized_head=True)
    assert isinstance(quant_model.logits_processor, dec_mod.FixedRowsLogitsProcessor)
    assert not warnings

    mtp_model = build(det=True, mtp=True)
    assert isinstance(mtp_model.logits_processor, dec_mod.FixedRowsLogitsProcessor)
    assert mtp_model.draft_model is not None
    assert mtp_model.draft_model.mtp_layers[0].shared_head is mtp_model.logits_processor
    assert not warnings


@pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.served_names()}",
)
def test_deterministic_stream_reads_ignore_cobatched_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import ShortcutDecoder
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    width = 4096
    model_config = ModelConfig(
        pretrained_config=_text_config(hidden_size=width), mapping=Mapping(world_size=1)
    )
    core = ShortcutDecoder(model_config)
    assert core.batch_invariant
    gen = torch.Generator(device="cuda").manual_seed(7)
    streams = torch.randn(16, core.streams, width, device="cuda", generator=gen)
    factors = torch.sigmoid(torch.randn(core.streams, device="cuda", generator=gen))
    weight = torch.randn(width, device="cuda", generator=gen).bfloat16()
    batched = core._read_streams(streams, factors, weight)
    expected = rms_norm(torch.matmul(factors, streams).to(weight.dtype), weight, core.eps)
    torch.testing.assert_close(batched, expected, rtol=2e-2, atol=2e-2)
    for row in range(streams.shape[0]):
        single = core._read_streams(streams[row : row + 1], factors, weight)
        assert torch.equal(batched[row : row + 1], single)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.served_names()}",
)
def test_fixed_rows_logits_ignore_cobatched_rows() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
        FixedRowsLogitsProcessor,
    )

    gen = torch.Generator(device="cuda").manual_seed(11)
    head = torch.nn.Linear(4096, 32768, bias=False, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        head.weight.copy_(torch.randn(head.weight.shape, device="cuda", generator=gen) * 0.02)
        # More than 128 rows exercises both pre-allocated multi-chunk output and tail padding.
        hidden = torch.randn(135, 4096, device="cuda", generator=gen).bfloat16()
        processor = FixedRowsLogitsProcessor()
        batched = processor(hidden, head, None, True)
        assert batched.dtype == torch.float32
        torch.testing.assert_close(batched, head(hidden).float(), rtol=2e-2, atol=2e-2)
        batched_bf16 = processor(hidden, head, None, True, keep_lm_head_dtype=True)
        assert batched_bf16.dtype == torch.bfloat16
        assert torch.equal(batched_bf16.float(), batched)
        for row in (0, 1, 15, 127, 128, 134):
            single = processor(hidden[row : row + 1], head, None, True)
            assert torch.equal(batched[row : row + 1], single)
            single_1d = processor(hidden[: row + 1], head, None, False)
            assert torch.equal(batched[row], single_1d)


@pytest.mark.cpu_only
def test_decoder_allreduce_strategy_selection(monkeypatch):
    from mpi4py import MPI

    import tensorrt_llm._utils as utils
    import tensorrt_llm.bindings as bindings
    import tensorrt_llm.bindings.BuildInfo as build_info
    from tensorrt_llm._torch.distributed import ops as dist_ops
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm.functional import AllReduceStrategy
    from tensorrt_llm.mapping import Mapping

    AR = AllReduceStrategy
    warnings = []
    monkeypatch.setattr(
        dec_mod.logger,
        "warning_once",
        lambda *message, key: warnings.append((" ".join(message), key)),
    )
    monkeypatch.setattr(utils, "mpi_disabled", lambda: False)
    monkeypatch.delenv("TRT_LLM_NO_LIB_INIT", raising=False)
    ws = torch.empty(0, dtype=torch.int64)
    ws_calls = []

    def build(strategy, *, attn_dp=False, det=False, world=4, tp=None, pp=1, rank=0, gpn=8):
        ws_calls.clear()
        tp_size = world if tp is None else tp
        cfg = _text_config(
            num_attention_heads=tp_size,
            gdp_num_heads=tp_size,
            gdp_num_groups=tp_size,
            n_routed_experts=tp_size,
            block_types=["shortcut_moe_attn"] * pp,
        )
        mc = ModelConfig(
            pretrained_config=cfg,
            mapping=Mapping(
                world_size=world,
                rank=rank,
                tp_size=tp_size,
                pp_size=pp,
                moe_tp_size=2,
                moe_ep_size=tp_size // 2,
                enable_attention_dp=attn_dp,
                gpus_per_node=gpn,
            ),
            allreduce_strategy=strategy,
        )
        monkeypatch.setattr(dist_ops, "get_allreduce_workspace", lambda m: ws_calls.append(m) or ws)
        monkeypatch.setattr(dec_mod, "force_all_reduce_deterministic", lambda: det)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _: SimpleNamespace(multi_processor_count=1),
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        return dec_mod.ShortcutDecoder(mc).allreduce_args

    def run(*args, **kwargs):
        return [build(*args, **kwargs)["strategy"]]

    assert run(AllReduceStrategy.AUTO) == [int(AllReduceStrategy.AUTO)]
    assert run(AllReduceStrategy.ONESHOT) == [int(AllReduceStrategy.ONESHOT)]
    assert not warnings
    for strategy in (AllReduceStrategy.MNNVL, AllReduceStrategy.SYMM_MEM):
        assert run(strategy) == [int(AllReduceStrategy.AUTO)]
        assert [key for _, key in warnings] == [f"shortcut_allreduce_{strategy.name}"]
        assert f"allreduce_strategy={strategy.name} as AUTO" in warnings[0][0]
        warnings.clear()
    assert run(AllReduceStrategy.MNNVL, attn_dp=True) == [int(AllReduceStrategy.NCCL)]
    assert run(AllReduceStrategy.SYMM_MEM, det=True) == [int(AllReduceStrategy.NCCL)]
    assert not warnings
    with pytest.raises(ValueError, match="allreduce_strategy=UB"):
        run(AllReduceStrategy.UB)

    assert run(None) == [int(AR.AUTO)] and run(0) == [int(AR.NCCL)]
    assert run(AR.NCCL_SYMMETRIC) == [int(AR.NCCL_SYMMETRIC)] and not warnings
    for s in (AR.AUTO, AR.NCCL):
        ar = build(s, world=8, gpn=4)
        assert ar["strategy"] == int(AR.NCCL) and ar["workspace"] is None and not ws_calls
    assert not warnings
    for s in (AR.ONESHOT, AR.MNNVL, AR.NCCL_SYMMETRIC):
        ar = build(s, world=8, gpn=4)
        assert ar["strategy"] == int(AR.NCCL) and ar["workspace"] is None and not ws_calls
        assert f"allreduce_strategy={s.name} as NCCL across nodes" in warnings[0][0]
        warnings.clear()
    assert run(AR.MNNVL, attn_dp=True, world=8, gpn=4) == [int(AR.NCCL)]
    assert run(AR.SYMM_MEM, det=True, world=8, gpn=4) == [int(AR.NCCL)] and not warnings
    with pytest.raises(ValueError, match="allreduce_strategy=UB"):
        run(AR.UB, world=8, gpn=4)

    sym = build(AR.NCCL_SYMMETRIC, world=8, gpn=8)
    assert sym["strategy"] == int(AR.NCCL) and sym["workspace"] is None and not ws_calls
    assert "NCCL_SYMMETRIC as NCCL for 8-rank attention-TP" in warnings[0][0]
    warnings.clear()

    def set_mpi(*, g=8, p=8, cs=8, cr=0, loc=8, init=True, forbid=False):
        def _loc():
            assert not forbid
            return loc

        monkeypatch.setattr(build_info, "ENABLE_MULTI_DEVICE", True)
        monkeypatch.setattr(MPI, "Is_initialized", lambda: init)
        monkeypatch.setattr(MPI, "Is_finalized", lambda: False)
        monkeypatch.setattr(utils, "global_mpi_size", lambda: g)
        monkeypatch.setattr(utils, "mpi_world_size", lambda: p)
        monkeypatch.setattr(utils, "mpi_rank", lambda: 0)
        monkeypatch.setattr(
            bindings, "MpiComm", SimpleNamespace(size=lambda: cs, rank=lambda: cr, local_size=_loc)
        )

    set_mpi(loc=8)
    ar1 = build(AR.AUTO, world=8, gpn=8)
    assert ar1["strategy"] == int(AR.AUTO) and ar1["workspace"] is ws and len(ws_calls) == 1
    set_mpi(g=12, loc=4, forbid=True)
    split_ar = build(AR.AUTO, world=8, gpn=8)
    assert split_ar["strategy"] == int(AR.NCCL) and split_ar["workspace"] is None and not ws_calls
    assert "AUTO as NCCL in a split MPI session" in warnings[0][0]
    warnings.clear()
    with pytest.raises(RuntimeError, match="unsplit MPI"):
        build(AR.ONESHOT, world=8, gpn=8)
    assert not ws_calls
    bad = (
        {"loc": 4},
        {"g": 4, "forbid": True},
        {"cs": 12, "forbid": True},
        {"cr": 1, "forbid": True},
        {"p": 1, "forbid": True},
        {"init": False, "forbid": True},
    )
    for kw in bad:
        set_mpi(**kw)
        with pytest.raises(RuntimeError, match="Single-node 8-rank TP"):
            build(AR.AUTO, world=8, gpn=8)
        assert not ws_calls
    set_mpi(loc=8, forbid=True)
    with monkeypatch.context() as mp:
        # torch.classes.loaded_libraries is a read-only property backed by torch.ops.loaded_libraries.
        mp.setattr(torch.ops, "loaded_libraries", set())
        with pytest.raises(RuntimeError, match="initialized MPI"):
            build(AR.AUTO, world=8, gpn=8)
        assert not ws_calls

    # Intra-node TP8 inside PP2 x TP8 (2x8-GPU nodes): keep IPC strategies and downgrade NCCL_SYMMETRIC.
    for pp_stage_rank in (0, 8):
        assert run(AR.AUTO, world=16, tp=8, pp=2, rank=pp_stage_rank, gpn=8) == [int(AR.AUTO)]
        assert run(AR.ONESHOT, world=16, tp=8, pp=2, rank=pp_stage_rank, gpn=8) == [int(AR.ONESHOT)]
        assert not warnings
        sym_pp2 = build(AR.NCCL_SYMMETRIC, world=16, tp=8, pp=2, rank=pp_stage_rank, gpn=8)
        assert sym_pp2["strategy"] == int(AR.NCCL) and sym_pp2["workspace"] is None and not ws_calls
        assert "NCCL_SYMMETRIC as NCCL for 8-rank attention-TP" in warnings[0][0]
        warnings.clear()
        with pytest.raises(ValueError, match="allreduce_strategy=UB"):
            run(AR.UB, world=16, tp=8, pp=2, rank=pp_stage_rank, gpn=8)


@pytest.mark.cpu_only
def test_build_manifest_reassembles_every_rank_shard(monkeypatch, tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.manifest import (
        build_manifest,
        load_unquantized,
    )
    from tensorrt_llm.mapping import Mapping

    cfg = _text_config(block_types=["shortcut_moe_attn", "shortcut_moe_gdp"])
    monkeypatch.setattr(dec_mod, "allreduce_group_args", lambda m, strategy=0: {})
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=1),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    p0 = "model.language_model.layers.0."
    p1 = "model.language_model.layers.1."
    conv_total = sum(cfg.gdp_conv_section_widths)
    full_weights = {
        p0 + "self_attn.o_proj.weight": torch.arange(64 * 256, dtype=torch.bfloat16).view(64, 256),
        p1 + "mixer.conv1d.weight": torch.arange(conv_total * 4, dtype=torch.bfloat16).view(
            conv_total, 1, 4
        ),
        p0 + "moe.shared_experts.up_proj.weight": torch.arange(64 * 64, dtype=torch.bfloat16).view(
            64, 64
        ),
        p0 + "moe.experts.up_proj": torch.arange(4 * 64 * 32, dtype=torch.bfloat16).view(4, 64, 32),
        p0 + "moe.experts.down_proj": torch.arange(4 * 32 * 64, dtype=torch.bfloat16).view(
            4, 32, 64
        ),
    }

    decoders = []
    manifests = []
    for rank in range(4):
        mc = ModelConfig(
            pretrained_config=cfg,
            mapping=Mapping(world_size=4, rank=rank, tp_size=4, moe_tp_size=2, moe_ep_size=2),
        )
        d = dec_mod.ShortcutDecoder(mc)
        decoders.append(d)
        manifests.append(build_manifest(d))

    # Reassemble TP4 col/row shards, segmented GDP conv1d, and EP2 x MoE-TP2 3D expert banks.
    o_shards, su_shards, conv_shards = [], [], []
    exp_up, exp_down = {}, {}
    for d, man in zip(decoders, manifests):
        o_dst = torch.empty_like(d.w["l0_o"])
        load_unquantized(o_dst, man["l0_o"], full_weights)
        o_shards.append(o_dst)
        su_dst = torch.empty_like(d.w["l0_shared_up"])
        load_unquantized(su_dst, man["l0_shared_up"], full_weights)
        su_shards.append(su_dst)
        c_dst = torch.empty_like(d.w["l1_gdp_conv"])
        load_unquantized(c_dst, man["l1_gdp_conv"], full_weights)
        conv_shards.append(c_dst)
        eu_dst = torch.empty_like(d.w["l0_experts_up"])
        load_unquantized(eu_dst, man["l0_experts_up"], full_weights)
        ed_dst = torch.empty_like(d.w["l0_experts_down"])
        load_unquantized(ed_dst, man["l0_experts_down"], full_weights)
        key = (d.slices["moe_ep_rank"], d.slices["moe_tp_rank"])
        exp_up[key], exp_down[key] = eu_dst, ed_dst

    torch.testing.assert_close(
        torch.cat(o_shards, dim=1), full_weights[p0 + "self_attn.o_proj.weight"]
    )
    torch.testing.assert_close(
        torch.cat(su_shards, dim=0), full_weights[p0 + "moe.shared_experts.up_proj.weight"]
    )
    # Reassemble each segmented GDP conv section across the 4 TP ranks.
    rebuilt_sections = []
    offset = 0
    for width in decoders[0].gdp_conv_sections:
        rebuilt_sections.append(torch.cat([c[offset : offset + width] for c in conv_shards], dim=0))
        offset += width
    torch.testing.assert_close(
        torch.cat(rebuilt_sections, dim=0), full_weights[p1 + "mixer.conv1d.weight"].squeeze(1)
    )
    for ep_rank in range(2):
        up_full = torch.cat([exp_up[(ep_rank, 0)], exp_up[(ep_rank, 1)]], dim=1)
        down_full = torch.cat([exp_down[(ep_rank, 0)], exp_down[(ep_rank, 1)]], dim=2)
        sl = slice(ep_rank * 2, (ep_rank + 1) * 2)
        torch.testing.assert_close(up_full, full_weights[p0 + "moe.experts.up_proj"][sl])
        torch.testing.assert_close(down_full, full_weights[p0 + "moe.experts.down_proj"][sl])

    # Catalog slot assignments are tuples and may reorder or replicate experts.
    # A lazy bank supports basic tensor windows, so stream these expert rows separately.
    bank_key = p0 + "moe.experts.up_proj"
    bank_path = tmp_path / "expert_bank.safetensors"
    save_file({bank_key: full_weights[bank_key]}, str(bank_path))
    slots = (3, 1, 3)
    window = (slots, slice(1, 5), slice(3, 8))
    loaded = torch.empty((len(slots), 4, 5), dtype=torch.bfloat16)
    with safe_open(str(bank_path), framework="pt", device="cpu") as checkpoint:
        load_unquantized(
            loaded, [(bank_key, window, None, None)], {bank_key: checkpoint.get_slice(bank_key)}
        )
    expected = torch.stack([full_weights[bank_key][expert, 1:5, 3:8] for expert in slots])
    torch.testing.assert_close(loaded, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA-backed GDP state")
def test_prefill_retains_the_clamped_state():
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp import _prefill

    # With no keys or values, the only state change is the decay once per token.
    # A large resumed state makes an epsilon added to the linear gate observable.
    with torch.device("cuda"):
        q = torch.zeros(2, 10, 128, dtype=torch.bfloat16)
        k = torch.zeros(2, 3, 10, 128, dtype=q.dtype)
        v = torch.zeros(2, 3, 10, 64, dtype=q.dtype)
        log_decay = torch.full((2, 10), -20.0)
        beta = torch.ones(2, 3, 10)
        state = torch.full((2, 10, 64, 128), 1e9)
        _prefill(
            q,
            k,
            v,
            log_decay,
            beta,
            state,
            torch.tensor([0, 1]),
            torch.tensor([True, False]),
            torch.tensor([0, 1, 2]),
        )
        expected = torch.full_like(state[0], 1e9 * math.exp(-20.0))
        torch.testing.assert_close(state[0], expected, rtol=1e-4, atol=1e-5)
        assert torch.count_nonzero(state[1]) == 0


@pytest.mark.cpu_only
def test_force_deterministic_keeps_the_gdp_prefill_recurrence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chunked GDP prefill picks its kernel by the rows of the whole step. Under
    FORCE_DETERMINISTIC=1 a decoder that binds it runs `gdp_recurrent` instead. The constructor
    binds `gdp_recurrent` on the instance and leaves the class binding as is."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import Sm90ShortcutDecoder
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp import gdp_recurrent
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_chunk_prefill import (
        gdp_chunk_prefill,
    )
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(multi_processor_count=1)
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class OptedIn(Sm90ShortcutDecoder):
        gdp_prefill_recurrence = gdp_chunk_prefill

    model_config = ModelConfig(
        pretrained_config=_text_config(), mapping=Mapping(world_size=1, rank=0, tp_size=1)
    )
    for deterministic, bound in (("1", gdp_recurrent), ("0", gdp_chunk_prefill)):
        monkeypatch.setenv("FORCE_DETERMINISTIC", deterministic)
        decoder = OptedIn(model_config)
        assert decoder.batch_invariant is (deterministic == "1")
        assert decoder.gdp_prefill_recurrence is bound
    assert OptedIn.gdp_prefill_recurrence is gdp_chunk_prefill


@pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.served_names()} NVFP4 paged attention",
)
def test_native_nvfp4_kv_continuation_across_pages():
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.indexer import IndexPlan
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_kv_store_nvfp4 import (
        qsa_paged_kv_store_nvfp4,
        qsa_paged_kv_store_nvfp4_sm90,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_sparse_gqa_nvfp4 import (
        qsa_paged_sparse_gqa_nvfp4,
        qsa_paged_sparse_gqa_nvfp4_sm90,
    )

    page_size, head_dim, query_heads = 32, 256, 8
    with torch.device("cuda"):
        table = torch.tensor([[1, 0]], dtype=torch.int32)
        slot_scale = 24
        offsets = torch.stack([table * slot_scale, table * slot_scale + 1], dim=1)
        generator = torch.Generator(device="cuda").manual_seed(5)
        slots = table.numel()
        data = torch.randint(
            256, (slots, 2, 1, page_size, head_dim // 2), dtype=torch.uint8, generator=generator
        )
        scales = torch.randint(
            0x28,
            0x3B,
            (slots, 2, 1, page_size, head_dim // 16),
            dtype=torch.uint8,
            generator=generator,
        )
        planes = (data[:, 0], data[:, 1], scales[:, 0], scales[:, 1])
        layout = SimpleNamespace(nvfp4_planes={5: planes}, slot_scale=slot_scale)
        calibration = torch.tensor([1.0, 0.25, 0.5])
        if torch.cuda.get_device_capability()[0] >= 10:
            kv_store_op, sparse_gqa_op = qsa_paged_kv_store_nvfp4, qsa_paged_sparse_gqa_nvfp4
        else:
            kv_store_op, sparse_gqa_op = (
                qsa_paged_kv_store_nvfp4_sm90,
                qsa_paged_sparse_gqa_nvfp4_sm90,
            )
        for start, count in ((0, page_size), (page_size, 2)):
            positions = torch.arange(start, start + count, dtype=torch.int32)
            req = torch.zeros_like(positions)
            plan = IndexPlan(
                layout,
                offsets,
                req,
                positions,
                count if not start else 0,
                64,
                [],
                nvfp4_kv_store=kv_store_op,
                nvfp4_sparse_gqa=sparse_gqa_op,
            )
            qkv = torch.randn(
                count, query_heads + 2, head_dim, dtype=torch.bfloat16, generator=generator
            )
            q, k, v = qkv.split((query_heads, 1, 1), dim=1)
            packed = qsa_paged_kv_store_nvfp4.reference(
                k,
                v,
                *planes,
                req,
                positions,
                table,
                page_size,
                calibration.reciprocal(),
            )
            keys = torch.arange(64, dtype=torch.int32)
            selected = torch.where(keys <= positions[:, None], keys, -1)
            expected = qsa_paged_sparse_gqa_nvfp4.reference(
                q,
                *packed,
                calibration,
                table,
                selected,
                req,
                page_size,
                head_dim**-0.5,
            )
            actual = plan.attend_nvfp4(
                5, qkv.flatten(1), None, calibration, calibration.reciprocal()
            )
            for cached, reference in zip(planes, packed):
                torch.testing.assert_close(cached, reference, rtol=0, atol=0)
            # The sparse kernel rounds probabilities before multiplying V.
            torch.testing.assert_close(actual, expected.flatten(1), rtol=0.015625, atol=0.015625)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.served_names()} BF16 paged sparse attention",
)
def test_bf16_triton_kv_continuation_across_pages() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.indexer import IndexPlan
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_kv_store_bf16 import (
        qsa_paged_kv_store_bf16,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_sparse_gqa_bf16 import (
        qsa_paged_sparse_gqa_bf16,
    )

    page_size, head_dim, query_heads = 32, 256, 8
    with torch.device("cuda"):
        table = torch.tensor([[1, 0]], dtype=torch.int32)
        slot_scale = 24
        offsets = torch.stack([table * slot_scale, table * slot_scale + 1], dim=1)
        generator = torch.Generator(device="cuda").manual_seed(7)
        slots = table.numel()
        pool = torch.zeros(slots, 2, 1, page_size, head_dim, dtype=torch.bfloat16)
        ref_pool = pool.clone()
        planes = (pool[:, 0], pool[:, 1])
        ref_planes = (ref_pool[:, 0], ref_pool[:, 1])
        layout = SimpleNamespace(nvfp4_planes={}, bf16_planes={5: planes}, slot_scale=slot_scale)
        for start, count in ((0, page_size), (page_size, 2)):
            positions = torch.arange(start, start + count, dtype=torch.int32)
            req = torch.zeros_like(positions)
            plan = IndexPlan(layout, offsets, req, positions, count if not start else 0, 64, [])
            qkv = torch.randn(
                count, query_heads + 2, head_dim, dtype=torch.bfloat16, generator=generator
            )
            q, k, v = qkv.split((query_heads, 1, 1), dim=1)
            qsa_paged_kv_store_bf16.reference(k, v, *ref_planes, req, positions, table, page_size)
            keys = torch.arange(64, dtype=torch.int32)
            selected = torch.where(keys <= positions[:, None], keys, -1)
            expected = qsa_paged_sparse_gqa_bf16.reference(
                q, *ref_planes, table, selected, req, page_size, head_dim**-0.5
            )
            actual = plan.attend_bf16(5, qkv.flatten(1), None)
            assert torch.equal(pool, ref_pool)
            torch.testing.assert_close(actual, expected.flatten(1), rtol=0.015625, atol=0.015625)


@pytest.mark.cpu_only
def test_read_streams_dispatch_hopper_vs_blackwell() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_10x__default.modeling import (
        ShortcutBf16ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.modeling import (
        ShortcutBf16Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
        ShortcutDecoder,
        Sm90ShortcutDecoder,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.indexer import IndexState
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_10x__default.modeling import (
        Mxfp8Decoder,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.modeling import (
        Mxfp8Sm90Decoder,
        Mxfp8Sm90Tp4Decoder,
        ShortcutMxfp8Sm90ForCausalLM,
        ShortcutMxfp8Sm90Tp4ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.modeling import (
        Nvfp4Decoder,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.modeling import (
        Nvfp4Sm90Decoder,
        ShortcutNvfp4Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_kv_store_nvfp4 import (
        qsa_paged_kv_store_nvfp4,
        qsa_paged_kv_store_nvfp4_sm90,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_sparse_gqa_nvfp4 import (
        qsa_paged_sparse_gqa_nvfp4,
        qsa_paged_sparse_gqa_nvfp4_sm90,
    )

    hopper_decoders = (
        ShortcutBf16Sm90ForCausalLM.decoder_cls,
        Mxfp8Sm90Decoder,
        Mxfp8Sm90Tp4Decoder,
        Nvfp4Sm90Decoder,
    )
    blackwell_decoders = (ShortcutBf16ForCausalLM.decoder_cls, Mxfp8Decoder, Nvfp4Decoder)
    for cls in hopper_decoders:
        assert issubclass(cls, Sm90ShortcutDecoder)
        assert cls._read_streams is Sm90ShortcutDecoder._read_streams
        assert cls.bf16_triton_kv is True
        assert cls.nvfp4_kv_store is qsa_paged_kv_store_nvfp4_sm90
        assert cls.nvfp4_sparse_gqa is qsa_paged_sparse_gqa_nvfp4_sm90
    for cls in blackwell_decoders:
        assert not issubclass(cls, Sm90ShortcutDecoder)
        assert cls._read_streams is ShortcutDecoder._read_streams
        assert cls.bf16_triton_kv is False
        assert cls.nvfp4_kv_store is qsa_paged_kv_store_nvfp4
        assert cls.nvfp4_sparse_gqa is qsa_paged_sparse_gqa_nvfp4
    assert Sm90ShortcutDecoder._read_streams is not ShortcutDecoder._read_streams

    class _DummyManager:
        pass

    mgr = _DummyManager()
    for store_op, gqa_op in (
        (qsa_paged_kv_store_nvfp4_sm90, qsa_paged_sparse_gqa_nvfp4_sm90),
        (qsa_paged_kv_store_nvfp4, qsa_paged_sparse_gqa_nvfp4),
    ):
        state = IndexState(
            64,
            [0],
            1,
            index_dim=64,
            nvfp4_kv=True,
            nvfp4_kv_store=store_op,
            nvfp4_sparse_gqa=gqa_op,
        )
        assert state.nvfp4_kv_store is store_op and state.nvfp4_sparse_gqa is gqa_op
        layout = SimpleNamespace(nvfp4_planes={}, bf16_planes={}, slot_scale=1, pool=0)
        state._layouts[mgr] = layout
        md = SimpleNamespace(
            kv_cache_manager=mgr,
            num_seqs=1,
            num_contexts=1,
            num_ctx_tokens=1,
            seq_lens=torch.tensor([1], dtype=torch.int32),
            seq_lens_cuda=torch.tensor([1], dtype=torch.int32),
            kv_lens_runtime=torch.tensor([1], dtype=torch.int32),
            kv_lens_cuda_runtime=torch.tensor([1], dtype=torch.int32),
            kv_cache_block_offsets=torch.zeros((1, 1, 2, 1), dtype=torch.int32),
            max_seq_len=64,
        )
        prefill = state.prefill_plan(md, 1)
        assert prefill.nvfp4_kv_store is store_op and prefill.nvfp4_sparse_gqa is gqa_op
        state._rows = torch.arange(1, dtype=torch.int32)
        state._width = 64
        decode = state.decode_plan(md, 1)
        assert decode.nvfp4_kv_store is store_op and decode.nvfp4_sparse_gqa is gqa_op
    for causal_cls in (
        ShortcutBf16Sm90ForCausalLM,
        ShortcutMxfp8Sm90ForCausalLM,
        ShortcutMxfp8Sm90Tp4ForCausalLM,
        ShortcutNvfp4Sm90ForCausalLM,
    ):
        assert causal_cls.get_model_defaults(None) == {
            "kv_cache_config": {"free_gpu_memory_fraction": 0.6}
        }

    class _Stub:
        _blend_streams = staticmethod(ShortcutDecoder._blend_streams_matmul)

        @staticmethod
        def _norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            return x

    stub = _Stub()
    streams = torch.randn(4, 4, 16, dtype=torch.float32)
    factors = torch.randn(4, dtype=torch.float32)
    weight = torch.ones(16, dtype=torch.bfloat16)

    expected_fp32 = torch.einsum("s,nsd->nd", factors.double(), streams.double()).to(weight.dtype)
    sm90_out = Sm90ShortcutDecoder._read_streams(stub, streams, factors, weight)
    sm100_out = ShortcutDecoder._read_streams(stub, streams, factors, weight)
    torch.testing.assert_close(sm90_out, expected_fp32, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(sm100_out, expected_fp32, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(sm90_out, sm100_out, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_read_streams_batch_invariant_matches_across_batch_sizes() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import Sm90ShortcutDecoder

    class _Stub:
        @staticmethod
        def _norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            return x

    stub = _Stub()
    with torch.device("cuda"):
        gen = torch.Generator(device="cuda").manual_seed(0)
        streams = torch.randn(3076, 4, 256, dtype=torch.float32, generator=gen)
        factors = torch.randn(4, dtype=torch.float32, generator=gen)
        weight = torch.ones(256, dtype=torch.bfloat16)
        mixed = Sm90ShortcutDecoder._read_streams(stub, streams, factors, weight)
        for idx in (0, 127, 1024, 3074, 3075):
            single = Sm90ShortcutDecoder._read_streams(
                stub, streams[idx : idx + 1], factors, weight
            )
            assert torch.equal(mixed[idx : idx + 1], single)


def _pass_logits(logits: torch.Tensor) -> torch.Tensor:
    """The scores a stub op writes. Every entry differs, so a lost or misplaced score shows."""
    return torch.arange(logits.numel(), dtype=torch.float32).view(logits.shape).to(logits.dtype)


def _chosen(lengths: torch.Tensor, topk: int) -> torch.Tensor:
    """The positions a stub top-k op writes. Each row differs, so a lost or misplaced row shows."""
    return (lengths[:, None].long() * topk + torch.arange(topk)).to(torch.int32)


def _one_pass_plan(idx_mod: Any, *, nvfp4_index: bool = False, **ops: Any) -> Any:
    """A sparse plan of one row at position 40: one pass of 64 keys and logical indices."""
    layout = SimpleNamespace(
        slot_scale=2,
        nvfp4_index=nvfp4_index,
        nvfp4_planes={},
        bf16_planes={0: None},
        views={0: torch.zeros(1, 32, 1, 64, dtype=torch.bfloat16)},
        layer_in_pool={0: 0},
    )
    rows = torch.zeros(1, dtype=torch.int32)
    passes = [idx_mod._Pass(0, 1, rows, rows + 1, 1, 64, 16)]
    return idx_mod.IndexPlan(
        layout, torch.zeros(1, 2, 2, dtype=torch.int32), rows, rows + 40, 0, 16, passes, **ops
    )


@pytest.mark.cpu_only
def test_fp8_kv_cache_binds_the_fp8_attention_seam(monkeypatch: pytest.MonkeyPatch) -> None:
    """An FP8 KV cache selects the FP8 attention and index wiring, the MTP layer included."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.fp8_kv_variants_sm90 import (
        SM90_FP8_KV_OPS_FAST,
    )
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=1),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class Fp8Decoder(dec_mod.Sm90ShortcutDecoder):
        # A target that declares FP8 pages binds their kernels, as the SM90 MXFP8 target does.
        fp8_kv_ops = SM90_FP8_KV_OPS_FAST

    def build(cls: type, kv_algo: QuantAlgo | None, **overrides: object) -> object:
        cfg = _text_config(
            mtp_use_repeated_layer=True,
            moe_shortcut_disable_mtp=True,
            num_nextn_predict_layers=1,
            **overrides,
        )
        mc = ModelConfig(
            pretrained_config=cfg,
            mapping=Mapping(world_size=1, rank=0, tp_size=1),
            spec_config=MTPDecodingConfig(max_draft_len=2),
            quant_config=QuantConfig(kv_cache_quant_algo=kv_algo),
        )
        return cls(mc)

    fp8 = build(Fp8Decoder, QuantAlgo.FP8)
    assert fp8.fp8_kv and fp8._attend is dec_mod.ShortcutDecoder._attention_fp8
    # The repeated MTP layer (index 1) shares the FP8 index state of the attention layer.
    assert fp8.index.layers == [0, 1]
    assert fp8.index.fp8_kv_ops is SM90_FP8_KV_OPS_FAST
    assert not fp8.index.bf16_triton_kv and not fp8.index.nvfp4_kv
    bf16 = build(Fp8Decoder, None)
    assert not bf16.fp8_kv and bf16._attend is dec_mod.ShortcutDecoder._attention_bf16_triton
    assert bf16.index.fp8_kv_ops is None and bf16.index.bf16_triton_kv
    # The family decoders bind no FP8 kernels; routing refuses FP8 pages before them.
    for cls in (dec_mod.ShortcutDecoder, dec_mod.Sm90ShortcutDecoder):
        with pytest.raises(ValueError, match="binds no kernels for an FP8 KV cache"):
            build(cls, QuantAlgo.FP8)
    with pytest.raises(ValueError, match="requires index_topk"):
        build(Fp8Decoder, QuantAlgo.FP8, index_topk=None)


@pytest.mark.cpu_only
def test_index_scores_op_is_a_decoder_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    """BF16 index keys are scored by the decoder class's `index_scores_op`, `index_scores`
    unless a target binds another."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import indexer as idx_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_10x__default.modeling import (
        ShortcutBf16ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.modeling import (
        ShortcutBf16Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_10x__default.modeling import (
        ShortcutMxfp8ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.modeling import (
        ShortcutMxfp8Sm90ForCausalLM,
        ShortcutMxfp8Sm90Tp4ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.modeling import (
        ShortcutNvfp4ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.modeling import (
        ShortcutNvfp4Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_scores import (
        index_scores,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_scores_sm90 import (
        index_scores_sm90,
    )
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig
    from tensorrt_llm.mapping import Mapping

    # The family decoders and each routed target bind exactly this op. A target that binds
    # another op changes its own entry.
    assert dec_mod.ShortcutDecoder.index_scores_op is index_scores
    assert dec_mod.Sm90ShortcutDecoder.index_scores_op is index_scores
    for target, op in (
        (ShortcutBf16ForCausalLM, index_scores),
        (ShortcutMxfp8ForCausalLM, index_scores),
        (ShortcutNvfp4ForCausalLM, index_scores),
        (ShortcutBf16Sm90ForCausalLM, index_scores),
        (ShortcutMxfp8Sm90ForCausalLM, index_scores),
        (ShortcutMxfp8Sm90Tp4ForCausalLM, index_scores),
        (ShortcutNvfp4Sm90ForCausalLM, index_scores),
    ):
        assert target.decoder_cls.index_scores_op is op, target.__name__

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=1),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class OptInDecoder(dec_mod.Sm90ShortcutDecoder):
        index_scores_op = index_scores_sm90

    def build(cls: type[dec_mod.ShortcutDecoder]) -> dec_mod.ShortcutDecoder:
        cfg = _text_config(
            mtp_use_repeated_layer=True, moe_shortcut_disable_mtp=True, num_nextn_predict_layers=1
        )
        mc = ModelConfig(
            pretrained_config=cfg,
            mapping=Mapping(world_size=1, rank=0, tp_size=1),
            spec_config=MTPDecodingConfig(max_draft_len=2),
        )
        return cls(mc)

    # The index state of the attention layer and of the repeated MTP layer carries the binding.
    for cls, op in (
        (dec_mod.ShortcutDecoder, index_scores),
        (dec_mod.Sm90ShortcutDecoder, index_scores),
        (OptInDecoder, index_scores_sm90),
    ):
        decoder = build(cls)
        assert decoder.index.layers == [0, 1] and decoder.index.index_scores_op is op

    # A plan scores each pass with the bound op. The top-k reads those scores, and select()
    # returns the positions that the top-k writes.
    calls = []

    def score(
        q: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        *tiles_logits_splits: Any,
    ) -> torch.Tensor:
        logits = tiles_logits_splits[2]
        calls.append(row_len.tolist())
        return logits.copy_(_pass_logits(logits))

    def keep(logits: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        assert torch.equal(logits, _pass_logits(logits))
        return out.copy_(_chosen(lengths, out.shape[1]))

    plan = _one_pass_plan(idx_mod, index_scores_op=score, index_topk_op=keep)
    selected = plan.select(0, torch.zeros(1, 64, dtype=torch.bfloat16))
    assert calls == [[41]]
    assert torch.equal(selected, _chosen(plan.lengths, 16))


@pytest.mark.cpu_only
def test_index_topk_op_is_a_decoder_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each pass keeps its rows' top-k with the decoder class's `index_topk_op`:
    `index_topk_rows` unless an SM90 target binds `index_topk_rows_sm90`. The attention layers
    and the repeated MTP layer share the binding through one index state."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.catalog._op import Arch
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import indexer as idx_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_10x__default.modeling import (
        ShortcutBf16ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.modeling import (
        ShortcutBf16Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_10x__default.modeling import (
        ShortcutMxfp8ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.modeling import (
        ShortcutMxfp8Sm90ForCausalLM,
        ShortcutMxfp8Sm90Tp4ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.modeling import (
        ShortcutNvfp4ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.modeling import (
        ShortcutNvfp4Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows import (
        index_topk_rows,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows_sm90 import (
        index_topk_rows_sm90,
    )
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig
    from tensorrt_llm.mapping import Mapping

    # The family decoders and each routed target bind exactly this op. The SM90 op serves SM90
    # alone. An SM90 target that opts in to it changes its own entry.
    assert index_topk_rows_sm90.ARCHS == frozenset({Arch.SM_90})
    assert dec_mod.ShortcutDecoder.index_topk_op is index_topk_rows
    assert dec_mod.Sm90ShortcutDecoder.index_topk_op is index_topk_rows
    for target, op in (
        (ShortcutBf16ForCausalLM, index_topk_rows),
        (ShortcutMxfp8ForCausalLM, index_topk_rows),
        (ShortcutNvfp4ForCausalLM, index_topk_rows),
        (ShortcutBf16Sm90ForCausalLM, index_topk_rows),
        (ShortcutMxfp8Sm90ForCausalLM, index_topk_rows_sm90),
        (ShortcutMxfp8Sm90Tp4ForCausalLM, index_topk_rows_sm90),
        (ShortcutNvfp4Sm90ForCausalLM, index_topk_rows),
    ):
        assert target.decoder_cls.index_topk_op is op, target.__name__

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=1),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class OptInDecoder(dec_mod.Sm90ShortcutDecoder):
        index_topk_op = index_topk_rows_sm90

    cfg = _text_config(
        mtp_use_repeated_layer=True, moe_shortcut_disable_mtp=True, num_nextn_predict_layers=1
    )
    mc = ModelConfig(
        pretrained_config=cfg,
        mapping=Mapping(world_size=1, rank=0, tp_size=1),
        spec_config=MTPDecodingConfig(max_draft_len=2),
    )
    for cls, op in (
        (dec_mod.ShortcutDecoder, index_topk_rows),
        (dec_mod.Sm90ShortcutDecoder, index_topk_rows),
        (OptInDecoder, index_topk_rows_sm90),
    ):
        decoder = cls(mc)
        # The instance reads the op itself, not a method bound to the decoder.
        assert decoder.index_topk_op is op
        assert decoder.index.layers == [0, 1] and decoder.index.index_topk_op is op

    # Every plan of the index state, prefill and decode, keeps each pass's rows with its op on
    # the scores of the pass. select() returns the positions that the op writes.
    calls = []

    def keep(logits: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        assert torch.equal(logits, _pass_logits(logits))
        calls.append((logits.shape[0], lengths.tolist(), out.shape))
        return out.copy_(_chosen(lengths, out.shape[1]))

    def score(
        q: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        *tiles_logits_splits: Any,
    ) -> torch.Tensor:
        logits = tiles_logits_splits[2]
        return logits.copy_(_pass_logits(logits))

    state = idx_mod.IndexState(
        16, [0], 1, index_dim=64, bf16_triton_kv=True, index_scores_op=score, index_topk_op=keep
    )
    manager = type("Manager", (), {})()
    state._layouts[manager] = SimpleNamespace(
        pool=0,
        slot_scale=2,
        nvfp4_index=False,
        nvfp4_planes={},
        bf16_planes={0: None},
        views={0: torch.zeros(4, 32, 1, 64, dtype=torch.bfloat16)},
        layer_in_pool={0: 0},
    )
    state._rows = torch.arange(2, dtype=torch.int32)
    # The decode tiles that `bind` derives for one-token rows: one tile of one row per request.
    state._decode_tiles = {
        1: (torch.arange(2, dtype=torch.int32), torch.ones(2, dtype=torch.int32))
    }
    state._width = 64
    state._buffers = idx_mod._DecodeBuffers(
        torch.empty(2, 16, dtype=torch.int32), None, torch.empty(2, 64)
    )
    kv_lens = torch.tensor([40, 30], dtype=torch.int32)
    md = SimpleNamespace(
        kv_cache_manager=manager,
        kv_cache_block_offsets=torch.zeros(1, 2, 2, 2, dtype=torch.int32),
        num_seqs=2,
        num_contexts=0,
        num_ctx_tokens=0,
        max_seq_len=64,
        kv_lens_cuda_runtime=kv_lens,
    )
    selected = state.plan(md, 2).select(0, torch.zeros(2, 64, dtype=torch.bfloat16))
    assert calls == [(2, [40, 30], (2, 16))]
    assert torch.equal(selected, _chosen(kv_lens, 16))
    seq_lens = torch.tensor([3, 1], dtype=torch.int32)
    prefill = SimpleNamespace(
        **{
            **vars(md),
            "num_contexts": 1,
            "num_ctx_tokens": 3,
            "seq_lens_cuda": seq_lens,
            "seq_lens": seq_lens,
            "kv_lens_runtime": kv_lens,
        }
    )
    calls.clear()
    selected = state.plan(prefill, 4).select(0, torch.zeros(4, 64, dtype=torch.bfloat16))
    # A mixed step selects its context rows and its generation row in separate passes.
    assert calls == [(3, [38, 39, 40], (3, 16)), (1, [30], (1, 16))]
    assert torch.equal(selected, _chosen(torch.tensor([38, 39, 40, 30]), 16))


@pytest.mark.cpu_only
def test_fp16_logits_keep_the_fp16_top_k(monkeypatch: pytest.MonkeyPatch) -> None:
    """FP16 logits keep their top-k with `index_topk_rows_fp16`, not with the bound FP32 op."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import indexer as idx_mod

    def fp32_op(*args: object) -> None:
        raise AssertionError("FP16 logits reached the FP32 top-k op")

    def score(
        q: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        *tiles_logits_splits: Any,
    ) -> torch.Tensor:
        logits = tiles_logits_splits[2]
        return logits.copy_(_pass_logits(logits))

    seen = []

    def fp16_op(
        logits: torch.Tensor, lengths: torch.Tensor, indices: torch.Tensor, *, sorting: str
    ) -> torch.Tensor:
        assert logits.dtype == torch.float16 and torch.equal(logits, _pass_logits(logits))
        seen.append(sorting)
        return indices.copy_(_chosen(lengths, indices.shape[1]))

    monkeypatch.setattr(idx_mod, "index_topk_rows_fp16", fp16_op)
    plan = _one_pass_plan(idx_mod, fp16_logits=True, index_scores_op=score, index_topk_op=fp32_op)
    selected = plan.select(0, torch.zeros(1, 64, dtype=torch.bfloat16))
    assert seen == ["ascending"]
    assert torch.equal(selected, _chosen(plan.lengths, 16))


@pytest.mark.cpu_only
def test_nvfp4_index_keys_keep_the_nvfp4_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    """NVFP4 index keys are scored by `index_scores_nvfp4`, not by the bound BF16 score op."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import indexer as idx_mod

    def bf16_op(*args: object) -> None:
        raise AssertionError("NVFP4 index keys reached the BF16 score op")

    seen = []

    def nvfp4_op(
        q: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        *tiles_logits_splits: Any,
        is_decode: bool,
    ) -> None:
        logits = tiles_logits_splits[2]
        seen.append(is_decode)
        logits.copy_(_pass_logits(logits))

    def keep(logits: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        assert torch.equal(logits, _pass_logits(logits))
        return out.copy_(_chosen(lengths, out.shape[1]))

    monkeypatch.setattr(idx_mod, "index_scores_nvfp4", nvfp4_op)
    plan = _one_pass_plan(idx_mod, nvfp4_index=True, index_scores_op=bf16_op, index_topk_op=keep)
    selected = plan.select(0, torch.zeros(1, 64, dtype=torch.bfloat16))
    assert seen == [False]
    assert torch.equal(selected, _chosen(plan.lengths, 16))


@pytest.mark.cpu_only
def test_decode_plan_gives_each_request_one_row_tile(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pure decode step scores the 2 to 16 verify rows of a request as one row tile, as a
    mixed step does, and a wider request as tiles of 16 rows and the rest. A pass then holds
    whole requests. A score buffer of fewer rows than a request gives each row a tile of its
    own. FP8 index pages take the tiles of BF16 index keys, and their score op reads them."""
    import sys

    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import indexer as idx_mod

    # `bind` compiles the top-k engine of the score width, which the plans do not need.
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host",
        SimpleNamespace(warmup_prefill=lambda *args, **kwargs: None),
    )
    num_sms, width, num_requests, topk = 1, 4096, 7, 16

    class _Manager:
        mixed_precision_max_seq_len = width

    manager = _Manager()
    md = SimpleNamespace(
        kv_cache_manager=manager,
        max_num_sequences=num_requests,
        # Requests of up to 17 verify rows.
        max_total_draft_tokens=16,
        max_seq_len=width,
        num_seqs=num_requests,
        kv_lens_cuda_runtime=torch.arange(100, 100 + num_requests, dtype=torch.int32),
        kv_cache_block_offsets=torch.zeros((1, num_requests, 2, 1), dtype=torch.int32),
    )
    layout = SimpleNamespace(
        pool=0,
        slot_scale=2,
        nvfp4_index=False,
        nvfp4_planes={},
        bf16_planes={},
        views={0: torch.zeros(1, 32, 1, 80, dtype=torch.uint8)},
    )

    def decode_plan(score_rows: int, verify_width: int, **switches: Any) -> idx_mod.IndexPlan:
        """The decode plan of a step over a score buffer of `score_rows` rows."""
        monkeypatch.setattr(idx_mod, "_DECODE_SCORE_BYTES", 4 * width * score_rows)
        state = idx_mod.IndexState(topk, [0], num_sms, index_dim=64, **switches)
        state.bind(md, torch.device("cpu"))
        assert state._buffers.logits.shape == (score_rows, width)
        state._layouts[manager] = layout
        return state.decode_plan(md, num_requests * verify_width)

    def passes(index_plan: idx_mod.IndexPlan) -> list[dict]:
        """The fields of each pass, with its tile tensors as lists."""
        return [
            dict(
                start=p.start,
                end=p.end,
                tile_starts=p.tile_starts.tolist(),
                tile_sizes=p.tile_sizes.tolist(),
                splits=p.splits,
                width=p.width,
                block_m=p.block_m,
                is_decode=p.is_decode,
            )
            for p in index_plan.passes
        ]

    def expected(score_rows: int, verify_width: int) -> list[dict]:
        """Passes of whole requests in tiles of at most 16 rows, or of one-row tiles when the
        score buffer holds fewer rows than a request."""
        request_rows = verify_width if verify_width <= score_rows else 1
        rows_per_pass = score_rows - score_rows % request_rows
        rows = num_requests * verify_width
        want = []
        for start in range(0, rows, rows_per_pass):
            end = min(rows, start + rows_per_pass)
            tiles = [
                (first + sub, min(16, request_rows - sub))
                for first in range(0, end - start, request_rows)
                for sub in range(0, request_rows, 16)
            ]
            want.append(
                dict(
                    start=start,
                    end=end,
                    tile_starts=[first for first, _ in tiles],
                    tile_sizes=[size for _, size in tiles],
                    splits=min(-(-32 * num_sms // len(tiles)), -(-width // 64)),
                    width=width,
                    block_m=16,
                    is_decode=True,
                )
            )
        return want

    scored = []

    def score(*args: Any) -> torch.Tensor:
        """The FP8 index-score op: records the tiles, rows and block_m of each pass."""
        tile_row0, tile_rows, logits, _, block_m = args[6:11]
        scored.append((tile_row0.tolist(), tile_rows.tolist(), block_m, logits.shape[0]))
        return logits.copy_(_pass_logits(logits))

    def keep(logits: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        return out.copy_(_chosen(lengths, out.shape[1]))

    fp8_ops = idx_mod.Fp8KvOps(None, None, score, None)
    # A buffer of 12 rows holds no request of 16 rows, and one of 40 rows holds two of 17.
    for score_rows in (12, 40):
        for verify_width in (1, 5, 7, 16, 17):
            case = dict(score_rows=score_rows, verify_width=verify_width)
            want = expected(score_rows, verify_width)
            fp8 = decode_plan(score_rows, verify_width, fp8_kv_ops=fp8_ops, index_topk_op=keep)
            assert passes(fp8) == want, case
            # BF16 index keys, with and without the BF16 Triton KV pages, take the same tiles.
            for switches in ({}, {"bf16_triton_kv": True}):
                bf16_keys = decode_plan(score_rows, verify_width, **switches)
                assert passes(bf16_keys) == want, (case, switches)
                assert torch.equal(bf16_keys.requests, fp8.requests), (case, switches)
                assert torch.equal(bf16_keys.positions, fp8.positions), (case, switches)
            # Every pass reads a prefix of one pair of int32 tile tensors.
            assert len({p.tile_starts.data_ptr() for p in fp8.passes}) == 1, case
            assert len({p.tile_sizes.data_ptr() for p in fp8.passes}) == 1, case
            for p in fp8.passes:
                assert p.tile_starts.dtype == p.tile_sizes.dtype == torch.int32, case
            # The FP8 index-score op scores every pass on its tiles, at the decode block_m.
            scored.clear()
            rows = num_requests * verify_width
            selected = fp8.select(0, torch.zeros(rows, 64, dtype=torch.bfloat16))
            assert scored == [
                (p["tile_starts"], p["tile_sizes"], 16, p["end"] - p["start"]) for p in want
            ], case
            assert torch.equal(selected, _chosen(fp8.lengths, topk)), case


@pytest.mark.cpu_only
def test_pp_zero_local_attention_binds_cache_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A PP stage with no local attention blocks must bind cache layout and index only once."""
    from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setattr(dec_mod, "allreduce_group_args", lambda m, strategy=0: {})
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=1),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def _make_decoder(block_types: list[str], pp_rank: int, *, mtp: bool):
        cfg = NemotronShortcutTextConfig(
            dtype=torch.bfloat16,
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=64,
            index_topk=16,
            index_head_dim=64,
            gdp_num_heads=4,
            gdp_num_groups=4,
            gdp_head_dim=32,
            gdp_key_head_dim=128,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            moe_shared_expert_intermediate_size=64,
            moe_latent_size=32,
            block_types=block_types,
            residual_in_fp32=True,
            moe_router_bias_space="logit",
            gdp_g_clamp_value=20.0,
            mtp_use_repeated_layer=True,
            moe_shortcut_disable_mtp=True,
            num_nextn_predict_layers=1,
        )
        spec_cfg = MTPDecodingConfig(max_draft_len=2) if mtp else None
        mapping = Mapping(world_size=2, rank=pp_rank, tp_size=1, pp_size=2)
        mc = ModelConfig(pretrained_config=cfg, mapping=mapping, spec_config=spec_cfg)
        dec = dec_mod.Sm90ShortcutDecoder(mc)
        dec.decode_target = SimpleNamespace(
            prepare=lambda md, rows: None,
            forward=lambda ids, emb, prep, lora: torch.zeros((1, 64), dtype=torch.bfloat16),
        )
        return dec

    x = torch.zeros((1, 64), dtype=torch.bfloat16)

    # 1. Control (last stage with local attention + MTP) and non-last stage with 0 local attention.
    for block_types, pp_rank, expect_index, expect_kv in (
        (["shortcut_moe_attn", "shortcut_moe_attn"], 1, True, {1: 0}),
        (["shortcut_moe_gdp", "shortcut_moe_attn"], 0, False, {}),
    ):
        dec = _make_decoder(block_types, pp_rank, mtp=True)
        assert (dec.index is not None) is expect_index
        if dec.index is not None:
            assert dec.index.nvfp4_kv_store is dec_mod.Sm90ShortcutDecoder.nvfp4_kv_store
            assert dec.index.nvfp4_sparse_gqa is dec_mod.Sm90ShortcutDecoder.nvfp4_sparse_gqa
        bind_calls = 0
        index_bind_calls = 0
        orig_bind = dec._bind_cache_layout

        def _spy_bind(md, _orig=orig_bind):
            nonlocal bind_calls
            bind_calls += 1
            return _orig(md)

        dec._bind_cache_layout = _spy_bind
        if dec.index is not None:

            def _fake_index_bind(md, device):
                nonlocal index_bind_calls
                index_bind_calls += 1

            dec.index.bind = _fake_index_bind

        layer_offsets = {1: 0, 2: 1} if expect_kv else {}
        md = SimpleNamespace(
            kv_cache_manager=SimpleNamespace(mamba_layer_cache=True, layer_offsets=layer_offsets),
            host_kv_cache_pool_mapping=torch.zeros((2, 2), dtype=torch.int32),
            num_contexts=0,
        )
        for _ in range(3):
            dec.forward(md, inputs_embeds=x)
        assert dec._cache_bound is True
        assert dec._kv_layer == expect_kv
        assert bind_calls == 1
        assert index_bind_calls == (1 if expect_index else 0)

    # 2. Last PP stage with 0 local attention + MTP: _cache_bound flips True only after
    #    both cache layout and index.bind succeed, and stays True across later forwards.
    dec = _make_decoder(["shortcut_moe_attn", "shortcut_moe_gdp"], pp_rank=1, mtp=True)
    assert dec.index is not None and dec.index.layers == [2]
    bind_calls = 0
    index_bind_calls = 0
    fail_once = True
    orig_bind = dec._bind_cache_layout

    def _spy_bind_last(md):
        nonlocal bind_calls
        bind_calls += 1
        return orig_bind(md)

    def _flaky_index_bind(md, device):
        nonlocal index_bind_calls, fail_once
        index_bind_calls += 1
        if fail_once:
            fail_once = False
            raise RuntimeError("injected index bind failure")

    dec._bind_cache_layout = _spy_bind_last
    dec.index.bind = _flaky_index_bind
    md = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(mamba_layer_cache=True, layer_offsets={2: 0}),
        host_kv_cache_pool_mapping=torch.zeros((1, 2), dtype=torch.int32),
        num_contexts=0,
    )
    with pytest.raises(RuntimeError, match="injected index bind failure"):
        dec.forward(md, inputs_embeds=x)
    assert dec._cache_bound is False
    for _ in range(3):
        dec.forward(md, inputs_embeds=x)
    assert dec._cache_bound is True
    assert dec._kv_layer == {}
    assert bind_calls == 2
    assert index_bind_calls == 2
    # 3. Target prepare() on a 0-trunk-attention last PP stage + MTP must NOT call
    #    core.index.plan on the target cache manager (which lacks the separate draft layer).
    assert dec.has_local_attention is False
    real_target = dec_mod.DecodeTarget(dec)
    target_md = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(layer_offsets={}),
        num_contexts=0,
        num_ctx_tokens=0,
        num_seqs=1,
        all_rank_num_tokens=[1],
    )
    monkeypatch.setattr(
        dec_mod,
        "attention_step_args",
        lambda md, n_rows, decode: {"predicted_tokens_per_seq": 1, "num_ctx_tokens": 0},
    )
    monkeypatch.setattr(dec_mod, "prepare_gdp_step", lambda md, rows: "gdp_step")
    prepared = real_target.prepare(target_md, rows=1)
    assert prepared.plan is None and prepared.gdp_step == "gdp_step"


@pytest.mark.cpu_only
def test_pp_eplb_registers_only_local_moe_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each PP stage must register static EPLB placements only for its own local MoE layers."""
    from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import expert_placement as ep_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.manifest import WeightLayout
    from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setattr(dec_mod, "allreduce_group_args", lambda m, strategy=0: {})
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=1),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    cfg = NemotronShortcutTextConfig(
        architectures=[NemotronShortcutTextConfig.causal_lm_architecture],
        dtype=torch.bfloat16,
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        index_topk=16,
        index_head_dim=64,
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_head_dim=32,
        gdp_key_head_dim=128,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=64,
        moe_latent_size=32,
        block_types=[
            "shortcut_moe_attn",
            "linear_attention",
            "shortcut_moe_gdp",
            "shortcut_moe_attn",
        ],
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
    )
    assignments = {
        0: [3, 2, 1, 0, 0, 1],
        2: [2, 3, 0, 1, 2, 3],
        3: [1, 0, 3, 2, 1, 0],
    }
    lb_cfg = MoeLoadBalancerConfig(
        num_slots=6,
        initial_global_assignments=assignments,
        layer_updates_per_iter=0,
    )

    stage_placements: list[set[str]] = []
    for pp_rank, expected_prefixes in ((0, ["l0_"]), (1, ["l2_", "l3_"])):
        registered: list[tuple[tuple[int, ...], int]] = []

        def _fake_register(
            slots, topk, repeat_count=1, *, view=None, aux_stream=None, _reg=registered
        ):
            del repeat_count, view, aux_stream
            _reg.append((slots.global_assignments, topk))
            return SimpleNamespace(slots=slots, _order=None, online=False)

        monkeypatch.setattr(ep_mod.EplbLayer, "register", staticmethod(_fake_register))
        mapping = Mapping(
            world_size=4,
            rank=pp_rank * 2,
            tp_size=2,
            pp_size=2,
            moe_tp_size=1,
            moe_ep_size=2,
            gpus_per_node=2,
        )
        mc = ModelConfig(pretrained_config=cfg, mapping=mapping, moe_load_balancer=lb_cfg)
        dec = dec_mod.Sm90ShortcutDecoder(mc)
        assert list(dec.expert_placements) == expected_prefixes
        assert len(registered) == len(expected_prefixes)
        for idx, prefix in enumerate(expected_prefixes):
            layer_id = int(prefix[1:-1])
            assert registered[idx] == (tuple(assignments[layer_id]), cfg.num_experts_per_tok)
            assert dec.w[f"{prefix}experts_up"].shape[0] == 3
        layout = WeightLayout.from_config(mc)
        assert list(layout.expert_slot_ids) == expected_prefixes
        stage_placements.append(set(dec.expert_placements))

    assert stage_placements[0].isdisjoint(stage_placements[1])
    assert stage_placements[0] | stage_placements[1] == {"l0_", "l2_", "l3_"}


@pytest.mark.cpu_only
def test_pp_non_last_forward_returns_empty_dict_and_validates_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-last PP stage skips dummy LMHead logits allocation and validates spec_metadata symmetrically."""
    from tensorrt_llm._torch.modeling_v2.eplb.eplb import EplbLayers
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import ShortcutForCausalLM

    super_calls = 0

    def _forbidden_super_forward(self, *args, **kwargs):
        nonlocal super_calls
        super_calls += 1
        raise AssertionError("non-last PP rank must not allocate dummy logits via super().forward")

    monkeypatch.setattr(ShortcutForCausalLM.__mro__[1], "forward", _forbidden_super_forward)

    model_calls: list[dict[str, object]] = []

    def _fake_model(**kwargs):
        model_calls.append(kwargs)
        return torch.zeros((4, 16), dtype=torch.bfloat16)

    for mtp_enabled in (False, True):
        wrapper = ShortcutForCausalLM.__new__(ShortcutForCausalLM)

        class _CallableModel:
            is_last_pp = False

            def __init__(self, mtp: bool) -> None:
                self.mtp_enabled = mtp
                self.eplb = EplbLayers()

            def __call__(self, **kwargs):
                return _fake_model(**kwargs)

        wrapper.model = _CallableModel(mtp_enabled)
        wrapper.spec_worker = None
        if mtp_enabled:
            with pytest.raises(ValueError, match="MTP requires speculative decoding metadata"):
                wrapper.forward(
                    SimpleNamespace(),
                    input_ids=torch.zeros(4, dtype=torch.int32),
                    spec_metadata=None,
                )
            out = wrapper.forward(
                SimpleNamespace(),
                input_ids=torch.zeros(4, dtype=torch.int32),
                return_context_logits=True,
                spec_metadata=SimpleNamespace(gather_ids=torch.arange(4)),
            )
            assert out == {}
        else:
            with pytest.raises(ValueError, match="speculative decoding metadata"):
                wrapper.forward(
                    SimpleNamespace(),
                    input_ids=torch.zeros(4, dtype=torch.int32),
                    spec_metadata=SimpleNamespace(),
                )
            out = wrapper.forward(
                SimpleNamespace(),
                input_ids=torch.zeros(4, dtype=torch.int32),
                return_context_logits=True,
                spec_metadata=None,
            )
            assert out == {}
    assert super_calls == 0
    assert len(model_calls) == 2


@pytest.mark.cpu_only
def test_sm90_nvfp4_lm_head_hook_routes_through_fp8_projection_sm90(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ShortcutNvfp4Sm90ForCausalLM hooks stock LMHead.apply_linear through fp8_projection_sm90 & _apply_rows."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default import (
        modeling as nvfp4_mod,
    )

    def _fake_fp8(
        x: torch.Tensor, w: torch.Tensor, s_in: torch.Tensor, s_w: torch.Tensor
    ) -> torch.Tensor:
        q_x = (x.float() / s_in.float()).to(torch.float8_e4m3fn).float()
        return (q_x @ w.float().T * (s_in.float() * s_w.float())).to(x.dtype)

    monkeypatch.setattr(nvfp4_mod, "fp8_projection_sm90", _fake_fp8)

    class _FakeLMHead:
        has_any_quant = True

        def __init__(self) -> None:
            gen = torch.Generator().manual_seed(41)
            self.weight = (torch.randn((32, 16), generator=gen) * 0.5).to(torch.float8_e4m3fn)
            self.input_scale = torch.tensor(0.5, dtype=torch.float32)
            self.weight_scale = torch.tensor(0.25, dtype=torch.float32)

        def apply_linear(self, input, bias, lora_params=None, layer_idx=None):
            raise AssertionError("stock cublas_scaled_mm apply_linear must be overridden on SM90")

    def _fake_parent_init(self, decoder, config, hidden_size, vocab_size) -> None:
        torch.nn.Module.__init__(self)
        self.model = decoder
        self.lm_head = _FakeLMHead()
        self.logits_processor = SimpleNamespace(allow_context_logits_plan=True)

    monkeypatch.setattr(dec_mod.DecoderModelForCausalLM, "__init__", _fake_parent_init)
    monkeypatch.setattr(dec_mod.DecoderModelForCausalLM, "__post_init__", lambda self: None)
    monkeypatch.setattr(dec_mod.DecoderModelForCausalLM, "__pp_init__", lambda self: None)
    monkeypatch.setattr(
        nvfp4_mod.ShortcutNvfp4Sm90ForCausalLM,
        "decoder_cls",
        staticmethod(
            lambda _mc: SimpleNamespace(
                batch_invariant=True,
                _apply_rows=dec_mod.ShortcutDecoder._fixed_rows,
                head_dim=64,
                tp_size=1,
                mtp_enabled=False,
                is_last_pp=True,
            )
        ),
    )

    mc = SimpleNamespace(
        pretrained_config=SimpleNamespace(hidden_size=16, vocab_size=32),
        mapping=SimpleNamespace(enable_attention_dp=False),
    )

    # Shared ShortcutForCausalLM uses FixedRowsLogitsProcessor under FORCE_DETERMINISTIC=1
    # while keeping stock LMHead apply_linear for SM10x targets.
    class _FakeBlackwellCausalLM(dec_mod.ShortcutForCausalLM):
        decoder_cls = staticmethod(
            lambda _mc: SimpleNamespace(
                batch_invariant=True,
                _apply_rows=dec_mod.ShortcutDecoder._fixed_rows,
                head_dim=64,
                tp_size=1,
                mtp_enabled=False,
                is_last_pp=True,
            )
        )

    bw_obj = _FakeBlackwellCausalLM(mc)
    assert isinstance(bw_obj.logits_processor, dec_mod.FixedRowsLogitsProcessor)
    assert bw_obj.logits_processor.allow_context_logits_plan is False
    with pytest.raises(AssertionError, match="stock cublas_scaled_mm"):
        bw_obj.lm_head.apply_linear(torch.zeros((1, 16), dtype=torch.bfloat16), None)

    obj = nvfp4_mod.ShortcutNvfp4Sm90ForCausalLM(mc)
    assert isinstance(obj.lm_head, _FakeLMHead)
    assert isinstance(obj.logits_processor, dec_mod.FixedRowsLogitsProcessor)
    assert obj.logits_processor.allow_context_logits_plan is False

    x_full = torch.randn(
        (135, 16), generator=torch.Generator().manual_seed(42), dtype=torch.bfloat16
    )
    y_before = obj.lm_head.apply_linear(x_full[:5], None)
    # Rebind scales after __init__ (as MetaInitMode / load_weights does) and verify dynamic lookup
    # produces the updated projection values.
    obj.lm_head.input_scale = torch.tensor(0.125, dtype=torch.float32)
    obj.lm_head.weight_scale = torch.tensor(0.5, dtype=torch.float32)
    y_full = obj.lm_head.apply_linear(x_full, None)
    expected_full = dec_mod.ShortcutDecoder._fixed_rows(
        _fake_fp8,
        x_full,
        obj.lm_head.weight,
        obj.lm_head.input_scale,
        obj.lm_head.weight_scale,
    )
    torch.testing.assert_close(y_full, expected_full, rtol=0.0, atol=0.0)
    assert not torch.equal(y_before, y_full[:5])
    # Single-row and boundary batches (127/128/129) must match the full batch bitwise.
    for m in (1, 127, 128, 129):
        assert torch.equal(obj.lm_head.apply_linear(x_full[:m], None), y_full[:m])
    # 0-row input passes cleanly without crashing.
    y0 = obj.lm_head.apply_linear(x_full[:0], None)
    assert y0.shape == (0, 32)


@pytest.mark.cpu_only
def test_pp2_bf16_weight_loader_rejects_unknown_extra_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PP2 BF16 load() accepts valid other-stage keys while rejecting unknown extra checkpoint keys."""
    from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.weights import (
        load,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.manifest import build_manifest
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setattr(dec_mod, "allreduce_group_args", lambda m, strategy=0: {})
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=1),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    cfg = NemotronShortcutTextConfig(
        dtype=torch.bfloat16,
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        index_topk=16,
        index_head_dim=32,
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_head_dim=16,
        gdp_key_head_dim=128,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=32,
        moe_latent_size=16,
        block_types=["shortcut_moe_attn", "mlp"],
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
    )
    mapping = Mapping(world_size=2, rank=0, tp_size=1, pp_size=2)
    mc = ModelConfig(pretrained_config=cfg, mapping=mapping)
    core = dec_mod.Sm90ShortcutDecoder(mc)

    # Build a full-model dummy checkpoint dict (stage 0 + stage 1 + lm_head).
    full_manifest = build_manifest(core, full_model=True)
    full_weights: dict[str, torch.Tensor] = {
        "lm_head.weight": torch.zeros((64, 32), dtype=torch.bfloat16)
    }
    for name, entries in full_manifest.items():
        target = core.w[name] if name in core.w else None
        for key, _window, rows, _transform in entries:
            if key not in full_weights:
                if target is not None and rows is None:
                    full_weights[key] = torch.zeros_like(target)
                elif target is not None:
                    full_weights[key] = torch.zeros(
                        (rows[0].stop - rows[0].start, *target.shape[1:]), dtype=target.dtype
                    )
                else:
                    full_weights[key] = torch.zeros((1,), dtype=torch.bfloat16)

    fake_model = SimpleNamespace(model=core, lm_head=None)
    # Valid full-model checkpoint succeeds on stage 0 (other-stage keys allowed).
    load(fake_model, full_weights)

    # An unmapped extra tensor must fail loudly even on PP2.
    bad_weights = {**full_weights, "model.language_model.unexpected_extra.weight": torch.zeros(1)}
    with pytest.raises(ValueError, match="extra"):
        load(fake_model, bad_weights)


@pytest.mark.cpu_only
def test_pp2_residual_handoff_rank1_load_and_eplb_mtp_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two-stage PP2 load (including pp_rank=1) + wide-residual handoff matches PP1, including 0 rows."""
    from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import expert_placement as ep_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import indexer as idx_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.weights import (
        load,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.manifest import build_manifest
    from tensorrt_llm._torch.speculative.utils import update_spec_config_from_model_config
    from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig, MTPDecodingConfig
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setattr(dec_mod, "allreduce_group_args", lambda m, strategy=0: {})
    monkeypatch.setattr(
        dec_mod,
        "attention_step_args",
        lambda md, n_rows, decode: {"predicted_tokens_per_seq": 1, "num_ctx_tokens": n_rows},
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=1),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def _cpu_mm(x: torch.Tensor, w: torch.Tensor, *, out_dtype: torch.dtype | None = None):
        return (x.float() @ w.float()).to(out_dtype or x.dtype)

    monkeypatch.setattr(dec_mod, "cublas_mm", _cpu_mm)

    sent_buffers: list[torch.Tensor] = []
    recv_count = 0

    def _fake_send(tensors: list[torch.Tensor]) -> None:
        sent_buffers.extend(t.detach().clone() for t in tensors)

    def _fake_recv(tensors: list[torch.Tensor]) -> None:
        nonlocal recv_count
        assert len(sent_buffers) == len(tensors)
        for dst, src in zip(tensors, sent_buffers, strict=True):
            assert src.dtype == dst.dtype == torch.float32
            dst.copy_(src)
        sent_buffers.clear()
        recv_count += 1

    monkeypatch.setattr(dec_mod, "pp_send_tensors", _fake_send)
    monkeypatch.setattr(dec_mod, "pp_recv_tensors", _fake_recv)

    cfg = NemotronShortcutTextConfig(
        architectures=[NemotronShortcutTextConfig.causal_lm_architecture],
        dtype=torch.bfloat16,
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        index_topk=None,
        index_head_dim=32,
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_head_dim=16,
        gdp_key_head_dim=128,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=32,
        moe_latent_size=16,
        block_types=["mlp", "mlp", "mlp", "mlp"],
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
        num_nextn_predict_layers=1,
        mtp_use_repeated_layer=True,
        moe_shortcut_disable_mtp=True,
    )

    core_pp1 = dec_mod.Sm90ShortcutDecoder(
        ModelConfig(pretrained_config=cfg, mapping=Mapping(world_size=1, rank=0, tp_size=1))
    )
    core_stage0 = dec_mod.Sm90ShortcutDecoder(
        ModelConfig(
            pretrained_config=cfg, mapping=Mapping(world_size=2, rank=0, tp_size=1, pp_size=2)
        )
    )
    core_stage1 = dec_mod.Sm90ShortcutDecoder(
        ModelConfig(
            pretrained_config=cfg, mapping=Mapping(world_size=2, rank=1, tp_size=1, pp_size=2)
        )
    )

    gen = torch.Generator().manual_seed(23484)
    full_weights: dict[str, torch.Tensor] = {
        "lm_head.weight": (torch.randn((32, 16), generator=gen) * 0.25).bfloat16()
    }
    for name, entries in build_manifest(core_pp1).items():
        target = core_pp1.w[name]
        for key, _window, rows, _transform in entries:
            if key not in full_weights:
                shape = (
                    target.shape
                    if rows is None
                    else (rows[0].stop - rows[0].start, *target.shape[1:])
                )
                full_weights[key] = (torch.randn(shape, generator=gen) * 0.25).to(target.dtype)

    lm_head_pp1 = SimpleNamespace(weight=torch.empty((32, 16), dtype=torch.bfloat16))
    lm_head_stage1 = SimpleNamespace(weight=torch.empty((32, 16), dtype=torch.bfloat16))
    load(SimpleNamespace(model=core_pp1, lm_head=lm_head_pp1), full_weights)
    load(SimpleNamespace(model=core_stage0, lm_head=None), full_weights)
    load(SimpleNamespace(model=core_stage1, lm_head=lm_head_stage1), full_weights)
    assert torch.equal(lm_head_stage1.weight, full_weights["lm_head.weight"])
    for core in (core_pp1, core_stage0, core_stage1):
        core.build_layer_views()

    md = SimpleNamespace(num_contexts=1, all_rank_num_tokens=[3])
    ids = torch.tensor([1, 7, 15], dtype=torch.int32)
    ref_out = core_pp1.prefill_target.forward(
        ids, None, core_pp1.prefill_target.prepare(md, rows=3), None
    )
    core_stage0.prefill_target.forward(
        ids, None, core_stage0.prefill_target.prepare(md, rows=3), None
    )
    assert len(sent_buffers) == 1 and sent_buffers[0].shape == (3, core_pp1.streams, 16)
    pp2_out = core_stage1.prefill_target.forward(
        ids, None, core_stage1.prefill_target.prepare(md, rows=3), None
    )
    assert recv_count == 1
    assert pp2_out.dtype == ref_out.dtype == torch.bfloat16
    assert torch.equal(pp2_out, ref_out)

    # 0-row step skips PP transfer cleanly on both stages and matches PP1.
    empty_ids = torch.empty((0,), dtype=torch.int32)
    md0 = SimpleNamespace(num_contexts=1, all_rank_num_tokens=[0])
    ref_empty = core_pp1.prefill_target.forward(
        empty_ids, None, core_pp1.prefill_target.prepare(md0, rows=0), None
    )
    s0_empty = core_stage0.prefill_target.forward(
        empty_ids, None, core_stage0.prefill_target.prepare(md0, rows=0), None
    )
    s1_empty = core_stage1.prefill_target.forward(
        empty_ids, None, core_stage1.prefill_target.prepare(md0, rows=0), None
    )
    assert sent_buffers == [] and recv_count == 1
    assert ref_empty.shape == s0_empty.shape == s1_empty.shape == (0, 16)

    # Non-last PP stage must not register "mtp_" placement slots even when MTP is enabled.
    spec = MTPDecodingConfig(max_draft_len=1)
    update_spec_config_from_model_config(spec, cfg, dec_mod.ShortcutForCausalLM)
    lb = MoeLoadBalancerConfig(num_slots=4, layer_updates_per_iter=0)
    kinds = ("shortcut_moe_attn", "shortcut_moe_gdp", "shortcut_moe_attn", "shortcut_moe_gdp")
    mc_r0 = ModelConfig(
        pretrained_config=cfg,
        spec_config=spec,
        moe_load_balancer=lb,
        mapping=Mapping(world_size=4, rank=0, tp_size=2, pp_size=2, moe_tp_size=1, moe_ep_size=2),
    )
    mc_r1 = ModelConfig(
        pretrained_config=cfg,
        spec_config=spec,
        moe_load_balancer=lb,
        mapping=Mapping(world_size=4, rank=2, tp_size=2, pp_size=2, moe_tp_size=1, moe_ep_size=2),
    )
    assert ep_mod._mtp_enabled(mc_r0) and ep_mod._mtp_enabled(mc_r1)
    slots_r0 = ep_mod.placement_slots(
        mc_r0, kinds, ("shortcut_moe_attn", "shortcut_moe_gdp"), 4, layer_ids=[0, 1]
    )
    slots_r1 = ep_mod.placement_slots(
        mc_r1, kinds, ("shortcut_moe_attn", "shortcut_moe_gdp"), 4, layer_ids=[2, 3]
    )
    slots_full = ep_mod.placement_slots(mc_r0, kinds, ("shortcut_moe_attn", "shortcut_moe_gdp"), 4)
    assert "mtp_" not in slots_r0 and list(slots_r0) == ["l0_", "l1_"]
    assert "mtp_" in slots_r1 and list(slots_r1) == ["l2_", "l3_", "mtp_"]
    assert "mtp_" in slots_full

    # NVFP4 QSA receives the load-time cached enable_pdl flag even if TRTLLM_ENABLE_PDL mutates later.
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    seen_pdl: list[bool] = []

    def _spy_nvfp4_gqa(*args, **kwargs):
        seen_pdl.append(kwargs["enable_pdl"])
        return torch.zeros_like(args[0])

    state = idx_mod.IndexState(
        topk=16,
        layers=[0],
        num_sms=1,
        index_dim=32,
        nvfp4_kv=True,
        nvfp4_kv_store=lambda *a, **kw: None,
        nvfp4_sparse_gqa=_spy_nvfp4_gqa,
    )
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    layout = SimpleNamespace(
        nvfp4_planes={
            0: (
                torch.zeros((2, 1, 4, 8), dtype=torch.uint8),
                torch.zeros((2, 1, 4, 8), dtype=torch.uint8),
                torch.zeros((2, 1, 4, 1), dtype=torch.uint8),
                torch.zeros((2, 1, 4, 1), dtype=torch.uint8),
            )
        },
        bf16_planes={},
        slot_scale=1,
    )
    plan = idx_mod.IndexPlan(
        layout,
        torch.zeros((1, 2, 1), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        0,
        16,
        [],
        enable_pdl=state.enable_pdl,
        nvfp4_kv_store=state.nvfp4_kv_store,
        nvfp4_sparse_gqa=state.nvfp4_sparse_gqa,
    )
    plan.attend_nvfp4(
        0,
        torch.zeros((1, 48), dtype=torch.bfloat16),
        torch.zeros((1, 32), dtype=torch.bfloat16),
        torch.ones((3,), dtype=torch.float32),
        torch.ones((3,), dtype=torch.float32),
    )
    assert seen_pdl == [False]


@pytest.mark.cpu_only
def test_gdp_mixer_seam_passes_its_arguments_through(monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod

    signature = inspect.signature(dec_mod.gdp_mixer)
    calls = []
    mixed = object()

    def record(*args: object, **kwargs: object) -> object:
        # Binding to the real signature also rejects a step passed by position. The defaults
        # fill the arguments that a call leaves out.
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        calls.append(bound.arguments)
        return mixed

    monkeypatch.setattr(dec_mod, "gdp_mixer", record)
    core, layer, x, md, step = object(), object(), object(), object(), object()
    given = dict(projection=object(), out_buf=object(), x_q=object())
    seam = dec_mod.ShortcutDecoder._gdp_mixer

    assert seam(core, layer, x, md, 5, step) is mixed
    assert seam(core, layer, x, md, 5, step, **given) is mixed
    args = dict(core=core, layer=layer, x=x, md=md, layer_idx=5, step=step)
    assert calls == [dict(args, projection=None, out_buf=None, x_q=None), dict(args, **given)]


@pytest.mark.cpu_only
def test_prefill_target_mixes_gdp_blocks_through_the_decoder_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prefill Target mixes each GDP block through `_gdp_mixer`, so a decoder override takes
    effect. An override that records the block and calls super() keeps the output the same."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm.mapping import Mapping

    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    monkeypatch.setattr(
        dec_mod,
        "attention_step_args",
        lambda md, n_rows, decode: {"predicted_tokens_per_seq": 1, "num_ctx_tokens": n_rows},
    )
    monkeypatch.setattr(dec_mod, "prepare_gdp_step", lambda md, n_rows: ("gdp", n_rows))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(multi_processor_count=1)
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def cpu_mm(
        x: torch.Tensor, w: torch.Tensor, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        return (x.float() @ w.float()).to(out_dtype or x.dtype)

    def family_mixer(
        core: dec_mod.ShortcutDecoder,
        p: dict[str, Any],
        x: torch.Tensor,
        md: object,
        layer_idx: int,
        **kwargs: object,
    ) -> torch.Tensor:
        # The GDP kernels need a GPU. This stand-in depends on the rows, the block and the step.
        assert kwargs["step"] == ("gdp", x.shape[0]) and p["layer_idx"] == layer_idx
        mixed = x.float().sum(-1, keepdim=True) * (layer_idx + 1)
        return mixed.expand(-1, core.gdp_v).to(x.dtype)

    monkeypatch.setattr(dec_mod, "cublas_mm", cpu_mm)
    monkeypatch.setattr(dec_mod, "gdp_mixer", family_mixer)
    hooked: list[int] = []

    class Recording(dec_mod.Sm90ShortcutDecoder):
        def _gdp_mixer(
            self,
            p: dict[str, Any],
            x: torch.Tensor,
            md: object,
            layer_idx: int,
            step: object,
            **kwargs: object,
        ) -> torch.Tensor:
            hooked.append(layer_idx)
            return super()._gdp_mixer(p, x, md, layer_idx, step, **kwargs)

    cfg = _text_config(block_types=["linear_attention", "mlp", "linear_attention"])
    mc = ModelConfig(pretrained_config=cfg, mapping=Mapping(world_size=1, rank=0, tp_size=1))
    md = SimpleNamespace(num_contexts=1, all_rank_num_tokens=[3])
    ids = torch.tensor([1, 7, 15], dtype=torch.int32)
    outputs = []
    for cls in (dec_mod.Sm90ShortcutDecoder, Recording):
        core = cls(mc)
        gen = torch.Generator().manual_seed(23484)
        with torch.no_grad():
            for param in core.w.values():
                param.copy_((torch.randn(param.shape, generator=gen) * 0.25).to(param.dtype))
        core.build_layer_views()
        target = core.prefill_target
        outputs.append(target.forward(ids, None, target.prepare(md, rows=3), None))
    # The Target reaches the override for both GDP blocks, in order.
    assert hooked == [0, 2]
    assert outputs[0].shape == (3, cfg.hidden_size) and torch.equal(outputs[1], outputs[0])


@pytest.mark.cpu_only
@pytest.mark.parametrize("deterministic", ["0", "1"], ids=["default", "force_deterministic"])
def test_sm90_decoder_bounds_the_bf16_expert_activation(
    monkeypatch: pytest.MonkeyPatch, deterministic: str
) -> None:
    """The SM90 decoder runs its BF16 experts with the activation bound, and with the SM90 GEMM
    under FORCE_DETERMINISTIC=1. The family decoder runs them unbounded with the default GEMM."""
    from torch.nn import functional as F

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import _ACT_ROWS
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.grouped_mm_sm90 import (
        grouped_mm_sm90,
    )
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setenv("FORCE_DETERMINISTIC", deterministic)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(multi_processor_count=1)
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    runs: list[tuple[int | None, Callable[..., torch.Tensor]]] = []

    def experts(
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        ep_rank: int,
        clamp: float,
        *,
        mm_fn: Callable[..., torch.Tensor] = F.grouped_mm,
        act_rows: int | None = None,
    ) -> torch.Tensor:
        # The defaults are those of grouped_experts. The numeric tests cover the arithmetic.
        runs.append((act_rows, mm_fn))
        return x.float()

    # The layer views bind the experts that the decoder module names at load.
    monkeypatch.setattr(dec_mod, "grouped_experts", experts)
    mc = ModelConfig(
        pretrained_config=_text_config(), mapping=Mapping(world_size=1, rank=0, tp_size=1)
    )
    sm90_gemm = grouped_mm_sm90 if deterministic == "1" else F.grouped_mm
    for cls, bound, gemm in (
        (dec_mod.ShortcutDecoder, None, F.grouped_mm),
        (dec_mod.Sm90ShortcutDecoder, _ACT_ROWS, sm90_gemm),
    ):
        views = cls(mc)._moe_views("l0_")
        runs.clear()
        x = torch.zeros(2, 4, dtype=torch.bfloat16)
        ids, weights = torch.zeros(2, 2, dtype=torch.int32), torch.ones(2, 2)
        views["expert_op"](x, ids, weights, views["experts_up"], views["experts_down"], 0, 16.0)
        assert runs == [(bound, gemm)], cls.__name__
