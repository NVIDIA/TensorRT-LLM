# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import rms_norm
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import routing_weights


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


@pytest.mark.cpu_only
def test_decoder_allreduce_strategy_selection(monkeypatch):
    from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm.functional import AllReduceStrategy
    from tensorrt_llm.mapping import Mapping

    warnings = []
    monkeypatch.setattr(
        dec_mod.logger,
        "warning_once",
        lambda *message, key: warnings.append((" ".join(message), key)),
    )

    def run(
        strategy,
        *,
        attn_dp=False,
        det=False,
        world_size=4,
        tp_size=None,
        pp_size=1,
        rank=0,
        gpus_per_node=8,
    ):
        tp = world_size if tp_size is None else tp_size
        cfg = NemotronShortcutTextConfig(
            dtype=torch.bfloat16,
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=tp,
            num_key_value_heads=1,
            head_dim=64,
            index_topk=16,
            index_head_dim=64,
            gdp_num_heads=tp,
            gdp_num_groups=tp,
            gdp_head_dim=32,
            gdp_key_head_dim=128,
            n_routed_experts=tp,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            moe_shared_expert_intermediate_size=64,
            moe_latent_size=32,
            block_types=["shortcut_moe_attn"] * pp_size,
            residual_in_fp32=True,
            moe_router_bias_space="logit",
            gdp_g_clamp_value=20.0,
        )
        mc = ModelConfig(
            pretrained_config=cfg,
            mapping=Mapping(
                world_size=world_size,
                rank=rank,
                tp_size=tp,
                pp_size=pp_size,
                moe_tp_size=2,
                moe_ep_size=tp // 2,
                enable_attention_dp=attn_dp,
                gpus_per_node=gpus_per_node,
            ),
            allreduce_strategy=strategy,
        )
        seen = []

        def fake_args(mapping, strategy=0):
            seen.append(strategy)
            return {"strategy": strategy, "group": list(mapping.tp_group), "process_group": None}

        monkeypatch.setattr(dec_mod, "allreduce_group_args", fake_args)
        monkeypatch.setattr(dec_mod, "force_all_reduce_deterministic", lambda: det)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _: SimpleNamespace(multi_processor_count=1),
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        dec_mod.ShortcutDecoder(mc)
        return seen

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

    # Intra-node TP8 inside multi-node PP2 x TP8 (2x8-GPU nodes): keep intra-node TP strategy.
    for pp_stage_rank in (0, 8):
        assert run(
            AllReduceStrategy.AUTO,
            world_size=16,
            tp_size=8,
            pp_size=2,
            rank=pp_stage_rank,
            gpus_per_node=8,
        ) == [int(AllReduceStrategy.AUTO)]
        assert run(
            AllReduceStrategy.ONESHOT,
            world_size=16,
            tp_size=8,
            pp_size=2,
            rank=pp_stage_rank,
            gpus_per_node=8,
        ) == [int(AllReduceStrategy.ONESHOT)]
        assert not warnings
        with pytest.raises(ValueError, match="allreduce_strategy=UB"):
            run(
                AllReduceStrategy.UB,
                world_size=16,
                tp_size=8,
                pp_size=2,
                rank=pp_stage_rank,
                gpus_per_node=8,
            )


@pytest.mark.cpu_only
def test_build_manifest_reassembles_every_rank_shard(monkeypatch, tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.manifest import (
        build_manifest,
        load_unquantized,
    )
    from tensorrt_llm.mapping import Mapping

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
        block_types=["shortcut_moe_attn", "shortcut_moe_gdp"],
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
    )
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


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (10, 3)),
    reason="requires SM90, SM100 or SM103 NVFP4 paged attention",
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
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (10, 3)),
    reason="requires SM90, SM100 or SM103 BF16 paged sparse attention",
)
def test_bf16_triton_kv_continuation_across_pages():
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
def test_read_streams_dispatch_hopper_vs_blackwell(monkeypatch: pytest.MonkeyPatch):
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.modeling import (
        ShortcutBf16Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_103__default.modeling import (
        ShortcutBf16ForCausalLM,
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
        ShortcutMxfp8Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.modeling import (
        Nvfp4Decoder,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.modeling import (
        Nvfp4Sm90Decoder,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_kv_store_nvfp4 import (
        qsa_paged_kv_store_nvfp4,
        qsa_paged_kv_store_nvfp4_sm90,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_sparse_gqa_nvfp4 import (
        qsa_paged_sparse_gqa_nvfp4,
        qsa_paged_sparse_gqa_nvfp4_sm90,
    )

    hopper_decoders = (ShortcutBf16Sm90ForCausalLM.decoder_cls, Mxfp8Sm90Decoder, Nvfp4Sm90Decoder)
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
    for causal_cls in (ShortcutBf16Sm90ForCausalLM, ShortcutMxfp8Sm90ForCausalLM):
        assert causal_cls.get_model_defaults(None) == {
            "kv_cache_config": {"free_gpu_memory_fraction": 0.6}
        }

    class _Stub:
        @staticmethod
        def _norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            return x

    stub = _Stub()
    streams = torch.randn(4, 4, 16, dtype=torch.float32)
    factors = torch.randn(4, dtype=torch.float32)
    weight = torch.ones(16, dtype=torch.bfloat16)

    expected_sm90 = (
        ((streams[:, 0] * factors[0] + streams[:, 1] * factors[1]) + streams[:, 2] * factors[2])
        + streams[:, 3] * factors[3]
    ).to(weight.dtype)
    expected_sm100 = torch.matmul(factors, streams).to(weight.dtype)

    matmul_calls = 0
    orig_matmul = torch.matmul

    def _spy_matmul(a, b, *args, **kwargs):
        nonlocal matmul_calls
        matmul_calls += 1
        return orig_matmul(a, b, *args, **kwargs)

    monkeypatch.setattr(torch, "matmul", _spy_matmul)
    sm90_out = Sm90ShortcutDecoder._read_streams(stub, streams, factors, weight)
    assert matmul_calls == 0
    assert torch.equal(sm90_out, expected_sm90)
    sm100_out = ShortcutDecoder._read_streams(stub, streams, factors, weight)
    assert matmul_calls == 1
    assert torch.equal(sm100_out, expected_sm100)
    torch.testing.assert_close(sm90_out, sm100_out, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_read_streams_batch_invariant_matches_across_batch_sizes():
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


@pytest.mark.cpu_only
def test_pp_zero_local_attention_binds_cache_once(monkeypatch: pytest.MonkeyPatch):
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


@pytest.mark.cpu_only
def test_pp_eplb_registers_only_local_moe_layers(monkeypatch: pytest.MonkeyPatch):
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

        def _fake_register(slots, topk, _reg=registered):
            _reg.append((slots.global_assignments, topk))
            return SimpleNamespace(slots=slots)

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
