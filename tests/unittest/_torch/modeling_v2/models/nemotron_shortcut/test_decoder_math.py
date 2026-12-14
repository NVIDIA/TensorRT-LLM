# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING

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

    # Step 0 agrees, step 1 flips between genuinely near-tied tokens (gap 0.2 < 1.0).
    eager_logits = torch.tensor(
        [[5.0, 0.0, 0.0], [1.2, 1.0, -5.0], [0.0, 0.0, 5.0]], dtype=torch.bfloat16
    )
    replay_logits = torch.tensor(
        [[5.0, 0.0, 0.0], [1.0, 1.2, -5.0], [5.0, 0.0, 0.0]], dtype=torch.bfloat16
    )
    metrics = compare([0, 0, 2], eager_logits, [0, 1, 0], replay_logits)
    assert metrics["matching_tokens"] == 1

    # A full preference reversal ([2, 0] vs [0, 2]) must fail even though its
    # log-probability gap (2.0) is below the broader cross-run _LOGPROB_TOLERANCE (2.30).
    reversal_eager = torch.tensor([[5.0, 0.0], [2.0, 0.0]], dtype=torch.bfloat16)
    reversal_replay = torch.tensor([[5.0, 0.0], [0.0, 2.0]], dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        compare([0, 0], reversal_eager, [0, 1], reversal_replay)

    # Step 0 comes from eager prefill in both runs, so a near-tie flip there must fail.
    step0_eager = torch.tensor([[1.1, 1.0], [5.0, 0.0]], dtype=torch.bfloat16)
    step0_replay = torch.tensor([[1.0, 1.1], [5.0, 0.0]], dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        compare([0, 0], step0_eager, [1, 0], step0_replay)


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
        # More than 128 rows exercises both multi-chunk concatenation and tail padding.
        hidden = torch.randn(135, 4096, device="cuda", generator=gen).bfloat16()
        processor = FixedRowsLogitsProcessor()
        batched = processor(hidden, head, None, True)
        torch.testing.assert_close(batched, head(hidden).float(), rtol=2e-2, atol=2e-2)
        for row in (0, 1, 15, 127, 128, 134):
            single = processor(hidden[row : row + 1], head, None, True)
            assert torch.equal(batched[row : row + 1], single)
            single_1d = processor(hidden[: row + 1], head, None, False)
            assert torch.equal(batched[row], single_1d)


@pytest.mark.cpu_only
def test_decoder_allreduce_strategy_selection(monkeypatch):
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

    def run(strategy, *, attn_dp=False, det=False):
        mc = ModelConfig(
            pretrained_config=_text_config(),
            mapping=Mapping(
                world_size=4, tp_size=4, moe_tp_size=2, moe_ep_size=2, enable_attention_dp=attn_dp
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


@pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.served_names()} NVFP4 paged attention",
)
def test_native_nvfp4_kv_continuation_across_pages():
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.indexer import IndexPlan
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_kv_store_nvfp4 import (
        qsa_paged_kv_store_nvfp4,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_sparse_gqa_nvfp4 import (
        qsa_paged_sparse_gqa_nvfp4,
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
        for start, count in ((0, page_size), (page_size, 2)):
            positions = torch.arange(start, start + count, dtype=torch.int32)
            req = torch.zeros_like(positions)
            plan = IndexPlan(layout, offsets, req, positions, count if not start else 0, 64, [])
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
