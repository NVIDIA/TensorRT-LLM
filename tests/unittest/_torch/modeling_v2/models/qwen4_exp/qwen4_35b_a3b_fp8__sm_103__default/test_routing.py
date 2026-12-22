# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B FP8 routing on CPU, covering core deployments, refusal guards, and `moe_tpb_enabled`."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.common import vision as _fp8_vision
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_fp8__sm_103__default import (
    weights as _fp8_weights,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_fp8__sm_103__default.modeling import (  # noqa: E501
    _INFORWARD_MIN_MAIN,
    ModelingV2Qwen435bA3bFp8Sm103Default,
    moe_tpb_enabled,
)
from tensorrt_llm._torch.peft.lora.config import LoraConfig
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.quantization.mode import QuantAlgo

__extra_import_path__ = ["../common"]
from _qwen4_35b_a3b_checkpoint import (  # noqa: E402,F401 — path above; fixture by name
    MEMBERS,
    MTP3_OPTIONS,
    SHARED_CLAIMED_CASES,
    SHARED_DECLINED_CASES,
    claimed,
    declined,
    loaded,
    mapping,
    mtp_options,
    on_sm103,
    resolve,
    write_checkpoint,
)

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("on_sm103")]

TARGET = ModelingV2Qwen435bA3bFp8Sm103Default


@pytest.fixture
def ckpt(tmp_path):
    return write_checkpoint(tmp_path, fp8=True)


@pytest.mark.parametrize(
    "case_id, member, env, options",
    [
        *SHARED_CLAIMED_CASES,
        *((f"layout-{m}", m, {}, MTP3_OPTIONS) for m in sorted(MEMBERS)),
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_claimed_deployments_and_profiles(ckpt, monkeypatch, case_id, member, env, options):
    assert TARGET.inforward_snapshot_min_main == _INFORWARD_MIN_MAIN == 65
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    claimed(TARGET, ckpt, member=member, options=options)
    if case_id.startswith("layout-"):
        assert resolve(ckpt, None, member=member, options=options) is TARGET


@pytest.mark.parametrize("draft", [1, 3, 7])
def test_mtp_and_draft_options(ckpt, draft):
    """MTP resolves to one-model MTP-Eagle; rejection sampling is honored, unimplemented fields decline."""
    for spec in (mtp_options(draft), mtp_options(draft, speculative_model=str(ckpt))):
        _, model_config = loaded(ckpt, "require", options=spec)
        resolved = model_config.spec_config
        assert resolved.spec_dec_mode == SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL
        assert resolved.num_nextn_predict_layers == 1
        assert resolved.max_draft_len == resolved.max_total_draft_tokens == draft
        claimed(TARGET, ckpt, options=spec)
    if draft == 3:
        claimed(
            TARGET,
            ckpt,
            options=mtp_options(3, use_rejection_sampling=True, advanced_sampling_mode="full"),
        )
        for bad in (
            dict(use_relaxed_acceptance_for_thinking=True),
            dict(draft_moe_dtype="nvfp4"),
            dict(moe_backend="CUTLASS"),
        ):
            declined(ckpt, "speculative_config sets", options=mtp_options(3, **bad))


@pytest.mark.parametrize(
    "case, member, gpu, env, options, match",
    SHARED_DECLINED_CASES,
    ids=[c[0] for c in SHARED_DECLINED_CASES],
)
def test_unsupported_deployments_fall_back(
    ckpt, monkeypatch, case, member, gpu, env, options, match
):
    if gpu is not None:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: gpu)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    declined(ckpt, match, member=member, options=options)


def test_checkpoint_shape_lora_and_quantization_boundaries(tmp_path, ckpt):
    """Non-Qwen4 shapes go to Qwen3.8; mismatched fields, LoRA, and unsupported quantizations decline."""
    q38 = write_checkpoint(
        tmp_path / "q38",
        fp8=True,
        text=dict(
            num_hidden_layers=48,
            layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 12,
            hidden_size=2560,
            num_experts=512,
            num_experts_per_tok=10,
            num_attention_heads=24,
            linear_num_value_heads=48,
            moe_intermediate_size=640,
            shared_expert_intermediate_size=640,
        ),
        vision=dict(out_hidden_size=2560),
    )
    assert resolve(q38, "auto") is not TARGET
    declined(
        write_checkpoint(tmp_path / "txt", fp8=True, text=dict(hc_lowrank=128)),
        "the text tower declares",
    )
    declined(
        write_checkpoint(tmp_path / "vis", fp8=True, vision=dict(patch_size=14)),
        "the vision tower declares",
    )

    llm_args, model_config = loaded(ckpt, "require")
    assert model_config.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
    TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))
    llm_args.lora_config = LoraConfig()
    with pytest.raises(NoTarget, match="LoRA"):
        TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))
    llm_args.lora_config = None
    model_config.quant_config.kv_cache_quant_algo = QuantAlgo.FP8
    with pytest.raises(NoTarget, match="KV cache"):
        TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))
    model_config.quant_config.kv_cache_quant_algo = None
    model_config.quant_config.quant_algo = QuantAlgo.NVFP4
    with pytest.raises(NoTarget, match="the block-FP8 checkpoint"):
        TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))

    pcfg = model_config.pretrained_config
    d_vis = _fp8_weights.rank_dims(
        pcfg,
        pcfg.vision_config,
        mapping("tp1"),
        mtp_enabled=True,
        dtype=torch.bfloat16,
        moe_tpb=False,
    )
    d_txt = _fp8_weights.rank_dims(
        pcfg,
        pcfg.vision_config,
        mapping("tp1"),
        mtp_enabled=True,
        dtype=torch.bfloat16,
        moe_tpb=False,
        vision_enabled=False,
    )
    assert any("vis_" in k for k in _fp8_weights.MODEL_WEIGHTS.manifest(d_vis))
    assert not any("vis_" in k for k in _fp8_weights.MODEL_WEIGHTS.manifest(d_txt))
    assert _fp8_weights.MODEL_WEIGHTS.expected_unconsumed(
        d_txt, {"model.visual.pos_embed.weight", "lm_head.weight"}
    ) == {"model.visual.pos_embed.weight"}
    _fp8_vision.validate_request(
        None, SimpleNamespace(py_multimodal_data=None), disable_mm_encoder=True
    )
    with pytest.raises(ValueError, match="disable_mm_encoder"):
        _fp8_vision.validate_request(
            None,
            SimpleNamespace(py_multimodal_data={"image": {"pixel_values": 1}}),
            disable_mm_encoder=True,
        )


def test_block_major_decode_moe_condition():
    """Built at tp4/tep4 without attention DP when max decode step rows <= 16."""
    for member, mbs, draft, expected in (
        ("tp4", 4, 3, True),
        ("tep4", 4, 3, True),
        ("tp4", 5, 3, False),
        ("tp4", 16, 3, False),
        ("dep4", 4, 3, False),
        ("tp2", 4, 3, False),
    ):
        spec = None if draft is None else SimpleNamespace(max_draft_len=draft)
        assert moe_tpb_enabled(mapping(member), mbs, spec) is expected


def test_set_guided_decoder_forwards_to_spec_worker():
    """Guided decoding installs on the spec worker when MTP is enabled and returns False otherwise."""
    shell = TARGET.__new__(TARGET)
    shell.spec_worker = None
    sentinel = object()
    assert shell.set_guided_decoder(sentinel) is False

    seen = []
    shell.spec_worker = SimpleNamespace(set_guided_decoder=lambda gd: (seen.append(gd), True)[1])
    assert shell.set_guided_decoder(sentinel) is True
    assert seen == [sentinel]


def test_nvfp4_rowtile_scratch_cap_and_balanced_groups(monkeypatch):
    """3 GiB NVFP4 row-tile scratch cap (bounded by free CUDA HBM) vs 1 GiB FP8 cap, and balanced
    >3 GiB request groups."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_fp8__sm_103__default import (  # noqa: E501
        modeling as M,
    )

    nv = SimpleNamespace(
        k=torch.empty((1, 2, 32, 128), dtype=torch.uint8),
        v=torch.empty((1, 2, 32, 128), dtype=torch.uint8),
        k_scale=torch.empty((1, 2, 32, 16), dtype=torch.uint8),
    )
    fp8 = SimpleNamespace(
        k=torch.empty((1, 2, 32, 256), dtype=torch.float8_e4m3fn),
        v=torch.empty((1, 2, 32, 256), dtype=torch.float8_e4m3fn),
        k_scale=None,
    )
    page_bytes = M._widened_page_bytes(nv)
    assert page_bytes == 65536
    # 30,000 pages (~960K KV tokens = 1.875 GiB) fits the 3 GiB NVFP4 cap, not the 1 GiB FP8 cap.
    assert M._rowtile_takes(nv, 2048, 30000) is True
    assert M._rowtile_takes(fp8, 2048, 30000) is False
    # 60,000 pages (~1.92M KV tokens = 3.75 GiB) splits into two balanced 30,000-page groups.
    md = SimpleNamespace(
        num_contexts=4,
        tokens_per_block=32,
        seq_lens=torch.tensor([2048, 2048, 2048, 2048]),
        kv_lens_runtime=torch.tensor([480000, 480000, 480000, 480000]),
    )
    groups = M._rowtile_scratch_groups(md, page_bytes, M._NVFP4_ROWTILE_MAX_SCRATCH)
    assert groups == ((0, 4096, 30000), (4096, 8192, 30000))
    assert M._rowtile_takes(nv, 512, 30000, grouped=True) is True

    gib = 1 << 30
    cuda = torch.device("cuda:0")
    fixed = M._NVFP4_ROWTILE_MAX_SCRATCH
    mem = {}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (mem["free"], 0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: mem["reserved"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: mem["allocated"])
    assert M._nvfp4_rowtile_scratch_cap(None) == fixed
    assert M._nvfp4_rowtile_scratch_cap(torch.device("cpu")) == fixed
    mem.update(free=100 * gib, reserved=0, allocated=0)
    assert M._nvfp4_rowtile_scratch_cap(cuda) == fixed
    mem.update(free=2 * gib, reserved=0, allocated=0)
    assert M._nvfp4_rowtile_scratch_cap(cuda) == gib
    mem.update(free=2 * gib, reserved=2 * gib, allocated=1 * gib)
    assert M._nvfp4_rowtile_scratch_cap(cuda) == (3 * gib) // 2
