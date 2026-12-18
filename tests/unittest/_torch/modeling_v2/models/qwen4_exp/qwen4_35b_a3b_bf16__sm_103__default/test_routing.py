# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B BF16 routing on CPU, covering core deployments and checkpoint/quantization guards."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__default import (
    vision as _bf16_vision,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__default import (
    weights as _bf16_weights,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__default.modeling import (  # noqa: E501
    _INFORWARD_MIN_MAIN,
    ModelingV2Qwen435bA3bBf16Sm103Default,
)
from tensorrt_llm._torch.peft.lora.config import LoraConfig
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.quantization.mode import QuantAlgo

__extra_import_path__ = ["../common"]
from _qwen4_35b_a3b_checkpoint import (  # noqa: E402,F401 — path above; fixture by name
    CONFIG,
    FP8_QUANTIZATION,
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

TARGET = ModelingV2Qwen435bA3bBf16Sm103Default
_ROPE = CONFIG["text_config"]["rope_parameters"]


@pytest.fixture
def ckpt(tmp_path):
    return write_checkpoint(tmp_path, fp8=False)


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
    """MTP resolves to one-model MTP-Eagle; non-default draft sampling/dtype overrides decline."""
    for spec in (mtp_options(draft), mtp_options(draft, speculative_model=str(ckpt))):
        _, model_config = loaded(ckpt, "require", options=spec)
        resolved = model_config.spec_config
        assert resolved.spec_dec_mode == SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL
        assert resolved.num_nextn_predict_layers == 1
        assert resolved.max_draft_len == resolved.max_total_draft_tokens == draft
        claimed(TARGET, ckpt, options=spec)
    if draft == 1:
        for bad in (
            dict(use_relaxed_acceptance_for_thinking=True),
            dict(draft_moe_dtype="nvfp4"),
            dict(use_rejection_sampling=True),
        ):
            declined(ckpt, "speculative_config sets", options=mtp_options(1, **bad))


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
    """Other shapes, mismatched tower fields, LoRA, and quantized weights/KV scales decline or route elsewhere."""
    declined(
        write_checkpoint(tmp_path / "shape-txt", fp8=False, text=dict(hidden_size=2560)),
        "unquantized weights of a checkpoint not of Qwen4-35B-A3B's shape",
    )
    declined(
        write_checkpoint(
            tmp_path / "shape-vis", fp8=False, vision=dict(deepstack_visual_indexes=[5, 11, 17])
        ),
        "unquantized weights of a checkpoint not of Qwen4-35B-A3B's shape",
    )
    declined(
        write_checkpoint(tmp_path / "field-txt", fp8=False, text=dict(moe_intermediate_size=768)),
        "the text tower declares",
    )
    declined(
        write_checkpoint(
            tmp_path / "field-rope",
            fp8=False,
            text=dict(rope_parameters=dict(_ROPE, rope_theta=1e6)),
        ),
        "the text tower declares",
    )
    declined(
        write_checkpoint(tmp_path / "field-vis", fp8=False, vision=dict(patch_size=14)),
        "the vision tower declares",
    )

    fp8_ckpt = write_checkpoint(
        tmp_path / "fp8", fp8=False, config=dict(quantization_config=FP8_QUANTIZATION)
    )
    picked = resolve(fp8_ckpt, "require", options=MTP3_OPTIONS)
    assert picked is not None and picked is not TARGET

    kv_quant = {
        "producer": {"name": "modelopt", "version": "0.0"},
        "quantization": {"quant_algo": None, "kv_cache_quant_algo": "FP8"},
    }
    declined(
        write_checkpoint(tmp_path / "kvq", fp8=False, files={"hf_quant_config.json": kv_quant}),
        "KV cache",
    )

    llm_args, model_config = loaded(ckpt, "require")
    assert model_config.quant_config.quant_algo is None
    TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))
    llm_args.lora_config = LoraConfig()
    with pytest.raises(NoTarget, match="LoRA"):
        TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))
    llm_args.lora_config = None
    model_config.quant_config.quant_algo = QuantAlgo.NVFP4
    with pytest.raises(NoTarget, match="quantized checkpoint"):
        TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))

    for rows, cols, name in ((1024, 2048, "gate_up_proj"), (2048, 512, "down_proj")):
        hf = torch.arange(2 * rows * cols, dtype=torch.bfloat16).reshape(2, rows, cols)
        trtllm = hf.transpose(-1, -2).contiguous()
        assert torch.equal(_bf16_weights._orient_expert_stack(hf, rows, cols, name), hf)
        assert torch.equal(_bf16_weights._orient_expert_stack(trtllm, rows, cols, name), hf)
        with pytest.raises(ValueError, match=name):
            _bf16_weights._orient_expert_stack(torch.zeros(2, rows, rows), rows, cols, name)

    pcfg = model_config.pretrained_config
    d_vis = _bf16_weights.rank_dims(
        pcfg, pcfg.vision_config, mapping("tp1"), mtp_enabled=False, dtype=torch.bfloat16
    )
    d_txt = _bf16_weights.rank_dims(
        pcfg,
        pcfg.vision_config,
        mapping("tp1"),
        mtp_enabled=False,
        dtype=torch.bfloat16,
        vision_enabled=False,
    )
    assert any("vis_" in k for k in _bf16_weights.MODEL_WEIGHTS.manifest(d_vis))
    assert not any("vis_" in k for k in _bf16_weights.MODEL_WEIGHTS.manifest(d_txt))
    assert _bf16_weights.MODEL_WEIGHTS.expected_unconsumed(
        d_txt, {"model.visual.pos_embed.weight", "mtp.fc_hidden.weight", "lm_head.weight"}
    ) == {"model.visual.pos_embed.weight", "mtp.fc_hidden.weight"}
    _bf16_vision.validate_request(
        None, SimpleNamespace(py_multimodal_data=None), disable_mm_encoder=True
    )
    with pytest.raises(ValueError, match="disable_mm_encoder"):
        _bf16_vision.validate_request(
            None,
            SimpleNamespace(py_multimodal_data={"video": {"pixel_values_videos": 1}}),
            disable_mm_encoder=True,
        )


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
