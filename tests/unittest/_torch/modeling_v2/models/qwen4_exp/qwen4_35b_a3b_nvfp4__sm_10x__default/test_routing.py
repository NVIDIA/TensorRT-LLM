# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B NVFP4 routing on CPU: sm_103 and sm_107 layouts, key profiles, and boundaries."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as _modeling,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_nvfp4__sm_10x__default.modeling import (  # noqa: E501
    ModelingV2Qwen435bA3bNvfp4Sm10xDefault,
)
from tensorrt_llm._torch.peft.lora.config import LoraConfig
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo

__extra_import_path__ = ["../common"]
from _qwen4_35b_a3b_checkpoint import (  # noqa: E402,F401 — path above; fixture by name
    DEP8,
    MEMBERS,
    MTP3_OPTIONS,
    claimed,
    declined,
    loaded,
    mtp_options,
    on_sm103,
    resolve,
    write_checkpoint,
)

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("on_sm103")]

TARGET = ModelingV2Qwen435bA3bNvfp4Sm10xDefault


@pytest.fixture
def ckpt(tmp_path):
    return write_checkpoint(tmp_path, fp8=False, nvfp4=True)


@pytest.mark.parametrize("gpu", [(10, 3), (10, 7)], ids=["sm_103", "sm_107"])
def test_claimed_layouts_and_default_routing(ckpt, monkeypatch, gpu):
    """Every single-node layout routes on sm_103 and sm_107 under default, auto, and require."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: gpu)
    for member in sorted(MEMBERS):
        claimed(TARGET, ckpt, member=member, options=MTP3_OPTIONS)
        assert resolve(ckpt, None, member=member, options=MTP3_OPTIONS) is TARGET


def test_claimed_feature_profiles(ckpt):
    """Core serving profiles (no-spec, MTP3, FP8/NVFP4 KV, reuse, disagg) route to the target,
    and disaggregated KV goes through the fabric writer by default."""
    profiles = (
        dict(),
        dict(kv_cache_config=dict(dtype="fp8", enable_block_reuse=True)),
        dict(kv_cache_config=dict(dtype="nvfp4"), enable_chunked_prefill=True),
        dict(
            speculative_config=dict(
                decoding_type="MTP",
                max_draft_len=3,
                use_rejection_sampling=True,
                advanced_sampling_mode="full",
                draft_moe_dtype="nvfp4",
                draft_lm_head_dtype="mxfp8",
            )
        ),
        dict(cache_transceiver_config=dict(backend="NIXL")),
    )
    for options in profiles:
        claimed(TARGET, ckpt, member="tp1", options=options)
    # Disaggregated serving writes KV to fabric peers with batched copies by default.
    assert _modeling._runtime_hooks().kv_fabric_write is True

    _, model_config = loaded(ckpt, "require", options=mtp_options(3))
    assert model_config.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
    assert model_config.spec_config.spec_dec_mode == SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL
    assert model_config.spec_config.max_draft_len == 3


def test_unsupported_deployments_decline(tmp_path, ckpt, monkeypatch):
    """Unsupported GPUs, layouts, speculative overrides, LoRA, and non-matching shapes decline."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 0))
    declined(ckpt, "compute capability")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))

    declined(ckpt, "dep8: the Qwen4-35B-A3B ModelCores serve", member=Mapping(**DEP8))
    for bad in (
        dict(use_relaxed_acceptance_for_thinking=True),
        dict(moe_backend="CUTLASS"),
    ):
        declined(ckpt, "speculative_config sets", options=mtp_options(3, **bad))
    declined(
        ckpt,
        "draft_moe_dtype",
        member="tp4",
        options=mtp_options(3, draft_moe_dtype="nvfp4"),
    )
    declined(
        ckpt,
        "draft_lm_head_dtype",
        member="tp4",
        options=mtp_options(3, draft_lm_head_dtype="mxfp8"),
    )
    declined(
        ckpt,
        "draft_lm_head_dtype",
        member="tp1",
        options=dict(**mtp_options(3, draft_lm_head_dtype="mxfp8"), max_batch_size=8),
    )
    monkeypatch.setenv("TLLM_SPEC_FUSED_DRAFT_HEAD", "0")
    claimed(
        TARGET,
        ckpt,
        member="tp1",
        options=dict(**mtp_options(3, draft_lm_head_dtype="mxfp8"), max_batch_size=8),
    )
    monkeypatch.delenv("TLLM_SPEC_FUSED_DRAFT_HEAD", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 7))
    declined(
        ckpt,
        "draft_lm_head_dtype",
        member="tp1",
        options=mtp_options(3, draft_lm_head_dtype="mxfp8"),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))

    q38 = write_checkpoint(
        tmp_path / "q38",
        fp8=False,
        nvfp4=True,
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

    llm_args, model_config = loaded(ckpt, "require")
    model_config.quant_config_dict.pop(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    )
    with pytest.raises(NoTarget, match="expected FP8"):
        TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))

    for kv_dtype in ("auto", "fp8"):
        llm_args, model_config = loaded(ckpt, "require", kv_cache_config=dict(dtype=kv_dtype))
        model_config.quant_config.kv_cache_quant_algo = QuantAlgo.FP8
        with pytest.raises(NoTarget, match="KV cache"):
            TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))

    declined(ckpt, "load_format", options=dict(load_format="dummy"))
    claimed(TARGET, ckpt, member="tp1", options=dict(moe_config=dict(max_num_tokens=8192)))
    claimed(
        TARGET,
        ckpt,
        member="tp1",
        options=dict(max_num_tokens=16384, moe_config=dict(max_num_tokens=8192)),
    )
    declined(ckpt, "max_num_tokens", options=dict(moe_config=dict(max_num_tokens=128)))
    declined(
        ckpt,
        "max_num_tokens",
        options=dict(
            **mtp_options(3),
            max_num_tokens=16384,
            moe_config=dict(max_num_tokens=8192),
        ),
    )
    claimed(
        TARGET,
        ckpt,
        member="tp1",
        options=dict(orchestrator_type="ray", ray_worker_extension_cls=""),
    )
    declined(
        ckpt,
        "ray_worker_extension_cls",
        options=dict(
            orchestrator_type="ray",
            ray_worker_extension_cls="tensorrt_llm.llmapi.rlhf_utils.WorkerExtension",
        ),
    )

    llm_args, model_config = loaded(ckpt, "require")
    llm_args.lora_config = LoraConfig()
    with pytest.raises(NoTarget, match="LoRA"):
        TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))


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


def test_deterministic_and_disable_finalize_fusion_decline(ckpt, monkeypatch):
    """Routing declines deployments that disable MoE finalize fusion or force determinism."""
    declined(
        ckpt,
        "moe_disable_finalize_fusion / FORCE_DETERMINISTIC",
        options=dict(moe_config=dict(disable_finalize_fusion=True)),
    )
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    declined(ckpt, "moe_disable_finalize_fusion / FORCE_DETERMINISTIC")
