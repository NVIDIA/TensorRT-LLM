# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B BF16 routing on CPU: what is the unquantized checkpoint's and this ModelCore's
own, on the checkpoint's config.json as the engine loads it.

`qwen4_exp` routes a Qwen4ExpForConditionalGeneration whose weights carry no quantization, of
Qwen4-35B-A3B's shape, to `qwen4_35b_a3b_bf16__sm_103__default`. The checks both Qwen4-35B-A3B
ModelCores share (`qwen4_35b_a3b/deployment.py`: GPU, layout, engine and draft choices) run on
both checkpoints in the FP8 ModelCore's `test_routing.py`; here the example config, the
checkpoint variants and quantizations, and the engine choices only this ModelCore declines.
"""

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__default.modeling import (  # noqa: E501
    ModelingV2Qwen435bA3bBf16Sm103Default,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_fp8__sm_103__default.modeling import (  # noqa: E501
    ModelingV2Qwen435bA3bFp8Sm103Default,
)
from tensorrt_llm.quantization.mode import QuantAlgo

__extra_import_path__ = ["../qwen4_35b_a3b"]
from _qwen4_35b_a3b_checkpoint import (  # noqa: E402,F401 — path above; fixture by name
    CONFIG,
    FP8_QUANTIZATION,
    MEMBERS,
    claimed,
    curated,
    declined,
    loaded,
    on_sm103,
    resolve,
    write_checkpoint,
)

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("on_sm103")]

TARGET = ModelingV2Qwen435bA3bBf16Sm103Default
EXAMPLE = "qwen4-35b-a3b-bf16"
MTP3 = dict(speculative_config=dict(decoding_type="MTP", max_draft_len=3))


@pytest.fixture
def ckpt(tmp_path):
    return write_checkpoint(tmp_path, fp8=False)


@pytest.mark.parametrize("member", sorted(MEMBERS))
@pytest.mark.parametrize(
    "options",
    [curated(EXAMPLE), dict(curated(EXAMPLE), max_seq_len=32768)],
    ids=["example", "example-32k"],
)
def test_the_example_config_is_claimed_at_every_layout(ckpt, options, member):
    """Also with `modeling_v2` unset: the ModelCore is not opt-in."""
    claimed(TARGET, ckpt, member=member, options=options)
    assert resolve(ckpt, None, member=member, options=options) is TARGET


@pytest.mark.parametrize(
    "spec_fields",
    [
        dict(use_relaxed_acceptance_for_thinking=True),
        dict(draft_moe_dtype="nvfp4"),
        dict(use_rejection_sampling=True),
    ],
    ids=["relaxed-acceptance", "nvfp4-draft-experts", "rejection-sampling"],
)
def test_draft_options_this_model_core_runs_at_their_defaults_fall_back(ckpt, spec_fields):
    spec = dict(decoding_type="MTP", max_draft_len=1, **spec_fields)
    declined(ckpt, "speculative_config sets", options=dict(speculative_config=spec))


_ROPE = CONFIG["text_config"]["rope_parameters"]


@pytest.mark.parametrize(
    "text, vision, match",
    [
        (dict(moe_intermediate_size=768), {}, "the text tower declares"),
        (dict(num_experts_per_tok=10), {}, "the text tower declares"),
        (dict(head_dim=128), {}, "the text tower declares"),
        (dict(hc_count=2), {}, "the text tower declares"),
        (dict(ple_layer_ids=[3]), {}, "the text tower declares"),
        (dict(split_ngram_parts=64), {}, "the text tower declares"),
        (dict(indexer_budget=1024), {}, "the text tower declares"),
        (dict(norm_topk_prob=False), {}, "the text tower declares"),
        (dict(tie_word_embeddings=True), {}, "the text tower declares"),
        (dict(rms_norm_eps=1e-5), {}, "the text tower declares"),
        (
            dict(rope_parameters=dict(_ROPE, mrope_section=[16, 24, 24])),
            {},
            "the text tower declares",
        ),
        (dict(rope_parameters=dict(_ROPE, rope_theta=1e6)), {}, "the text tower declares"),
        (
            dict(
                mtp_num_hidden_layers=2, mtp=dict(CONFIG["text_config"]["mtp"], num_hidden_layers=2)
            ),
            {},
            "the text tower declares",
        ),
        ({}, dict(patch_size=14), "the vision tower declares"),
        ({}, dict(temporal_patch_size=1), "the vision tower declares"),
        ({}, dict(intermediate_size=4096), "the vision tower declares"),
    ],
    ids=[
        "expert-inter-768",
        "top-10",
        "head-dim-128",
        "2-hc-streams",
        "ple-at-layer-3",
        "64-ngram-splits",
        "qsa-budget-1024",
        "softmax-topk",
        "tied-head",
        "eps-1e-5",
        "mrope-16-24-24",
        "rope-theta-1e6",
        "2-mtp-layers",
        "patch-14",
        "one-frame-patches",
        "mlp-4096",
    ],
)
def test_another_tower_of_this_shape_falls_back(tmp_path, text, vision, match):
    declined(write_checkpoint(tmp_path, fp8=False, text=text, vision=vision), match)


#: Qwen3.8-Flash-Next's text shape: what an unquantized export of it declares.
_QWEN3_8_TEXT = dict(
    num_hidden_layers=48,
    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 12,
    hidden_size=2560,
    num_experts=512,
    num_experts_per_tok=10,
    num_attention_heads=24,
    linear_num_value_heads=48,
    moe_intermediate_size=640,
    shared_expert_intermediate_size=640,
)


@pytest.mark.parametrize(
    "text, vision",
    [
        (_QWEN3_8_TEXT, dict(out_hidden_size=2560)),
        (
            dict(
                num_hidden_layers=44,
                layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 11,
            ),
            {},
        ),
        (dict(hidden_size=2560), {}),
        ({}, dict(depth=24)),
        ({}, dict(deepstack_visual_indexes=[5, 11, 17])),
    ],
    ids=["qwen3_8-flash-next", "44-layers", "hidden-2560", "vision-depth-24", "deepstack"],
)
def test_unquantized_weights_of_another_shape_fall_back(tmp_path, text, vision):
    """No qwen4_exp ModelCore runs unquantized weights of another shape."""
    path = write_checkpoint(tmp_path, fp8=False, text=text, vision=vision)
    declined(path, "unquantized weights of a checkpoint not of Qwen4-35B-A3B's shape")


_MODELOPT_NVFP4 = {
    "producer": {"name": "modelopt", "version": "0.0"},
    "quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": None, "group_size": 16},
}
_MODELOPT_FP8_KV_ONLY = {
    "producer": {"name": "modelopt", "version": "0.0"},
    "quantization": {"quant_algo": None, "kv_cache_quant_algo": "FP8"},
}


@pytest.mark.parametrize(
    "checkpoint, routed",
    [
        (dict(config=dict(quantization_config=FP8_QUANTIZATION)), "fp8"),
        (dict(files={"hf_quant_config.json": _MODELOPT_NVFP4}), None),
        (dict(files={"hf_quant_config.json": _MODELOPT_FP8_KV_ONLY}), "KV cache"),
    ],
    ids=["fp8-blocks", "modelopt-nvfp4", "modelopt-fp8-kv"],
)
def test_quantized_exports_of_this_shape_go_elsewhere(tmp_path, checkpoint, routed):
    """FP8 block-scaled weights go to the FP8 ModelCore; NVFP4 weights to the Qwen3.8 NVFP4
    ModelCore, which declines this shape; a checkpoint declaring a quantized KV cache reaches
    this ModelCore, which loads no KV scales for it and declines (`kv_cache_config.dtype` sets
    one instead)."""
    path = write_checkpoint(tmp_path, fp8=False, **checkpoint)
    if routed == "fp8":
        claimed(ModelingV2Qwen435bA3bFp8Sm103Default, path, options=MTP3)
    elif routed is None:
        assert resolve(path, "auto") is None
    else:
        declined(path, routed)


def test_check_deployment_declines_quantized_weights(ckpt):
    """The route sends only unquantized checkpoints here; the ModelCore declines the rest on its
    own as well."""
    llm_args, model_config = loaded(ckpt, "require")
    assert model_config.quant_config.quant_algo is None
    TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))
    model_config.quant_config.quant_algo = QuantAlgo.NVFP4
    with pytest.raises(NoTarget, match="quantized checkpoint"):
        TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))
