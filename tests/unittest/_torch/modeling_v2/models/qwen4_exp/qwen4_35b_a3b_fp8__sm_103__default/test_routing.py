# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B routing on CPU, on the checkpoint's config.json as the engine loads it.

`qwen4_exp` routes an FP8_BLOCK_SCALES checkpoint of Qwen4-35B-A3B's shape to
`qwen4_35b_a3b_fp8__sm_103__default`, and the unquantized one to
`qwen4_35b_a3b_bf16__sm_103__default`. Each case resolves the deployment as the loader does:
`TorchLlmArgs` from the options, the built-in implementation's model defaults applied and the MTP
config resolved against the checkpoint, then the `ModelConfig` read from the checkpoint's
directory. The engine choices both ModelCores run are claimed, on both checkpoints, at the layouts
they serve; what neither runs (`qwen4_35b_a3b/deployment.py`) falls back under `auto`, and
`require` says why. The FP8 ModelCore's own cases follow: its curated configs, its checkpoint's
weight quantization, and the load-time condition for its block-major decode MoE
(`modeling.moe_tpb_enabled`). The BF16 checkpoint's own cases are in the BF16 ModelCore's
`test_routing.py`.
"""

import json
from types import SimpleNamespace

import pytest
import torch
from utils.llm_data import llm_models_root

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__default.modeling import (  # noqa: E501
    ModelingV2Qwen435bA3bBf16Sm103Default,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_fp8__sm_103__default.modeling import (  # noqa: E501
    ModelingV2Qwen435bA3bFp8Sm103Default,
    moe_tpb_enabled,
)
from tensorrt_llm._torch.peft.lora.config import LoraConfig
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo

__extra_import_path__ = ["../qwen4_35b_a3b"]
from _qwen4_35b_a3b_checkpoint import (  # noqa: E402,F401 — path above; fixture by name
    BF16_CHECKPOINT,
    CONFIG,
    DEP8,
    FP8_CHECKPOINT,
    MEMBERS,
    claimed,
    curated,
    declined,
    loaded,
    mapping,
    on_sm103,
    resolve,
    write_checkpoint,
)

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("on_sm103")]

TARGET = ModelingV2Qwen435bA3bFp8Sm103Default
#: Each checkpoint's ModelCore.
TARGETS = {"fp8": TARGET, "bf16": ModelingV2Qwen435bA3bBf16Sm103Default}
EXAMPLE = "qwen4-35b-a3b-fp8"
MTP3 = dict(speculative_config=dict(decoding_type="MTP", max_draft_len=3))
#: Options the BF16 checkpoint has been served with: whole prompts without block reuse, an 8 GiB
#: host KV tier, decode graphs up to 64 requests.
SERVED = dict(
    kv_cache_config=dict(enable_block_reuse=False, host_cache_size=8589934592),
    enable_chunked_prefill=False,
    cuda_graph_config=dict(enable_padding=True, max_batch_size=64),
    trust_remote_code=True,
    max_seq_len=5120,
    max_batch_size=64,
)


def _mtp(draft: int, **fields) -> dict:
    return dict(speculative_config=dict(decoding_type="MTP", max_draft_len=draft, **fields))


@pytest.fixture
def ckpt(tmp_path):
    return write_checkpoint(tmp_path, fp8=True)


@pytest.fixture(params=sorted(TARGETS))
def both(request, tmp_path):
    """Either checkpoint's directory and the ModelCore it routes to."""
    return write_checkpoint(tmp_path, fp8=request.param == "fp8"), TARGETS[request.param]


# --- both ModelCores --------------------------------------------------------------


@pytest.mark.parametrize(
    "member, env, options",
    [
        ("tp1", {}, {}),
        ("dep4", {}, SERVED),
        ("tp1", {}, dict(SERVED, **_mtp(1))),
        ("tp1", {}, _mtp(2)),
        ("tep4", {}, _mtp(7)),
        ("tp1", {}, dict(MTP3, enable_chunked_prefill=True)),
        (
            "tp1",
            {},
            dict(
                MTP3,
                kv_cache_config=dict(
                    enable_block_reuse=True, mamba_state_config=dict(periodic_snapshot_interval=256)
                ),
            ),
        ),
        # Without a snapshot policy the loader turns block reuse off again.
        ("tp1", {}, dict(MTP3, kv_cache_config=dict(enable_block_reuse=True))),
        ("tp1", {}, dict(MTP3, kv_cache_config=dict(dtype="nvfp4"))),
        ("tep2", {}, dict(MTP3, kv_cache_config=dict(dtype="fp8"))),
        ("tp1", {}, dict(MTP3, kv_cache_config=dict(mamba_ssm_cache_dtype="float32"))),
        ("tp4", {}, dict(MTP3, kv_cache_config=dict(mamba_ssm_cache_dtype="bfloat16"))),
        ("tep2", {}, dict(MTP3, prefill_cuda_graph_backend="breakable")),
        ("dep2", {"TRTLLM_FORCE_COMM_METHOD": "allgather"}, MTP3),
        ("tp2", {"TRTLLM_FORCE_COMM_METHOD": "NVLINK_ONE_SIDED"}, MTP3),
        ("dep4", {}, dict(MTP3, moe_config=dict(backend="TRTLLM"))),
        (
            "tp1",
            {},
            dict(
                MTP3,
                sparse_attention_config=dict(algorithm="qsa", index_share_for_mtp_iteration=True),
            ),
        ),
        (
            "tp1",
            {},
            dict(
                MTP3,
                max_seq_len=5120,
                kv_cache_config=dict(max_attention_window=[5120]),
                sparse_attention_config=dict(algorithm="qsa", seq_len_threshold=2048),
            ),
        ),
        (
            "tp1",
            {},
            dict(MTP3, cache_transceiver_config=dict(backend="NIXL", transceiver_runtime="PYTHON")),
        ),
        ("tp1", {"TRTLLM_USE_GDN_REPLAY": "0"}, {}),
    ],
    ids=[
        "tp1-no-spec",
        "dep4-served",
        "tp1-served-mtp1",
        "tp1-mtp2",
        "tep4-mtp7",
        "tp1-chunked-prefill",
        "tp1-block-reuse",
        "tp1-block-reuse-without-snapshots",
        "tp1-nvfp4-kv",
        "tep2-fp8-kv",
        "tp1-fp32-state",
        "tp4-bf16-state",
        "tep2-breakable",
        "dep2-allgather",
        "tp2-comm-method-unused",
        "dep4-trtllm-moe",
        "tp1-index-share",
        "tp1-full-window-and-budget-threshold",
        "tp1-disaggregated-worker",
        "tp1-no-gdn-replay-without-mtp",
    ],
)
def test_the_engine_choices_both_model_cores_run_are_claimed(
    both, monkeypatch, member, env, options
):
    path, target = both
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    claimed(target, path, member=member, options=options)


@pytest.mark.parametrize("draft", [1, 3, 7])
def test_mtp_resolves_to_one_model_mtp_eagle_over_the_one_mtp_layer(both, draft):
    """A draft model naming the checkpoint itself reads its MTP heads from it, as unnamed."""
    path, target = both
    for spec in (_mtp(draft), _mtp(draft, speculative_model=str(path))):
        _, model_config = loaded(path, "require", options=spec)
        resolved = model_config.spec_config
        assert resolved.spec_dec_mode == SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL
        assert resolved.num_nextn_predict_layers == 1
        assert resolved.max_draft_len == resolved.max_total_draft_tokens == draft
        claimed(target, path, options=spec)


@pytest.mark.parametrize(
    "case, member, gpu, env, options, match",
    [
        ("sm_107", "tp1", (10, 7), {}, MTP3, "sm_107: the Qwen4-35B-A3B ModelCores run on sm_103"),
        ("sm_100", "tp1", (10, 0), {}, {}, "the qwen4_exp targets serve"),
        ("dep8", Mapping(**DEP8), None, {}, MTP3, "dep8: the Qwen4-35B-A3B ModelCores serve"),
        (
            "fp16-state",
            "tp1",
            None,
            {},
            dict(MTP3, kv_cache_config=dict(mamba_ssm_cache_dtype="float16")),
            "recurrent-state cache",
        ),
        (
            "tp2-fp32-state",
            "tp2",
            None,
            {},
            dict(MTP3, kv_cache_config=dict(mamba_ssm_cache_dtype="float32")),
            "recurrent-state cache",
        ),
        (
            "dep4-fp32-state",
            "dep4",
            None,
            {},
            dict(kv_cache_config=dict(mamba_ssm_cache_dtype="float32")),
            "recurrent-state cache",
        ),
        (
            "dep2-all-to-all",
            "dep2",
            None,
            {"TRTLLM_FORCE_COMM_METHOD": "NVLINK_ONE_SIDED"},
            MTP3,
            "TRTLLM_FORCE_COMM_METHOD=NVLINK_ONE_SIDED at dep2",
        ),
        (
            "ngram",
            "tp1",
            None,
            {},
            dict(
                speculative_config=dict(
                    decoding_type="NGram", max_draft_len=3, max_matching_ngram_size=2
                )
            ),
            "one-model MTP-Eagle",
        ),
        ("vanilla-mtp", "tp1", None, {}, _mtp(3, use_mtp_vanilla=True), "one-model MTP-Eagle"),
        (
            "dynamic-tree",
            "tp1",
            None,
            {},
            _mtp(3, use_dynamic_tree=True, dynamic_tree_max_topK=2),
            "linear chain",
        ),
        (
            "runtime-draft-length",
            "tp1",
            None,
            {},
            _mtp(3, draft_len_schedule={4: 3, 8: 1}),
            "draft length changes at runtime",
        ),
        (
            "no-gdn-replay",
            "tp1",
            None,
            {"TRTLLM_USE_GDN_REPLAY": "0"},
            MTP3,
            "TRTLLM_USE_GDN_REPLAY=0",
        ),
        ("piecewise", "tep4", None, {}, dict(prefill_cuda_graph_backend="piecewise"), "piecewise"),
        (
            "dep4-breakable",
            "dep4",
            None,
            {},
            dict(prefill_cuda_graph_backend="breakable"),
            "breakable",
        ),
        (
            "sliding-window",
            "tp1",
            None,
            {},
            dict(max_seq_len=8192, kv_cache_config=dict(max_attention_window=[1024])),
            "max_attention_window",
        ),
        ("cutedsl-moe", "tp1", None, {}, dict(moe_config=dict(backend="CUTEDSL")), "moe_config"),
        ("flashinfer-attention", "tp1", None, {}, dict(attn_backend="FLASHINFER"), "attn_backend"),
        (
            "kv-manager-v1",
            "tp2",
            None,
            {},
            dict(kv_cache_config=dict(use_kv_cache_manager_v2=False)),
            "manager_v2",
        ),
        (
            "qsa-threshold-4096",
            "tp1",
            None,
            {},
            dict(sparse_attention_config=dict(algorithm="qsa", seq_len_threshold=4096)),
            "QSA",
        ),
        (
            "qsa-heuristic-topk",
            "tp1",
            None,
            {},
            dict(sparse_attention_config=dict(algorithm="qsa", enable_heuristic_topk=True)),
            "QSA",
        ),
        (
            "encoder-attention-backend",
            "tp1",
            None,
            {},
            dict(multimodal_config=dict(encoder_attention_backend={"vision": "TRTLLM"})),
            "encoder_attention_backend",
        ),
        ("beam-search", "tp1", None, {}, dict(max_beam_width=2), "beam search"),
    ],
    ids=lambda v: v if isinstance(v, str) and " " not in v and ":" not in v else None,
)
def test_a_deployment_neither_model_core_runs_falls_back(
    both, monkeypatch, case, member, gpu, env, options, match
):
    path, _ = both
    if gpu is not None:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: gpu)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    declined(path, match, member=member, options=options)


def test_lora_adapters_are_declined(both):
    """Both ModelCores assert on LoRA parameters at the first step; routing declines first."""
    path, target = both
    llm_args, model_config = loaded(path, "require")
    target.check_deployment(model_config, llm_args, "tp1", (10, 3))
    llm_args.lora_config = LoraConfig()
    with pytest.raises(NoTarget, match="LoRA"):
        target.check_deployment(model_config, llm_args, "tp1", (10, 3))


@pytest.mark.parametrize("name", [FP8_CHECKPOINT, BF16_CHECKPOINT])
def test_the_checkpoints_on_disk_are_claimed(name):
    """Each checkpoint's own config.json, where `LLM_MODELS_ROOT` holds it, is `CONFIG` (the
    FP8 export adds its `quantization_config`) and routes to its ModelCore."""
    root = llm_models_root()
    path = root / name if root is not None else None
    if path is None or not (path / "config.json").is_file():
        pytest.skip(f"{name}/config.json is not under LLM_MODELS_ROOT")
    on_disk = json.loads((path / "config.json").read_text())
    for key in ("transformers_version", "quantization_config"):
        on_disk.pop(key, None)
    assert on_disk == {k: v for k, v in CONFIG.items() if k != "transformers_version"}
    target = TARGETS["fp8" if name == FP8_CHECKPOINT else "bf16"]
    for options in ({}, dict(SERVED, **_mtp(1)), MTP3):
        claimed(target, path, options=options)


# --- the FP8 ModelCore ------------------------------------------------------------


@pytest.mark.parametrize(
    "name, member",
    [
        *((EXAMPLE, m) for m in sorted(MEMBERS)),
        ("qwen4-35b-a3b-fp8-high-throughput", "tp1"),
        ("qwen4-35b-a3b-fp8-tp4-low-latency", "tp4"),
        ("qwen4-35b-a3b-fp8-disagg-ctx", "tp1"),
        ("qwen4-35b-a3b-fp8-disagg-gen", "tp1"),
    ],
)
def test_each_curated_config_is_claimed_where_it_runs(ckpt, name, member):
    """The example config at every layout, the others where they run; also with `modeling_v2`
    unset (the ModelCore is not opt-in)."""
    claimed(TARGET, ckpt, member=member, options=curated(name))
    assert resolve(ckpt, None, member=member, options=curated(name)) is TARGET


@pytest.mark.parametrize(
    "text, vision, match",
    [
        (dict(hc_lowrank=128), {}, "the text tower declares"),
        (dict(num_experts_per_tok=10), {}, "the text tower declares"),
        (dict(rms_norm_eps=1e-5), {}, "the text tower declares"),
        ({}, dict(patch_size=14), "the vision tower declares"),
    ],
    ids=["hc-lowrank-128", "top-10", "eps-1e-5", "patch-14"],
)
def test_another_checkpoint_of_this_shape_falls_back(tmp_path, text, vision, match):
    declined(write_checkpoint(tmp_path, fp8=True, text=text, vision=vision), match)


def test_a_qwen3_8_shaped_fp8_checkpoint_does_not_reach_this_model_core(tmp_path):
    text = dict(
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
    path = write_checkpoint(tmp_path, fp8=True, text=text, vision=dict(out_hidden_size=2560))
    assert resolve(path, "auto") is not TARGET


def test_the_model_core_declines_other_weight_quantization(ckpt):
    llm_args, model_config = loaded(ckpt, "require")
    assert model_config.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
    TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))
    model_config.quant_config.quant_algo = QuantAlgo.NVFP4
    with pytest.raises(NoTarget, match="the block-FP8 checkpoint"):
        TARGET.check_deployment(model_config, llm_args, "tp1", (10, 3))


def _spec(draft: int | None):
    return None if draft is None else SimpleNamespace(max_draft_len=draft)


@pytest.mark.parametrize(
    "member, max_batch_size, draft, built",
    [
        ("tp4", 4, 3, True),
        ("tep4", 4, 3, True),
        ("tp4", 16, None, True),
        ("tp4", 8, 1, True),
        ("tp4", 5, 3, False),
        ("tp4", 17, None, False),
        ("tp4", 16, 3, False),
        ("tp4", None, None, False),
        ("dep4", 4, 3, False),
        ("tp2", 4, 3, False),
        ("tep2", 1, None, False),
        ("tp1", 1, None, False),
    ],
)
def test_the_block_major_decode_moe_is_built_for_small_tp4_steps(
    member, max_batch_size, draft, built
):
    """tp4 and tep4 without attention DP, at most 16 rows a decode step (`max_batch_size` x
    `max_draft_len + 1`)."""
    assert moe_tpb_enabled(mapping(member), max_batch_size, _spec(draft)) is built


@pytest.mark.parametrize(
    "name, built", [("qwen4-35b-a3b-fp8-tp4-low-latency", True), (EXAMPLE, False)]
)
def test_the_curated_tp4_configs_build_the_copy_as_their_steps_allow(ckpt, name, built):
    """The low-latency config's four requests of four rows build it; the example config's 16
    requests of four rows do not."""
    _, model_config = loaded(ckpt, "require", member="tp4", options=curated(name))
    assert (
        moe_tpb_enabled(model_config.mapping, model_config.max_batch_size, model_config.spec_config)
        is built
    )
