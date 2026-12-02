# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Each MiniMax-M3 ModelCore's ``check_deployment`` (``deployment.check`` under its directory name), CPU only.

Every core accepts the deployment it is written for, and declines, with the reason, each runtime fact it does not
run: the GPU, the sparse-attention runtime, the context cores' attention, the DEP core's MoE backend and head, and
the drafter checkpoint. ``route`` reaching the right core is ``test_modeling_v2_routing.py``'s.
"""

import json
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import deployment
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig

pytestmark = pytest.mark.cpu_only

_TP = {n: dict(world_size=n, tp_size=n, moe_tp_size=n, moe_ep_size=1) for n in (2, 4, 8)}
_EP2 = dict(world_size=2, tp_size=2, moe_tp_size=1, moe_ep_size=2)
# The parallel layout routing gives each core.
_LAYOUT = {
    "minimax_m3_nvfp4__sm_103__tp4": _TP[4],
    "minimax_m3_nvfp4__sm_103__tp8": _TP[8],
    "minimax_m3_nvfp4__sm_107__tp2": _TP[2],
    "minimax_m3_nvfp4__sm_107__tp4": _TP[4],
    "minimax_m3_nvfp4__sm_107__tp8": _TP[8],
    "minimax_m3_1_flash_nvfp4__sm_107__tp2": _TP[2],
    "minimax_m3_1_flash_nvfp4__sm_107__tp4": _TP[4],
    "minimax_m3_1_flash_nvfp4__sm_107__tp8": _TP[8],
    "minimax_m3_1_flash_nvfp4__sm_107__tp2ctx": _EP2,
    "minimax_m3_1_flash_nvfp4__sm_107__dep2ctx": dict(_EP2, enable_attention_dp=True),
    "minimax_m3_1_flash_nvfp4__sm_107__dep": dict(
        world_size=8, tp_size=8, moe_tp_size=1, moe_ep_size=8, enable_attention_dp=True
    ),
}
_SM103_CORES = ("minimax_m3_nvfp4__sm_103__tp4", "minimax_m3_nvfp4__sm_103__tp8")
# The one-layer Llama-style Eagle3 drafter the MiniMax-M3 cores run, as its config.json declares it.
_EAGLE3_DRAFTER = dict(
    architectures=["LlamaForCausalLMEagle3"],
    model_type="llama",
    num_hidden_layers=1,
    hidden_size=6144,
    intermediate_size=16384,
    num_attention_heads=48,
    num_key_value_heads=8,
    vocab_size=200064,
    draft_vocab_size=200064,
    fc_norm=True,
    tie_word_embeddings=False,
)
# The standalone MiniMax DSpark drafter the MiniMax-M3.1-Flash cores run.
_DSPARK_DRAFTER = dict(
    architectures=["DSparkMiniMaxDraftModel"],
    hidden_size=6144,
    vocab_size=200064,
    num_key_value_heads=4,
    head_dim=128,
    dspark_target_layer_ids=[3, 17, 31, 45, 59],
)


def _eagle3_spec(path, **overrides):
    mode = SimpleNamespace(use_one_engine=lambda: True, is_eagle3_one_model=lambda: True)
    fields = dict(
        spec_dec_mode=mode,
        eagle3_model_arch="llama3",
        use_dynamic_tree=False,
        num_capture_layers=3,
        speculative_model=str(path),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _deployment(tmp_path, core, change):
    """The deployment ``core`` is written for, with ``change`` applied: (model_config, llm_args, capability)."""
    sparse = dict(
        algorithm="minimax_m3",
        implementation="msa",
        indexer_kv_dtype="fp8",
        fuse_qkv_index_projection=True,
    )
    sparse.update(change.get("sparse", {}))
    spec = None
    if "drafter" in change:
        drafter = dict(_DSPARK_DRAFTER if "m3_1" in core else _EAGLE3_DRAFTER, **change["drafter"])
        (tmp_path / "config.json").write_text(json.dumps(drafter))
        spec = (
            SimpleNamespace(speculative_model=str(tmp_path))
            if "m3_1" in core
            else _eagle3_spec(tmp_path, **change.get("spec", {}))
        )
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            text_config=dict(dict(qk_norm_type="per_head"), **change.get("text", {}))
        ),
        mapping=Mapping(**dict(_LAYOUT[core], **change.get("mapping", {}))),
        spec_config=spec,
        sparse_attention_config=None if sparse["algorithm"] is None else SimpleNamespace(**sparse),
        quant_config=QuantConfig(),
        moe_backend=change.get("moe_backend", "MEGAMOE_CUTEDSL"),
        attn_backend=change.get("attn_backend", "TRTLLM"),
    )
    llm_args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=dict(dtype=change.get("kv", "nvfp4")),
        **change.get("llm", {}),
    )
    capability = change.get("cc", (10, 3) if core in _SM103_CORES else (10, 7))
    return model_config, llm_args, capability


_WINDOW = dict(drafter=dict(sliding_window=4096), llm=dict(max_seq_len=65536))
_CASES = [
    *((f"{core}-accepts", core, {}, None) for core in sorted(deployment.CORE_CHECKS)),
    *(
        (
            f"{core}-other_gpu",
            core,
            dict(cc=(10, 7) if core in _SM103_CORES else (10, 3)),
            "this target is built for sm_10",
        )
        for core in sorted(deployment.CORE_CHECKS)
    ),
    # The decode cores' runtime (the former construction-time _validate_runtime).
    (
        "m3_triton",
        "minimax_m3_nvfp4__sm_103__tp4",
        dict(sparse=dict(implementation="triton")),
        "algorithm='minimax_m3' with implementation='msa'",
    ),
    (
        "m3_bf16_indexer",
        "minimax_m3_nvfp4__sm_107__tp8",
        dict(sparse=dict(indexer_kv_dtype="bf16")),
        r"indexer_kv_dtype='fp8'$",
    ),
    (
        "m31_tp2_nvfp4_indexer",
        "minimax_m3_1_flash_nvfp4__sm_107__tp2",
        dict(sparse=dict(indexer_kv_dtype="nvfp4")),
        None,
    ),
    (
        "m31_tp4_nvfp4_indexer",
        "minimax_m3_1_flash_nvfp4__sm_107__tp4",
        dict(sparse=dict(indexer_kv_dtype="nvfp4")),
        r"indexer_kv_dtype='fp8'$",
    ),
    (
        "m31_tp8_bf16_kv",
        "minimax_m3_1_flash_nvfp4__sm_107__tp8",
        dict(kv="auto"),
        "requires an FP8 or NVFP4 KV cache",
    ),
    # The context cores' runtime and attention (the former _validate_sparse_attention_runtime_config, qk_norm_type
    # and dep2ctx attention-DP construction raises).
    (
        "tp2ctx_no_sparse",
        "minimax_m3_1_flash_nvfp4__sm_107__tp2ctx",
        dict(sparse=dict(algorithm=None)),
        "requires sparse_attention_config.algorithm='minimax_m3' to create",
    ),
    (
        "tp2ctx_triton_nvfp4_kv",
        "minimax_m3_1_flash_nvfp4__sm_107__tp2ctx",
        dict(sparse=dict(implementation="triton", fuse_qkv_index_projection=False)),
        "NVFP4 KV cache requires sparse_attention_config.implementation='msa'",
    ),
    (
        "dep2ctx_fused_bf16_indexer",
        "minimax_m3_1_flash_nvfp4__sm_107__dep2ctx",
        dict(sparse=dict(indexer_kv_dtype="bf16")),
        "fuse_qkv_index_projection=True requires indexer_kv_dtype='fp8' or 'nvfp4'",
    ),
    (
        "tp2ctx_per_layer_qk_norm",
        "minimax_m3_1_flash_nvfp4__sm_107__tp2ctx",
        dict(text=dict(qk_norm_type="per_layer")),
        "only supports qk_norm_type='per_head', got 'per_layer'",
    ),
    (
        "dep2ctx_no_attention_dp",
        "minimax_m3_1_flash_nvfp4__sm_107__dep2ctx",
        dict(mapping=dict(enable_attention_dp=False)),
        "runs attention DP",
    ),
    # The DEP core's MoE and head (the former construction-time deployment_mismatch).
    (
        "dep_cutlass",
        "minimax_m3_1_flash_nvfp4__sm_107__dep",
        dict(moe_backend="CUTLASS"),
        "moe_backend CUTLASS, not MEGAMOE_CUTEDSL",
    ),
    (
        "dep_lm_head_tp",
        "minimax_m3_1_flash_nvfp4__sm_107__dep",
        dict(mapping=dict(enable_lm_head_tp_in_adp=True)),
        "enable_lm_head_tp_in_adp is set",
    ),
    # The MiniMax-M3 cores' Eagle3 drafter (the former construction-time drafter checks).
    ("m3_eagle3", "minimax_m3_nvfp4__sm_103__tp8", dict(drafter={}), None),
    (
        "m3_eagle3_mistral",
        "minimax_m3_nvfp4__sm_107__tp2",
        dict(drafter={}, spec=dict(eagle3_model_arch="mistral_large3")),
        r"linear one-model Eagle3 \(llama3 drafter\) only",
    ),
    (
        "m3_eagle3_two_layers",
        "minimax_m3_nvfp4__sm_103__tp4",
        dict(drafter=dict(num_hidden_layers=2)),
        "one-layer Llama-style Eagle3 drafter",
    ),
    (
        "m3_eagle3_vanilla_attention",
        "minimax_m3_nvfp4__sm_107__tp4",
        dict(drafter={}, attn_backend="VANILLA"),
        "must fuse RoPE and QKV",
    ),
    # The MiniMax-M3.1 cores' DSpark drafter (the drafter checks routing used to make).
    ("m31_dspark", "minimax_m3_1_flash_nvfp4__sm_107__tp2", dict(drafter={}), None),
    (
        "m31_dspark_architecture",
        "minimax_m3_1_flash_nvfp4__sm_107__tp4",
        dict(drafter=dict(architectures=["DFlashDraftModel"])),
        r"drafter architecture \['DFlashDraftModel'\]",
    ),
    (
        "m31_dspark_geometry",
        "minimax_m3_1_flash_nvfp4__sm_107__dep",
        dict(drafter=dict(hidden_size=4096)),
        "drafter hidden_size 4096, not 6144",
    ),
    (
        "m31_window_chunked",
        "minimax_m3_1_flash_nvfp4__sm_107__tp8",
        dict(_WINDOW, llm=dict(max_seq_len=65536, enable_chunked_prefill=True)),
        "history-first resize",
    ),
    (
        "m31_window_generation_worker",
        "minimax_m3_1_flash_nvfp4__sm_107__tp2",
        dict(_WINDOW, role="generation"),
        "disaggregated generation worker",
    ),
    (
        "m31_window_context_worker",
        "minimax_m3_1_flash_nvfp4__sm_107__dep2ctx",
        dict(_WINDOW, role="generation"),
        None,
    ),
]


@pytest.mark.parametrize(
    "core, change, reason", [c[1:] for c in _CASES], ids=[c[0] for c in _CASES]
)
def test_check_deployment(monkeypatch, tmp_path, core, change, reason):
    """``core`` accepts its deployment changed by ``change`` when ``reason`` is None, and otherwise declines it
    with ``NoTarget`` naming the core and ``reason``."""
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    if "role" in change:
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", change["role"])
    model_config, llm_args, capability = _deployment(tmp_path, core, change)
    if reason is None:
        deployment.check(core, model_config, llm_args, capability)
        return
    with pytest.raises(NoTarget, match=f"^{core}: .*{reason}"):
        deployment.check(core, model_config, llm_args, capability)
