# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model loader configuration and model-specific LLM arguments."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2 import NoTarget
from tensorrt_llm._torch.models.modeling_qwen3_5 import Qwen3_5MoeForCausalLM, Qwen3_5MoeVLModel
from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextForCausalLM
from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor import model_loader
from tensorrt_llm._torch.pyexecutor.model_loader import _reject_unsupported_model_llm_args
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

__extra_import_path__ = ["../modeling_v2/models/kimi_k31"]

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "model_cls, supported",
    [
        (DecoderModelForCausalLM, False),
        (Qwen3NextForCausalLM, True),
        (Qwen3_5MoeForCausalLM, True),
        (Qwen3_5MoeVLModel, True),
    ],
)
@pytest.mark.parametrize("name", ["replicate_embedding", "mnnvl_allreduce_fp8_payload"])
def test_model_specific_llm_args(model_cls, supported, name):
    llm_args = SimpleNamespace(replicate_embedding=False, mnnvl_allreduce_fp8_payload=False)
    _reject_unsupported_model_llm_args(llm_args, model_cls)
    setattr(llm_args, name, True)
    with nullcontext() if supported else pytest.raises(ValueError, match=name):
        _reject_unsupported_model_llm_args(llm_args, model_cls)


class _ModelingV2Target(DecoderModelForCausalLM):
    """A modeling_v2 target that implements no model-specific LLM arg."""

    @classmethod
    def get_model_defaults(cls, llm_args):
        return {}


@pytest.mark.parametrize("name", [None, "replicate_embedding", "mnnvl_allreduce_fp8_payload"])
def test_modeling_v2_only_architecture_checks_its_target(monkeypatch, tmp_path, name):
    """An architecture without an engine model class takes its modeling_v2 target, which the loader
    checks as it checks an engine class: a set arg the target does not implement is rejected."""
    monkeypatch.setattr(
        model_loader.AutoModelForCausalLM, "_resolve_class", staticmethod(lambda config: None)
    )
    monkeypatch.setattr(model_loader, "get_registered_model_class", lambda arch: None)
    monkeypatch.setattr(
        model_loader, "modeling_v2_resolve", lambda config, llm_args: _ModelingV2Target
    )
    checkpoint_loader = MagicMock()
    config = checkpoint_loader.load_config.return_value
    config.pretrained_config.architectures = ["ModelingV2OnlyForCausalLM"]
    config.pretrained_config.hybrid_override_pattern = None
    args = TorchLlmArgs(model=str(tmp_path), **({name: True} if name else {}))
    if name is None:
        model_loader.ModelLoader.load_config_with_defaults(str(tmp_path), args, checkpoint_loader)
        return
    with pytest.raises(ValueError, match=f"{name} is not supported by _ModelingV2Target"):
        model_loader.ModelLoader.load_config_with_defaults(str(tmp_path), args, checkpoint_loader)


@pytest.mark.parametrize("layout", ["default", "local", "replace", "change_topology"])
def test_model_loader_prepares_target_layout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, layout: str
) -> None:
    """The model constructor and the executor both see the layout chosen by the target."""
    from transformers import LlamaConfig

    from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import HfCheckpointLoader
    from tensorrt_llm.mapping import CpType, Mapping

    class Target(torch.nn.Module):
        def __init__(self, config: ModelConfig) -> None:
            super().__init__()
            self.model_config = config
            self.local_tp = config.mapping.helix_adp_local_tp

    class ShardedTarget(Target):
        @classmethod
        def prepare_model_config(cls, config: ModelConfig, llm_args: TorchLlmArgs) -> None:
            if layout == "replace":
                config.mapping = Mapping.from_dict(config.mapping.to_dict())
            elif layout == "change_topology":
                config.mapping.rank = 1
            else:
                config.mapping.helix_adp_local_tp = True

    target = Target if layout == "default" else ShardedTarget
    monkeypatch.setattr(model_loader, "modeling_v2_resolve_on_all_ranks", lambda *_: target)
    monkeypatch.setattr(model_loader.memory_init, "allocate_model_on_cuda", lambda *a, **kw: None)
    LlamaConfig(architectures=["LlamaForCausalLM"], num_hidden_layers=1).save_pretrained(tmp_path)
    args = TorchLlmArgs(model=str(tmp_path), modeling_v2="require", load_format="dummy")
    mapping = Mapping(
        world_size=4,
        tp_size=2,
        cp_size=2,
        enable_attention_dp=True,
        cp_config={"cp_type": CpType.HELIX},
    )
    loader = model_loader.ModelLoader(args, mapping, None, None, 128, 128)
    checkpoint = HfCheckpointLoader(weight_mapper=MagicMock())
    if layout in ("replace", "change_topology"):
        with pytest.raises(ValueError, match="prepare_model_config must preserve"):
            loader.load(str(tmp_path), checkpoint)
        return

    model, _ = loader.load(str(tmp_path), checkpoint)
    assert model.local_tp is (layout == "local")
    assert mapping.helix_adp_local_tp is model.local_tp


def test_modeling_v2_only_architecture_reports_route_refusal_in_auto(monkeypatch, tmp_path):
    from _k31_builders import HfConfigOnly, checkpoint_dir, on_gpu

    on_gpu(monkeypatch, (10, 0))
    checkpoint = checkpoint_dir(tmp_path)
    args = TorchLlmArgs(model=checkpoint)
    with pytest.raises(NoTarget) as refusal:
        model_loader.ModelLoader.load_config_with_defaults(checkpoint, args, HfConfigOnly())
    assert str(refusal.value) == (
        "'KimiK31ForConditionalGeneration' has no built-in fallback, and no modeling_v2 target "
        "matches this deployment: sm_100 is not validated yet"
    )


def test_v2_only_basic_feature_check_runs_after_model_defaults(monkeypatch, tmp_path):
    """V2-only pre-resolution in load_config_with_defaults defers _features checks until defaults apply."""
    from tensorrt_llm._torch.modeling_v2 import _router_index
    from tensorrt_llm._torch.modeling_v2._features import KvCacheBlockReuse
    from tensorrt_llm._torch.modeling_v2._router_index import (
        _ROUTES,
        _V2_ONLY_ARCHITECTURES,
        modeling_v2_resolve,
    )

    @KvCacheBlockReuse.unsupported()
    class _V2OnlyNoReuse(DecoderModelForCausalLM):
        @classmethod
        def get_model_defaults(cls, llm_args):
            return {"kv_cache_config": {"enable_block_reuse": False}}

    arch = "V2OnlyNoReuseForCausalLM"
    monkeypatch.setitem(_ROUTES, arch, lambda config, llm_args, cap: _V2OnlyNoReuse)
    monkeypatch.setattr(_router_index, "_V2_ONLY_ARCHITECTURES", {*_V2_ONLY_ARCHITECTURES, arch})
    monkeypatch.setattr(_router_index, "_RESOLVED_MODES", _router_index._RESOLVED_MODES.copy())
    monkeypatch.setattr(
        model_loader.AutoModelForCausalLM, "_resolve_class", staticmethod(lambda config: None)
    )
    monkeypatch.setattr(model_loader, "get_registered_model_class", lambda a: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))

    checkpoint_loader = MagicMock()
    config = checkpoint_loader.load_config.return_value
    config.pretrained_config.architectures = [arch]
    config.pretrained_config.hybrid_override_pattern = None
    config.moe_tactic = None
    config.spec_config = None
    config.moe_load_balancer = None
    config.mapping = SimpleNamespace(enable_attention_dp=False, moe_ep_size=1)

    args = TorchLlmArgs(model=str(tmp_path), modeling_v2="require")
    assert args.kv_cache_config.enable_block_reuse is True
    updated_args, _ = model_loader.ModelLoader.load_config_with_defaults(
        str(tmp_path), args, checkpoint_loader
    )
    assert updated_args.kv_cache_config.enable_block_reuse is False
    assert modeling_v2_resolve(config, updated_args) is _V2OnlyNoReuse

    explicit_reuse = TorchLlmArgs(
        model=str(tmp_path), modeling_v2="require", kv_cache_config={"enable_block_reuse": True}
    )
    model_loader.ModelLoader.load_config_with_defaults(
        str(tmp_path), explicit_reuse, checkpoint_loader
    )
    with pytest.raises(ValueError, match="enable_block_reuse"):
        modeling_v2_resolve(config, explicit_reuse)


def test_override_layer_num_applies_before_mamba_ssm_dtype_validation(monkeypatch, tmp_path):
    """TLLM_OVERRIDE_LAYER_NUM must adjust num_hidden_layers before recurrent-state validation."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig

    def _make_config() -> ModelConfig:
        pretrained = SimpleNamespace(
            architectures=["Glm5NextForCausalLM"],
            model_type="glm5_next_text",
            vocab_size=163840,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_hidden_layers=5,
            dtype=torch.bfloat16,
            torch_dtype=torch.bfloat16,
            kv_lora_rank=32,
            qk_rope_head_dim=8,
            index_head_dim=16,
            linear_attn_config={
                "head_dim": 8,
                "num_heads": 4,
                "short_conv_kernel_size": 4,
                "kda_layers": [1, 3],
                "full_attn_layers": [2, 4],
            },
            layer_types=["linear_attention", "deepseek_sparse_attention"] * 2,
        )
        return ModelConfig(pretrained_config=pretrained, quant_config=QuantConfig())

    args = TorchLlmArgs(model=str(tmp_path), modeling_v2="off")
    loader = model_loader.ModelLoader(
        llm_args=args,
        mapping=Mapping(),
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=128,
        max_seq_len=128,
    )
    checkpoint_loader = MagicMock()
    checkpoint_loader.load_config.side_effect = lambda **kwargs: _make_config()

    monkeypatch.delenv("TLLM_OVERRIDE_LAYER_NUM", raising=False)
    with pytest.raises(ValueError, match="layer_types must contain num_hidden_layers entries"):
        loader._load_and_validate_config(str(tmp_path), checkpoint_loader)

    monkeypatch.setenv("TLLM_OVERRIDE_LAYER_NUM", "4")
    validated = loader._load_and_validate_config(str(tmp_path), checkpoint_loader)
    assert validated.pretrained_config.num_hidden_layers == 4
    assert validated.quant_config.mamba_ssm_cache_dtype == torch.float32
    assert validated.get_num_mamba_layers() == 2
